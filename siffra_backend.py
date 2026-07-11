"""
siffra_backend.py — Database introspection and schema reporting for Siffra.

Connects to the Siffra PostgreSQL database, enumerates all tables and columns,
samples row data, and categorizes columns by their semantic role (pricing,
mileage, title, safety, etc.). The resulting CAR_FEATURE_MAP is consumed by
car_features_schema.py to build the typed feature schema.

This module is also runnable on its own:
    python siffra_backend.py

That prints a full diagnostic report — useful when you're first onboarding a
new environment or want to verify schema changes haven't broken assumptions.
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT", "5432")
DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_SCHEMA   = os.getenv("DB_SCHEMA", "siffra")

_required = {"DB_HOST": DB_HOST, "DB_NAME": DB_NAME, "DB_USER": DB_USER, "DB_PASSWORD": DB_PASSWORD}
_missing  = [k for k, v in _required.items() if not v]
if _missing:
    print(f"[ERROR] Missing required .env vars: {', '.join(_missing)}")
    sys.exit(1)

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.exc import SQLAlchemyError
except ImportError:
    print("[ERROR] SQLAlchemy not installed. Run: pip3 install sqlalchemy psycopg2-binary")
    sys.exit(1)

try:
    import psycopg2  # noqa: F401 — imported for the side effect of registering the dialect
except ImportError:
    print("[ERROR] psycopg2 not installed. Run: pip3 install psycopg2-binary")
    sys.exit(1)

# Module-level state populated by generate_schema_report()
ALL_TABLES:     list  = []
ALL_COLUMNS:    dict  = {}
CAR_FEATURE_MAP: dict = {}
SAMPLE_DATA:    dict  = {}

# ---------------------------------------------------------------------------
# Column category keywords
# ---------------------------------------------------------------------------
# Each list below contains substrings that suggest a column belongs to that
# category. The matching logic in identify_car_features is substring-based
# (case-insensitive) so partial matches count.

VEHICLE_IDENTITY_KEYWORDS = [
    "make", "brand", "manufacturer", "model", "trim", "variant", "version",
    "year", "model_year", "vintage", "vin", "vehicle_id", "car_id",
    "body_style", "body_type", "style", "doors", "num_doors",
    "drivetrain", "drive_type", "awd", "fwd", "rwd", "4wd",
    "transmission", "trans_type", "engine", "displacement", "cylinders",
    "horsepower", "hp", "fuel_type", "fuel", "powertrain", "hybrid", "electric",
    "color", "exterior_color", "interior_color", "paint",
]

PRICING_KEYWORDS = [
    "price", "msrp", "asking_price", "sale_price", "retail",
    "cost", "value", "worth", "amount", "dealer_price", "listing_price",
    "offer", "residual", "depreciation",
]

MILEAGE_CONDITION_KEYWORDS = [
    "mileage", "miles", "odometer", "odo", "condition", "grade", "quality",
    "wear", "damage", "repair", "accident", "collision", "incident", "crash",
    "airbag", "deployed", "rust", "corrosion", "flood", "service",
    "maintenance", "history", "recall",
]

TITLE_KEYWORDS = [
    "title", "title_status", "salvage", "rebuilt", "clean_title",
    "lemon", "branded", "ownership", "owner", "num_owners", "one_owner",
    "lease", "rental", "fleet",
]

SCORE_RATING_KEYWORDS = [
    "score", "rating", "rank", "grade", "reliability", "safety",
    "carfax", "autocheck", "inspection",
]

DEALER_METADATA_KEYWORDS = [
    "dealer", "dealership", "seller", "location", "zip", "state", "region",
    "city", "listed", "listing_date", "posted_date", "days_on_market", "dom",
    "source", "provider", "id", "uuid", "created_at", "updated_at",
]

CATEGORY_MAP = {
    "vehicle_identity":  VEHICLE_IDENTITY_KEYWORDS,
    "pricing":           PRICING_KEYWORDS,
    "mileage_condition": MILEAGE_CONDITION_KEYWORDS,
    "title_ownership":   TITLE_KEYWORDS,
    "scores_ratings":    SCORE_RATING_KEYWORDS,
    "dealer_metadata":   DEALER_METADATA_KEYWORDS,
}

# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def build_engine():
    """Create a SQLAlchemy engine pointed at the Siffra schema."""
    url = (
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    return create_engine(
        url,
        connect_args={
            "connect_timeout": 10,
            "options": f"-csearch_path={DB_SCHEMA}",
        },
        pool_size=1,
        echo=False,
    )


def test_connection(engine) -> bool:
    """Verify the connection and print a confirmation line. Returns True on success."""
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT current_database(), current_user, version()")).fetchone()
            print(f"[OK] Connected — DB: {row[0]}, User: {row[1]}")
            print(f"     Server: {row[2]}")
        return True
    except SQLAlchemyError as e:
        print(f"[ERROR] Connection failed: {e}")
        return False


def list_all_schemas(engine) -> list:
    """Return all schema names in the database."""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT schema_name FROM information_schema.schemata ORDER BY schema_name"
        )).fetchall()
    return [r[0] for r in rows]


def list_tables(engine, schema: str) -> list:
    """Return table metadata dicts for all BASE TABLEs and VIEWs in schema."""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT table_name, table_type FROM information_schema.tables "
            "WHERE table_schema = :schema ORDER BY table_name"
        ), {"schema": schema}).fetchall()
    return [{"table_name": r[0], "table_type": r[1]} for r in rows]


def get_columns(engine, schema: str, table: str) -> list:
    """Return column metadata dicts for table, ordered by ordinal position."""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT column_name, data_type, character_maximum_length, "
            "numeric_precision, numeric_scale, is_nullable, column_default "
            "FROM information_schema.columns "
            "WHERE table_schema = :schema AND table_name = :table "
            "ORDER BY ordinal_position"
        ), {"schema": schema, "table": table}).fetchall()
    return [
        {
            "column_name":      r[0],
            "data_type":        r[1],
            "char_max_length":  r[2],
            "numeric_precision": r[3],
            "numeric_scale":    r[4],
            "is_nullable":      r[5],
            "column_default":   r[6],
        }
        for r in rows
    ]


def get_constraints(engine, schema: str, table: str) -> list:
    """Return constraint type + column name pairs (PRIMARY KEY, FOREIGN KEY)."""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT tc.constraint_type, kcu.column_name "
            "FROM information_schema.table_constraints tc "
            "JOIN information_schema.key_column_usage kcu "
            "  USING (constraint_name, table_schema, table_name) "
            "WHERE tc.table_schema = :schema AND tc.table_name = :table "
            "ORDER BY tc.constraint_type, kcu.column_name"
        ), {"schema": schema, "table": table}).fetchall()
    return [{"constraint_type": r[0], "column_name": r[1]} for r in rows]


def get_row_count_estimate(engine, schema: str, table: str) -> int:
    """
    Return pg_class reltuples estimate for table row count.

    This is fast (no sequential scan) but stale until ANALYZE runs.
    Returns -1 on any error so callers don't have to handle exceptions.
    """
    try:
        with engine.connect() as conn:
            row = conn.execute(text(
                "SELECT reltuples::bigint FROM pg_class "
                "JOIN pg_namespace ON pg_namespace.oid = pg_class.relnamespace "
                "WHERE nspname = :schema AND relname = :table"
            ), {"schema": schema, "table": table}).fetchone()
        return row[0] if row else -1
    except Exception:
        return -1


def sample_table(engine, schema: str, table: str, limit: int = 5) -> list:
    """
    Fetch up to limit rows from table as dicts.

    Returns [{"error": str}] on failure rather than raising, so the report
    can continue past tables that aren't accessible.
    """
    try:
        safe_schema = schema.replace('"', '')
        safe_table  = table.replace('"', '')
        with engine.connect() as conn:
            rows = conn.execute(
                text(f'SELECT * FROM "{safe_schema}"."{safe_table}" LIMIT {limit}')
            ).fetchall()
            if not rows:
                return []
            keys = conn.execute(
                text(f'SELECT * FROM "{safe_schema}"."{safe_table}" LIMIT 0')
            ).keys()
        return [dict(zip(keys, row)) for row in rows]
    except Exception as e:
        return [{"error": str(e)}]

# ---------------------------------------------------------------------------
# Feature categorization
# ---------------------------------------------------------------------------

def identify_car_features(all_columns: dict) -> dict:
    """
    Categorize every column in the schema by its semantic role.

    Matches are done by substring against the keyword lists above.
    Each column is assigned to the first category it matches; columns that
    don't match anything end up in 'unmatched' for manual review.

    Returns a dict keyed by category name, with each value being a list of
    (table, column_name, data_type) tuples.
    """
    result = {cat: [] for cat in CATEGORY_MAP}
    result["unmatched"] = []

    for table, cols in all_columns.items():
        for col in cols:
            col_lower = col["column_name"].lower()
            matched   = False
            for category, keywords in CATEGORY_MAP.items():
                for kw in keywords:
                    if kw in col_lower or col_lower in kw:
                        result[category].append((table, col["column_name"], col["data_type"]))
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                result["unmatched"].append((table, col["column_name"], col["data_type"]))

    return result

# ---------------------------------------------------------------------------
# Schema report
# ---------------------------------------------------------------------------

def generate_schema_report(engine=None) -> dict:
    """
    Run a full schema introspection and print a human-readable report.

    Populates the module-level globals ALL_TABLES, ALL_COLUMNS, CAR_FEATURE_MAP,
    and SAMPLE_DATA so other modules can import and use them after calling this.

    Returns CAR_FEATURE_MAP for convenience.
    """
    global ALL_TABLES, ALL_COLUMNS, CAR_FEATURE_MAP, SAMPLE_DATA

    if engine is None:
        engine = build_engine()

    sep = "=" * 70

    print(f"\n{sep}")
    print("  SIFFRA DATABASE SCHEMA REPORT")
    print(sep)

    if not test_connection(engine):
        sys.exit(1)

    # Section 1 — all schemas in the database
    print(f"\n{'─'*70}")
    print("[SECTION 1] All schemas in database")
    print('─'*70)
    schemas = list_all_schemas(engine)
    for s in schemas:
        print(f"  • {s}")

    # Section 2 — tables within the target schema
    print(f"\n{'─'*70}")
    print(f"[SECTION 2] Tables in schema: {DB_SCHEMA}")
    print('─'*70)
    tables    = list_tables(engine, DB_SCHEMA)
    ALL_TABLES = [t["table_name"] for t in tables]
    if not tables:
        print(f"  (no tables found in schema '{DB_SCHEMA}')")
    for t in tables:
        est = get_row_count_estimate(engine, DB_SCHEMA, t["table_name"])
        print(f"  {t['table_type']:12s}  {t['table_name']}  (~{est:,} rows)")

    # Section 3 — column details per table with constraint flags
    print(f"\n{'─'*70}")
    print("[SECTION 3] Column details per table")
    print('─'*70)
    for t in tables:
        tname       = t["table_name"]
        cols        = get_columns(engine, DB_SCHEMA, tname)
        constraints = get_constraints(engine, DB_SCHEMA, tname)
        pk_cols     = {c["column_name"] for c in constraints if c["constraint_type"] == "PRIMARY KEY"}
        fk_cols     = {c["column_name"] for c in constraints if c["constraint_type"] == "FOREIGN KEY"}
        ALL_COLUMNS[tname] = cols

        print(f"\n  TABLE: {tname}  ({len(cols)} columns)")
        for col in cols:
            flags = []
            if col["column_name"] in pk_cols:
                flags.append("PK")
            if col["column_name"] in fk_cols:
                flags.append("FK")
            if col["is_nullable"] == "NO":
                flags.append("NOT NULL")
            flag_str = f"  [{', '.join(flags)}]" if flags else ""
            print(f"    {col['column_name']:<40} {col['data_type']:<25}{flag_str}")

    # Section 4 — sample rows for each table
    print(f"\n{'─'*70}")
    print("[SECTION 4] Sample data (first 5 rows per table)")
    print('─'*70)
    for t in tables:
        tname = t["table_name"]
        rows  = sample_table(engine, DB_SCHEMA, tname)
        SAMPLE_DATA[tname] = rows
        print(f"\n  TABLE: {tname}")
        if not rows:
            print("    (empty table)")
        elif "error" in rows[0]:
            print(f"    [ERROR] {rows[0]['error']}")
        else:
            for i, row in enumerate(rows):
                print(f"    Row {i+1}: {row}")

    # Section 5 — semantic column categorization
    print(f"\n{'─'*70}")
    print("[SECTION 5] Car-relevant columns by category")
    print('─'*70)
    CAR_FEATURE_MAP = identify_car_features(ALL_COLUMNS)
    for category, entries in CAR_FEATURE_MAP.items():
        if category == "unmatched":
            continue
        print(f"\n  [{category.upper().replace('_', ' ')}]  ({len(entries)} columns)")
        for table, col, dtype in entries:
            print(f"    {table}.{col}  ({dtype})")

    # Section 6 — columns that didn't match any category
    print(f"\n{'─'*70}")
    print("[SECTION 6] Unmatched columns (review manually)")
    print('─'*70)
    unmatched = CAR_FEATURE_MAP.get("unmatched", [])
    if unmatched:
        for table, col, dtype in unmatched:
            print(f"  {table}.{col}  ({dtype})")
    else:
        print("  (all columns matched)")

    print(f"\n{sep}")
    print(
        f"  Report complete. {len(ALL_TABLES)} tables, "
        f"{sum(len(v) for v in ALL_COLUMNS.values())} total columns."
    )
    print(sep)

    return CAR_FEATURE_MAP


if __name__ == "__main__":
    generate_schema_report()
