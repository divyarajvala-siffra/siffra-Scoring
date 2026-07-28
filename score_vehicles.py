#!/usr/bin/env python3
"""
score_vehicles.py — EV scoring engine for the Siffra platform.

Pulls vehicle, charging, finance, lease, incentive, sales, and engagement
data from the Siffra PostgreSQL database, scores each vehicle on a 10-point
scale, and writes a ranked leaderboard to scores.txt.

Score breakdown (weights must sum to 100):
    Vehicle specs     20 pts  (price, range, performance, battery, LLM safety)
    Charging          8 pts   (home/public speed, peak rates, bidirectional)
    OEM Cash          10 pts  (cash incentive savings)
    OEM Finance       21 pts  (APR, monthly payment, down payment, savings)
    OEM Lease         21 pts  (monthly payment, down payment, savings)
    Sales             10 pts  (year-to-date units sold)
    User Engagement   10 pts  (VDP views + sessions)

LLM usage:
    Safety and driver-assist text fields are graded by a local Ollama model
    (llama3.2:1b by default). The LLM returns a 0–1 float for each field which
    is then multiplied by the assigned weight. Fields that are empty in the DB
    default to 0.5 rather than 0 to avoid penalizing vehicles that simply lack
    that data.

Usage:
    python score_vehicles.py

    DB credentials are read from the environment or a .env file.
    See .env.example for required variables.
"""

import json
import logging
import math
import os
import re
import sys
import time
import csv
from pathlib import Path
from datetime import datetime
from getpass import getpass

LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)

from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain_ollama import ChatOllama
from langchain_community.agent_toolkits import create_sql_agent

load_dotenv()

try:
    from sqlalchemy import create_engine, text
except ImportError:
    sys.exit("[ERROR] Run: pip install sqlalchemy psycopg2-binary")

try:
    from openai import OpenAI
except ImportError:
    sys.exit("[ERROR] Run: pip install openai")

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SCHEMA = os.getenv("DB_SCHEMA", "siffra")

# Local Ollama endpoint — swap to any OpenAI-compatible URL if needed
LLM_MODEL   = "llama3.2:1b"
LLM_RETRIES = 3
LLM_SLEEP   = 1.0  # seconds between LLM calls to keep CPU usage reasonable

# OUTPUT_FILE = "scores.txt"

OUTPUT_FILE = "scores.csv"
OUTPUT_JSON = "scores.json"

# ---------------------------------------------------------------------------
# Scoring weights (must sum to exactly 100)
# ---------------------------------------------------------------------------
# Each key maps to a dimension of the final score. The comment groups below
# correspond to the seven scoring categories shown in the module docstring.

W_m1 = {
    # --- Vehicle specs (20 pts total) ---
    "price":            3,  # lower MSRP is better (inverted)
    "range":            3,  # higher EPA range is better
    "driver_assist":    2,  # graded by LLM
    "safety":           2,  # graded by LLM
    "acceleration":     1,  # 0-60 mph, lower seconds = better (inverted)
    "cargo_space":      1,
    "horsepower":       1,
    "electric_motor":   1,  # quad > tri > dual > single
    "battery_capacity": 1,
    "battery_type":     1,  # LFP, NCMA, NCM are preferred chemistries
    "battery_volts":    1,
    "battery_warranty": 1,
    "torque":           1,
    "mpge":             1,
    "seats":            0, # new
    "drivetrain":       0, # new

    # --- Charging (8 pts total) ---
    "home_charging":    2,
    "public_charging":  2,
    "peak_dc":          2,
    "peak_ac":          1,
    "bidirectional":    1,

    # --- OEM Cash incentive (10 pts total) ---
    "cash_savings":     10,

    # --- OEM Finance (21 pts total) ---
    "apr":              10,
    "finance_payment":  7,
    "finance_down":     3,
    "finance_savings":  1,

    # --- OEM Lease (21 pts total) ---
    "lease_payment":    17,
    "lease_down":       3,
    "lease_savings":    1,

    # --- Sales volume (10 pts total) ---
    "ytd_sales":        10,

    # --- User engagement (10 pts total) ---
    "vdp_views":        5,
    "vdp_sessions":     5,
}
W_m2 = {
    # --- Vehicle specs (55 pts total) ---
    "price":            5,  # lower MSRP is better (inverted)
    "range":            5,  # higher EPA range is better
    "safety":           4,  # graded by LLM
    "driver_assist":    3,  # graded by LLM
    "battery_warranty": 3,
    "mpge":             3,
    "acceleration":     2,  # 0-60 mph, lower seconds = better (inverted)
    "cargo_space":      2,
    "seats":            2, # new
    "drivetrain":       2, # new
    "battery_capacity": 2,
    "battery_type":     2,  # LFP, NCMA, NCM are preferred chemistries
    "electric_motor":   2,  # quad > tri > dual > single
    "horsepower":       1,
    "torque":           1,
    "battery_volts":    1,

    # --- Charging (8 pts total) ---
    "home_charging":    4,
    "public_charging":  4,
    "peak_dc":          3,
    "peak_ac":          2,
    "bidirectional":    2,

    # --- OEM Cash incentive (10 pts total) ---
    "cash_savings":     5,

    # --- OEM Finance (21 pts total) ---
    "apr":              4,
    "finance_payment":  3,
    "finance_down":     2,
    "finance_savings":  1,

    # --- OEM Lease (21 pts total) ---
    "lease_payment":    7,
    "lease_down":       2,
    "lease_savings":    1,

    # --- Sales volume (10 pts total) ---
    "ytd_sales":        10,

    # --- User engagement (10 pts total) ---
    "vdp_views":        5,
    "vdp_sessions":     5,
}

W = {
    # --- Vehicle specs (55 pts total) ---
    "price":            8,  # lower MSRP is better (inverted)
    "range":            5,  # higher EPA range is better
    "self_driving":     2,  # graded by LLM
    "safety":           3,  # graded by LLM
    "driver_assist":    3,  # graded by LLM
    "battery_warranty_miles": 1.5,
    "battery_warranty_years": 1.5,
    "mpge":             2,
    "acceleration":     2,  # 0-60 mph, lower seconds = better (inverted)
    # "cargo_space":      2,
    "seats":            1, # new
    "drivetrain":       1, # new
    "battery_capacity": 1,
    "battery_type":     1,  # LFP, NCMA, NCM are preferred chemistries
    "electric_motor":   1,  # quad > tri > dual > single
    "horsepower":       1,
    "torque":           1,
    "battery_volts":    1,

    # --- Charging (8 pts total) ---
    "home_charging":    5,
    "public_charging":  10,
    # "peak_dc":          3,
    # "peak_ac":          1,
    "bidirectional":    2,

    # --- OEM Cash incentive (10 pts total) ---
    "cash_savings":     5,

    # --- OEM Finance (21 pts total) ---
    "apr":              6,
    "finance_down":     2,
    "finance_payment":  3,
    "finance_savings":  1,

    # --- OEM Lease (21 pts total) ---
    "lease_down":       2,
    "lease_payment":    10,
    "lease_savings":    1,

    # --- Sales volume (10 pts total) ---
    "ytd_sales":        14,

    # --- User engagement (10 pts total) ---
    "vdp_views":        2,
    "vdp_sessions":     1,
}

null_W = {
    # --- Vehicle specs (55 pts total) ---
    "price":            'error',  # lower MSRP is better (inverted)
    "range":            'error',  # higher EPA range is better
    "self_driving":     0,  # graded by LLM
    "safety":           0,  # graded by LLM
    "driver_assist":    0,  # graded by LLM
    "battery_warranty_miles": 50,
    "battery_warranty_years": 50,
    "mpge":             50,
    "acceleration":     50,  # 0-60 mph, lower seconds = better (inverted)
    # "cargo_space":      50,
    "seats":            'error', # new
    "drivetrain":       50, # new
    "battery_capacity": 50,
    "battery_type":     50,  # LFP, NCMA, NCM are preferred chemistries
    "electric_motor":   25,  # quad > tri > dual > single
    "horsepower":       50,
    "torque":           50,
    "battery_volts":    50,

    # --- Charging (8 pts total) ---
    "home_charging":    50,
    "public_charging":  50,
    # "peak_dc":          50,
    # "peak_ac":          50,
    "bidirectional":    0,

    # --- OEM Cash incentive (10 pts total) ---
    "cash_savings":     50,

    # --- OEM Finance (21 pts total) ---
    "apr":              25,
    "finance_down":     25,
    "finance_payment":  25,
    "finance_savings":  50,

    # --- OEM Lease (21 pts total) ---
    "lease_down":       25,
    "lease_payment":    25,
    "lease_savings":    50,

    # --- Sales volume (10 pts total) ---
    "ytd_sales":        50,

    # --- User engagement (10 pts total) ---
    "vdp_views":        50,
    "vdp_sessions":     50,
}

assert sum(W.values()) == 100, f"Weights sum to {sum(W.values())}, expected 100"

# ---------------------------------------------------------------------------
# Database connection
# ---------------------------------------------------------------------------


def setup_local_db_agent(engine):
    """
    Creates an AI agent connected directly to your Siffra database.
    """
    # Give the agent access ONLY to the vehicle table to speed it up
    db = SQLDatabase(engine, schema=SCHEMA, include_tables=["vehicle"])
    
    # Use your local Ollama model
    llm = ChatOllama(model="llama3.2:1b", temperature=0)
    
    # Create the agent (verbose=False so it doesn't spam your terminal with SQL queries)
    # agent = create_sql_agent(llm=llm, db=db, agent_type="zero-shot-react-description", verbose=False)
    agent = create_sql_agent(
        llm=llm, 
        db=db, 
        agent_type="zero-shot-react-description", 
        verbose=False,
        handle_parsing_errors=True 
    )
    return agent


def _get_agent_score(agent, vid):
    """
    Asks the agent to check the database directly for a specific vehicle's score.
    """
    prompt = f"""
    You are connected to a PostgreSQL database. 
    1. Run a query to find vehicle_id = {vid} in the 'vehicle' table.
    2. Read its 'active_safety' and 'driver_assist' columns.
    3. Run a query to check the rest of the 'vehicle' table to see what the absolute best safety features are. 
       CRITICAL: When checking other vehicles, ONLY look at active vehicles (e.g., filter where status = 'Active').
    4. Compare vehicle {vid} to the best active vehicle in the database.
    
    Return ONLY a valid JSON object with scores between 0.0 and 1.0. Example:
    {{"safety_score": 0.8, "driver_assist_score": 0.5}}
    """
    
    for attempt in range(LLM_RETRIES):
        try:
            # The agent will write SQL, query the DB, and give you the final answer
            response = agent.invoke({"input": prompt})
            raw = response["output"]
            
            # Extract the JSON from the agent's text response
            parsed = _extract_json(raw)
            return {
                "safety_score": _sanitize_score(parsed.get("safety_score", 0.5)),
                "driver_assist_score": _sanitize_score(parsed.get("driver_assist_score", 0.5))
            }
        except Exception as e:
            if attempt == LLM_RETRIES - 1:
                log.error(f"[AGENT] Failed to score vehicle {vid} in DB ({e})")
                return _FALLBACK_LLM
            time.sleep(LLM_SLEEP)
            
    return _FALLBACK_LLM

def build_engine():
    """
    Build a SQLAlchemy engine from environment variables.

    Checks for DATABASE_URL first (full connection string), then assembles one
    from individual DB_* vars. Falls back to interactive prompts if neither is
    present — useful for one-off runs without a .env file.
    """
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        host = os.getenv("DB_HOST")
        port = os.getenv("DB_PORT", "5432")
        name = os.getenv("DB_NAME")
        user = os.getenv("DB_USER")
        pw   = os.getenv("DB_PASSWORD")

        if not all([host, name, user, pw]):
            print("DB credentials not found in environment — enter manually:")
            host = input("DB_HOST: ").strip()
            port = input("DB_PORT [5432]: ").strip() or "5432"
            name = input("DB_NAME: ").strip()
            user = input("DB_USER: ").strip()
            pw   = getpass("DB_PASSWORD: ")

        db_url = f"postgresql+psycopg2://{user}:{pw}@{host}:{port}/{name}"

    return create_engine(
        db_url,
        connect_args={"connect_timeout": 10, "options": f"-csearch_path={SCHEMA}"},
        pool_size=3,
        echo=False,
    )


def _chunk_list(lst, chunk_size):
    """Helper function to break a large list into smaller batches."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

def get_columns(engine, table):
    """Return the set of column names that exist in the given table."""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = :s AND table_name = :t"
        ), {"s": SCHEMA, "t": table}).fetchall()
    return {r[0] for r in rows}


def _safe_query(engine, sql_str, label):
    """
    Execute a query and return rows as dicts.

    On failure, logs a warning and returns an empty list rather than crashing —
    some tables may not exist yet or may have schema differences across envs.
    """
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql_str))
            cols   = list(result.keys())
            return [dict(zip(cols, row)) for row in result.fetchall()]
    except Exception as e:
        log.warning(f"[WARN] {label} failed ({e}) — scoring those fields as 0")
        return []

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

# Optional columns that may not exist in every environment. When absent, the
# query substitutes NULL so the scoring functions treat them as missing data.
_VEHICLE_OPTIONAL = [
    "segment_id",
    "electric_motor",
    "battery_voltage",
    "battery_warranty_miles",
    "battery_warranty_years",
    "torque",
    "mpge_combined",
]

def _col_or_null(col, existing, alias=None):
    """
    Return 'alias.col' if the column exists, otherwise 'NULL::numeric AS col'.

    This lets a single query handle optional columns gracefully without
    branching the SQL into multiple code paths.
    """
    prefix = f"{alias}." if alias else ""
    return f"{prefix}{col}" if col in existing else f"NULL::numeric AS {col}"


def load_vehicles(engine):
    """
    Fetch all vehicles joined with their most recent charging record.

    Uses a LATERAL join so each vehicle gets at most one charging row,
    matched on make/model/trim/year. Columns that may not exist in all
    environments are injected as NULL via _col_or_null.
    """
    vcols = get_columns(engine, "vehicle")
    ccols = get_columns(engine, "charging")

    sql = f"""
        SELECT
            v.vehicle_id,
            v.make, v.model, v.trim, v.model_year,
            v.seating, v.drivetrain,

            v.base_msrp,
            GREATEST(COALESCE(range_low, 0),COALESCE(range_high, 0)) AS range_high,

            v.acceleration,
            GREATEST(
                COALESCE(v.horsepower_1, 0),
                COALESCE(v.horsepower_2, 0),
                COALESCE(v.horsepower_3, 0)
            ) AS max_hp,
            v.battery_capacity,
            v.battery_type,

            v.active_safety,
            v.driver_assist,
            v.self_driving,

            segment_id,
            electric_motor,
            battery_voltage,
            battery_warranty_miles,
            battery_warranty_years,
            torque,
            mpge_combined,

            c.vehicle_peak_charge_rate,
            c.onboard_charger_capacity,
            c.bi_directional_charging,
            c.ac_charge_percent_duration,
            c.dc_fast_charge_percent_duration,

            calculate_charge_speed_per_hour(c.ac_charge_speed_miles,c.ac_charge_speed_duration) as ac_charge_speed_miles,
            calculate_charge_speed_per_minute(c.dc_fast_charge_speed_miles,c.dc_fast_charge_speed_duration) as dc_fast_charge_speed_miles

        FROM vehicle v
        LEFT JOIN LATERAL (
            SELECT *
            FROM charging
            WHERE make       = v.make
              AND model      = v.model
              AND trim       = v.trim
              AND model_year = v.model_year
            LIMIT 1
        ) c ON TRUE where status = 'Active'
    """
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        cols   = list(result.keys())
        return [dict(zip(cols, row)) for row in result.fetchall()]


def load_finance(engine):
    """
    Return the best (lowest) active finance offer per vehicle.

    'Active' means end_date is NULL or in the future. We take MIN across all
    offers so we're always scoring the most consumer-friendly deal available.
    """
    fcols = get_columns(engine, "vehicle_finance")
    down  = "MIN(down_payment) AS min_finance_down" if "down_payment" in fcols else "NULL::numeric AS min_finance_down"

    rows = _safe_query(engine, f"""
        SELECT vehicle_id,
               MIN(apr)                      AS min_apr,
               MIN(finance_amount_per_month) AS min_finance_payment,
               {down}
        FROM vehicle_finance
        WHERE (end_date IS NULL OR end_date >= CURRENT_DATE)
        GROUP BY vehicle_id
    """, "vehicle_finance")

    return {r["vehicle_id"]: r for r in rows}


def load_lease(engine):
    """Return the best (lowest) active lease offer per vehicle."""
    rows = _safe_query(engine, """
        SELECT vehicle_id,
               MIN(lease_amount_per_month) AS min_lease_payment,
               MIN(down_payment)           AS min_lease_down
        FROM vehicle_lease
        WHERE (end_date IS NULL OR end_date >= CURRENT_DATE)
        GROUP BY vehicle_id
    """, "vehicle_lease")

    return {r["vehicle_id"]: r for r in rows}


def load_incentives(engine):
    """
    Return active OEM incentives keyed by (make, model) for cash, finance,
    and lease purchase types.

    The oem_incentive_monthly table uses different column names across DB
    versions, so we probe for the actual column names before querying.
    Returns three dicts: (cash, finance, lease).
    """
    cols = get_columns(engine, "oem_incentive_monthly")

    make_col  = "applicable_make"  if "applicable_make"  in cols else "make"
    model_col = "applicable_model" if "applicable_model" in cols else "model"

    # Find whichever column discriminates purchase type in this schema version
    type_col = None
    for candidate in ["purchase_type", "deal_type", "incentive_type", "type"]:
        if candidate in cols:
            type_col = candidate
            break

    if not type_col:
        log.warning("[WARN] oem_incentive_monthly: no purchase_type column — incentive savings scored as 0")
        return {}, {}, {}

    date_filter = "AND (end_date IS NULL OR end_date >= CURRENT_DATE)" if "end_date" in cols else ""

    def _inc_query(purchase_type, purchase_sub_type=None):
        sub_type_filter = ""

        if purchase_sub_type:
            sub_type_filter = f"""
                AND (LOWER(purchase_sub_type::text) = '{purchase_sub_type.lower()}' OR purchase_sub_type is null)
            """

        return _safe_query(engine, f"""
            SELECT vehicle_id,
                MAX(saving_amount) AS max_saving
            FROM oem_incentive_view
            WHERE (LOWER({type_col}::text) = '{purchase_type.lower()}' or {type_col} is null)
            {sub_type_filter}
            {date_filter}
            GROUP BY vehicle_id
        """, f"oem_incentive_view ({purchase_type})")

    cash  = {(r["vehicle_id"]): r for r in _inc_query('buy',"cash")}
    fin   = {(r["vehicle_id"]): r for r in _inc_query('buy',"finance")}
    lease = {(r["vehicle_id"]): r for r in _inc_query("lease")}

    return cash, fin, lease


def load_sales(engine):
    """Return latest available quarter sales per (make, model)."""
    rows = _safe_query(engine, """
        WITH latest_year AS (
            SELECT MAX(year) AS yr
            FROM vehicle_sales
        ),
        latest_quarter AS (
            SELECT
                CASE
                    WHEN EXISTS (
                        SELECT 1
                        FROM vehicle_sales v
                        JOIN latest_year y ON v.year = y.yr
                        WHERE q4 IS NOT NULL
                    ) THEN 'q4'
                    WHEN EXISTS (
                        SELECT 1
                        FROM vehicle_sales v
                        JOIN latest_year y ON v.year = y.yr
                        WHERE q3 IS NOT NULL
                    ) THEN 'q3'
                    WHEN EXISTS (
                        SELECT 1
                        FROM vehicle_sales v
                        JOIN latest_year y ON v.year = y.yr
                        WHERE q2 IS NOT NULL
                    ) THEN 'q2'
                    ELSE 'q1'
                END AS quarter
        )
        SELECT
            make,
            model,
            MAX(
                CASE latest_quarter.quarter
                    WHEN 'q4' THEN COALESCE(q4, 0)
                    WHEN 'q3' THEN COALESCE(q3, 0)
                    WHEN 'q2' THEN COALESCE(q2, 0)
                    ELSE COALESCE(q1, 0)
                END
            ) AS quarter_sales
        FROM vehicle_sales
        JOIN latest_year ON vehicle_sales.year = latest_year.yr
        CROSS JOIN latest_quarter
        GROUP BY make, model
    """, "vehicle_sales")

    return {(r["make"], r["model"]): r for r in rows}


def load_vdp(engine):
    """
    Return total VDP views and session counts per vehicle_id.

    vdp_search_view uses varying column names across environments, so we
    probe for the right ones before building the aggregation query.
    """
    cols = get_columns(engine, "vdp_search_view")
    if not cols:
        log.warning("[WARN] vdp_search_view not found — VDP scores will be 0")
        return {}

    view_col    = next((c for c in ["views", "view_count", "vdp_views", "vdp_view_count"] if c in cols), None)
    session_col = next((c for c in ["sessions", "session_count", "vdp_sessions"]          if c in cols), None)
    vid_col     = next((c for c in ["vehicle_id", "vid"]                                   if c in cols), None)

    if not all([vid_col, view_col, session_col]):
        log.warning(f"[WARN] vdp_search_view columns not matched (found: {cols}) — VDP scores will be 0")
        return {}

    rows = _safe_query(engine, f"""
        SELECT {vid_col} AS vehicle_id,
               SUM({view_col})    AS total_views,
               SUM({session_col}) AS total_sessions
        FROM vdp_search_view
        GROUP BY {vid_col}
    """, "vdp_search_view")

    return {r["vehicle_id"]: r for r in rows}


def load_all(engine):
    """
    Load and merge all data sources into a single list of vehicle dicts.

    Finance, lease, incentive, sales, and VDP records are keyed differently
    (by vehicle_id vs. make/model) so we merge them here rather than in SQL
    to avoid cross-join complexity.
    """
    log.info("[LOAD] Fetching vehicle + charging data...")
    vehicles = load_vehicles(engine)
    log.info(f"[LOAD] {len(vehicles)} vehicles")

    log.info("[LOAD] Fetching finance, lease, incentives, sales, VDP...")
    finance              = load_finance(engine)
    lease                = load_lease(engine)
    cash_inc, fin_inc, lease_inc = load_incentives(engine)
    sales                = load_sales(engine)
    vdp                  = load_vdp(engine)

    merged = []
    for v in vehicles:
        vid = v["vehicle_id"]
        mk  = v["make"]
        mo  = v["model"]

        fin = finance.get(vid, {})
        lea = lease.get(vid, {})
        sal = sales.get((mk, mo), {})
        vd  = vdp.get(vid, {})
        ci  = cash_inc.get((vid), {})
        fi  = fin_inc.get((vid), {})
        li  = lease_inc.get((vid), {})

        merged.append({
            **v,
            "min_apr":             fin.get("min_apr"),
            "min_finance_payment": fin.get("min_finance_payment"),
            "min_finance_down":    fin.get("min_finance_down"),
            "min_lease_payment":   lea.get("min_lease_payment"),
            "min_lease_down":      lea.get("min_lease_down"),
            "quarter_sales":       sal.get("quarter_sales"),
            "total_views":         vd.get("total_views"),
            "total_sessions":      vd.get("total_sessions"),
            "max_cash_saving":     ci.get("max_saving"),
            "max_finance_saving":  fi.get("max_saving"),
            "max_lease_saving":    li.get("max_saving"),
        })

    return merged

# ---------------------------------------------------------------------------
# Min/max statistics for normalization
# ---------------------------------------------------------------------------

# Fields we normalize — must be numeric and comparable across vehicles
_STAT_FIELDS = [
    "base_msrp", "range_high", "acceleration", "max_hp",
    "battery_capacity", "battery_voltage", "torque", "mpge_combined",
    "vehicle_peak_charge_rate", "onboard_charger_capacity",
    "ac_charge_speed_miles", "ac_charge_percent_duration", "dc_fast_charge_speed_miles", "dc_fast_charge_percent_duration",
    "max_cash_saving", "min_apr", "min_finance_payment", "min_finance_down",
    "max_finance_saving", "min_lease_payment", "min_lease_down", "max_lease_saving",
    "quarter_sales", "total_views", "total_sessions", 'seating','battery_warranty_miles','battery_warranty_years'
]
_COUNT_FIELDS = [
    'driver_assist', 'active_safety', 'self_driving'
]


def _f(val):
    """Coerce val to float, returning None if conversion fails or val is None."""
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def compute_stats(vehicles):
    """
    Compute min/max for every normalized field across all vehicles.

    Vehicles with NULL for a given field are excluded from that field's range
    computation. If no vehicles have data for a field we default to {0, 1} to
    avoid divide-by-zero and score those vehicles at the null_score default.
    """
    stats = {}

    # Numeric fields
    for field in _STAT_FIELDS:
        vals = [x for x in (_f(v.get(field)) for v in vehicles) if x is not None]
        stats[field] = (
            {"min": min(vals), "max": max(vals)}
            if vals
            else {"min": 0.0, "max": 1.0}
        )

    # Comma-separated count fields
    for field in _COUNT_FIELDS:
        counts = [
            _count_items(v.get(field))
            for v in vehicles
        ]
        counts = [c for c in counts if c is not None]

        stats[field] = (
            {"min": min(counts), "max": max(counts)}
            if counts
            else {"min": 0, "max": 1}
        )

    return stats

def _count_items(value):
    """Return number of comma-separated values."""
    if value is None:
        return None

    items = [
        x.strip()
        for x in str(value).split(",")
        if x.strip()
    ]

    return len(items) if items else None



# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def log_norm_error(message, data):
    """Append an error log to logs/YYYY-MM-DD.json"""

    log_file = LOG_DIR / f"{datetime.now():%Y-%m-%d}.json"

    entry = {
        "timestamp": datetime.now().isoformat(),
        "level": "ERROR",
        "message": message,
        "data": data,
    }

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
        
def _norm(val, lo, hi, weight,null_score, invert=False):
    """
    Linear normalization of val into [0, weight].

    invert=True is used for "lower is better" fields (price, payment, APR).
    null_score is the points awarded when val is missing in %
    """
    v = _f(val)
    if v is None:
        return round(weight * (float(null_score) / 100), 4)

    if hi == lo:
        return round(weight * (float(null_score) / 100), 4)

    ratio = (v - lo) / (hi - lo)
    if invert:
        ratio = 1 - ratio
    return round(max(0.0, min(float(weight), ratio * weight)), 4)

def clc_default(weight, default):
    return round(weight * (float(default) / 100), 4)

def _log_norm(val, hi, weight, null_score=0.0):
    """
    Logarithmic normalization — used for sales volume where the distribution
    is heavily right-skewed and we don't want the top seller to dominate.
    """
    v = _f(val)
    if v is None or hi <= 0:
        return clc_default(weight,null_score)
    return round(min(float(weight), math.log(v + 1) / math.log(hi + 1) * weight), 4)

# ---------------------------------------------------------------------------
# Category scorers
# ---------------------------------------------------------------------------

import re

def _adas_score(value, weight, null_score):
    if value is None:
        return clc_default(weight, null_score)

    text = re.sub(r"[\s\-]", "", str(value).lower())

    tiers = [
        (["autopilot", "cruise", "handsfree", "highway", "drive"], 100),
        (["emergency", "brake", "collision", "blindspot", "road", "traffic"], 66.7),
        (["lane", "park"], 33.3),
    ]

    score = 0.0

    for keywords, percent in tiers:
        if any(keyword in text for keyword in keywords):
            score = max(score, weight * (percent / 100))

    return round(score, 4)


def score_vehicle(v, s):
    """
    Score all vehicle-spec dimensions (20 pts max).

    LLM-graded fields (driver_assist, safety) are initialized to 0 here
    and overwritten by inject_llm_scores() in the main loop.
    """
    out = {}

    if v["base_msrp"] is None and null_W['price'] == 'error':
        log_norm_error(f"price can not be null vehicle: {v['vehicle_id']}", v)
        out["price"] = 0
    elif v["base_msrp"] is None:
        out["price"] = clc_default(W["price"], null_W["price"])
    else:
        price = v["base_msrp"]

        if price < 30000:
            ratio = 1.00      # 100%
        elif price <= 50000:
            ratio = 0.90      # 90%
        elif price <= 80000:
            ratio = 0.75      # 75%
        elif price <= 100000:
            ratio = 0.50      # 50%
        else:
            ratio = 0.25      # 25%

        out["price"] = round(W["price"] * ratio, 4)

    if v["range_high"] is None and null_W['range'] is None:
        log_norm_error(f"range can not be null vehicle: {v['vehicle_id']}", v)
        out["range"] = 0
    else:
        range_high = v["range_high"] or 0

        if range_high >= 300:
            out["range"] = W["range"]          # 100%
        elif range_high >= 200:
            out["range"] = W["range"] * 0.5    # 50%
        else:
            out["range"] = W["range"] * 0.2    # 20%

        # If you still want null_score handling when range_high is None
        if v["range_high"] is None:
            out["range"] = clc_default(W["range"], null_W["range"])
   
    if v["seating"] is None and null_W['seats'] is None:
        log_norm_error(f"seats can not be null vehicle: {v['vehicle_id']}",v)
        out["seats"] = 0
    else: 
        if float(v["seating"]) > 5:
            out["seats"] = W["seats"]
        elif float(v["seating"]) >= 3 and float(v["seating"]) <= 5:
            out["seats"] = (float(W["seats"]) * 50) / 100
        else:
            out["seats"] = (float(W["seats"]) * 25) / 100


        # out["seats"] = _norm(v["seating"], s["seating"]["min"], s["seating"]["max"], W["seats"], null_score=null_W['seats'])

    # Placeholders — filled in by batch_llm_scores()
    # out["driver_assist"] = 0.0
    # out["safety"]        = 0.0

    out["driver_assist"] = _adas_score(
        v.get("driver_assist"),
        W["driver_assist"],
        null_W['driver_assist']
    )

    out["safety"] =  clc_default(W["safety"],null_W['safety']) if _count_items(v.get("active_safety")) is None else W["safety"]  

    out["self_driving"]     = clc_default(W["self_driving"],null_W['self_driving']) if _count_items(v.get("self_driving")) is None else W["self_driving"] if _count_items(v.get("self_driving")) > 0 else clc_default(W["self_driving"],null_W['self_driving'])
    out["acceleration"]     = _norm(v["acceleration"], s["acceleration"]["min"], s["acceleration"]["max"], W["acceleration"], null_score=null_W['acceleration'], invert=True)
    out["horsepower"]       = _norm(v["max_hp"],       s["max_hp"]["min"],       s["max_hp"]["max"],       W["horsepower"], null_score=null_W['horsepower'])
    out["battery_capacity"] = _norm(v["battery_capacity"], s["battery_capacity"]["min"], s["battery_capacity"]["max"], W["battery_capacity"], null_score=null_W['battery_capacity'])

    # Motor configuration: more motors = more traction and performance
    motor_map = {"quad": 1.0, "tri": 0.75, "dual": 0.5, "single": 0.25}
    motor_raw = str(v.get("electric_motor") or "").strip().lower()
    motor_ratio = next((r for k, r in motor_map.items() if k in motor_raw), 0.0)
    out["electric_motor"] = round(motor_ratio * W["electric_motor"], 4)
    if v.get("electric_motor") is None:
        out["electric_motor"] = clc_default(W["electric_motor"],null_W['electric_motor'])
        

    # Battery chemistry: LFP/NCMA/NCM are preferred for longevity and safety
    btype = str(v.get("battery_type") or "").strip().upper()
    if v.get("battery_type") is None:
        out["battery_type"] = clc_default(W["battery_type"], null_W["battery_type"])
    else:
        high_types = ["LFP", "NCMA", "NCM", "NCA", "NMC"]

        battery_percent = (
            100
            if any(t in btype for t in high_types)
            else 50
        )

        out["battery_type"] = round(
            W["battery_type"] * (battery_percent / 100),
            4
        )

    drivetrain = str(v.get("drivetrain") or "").lower()
    drive_list = [d.strip() for d in drivetrain.split(",") if d.strip()]

    if drivetrain is None:
        out["drivetrain"] = clc_default(W["drivetrain"], null_W["drivetrain"])
    elif 'all-wheel drive' in drive_list:
        out["drivetrain"] = W["drivetrain"]  # 100%
    else:
        out["drivetrain"] = round(W["drivetrain"] * (50 / 100), 4)  # 50%

    out["battery_volts"] = _norm(v.get("battery_voltage"),  s["battery_voltage"]["min"],  s["battery_voltage"]["max"],  W["battery_volts"], null_score=null_W['battery_volts'])
    out["torque"]        = _norm(v.get("torque"),           s["torque"]["min"],           s["torque"]["max"],           W["torque"], null_score=null_W['torque'])
    out["mpge"]          = _norm(v.get("mpge_combined"),    s["mpge_combined"]["min"],    s["mpge_combined"]["max"],    W["mpge"], null_score=null_W['mpge'])

    # Warranty: take the better of miles-based or years-based coverage ratio
    miles = _f(v.get("battery_warranty_miles"))
    years = _f(v.get("battery_warranty_years"))
    if miles is None and years is None:
        out["battery_warranty_miles"] = clc_default(W["battery_warranty_miles"],null_W['battery_warranty_miles'])
        out["battery_warranty_years"] = clc_default(W["battery_warranty_years"],null_W['battery_warranty_years'])
    else:
        # miles_ratio = min((_f(miles) or 0) / 150_000, 1.0)
        # years_ratio = min((_f(years) or 0) / 10,      1.0)
        out["battery_warranty_miles"] = (
            W["battery_warranty_miles"]
            if s["battery_warranty_miles"]["max"] == miles
            else W["battery_warranty_miles"] * (66.67 / 100)
            if miles > 0
            else clc_default(W["battery_warranty_miles"], null_W["battery_warranty_miles"])
        )

        out["battery_warranty_years"] = (
            W["battery_warranty_years"]
            if s["battery_warranty_years"]["max"] == years
            else W["battery_warranty_years"] * (66.67 / 100)
            if years > 0
            else clc_default(W["battery_warranty_years"], null_W["battery_warranty_years"])
        )

    return out


def score_charging(v, s):
    """
    Score charging capability (8 pts max).

    Home and public charging scores prefer speed columns (kW) when available.
    If only charge-time data exists we invert it — shorter time = higher score.
    If neither is present we award half points as a neutral default.
    """
    out = {}

    # Home charging (L2)
    ac_speed = _f(v.get("ac_charge_speed_miles"))
    ac_time  = _f(v.get("ac_charge_percent_duration"))
    if ac_time is not None:
        if ac_time > 50:
            out["home_charging"] = W["home_charging"]          # 100%
        elif ac_time >= 30:
            out["home_charging"] = W["home_charging"] * 0.8    # 80%
        else:
            out["home_charging"] = W["home_charging"] * 0.5    # 50%
    else:
        out["home_charging"] = clc_default(W["home_charging"], null_W["home_charging"])

    # Public DC fast charging
    dc_speed = _f(v.get("dc_fast_charge_speed_miles"))
    dc_time  = _f(v.get("dc_fast_charge_percent_duration"))
    if dc_time is not None:
        if dc_time > 15:
            out["public_charging"] = W["public_charging"]          # 100%
        elif dc_time >= 10:
            out["public_charging"] = W["public_charging"] * 0.8    # 80%
        else:
            out["public_charging"] = W["public_charging"] * 0.5    # 50%
    else:
        out["public_charging"] = clc_default(W["public_charging"], null_W["public_charging"])

    # out["peak_dc"]       = _norm(v.get("vehicle_peak_charge_rate"), s["vehicle_peak_charge_rate"]["min"], s["vehicle_peak_charge_rate"]["max"], W["peak_dc"], null_score=null_W['peak_dc'])
    # out["peak_ac"]       = _norm(v.get("onboard_charger_capacity"),  s["onboard_charger_capacity"]["min"],  s["onboard_charger_capacity"]["max"],  W["peak_ac"], null_score=null_W['peak_ac'])
    out["bidirectional"] = float(W["bidirectional"]) if v.get("bi_directional_charging") else clc_default(W["bidirectional"],null_W['bidirectional'])

    return out


def score_deals(v, s):
    """
    Score OEM cash, finance, and lease offers (52 pts combined max).

    For APR and down payments, 0% / $0 is treated as the maximum possible
    score rather than normalizing against the range — because 0 is genuinely
    the best possible value and should always score full points.

    Null values for payment/down fields get 1 point as a soft default so
    vehicles without deal data aren't completely zeroed out in categories that
    are heavily weighted.
    """
    out = {}

    # OEM Cash
    out["cash_savings"] = _norm(v.get("max_cash_saving"), s["max_cash_saving"]["min"], s["max_cash_saving"]["max"], W["cash_savings"], null_score=null_W['cash_savings'])

    # OEM Finance
    apr = _f(v.get("min_apr"))
    if apr is None:
        out["apr"] = clc_default(W["apr"],null_W['apr'])
    elif apr == 0.0:
        out["apr"] = float(W["apr"])  # 0% APR is as good as it gets
    else:
        out["apr"] = _norm(apr, s["min_apr"]["min"], s["min_apr"]["max"], W["apr"], null_W["apr"], invert=True)

    out["finance_payment"] = _norm(v.get("min_finance_payment"), s["min_finance_payment"]["min"], s["min_finance_payment"]["max"], W["finance_payment"], null_score=null_W['finance_payment'], invert=True)
    out["finance_savings"]  = _norm(v.get("max_finance_saving"),  s["max_finance_saving"]["min"],  s["max_finance_saving"]["max"],  W["finance_savings"], null_score=null_W['finance_savings'])

    fin_down = _f(v.get("min_finance_down"))
    if fin_down is None:
        out["finance_down"] = clc_default(W["finance_down"],null_W['finance_down'])
    elif fin_down == 0.0:
        out["finance_down"] = float(W["finance_down"])  # $0 down = full points
    else:
        out["finance_down"] = _norm(fin_down, s["min_finance_down"]["min"], s["min_finance_down"]["max"], W["finance_down"], null_score=null_W['finance_down'], invert=True)

    # OEM Lease
    out["lease_payment"] = _norm(v.get("min_lease_payment"), s["min_lease_payment"]["min"], s["min_lease_payment"]["max"], W["lease_payment"], null_score=null_W['lease_payment'], invert=True)
    out["lease_savings"]  = _norm(v.get("max_lease_saving"),  s["max_lease_saving"]["min"],  s["max_lease_saving"]["max"],  W["lease_savings"], null_score=null_W['lease_savings'])

    lease_down = _f(v.get("min_lease_down"))
    if lease_down is None:
        out["lease_down"] = clc_default(W["lease_down"],null_W['lease_down'])
    elif lease_down == 0.0:
        out["lease_down"] = float(W["lease_down"])
    else:
        out["lease_down"] = _norm(lease_down, s["min_lease_down"]["min"], s["min_lease_down"]["max"], W["lease_down"], null_score=null_W['lease_down'], invert=True)

    return out


def score_sales_engagement(v, s):
    """
    Score sales volume (log scale) and VDP engagement (10 pts combined max).

    Sales uses log normalization because YTD volume is right-skewed — the
    difference between 10k and 100k units is meaningful, but between 100k
    and 200k it matters less. VDP uses linear normalization.
    """
    out = {}
    out["ytd_sales"]    = _log_norm(v.get("quarter_sales"),            s["quarter_sales"]["max"],            W["ytd_sales"], null_score=null_W['ytd_sales'])
    out["vdp_views"]    = _norm(v.get("total_views"),    s["total_views"]["min"],    s["total_views"]["max"],    W["vdp_views"], null_score=null_W['vdp_views'])
    out["vdp_sessions"] = _norm(v.get("total_sessions"), s["total_sessions"]["min"], s["total_sessions"]["max"], W["vdp_sessions"], null_score=null_W['vdp_sessions'])
    return out

# ---------------------------------------------------------------------------
# LLM scoring (safety + driver assist = 4 pts)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are an expert in electric vehicles. "
    "Grade EV features on a 0.0–1.0 scale where 0.0 is none/null and 1.0 is best-in-class. "
    "Return only valid JSON — no explanation, no markdown."
)

_USER_PROMPT = '''\
Grade these two EV features on a 0.0–1.0 scale.

Active safety: "{active_safety}"
(Safety alerts, warnings, and collision prevention features — more comprehensive = higher score)

Driver assist: "{driver_assist}"
(Autonomous and advanced driver assistance features — more autonomous capability = higher score)

Return ONLY: {{"safety_score": <0.0-1.0>, "driver_assist_score": <0.0-1.0>}}'''

# Used when the LLM fails or both fields are empty — neutral mid-point rather
# than 0 so we don't punish cars whose text data simply wasn't ingested yet
_FALLBACK_LLM = {"safety_score": 0.5, "driver_assist_score": 0.5}


def _all_empty(v):
    """Return True if both LLM-graded text fields are absent."""
    return all(not str(v.get(f) or "").strip() for f in ["active_safety", "driver_assist"])


def _extract_json(text):
    """Pull the first JSON object out of an LLM response string."""
    match = re.search(r'\{[^{}]+\}', text)
    if match:
        return json.loads(match.group())
    raise ValueError(f"No JSON found in: {text!r}")


def _call_llm(client, v):
    """
    Call the LLM for one vehicle and return {'safety_score': float, 'driver_assist_score': float}.

    Retries with exponential back-off on failure. Returns the fallback dict
    after all attempts are exhausted so the main loop is never blocked.
    """
    prompt = _USER_PROMPT.format(
        active_safety=v.get("active_safety") or "null",
        driver_assist=v.get("driver_assist") or "null",
    )

    for attempt in range(LLM_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                max_tokens=64,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
            )
            raw    = resp.choices[0].message.content.strip()
            parsed = _extract_json(raw)
            
            # ---------------------------------------------------------
            # NEW: Clean the LLM outputs using the sanitizer function
            # ---------------------------------------------------------
            safe_safety = _sanitize_score(parsed.get("safety_score", 0.5))
            safe_assist = _sanitize_score(parsed.get("driver_assist_score", 0.5))

            return {
                "safety_score":        safe_safety,
                "driver_assist_score": safe_assist,
            }
        except Exception as e:
            if attempt == LLM_RETRIES - 1:
                log.error(f"[LLM] vehicle_id={v['vehicle_id']} failed ({e}) — using fallback 0.5")
                return _FALLBACK_LLM
            time.sleep(2 ** attempt)

    return _FALLBACK_LLM


def batch_llm_scores(vehicles):
    """
    Batches vehicles in groups of 20. If a batch fails, it is saved and 
    retried only AFTER all other batches have finished.
    """
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    
    final_scores = {}
    skipped = 0

    # 1. Filter out vehicles that have no text
    valid_vehicles = []
    for v in vehicles:
        safe_text = str(v.get("active_safety") or "").strip()
        assist_text = str(v.get("driver_assist") or "").strip()
        
        if not safe_text and not assist_text:
            final_scores[v["vehicle_id"]] = {"safety_score": 0.5, "driver_assist_score": 0.5}
            skipped += 1
        else:
            valid_vehicles.append({
                "id": v["vehicle_id"],
                "active_safety": safe_text if safe_text else "None",
                "driver_assist": assist_text if assist_text else "None"
            })

    if not valid_vehicles:
        return final_scores, skipped

    # Create our initial list of chunks
    pending_chunks = list(_chunk_list(valid_vehicles, 20))
    
    max_rounds = 3 # Initial pass + 2 Retry passes
    current_round = 1

    # 2. Process all chunks, deferring failures to the next round
    while pending_chunks and current_round <= max_rounds:
        failed_chunks = []
        total_in_round = len(pending_chunks)
        
        log.info(f"\n--- [LLM] Starting Round {current_round}/{max_rounds} ({total_in_round} chunks to process) ---")
        
        for i, chunk in enumerate(pending_chunks, 1):
            log.info(f"[LLM] Processing chunk {i}/{total_in_round}...")
            
            prompt = f"""
            You are an EV scoring system. 
            Read the following JSON array of vehicles. 
            Score 'active_safety' and 'driver_assist' on a 0.0 to 1.0 scale for each vehicle.
            
            Return ONLY a JSON object with a single key "scores" containing the array:
            {{
              "scores": [
                {{"id": 123, "active_safety_score": 0.8, "driver_assist_score": 0.5}}
              ]
            }}
            
            Vehicles:
            {json.dumps(chunk, indent=2)}
            """

            try:
                resp = client.chat.completions.create(
                    model="llama3.2:1b", 
                    messages=[
                        {"role": "system", "content": "You are a strict data processor that outputs ONLY valid JSON objects. No conversational text."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    response_format={"type": "json_object"} 
                )
                
                raw = resp.choices[0].message.content.strip()
                parsed_json = json.loads(raw)
                parsed_array = parsed_json.get("scores", [])
                
                # Check if the LLM hallucinated an empty array despite JSON mode
                if not parsed_array:
                    raise ValueError("LLM returned an empty scores array.")
                
                for item in parsed_array:
                    vid = item.get("id")
                    if vid:
                        final_scores[vid] = {
                            "safety_score": _sanitize_score(item.get("active_safety_score", 0.5)),
                            "driver_assist_score": _sanitize_score(item.get("driver_assist_score", 0.5))
                        }
                        
            except Exception as e:
                log.warning(f"[LLM] Chunk {i} failed ({e}). Moving to Failed Queue for later.")
                failed_chunks.append(chunk)

        # End of the current round. Prepare for the next round if there are failures.
        pending_chunks = failed_chunks
        
        if pending_chunks:
            current_round += 1
            if current_round <= max_rounds:
                log.info(f"[LLM] {len(pending_chunks)} chunks failed. Waiting 3 seconds before starting the retry round...")
                time.sleep(3)

    # 3. If we exhausted all 3 rounds and STILL have failed chunks, default them to 0.5
    if pending_chunks:
        log.error(f"[LLM] {len(pending_chunks)} chunks completely failed after {max_rounds} rounds. Defaulting their scores to 0.5")
        for chunk in pending_chunks:
            for item in chunk:
                final_scores[item["id"]] = {"safety_score": 0.5, "driver_assist_score": 0.5}

    return final_scores, skipped
def _sanitize_score(score_val):
    """
    Forces rogue LLM outputs back into a strict 0.0 to 1.0 float range.
    If the LLM uses a 0-100 scale (e.g., outputs 85 or 100), it converts it.
    """
    try:
        val = float(score_val)
        
        # If the LLM mistakenly graded out of 100, divide it by 100
        if val > 1.0 and val <= 100.0:
            val = val / 100.0
            
        # Strictly clamp the final value so it cannot be lower than 0 or higher than 1
        return max(0.0, min(1.0, val))
    
    except (ValueError, TypeError):
        # If the LLM outputs gibberish instead of numbers, return the neutral default
        return 0.5




# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_scores(scored):
    """
    Write the final ranked leaderboard to a CSV and JSON file,
    grouping sub-category scores immediately before their category total.
    """
    ranked = sorted(scored, key=lambda x: x["total_score"], reverse=True)

    # Map the internal dictionary keys to their total keys and the desired column name
    category_map = {
        "vehicle":     ("cat_vehicle",    "Vehicle (Total)"),
        "charging":    ("cat_charging",   "Charging (Total)"),
        "oem_cash":    ("cat_cash",       "OEM Cash (Total)"),
        "oem_finance": ("cat_finance",    "OEM Finance (Total)"),
        "oem_lease":   ("cat_lease",      "OEM Lease (Total)"),
        "sales":       ("cat_sales",      "Sales (Total)"),
        "engagement":  ("cat_engagement", "Engagement (Total)")
    }

    # -- 1. Write CSV --
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Base headers
        headers = ["Rank", "Total Score", "Year", "Make", "Model", "Trim"]

        # Dynamically build the grouped headers based on the first vehicle
        if ranked:
            first_scores = ranked[0]["scores"]
            for cat_key, (total_key, total_name) in category_map.items():
                if cat_key in first_scores:
                    # Add the raw sub-category names (e.g., 'price', 'range')
                    headers.extend(first_scores[cat_key].keys())
                    # Add the Category Total right after its sub-categories
                    headers.append(total_name)

        writer.writerow(headers)

        # Build each row
        for i, s in enumerate(ranked, 1):
            row = [
                i, 
                s["total_score"], s["model_year"], s["make"], s["model"], s["trim"]
            ]

            if ranked:
                for cat_key, (total_key, total_name) in category_map.items():
                    if cat_key in s["scores"]:
                        # Append all sub-category values for this group
                        row.extend(s["scores"][cat_key].values())
                        # Append the total score for this group
                        row.append(s[total_key])

            writer.writerow(row)

    # -- 2. Write JSON --
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)

    log.info(f"[FILE] {len(scored)} vehicles written to {OUTPUT_FILE} and {OUTPUT_JSON}")
# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    engine   = build_engine()
    vehicles = load_all(engine)
    if not vehicles:
        sys.exit("[ERROR] No vehicles returned from the database.")

    log.info("[STATS] Computing field statistics across the fleet...")
    stats = compute_stats(vehicles)

    log.info("[LLM] Bulk scoring safety & driver assist via local model array...")
    # llm_scores, skipped = batch_llm_scores(vehicles)

    # --- Find the "Best in Database" for relative scoring ---
    # max_safety_in_db = max([s["safety_score"] for s in llm_scores.values()] or [1.0])
    # max_assist_in_db = max([s["driver_assist_score"] for s in llm_scores.values()] or [1.0])
    max_safety_in_db = 0
    max_assist_in_db = 0
    
    if max_safety_in_db == 0: max_safety_in_db = 1.0
    if max_assist_in_db == 0: max_assist_in_db = 1.0

    log.info("[SCORE] Computing final scores...")
    scored = []

    for v in vehicles:
        vid = v["vehicle_id"]
        
        # Grab the score from our bulk LLM dictionary (fallback to 0.5 if missing)
        # llm = llm_scores.get(vid, {"safety_score": 0.5, "driver_assist_score": 0.5})

        s_veh  = score_vehicle(v, stats)
        s_chr  = score_charging(v, stats)
        s_deal = score_deals(v, stats)
        s_sal  = score_sales_engagement(v, stats)

        # Apply the Normalized LLM Scores
        # normalized_safety = (llm["safety_score"] / max_safety_in_db)
        normalized_safety = 0
        # s_veh["safety"] = round(normalized_safety * W["safety"], 4)
        
        # normalized_assist = (llm["driver_assist_score"] / max_assist_in_db)
        normalized_assist = 0
        # s_veh["driver_assist"] = round(normalized_assist * W["driver_assist"], 4)

        all_scores = {**s_veh, **s_chr, **s_deal, **s_sal}

        # Raw score is out of 100; divide by 10 for the published 0-10 scale
        total = round(sum(all_scores.values()) / 10, 2)

        # Per-category sub-scores on the 0-10 scale
        cat_vehicle    = round(sum(s_veh.values()) / 10, 2)
        cat_charging   = round(sum(s_chr.values()) / 10, 2)
        cat_cash       = round(s_deal["cash_savings"] / 10, 2)
        cat_finance    = round((s_deal["apr"] + s_deal["finance_payment"] + s_deal["finance_down"] + s_deal["finance_savings"]) / 10, 2)
        cat_lease      = round((s_deal["lease_payment"] + s_deal["lease_down"] + s_deal["lease_savings"]) / 10, 2)
        cat_sales      = round(s_sal["ytd_sales"] / 10, 2)
        cat_engagement = round((s_sal["vdp_views"] + s_sal["vdp_sessions"]) / 10, 2)

        scored.append({
            "vehicle_id":     vid,
            "rank":           0,
            "make":           v.get("make"),
            "model":          v.get("model"),
            "trim":           v.get("trim"),
            "model_year":     v.get("model_year"),
            "segment_id":     v.get("segment_id"),
            "seating":        v.get("seating"),
            "drivetrain":     v.get("drivetrain"),
            "total_score":    total,
            "cat_vehicle":    cat_vehicle,
            "cat_charging":   cat_charging,
            "cat_cash":       cat_cash,
            "cat_finance":    cat_finance,
            "cat_lease":      cat_lease,
            "cat_sales":      cat_sales,
            "cat_engagement": cat_engagement,
            "scores": {
                "vehicle":  {k: s_veh[k]  for k in s_veh},
                "charging": {k: s_chr[k]  for k in s_chr},
                "oem_cash":    {"cash_savings":    s_deal["cash_savings"]},
                "oem_finance": {
                    "apr":             s_deal["apr"],
                    "finance_payment": s_deal["finance_payment"],
                    "finance_down":    s_deal["finance_down"],
                    "finance_savings": s_deal["finance_savings"],
                },
                "oem_lease": {
                    "lease_payment": s_deal["lease_payment"],
                    "lease_down":    s_deal["lease_down"],
                    "lease_savings": s_deal["lease_savings"],
                },
                "sales":      {"ytd_sales":    s_sal["ytd_sales"]},
                "engagement": {
                    "vdp_views":    s_sal["vdp_views"],
                    "vdp_sessions": s_sal["vdp_sessions"],
                },
            },
        })

    save_scores(scored)

    scores = [s["total_score"] for s in scored]
    log.info(
        f"\n✓ Scored {len(scored)} vehicles  "
        f"min={min(scores):.2f}  max={max(scores):.2f}  avg={sum(scores)/len(scores):.2f}"
    )
    # log.info(f"  LLM calls: Batched drastically! ({skipped} vehicles skipped — empty text fields)")
    log.info(f"  Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
