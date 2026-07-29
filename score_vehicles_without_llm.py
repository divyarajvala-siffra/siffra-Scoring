#!/usr/bin/env python3
"""
score_vehicles.py — EV scoring engine for the Siffra platform.

Pulls vehicle, charging, finance, lease, incentive, sales, and engagement
data from the Siffra PostgreSQL database, scores each vehicle on a 10-point
scale (or raw up to 100), and writes a ranked leaderboard to the 
`siffra.vehicle_scoring` database table in descending order of score.

Usage:
    python score_vehicles.py

    DB credentials are read from the environment or a .env file.
"""

import logging
import math
import os
import re
import sys
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

from dateutil.relativedelta import relativedelta
from dotenv import load_dotenv

load_dotenv()

try:
    from sqlalchemy import create_engine, text
except ImportError:
    sys.exit("[ERROR] Run: pip install sqlalchemy psycopg2-binary python-dotenv")

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SCHEMA = os.getenv("DB_SCHEMA", "siffra")
LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)

# Mapping from DB field name (level_2) to internal python variables
FIELD_MAPPING = {
    'Base price': 'price',
    'Range': 'range',
    'Self driving': 'self_driving',
    'Driver assist': 'driver_assist',
    'Active safety': 'safety',
    'Acceleration': 'acceleration',
    'Mpge combined': 'mpge',
    'Battery warranty miles': 'battery_warranty_miles',
    'Battery warranty years': 'battery_warranty_years',
    'Seating': 'seats',
    'Drivetrain': 'drivetrain',
    'Battery capacity': 'battery_capacity',
    'Battery type': 'battery_type',
    'Electric motor': 'electric_motor',
    'Horsepower': 'horsepower',
    'Torque': 'torque',
    'Battery volts': 'battery_volts',
    'Public charging speed': 'public_charging',
    'Home charging speed': 'home_charging',
    'Bi-directional charging': 'bidirectional',
    
    'Cash potential savings': 'cash_savings',
    'APR': 'apr',
    'Finance monthly payment': 'finance_payment',
    'Finance down payment': 'finance_down',
    'Finance potential savings': 'finance_savings',
    
    'Lease monthly payment': 'lease_payment',
    'Lease down payment': 'lease_down',
    'Lease potential savings': 'lease_savings',
    
    'US vehicle sales': 'ytd_sales',
    'VDP views': 'vdp_views',
    'VDP sessions': 'vdp_sessions'
}

# Mapping from DB field name (level_2) to destination columns in vehicle_scoring table
DB_COL_MAPPING = {
    'Base price': 'base_price',
    'Range': 'range',
    'Self driving': 'self_driving',
    'Driver assist': 'driver_assist',
    'Active safety': 'active_safety',
    'Acceleration': 'acceleration',
    'Mpge combined': 'mpge_combined',
    'Battery warranty miles': 'battery_warranty_miles',
    'Battery warranty years': 'battery_warranty_years',
    'Seating': 'seating',
    'Drivetrain': 'drivetrain',
    'Battery capacity': 'battery_capacity',
    'Battery type': 'battery_type',
    'Electric motor': 'electric_motor',
    'Horsepower': 'horsepower',
    'Torque': 'torque',
    'Battery volts': 'battery_volts',
    'Public charging speed': 'public_charging_speed',
    'Home charging speed': 'home_charging_speed',
    'Bi-directional charging': '"bi-directional_charging"',
    'Cash potential savings': 'cash_potential_savings',
    'APR': 'apr',
    'Finance monthly payment': 'finance_monthly_payment',
    'Finance down payment': 'finance_down_payment',
    'Finance potential savings': 'finance_potential_savings',
    'Lease monthly payment': 'lease_monthly_payment',
    'Lease down payment': 'lease_down_payment',
    'Lease potential savings': 'lease_potential_savings',
    'US vehicle sales': 'us_vehicle_sales',
    'VDP views': 'vdp_views',
    'VDP sessions': 'vdp_sessions'
}


# ---------------------------------------------------------------------------
# Centralized Logic Calculation Helpers
# ---------------------------------------------------------------------------
def _f(val):
    if val is None: return None
    try: return float(val)
    except (TypeError, ValueError): return None

def _norm_ratio(val, lo, hi, invert=False):
    v = _f(val)
    if v is None or hi == lo: return None
    ratio = (v - lo) / (hi - lo)
    if invert: ratio = 1.0 - ratio
    return max(0.0, min(1.0, ratio))

def _log_norm_ratio(val, hi):
    v = _f(val)
    if v is None or hi <= 0: return None
    ratio = math.log(v + 1) / math.log(hi + 1)
    return max(0.0, min(1.0, ratio))

def _count_items(value):
    if value is None: return None
    items = [x.strip() for x in str(value).split(",") if x.strip()]
    return len(items) if items else None

def _adas_score_ratio(value):
    if value is None: return None
    text_val = re.sub(r"[\s\-]", "", str(value).lower())
    tiers = [
        (["autopilot", "cruise", "handsfree", "highway", "drive"], 1.0),
        (["emergency", "brake", "collision", "blindspot", "road", "traffic"], 0.667),
        (["lane", "park"], 0.333),
    ]
    score = 0.0
    for keywords, ratio in tiers:
        if any(keyword in text_val for keyword in keywords):
            score = max(score, ratio)
    return score if score > 0 else None

# ---------------------------------------------------------------------------
# SCORING_RULES
# ---------------------------------------------------------------------------
SCORING_RULES = {
    "price": lambda v, s: _norm_ratio(v.get("base_msrp"), s["base_msrp"]["min"], s["base_msrp"]["max"], invert=True),
    "range": lambda v, s: 
        None if _f(v.get("range_high")) is None else (
            1.0 if _f(v.get("range_high")) >= 300 else 
            0.5 if _f(v.get("range_high")) >= 200 else 0.2 
        ),
    "seats": lambda v, s: 
        None if _f(v.get("seating")) is None else (
            1.0 if _f(v.get("seating")) > 5 else 
            0.5 if 3 <= _f(v.get("seating")) <= 5 else 0.25 
        ),
    "self_driving":  lambda v, s: 1.0 if (_count_items(v.get("self_driving")) or 0) > 0 else None,
    "safety":        lambda v, s: 1.0 if (_count_items(v.get("active_safety")) or 0) > 0 else None,
    "driver_assist": lambda v, s: _adas_score_ratio(v.get("driver_assist")),
    "electric_motor": lambda v, s: 
        None if not str(v.get("electric_motor") or "").strip() else (
            {"quad": 1.0, "tri": 0.75, "dual": 0.5, "single": 0.25}.get(
                next((k for k in ["quad", "tri", "dual", "single"] if k in str(v.get("electric_motor") or "").lower()), None),
                0.5
            )
        ),
    "battery_type": lambda v, s: 
        None if v.get("battery_type") is None else (
            1.0 if any(t in str(v.get("battery_type") or "").upper() for t in ["LFP", "NCMA", "NCM", "NCA", "NMC"]) else 0.5 
        ),
    "drivetrain": lambda v, s: 
        None if v.get("drivetrain") is None else (
            1.0 if 'all-wheel drive' in [d.strip().lower() for d in str(v.get("drivetrain") or "").split(",")] else 0.5 
        ),
    "battery_warranty_miles": lambda v, s: 
        None if _f(v.get("battery_warranty_miles")) is None else (
            1.0 if _f(v.get("battery_warranty_miles")) == s["battery_warranty_miles"]["max"] else 
            0.6667 if _f(v.get("battery_warranty_miles")) > 0 else 0.0
        ),
    "battery_warranty_years": lambda v, s: 
        None if _f(v.get("battery_warranty_years")) is None else (
            1.0 if _f(v.get("battery_warranty_years")) == s["battery_warranty_years"]["max"] else 
            0.6667 if _f(v.get("battery_warranty_years")) > 0 else 0.0
        ),
    "acceleration":     lambda v, s: _norm_ratio(v.get("acceleration"), s["acceleration"]["min"], s["acceleration"]["max"], invert=True),
    "horsepower":       lambda v, s: _norm_ratio(v.get("max_hp"), s["max_hp"]["min"], s["max_hp"]["max"]),
    "battery_capacity": lambda v, s: _norm_ratio(v.get("battery_capacity"), s["battery_capacity"]["min"], s["battery_capacity"]["max"]),
    "battery_volts":    lambda v, s: _norm_ratio(v.get("battery_voltage"), s["battery_voltage"]["min"], s["battery_voltage"]["max"]),
    "torque":           lambda v, s: _norm_ratio(v.get("torque"), s["torque"]["min"], s["torque"]["max"]),
    "mpge":             lambda v, s: _norm_ratio(v.get("mpge_combined"), s["mpge_combined"]["min"], s["mpge_combined"]["max"]),
    "cargo_space":      lambda v, s: _norm_ratio(v.get("cargo_space"), s.get("cargo_space",{}).get("min",0), s.get("cargo_space",{}).get("max",0)),

    "home_charging": lambda v, s: 
        None if _f(v.get("ac_charge_percent_duration")) is None else (
            1.0 if _f(v.get("ac_charge_percent_duration")) > 50 else 
            0.8 if _f(v.get("ac_charge_percent_duration")) >= 30 else 0.5 
        ),
    "public_charging": lambda v, s: 
        None if _f(v.get("dc_fast_charge_percent_duration")) is None else (
            1.0 if _f(v.get("dc_fast_charge_percent_duration")) > 15 else 
            0.8 if _f(v.get("dc_fast_charge_percent_duration")) >= 10 else 0.5 
        ),
    "peak_dc":       lambda v, s: _norm_ratio(v.get("vehicle_peak_charge_rate"), s["vehicle_peak_charge_rate"]["min"], s["vehicle_peak_charge_rate"]["max"]),
    "peak_ac":       lambda v, s: _norm_ratio(v.get("onboard_charger_capacity"), s["onboard_charger_capacity"]["min"], s["onboard_charger_capacity"]["max"]),
    "bidirectional": lambda v, s: 1.0 if v.get("bi_directional_charging") else None,

    "cash_savings":    lambda v, s: _norm_ratio(s["max_cash_saving"]["max"], s["max_cash_saving"]["min"], s["max_cash_saving"]["max"]),
    "finance_savings": lambda v, s: _norm_ratio(v.get("max_finance_saving"), s["max_finance_saving"]["min"], s["max_finance_saving"]["max"]),
    "lease_savings":   lambda v, s: _norm_ratio(v.get("max_lease_saving"), s["max_lease_saving"]["min"], s["max_lease_saving"]["max"]),
    
    "apr":             lambda v, s: None if _f(v.get("min_apr")) is None else (1.0 if _f(v.get("min_apr")) == 0.0 else _norm_ratio(v.get("min_apr"), s["min_apr"]["min"], s["min_apr"]["max"], invert=True)),
    "finance_down":    lambda v, s: None if _f(v.get("min_finance_down")) is None else (1.0 if _f(v.get("min_finance_down")) == 0.0 else _norm_ratio(v.get("min_finance_down"), s["min_finance_down"]["min"], s["min_finance_down"]["max"], invert=True)),
    "finance_payment": lambda v, s: _norm_ratio(v.get("min_finance_payment"), s["min_finance_payment"]["min"], s["min_finance_payment"]["max"], invert=True),
    "lease_down":      lambda v, s: None if _f(v.get("min_lease_down")) is None else (1.0 if _f(v.get("min_lease_down")) == 0.0 else _norm_ratio(v.get("min_lease_down"), s["min_lease_down"]["min"], s["min_lease_down"]["max"], invert=True)),
    "lease_payment":   lambda v, s: _norm_ratio(v.get("min_lease_payment"), s["min_lease_payment"]["min"], s["min_lease_payment"]["max"], invert=True),

    "ytd_sales":    lambda v, s: _log_norm_ratio(v.get("quarter_sales"), s["quarter_sales"]["max"]),
    "vdp_views":    lambda v, s: _norm_ratio(v.get("total_views"), s["total_views"]["min"], s["total_views"]["max"]),
    "vdp_sessions": lambda v, s: _norm_ratio(v.get("total_sessions"), s["total_sessions"]["min"], s["total_sessions"]["max"]),
}

# ---------------------------------------------------------------------------
# Database connection
# ---------------------------------------------------------------------------
def build_engine():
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

def get_columns(engine, table):
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = :s AND table_name = :t"
        ), {"s": SCHEMA, "t": table}).fetchall()
    return {r[0] for r in rows}

def _safe_query(engine, sql_str, label):
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql_str))
            cols   = list(result.keys())
            return [dict(zip(cols, row)) for row in result.fetchall()]
    except Exception as e:
        log.warning(f"[WARN] {label} failed ({e})")
        return []

# ---------------------------------------------------------------------------
# DB Config Loader
# ---------------------------------------------------------------------------
def load_scoring_model(engine):
    """Loads Dynamic Weights, Null Behavior, Model Name, and Category mapping from DB."""
    
    DEFAULT_DATA = [
        ('Product','Base price',7.00,0.00), ('Product','Range',5.00,0.00), ('Product','Self driving',4.00,0.00),
        ('Product','Driver assist',4.00,0.00), ('Product','Active safety',5.00,0.00), ('Product','Acceleration',2.00,0.50),
        ('Product','Mpge combined',2.00,0.50), ('Product','Battery warranty miles',1.50,0.50), ('Product','Battery warranty years',1.50,0.50),
        ('Product','Seating',1.00,0.00), ('Product','Drivetrain',1.00,0.50), ('Product','Battery capacity',1.00,0.50),
        ('Product','Battery type',1.00,0.50), ('Product','Electric motor',1.00,0.25), ('Product','Horsepower',1.00,0.50),
        ('Product','Torque',1.00,0.50), ('Product','Battery volts',1.00,0.50), ('Product','Public charging speed',7.00,0.50),
        ('Product','Home charging speed',5.00,0.50), ('Product','Bi-directional charging',2.00,0.00),
        ('Deals','Cash potential savings',5.00,0.50), ('Deals','APR',6.00,0.25), ('Deals','Finance monthly payment',3.00,0.25),
        ('Deals','Finance down payment',2.00,0.25), ('Deals','Finance potential savings',1.00,0.50), ('Deals','Lease monthly payment',10.00,0.25),
        ('Deals','Lease down payment',2.00,0.25), ('Deals','Lease potential savings',1.00,0.50),
        ('Popularity','US vehicle sales',13.00,0.50), ('Popularity','VDP views',2.00,0.50), ('Popularity','VDP sessions',1.00,0.50)
    ]

    rows = _safe_query(engine, "SELECT model_name, level_1, level_2, weight, null_data_weight_percent FROM scoring_model", "scoring_model")
    
    model_name = 'Vehicle scoring v1'
    if not rows:
        log.info("[DB] scoring_model empty or missing, using default layout data.")
        rows = [{'model_name': model_name, 'level_1': r[0], 'level_2': r[1], 'weight': r[2], 'null_data_weight_percent': r[3]} for r in DEFAULT_DATA]
    else:
        model_name = rows[0]['model_name']

    W = {}
    NULL_W = {}
    CATEGORIES = {}

    for r in rows:
        l1 = r['level_1']
        l2 = r['level_2']
        weight = float(r['weight'])
        
        nw_percent = float(r['null_data_weight_percent']) if r['null_data_weight_percent'] is not None else 0.0
        nw_points = nw_percent * 100.0 
        
        internal_key = FIELD_MAPPING.get(l2)
        if not internal_key:
            log.warning(f"[WARN] Unknown level_2 field from DB: '{l2}'. Skipping.")
            continue
            
        W[internal_key] = weight
        
        if internal_key in ['price', 'range', 'seats'] and nw_points == 0.0:
            NULL_W[internal_key] = 'error'
        else:
            NULL_W[internal_key] = nw_points
            
        if l1 not in CATEGORIES:
            CATEGORIES[l1] = []
        CATEGORIES[l1].append((internal_key, l2))
        
    return model_name, W, NULL_W, CATEGORIES

# ---------------------------------------------------------------------------
# Data loading Functions
# ---------------------------------------------------------------------------
def load_vehicles(engine):
    sql = f"""
        SELECT
            v.vehicle_id, v.make, v.model, v.trim, v.model_year, v.seating, v.drivetrain,
            v.base_msrp, GREATEST(COALESCE(range_low, 0),COALESCE(range_high, 0)) AS range_high,
            v.acceleration,
            GREATEST(COALESCE(v.horsepower_1, 0), COALESCE(v.horsepower_2, 0), COALESCE(v.horsepower_3, 0)) AS max_hp,
            v.battery_capacity, v.battery_type, v.active_safety, v.driver_assist, v.self_driving,
            segment_id, electric_motor, battery_voltage, battery_warranty_miles, battery_warranty_years,
            torque, mpge_combined,
            c.vehicle_peak_charge_rate, c.onboard_charger_capacity, c.bi_directional_charging,
            c.ac_charge_percent_duration, c.dc_fast_charge_percent_duration,
            calculate_charge_speed_per_hour(c.ac_charge_speed_miles,c.ac_charge_speed_duration) as ac_charge_speed_miles,
            calculate_charge_speed_per_minute(c.dc_fast_charge_speed_miles,c.dc_fast_charge_speed_duration) as dc_fast_charge_speed_miles
        FROM vehicle v
        LEFT JOIN LATERAL (
            SELECT * FROM charging
            WHERE make = v.make AND model = v.model AND trim = v.trim AND model_year = v.model_year LIMIT 1
        ) c ON TRUE where status = 'Active'
    """
    return _safe_query(engine, sql, "vehicle")

def load_finance(engine):
    fcols = get_columns(engine, "vehicle_finance")
    down  = "MIN(down_payment) AS min_finance_down" if "down_payment" in fcols else "NULL::numeric AS min_finance_down"
    rows = _safe_query(engine, f"""
        SELECT vehicle_id, MIN(apr) AS min_apr, MIN(finance_amount_per_month) AS min_finance_payment, {down}
        FROM vehicle_finance WHERE (end_date IS NULL OR end_date >= CURRENT_DATE) GROUP BY vehicle_id
    """, "vehicle_finance")
    return {r["vehicle_id"]: r for r in rows}

def load_lease(engine):
    rows = _safe_query(engine, """
        SELECT vehicle_id, MIN(lease_amount_per_month) AS min_lease_payment, MIN(down_payment) AS min_lease_down
        FROM vehicle_lease WHERE (end_date IS NULL OR end_date >= CURRENT_DATE) GROUP BY vehicle_id
    """, "vehicle_lease")
    return {r["vehicle_id"]: r for r in rows}

def load_incentives(engine):
    cols = get_columns(engine, "oem_incentive_monthly")
    type_col = next((c for c in ["purchase_type", "deal_type", "incentive_type", "type"] if c in cols), None)
    if not type_col:
        return {}, {}, {}

    date_filter = "AND (end_date IS NULL OR end_date >= CURRENT_DATE)" if "end_date" in cols else ""

    def _inc_query(purchase_type, purchase_sub_type=None):
        sub_type_filter = f"AND (LOWER(purchase_sub_type::text) = '{purchase_sub_type.lower()}' OR purchase_sub_type is null)" if purchase_sub_type else ""
        return _safe_query(engine, f"""
            SELECT vehicle_id, MAX(saving_amount) AS max_saving FROM oem_incentive_view
            WHERE (LOWER({type_col}::text) = '{purchase_type.lower()}' or {type_col} is null) {sub_type_filter} {date_filter}
            GROUP BY vehicle_id
        """, f"oem_incentive_view ({purchase_type})")

    return ({(r["vehicle_id"]): r for r in _inc_query('buy',"cash")},
            {(r["vehicle_id"]): r for r in _inc_query('buy',"finance")},
            {(r["vehicle_id"]): r for r in _inc_query("lease")})

def load_sales(engine):
    rows = _safe_query(engine, """
        WITH latest_year AS (SELECT MAX(year) AS yr FROM vehicle_sales),
        latest_quarter AS (
            SELECT CASE
                WHEN EXISTS (SELECT 1 FROM vehicle_sales v JOIN latest_year y ON v.year = y.yr WHERE q4 IS NOT NULL) THEN 'q4'
                WHEN EXISTS (SELECT 1 FROM vehicle_sales v JOIN latest_year y ON v.year = y.yr WHERE q3 IS NOT NULL) THEN 'q3'
                WHEN EXISTS (SELECT 1 FROM vehicle_sales v JOIN latest_year y ON v.year = y.yr WHERE q2 IS NOT NULL) THEN 'q2'
                ELSE 'q1' END AS quarter
        )
        SELECT make, model, MAX(
            CASE latest_quarter.quarter
                WHEN 'q4' THEN COALESCE(q4, 0) WHEN 'q3' THEN COALESCE(q3, 0)
                WHEN 'q2' THEN COALESCE(q2, 0) ELSE COALESCE(q1, 0) END
        ) AS quarter_sales
        FROM vehicle_sales JOIN latest_year ON vehicle_sales.year = latest_year.yr CROSS JOIN latest_quarter GROUP BY make, model
    """, "vehicle_sales")
    return {(r["make"], r["model"]): r for r in rows}

def load_vdp(engine):
    cols = get_columns(engine, "vdp_search_view")
    view_col    = next((c for c in ["views", "view_count", "vdp_views", "vdp_view_count"] if c in cols), None)
    session_col = next((c for c in ["sessions", "session_count", "vdp_sessions"] if c in cols), None)
    vid_col     = next((c for c in ["vehicle_id", "vid"] if c in cols), None)

    if not all([vid_col, view_col, session_col]): return {}
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - relativedelta(months=2)

    rows = _safe_query(
        engine,
        f"""
        SELECT
            vehicle_id,
            vdp_view_count AS total_views,
            session_count AS total_sessions
        FROM siffra.get_vdp_metrics('{start_date}', '{end_date}')
        """,
        "vdp_metrics"
    )                               
    return {r["vehicle_id"]: r for r in rows}

def load_all(engine):
    log.info("[LOAD] Fetching all database information...")
    vehicles = load_vehicles(engine)
    finance  = load_finance(engine)
    lease    = load_lease(engine)
    cash_inc, fin_inc, lease_inc = load_incentives(engine)
    sales    = load_sales(engine)
    vdp      = load_vdp(engine)

    merged = []
    for v in vehicles:
        vid, mk, mo = v["vehicle_id"], v["make"], v["model"]
        merged.append({
            **v,
            "min_apr":             finance.get(vid, {}).get("min_apr"),
            "min_finance_payment": finance.get(vid, {}).get("min_finance_payment"),
            "min_finance_down":    finance.get(vid, {}).get("min_finance_down"),
            "min_lease_payment":   lease.get(vid, {}).get("min_lease_payment"),
            "min_lease_down":      lease.get(vid, {}).get("min_lease_down"),
            "quarter_sales":       sales.get((mk, mo), {}).get("quarter_sales"),
            "total_views":         vdp.get(vid, {}).get("total_views"),
            "total_sessions":      vdp.get(vid, {}).get("total_sessions"),
            "max_cash_saving":     cash_inc.get(vid, {}).get("max_saving"),
            "max_finance_saving":  fin_inc.get(vid, {}).get("max_saving"),
            "max_lease_saving":    lease_inc.get(vid, {}).get("max_saving"),
        })
    return merged

# ---------------------------------------------------------------------------
# Statistics for normalization
# ---------------------------------------------------------------------------
_STAT_FIELDS = [
    "base_msrp", "range_high", "acceleration", "max_hp", "battery_capacity", "battery_voltage", "torque", "mpge_combined",
    "vehicle_peak_charge_rate", "onboard_charger_capacity", "ac_charge_speed_miles", "ac_charge_percent_duration", 
    "dc_fast_charge_speed_miles", "dc_fast_charge_percent_duration", "max_cash_saving", "min_apr", "min_finance_payment", 
    "min_finance_down", "max_finance_saving", "min_lease_payment", "min_lease_down", "max_lease_saving", "quarter_sales", 
    "total_views", "total_sessions", 'seating','battery_warranty_miles','battery_warranty_years', 'cargo_space'
]

def compute_stats(vehicles):
    stats = {}
    for field in _STAT_FIELDS:
        vals = [x for x in (_f(v.get(field)) for v in vehicles) if x is not None]
        stats[field] = {"min": min(vals), "max": max(vals)} if vals else {"min": 0.0, "max": 1.0}
    return stats

def log_norm_error(message, data):
    import json
    log_file = LOG_DIR / f"{datetime.now():%Y-%m-%d}.json"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": datetime.now().isoformat(), "level": "ERROR", "message": message, "data": data}) + "\n")

# ---------------------------------------------------------------------------
# Output / Database writing
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Output / Database writing (BULK OPTIMIZED)
# ---------------------------------------------------------------------------
def save_scores_to_db(engine, scored, model_name):
    """
    Bulk-upserts the generated scores directly into siffra.vehicle_scoring table
    in descending order of total_score (highest score first).
    """
    
    # Sort in descending order by total_score
    ranked = sorted(scored, key=lambda x: x["total_score"], reverse=True)
    
    CAT_TOTAL_MAPPING = {
        'product': 'product_total',
        'deals': 'deals_total',
        'popularity': 'popularity_total'
    }

    log.info(f"[DB] Bulk upserting {len(ranked)} records to siffra.vehicle_scoring...")
    
    with engine.begin() as conn:
        # 1. FETCH ALL EXISTING RECORDS FOR THIS MODEL_NAME IN A SINGLE QUERY
        existing_sql = text("""
            SELECT vehicle_id, record_id 
            FROM siffra.vehicle_scoring 
            WHERE model_name = :model_name
        """)
        existing_map = {row[0]: row[1] for row in conn.execute(existing_sql, {"model_name": model_name}).fetchall()}

        updates = []
        inserts = []

        # 2. PREPARE BATCH PARAMETER LISTS IN MEMORY
        for s in ranked:
            vid = s["vehicle_id"]
            params = {
                "model_name": model_name,
                "vehicle_id": vid,
                "status": "Active",
                "total_score": s["total_score"],
                "updated_ts": datetime.now()
            }
            
            # Map dynamic categories (e.g. cat_Product -> product_total)
            for db_cat, db_col in CAT_TOTAL_MAPPING.items():
                total_val = next((val for key, val in s.items() if key.lower() == f"cat_{db_cat}"), 0.0)
                params[db_col] = total_val
            
            # Unpack field scores
            for cat_name, fields_dict in s["scores"].items():
                for display_name, score_val in fields_dict.items():
                    db_col = DB_COL_MAPPING.get(display_name)
                    if db_col:
                        param_key = db_col.replace('"', '').replace('-', '_')
                        params[param_key] = score_val

            # Ensure all mapped columns have default None if absent
            for display_name, db_col in DB_COL_MAPPING.items():
                param_key = db_col.replace('"', '').replace('-', '_')
                if param_key not in params:
                    params[param_key] = None

            if vid in existing_map:
                params["record_id"] = existing_map[vid]
                updates.append(params)
            else:
                inserts.append(params)

        # 3. EXECUTE BULK UPDATE IN ONE BATCH
        if updates:
            set_clauses = [
                "status = :status",
                "product_total = :product_total",
                "deals_total = :deals_total",
                "popularity_total = :popularity_total",
                "total_score = :total_score",
                "updated_ts = :updated_ts"
            ]
            for display_name, db_col in DB_COL_MAPPING.items():
                param_key = db_col.replace('"', '').replace('-', '_')
                set_clauses.append(f"{db_col} = :{param_key}")
                    
            update_sql = text(f"""
                UPDATE siffra.vehicle_scoring 
                SET {', '.join(set_clauses)}
                WHERE record_id = :record_id
            """)
            conn.execute(update_sql, updates)

        # 4. EXECUTE BULK INSERT IN ONE BATCH
        if inserts:
            cols = [
                "model_name", "vehicle_id", "status", 
                "product_total", "deals_total", "popularity_total", "total_score"
            ]
            param_keys = [
                ":model_name", ":vehicle_id", ":status", 
                ":product_total", ":deals_total", ":popularity_total", ":total_score"
            ]
            for display_name, db_col in DB_COL_MAPPING.items():
                param_key = db_col.replace('"', '').replace('-', '_')
                cols.append(db_col)
                param_keys.append(f":{param_key}")
                    
            insert_sql = text(f"""
                INSERT INTO siffra.vehicle_scoring ({', '.join(cols)})
                VALUES ({', '.join(param_keys)})
            """)
            conn.execute(insert_sql, inserts)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    engine = build_engine()
    
    log.info("[CONFIG] Loading scoring layout & weights from database...")
    model_name, W, NULL_W, CATEGORIES = load_scoring_model(engine)
    
    assert sum(W.values()) > 0, "[ERROR] Loaded weights sum is 0!"

    vehicles = load_all(engine)
    if not vehicles:
        sys.exit("[ERROR] No vehicles returned from the database.")

    log.info("[STATS] Computing field statistics across the fleet...")
    stats = compute_stats(vehicles)

    log.info("[SCORE] Computing final scores...")
    scored = []

    for v in vehicles:
        vid = v["vehicle_id"]
        v_scores_structured = {}
        total_raw = 0.0

        for cat_name, fields in CATEGORIES.items():
            cat_dict = {}
            for internal_key, display_name in fields:
                weight = W.get(internal_key, 0)
                
                if weight == 0:
                    continue

                ratio = SCORING_RULES[internal_key](v, stats)

                if ratio is None:
                    null_val = NULL_W.get(internal_key, 0)
                    if null_val == 'error':
                        log_norm_error(f"{internal_key} can not be null vehicle: {vid}", v)
                        null_val = 0
                    pts = weight * (float(null_val) / 100.0)
                else:
                    pts = weight * ratio

                pts_rounded = round(pts, 4)
                
                cat_dict[display_name] = pts_rounded
                total_raw += pts_rounded
            
            v_scores_structured[cat_name] = cat_dict

        scored_dict = {
            "vehicle_id":     vid,
            "total_score":    round(total_raw, 2),
        }
        
        for cat_name in CATEGORIES.keys():
            scored_dict[f"cat_{cat_name}"] = round(sum(v_scores_structured[cat_name].values()), 2)
            
        scored_dict["scores"] = v_scores_structured
        scored.append(scored_dict)

    # Save to DB sorted in descending order of highest total_score first
    save_scores_to_db(engine, scored, model_name)

    scores_list = [s["total_score"] for s in scored]
    log.info(
        f"\n✓ Processed {len(scored)} vehicles to siffra.vehicle_scoring.  "
        f"min={min(scores_list):.2f}  max={max(scores_list):.2f}  avg={sum(scores_list)/len(scores_list):.2f}"
    )

if __name__ == "__main__":
    main()