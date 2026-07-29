#!/usr/bin/env python3
"""
score_vehicles.py — EV scoring engine for the Siffra platform.

Pulls vehicle, charging, finance, lease, incentive, sales, and engagement
data from the Siffra PostgreSQL database, scores each vehicle on a 10-point
scale, and writes a ranked leaderboard to scores.csv and scores.json.

Usage:
    python score_vehicles.py

    DB credentials are read from the environment or a .env file.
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

from datetime import datetime, timezone
from dateutil.relativedelta import relativedelta

LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)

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

OUTPUT_FILE = "scores.csv"
OUTPUT_JSON = "scores.json"

# ---------------------------------------------------------------------------
# Scoring Configuration Engine
# ---------------------------------------------------------------------------
# 1. W: Weights (must sum to exactly 100). If a weight is set to 0, it is skipped.
W = {
    "price":                  8,
    "range":                  5,
    "self_driving":           2,
    "safety":                 3,
    "driver_assist":          3,
    "battery_warranty_miles": 1.5,
    "battery_warranty_years": 1.5,
    "mpge":                   2,
    "acceleration":           2,
    "cargo_space":            0,  # Disabled by default
    "seats":                  1,
    "drivetrain":             1,
    "battery_capacity":       1,
    "battery_type":           1,
    "electric_motor":         1,
    "horsepower":             1,
    "torque":                 1,
    "battery_volts":          1,
    
    "home_charging":          5,
    "public_charging":        10,
    "peak_dc":                0,  # Disabled by default
    "peak_ac":                0,  # Disabled by default
    "bidirectional":          2,
    
    "cash_savings":           5,
    
    "apr":                    6,
    "finance_down":           2,
    "finance_payment":        3,
    "finance_savings":        1,
    
    "lease_down":             2,
    "lease_payment":          10,
    "lease_savings":          1,
    
    "ytd_sales":              14,
    
    "vdp_views":              2,
    "vdp_sessions":           1,
}

# 2. NULL_W: Points awarded (in percentage 0-100) when a value is NULL/missing. 
# 'error' will log an error and give 0 points.
NULL_W = {
    "price":                  'error',
    "range":                  'error',
    "self_driving":           0,
    "safety":                 0,
    "driver_assist":          0,
    "battery_warranty_miles": 50,
    "battery_warranty_years": 50,
    "mpge":                   50,
    "acceleration":           50,
    "cargo_space":            50,
    "seats":                  'error',
    "drivetrain":             50,
    "battery_capacity":       50,
    "battery_type":           50,
    "electric_motor":         25,
    "horsepower":             50,
    "torque":                 50,
    "battery_volts":          50,
    
    "home_charging":          50,
    "public_charging":        50,
    "peak_dc":                50,
    "peak_ac":                50,
    "bidirectional":          0,
    
    "cash_savings":           50,
    
    "apr":                    25,
    "finance_down":           25,
    "finance_payment":        25,
    "finance_savings":        50,
    
    "lease_down":             25,
    "lease_payment":          25,
    "lease_savings":          50,
    
    "ytd_sales":              50,
    
    "vdp_views":              50,
    "vdp_sessions":           50,
}

assert sum(W.values()) == 100, f"Weights sum to {sum(W.values())}, expected 100"

# ---------------------------------------------------------------------------
# Centralized Logic Calculation Helpers
# ---------------------------------------------------------------------------
def _f(val):
    if val is None: return None
    try: return float(val)
    except (TypeError, ValueError): return None

def _norm_ratio(val, lo, hi, invert=False):
    """Standard 0.0 to 1.0 linear normalization based on min/max stats."""
    v = _f(val)
    if v is None or hi == lo: return None
    ratio = (v - lo) / (hi - lo)
    if invert: ratio = 1.0 - ratio
    return max(0.0, min(1.0, ratio))

def _log_norm_ratio(val, hi):
    """Logarithmic 0.0 to 1.0 normalization (good for right-skewed data like sales)."""
    v = _f(val)
    if v is None or hi <= 0: return None
    ratio = math.log(v + 1) / math.log(hi + 1)
    return max(0.0, min(1.0, ratio))

def _count_items(value):
    if value is None: return None
    items = [x.strip() for x in str(value).split(",") if x.strip()]
    return len(items) if items else None

def _adas_score_ratio(value):
    """Assigns 0.0 to 1.0 ratio based on ADAS keywords."""
    if value is None: return None
    text = re.sub(r"[\s\-]", "", str(value).lower())
    tiers = [
        (["autopilot", "cruise", "handsfree", "highway", "drive"], 1.0),
        (["emergency", "brake", "collision", "blindspot", "road", "traffic"], 0.667),
        (["lane", "park"], 0.333),
    ]
    score = 0.0
    for keywords, ratio in tiers:
        if any(keyword in text for keyword in keywords):
            score = max(score, ratio)
    return score if score > 0 else None

# ---------------------------------------------------------------------------
# 3. SCORING_RULES: Define EXACTLY how each metric calculates a 0.0 to 1.0 ratio.
# If a function returns `None`, the engine automatically applies the NULL_W fallback.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 3. SCORING_RULES: Define EXACTLY how each metric calculates a 0.0 to 1.0 ratio.
# If a function returns `None`, the engine automatically applies the NULL_W fallback.
# ---------------------------------------------------------------------------
SCORING_RULES = {
    # --- Vehicle Specs ---
    "price": lambda v, s: _norm_ratio(v.get("base_msrp"), s["base_msrp"]["min"], s["base_msrp"]["max"], invert=True),
    # "price": lambda v, s: 
    #     None if _f(v.get("base_msrp")) is None else (
    #         1.00 if _f(v.get("base_msrp")) < 30000 else
    #         0.90 if _f(v.get("base_msrp")) <= 50000 else
    #         0.75 if _f(v.get("base_msrp")) <= 80000 else
    #         0.50 if _f(v.get("base_msrp")) <= 100000 else 0.25 
    #     ),
        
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
                0.5 # Default valid but unknown motor type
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

    # --- Charging ---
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

    # --- Deals ---
    "cash_savings":    lambda v, s: _norm_ratio(s["max_cash_saving"]["max"], s["max_cash_saving"]["min"], s["max_cash_saving"]["max"]),
    # "cash_savings":    lambda v, s: _norm_ratio(v.get("max_cash_saving"), s["max_cash_saving"]["min"], s["max_cash_saving"]["max"]),
    "finance_savings": lambda v, s: _norm_ratio(v.get("max_finance_saving"), s["max_finance_saving"]["min"], s["max_finance_saving"]["max"]),
    "lease_savings":   lambda v, s: _norm_ratio(v.get("max_lease_saving"), s["max_lease_saving"]["min"], s["max_lease_saving"]["max"]),
    
    "apr":             lambda v, s: None if _f(v.get("min_apr")) is None else (1.0 if _f(v.get("min_apr")) == 0.0 else _norm_ratio(v.get("min_apr"), s["min_apr"]["min"], s["min_apr"]["max"], invert=True)),
    "finance_down":    lambda v, s: None if _f(v.get("min_finance_down")) is None else (1.0 if _f(v.get("min_finance_down")) == 0.0 else _norm_ratio(v.get("min_finance_down"), s["min_finance_down"]["min"], s["min_finance_down"]["max"], invert=True)),
    "finance_payment": lambda v, s: _norm_ratio(v.get("min_finance_payment"), s["min_finance_payment"]["min"], s["min_finance_payment"]["max"], invert=True),
    
    "lease_down":      lambda v, s: None if _f(v.get("min_lease_down")) is None else (1.0 if _f(v.get("min_lease_down")) == 0.0 else _norm_ratio(v.get("min_lease_down"), s["min_lease_down"]["min"], s["min_lease_down"]["max"], invert=True)),
    "lease_payment":   lambda v, s: _norm_ratio(v.get("min_lease_payment"), s["min_lease_payment"]["min"], s["min_lease_payment"]["max"], invert=True),

    # --- Sales & Engagement ---
    "ytd_sales":    lambda v, s: _log_norm_ratio(v.get("quarter_sales"), s["quarter_sales"]["max"]),
    "vdp_views":    lambda v, s: _norm_ratio(v.get("total_views"), s["total_views"]["min"], s["total_views"]["max"]),
    "vdp_sessions": lambda v, s: _norm_ratio(v.get("total_sessions"), s["total_sessions"]["min"], s["total_sessions"]["max"]),
}

# Groupings used for organizing the CSV output and final processing
CATEGORIES = {
    "vehicle":     ["price", "range", "self_driving", "safety", "driver_assist", "battery_warranty_miles", "battery_warranty_years", "mpge", "acceleration", "cargo_space", "seats", "drivetrain", "battery_capacity", "battery_type", "electric_motor", "horsepower", "torque", "battery_volts"],
    "charging":    ["home_charging", "public_charging", "peak_dc", "peak_ac", "bidirectional"],
    "oem_cash":    ["cash_savings"],
    "oem_finance": ["apr", "finance_down", "finance_payment", "finance_savings"],
    "oem_lease":   ["lease_down", "lease_payment", "lease_savings"],
    "sales":       ["ytd_sales"],
    "engagement":  ["vdp_views", "vdp_sessions"]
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
        log.warning(f"[WARN] {label} failed ({e}) — scoring those fields as 0")
        return []

# ---------------------------------------------------------------------------
# Data loading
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
    # Current UTC date
    end_date = datetime.now(timezone.utc).date()

    # Last 2 months (change to months=3 if needed)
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

    # rows = _safe_query(engine, f"SELECT {vid_col} AS vehicle_id, SUM({view_col}) AS total_views, SUM({session_col}) AS total_sessions FROM vdp_search_view GROUP BY {vid_col}", "vdp_search_view")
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
    log_file = LOG_DIR / f"{datetime.now():%Y-%m-%d}.json"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": datetime.now().isoformat(), "level": "ERROR", "message": message, "data": data}) + "\n")

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_scores(scored):
    ranked = sorted(scored, key=lambda x: x["total_score"], reverse=True)
    category_map = {
        "vehicle":     ("cat_vehicle",    "Vehicle (Total)"),
        "charging":    ("cat_charging",   "Charging (Total)"),
        "oem_cash":    ("cat_cash",       "OEM Cash (Total)"),
        "oem_finance": ("cat_finance",    "OEM Finance (Total)"),
        "oem_lease":   ("cat_lease",      "OEM Lease (Total)"),
        "sales":       ("cat_sales",      "Sales (Total)"),
        "engagement":  ("cat_engagement", "Engagement (Total)")
    }

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        headers = ["Rank", "Total Score", "Year", "Make", "Model", "Trim"]

        if ranked:
            first_scores = ranked[0]["scores"]
            for cat_key, (total_key, total_name) in category_map.items():
                if cat_key in first_scores:
                    headers.extend(first_scores[cat_key].keys())
                    headers.append(total_name)
        writer.writerow(headers)

        for i, s in enumerate(ranked, 1):
            row = [i, s["total_score"], s["model_year"], s["make"], s["model"], s["trim"]]
            for cat_key, (total_key, total_name) in category_map.items():
                if cat_key in s["scores"]:
                    row.extend(s["scores"][cat_key].values())
                    row.append(s[total_key])
            writer.writerow(row)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)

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

    log.info("[SCORE] Computing final scores...")
    scored = []

    for v in vehicles:
        vid = v["vehicle_id"]
        v_scores_structured = {}
        total_raw = 0.0

        # Loop over every category and field
        for cat, fields in CATEGORIES.items():
            cat_dict = {}
            for f in fields:
                weight = W.get(f, 0)
                
                # If weight is set to 0, completely ignore scoring it.
                if weight == 0:
                    continue

                # Run logic
                ratio = SCORING_RULES[f](v, stats)

                if ratio is None:
                    # Apply Fallback Null Points
                    null_val = NULL_W.get(f, 0)
                    if null_val == 'error':
                        log_norm_error(f"{f} can not be null vehicle: {vid}", v)
                        null_val = 0
                    pts = weight * (float(null_val) / 100.0)
                else:
                    pts = weight * ratio

                pts_rounded = round(pts, 4)
                cat_dict[f] = pts_rounded
                total_raw += pts_rounded
            
            v_scores_structured[cat] = cat_dict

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
            "total_score":    round(total_raw / 10, 2),
            "cat_vehicle":    round(sum(v_scores_structured["vehicle"].values()) / 10, 2),
            "cat_charging":   round(sum(v_scores_structured["charging"].values()) / 10, 2),
            "cat_cash":       round(sum(v_scores_structured["oem_cash"].values()) / 10, 2),
            "cat_finance":    round(sum(v_scores_structured["oem_finance"].values()) / 10, 2),
            "cat_lease":      round(sum(v_scores_structured["oem_lease"].values()) / 10, 2),
            "cat_sales":      round(sum(v_scores_structured["sales"].values()) / 10, 2),
            "cat_engagement": round(sum(v_scores_structured["engagement"].values()) / 10, 2),
            "scores":         v_scores_structured
        })

    save_scores(scored)

    scores_list = [s["total_score"] for s in scored]
    log.info(
        f"\n✓ Scored {len(scored)} vehicles  "
        f"min={min(scores_list):.2f}  max={max(scores_list):.2f}  avg={sum(scores_list)/len(scores_list):.2f}"
    )
    log.info(f"  Output: {OUTPUT_FILE} & {OUTPUT_JSON}")

if __name__ == "__main__":
    main()