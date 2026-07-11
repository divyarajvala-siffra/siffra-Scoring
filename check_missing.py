#!/usr/bin/env python3
"""
check_missing.py — Data coverage report for the Siffra scoring pipeline.

Prints a breakdown of how many vehicles are missing data in each scoring
category. Run this before score_vehicles.py to understand how much of the
fleet will be scored at null defaults vs. real data.

Usage:
    python check_missing.py

Output example:
    Total vehicles: 312

    Category                       Missing       %
    ------------------------------------------------
    OEM Finance (APR/payment/down)      45    14.4%
    OEM Lease (payment/down)            38    12.2%
    ...
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

try:
    from sqlalchemy import create_engine, text
except ImportError:
    sys.exit("Run: pip install sqlalchemy psycopg2-binary")

SCHEMA = os.getenv("DB_SCHEMA", "siffra")


def build_engine():
    """Build a SQLAlchemy engine from environment variables or DATABASE_URL."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        host = os.getenv("DB_HOST")
        port = os.getenv("DB_PORT", "5432")
        name = os.getenv("DB_NAME")
        user = os.getenv("DB_USER")
        pw   = os.getenv("DB_PASSWORD")
        db_url = f"postgresql+psycopg2://{user}:{pw}@{host}:{port}/{name}"

    return create_engine(
        db_url,
        connect_args={"connect_timeout": 10, "options": f"-csearch_path={SCHEMA}"},
        echo=False,
    )


def scalar(engine, sql):
    """Execute sql and return the first column of the first row as a scalar."""
    with engine.connect() as conn:
        return conn.execute(text(sql)).scalar()


def main():
    engine = build_engine()
    total  = scalar(engine, "SELECT COUNT(*) FROM vehicle WHERE status = 'Active'")

    # Count vehicles that have no active finance offers
    finance = scalar(engine, """
        SELECT COUNT(DISTINCT v.vehicle_id)
        FROM vehicle v
        LEFT JOIN vehicle_finance f
          ON f.vehicle_id = v.vehicle_id
         AND (f.end_date IS NULL OR f.end_date >= CURRENT_DATE)
        WHERE f.vehicle_id IS NULL AND v.status = 'Active'
    """)

    # Count vehicles that have no active lease offers
    lease = scalar(engine, """
        SELECT COUNT(DISTINCT v.vehicle_id)
        FROM vehicle v
        LEFT JOIN vehicle_lease l
          ON l.vehicle_id = v.vehicle_id
         AND (l.end_date IS NULL OR l.end_date >= CURRENT_DATE)
        WHERE l.vehicle_id IS NULL AND v.status = 'Active'
    """)

    # Count vehicles with no active cash incentive
    cash = scalar(engine, """
        SELECT COUNT(DISTINCT v.vehicle_id)
        FROM vehicle v
        LEFT JOIN oem_incentive_monthly i
          ON i.make = v.make
         AND i.model = v.model
         AND LOWER(COALESCE(i.purchase_type::text, null)) = 'cash'
         AND (i.end_date IS NULL OR i.end_date >= CURRENT_DATE)
        WHERE i.make IS NULL AND v.status = 'Active'
    """)

    # Count vehicles with no YTD sales record
    sales = scalar(engine, """
        SELECT COUNT(DISTINCT v.vehicle_id)
        FROM vehicle v
        LEFT JOIN vehicle_sales s ON s.make = v.make AND s.model = v.model
        WHERE s.make IS NULL AND v.status = 'Active'
    """)

    # Count vehicles with no VDP engagement data
    vdp = scalar(engine, """
        SELECT COUNT(DISTINCT v.vehicle_id)
        FROM vehicle v
        LEFT JOIN vdp_search_view d ON d.vehicle_id = v.vehicle_id
        WHERE d.vehicle_id IS NULL AND v.status = 'Active'
    """)

    # Count vehicles where both LLM text fields are blank — these skip the LLM call
    llm = scalar(engine, """
        SELECT COUNT(*)
        FROM vehicle
        WHERE (active_safety IS NULL OR TRIM(active_safety) = '')
          AND (driver_assist  IS NULL OR TRIM(driver_assist)  = '')
          AND status = 'Active'
    """)

    print(f"\nTotal vehicles: {total}\n")
    print(f"{'Category':<30} {'Missing':>8} {'%':>7}")
    print("-" * 48)

    rows = [
        ("OEM Finance (APR/payment/down)", finance),
        ("OEM Lease (payment/down)",       lease),
        ("OEM Cash incentive",             cash),
        ("Sales (YTD)",                    sales),
        ("VDP views/sessions",             vdp),
        ("Safety/driver assist (LLM)",     llm),
    ]

    for label, count in rows:
        pct = count / total * 100 if total else 0
        print(f"{label:<30} {count:>8,} {pct:>6.1f}%")

    print()


if __name__ == "__main__":
    main()
