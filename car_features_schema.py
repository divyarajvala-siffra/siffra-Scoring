"""
car_features_schema.py — Typed feature schema for the Siffra DB.

Imports the raw category map from siffra_backend and re-classifies columns
into three structured groups:

    PositiveFeatures  — signals that should increase a vehicle's score
                        (clean title, low mileage, high safety ratings, etc.)
    NegativeFeatures  — signals that should lower a vehicle's score
                        (accident history, salvage title, flood damage, etc.)
    NeutralMetadata   — identifying info with no inherent score direction
                        (make/model/year, dealer info, listing timestamps)

The result is exposed as SIFFRA_SCHEMA and can be consumed by scoring
pipelines, UIs, or anywhere that needs to know the semantic role of a
database column without hardcoding table names.

Runnable as a standalone diagnostic:
    python car_features_schema.py
"""

from dataclasses import dataclass, field
from typing import List

import siffra_backend as backend

# Trigger the full schema introspection and populate backend's module globals
backend.generate_schema_report()

CAR_FEATURE_MAP = backend.CAR_FEATURE_MAP
ALL_COLUMNS     = backend.ALL_COLUMNS

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ColumnRef:
    """Pointer to a single database column with optional scoring metadata."""
    table:       str
    column:      str
    dtype:       str
    description: str   = ""
    weight:      float = 0.0


@dataclass
class PositiveFeatures:
    """Columns that signal good vehicle history or desirable attributes."""
    low_mileage:        List[ColumnRef] = field(default_factory=list)
    clean_title:        List[ColumnRef] = field(default_factory=list)
    no_accidents:       List[ColumnRef] = field(default_factory=list)
    high_safety_rating: List[ColumnRef] = field(default_factory=list)
    single_owner:       List[ColumnRef] = field(default_factory=list)
    good_condition:     List[ColumnRef] = field(default_factory=list)
    favorable_price:    List[ColumnRef] = field(default_factory=list)


@dataclass
class NegativeFeatures:
    """Columns that signal problematic vehicle history or undesirable attributes."""
    accident_history: List[ColumnRef] = field(default_factory=list)
    salvage_title:    List[ColumnRef] = field(default_factory=list)
    high_mileage:     List[ColumnRef] = field(default_factory=list)
    multiple_owners:  List[ColumnRef] = field(default_factory=list)
    poor_condition:   List[ColumnRef] = field(default_factory=list)
    flood_damage:     List[ColumnRef] = field(default_factory=list)
    rental_fleet:     List[ColumnRef] = field(default_factory=list)


@dataclass
class NeutralMetadata:
    """Columns that are identifying or contextual without a positive/negative valence."""
    vehicle_identity:  List[ColumnRef] = field(default_factory=list)
    pricing_reference: List[ColumnRef] = field(default_factory=list)
    dealer_info:       List[ColumnRef] = field(default_factory=list)
    listing_metadata:  List[ColumnRef] = field(default_factory=list)
    primary_keys:      List[ColumnRef] = field(default_factory=list)


@dataclass
class SiffraSchema:
    """Top-level container for the full feature schema."""
    positive: PositiveFeatures
    negative: NegativeFeatures
    metadata: NeutralMetadata

# ---------------------------------------------------------------------------
# Classification signals
# ---------------------------------------------------------------------------
# These keyword lists drive the column → feature-bucket routing in
# build_feature_schema(). Order matters only within each list; first match wins.

_POSITIVE_SIGNALS  = ["clean", "no_accident", "single_owner", "one_owner", "low", "good", "safety", "score", "rating", "reliable"]
_NEGATIVE_SIGNALS  = ["accident", "salvage", "rebuilt", "flood", "lemon", "rental", "fleet", "damage", "rust", "corrosion", "collision", "crash", "incident", "airbag", "deployed", "recall"]
_OWNER_SIGNALS     = ["owner", "ownership", "num_owner"]
_MILEAGE_SIGNALS   = ["mileage", "miles", "odometer", "odo"]
_TITLE_SIGNALS     = ["title", "salvage", "rebuilt", "lemon", "branded"]
_CONDITION_SIGNALS = ["condition", "grade", "wear", "quality"]
_PRICE_SIGNALS     = ["price", "msrp", "cost", "value", "worth", "retail"]

# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def _col_ref(entry) -> ColumnRef:
    table, col, dtype = entry
    return ColumnRef(table=table, column=col, dtype=dtype)


def _col_lower(entry) -> str:
    return entry[1].lower()


def _any(signals, col_lower: str) -> bool:
    return any(s in col_lower for s in signals)


def build_feature_schema() -> SiffraSchema:
    """
    Classify every column in CAR_FEATURE_MAP into positive, negative, or metadata.

    The logic is intentionally simple and keyword-driven so it's easy to audit
    and adjust without touching the scoring engine. When a column doesn't fit
    cleanly, it defaults to the less-harmful bucket (e.g., listing_metadata)
    rather than making a strong positive or negative claim.
    """
    pos  = PositiveFeatures()
    neg  = NegativeFeatures()
    meta = NeutralMetadata()

    for entry in CAR_FEATURE_MAP.get("mileage_condition", []):
        cl = _col_lower(entry)
        if _any(_MILEAGE_SIGNALS, cl):
            if _any(["low"], cl):
                pos.low_mileage.append(_col_ref(entry))
            else:
                neg.high_mileage.append(_col_ref(entry))
        elif _any(_CONDITION_SIGNALS, cl):
            if _any(_POSITIVE_SIGNALS, cl):
                pos.good_condition.append(_col_ref(entry))
            else:
                neg.poor_condition.append(_col_ref(entry))
        elif _any(["accident", "collision", "crash", "incident", "airbag", "deployed", "recall"], cl):
            neg.accident_history.append(_col_ref(entry))
        elif _any(["flood", "rust", "corrosion"], cl):
            neg.flood_damage.append(_col_ref(entry))
        else:
            neg.poor_condition.append(_col_ref(entry))

    for entry in CAR_FEATURE_MAP.get("title_ownership", []):
        cl = _col_lower(entry)
        if _any(["salvage", "rebuilt", "lemon", "branded"], cl):
            neg.salvage_title.append(_col_ref(entry))
        elif _any(["title"], cl):
            # Both 'title' and 'clean_title' go here — consumer-facing pages
            # display title status as a positive signal either way
            pos.clean_title.append(_col_ref(entry))
        elif _any(["rental", "fleet"], cl):
            neg.rental_fleet.append(_col_ref(entry))
        elif _any(_OWNER_SIGNALS, cl):
            if _any(["one", "single", "1"], cl):
                pos.single_owner.append(_col_ref(entry))
            else:
                neg.multiple_owners.append(_col_ref(entry))
        else:
            neg.multiple_owners.append(_col_ref(entry))

    for entry in CAR_FEATURE_MAP.get("scores_ratings", []):
        # All rating/score columns are treated as positive signals — a lower
        # score is already handled at the display layer, not here
        pos.high_safety_rating.append(_col_ref(entry))

    for entry in CAR_FEATURE_MAP.get("pricing", []):
        meta.pricing_reference.append(_col_ref(entry))

    for entry in CAR_FEATURE_MAP.get("vehicle_identity", []):
        meta.vehicle_identity.append(_col_ref(entry))

    for entry in CAR_FEATURE_MAP.get("dealer_metadata", []):
        cl = _col_lower(entry)
        if _any(["dealer", "seller"], cl):
            meta.dealer_info.append(_col_ref(entry))
        else:
            meta.listing_metadata.append(_col_ref(entry))

    for entry in CAR_FEATURE_MAP.get("unmatched", []):
        meta.listing_metadata.append(_col_ref(entry))

    return SiffraSchema(positive=pos, negative=neg, metadata=meta)


SIFFRA_SCHEMA: SiffraSchema = build_feature_schema()

# ---------------------------------------------------------------------------
# Pretty-printer
# ---------------------------------------------------------------------------

def print_feature_schema():
    """Print the full SIFFRA_SCHEMA in a readable columnar format."""
    sep = "=" * 70
    print(f"\n{sep}")
    print("  SIFFRA CAR FEATURE SCHEMA")
    print(sep)

    def _print_refs(label, refs):
        print(f"\n  [{label}]  ({len(refs)} columns)")
        for r in refs:
            print(f"    {r.table}.{r.column}  ({r.dtype})")

    print("\n-- POSITIVE FEATURES (increase score) --")
    _print_refs("LOW MILEAGE",        SIFFRA_SCHEMA.positive.low_mileage)
    _print_refs("CLEAN TITLE",        SIFFRA_SCHEMA.positive.clean_title)
    _print_refs("NO ACCIDENTS",       SIFFRA_SCHEMA.positive.no_accidents)
    _print_refs("HIGH SAFETY RATING", SIFFRA_SCHEMA.positive.high_safety_rating)
    _print_refs("SINGLE OWNER",       SIFFRA_SCHEMA.positive.single_owner)
    _print_refs("GOOD CONDITION",     SIFFRA_SCHEMA.positive.good_condition)
    _print_refs("FAVORABLE PRICE",    SIFFRA_SCHEMA.positive.favorable_price)

    print("\n-- NEGATIVE FEATURES (decrease score) --")
    _print_refs("ACCIDENT HISTORY",  SIFFRA_SCHEMA.negative.accident_history)
    _print_refs("SALVAGE TITLE",     SIFFRA_SCHEMA.negative.salvage_title)
    _print_refs("HIGH MILEAGE",      SIFFRA_SCHEMA.negative.high_mileage)
    _print_refs("MULTIPLE OWNERS",   SIFFRA_SCHEMA.negative.multiple_owners)
    _print_refs("POOR CONDITION",    SIFFRA_SCHEMA.negative.poor_condition)
    _print_refs("FLOOD DAMAGE",      SIFFRA_SCHEMA.negative.flood_damage)
    _print_refs("RENTAL / FLEET",    SIFFRA_SCHEMA.negative.rental_fleet)

    print("\n-- NEUTRAL METADATA --")
    _print_refs("VEHICLE IDENTITY",  SIFFRA_SCHEMA.metadata.vehicle_identity)
    _print_refs("PRICING REFERENCE", SIFFRA_SCHEMA.metadata.pricing_reference)
    _print_refs("DEALER INFO",       SIFFRA_SCHEMA.metadata.dealer_info)
    _print_refs("LISTING METADATA",  SIFFRA_SCHEMA.metadata.listing_metadata)
    _print_refs("PRIMARY KEYS",      SIFFRA_SCHEMA.metadata.primary_keys)

    print(f"\n{sep}\n")


if __name__ == "__main__":
    print_feature_schema()
