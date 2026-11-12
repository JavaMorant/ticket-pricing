"""Fixr ORDER export -> canonical transactions, with quantity and tier inferred.

The Fixr export available for Throwbacks (orders 2021-2026) is one row per ORDER, not per
ticket, and it carries neither a ticket type nor a usable ticket count:

  * `No of items` is 0 or 1 on all but one row. It is not a ticket count and is ignored.
  * `Pass Name` (the only candidate for a ticket-type column) is empty on every row.
  * `Total` is what the buyer paid for the whole order.

So quantity and tier are INFERRED from the order totals, one event at a time, and
`diagnostics` reports everything the inference did so a human can check it before any
number is modelled. Nothing here touches the buyer-PII columns: the export is reduced to
the eight columns in FIXR_COLUMNS before anything else happens.

Quantity
    Fixr's fee scales per ticket, so a k-ticket order totals k times the single-ticket
    total (21.40 = 2 x 10.70; 51.44 = 4 x 12.86). Within an event, a total is a
    single-ticket price LEVEL unless it equals k x a smaller level (k = 2..MAX_UNITS,
    within TOLERANCE) and either no more orders paid it than paid the smaller level --
    multi-ticket orders are rarer than singles at the same price -- or at most
    SMALL_LEVEL orders paid it (two orders at exactly 2 x a price, 24.58 = 2 x 12.29, are
    far likelier to be pairs than a price nobody else paid). Known failure mode: a genuine
    tier priced at exactly k times another, and bought no more often, is read as k-ticket
    orders.

Tier
    Each price level that at least MIN_RELEASE_ORDERS non-promo orders paid is a release.
    Releases are numbered by their first non-promo sale ("Release 1", "Release 2", ...),
    which tier_ordinal reads as 0, 1, ... . Then:
      * a promo-code order at a release's price joins that release. The export only says
        a code was used, not which, so a tracking code at full price and a discount that
        happens to land on another release's price cannot be told apart;
      * a promo-code order at any other price is tier "Promo";
      * a paid order at a level too small to be a release is tier "Unclassified", and so
        is any order whose per-ticket price is over PACKAGE_MULTIPLE x the night's dearest
        release (a table or package, not a ticket -- one promo order paid 154.99);
      * a zero-total order is tier "Comp" (normalize.add_comp_flag also catches it by price).
    Concurrent ticket types (a standard and a premium ticket on sale at once) look the same
    as sequential releases here and are numbered by first sale like everything else.

Events
    Fixr reuses event names across nights, so event_key is the London-local start date
    plus the Fixr event name: "2024-09-26 THROWBACKS XOXO: WHITE LIES". The costs side
    must use the same key. A separate Friends & Family Fixr event on the same night as a
    main event is folded into the main event as tier "Friends & Family".

Price
    price_paid is the per-ticket share of Total: what the buyer paid per ticket, including
    Fixr's fee if it adds one. There is no booking-fee column, so adapters.FEE_TREATMENT
    does not change any buyer price; it decides only whether price_paid may be read as
    face value (promoter revenue in phase 5).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from pricing.normalize import parse_number, parse_uk_datetime

# Raw Fixr column -> working name. Selecting these and nothing else is what keeps the
# buyer name and email columns out of memory past the first line of `read_orders`.
FIXR_COLUMNS: dict[str, str] = {
    "Order ID": "order_id",
    "Created at": "purchased_at",
    "Event": "fixr_event",
    "Event start date": "event_start",
    "Promo code": "promo_used",
    "Total": "order_total",
    "Payment status": "payment_status",
    "Order void status": "void_status",
}

# Payment statuses seen in the export. Anything else stops the run rather than being
# guessed at. "Refundedpartially" is kept: the sale happened, and on the nights where it
# is concentrated the refund is a cancelled-or-moved-event question for the costs side
# ("Ran?"), not a reason to delete demand. "Disputed" (chargebacks) is dropped.
KEEP_STATUSES = frozenset({"Succeeded", "Refundedpartially"})
DROP_STATUSES = frozenset({"Disputed"})
NOT_VOID = "No_order_items_void"

MAX_UNITS = 8
TOLERANCE = 0.02  # pounds; totals are exact to the penny, this absorbs float noise
MIN_RELEASE_ORDERS = 3
SMALL_LEVEL = 2
PACKAGE_MULTIPLE = 2.0
PROMO_FLAG = "FIXR_PROMO"  # the export says a code was used, never which one

FRIENDS_AND_FAMILY = re.compile(r"friends\s*(?:&|and|\+)\s*family", re.IGNORECASE)

TIER_PROMO = "Promo"
TIER_UNCLASSIFIED = "Unclassified"
TIER_COMP = "Comp"
TIER_FRIENDS_FAMILY = "Friends & Family"


# --------------------------------------------------------------------------------------
# 1. Read
# --------------------------------------------------------------------------------------


def read_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Reduce the raw export to FIXR_COLUMNS, parse types, apply the status filter."""
    missing = [c for c in FIXR_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            f"fixr: the export is missing {missing}. This adapter is written for the Fixr "
            f"ORDER export (one row per order); re-check which report was downloaded."
        )
    out = raw[list(FIXR_COLUMNS)].rename(columns=FIXR_COLUMNS).copy()

    unknown = sorted(set(out["payment_status"]) - KEEP_STATUSES - DROP_STATUSES)
    if unknown:
        raise ValueError(
            f"fixr: unrecognised payment status {unknown}. Decide whether each is a sale "
            f"and add it to KEEP_STATUSES or DROP_STATUSES in src/pricing/fixr.py."
        )
    out = out[out["payment_status"].isin(KEEP_STATUSES) & (out["void_status"] == NOT_VOID)]

    out["purchased_at"] = parse_uk_datetime(out["purchased_at"])
    out["event_start"] = parse_uk_datetime(out["event_start"])
    out["order_total"] = parse_number(out["order_total"]).round(2)
    out["promo_used"] = out["promo_used"].map(_as_bool)
    if out["order_total"].isna().any():
        raise ValueError("fixr: some order totals did not parse as numbers.")
    if (out["order_total"] < 0).any():
        raise ValueError("fixr: negative order totals. Refund rows need their own handling.")
    return out.reset_index(drop=True)


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "yes", "1", "y"}


# --------------------------------------------------------------------------------------
# 2. Events
# --------------------------------------------------------------------------------------


def event_keys(orders: pd.DataFrame) -> pd.DataFrame:
    """Add `event_key` and `is_friends_family`, folding F&F events into the main night."""
    out = orders.copy()
    night = out["event_start"].dt.strftime("%Y-%m-%d")
    out["event_key"] = night + " " + out["fixr_event"].astype(str).str.strip()
    out["is_friends_family"] = out["fixr_event"].astype(str).str.contains(FRIENDS_AND_FAMILY)

    main_by_night = (
        out.loc[~out["is_friends_family"]]
        .assign(night=night)
        .groupby("night")["event_key"]
        .agg(lambda keys: keys.value_counts().index[0])  # the night's biggest main event
    )
    ff = out["is_friends_family"]
    folded = night[ff].map(main_by_night)
    out.loc[ff & folded.notna(), "event_key"] = folded[folded.notna()]
    return out


# --------------------------------------------------------------------------------------
# 3. Quantity
# --------------------------------------------------------------------------------------


def infer_units(totals: pd.Series) -> pd.DataFrame:
    """Per order total -> (unit_price, quantity), for the orders of ONE event.

    Zero totals are one comp ticket each. See the module docstring for the rule.
    """
    paid = totals[totals > 0]
    counts = paid.value_counts()
    bases: list[float] = []
    resolved: dict[float, tuple[float, int]] = {}

    for level in sorted(counts.index):
        match = None
        # Largest base first, i.e. the smallest multiple: pairs are commoner than fours.
        for base in sorted(bases, reverse=True):
            k = round(float(level) / float(base))
            if (
                2 <= k <= MAX_UNITS
                and abs(level - k * base) <= TOLERANCE
                and (counts[level] <= counts[base] or counts[level] <= SMALL_LEVEL)
            ):
                match = (base, k)
                break
        if match is None:
            bases.append(level)
            resolved[level] = (level, 1)
        else:
            resolved[level] = match

    unit = totals.map(lambda t: resolved[t][0] if t > 0 else 0.0)
    qty = totals.map(lambda t: resolved[t][1] if t > 0 else 1)
    return pd.DataFrame({"unit_price": unit.astype(float), "quantity": qty.astype(int)})


# --------------------------------------------------------------------------------------
# 4. Tier
# --------------------------------------------------------------------------------------


def assign_tiers(event: pd.DataFrame) -> pd.Series:
    """Tier name for every order of ONE event. Needs unit_price, quantity, promo_used."""
    tier = pd.Series(TIER_UNCLASSIFIED, index=event.index, dtype=object)

    main = event[~event["is_friends_family"]]
    standard = main[~main["promo_used"] & (main["unit_price"] > 0)]
    sizes = standard.groupby("unit_price").size()
    releases = sizes[sizes >= MIN_RELEASE_ORDERS].index
    first_sale = (
        standard[standard["unit_price"].isin(releases)]
        .groupby("unit_price")["purchased_at"]
        .min()
        .sort_values(kind="stable")
    )
    names = {price: f"Release {i}" for i, price in enumerate(first_sale.index, start=1)}

    is_release = event["unit_price"].isin(names)
    tier[is_release] = event.loc[is_release, "unit_price"].map(names)
    tier[~is_release & event["promo_used"]] = TIER_PROMO
    if names:
        package = event["unit_price"] > PACKAGE_MULTIPLE * max(names)
        tier[package] = TIER_UNCLASSIFIED
    tier[event["is_friends_family"]] = TIER_FRIENDS_FAMILY
    tier[event["unit_price"] <= 0] = TIER_COMP
    return tier


# --------------------------------------------------------------------------------------
# 5. Canonical transactions
# --------------------------------------------------------------------------------------


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Fixr order export -> canonical transaction columns (one row per order)."""
    orders = event_keys(read_orders(raw))
    parts = []
    for _, event in orders.groupby("event_key", sort=True):
        event = event.copy()
        event[["unit_price", "quantity"]] = infer_units(event["order_total"]).to_numpy()
        event["quantity"] = event["quantity"].astype(int)
        event["tier_name"] = assign_tiers(event)
        parts.append(event)
    orders = pd.concat(parts).sort_index()

    return pd.DataFrame(
        {
            "order_id": orders["order_id"].astype(str),
            "event_key": orders["event_key"],
            "tier_name": orders["tier_name"],
            "price_paid": orders["unit_price"].round(2),
            "purchased_at": orders["purchased_at"],
            "quantity": orders["quantity"].astype(int),
            "promo_code": orders["promo_used"].map(lambda used: PROMO_FLAG if used else None),
        }
    ).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 6. Diagnostics -- what the inference did, in counts. No buyer data, no order ids.
# --------------------------------------------------------------------------------------


def diagnostics(raw: pd.DataFrame, transactions: pd.DataFrame) -> dict:
    """Counts a human should read before trusting the inferred quantities and tiers."""
    statuses = raw["Payment status"].value_counts().to_dict()
    tiers = transactions.groupby("tier_name")["quantity"].agg(["size", "sum"])
    tx = transactions.assign(
        revenue=transactions["price_paid"] * transactions["quantity"],
        release=transactions["tier_name"].where(
            transactions["tier_name"].str.startswith("Release")
        ),
    )
    per_event = tx.groupby("event_key").agg(
        orders=("order_id", "size"),
        tickets=("quantity", "sum"),
        releases=("release", "nunique"),
        revenue=("revenue", "sum"),
    )
    per_event["revenue"] = per_event["revenue"].round(2)
    return {
        "orders_in_export": len(raw),
        "orders_kept": len(transactions),
        "payment_status": {str(k): int(v) for k, v in statuses.items()},
        "events": int(transactions["event_key"].nunique()),
        "tickets": int(transactions["quantity"].sum()),
        "multi_ticket_orders": int((transactions["quantity"] > 1).sum()),
        "quantity_distribution": {
            int(k): int(v) for k, v in transactions["quantity"].value_counts().sort_index().items()
        },
        "orders_by_tier_kind": {
            "release": int(transactions["tier_name"].str.startswith("Release").sum()),
            **{
                kind: int((transactions["tier_name"] == kind).sum())
                for kind in (TIER_PROMO, TIER_UNCLASSIFIED, TIER_COMP, TIER_FRIENDS_FAMILY)
            },
        },
        "tickets_by_tier_name": {str(k): int(v) for k, v in tiers["sum"].items()},
        "per_event": per_event.reset_index().to_dict(orient="records"),
    }
