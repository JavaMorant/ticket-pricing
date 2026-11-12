"""Fixr ORDER export adapter: PII, quantity inference, tier inference, event keys.

Every row here is synthetic (FAKE names, FAKE emails). No real export is read.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pricing import adapters, fixr
from pricing.normalize import ALLOWED_COLUMNS, tier_ordinal

NIGHT = "2024-09-26 21:30:00+00:00"  # 22:30 BST, so the London date is the 26th


def _orders(rows: list[dict]) -> pd.DataFrame:
    """A Fixr-shaped order export. Each row: total, at (UTC ISO), and optional overrides."""
    out = []
    for i, row in enumerate(rows):
        out.append(
            {
                "Order ID": f"FAKE-{i:05d}",
                "Parent Ref": None,
                "Master Ref": f"FAKE-M-{i:05d}",
                "Created at": row["at"],
                "Last name": "FAKE Surname",
                "First name": "FAKE Buyer",
                "Email": f"fake{i}@example.invalid",
                "Event External Reference": None,
                "Event": row.get("event", "FAKE NIGHT: WHITE LIES"),
                "Event start date": row.get("start", NIGHT),
                "Pass Name": None,
                "No of items": 1,
                "Promo code": row.get("promo", False),
                "Total": row["total"],
                "Currency": "GBP",
                "Payment status": row.get("status", "Succeeded"),
                "Order void status": "No_order_items_void",
                "Time Slot (Venue Local)": None,
                "Timezone": "Europe/London",
            }
        )
    return pd.DataFrame(out)


def _at(day: int, hour: int = 12, minute: int = 0) -> str:
    return f"2024-09-{day:02d} {hour:02d}:{minute:02d}:00+00:00"


# --------------------------------------------------------------------------------------
# PII and the status filter
# --------------------------------------------------------------------------------------


def test_buyer_columns_never_leave_read_orders():
    orders = fixr.read_orders(_orders([{"total": 10.70, "at": _at(20)}]))
    assert set(orders.columns) == set(fixr.FIXR_COLUMNS.values())
    flat = orders.astype(str).to_string()
    assert "FAKE Buyer" not in flat and "example.invalid" not in flat


def test_adapter_output_is_canonical_and_allowlisted():
    raw = _orders([{"total": 10.70, "at": _at(20)}, {"total": 21.40, "at": _at(21)}])
    out = adapters.adapt_fixr(raw)
    assert set(adapters.TRANSACTION_REQUIRED) <= set(out.columns)
    assert set(out.columns) <= ALLOWED_COLUMNS | {"platform"}
    assert (out["platform"] == "fixr").all()


def test_wrong_shaped_export_is_refused():
    with pytest.raises(ValueError, match="ORDER export"):
        adapters.adapt_fixr(pd.DataFrame({"Order Ref": ["FAKE-ORD-001"]}))


def test_unknown_payment_status_stops_the_run():
    raw = _orders([{"total": 10.70, "at": _at(20), "status": "Pending"}])
    with pytest.raises(ValueError, match="unrecognised payment status"):
        fixr.read_orders(raw)


def test_disputed_dropped_partial_refund_kept():
    raw = _orders(
        [
            {"total": 10.70, "at": _at(20), "status": "Disputed"},
            {"total": 10.70, "at": _at(20, 13), "status": "Refundedpartially"},
            {"total": 10.70, "at": _at(20, 14)},
        ]
    )
    assert len(fixr.read_orders(raw)) == 2


# --------------------------------------------------------------------------------------
# Quantity
# --------------------------------------------------------------------------------------


def test_multiples_of_a_more_common_level_are_multi_ticket_orders():
    totals = pd.Series([10.70] * 6 + [21.40] * 2 + [32.10, 42.80])
    got = fixr.infer_units(totals)
    assert got["quantity"].tolist() == [1] * 6 + [2, 2, 3, 4]
    assert set(got["unit_price"]) == {10.70}


def test_a_level_bought_more_often_than_its_half_is_its_own_price():
    """£10 bought 10 times and £5 twice: £10 is a tier, not pairs of £5."""
    got = fixr.infer_units(pd.Series([5.00, 5.00] + [10.00] * 10))
    assert got["quantity"].tolist() == [1] * 12
    assert sorted(set(got["unit_price"])) == [5.00, 10.00]


def test_pairs_are_preferred_over_fours():
    """22.60 is 2 x 11.30 or 4 x 5.65. 11.30 is itself 2 x 5.65 here, so it is not a
    base, and 22.60 resolves against the only base there is."""
    got = fixr.infer_units(pd.Series([5.65] * 8 + [11.30] * 3 + [22.60]))
    assert got["quantity"].tolist() == [1] * 8 + [2] * 3 + [4]


def test_two_orders_at_an_exact_multiple_are_pairs_even_if_the_single_is_rarer():
    got = fixr.infer_units(pd.Series([10.70] * 5 + [12.29, 24.58, 24.58]))
    assert got["quantity"].tolist() == [1] * 6 + [2, 2]


def test_zero_total_is_one_comp():
    got = fixr.infer_units(pd.Series([0.0, 10.70, 10.70]))
    assert got.iloc[0].tolist() == [0.0, 1]


# --------------------------------------------------------------------------------------
# Tier
# --------------------------------------------------------------------------------------


def _tiered(rows: list[dict]) -> pd.DataFrame:
    return adapters.adapt_fixr(_orders(rows)).set_index("order_id")


def test_releases_numbered_by_first_sale_not_by_price():
    rows = (
        [{"total": 9.67, "at": _at(18, 10 + i)} for i in range(4)]
        + [{"total": 8.64, "at": _at(19, 10 + i)} for i in range(4)]  # cheaper, but later
        + [{"total": 10.70, "at": _at(20, 10 + i)} for i in range(4)]
    )
    tiers = _tiered(rows)
    by_price = tiers.groupby("price_paid")["tier_name"].first().to_dict()
    assert by_price == {9.67: "Release 1", 8.64: "Release 2", 10.70: "Release 3"}
    assert [tier_ordinal(by_price[p]) for p in (9.67, 8.64, 10.70)] == [0, 1, 2]


def test_promo_at_a_release_price_joins_it_and_otherwise_is_promo():
    rows = [{"total": 10.70, "at": _at(20, 10 + i)} for i in range(4)] + [
        {"total": 10.70, "at": _at(21), "promo": True},
        {"total": 9.67, "at": _at(21, 13), "promo": True},
        {"total": 19.34, "at": _at(21, 14), "promo": True},
    ]
    tiers = _tiered(rows)
    assert tiers.loc["FAKE-00004", "tier_name"] == "Release 1"
    assert tiers.loc["FAKE-00005", "tier_name"] == "Promo"
    assert tiers.loc["FAKE-00006", ["tier_name", "quantity", "price_paid"]].tolist() == [
        "Promo",
        2,
        9.67,
    ]
    assert tiers.loc["FAKE-00006", "promo_code"] == fixr.PROMO_FLAG


def test_small_levels_are_unclassified_and_zero_is_comp():
    rows = [{"total": 10.70, "at": _at(20, 10 + i)} for i in range(4)] + [
        {"total": 12.29, "at": _at(21)},
        {"total": 0.0, "at": _at(21, 13), "promo": True},
    ]
    tiers = _tiered(rows)
    assert tiers.loc["FAKE-00004", "tier_name"] == "Unclassified"
    assert tiers.loc["FAKE-00005", "tier_name"] == "Comp"


def test_a_package_priced_order_is_not_a_promo_ticket():
    rows = [{"total": 7.71, "at": _at(20, 10 + i)} for i in range(4)] + [
        {"total": 154.99, "at": _at(21), "promo": True},
    ]
    assert _tiered(rows).loc["FAKE-00004", "tier_name"] == "Unclassified"


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------


def test_same_name_on_two_nights_is_two_events_keyed_by_london_date():
    rows = [
        {"total": 10.70, "at": _at(1), "start": "2024-09-05 23:30:00+00:00"},  # 00:30 BST 6th
        {"total": 10.70, "at": _at(2), "start": NIGHT},
    ]
    keys = sorted(adapters.adapt_fixr(_orders(rows))["event_key"].unique())
    assert keys == ["2024-09-06 FAKE NIGHT: WHITE LIES", "2024-09-26 FAKE NIGHT: WHITE LIES"]


def test_friends_and_family_folds_into_the_main_event_of_the_night():
    rows = [{"total": 10.70, "at": _at(20, 10 + i)} for i in range(4)] + [
        {"total": 5.65, "at": _at(26), "event": "FAKE Friends & Family"},
        {
            "total": 5.65,
            "at": _at(26),
            "event": "FAKE Friends and Family",
            "start": "2024-10-03 21:30:00+00:00",
        },  # no main event that night
    ]
    out = adapters.adapt_fixr(_orders(rows)).set_index("order_id")
    assert out.loc["FAKE-00004", "event_key"] == "2024-09-26 FAKE NIGHT: WHITE LIES"
    assert out.loc["FAKE-00004", "tier_name"] == fixr.TIER_FRIENDS_FAMILY
    assert out.loc["FAKE-00005", "event_key"] == "2024-10-03 FAKE Friends and Family"


# --------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------


def test_diagnostics_count_tickets_and_carry_no_order_ids():
    raw = _orders(
        [{"total": 10.70, "at": _at(20, 10 + i)} for i in range(4)]
        + [{"total": 21.40, "at": _at(21)}, {"total": 10.70, "at": _at(21), "status": "Disputed"}]
    )
    tx = fixr.prepare(raw)
    d = fixr.diagnostics(raw, tx)
    assert d["tickets"] == 6 and d["orders_kept"] == 5 and d["multi_ticket_orders"] == 1
    assert d["per_event"][0]["revenue"] == pytest.approx(6 * 10.70)
    assert "FAKE-0000" not in str(d)
