"""Offline review of fictional private receipts."""

import json
import runpy
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

from horizon_five.data.actions import Event

CLI = Path(__file__).resolve().parents[1] / "examples" / "review_actions.py"
review = runpy.run_path(str(CLI))


@pytest.mark.parametrize(
    ("cash", "reason"),
    [
        ([], "NO_JANUARY_ROWS"),
        ([8], "ONE_COMPONENT_ONLY"),
        ([67], "ONE_COMPONENT_ONLY"),
        ([67, 8], "BOTH_COMPONENTS"),
        ([75], "TOTAL_ONLY"),
        ([9, 66], "CASH_MISMATCH"),
        ([8, 67, 75], "EXTRA_PAYMENTS"),
        ([8, 8], "REPEATED_AMOUNT"),
    ],
)
def test_amounts(cash, reason):
    events = tuple(
        Event("dividend", date(2023, 1, 16), None, None, True, Decimal(x), None) for x in cash
    )
    assert reason in review["explain"](events)


def test_dates():
    d = date(2023, 1, 12)
    e = Event("dividend", d, d, d, True, Decimal(8), "1:1")
    assert review["explain"]((e,)) == [
        "EFFECTIVE_DATE_MISMATCH",
        "RECORD_DATE_MISMATCH",
        "ANNOUNCEMENT_DATE_MISMATCH",
        "UNEXPECTED_RATIO",
        "ONE_COMPONENT_ONLY",
    ]
    assert "NO_DIVIDEND" in review["explain"]((Event("split", d, None, None, False, None, "2:1"),))


def test_offline_selection_and_integrity(tmp_path, capsys):
    main = runpy.run_path(str(CLI))["main"]
    main.__globals__["ROOT"] = tmp_path
    assert main() == 1
    for day in (2, 1):
        events = (
            [
                dict(
                    kind="dividend",
                    effective="2023-01-16",
                    record=None,
                    announced=None,
                    explicit_ex=True,
                    cash="67",
                    reported_ratio=None,
                )
            ]
            if day == 2
            else []
        )
        data = dict(
            schema="january-actions-v1",
            filter=["2023-01-01", "2023-01-31"],
            securities={"TCS": {"isin": "INE467B01029", "events": events}},
        )

        def encode(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()

        receipt = dict(
            content=data,
            content_sha256=sha256(encode(data)).hexdigest(),
            observed_at=f"2026-01-0{day}T00:00:00+00:00",
            reference="NSE/FAOP/55205",
            tcs_match="review",
        )
        raw = encode(receipt)
        path = tmp_path / (sha256(raw).hexdigest() + ".json")
        path.write_bytes(raw)
    assert main() == 0
    assert "ONE_COMPONENT_ONLY" in capsys.readouterr().out
    path.write_bytes(b"private-string")
    assert main() == 1
    assert "private-string" not in capsys.readouterr().out
