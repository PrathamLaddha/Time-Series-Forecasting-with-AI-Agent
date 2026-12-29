import pytest

from inventory_agent.ingest import fmcg_csv
from inventory_agent.ingest.checks import check


def test_good_rows_all_pass(raw):
    checked = check(raw)
    assert len(checked.good) == len(raw) == 24
    assert checked.rejected.empty
    assert checked.negatives == {}


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("date", "01/02/2024"),
        ("date", None),
        ("sku", " "),
        ("sku", None),
        ("sku", "X" * 33),
        ("units_sold", "five"),
        ("units_sold", "1.5"),
        ("units_sold", "inf"),
        ("units_sold", "99999999999"),
        ("price_unit", "-1"),
        ("promotion_flag", "2"),
        ("delivery_days", "-1"),
    ],
)
def test_bad_value_rejects_only_its_row(raw, column, value):
    raw.loc[4, column] = value
    checked = check(raw)
    assert list(checked.rejected.index) == [4]
    assert checked.rejected.loc[4, "reason"] == f"bad {column}"
    assert len(checked.good) == 23


def test_negatives_are_kept_and_counted(raw):
    raw.loc[0, "stock_available"] = "-12"
    raw.loc[[1, 2], "units_sold"] = "-25"
    checked = check(raw)
    assert len(checked.good) == 24
    assert checked.negatives == {"units_sold": 2, "stock_available": 1}


def test_repeated_key_is_refused_even_in_another_case(raw):
    raw.loc[1, "channel"] = "RETAIL"
    with pytest.raises(ValueError, match="2 rows share .*nothing was loaded"):
        check(raw)


def test_missing_column_is_named(raw, write_csv):
    path = write_csv(raw.drop(columns="region"))
    with pytest.raises(ValueError, match="no column named: region"):
        fmcg_csv.read(path)
