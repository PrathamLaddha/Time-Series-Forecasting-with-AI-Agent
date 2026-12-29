import pandas as pd
import pytest

from inventory_agent.ingest.checks import check, refuse_duplicates
from inventory_agent.ingest.files import SOURCE_FILES, read

SOURCES = {source.name: source for source in SOURCE_FILES}


def load(folder, name):
    return pd.concat(read(folder / name, SOURCES[name]), ignore_index=True)


@pytest.mark.parametrize("name", SOURCES)
def test_every_file_passes(folder, name):
    good, rejected = check(load(folder, name), SOURCES[name])
    assert len(good) and rejected.empty
    refuse_duplicates(good, SOURCES[name])


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("date", "14/08/2017"),
        ("store_nbr", "1.5"),
        ("family", " "),
        ("family", "x" * 65),
        ("sales", "-1"),
        ("sales", ""),
        ("sales", "inf"),
        ("onpromotion", "?"),
        ("onpromotion", "99999999999"),
    ],
)
def test_bad_value_rejects_only_its_row(folder, column, value):
    raw = load(folder, "train.csv")
    raw.loc[4, column] = value
    good, rejected = check(raw, SOURCES["train.csv"])
    assert list(rejected.index) == [4]
    assert rejected.loc[4, "reason"] == f"bad {column}"
    assert len(good) == 7


def test_values_are_typed(folder):
    sales, _ = check(load(folder, "train.csv"), SOURCES["train.csv"])
    assert sales["sales"].tolist()[:3] == [10, 2.656, 30]
    holidays, _ = check(load(folder, "holidays_events.csv"), SOURCES["holidays_events.csv"])
    assert holidays["transferred"].tolist() == [True, False]
    oil, _ = check(load(folder, "oil.csv"), SOURCES["oil.csv"])
    assert oil["price"].isna().tolist() == [True, False]


def test_repeated_key_is_refused_even_in_another_case(folder):
    source = SOURCES["train.csv"]
    raw = load(folder, "train.csv")
    raw.loc[1, "family"] = "dairy"
    good, _ = check(raw, source)
    with pytest.raises(ValueError, match="2 rows share .*not loaded"):
        refuse_duplicates(good, source)


def test_missing_column_is_named(folder):
    (folder / "stores.csv").write_text("store_nbr,city\n1,Quito\n")
    with pytest.raises(ValueError, match="no column named: state, type, cluster"):
        load(folder, "stores.csv")
