import numpy as np
import pandas as pd
import pytest

from inventory_agent.forecast import backtest, model, season
from inventory_agent.forecast.features import FEATURES, build, same_as_last_week
from inventory_agent.forecast.history import to_categories, to_history

CATEGORIES = pd.Series({"A": "Milk", "B": "Milk", "C": "Milk"})


@pytest.fixture(scope="module")
def trained(history):
    return model.train(history, CATEGORIES)


def test_history_starts_at_first_sale_and_counts_negatives_as_zero():
    rows = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-03", "2024-01-03"],
            "sku": ["A", "A", "A", "B"],
            "units_sold": [10, -4, 5, 7],
        }
    )
    history = to_history(rows)
    assert history["A"].tolist()[0] == 10
    assert history["B"].isna().tolist() == [True, True, False]
    assert np.isnan(history.loc["2024-01-02", "A"])  # a missing day is unknown, not zero


def test_inputs_do_not_change_when_the_future_does(history):
    origin = pd.DatetimeIndex(["2024-03-01"])
    changed = history.copy()
    changed.loc["2024-03-02":] = 1e6
    rows, rows_changed = (build(h, origin, range(1, 93)) for h in (history, changed))
    pd.testing.assert_frame_equal(rows, rows_changed)
    assert "units_sold" not in FEATURES


def test_inputs_are_the_averages_they_say(history):
    rows = build(history, pd.DatetimeIndex(["2024-03-01"]), range(1, 11))
    row = rows[(rows["sku"] == "A") & (rows["days_ahead"] == 10)].iloc[0]
    assert row["date"] == pd.Timestamp("2024-03-11")
    assert row["mean_7"] == pytest.approx(history.loc["2024-02-24":"2024-03-01", "A"].mean())
    # 364 days before 11 March 2024 is 13 March 2023.
    around = history.loc["2023-02-27":"2023-03-27", "A"]
    assert len(around) == 29
    assert row["same_season_last_year"] == pytest.approx(around.mean())


def test_curve_finds_the_season_and_is_flat_without_a_full_year(history):
    categories = pd.Series({**CATEGORIES, "C": "Juice"})
    curves = season.fit(history.loc[:"2023-06-30"], categories)
    assert set(curves) == {"Milk"}  # C, the only juice, has been on sale for six months
    dates = pd.DatetimeIndex(["2024-04-01", "2024-10-01"])
    factors = season.factors(curves, categories, dates, history.columns)
    # The made-up season swings from 1.4 in spring to 0.6 in autumn.
    assert factors["A"].iloc[0] / factors["A"].iloc[1] == pytest.approx(1.4 / 0.6, rel=0.1)
    assert factors["C"].tolist() == [1, 1]


def test_forecast_follows_the_season(trained, history):
    result = model.forecast(trained, history, CATEGORIES, 92, ["B"]).set_index("date")["units"]
    assert result.loc["2024-07"].mean() == pytest.approx(195, rel=0.1)
    assert result.loc["2024-09"].mean() == pytest.approx(126, rel=0.1)


def test_latest_category_wins():
    rows = pd.DataFrame(
        {"date": ["2024-01-02", "2024-01-01"], "sku": ["A", "A"], "category": ["Milk", "Juice"]}
    )
    assert to_categories(rows).to_dict() == {"A": "Milk"}


def test_model_from_an_older_version_is_refused(trained, history, tmp_path):
    path = model.save(trained, history, pd.DataFrame(), tmp_path)
    (path / "season.json").unlink()
    with pytest.raises(ValueError, match="older version"):
        model.load_latest(tmp_path)


def test_baseline_repeats_the_last_known_week(history):
    rows = build(history, history.index[-1:], range(1, 16))
    a = rows["sku"] == "A"
    last_week = history["A"].tolist()[-7:]
    assert same_as_last_week(history, rows)[a].tolist() == [*last_week, *last_week, last_week[0]]


def test_forecast_covers_the_days_asked_for(trained, history):
    result = model.forecast(trained, history, CATEGORIES, 30, ["B"])
    assert (len(result), set(result["sku"])) == (30, {"B"})
    assert result["date"].min() == pd.Timestamp("2024-07-01")
    assert result["units"].mean() == pytest.approx(200, rel=0.15)


def test_forecast_refuses_what_it_cannot_do(trained, history):
    with pytest.raises(ValueError, match="1 to 92"):
        model.forecast(trained, history, CATEGORIES, 93)
    with pytest.raises(ValueError, match="No such product: NOPE"):
        model.forecast(trained, history, CATEGORIES, 7, ["NOPE"])
    new = history.copy()
    new.loc[:"2024-06-25", "C"] = np.nan
    with pytest.raises(ValueError, match="Not enough recent sales to forecast: C"):
        model.forecast(trained, new, CATEGORIES, 7, ["C"])
    assert set(model.forecast(trained, new, CATEGORIES, 7)["sku"]) == {"A", "B"}


def test_backtest_never_trains_on_the_days_it_tests(history, monkeypatch):
    seen = []
    real_train = model.train
    monkeypatch.setattr(
        model,
        "train",
        lambda known, categories: seen.append(known.index[-1]) or real_train(known, categories),
    )
    tests = backtest.run(history, CATEGORIES)
    assert seen == sorted(tests["origin"].unique())
    assert (tests["date"] > tests["origin"]).all()
    assert len(seen) == backtest.STARTS
    assert backtest.beats_last_week(backtest.summarise(tests))


def test_summary_measures_error_as_a_share_of_sales():
    tests = pd.DataFrame(
        {
            "origin": pd.Timestamp("2024-01-01"),
            "sku": "A",
            "days_ahead": [1, 2],
            "sold": [100, 100],
            "model": [90, 110],
            "last_week": [80, 80],
            "mean_28": [100, 100],
        }
    )
    first = backtest.summarise(tests).iloc[0]
    assert first["daily_model"] == pytest.approx(0.10)
    assert first["total_model"] == 0  # the two misses cancel out
    assert first["total_last_week"] == pytest.approx(0.20)


def test_newest_saved_model_is_used_and_predicts_the_same(trained, history, tmp_path):
    with pytest.raises(ValueError, match="No trained model"):
        model.load_latest(tmp_path)
    errors = pd.DataFrame([{"days": 7, "daily_model": 0.2}])
    model.save(trained, history.iloc[:-1], errors, tmp_path)
    model.save(trained, history, errors, tmp_path)
    loaded, info = model.load_latest(tmp_path)
    assert (info.data_until, info.errors[0]["days"]) == ("2024-06-30", 7)
    pd.testing.assert_frame_equal(
        model.forecast(loaded, history, CATEGORIES, 28),
        model.forecast(trained, history, CATEGORIES, 28),
    )
