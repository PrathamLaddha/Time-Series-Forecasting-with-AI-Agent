import numpy as np
import pandas as pd
import pytest

from inventory_agent.forecast import backtest, model, season
from inventory_agent.forecast.data import Data, day_types, disaster_days, on_sale, usual_sales
from inventory_agent.forecast.features import Features

DAYS = pd.date_range("2013-01-01", "2016-12-31", name="date")
SERIES = pd.MultiIndex.from_product([[1, 2, 3], ["DAIRY", "GRILL"]], names=["store_nbr", "family"])
STORES = pd.DataFrame(
    {
        "city": ["Quito", "Manta", "Quito"],
        "state": ["Pichincha", "Manabi", "Pichincha"],
        "type": ["A", "B", "A"],
        "cluster": [1, 2, 1],
    },
    index=pd.Index([1, 2, 3], name="store_nbr"),
)
HOLIDAYS = pd.DataFrame(
    [
        ["2016-04-16", "Event", "National", "Ecuador", "Terremoto Manabi", False],
        ["2016-08-10", "Holiday", "National", "Ecuador", "Primer Grito", True],
        ["2016-08-12", "Transfer", "National", "Ecuador", "Traslado Primer Grito", False],
        ["2016-11-02", "Holiday", "Local", "Manta", "Made up", False],
        ["2016-11-12", "Work Day", "National", "Ecuador", "Recupero", False],
    ],
    columns=["date", "type", "locale", "locale_name", "description", "transferred"],
).astype({"date": "datetime64[ns]"})


@pytest.fixture(scope="module")
def data():
    """Made-up sales: a yearly swing, busy weekends and some noise. GRILL has no season."""
    angle = 2 * np.pi * DAYS.day_of_year.to_numpy() / 365.25
    weekend = np.where(DAYS.day_of_week >= 5, 1.5, 1)
    noise = np.random.default_rng(0).normal(1, 0.05, (len(DAYS), len(SERIES)))
    size = np.array([100, 50, 200, 100, 300, 150])
    swing = np.where(SERIES.get_level_values("family") == "DAIRY", 0.4, 0)
    sales = np.exp(np.outer(np.sin(angle), swing)) * weekend[:, None] * size * noise
    sales = pd.DataFrame(sales, index=DAYS, columns=SERIES)
    return Data(sales, sales * 0, STORES, HOLIDAYS)


@pytest.fixture(scope="module")
def trained(data):
    return model.train(data)


def test_a_long_run_of_zeros_means_not_on_sale():
    sales = pd.DataFrame({"a": [0, 0, 5, 0, 0, 0, 0]})
    assert on_sale(sales, days=3)["a"].isna().tolist() == [True, True, *[False] * 3, True, True]


def test_holidays_apply_only_where_they_are_kept():
    kinds, events = day_types(HOLIDAYS, STORES, DAYS, SERIES)
    on = {day: kinds[DAYS.get_loc(day)].tolist() for day in HOLIDAYS["date"].astype(str)}
    assert on["2016-08-10"] == [0] * 6  # moved to the 12th
    assert on["2016-08-12"] == [1] * 6
    assert on["2016-11-02"] == [0, 0, 1, 1, 0, 0]  # Manta only
    assert on["2016-11-12"] == [2] * 6
    assert DAYS[events == 1].tolist() == disaster_days(HOLIDAYS).tolist()


def test_curve_finds_the_season_of_each_family(data):
    curves = season.fit(data.sales)
    assert curves["DAIRY"] == pytest.approx((0.4, 0), abs=0.02)
    assert curves["GRILL"] == pytest.approx((0, 0), abs=0.02)


def test_curve_survives_the_earthquake_days_that_are_left_out(data):
    days = pd.date_range("2016-04-16", "2016-05-16")
    quake = HOLIDAYS.iloc[[0] * len(days)].assign(date=days)
    sales = data.sales.copy()
    sales.loc[days] *= 3
    sales = usual_sales(Data(sales, data.promotions, STORES, quake))
    assert sales.loc[days].isna().all(axis=None)
    assert season.fit(sales)["DAIRY"] == pytest.approx((0.4, 0), abs=0.02)


def test_curve_ignores_sales_before_a_jump_and_needs_two_years_after_it(data):
    dairy = data.sales.columns.get_level_values("family") == "DAIRY"
    early, late = data.sales.copy(), data.sales.copy()
    early.loc[:"2014-06-30", dairy] /= 50
    late.loc[:"2015-06-30", dairy] /= 50
    assert season.fit(early)["DAIRY"] == pytest.approx((0.4, 0), abs=0.02)
    curves = season.fit(late)
    assert set(curves) == {"GRILL"}
    assert (season.factors(curves, DAYS, SERIES).loc[:, dairy] == 1).all(axis=None)


def test_inputs_use_nothing_after_the_origin(data):
    changed = Data(data.sales.copy(), data.promotions, STORES, HOLIDAYS)
    changed.sales.iloc[1001:] = 1e6
    ahead = np.repeat(np.arange(1, 93), 6)
    where = np.full(len(ahead), 1000), np.tile(np.arange(6), 92), ahead
    curves = {"DAIRY": (0.4, 0.0)}
    pd.testing.assert_frame_equal(
        Features(data, curves).build(*where), Features(changed, curves).build(*where)
    )


def test_inputs_are_what_they_say(data):
    row = Features(data, {}).build(np.array([1000]), np.array([2]), np.array([10])).iloc[0]
    sales = data.sales.iloc[:, 2]
    level = sales.iloc[973:1001].mean() + 0.1
    assert row["log_level"] == pytest.approx(np.log(level))
    assert row["week_to_level"] == pytest.approx(sales.iloc[994:1001].mean() / level)
    same_weekday = sales.iloc[[996, 989, 982, 975, 968, 961]].mean()
    assert row["weekday_to_level"] == pytest.approx(same_weekday / level)
    year_ago = sales.iloc[609:637].mean() + 0.1
    assert row["last_year_day"] == pytest.approx(sales.iloc[646] / year_ago)
    assert row["last_year_week"] == pytest.approx(sales.iloc[643:650].mean() / year_ago)
    assert row["day_of_week"] == DAYS[1010].day_of_week


def test_forecast_covers_what_was_asked(trained, data):
    result = model.forecast(trained, data, 30, store=2, family="DAIRY")
    assert len(result) == 30
    assert result["date"].min() == pd.Timestamp("2017-01-01")
    assert set(zip(result["store_nbr"], result["family"], strict=True)) == {(2, "DAIRY")}
    weekend = result["date"].dt.day_of_week >= 5
    ratio = result["sales"][weekend].mean() / result["sales"][~weekend].mean()
    assert ratio == pytest.approx(1.5, rel=0.1)
    assert len(model.forecast(trained, data, 92)) == 92 * 6


def test_forecast_refuses_what_it_cannot_do(trained, data):
    with pytest.raises(ValueError, match="1 to 92"):
        model.forecast(trained, data, 93)
    with pytest.raises(ValueError, match="No such store: 9"):
        model.forecast(trained, data, 7, store=9)
    with pytest.raises(ValueError, match="No such family: MILK. Use one of: DAIRY, GRILL"):
        model.forecast(trained, data, 7, family="MILK")


def test_a_family_that_a_store_stopped_selling_is_forecast_at_zero(trained, data):
    sales = data.sales.copy()
    sales.iloc[-120:, 0] = 0
    result = model.forecast(trained, Data(sales, data.promotions, STORES, HOLIDAYS), 7, store=1)
    totals = result.groupby("family")["sales"].sum()
    assert totals["DAIRY"] == 0 and totals["GRILL"] > 0


def test_backtest_never_trains_on_the_days_it_tests(data, monkeypatch):
    seen, forecasts = [], []
    real_train, real_predict = model.train, model.predict

    def train(known):
        seen.append(known.sales.index[-1])
        assert known.promotions.index[-1] == known.sales.index[-1]
        return real_train(known)

    def predict(trained, known, days):
        forecasts.append(known.sales.index[-1])
        return real_predict(trained, known, days)

    monkeypatch.setattr(model, "train", train)
    monkeypatch.setattr(model, "predict", predict)
    errors = backtest.run(data)
    assert seen == forecasts == sorted(seen)
    assert len(set(seen)) == backtest.STARTS
    assert seen[-1] == DAYS[-1] - pd.Timedelta(days=90)
    assert backtest.beats_last_week(errors)
    assert "First 90 days" in backtest.describe(errors)


def test_backtest_measures_error_as_a_share_of_sales(data, monkeypatch):
    flat = Data(data.sales * 0 + 100, data.promotions, STORES, HOLIDAYS)
    guess = np.where(np.arange(90) % 2, 110.0, 90.0)[:, None] * np.ones(6)
    monkeypatch.setattr(model, "train", lambda known: None)
    monkeypatch.setattr(model, "predict", lambda *_: pd.DataFrame(guess))
    row = backtest.run(flat).set_index("days").loc[28]
    assert row["daily_model"] == pytest.approx(0.10)
    assert row["total_model"] == 0  # the misses cancel out
    assert row["daily_last_week"] == row["total_four_weeks"] == 0


def test_newest_saved_model_is_used_and_predicts_the_same(trained, data, tmp_path):
    (tmp_path / "from-an-earlier-version").mkdir()
    (tmp_path / "from-an-earlier-version" / "info.json").write_text("{}")
    with pytest.raises(ValueError, match="No trained model"):
        model.load_latest(tmp_path)
    errors = pd.DataFrame([{"days": 7, "daily_model": 0.2}])
    model.save(trained, data.until(DAYS[-2]), errors, tmp_path)
    model.save(trained, data, errors, tmp_path)
    loaded, info = model.load_latest(tmp_path)
    assert (info.data_until, info.errors[0]["days"]) == ("2016-12-31", 7)
    pd.testing.assert_frame_equal(
        model.forecast(loaded, data, 28), model.forecast(trained, data, 28)
    )
