from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import pytz
from sktime.forecasting.naive import NaiveForecaster

from timely_beliefs import BeliefsDataFrame, BeliefSource, Sensor, TimedBelief
from timely_beliefs.beliefs import utils as belief_utils
from timely_beliefs.examples import get_example_df


@pytest.mark.parametrize(
    "forecaster, forecast",
    [
        # by default, most recent belief by Source A about most recent event
        (None, 400),
        # mean value of most recent beliefs by Source A about previous events
        (NaiveForecaster(strategy="mean"), 250),
    ],
)
def test_form_single_belief(forecaster, forecast):
    df = get_example_df()
    print(df)
    df_in = df[df.index.get_level_values("source") == df.lineage.sources[0]]
    df_in = df_in.make_deterministic()
    df_in = belief_utils.select_most_recent_belief(df_in)
    df_in_copy = df_in.copy()
    source = BeliefSource("Source C")
    df_out = df_in.form_beliefs(
        belief_time=datetime(2000, 1, 1, 2, tzinfo=pytz.utc),
        source=source,
        event_start=datetime(2000, 1, 3, 13, tzinfo=pytz.utc),
        forecaster=forecaster,
    )

    # Operation should not affect original DataFrame
    pd.testing.assert_frame_equal(df_in, df_in_copy)

    # Check expected forecast
    assert len(df_out) == 1
    assert df_out.values[0] == forecast

    # Check concatenation
    df_concat_check = pd.concat([df_in, df_out])
    df_concat = df_in.form_beliefs(
        belief_time=datetime(2000, 1, 1, 2, tzinfo=pytz.utc),
        source=source,
        event_start=datetime(2000, 1, 3, 13, tzinfo=pytz.utc),
        forecaster=forecaster,
        concatenate=True,
    )
    assert len(df_concat) == len(df_in) + 1
    assert df_concat.values[-1] == forecast
    pd.testing.assert_frame_equal(df_concat, df_concat_check)


def test_form_nan_belief_on_empty_frame():
    """Check whether forming beliefs on an empty frame leads to NaN values for the requested event time window."""
    sensor = Sensor(
        name="Availability",
        unit="%",
        event_resolution=timedelta(hours=1),
    )
    df_in = BeliefsDataFrame(sensor=sensor)
    source = BeliefSource("Source C")
    df_out = df_in.form_beliefs(
        belief_time=datetime(2000, 1, 1, 2, tzinfo=pytz.utc),
        source=source,
        event_time_window=(
            datetime(2000, 1, 3, tzinfo=pytz.utc),
            datetime(2000, 1, 4, tzinfo=pytz.utc),
        ),
    )
    assert len(df_out) == len(df_in) + 24
    assert all(df_out.isnull())


def test_form_single_belief_across_dst_fallback():
    """The first 02:00 in Amsterdam should forecast only one of the two hours."""
    sensor = Sensor(name="Availability", unit="%", event_resolution=timedelta(hours=1))
    start = datetime(2026, 10, 25, 2, tzinfo=ZoneInfo("Europe/Amsterdam"))
    forecast = BeliefsDataFrame(sensor=sensor).form_beliefs(
        belief_time=datetime(2026, 10, 24, tzinfo=pytz.utc),
        source=BeliefSource("Source C"),
        event_start=start,
    )

    assert len(forecast) == 1
    actual = forecast.index.get_level_values("event_start")[0]
    assert actual.astimezone(pytz.utc) == datetime(2026, 10, 25, 0, tzinfo=pytz.utc)


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize(
    "start, resolution",
    [
        # the second 02:00 of the backward transition
        (datetime(2026, 10, 25, 2, fold=1), timedelta(hours=1)),
        # the last quarter-hour of the first 02:00 hour
        (datetime(2026, 10, 25, 2, 45), timedelta(minutes=15)),
        # the hour before the forward transition
        (datetime(2026, 3, 29, 1), timedelta(hours=1)),
        # a 25-hour day and a 23-hour day
        (datetime(2026, 10, 25), timedelta(days=1)),
        (datetime(2026, 3, 29), timedelta(days=1)),
    ],
)
def test_form_single_belief_around_dst_transitions(start, resolution, empty):
    """A single event start should give a single forecast, with and without data to forecast from."""
    start = start.replace(tzinfo=ZoneInfo("Europe/Amsterdam"))
    start_utc = start.astimezone(pytz.utc)
    belief_time = start_utc - timedelta(days=2)
    sensor = Sensor(name="Availability", unit="%", event_resolution=resolution)
    df = BeliefsDataFrame(sensor=sensor)
    if not empty:
        source = BeliefSource("Source A")
        df = BeliefsDataFrame(
            [
                TimedBelief(
                    sensor,
                    source,
                    value,
                    event_start=start_utc - timedelta(days=9) + value * resolution,
                    belief_time=belief_time,
                )
                for value in range(3)
            ]
        )
    forecast = df.form_beliefs(
        belief_time=belief_time, source=BeliefSource("Source C"), event_start=start
    )

    event_starts = forecast.index.get_level_values("event_start")
    assert [t.astimezone(pytz.utc) for t in event_starts] == [start_utc]


@pytest.mark.parametrize("tz", ["Europe/Amsterdam", "UTC"])
@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize(
    "resolution, freq, first, start, expected",
    [
        # the clock change is in the data
        ("P1D", "D", "2026-03-20", "2026-04-02", ["2026-04-02", "2026-04-03"]),
        # the clock change is in the forecast
        ("P1D", "D", "2026-03-20", "2026-03-29", ["2026-03-29", "2026-03-30"]),
        ("P1M", "MS", "2026-01-01", "2026-07-01", ["2026-07-01", "2026-08-01"]),
        (
            "P1Y",
            pd.offsets.YearBegin(),
            "2021-01-01",
            "2024-01-01",
            ["2024-01-01", "2025-01-01"],
        ),
    ],
)
def test_form_beliefs_by_the_calendar(
    resolution, freq, first, start, expected, empty, tz
):
    """Forecasts should follow the last event, and start with a day, month or year of the sensor."""
    amsterdam = "Europe/Amsterdam"
    sensor = Sensor("test", timezone=amsterdam, event_resolution=resolution)
    df = BeliefsDataFrame(sensor=sensor)
    event_starts = pd.date_range(first, start, freq=freq, tz=amsterdam)
    if not empty:
        event_starts = event_starts[:-1]
        df = BeliefsDataFrame(
            pd.Series(range(len(event_starts)), index=event_starts, dtype=float),
            sensor=sensor,
            source=BeliefSource("Source A"),
            belief_time=pd.Timestamp("2020-01-01", tz=tz),
        ).convert_timezone_of_event_timing_index(tz)
    start = pd.Timestamp(start, tz=amsterdam)
    forecast = df.form_beliefs(
        belief_time=pd.Timestamp("2020-01-02", tz=tz),
        source=BeliefSource("Source C"),
        event_time_window=(
            start.tz_convert(tz),
            (start + 2 * sensor.event_resolution).tz_convert(tz),
        ),
    )
    assert list(forecast.event_starts) == [
        pd.Timestamp(event_start, tz=amsterdam) for event_start in expected
    ]
    if empty:
        assert forecast["event_value"].isna().all()
    else:
        assert set(forecast["event_value"]) == {len(event_starts) - 1}
