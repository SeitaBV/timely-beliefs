import copy
import pickle
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import pytz
from sqlalchemy import String, cast, select

from timely_beliefs import (
    BeliefsDataFrame,
    BeliefSource,
    DBBeliefSource,
    DBSensor,
    DBTimedBelief,
    NominalDuration,
    Sensor,
    TimedBelief,
    format_iso_duration,
    parse_iso_duration,
)
from timely_beliefs.beliefs.probabilistic_utils import weighted_nan_mean
from timely_beliefs.beliefs.utils import initialize_index, resample_instantaneous_events
from timely_beliefs.nominal_duration import parse_postgres_interval
from timely_beliefs.tests import session
from timely_beliefs.utils import (
    add_resolution,
    parse_resolution,
    parse_timedelta_like,
    subtract_resolution,
)

TZ = "Europe/Amsterdam"
DAY = NominalDuration(days=1)
MONTH = NominalDuration(months=1)
HOUR = timedelta(hours=1)


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=TZ)


@pytest.mark.parametrize(
    "iso, postgres, duration",
    [
        ("PT0H", "00:00:00", timedelta(0)),
        ("PT15M", "00:15:00", timedelta(minutes=15)),
        ("PT0.5S", "00:00:00.5", timedelta(seconds=0.5)),
        ("PT24H", "24:00:00", timedelta(days=1)),
        ("PT36H", "36:00:00", timedelta(days=1.5)),
        ("P1D", "1 day", DAY),
        ("P7D", "7 days", NominalDuration(days=7)),
        ("P1M", "1 mon", MONTH),
        ("P14M", "1 year 2 mons", NominalDuration(months=14)),
        ("P1Y", "1 year", NominalDuration(months=12)),
        ("P1M1DT1H", "1 mon 1 day 01:00:00", NominalDuration(1, 1, HOUR)),
    ],
)
def test_parse_and_format(iso, postgres, duration):
    """Only durations with calendar units become a NominalDuration."""
    for parsed in (
        parse_iso_duration(iso),
        parse_postgres_interval(postgres),
        parse_resolution(iso),
    ):
        assert parsed == duration
        assert isinstance(parsed, NominalDuration) != isinstance(parsed, timedelta)
    assert format_iso_duration(duration) == iso


def test_nominal_duration_is_a_value():
    assert not isinstance(DAY, timedelta)
    for same in (
        copy.deepcopy(MONTH),
        pickle.loads(pickle.dumps(MONTH)),
        NominalDuration.from_isoformat("P1M"),
    ):
        assert same == MONTH and hash(same) == hash(MONTH)
    assert str(MONTH) == "P1M" and repr(MONTH) == "NominalDuration('P1M')"


@pytest.mark.parametrize(
    "a, b",
    [
        ("P1D", "PT24H"),
        ("P7D", "PT168H"),
        ("P1M", "P30D"),
        ("P1M", "PT720H"),
        ("P1Y", "P365D"),
    ],
)
def test_no_equality_of_different_units(a, b):
    a, b = parse_iso_duration(a), parse_iso_duration(b)
    assert a != b and b != a
    assert len({a, b}) == 2


@pytest.mark.parametrize(
    "text, pandas_text", [("P1D", "1D"), ("P1D", "D"), ("P7D", "7D")]
)
def test_parse_pandas_days(text, pandas_text):
    """Pandas also calls its calendar days D."""
    assert parse_resolution(pandas_text) == parse_iso_duration(text)
    assert parse_resolution(pd.offsets.Day(7)) == NominalDuration(days=7)


def test_timedelta_is_absolute():
    for resolution in (timedelta(days=1), pd.Timedelta("1D"), "PT24H", "24h"):
        parsed = parse_resolution(resolution)
        assert type(parsed) is timedelta and parsed == timedelta(hours=24)


def test_parse_weeks_as_days():
    assert parse_iso_duration("P2W") == NominalDuration(days=14)


def test_days_next_to_time_in_postgres_are_absolute():
    """The drivers write timedelta(hours=36) as '1 day 12:00:00', so that is how we should read it."""
    assert parse_postgres_interval("1 day 12:00:00") == timedelta(hours=36)


@pytest.mark.parametrize("text", ["", "P", "PT", "P1", "P1DT", "1 day", "P1H"])
def test_refuse_invalid_iso_duration(text):
    with pytest.raises(ValueError, match="ISO 8601"):
        parse_iso_duration(text)


@pytest.mark.parametrize("text", ["", "P1M", "0-1", "@ 1 mon"])
def test_refuse_other_interval_styles(text):
    with pytest.raises(ValueError, match="intervalstyle"):
        parse_postgres_interval(text)


def test_refuse_absolute_or_negative_nominal_duration():
    with pytest.raises(ValueError, match="timedelta"):
        NominalDuration(time=timedelta(hours=24))
    with pytest.raises(ValueError, match="timedelta"):
        NominalDuration.from_isoformat("PT24H")
    with pytest.raises(ValueError, match="negative"):
        NominalDuration(days=-1)


@pytest.mark.parametrize(
    "short, long",
    [
        ("PT0H", "P1D"),
        ("PT2H", "P1D"),
        ("PT22H", "P1D"),
        ("P1D", "PT26H"),
        ("P1D", "P2D"),
        ("P20D", "P1M"),
        ("P27D", "P1M"),
        ("P1M", "P32D"),
        ("P1M", "P1M1D"),
        ("P1Y", "P13M"),
        ("P1Y", "P367D"),
        ("P31D", "P2M"),
        ("P1D", "P1DT1H"),
        ("PT600H", "P1M"),
    ],
)
def test_certain_order(short, long):
    short, long = parse_iso_duration(short), parse_iso_duration(long)
    assert short < long and short <= long and long > short and long >= short
    assert not (short > long or short >= long or long < short or long <= short)
    assert min(long, short) == short


@pytest.mark.parametrize(
    "a, b",
    [
        ("P1D", "PT24H"),
        ("P1M", "P30D"),
        ("P2M", "P60D"),
        ("P1M", "PT720H"),
    ],
)
def test_uncertain_order(a, b):
    """Without a start, there is no telling which is longer. Given a start, there is."""
    a, b = parse_iso_duration(a), parse_iso_duration(b)
    for x, y in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="depends on when they start"):
            x < y
        with pytest.raises(ValueError, match="depends on when they start"):
            x > y


@pytest.mark.parametrize(
    "short, long",
    [
        ("PT23H", "P1D"),
        ("P1D", "PT25H"),
        ("P28D", "P1M"),
        ("P1M", "P31D"),
        ("P365D", "P1Y"),
    ],
)
def test_almost_certain_order(short, long):
    """For example, a month is never longer than 31 days, but it can be as long."""
    short, long = parse_iso_duration(short), parse_iso_duration(long)
    assert short <= long and long >= short
    assert not (short > long or long < short)
    with pytest.raises(ValueError, match="depends on when they start"):
        short < long
    with pytest.raises(ValueError, match="depends on when they start"):
        short >= long


def test_order_is_true_to_the_calendar():
    """Compare with the order of the ends for all starts in four years."""
    starts = pd.date_range("2023-01-01", "2027-01-01", tz=TZ)
    durations = [
        parse_iso_duration(iso)
        for iso in "P1D PT23H PT24H PT25H PT26H P28D P30D P31D PT672H P1M P1M1D P2M P59D P62D P1Y P365D P366D".split()
    ]
    ends = [starts + duration for duration in durations]
    n_certain = 0
    for a, ends_a in zip(durations, ends):
        for b, ends_b in zip(durations, ends):
            if not isinstance(a, NominalDuration) and not isinstance(
                b, NominalDuration
            ):
                continue
            try:
                shorter = a < b
            except ValueError:
                continue
            n_certain += 1
            assert (ends_a < ends_b).all() if shorter else (ends_a >= ends_b).all()
    assert n_certain > 100


def test_refuse_comparison_and_arithmetic_with_other_types():
    with pytest.raises(TypeError):
        DAY < 1
    with pytest.raises(TypeError):
        DAY / HOUR
    with pytest.raises(TypeError):
        HOUR - DAY
    with pytest.raises(TypeError):
        DAY + 1


@pytest.mark.parametrize(
    "iso, start, end, hours",
    [
        ("P1D", "2026-03-28", "2026-03-29", 24),
        ("P1D", "2026-03-29", "2026-03-30", 23),
        ("P1D", "2026-10-25", "2026-10-26", 25),
        ("P1M", "2026-02-01", "2026-03-01", 28 * 24),
        ("P1M", "2026-03-01", "2026-04-01", 31 * 24 - 1),
        ("P1Y", "2028-01-01", "2029-01-01", 366 * 24),
        ("P1M", "2026-01-31", "2026-02-28", 28 * 24),
        ("P1DT12H", "2026-03-29", "2026-03-30 12:00", 35),
    ],
)
def test_add_to_datetimes(iso, start, end, hours):
    """The calendar is that of the timezone of the datetime, for each kind of datetime."""
    duration = parse_iso_duration(iso)
    start, end = ts(start), ts(end)
    assert start + duration == duration + start == end
    assert duration.anchor(start) == timedelta(hours=hours)
    for tz in (start.tz, pytz.timezone(TZ)):
        dt = start.tz_convert(tz).to_pydatetime()
        assert type(dt + duration) is datetime
        assert pd.Timestamp(dt + duration) == end
    index = pd.DatetimeIndex([start, start])
    assert list(index + duration) == [end, end]
    assert list(pd.Series(index) + duration) == [end, end]
    assert list(duration.anchor(index)) == [timedelta(hours=hours)] * 2
    if iso != "P1M" or start.day == 1:
        assert end - duration == start
        assert list(index + duration - duration) == [start, start]
    # In UTC, days have no clock changes
    utc_start = pd.Timestamp("2026-03-29", tz="UTC")
    assert DAY.anchor(utc_start) == timedelta(hours=24)
    # In another timezone than that of the datetimes
    assert add_resolution(start.tz_convert("UTC"), duration, TZ) == end
    assert add_resolution(start.tz_convert("UTC"), duration, TZ).tz.utcoffset(
        None
    ) == timedelta(0)


def test_steps_into_a_clock_change():
    assert ts("2026-03-28 02:30") + DAY == ts("2026-03-29 03:30")
    second = pd.Timestamp("2026-10-25 02:30+01:00")
    assert ts("2026-10-24 02:30") + DAY == second


def test_arithmetic_with_durations():
    assert MONTH + DAY == NominalDuration(1, 1)
    assert DAY + HOUR == HOUR + DAY == NominalDuration(days=1, time=HOUR)
    assert 3 * MONTH == MONTH * 3 == parse_iso_duration("P3M")


def save_sensor(event_resolution, **kwargs) -> DBSensor:
    sensor = DBSensor(name="test", event_resolution=event_resolution, **kwargs)
    session.add(sensor)
    session.commit()  # also expires the sensor, so its attributes are loaded again
    return sensor


def stored_resolution(sensor: DBSensor) -> str:
    return session.scalar(
        select(cast(DBSensor.event_resolution, String)).filter_by(id=sensor.id)
    )


@pytest.mark.parametrize(
    "event_resolution, stored, loaded",
    [
        (timedelta(0), "00:00:00", timedelta(0)),
        (timedelta(minutes=15), "00:15:00", timedelta(minutes=15)),
        # A timedelta is absolute, also if it is a whole number of days
        (timedelta(days=1), "24:00:00", timedelta(hours=24)),
        (timedelta(hours=36), "36:00:00", timedelta(hours=36)),
        ("PT24H", "24:00:00", timedelta(hours=24)),
        (DAY, "1 day", DAY),
        ("P1D", "1 day", DAY),
        (MONTH, "1 mon", MONTH),
        ("P3M", "3 mons", NominalDuration(months=3)),
        ("P1Y", "1 year", NominalDuration(months=12)),
    ],
)
def test_load_resolution_from_database(db, event_resolution, stored, loaded):
    sensor = save_sensor(event_resolution)
    assert stored_resolution(sensor) == stored
    assert sensor.event_resolution == loaded
    # Also when selecting just the column, or its aliased version from a subquery
    subquery = select(DBSensor.event_resolution).subquery()
    for query in (select(DBSensor.event_resolution), select(subquery)):
        assert loaded in session.scalars(query).all()


def test_update_resolution(db):
    """Changing P1D into PT24H should reach the database."""
    sensor = save_sensor(DAY)
    sensor.event_resolution = timedelta(hours=24)
    session.commit()
    assert stored_resolution(sensor) == "24:00:00"
    sensor.event_resolution = timedelta(hours=24)
    assert not session.is_modified(sensor)


def test_refuse_to_save_days_next_to_time(db):
    """It would be loaded as 36 hours."""
    with pytest.raises(Exception, match="Cannot save P1DT12H"):
        save_sensor(parse_iso_duration("P1DT12H"))
    session.rollback()


@pytest.mark.parametrize(
    "resolution, other",
    [
        (DAY, timedelta(hours=24)),
        (timedelta(hours=24), DAY),
        (MONTH, NominalDuration(days=30)),
        (timedelta(minutes=15), timedelta(minutes=5)),
    ],
)
def test_filter_sensors_by_resolution(db, resolution, other):
    """For Postgres itself, a day equals 24 hours and a month equals 30 days."""
    column = DBSensor.event_resolution
    sensor_id = save_sensor(resolution).id

    def found(criterion) -> bool:
        return bool(
            session.scalars(
                select(DBSensor.id).filter_by(id=sensor_id).filter(criterion)
            ).all()
        )

    assert found(column == resolution) and not found(column == other)
    assert found(column != other) and not found(column != resolution)
    assert found(column.in_([other, resolution])) and not found(column.in_([other]))
    assert found(column.not_in([other])) and not found(column.in_([]))
    assert found(column > timedelta(0))


@pytest.mark.parametrize(
    "iso, start, end, expected",
    [
        ("P1D", "2026-03-29", "2026-03-31", ["2026-03-29", "2026-03-30"]),
        ("PT24H", "2026-03-29", "2026-03-31", ["2026-03-29", "2026-03-30 01:00"]),
        ("P1M", "2026-01-01", "2026-04-01", ["2026-01-01", "2026-02-01", "2026-03-01"]),
    ],
)
def test_step_through_the_calendar(iso, start, end, expected):
    tz = "Europe/Amsterdam"
    index = initialize_index(
        pd.Timestamp(start, tz=tz),
        pd.Timestamp(end, tz=tz),
        parse_iso_duration(iso),
    )
    assert list(index) == [pd.Timestamp(t, tz=tz) for t in expected]


@pytest.mark.parametrize("n_belief_times", [1, 2])  # each has its own code path
def test_downsample_to_calendar_months(n_belief_times):
    """Daily values that equal the number of their month should average to that number."""
    days = pd.date_range("2026-01-01", "2026-04-01", freq="D", tz="UTC")[:-1]
    source = BeliefSource("test")
    df = pd.concat(
        BeliefsDataFrame(
            pd.Series(days.month.astype(float), index=days),
            sensor=Sensor("daily", event_resolution=DAY),
            source=source,
            belief_time=pd.Timestamp("2026-05-01", tz="UTC") + i * timedelta(days=1),
        )
        for i in range(n_belief_times)
    )
    df = df.resample_events(NominalDuration.from_isoformat("P1M"))
    assert df.event_resolution == MONTH
    df = df.xs(df.lineage.belief_times[-1], level="belief_time")
    assert list(df["event_value"]) == [1, 2, 3]
    assert list(df.index.get_level_values("event_start")) == [
        pd.Timestamp(f"2026-{month:02}-01", tz="UTC") for month in (1, 2, 3)
    ]


def daily_beliefs(
    start: str, end: str, n_belief_times: int = 1, event_resolution=DAY, freq="D"
) -> BeliefsDataFrame:
    """Beliefs from start up to end, in Amsterdam time, with the number of the month as value."""
    tz = "Europe/Amsterdam"
    event_starts = pd.date_range(start, end, freq=freq, tz=tz)[:-1]
    source = BeliefSource("test")
    return pd.concat(
        BeliefsDataFrame(
            pd.Series(event_starts.month.astype(float), index=event_starts),
            sensor=Sensor("test", timezone=tz, event_resolution=event_resolution),
            source=source,
            belief_time=pd.Timestamp("2027-01-01", tz=tz) + i * timedelta(days=1),
        )
        for i in range(n_belief_times)
    )


@pytest.mark.parametrize("n_belief_times", [1, 2])  # each has its own code path
@pytest.mark.parametrize(
    "iso, expected",
    [
        ("P1M", ["2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01"]),
        ("P3M", ["2025-10-01", "2026-01-01"]),
        ("P1Y", ["2025-01-01", "2026-01-01"]),
    ],
)
def test_bins_start_with_the_calendar(iso, expected, n_belief_times):
    """Bins start with the calendar month, quarter or year, even if the data starts halfway."""
    df = daily_beliefs("2025-11-15", "2026-02-10", n_belief_times)
    df = df.resample_events(iso)
    assert df.event_resolution == parse_iso_duration(iso)
    df = df.xs(df.lineage.belief_times[-1], level="belief_time")
    assert list(df.index.get_level_values("event_start")) == [
        pd.Timestamp(t, tz="Europe/Amsterdam") for t in expected
    ]


@pytest.mark.parametrize("n_belief_times", [1, 2])
@pytest.mark.parametrize("iso", ["P3M", "P1Y"])
def test_mean_over_months_weighs_their_days(iso, n_belief_times):
    """The mean over months equals the mean over their days, although February is shorter than the other months.

    Also, a year is not a multiple of 30 days, but it is a multiple of a calendar month.
    """
    month = NominalDuration.from_isoformat("P1M")
    dates = "2025-01-01", "2026-01-01"
    months = daily_beliefs(*dates, n_belief_times, month, "MS")
    days = daily_beliefs(*dates, n_belief_times)
    result = months.resample_events(iso)["event_value"].tolist()
    assert result == pytest.approx(days.resample_events(iso)["event_value"].tolist())


@pytest.mark.parametrize("n_belief_times", [1, 2])
def test_mean_over_months_ignores_nan_values(n_belief_times):
    month = NominalDuration.from_isoformat("P1M")
    df = daily_beliefs("2025-01-01", "2025-07-01", n_belief_times, month, "MS")
    starts = df.index.get_level_values("event_start")
    df.loc[starts.month.isin([3, 4, 5, 6]), "event_value"] = float("nan")
    result = df.resample_events("P3M")["event_value"].tolist()
    assert result[:n_belief_times] == pytest.approx(
        [(1 * 31 + 2 * 28) / 59] * n_belief_times
    )
    assert all(pd.isna(result[n_belief_times:]))


@pytest.mark.parametrize("n_belief_times", [1, 2])
def test_sum_over_months_is_not_weighed(n_belief_times):
    month = NominalDuration.from_isoformat("P1M")
    df = daily_beliefs("2025-01-01", "2025-04-01", n_belief_times, month, "MS")
    if n_belief_times == 1:
        assert df.resample_events("P3M", method="sum")["event_value"].tolist() == [6]
    else:
        with pytest.raises(NotImplementedError):
            df.resample_events("P3M", method="sum")


def test_weighted_nan_mean():
    nan = float("nan")
    values = [[1, 2], [nan, 2], [nan, nan]]
    result = weighted_nan_mean(values, 1, weights=np.array([3, 1]))
    np.testing.assert_allclose(result, [1.25, 2, nan])


def test_mean_over_probabilistic_months_weighs_their_days():
    """Each of the four combinations of outcomes gets the weighted mean of its two values.

    Two belief times make this take the code path for probabilistic beliefs.
    """
    tz = "Europe/Amsterdam"
    starts = pd.DatetimeIndex(["2025-01-01", "2025-02-01"], tz=tz).repeat(2)
    beliefs = pd.DataFrame(
        {
            "event_start": starts,
            "belief_time": pd.Timestamp("2025-06-01", tz=tz),
            "source": BeliefSource("test"),
            "cumulative_probability": [0.5, 1] * 2,
            "event_value": [1.0, 2.0, 10.0, 20.0],
        }
    )
    later_beliefs = beliefs.assign(belief_time=pd.Timestamp("2025-06-02", tz=tz))
    df = BeliefsDataFrame(
        pd.concat([beliefs, later_beliefs]),
        sensor=Sensor(
            "test",
            timezone=tz,
            event_resolution=NominalDuration.from_isoformat("P1M"),
        ),
    )
    result = df.resample_events("P3M")
    assert result["event_value"].tolist() == pytest.approx(
        [(31 * jan + 28 * feb) / 59 for feb in (10, 20) for jan in (1, 2)] * 2
    )
    assert result.index.get_level_values(
        "cumulative_probability"
    ).tolist() == pytest.approx([0.25, 0.5, 0.75, 1] * 2)


def test_refuse_months_by_event_end():
    """An event that ends on 1 April would end up in the second quarter."""
    df = daily_beliefs("2026-01-01", "2026-06-01")
    df.index = df.index.set_levels(
        df.index.levels[0] + pd.DateOffset(days=1), level="event_start"
    ).rename({"event_start": "event_end"})
    with pytest.raises(NotImplementedError, match="by event_end"):
        df.resample_events("P3M")


def test_refuse_other_numbers_of_months():
    with pytest.raises(NotImplementedError, match="P2M"):
        daily_beliefs("2025-11-15", "2026-02-10").resample_events("P2M")


@pytest.mark.parametrize("n_belief_times", [1, 2])
@pytest.mark.parametrize("days", [7, 30])
def test_refuse_events_that_do_not_fit_in_months(days, n_belief_times):
    """Events of a week or 30 days can start in one month and end in another."""
    df = daily_beliefs(
        "2026-01-01",
        "2026-06-01",
        n_belief_times,
        NominalDuration(days=days),
        f"{days}D",
    )
    with pytest.raises(NotImplementedError, match=f"from P{days}D to P1M"):
        df.resample_events("P1M")


@pytest.mark.parametrize("a, b", [("P1D", "PT24H"), ("PT24H", "P1D")])
def test_resample_between_a_calendar_day_and_24_hours(a, b):
    """The two only differ on days with a clock change."""
    a, b = parse_iso_duration(a), parse_iso_duration(b)
    df = daily_beliefs("2026-03-20", "2026-03-28", event_resolution=a)
    resampled = df.resample_events(b)
    assert resampled.event_resolution == b
    pd.testing.assert_frame_equal(pd.DataFrame(resampled), pd.DataFrame(df))

    df = daily_beliefs("2026-03-28", "2026-03-31", event_resolution=a)
    with pytest.raises(NotImplementedError, match="Cannot resample from"):
        df.resample_events(b)


@pytest.mark.parametrize("n_belief_times", [1, 2])
@pytest.mark.parametrize(
    "start, end, n_events",
    [
        ("2026-03-28", "2026-03-31", 24 + 23 + 24),
        ("2026-10-24", "2026-10-27", 24 + 25 + 24),
    ],
)
def test_upsample_days_around_clock_change(start, end, n_events, n_belief_times):
    """Each hour gets the value of its own day, also if there are gaps between the days."""
    df = daily_beliefs(start, end, n_belief_times)
    df["event_value"] = df.index.get_level_values("event_start").day.astype(float)
    result = df.resample_events("PT1H")
    assert result.event_resolution == HOUR
    assert len(result) == n_events * n_belief_times
    starts = result.index.get_level_values("event_start")
    assert (result["event_value"] == starts.day).all()
    assert starts.unique().equals(
        pd.date_range(start, end, freq="1h", tz=TZ, name="event_start")[:-1]
    )
    # Without the middle day
    middle = df.index.get_level_values("event_start").unique()[1]
    with_gap = df.drop(middle, level="event_start").resample_events("PT1H")
    assert len(with_gap) == 48 * n_belief_times


def test_upsample_sum_of_days_and_months():
    """Splitting up a total keeps the total, also if days or months differ in length."""
    df = daily_beliefs("2026-03-28", "2026-03-31")
    for resolution in ("PT1H", "PT2H", "PT15M"):
        result = df.resample_events(resolution, method="sum")["event_value"]
        days = result.groupby(result.index.get_level_values("event_start").date)
        assert days.sum().tolist() == pytest.approx([3, 3, 3])
    months = daily_beliefs("2026-01-01", "2026-04-01", 1, MONTH, "MS")
    result = months.resample_events("P1D", method="sum")
    assert result.event_resolution == DAY
    assert len(result) == 90
    totals = result["event_value"].groupby(
        result.index.get_level_values("event_start").month
    )
    assert totals.sum().tolist() == pytest.approx([1, 2, 3])
    assert totals.first().tolist() == pytest.approx([1 / 31, 2 / 28, 3 / 31])


@pytest.mark.parametrize("keep_nan_values, n_events", [(True, 71), (False, 48)])
def test_upsample_days_with_nan_values(keep_nan_values, n_events):
    df = daily_beliefs("2026-03-28", "2026-03-31")
    df.iloc[1, 0] = float("nan")
    result = df.resample_events("PT1H", keep_nan_values=keep_nan_values)
    assert len(result) == n_events
    assert result["event_value"].count() == 48


def test_refuse_to_upsample_to_what_does_not_fit():
    months = daily_beliefs("2026-01-01", "2026-04-01", 1, MONTH, "MS")
    with pytest.raises(NotImplementedError, match="from P1M to P7D"):
        months.resample_events("P7D")


def test_months_of_24_hours():
    """Without clock changes, 24 hours are a day."""
    df = daily_beliefs("2026-01-01", "2026-03-01", event_resolution=timedelta(hours=24))
    assert df.resample_events("P1M")["event_value"].tolist() == [1, 2]


@pytest.mark.parametrize("days, n_events", [(DAY, 3), (MONTH, 1)])
def test_resample_instantaneous_events_by_calendar(days, n_events):
    index = pd.date_range(
        "2026-03-28", "2026-03-31", freq="1h", tz=TZ, name="event_start"
    )[:-1]
    df = pd.DataFrame({"event_value": index.day.astype(float)}, index=index)
    result = resample_instantaneous_events(df, days, method="max")
    assert len(result) == n_events
    assert result["event_value"].tolist() == ([28, 29, 30] if days == DAY else [30])


@pytest.mark.parametrize("index_tz", [TZ, "UTC"])
@pytest.mark.parametrize(
    "resolution, start, end",
    [
        (DAY, "2026-03-29", "2026-03-30"),
        (DAY, "2026-10-25", "2026-10-26"),
        (MONTH, "2026-02-01", "2026-03-01"),
        (MONTH, "2026-03-01", "2026-04-01"),
        (NominalDuration(months=12), "2024-01-01", "2025-01-01"),
    ],
)
def test_event_ends_and_knowledge_times(resolution, start, end, index_tz):
    """An event is known when it ends, by the calendar of the sensor, also if the event start is given in another timezone."""
    sensor = Sensor("test", timezone=TZ, event_resolution=resolution)
    source = BeliefSource("test")
    start, end = ts(start).tz_convert(index_tz), ts(end)
    assert sensor.knowledge_time(start) == end
    assert sensor.knowledge_horizon(start) == start - end
    belief = TimedBelief(sensor, source, 1, event_start=start, belief_horizon=HOUR)
    assert belief.event_end == belief.knowledge_time == end
    assert belief.belief_time == end - HOUR
    df = BeliefsDataFrame([belief])
    assert df.event_ends[0] == df.knowledge_times[0] == end
    assert df.belief_horizons[0] == HOUR
    assert df.event_time_window == (start, end)
    by_end = df.convert_index_from_event_start_to_end()
    by_end.index = by_end.index.rename("event_end", level=0)
    assert by_end.event_starts[0] == start
    back = df.convert_index_from_belief_time_to_horizon()
    assert back.index.get_level_values("belief_horizon")[0] == HOUR
    assert back.convert_index_from_belief_horizon_to_time().equals(df)


@pytest.mark.parametrize("n_belief_times", [1, 2])  # each has its own code path
@pytest.mark.parametrize(
    "resolution, freq, start, to",
    [
        (HOUR, "1h", "2026-03-28", "P1D"),
        (HOUR, "1h", "2026-03-30", "P1M"),
        (DAY, "D", "2026-03-20", "P7D"),
        (DAY, "D", "2026-03-20", "P1M"),
        (MONTH, "MS", "2025-10-01", "P3M"),
        (MONTH, "MS", "2025-10-01", "P1Y"),
        (MONTH, "MS", "2026-03-01", "P1D"),
        (MONTH, "MS", "2026-03-01", "PT1H"),
    ],
)
def test_resample_by_the_calendar_of_the_sensor(
    resolution, freq, start, to, n_belief_times
):
    """Whichever timezone the event starts are given in, days, months and years are those of the sensor."""
    end = "2026-05-01" if freq == "MS" else "2026-04-03"
    df = daily_beliefs(start, end, n_belief_times, resolution, freq)
    assert len(df)
    expected = df.resample_events(to)
    result = df.convert_timezone_of_event_timing_index("UTC").resample_events(to)
    assert str(result.index.get_level_values("event_start").tz) == "UTC"
    assert result.event_resolution == expected.event_resolution
    pd.testing.assert_frame_equal(
        result.convert_timezone_of_event_timing_index(TZ), expected, check_freq=False
    )


@pytest.mark.parametrize("n_belief_times", [1, 2])  # each has its own code path
@pytest.mark.parametrize("to, days", [("P1D", [27, 28, 29, 30]), ("P2D", [27, 29])])
def test_days_start_at_midnight(to, days, n_belief_times):
    """Also if the data starts later."""
    df = daily_beliefs("2026-03-27 06:00", "2026-03-31", n_belief_times, HOUR, "1h")
    df["event_value"] = df.event_starts.day.astype(float)
    result = df.resample_events(to)
    assert list(result.event_starts.unique()) == [ts(f"2026-03-{d}") for d in days]
    if to == "P1D":
        assert list(result["event_value"].unique()) == days


@pytest.mark.parametrize("method", ["asfreq", "first", "max"])
@pytest.mark.parametrize("to", [DAY, MONTH, 12 * MONTH])
def test_resample_instantaneous_events_by_the_calendar_of_the_sensor(to, method):
    df = daily_beliefs("2025-12-01", "2026-04-02", 1, timedelta(0), "1h")
    expected = resample_instantaneous_events(df, to, method)
    assert len(expected)
    result = resample_instantaneous_events(
        df.convert_timezone_of_event_timing_index("UTC"), to, method
    )
    assert str(result.index.get_level_values("event_start").tz) == "UTC"
    pd.testing.assert_frame_equal(
        result.convert_timezone_of_event_timing_index(TZ), expected, check_freq=False
    )


def test_initialize_index_with_iso_duration():
    index = initialize_index(ts("2026-01-01"), ts("2026-04-01"), "P1M")
    assert list(index) == [ts("2026-01-01"), ts("2026-02-01"), ts("2026-03-01")]


def test_subtract_resolution():
    ends = pd.DatetimeIndex([ts("2026-03-30"), ts("2026-04-01")])
    assert list(subtract_resolution(ends, DAY)) == [ts("2026-03-29"), ts("2026-03-31")]
    assert subtract_resolution(ends[0], DAY) == ts("2026-03-29")
    assert subtract_resolution(ends[0], timedelta(hours=24)) == ts("2026-03-28 23:00")
    assert list(subtract_resolution(pd.Series(ends), DAY)) == [
        ts("2026-03-29"),
        ts("2026-03-31"),
    ]


def save_beliefs(resolution, starts, **kwargs) -> DBSensor:
    """Save beliefs that were formed at the moment that their event ended."""
    sensor = save_sensor(resolution, timezone=TZ, **kwargs)
    source = DBBeliefSource("test")
    session.add(source)
    session.add_all(
        DBTimedBelief(
            sensor, source, i, event_start=ts(start), belief_horizon=timedelta(0)
        )
        for i, start in enumerate(starts)
    )
    session.commit()
    return sensor


MONTHS = ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]
DAYS = ["2026-03-28", "2026-03-29", "2026-03-30", "2026-03-31"]
SECOND = timedelta(seconds=1)


@pytest.mark.parametrize("resolution, starts", [(MONTH, MONTHS), (DAY, DAYS)])
def test_search_by_event_end(db, resolution, starts):
    """Search with bounds at, just before and just after the calendar end of each event."""
    sensor = save_beliefs(resolution, starts)

    def search(**filters) -> list[float]:
        df = DBTimedBelief.search_session(session, sensor, **filters)
        return df["event_value"].tolist()

    for i, start in enumerate(starts):
        end = ts(start) + resolution
        assert search(event_ends_before=end) == list(range(i + 1))
        assert search(event_ends_before=end - SECOND) == list(range(i))
        assert search(event_ends_after=end) == list(range(i + 1, 4))
        assert search(event_ends_after=end - SECOND) == list(range(i, 4))
        # Beliefs were formed when the events ended
        assert search(beliefs_before=end) == list(range(i + 1))
        assert search(beliefs_before=end - SECOND) == list(range(i))
        assert search(beliefs_after=end) == list(range(i, 4))
        assert search(beliefs_after=end + SECOND) == list(range(i + 1, 4))
        # Should not pick the next event, only to find that it was not known yet
        for most_recent in ("most_recent_only", "most_recent_events_only"):
            just_before_next_end = end + resolution - SECOND
            if i < 3:
                assert search(
                    beliefs_before=just_before_next_end, **{most_recent: True}
                ) == [i]


def test_search_sensors_in_different_timezones(db):
    """Sensors with the same resolution cannot share a query if their calendars differ."""
    sensors = [save_beliefs(DAY, ["2026-03-29"])]
    source = session.scalars(select(DBBeliefSource)).first()
    tokyo = save_sensor(DAY, timezone="Asia/Tokyo")
    session.add(
        DBTimedBelief(
            tokyo, source, 5, event_start=ts("2026-03-29"), belief_horizon=timedelta(0)
        )
    )
    session.commit()
    end = ts("2026-03-30")
    results = DBTimedBelief.search_session_multi(
        session, sensors + [tokyo], event_ends_before=end
    )
    assert [len(df) for df in results] == [1, 0]
    results = DBTimedBelief.search_session_multi(
        session, sensors + [tokyo], beliefs_before=end
    )
    assert [len(df) for df in results] == [1, 0]


@pytest.mark.parametrize("td", ["P1M", "P3M", "P1Y", "P1Y2M3DT4H"])
def test_months_are_no_fixed_time(td):
    """A belief horizon, for example, cannot be a month. Pandas would read P1M as 1 minute."""
    with pytest.raises(ValueError, match="not parse"):
        parse_timedelta_like(td)
    assert parse_timedelta_like("P1DT5M") == timedelta(days=1, minutes=5)
