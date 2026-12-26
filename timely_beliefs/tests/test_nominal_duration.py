import copy
import pickle
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from pytz import utc
from sqlalchemy import String, cast, literal, select

from timely_beliefs import (
    BeliefsDataFrame,
    BeliefSource,
    DBSensor,
    DBTimedBelief,
    NominalDuration,
    Sensor,
)
from timely_beliefs.beliefs.probabilistic_utils import weighted_nan_mean
from timely_beliefs.beliefs.utils import initialize_index
from timely_beliefs.tests import session
from timely_beliefs.utils import parse_resolution, parse_timedelta_like

DAY = timedelta(days=1)


@pytest.mark.parametrize(
    "iso, postgres, td, offset",
    [
        ("PT0H", "00:00:00", timedelta(0), timedelta(0)),
        ("PT15M", "00:15:00", timedelta(minutes=15), timedelta(minutes=15)),
        ("PT0.5S", "00:00:00.5", timedelta(seconds=0.5), timedelta(seconds=0.5)),
        ("PT24H", "24:00:00", DAY, DAY),
        ("PT36H", "36:00:00", 1.5 * DAY, 1.5 * DAY),
        ("P1D", "1 day", DAY, pd.offsets.Day(1)),
        ("P7D", "7 days", 7 * DAY, pd.offsets.Day(7)),
        ("P1M", "1 mon", 30 * DAY, pd.DateOffset(months=1)),
        ("P14M", "1 year 2 mons", 425 * DAY, pd.DateOffset(months=14)),
        ("P1Y", "1 year", 365 * DAY, pd.DateOffset(months=12)),
        (
            "P1M1DT1H",
            "1 mon 1 day 01:00:00",
            31 * DAY + timedelta(hours=1),
            pd.DateOffset(months=1, days=1, hours=1),
        ),
    ],
)
def test_nominal_duration(iso, postgres, td, offset):
    """Check that the notations agree, and that the duration is still usable as the timedelta that database drivers make of it."""
    duration = NominalDuration.from_isoformat(iso)
    assert duration.isoformat() == iso
    assert NominalDuration.from_postgres(postgres).parts == duration.parts
    assert duration == td and hash(duration) == hash(td)
    for result in (duration * 2, duration + td, -duration):
        assert not isinstance(result, NominalDuration)
    start = pd.Timestamp("2026-01-31", tz="Europe/Amsterdam")
    assert start + duration.to_offset() == start + offset
    for duplicate in (copy.deepcopy(duration), pickle.loads(pickle.dumps(duration))):
        assert duplicate.parts == duration.parts


def test_parse_weeks_as_days():
    assert NominalDuration.from_isoformat("P2W").parts == (0, 14, timedelta(0))


def test_days_next_to_time_are_fixed_time():
    """The drivers write timedelta(hours=36) as '1 day 12:00:00', so that is how we should read it."""
    duration = NominalDuration.from_postgres("1 day 12:00:00")
    assert duration.parts == (0, 0, timedelta(hours=36))


@pytest.mark.parametrize("text", ["", "P", "PT", "P1", "P1DT", "1 day", "P1H"])
def test_refuse_invalid_iso_duration(text):
    with pytest.raises(ValueError, match="ISO 8601"):
        NominalDuration.from_isoformat(text)


@pytest.mark.parametrize("text", ["", "P1M", "0-1", "@ 1 mon"])
def test_refuse_other_interval_styles(text):
    with pytest.raises(ValueError, match="intervalstyle"):
        NominalDuration.from_postgres(text)


def save_sensor(event_resolution) -> DBSensor:
    sensor = DBSensor(name="test", event_resolution=event_resolution)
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
        (timedelta(0), "00:00:00", "PT0H"),
        (timedelta(minutes=15), "00:15:00", "PT15M"),
        # A regular timedelta of whole days is written, and counted, as calendar days
        (timedelta(hours=24), "1 day", "P1D"),
        (timedelta(hours=36), "1 day 12:00:00", "PT36H"),
        (NominalDuration.from_isoformat("PT24H"), "24:00:00", "PT24H"),
        (NominalDuration.from_isoformat("P1D"), "1 day", "P1D"),
        (NominalDuration.from_isoformat("P1M"), "1 mon", "P1M"),
        (NominalDuration.from_isoformat("P1Y"), "1 year", "P1Y"),
        # Postgres itself parses strings
        ("P3M", "3 mons", "P3M"),
    ],
)
def test_load_resolution_from_database(db, event_resolution, stored, loaded):
    sensor = save_sensor(event_resolution)
    assert stored_resolution(sensor) == stored
    assert sensor.event_resolution.isoformat() == loaded
    # Also when selecting just the column, or its aliased version from a subquery
    subquery = select(DBSensor.event_resolution).subquery()
    for query in (select(DBSensor.event_resolution), select(subquery)):
        assert loaded in [
            resolution.isoformat() for resolution in session.scalars(query)
        ]


def test_update_resolution_to_an_equal_timedelta(db):
    """P1D and PT24H are equal as a timedelta, but changing one into the other should reach the database."""
    sensor = save_sensor(NominalDuration.from_isoformat("P1D"))
    sensor.event_resolution = NominalDuration.from_isoformat("PT24H")
    session.commit()
    assert stored_resolution(sensor) == "24:00:00"
    sensor.event_resolution = sensor.event_resolution
    assert not session.is_modified(sensor)


def test_use_resolution_in_queries(db):
    """The database still computes with the column as an interval."""
    month = NominalDuration.from_isoformat("P1M")
    sensor = save_sensor(month)
    column = DBSensor.event_resolution
    for criterion in (
        column == month,
        column == timedelta(days=30),
        column > timedelta(0),
        column.in_([month, timedelta(0)]),
    ):
        names = session.scalars(select(DBSensor.name).filter(criterion)).all()
        assert "test" in names
    february = datetime(2026, 2, 1)
    march = datetime(2026, 3, 1)
    assert session.scalar(select(column + february).filter_by(id=sensor.id)) == march
    assert (
        session.scalar(select(literal(march) - column).filter_by(id=sensor.id))
        == february
    )


def test_use_loaded_resolution_in_queries(db):
    """Outside of its own column, a loaded resolution is written like any other timedelta."""
    resolution = save_sensor(NominalDuration.from_isoformat("P1M")).event_resolution
    column = DBTimedBelief.event_start
    query = select(column).filter(
        column + resolution > datetime(2026, 1, 1, tzinfo=utc)
    )
    assert session.scalars(query).all() == []
    start = literal(datetime(2026, 1, 1))
    assert session.scalar(select(start + resolution)) == datetime(2026, 1, 31)
    assert session.scalar(select(start - resolution)) == datetime(2025, 12, 2)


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
        NominalDuration.from_isoformat(iso),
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
            belief_time=pd.Timestamp("2026-05-01", tz="UTC") + i * DAY,
        )
        for i in range(n_belief_times)
    )
    df = df.resample_events(NominalDuration.from_isoformat("P1M"))
    assert df.event_resolution.isoformat() == "P1M"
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
            belief_time=pd.Timestamp("2027-01-01", tz=tz) + i * DAY,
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
    assert df.event_resolution.isoformat() == iso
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
        "2026-01-01", "2026-06-01", n_belief_times, days * DAY, f"{days}D"
    )
    with pytest.raises(NotImplementedError, match=f"from P{days}D to P1M"):
        df.resample_events("P1M")


@pytest.mark.parametrize("a, b", [("P1D", "PT24H"), ("PT24H", "P1D")])
def test_resample_between_a_calendar_day_and_24_hours(a, b):
    """The two only differ on days with a clock change."""
    resolution = NominalDuration.from_isoformat(a)
    df = daily_beliefs("2026-03-20", "2026-03-28", event_resolution=resolution)
    resampled = df.resample_events(b)
    assert resampled.event_resolution.isoformat() == b
    pd.testing.assert_frame_equal(pd.DataFrame(resampled), pd.DataFrame(df))
    # A regular timedelta does not say which of the two it means
    assert df.resample_events(DAY).event_resolution.isoformat() == a

    df = daily_beliefs("2026-03-28", "2026-03-31", event_resolution=resolution)
    with pytest.raises(NotImplementedError, match=f"from {a} to {b}"):
        df.resample_events(b)


@pytest.mark.parametrize(
    "resolution, expected",
    [
        ("P1M", (1, 0, timedelta(0))),
        ("P1D", (0, 1, timedelta(0))),
        ("PT24H", (0, 0, DAY)),
        ("P1DT12H", (0, 0, 1.5 * DAY)),
    ],
)
def test_parse_resolution(resolution, expected):
    assert parse_resolution(resolution).parts == expected


@pytest.mark.parametrize("td", ["P1M", "P3M", "P1Y", "P1Y2M3DT4H"])
def test_months_are_no_fixed_time(td):
    """A belief horizon, for example, cannot be a month. Pandas would read P1M as 1 minute."""
    with pytest.raises(ValueError, match="not parse"):
        parse_timedelta_like(td)
    assert parse_timedelta_like("P1DT5M") == timedelta(days=1, minutes=5)
