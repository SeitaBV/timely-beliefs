import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from pytz import utc

import timely_beliefs as tb
from timely_beliefs import BeliefSource, Sensor, TimedBelief, utils
from timely_beliefs.sensors.func_store.knowledge_horizons import (
    at_date,
    ex_ante,
    x_days_ago_at_y_oclock,
)
from timely_beliefs.tests.utils import AMS, BOUND_REPRESENTATIONS, as_bound


@pytest.fixture(scope="function")
def day_ahead_belief_about_instantaneous_event(
    instantaneous_sensor: Sensor, test_source_a: BeliefSource
):
    """Define day-ahead belief about an instantaneous event."""
    return TimedBelief(
        source=test_source_a,
        sensor=instantaneous_sensor,
        event_value=1,
        belief_time=datetime(2018, 1, 1, 15, tzinfo=utc),
        event_time=datetime(2018, 1, 2, 0, tzinfo=utc),
    )


@pytest.fixture(scope="function")
def day_ahead_belief_about_time_slot_event(
    time_slot_sensor: Sensor, test_source_a: BeliefSource
):
    """Define day-ahead belief about a time slot event."""
    return TimedBelief(
        source=test_source_a,
        sensor=time_slot_sensor,
        event_value=1,
        belief_time=datetime(2018, 1, 1, 15, tzinfo=utc),
        event_start=datetime(2018, 1, 2, 0, tzinfo=utc),
    )


@pytest.fixture(scope="function")
def day_ahead_belief_about_ex_ante_economical_event(
    ex_ante_economics_sensor: Sensor, test_source_a: BeliefSource
):
    """Define day-ahead belief about an ex-ante economical event."""
    return TimedBelief(
        source=test_source_a,
        sensor=ex_ante_economics_sensor,
        event_value=1,
        belief_time=datetime(2018, 1, 1, 15, tzinfo=utc),
        event_start=datetime(2018, 1, 2, 0, tzinfo=utc),
    )


def test_day_ahead_instantaneous_event_belief(
    day_ahead_belief_about_instantaneous_event: TimedBelief,
):
    assert (
        day_ahead_belief_about_instantaneous_event.event_start
        == day_ahead_belief_about_instantaneous_event.event_end
    )
    assert day_ahead_belief_about_instantaneous_event.belief_horizon == timedelta(
        hours=9
    )


def test_day_ahead_belief_about_time_slot_event(
    day_ahead_belief_about_time_slot_event: TimedBelief,
):
    assert (
        day_ahead_belief_about_time_slot_event.event_start
        < day_ahead_belief_about_time_slot_event.event_end
    )
    assert (
        day_ahead_belief_about_time_slot_event.belief_horizon
        == timedelta(hours=9) + day_ahead_belief_about_time_slot_event.event_resolution
    )


def test_day_ahead_belief_about_ex_ante_economical_event(
    day_ahead_belief_about_ex_ante_economical_event: TimedBelief,
):
    assert day_ahead_belief_about_ex_ante_economical_event.knowledge_time == datetime(
        2018, 1, 1, 11, tzinfo=utc
    )
    assert day_ahead_belief_about_ex_ante_economical_event.belief_horizon == -timedelta(
        hours=4
    )
    assert day_ahead_belief_about_ex_ante_economical_event.belief_horizon == timedelta(
        hours=9
    ) - day_ahead_belief_about_ex_ante_economical_event.sensor.knowledge_horizon(
        day_ahead_belief_about_ex_ante_economical_event.event_start
    )


def create_sensor(kind: str) -> Sensor:
    """Sensors that differ in when their events can be known."""
    if kind == "instantaneous":
        # Known at the time of the event
        return Sensor(name=kind, event_resolution=timedelta(0))
    if kind == "ex-post":
        # Known once the hour ends
        return Sensor(name=kind, event_resolution=timedelta(hours=1))
    if kind == "day-ahead":
        # Known 24 hours before the hour starts
        return Sensor(
            name=kind,
            event_resolution=timedelta(hours=1),
            knowledge_horizon=(ex_ante, dict(ex_ante_horizon=timedelta(days=1))),
        )
    if kind == "at date":
        # Known since a fixed time: 2026-10-24 12:00+02:00
        return Sensor(
            name=kind,
            event_resolution=timedelta(hours=1),
            knowledge_horizon=(
                at_date,
                dict(knowledge_time=datetime(2026, 10, 24, 10, tzinfo=utc)),
            ),
        )
    if kind == "previous day at noon":
        # Known since noon (local time) on the previous day
        return Sensor(
            name=kind,
            event_resolution=timedelta(hours=1),
            knowledge_horizon=(x_days_ago_at_y_oclock, dict(x=1, y=12, z=AMS)),
        )
    raise NotImplementedError(kind)


@pytest.mark.parametrize("belief_time_in_utc", [False, True])
@pytest.mark.parametrize("representation", BOUND_REPRESENTATIONS)
@pytest.mark.parametrize(
    "sensor_kind, event_start, belief_time, knowledge_time",
    [
        # The clocks go back (Europe/Amsterdam, 2026-10-25 01:00Z): event at 12:00+01:00, belief the day before at 12:00+02:00
        pytest.param(
            "instantaneous",
            datetime(2026, 10, 25, 11, tzinfo=utc),
            datetime(2026, 10, 24, 10, tzinfo=utc),
            datetime(2026, 10, 25, 11, tzinfo=utc),
            id="autumn, instantaneous",
        ),
        pytest.param(
            "day-ahead",
            datetime(2026, 10, 25, 11, tzinfo=utc),
            datetime(2026, 10, 24, 10, tzinfo=utc),
            datetime(2026, 10, 24, 11, tzinfo=utc),
            id="autumn, day-ahead",
        ),
        pytest.param(
            "at date",
            datetime(2026, 10, 25, 11, tzinfo=utc),
            datetime(2026, 10, 24, 9, tzinfo=utc),
            datetime(2026, 10, 24, 10, tzinfo=utc),
            id="autumn, at date",
        ),
        pytest.param(
            "previous day at noon",
            datetime(2026, 10, 25, 11, tzinfo=utc),
            datetime(2026, 10, 24, 9, tzinfo=utc),
            datetime(2026, 10, 24, 10, tzinfo=utc),
            id="autumn, previous day at noon",
        ),
        # The event starts at 02:00+02:00 and ends an hour later, at 02:00+01:00 (the repeated hour)
        pytest.param(
            "ex-post",
            datetime(2026, 10, 25, 0, tzinfo=utc),
            datetime(2026, 10, 24, 22, tzinfo=utc),
            datetime(2026, 10, 25, 1, tzinfo=utc),
            id="autumn, ex-post",
        ),
        # The clocks go forward (2026-03-29 01:00Z): event at 12:00+02:00, belief the day before at 12:00+01:00
        pytest.param(
            "instantaneous",
            datetime(2026, 3, 29, 10, tzinfo=utc),
            datetime(2026, 3, 28, 11, tzinfo=utc),
            datetime(2026, 3, 29, 10, tzinfo=utc),
            id="spring, instantaneous",
        ),
        pytest.param(
            "day-ahead",
            datetime(2026, 3, 29, 10, tzinfo=utc),
            datetime(2026, 3, 28, 11, tzinfo=utc),
            datetime(2026, 3, 28, 10, tzinfo=utc),
            id="spring, day-ahead",
        ),
        # The event starts at 01:00+01:00 and ends an hour later, at 03:00+02:00 (the skipped hour)
        pytest.param(
            "ex-post",
            datetime(2026, 3, 29, 0, tzinfo=utc),
            datetime(2026, 3, 28, 22, tzinfo=utc),
            datetime(2026, 3, 29, 1, tzinfo=utc),
            id="spring, ex-post",
        ),
    ],
)
def test_belief_timing_across_dst_transition(
    sensor_kind: str,
    event_start: datetime,
    belief_time: datetime,
    knowledge_time: datetime,
    representation: str,
    belief_time_in_utc: bool,
):
    """A belief's timing is absolute, however the timezone of its event start and belief time is expressed.

    The times are given in UTC here, and passed to the belief in each of the representations.
    For a zoneinfo timezone (the default of a pd.Timestamp in a region since pandas 3),
    plain datetime arithmetic is wall-clock arithmetic, which is off by an hour across a DST transition.
    """
    sensor = create_sensor(sensor_kind)
    belief = TimedBelief(
        sensor=sensor,
        source="test source",
        event_value=1.0,
        event_start=as_bound(event_start, representation),
        belief_time=(
            belief_time if belief_time_in_utc else as_bound(belief_time, representation)
        ),
    )
    # Compare in UTC: within the repeated hour, a datetime never equals a datetime in another timezone
    assert belief.belief_horizon == knowledge_time - belief_time
    assert belief.knowledge_horizon == event_start - knowledge_time
    assert belief.knowledge_time.astimezone(utc) == knowledge_time
    assert belief.belief_time.astimezone(utc) == belief_time
    assert belief.event_end.astimezone(utc) == event_start + sensor.event_resolution
    # The derived times stay in the timezone of the event start (a pytz datetime also keeps its UTC offset)
    tz = belief.event_start.tzinfo
    for derived_time in (belief.knowledge_time, belief.belief_time, belief.event_end):
        if representation == "pytz datetime":
            assert derived_time.tzinfo is tz
        else:
            assert derived_time.utcoffset() == derived_time.astimezone(tz).utcoffset()


@pytest.mark.parametrize(
    "dt, ErrorType, match",
    [
        ("someday", ValueError, "not parse"),
        ("2003-01-05", TypeError, "timezone-naive"),
        (pd.Timestamp("2003-01-05").to_datetime64(), TypeError, "timezone-naive"),
    ],
)
def test_datetime_parsing(dt, ErrorType, match):
    with pytest.raises(ErrorType, match=match):
        utils.parse_datetime_like(dt)


@pytest.mark.parametrize(
    "td, ErrorType, match",
    [
        ("a while", ValueError, "not parse"),
    ],
)
def test_timedelta_parsing(td, ErrorType, match):
    with pytest.raises(ErrorType, match=match):
        utils.parse_timedelta_like(td)


def test_timedelta_parsing_passes_on_unrelated_warnings(monkeypatch):
    """A warning other than pandas' FutureWarning about ambiguous units does not stop the parsing.

    For example, pandas 2 emits a DeprecationWarning on numpy 2.5 when parsing a timedelta,
    which used to be raised as an error, so beliefs with a horizon given as a string could not be created.
    The warning should reach the caller as a warning instead.
    """

    class WarningTimedelta(pd.Timedelta):
        def __new__(cls, *args, **kwargs):
            warnings.warn("unrelated deprecation", DeprecationWarning)
            # An instance of this class, so the parser still recognises it as a pd.Timedelta.
            return super().__new__(cls, *args, **kwargs)

    monkeypatch.setattr(utils.pd, "Timedelta", WarningTimedelta)
    with pytest.warns(DeprecationWarning, match="unrelated deprecation"):
        td = utils.parse_timedelta_like("PT1H")
    assert type(td) is timedelta
    assert td == timedelta(hours=1)


class HashCountingSource(BeliefSource):
    """A source that counts how often a source is hashed."""

    hashes = 0

    def __hash__(self):
        HashCountingSource.hashes += 1
        return id(self)


def test_categorical_source_column():
    """A frame built from a categorical source column equals one built from a column of source objects.

    Its source level holds only the sources that have beliefs, as an object Index,
    so search_session can pass its sources as a categorical column without changing the frames it returns.
    Building it hashes each source a few times, rather than a few times for each row.
    """
    sensor = Sensor("sensor", event_resolution=timedelta(minutes=15))
    sources = [HashCountingSource(name) for name in ("A", "B", "without beliefs")]
    n = 1000
    codes = [i % 2 for i in range(n)]
    event_starts = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    data = dict(
        event_start=event_starts,
        belief_time=event_starts - timedelta(hours=1),
        cumulative_probability=0.5,
        event_value=range(n),
    )
    from_objects = tb.BeliefsDataFrame(
        pd.DataFrame({**data, "source": [sources[c] for c in codes]}), sensor=sensor
    )
    HashCountingSource.hashes = 0
    from_categories = tb.BeliefsDataFrame(
        pd.DataFrame(
            {**data, "source": pd.Categorical.from_codes(codes, categories=sources)}
        ),
        sensor=sensor,
    )
    assert HashCountingSource.hashes < 50
    pd.testing.assert_frame_equal(from_categories, from_objects)
    source_level = from_categories.index.levels[
        from_categories.index.names.index("source")
    ]
    assert type(source_level) is pd.Index
    assert source_level.dtype == object
    assert set(source_level) == set(sources[:2])


@pytest.mark.parametrize("level", ["event_start", "belief_time"])
def test_sort_hour_that_clock_repeats(level: str):
    """Beliefs are sorted by instant, also for the hour that the clock repeats when it moves back."""
    sensor = Sensor("sensor", timezone=AMS, event_resolution=timedelta(hours=1))
    times = pd.date_range("2026-10-25 00:00", periods=6, freq="1h", tz=ZoneInfo(AMS))
    fixed = {"event_start": times[-1] + timedelta(days=1)}
    if level == "event_start":
        fixed = {"belief_time": times[0] - timedelta(days=1)}
    # Later beliefs have sources that sort first, so the order is wrong if two times count as equal
    sources = [BeliefSource(name) for name in "FEDCBA"]
    df = tb.BeliefsDataFrame(
        [
            TimedBelief(sensor, source, 1, **fixed, **{level: t})
            for source, t in zip(sources, times)
        ]
    )
    assert df.index.get_level_values(level).tolist() == times.tolist()
