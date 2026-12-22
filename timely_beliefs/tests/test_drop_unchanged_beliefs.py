"""Dropping beliefs that say the same as the belief right before them (drop_unchanged_beliefs).

The rule and most cases come from FlexMeasures, whose drop_unchanged_beliefs this function takes over (FlexMeasures PR #2687):
the in-memory cases compare a frame with given stored beliefs, the database cases save through a session.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import timely_beliefs as tb
from timely_beliefs import BeliefsDataFrame, DBTimedBelief
from timely_beliefs import utils as tb_utils
from timely_beliefs.beliefs.utils import (
    _drop_unchanged_beliefs_compared_to,
    drop_unchanged_beliefs,
)
from timely_beliefs.tests import session

CANONICAL_ORDER = ["event_start", "belief_time", "source", "cumulative_probability"]


class _FakeSource(tb.BeliefSource):
    """A belief source with an ID, which needs no database."""

    def __init__(self, name: str, id: int | None):
        super().__init__(name)
        self.id = id


_SENSOR = tb.Sensor("fake", event_resolution=timedelta(hours=1))
_T0 = pd.Timestamp("2021-03-28 00:00", tz="UTC")
A = _FakeSource("A", 1)
B = _FakeSource("B", 2)


def _beliefs(rows: list[tuple]) -> BeliefsDataFrame:
    """Build beliefs from (event_start hour, belief_time hour, source, cumulative_probability, event_value) rows."""
    return BeliefsDataFrame(
        pd.DataFrame(
            {
                "event_start": [_T0 + pd.Timedelta(hours=r[0]) for r in rows],
                "belief_time": [_T0 + pd.Timedelta(hours=r[1]) for r in rows],
                "source": [r[2] for r in rows],
                "cumulative_probability": [r[3] for r in rows],
                "event_value": [r[4] for r in rows],
            }
        ),
        sensor=_SENSOR,
    )


def _reference(bdf: BeliefsDataFrame, bdf_db: BeliefsDataFrame) -> BeliefsDataFrame:
    """Straightforward (slow) reference: keep a new belief unless it equals the last belief on record before it.

    "On record" means stored, or new and kept, so a new belief is compared with the other new beliefs as well.
    Beliefs are compared whole, as their sorted (cumulative probability, value) pairs, with NaN equal to NaN.
    A stored belief comes before a new one at the same belief time.
    A source without ID matches nothing stored, and two such sources are not taken for the same one.
    """

    def source_key(source) -> object:
        return source.id if source.id is not None else ("no id", id(source))

    def beliefs(frame: BeliefsDataFrame, is_new: bool) -> dict[tuple, tuple]:
        pairs: dict[tuple, list] = {}
        for (event_start, belief_time, source, cp), value in zip(
            frame.index, frame["event_value"]
        ):
            key = (event_start, source_key(source), belief_time, is_new)
            pairs.setdefault(key, []).append((cp, None if pd.isna(value) else value))
        return {
            key: tuple(sorted(p, key=lambda pair: pair[0])) for key, p in pairs.items()
        }

    def by_belief_time(frame: BeliefsDataFrame) -> BeliefsDataFrame:
        return frame.convert_index_from_belief_horizon_to_time().reorder_levels(
            CANONICAL_ORDER
        )

    bdf = by_belief_time(bdf)
    series: dict[tuple, list] = {}
    for stored_or_new in (
        beliefs(by_belief_time(bdf_db), is_new=False) if not bdf_db.empty else {},
        beliefs(bdf, is_new=True),
    ):
        for (
            event_start,
            source,
            belief_time,
            is_new,
        ), distribution in stored_or_new.items():
            series.setdefault((event_start, source), []).append(
                (belief_time, is_new, distribution)
            )
    kept = set()
    for (event_start, source), items in series.items():
        on_record = None
        for belief_time, is_new, distribution in sorted(
            items, key=lambda item: item[:2]
        ):
            if is_new and distribution == on_record:
                continue  # unchanged, so what is on record stays as it was
            if is_new:
                kept.add((event_start, source, belief_time))
            on_record = distribution
    mask = [
        (event_start, source_key(source), belief_time) in kept
        for event_start, belief_time, source, _ in bdf.index
    ]
    return bdf[mask].sort_index()


def _rows(bdf: BeliefsDataFrame) -> list[tuple]:
    """(event_start, belief_time, source, cumulative_probability, event_value) per belief, sorted."""
    bdf = bdf.sort_index()
    return [(*index, value) for index, value in zip(bdf.index, bdf["event_value"])]


def test_compared_per_source_and_probabilistic():
    """Unchanged beliefs are dropped per source; a changed probabilistic belief is kept whole; NaN equals NaN; a source without ID matches nothing."""
    stored = _beliefs(
        [
            (0, 0, A, 0.5, 1.0),
            (0, 0, B, 0.5, 7.0),
            (1, 0, A, 0.2, 1.0),
            (1, 0, A, 0.8, 3.0),
            (2, 0, A, 0.5, np.nan),
            (3, 0, A, 0.5, 5.0),
        ]
    )
    candidates = _beliefs(
        [
            (0, 1, A, 0.5, 1.0),  # unchanged for A: dropped
            (0, 1, B, 0.5, 8.0),  # changed for B: kept
            (0, 1, _FakeSource("new", None), 0.5, 1.0),  # not stored yet: kept
            (1, 1, A, 0.2, 1.0),  # probabilistic, only 0.8 changed: kept whole
            (1, 1, A, 0.8, 4.0),
            (2, 1, A, 0.5, np.nan),  # NaN unchanged: dropped
            (3, 1, A, 0.5, 6.0),  # changed: kept
            (4, 1, A, 0.5, 9.0),  # nothing stored for this event: kept
        ]
    )
    result = _drop_unchanged_beliefs_compared_to(candidates, stored)
    assert result.index.names == CANONICAL_ORDER
    assert [(r[0] - _T0, r[2].name, r[3]) for r in _rows(result)] == [
        (pd.Timedelta(hours=0), "B", 0.5),
        (pd.Timedelta(hours=0), "new", 0.5),
        (pd.Timedelta(hours=1), "A", 0.2),
        (pd.Timedelta(hours=1), "A", 0.8),
        (pd.Timedelta(hours=3), "A", 0.5),
        (pd.Timedelta(hours=4), "A", 0.5),
    ]


def test_compared_with_the_latest_prior_belief_only():
    """A candidate is compared with the latest stored belief up to and including its belief time; older and later stored beliefs are ignored."""
    stored = _beliefs(
        [
            (0, 0, A, 0.5, 2.0),
            (0, 1, A, 0.5, 1.0),
            (1, 1, A, 0.5, 4.0),
            (2, 5, A, 0.5, 3.0),
        ]
    )
    candidates = _beliefs(
        [
            (0, 2, A, 0.5, 2.0),  # equals an older belief, not the latest prior: kept
            (1, 1, A, 0.5, 4.0),  # exact duplicate (same belief time): dropped
            (2, 1, A, 0.5, 3.0),  # older than every stored belief: kept
        ]
    )
    result = _drop_unchanged_beliefs_compared_to(candidates, stored)
    assert [(r[0] - _T0, r[4]) for r in _rows(result)] == [
        (pd.Timedelta(hours=0), 2.0),
        (pd.Timedelta(hours=2), 3.0),
    ]


def test_a_value_that_changes_back_within_the_frame_is_kept():
    """Without stored beliefs, the frame is compared with itself: a value that changes and changes back is kept, a repeat is dropped."""
    candidates = _beliefs(
        [
            (0, 0, A, 0.5, 10.0),
            (0, 1, A, 0.5, 12.0),
            (0, 2, A, 0.5, 10.0),  # changed back: kept
            (0, 3, A, 0.5, 10.0),  # repeats the belief right before it: dropped
        ]
    )
    assert [r[4] for r in _rows(drop_unchanged_beliefs(candidates))] == [
        10.0,
        12.0,
        10.0,
    ]


def _in_microseconds(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The index in microsecond resolution; pandas < 2 only has nanoseconds, so there the index stays as it is."""
    return index.as_unit("us") if hasattr(index, "as_unit") else index


def test_mixed_timezone_and_resolution():
    """Candidates and stored beliefs may use other time zones and datetime resolutions."""
    stored = _beliefs([(0, 0, A, 0.5, 1.0), (1, 0, A, 0.5, 2.0)])
    candidates = _beliefs([(0, 1, A, 0.5, 1.0), (1, 1, A, 0.5, 3.0)])
    stored = tb_utils.replace_multi_index_level(
        stored,
        "event_start",
        _in_microseconds(stored.event_starts.tz_convert("Europe/Amsterdam")),
    )
    stored = tb_utils.replace_multi_index_level(
        stored, "belief_time", _in_microseconds(stored.belief_times)
    )
    result = _drop_unchanged_beliefs_compared_to(candidates, stored)
    assert [r[4] for r in _rows(result)] == [3.0]


@pytest.mark.parametrize(
    "stored_belief_time, candidate_belief_time",
    [
        # Events in the repeated hour, believed days before.
        ("2025-10-24 08:00", "2025-10-24 10:00"),
        # Belief times in it too: each event believed one hour ahead, by both frames.
        (timedelta(hours=1), timedelta(hours=1)),
    ],
    ids=["event-starts", "event-starts-and-belief-times"],
)
def test_over_the_repeated_hour_of_a_clock_change(
    stored_belief_time: str | timedelta, candidate_belief_time: str | timedelta
):
    """Stored beliefs in UTC and candidates in local time can meet in the hour that a clock change repeats.

    A time in the second pass equals its UTC instant but hashes like the first pass's (PEP 495 leaves fold out of the hash),
    so the comparison must not mix time zones in one column.
    """
    sensor = tb.Sensor("quarter-hourly", event_resolution=timedelta(minutes=15))
    starts = pd.date_range(
        "2025-10-25 00:00", "2025-10-27 00:00", freq="15min", tz="UTC", inclusive="left"
    )
    changed = pd.Timestamp("2025-10-26 01:15", tz="UTC")  # 02:15 local, second pass

    def beliefs(belief_time: str | timedelta, tz: str, bump: bool) -> BeliefsDataFrame:
        belief_times = (
            starts - belief_time
            if isinstance(belief_time, timedelta)
            else pd.Timestamp(belief_time, tz="UTC")
        )
        return BeliefsDataFrame(
            pd.DataFrame(
                {
                    "event_start": starts.tz_convert(tz),
                    "belief_time": belief_times.tz_convert(tz),
                    "source": A,
                    "cumulative_probability": 0.5,
                    "event_value": [
                        2.0 if bump and start == changed else 1.0 for start in starts
                    ],
                }
            ),
            sensor=sensor,
        )

    stored = beliefs(stored_belief_time, "UTC", bump=False)
    candidates = beliefs(candidate_belief_time, "Europe/Amsterdam", bump=True)

    result = _drop_unchanged_beliefs_compared_to(candidates, stored)

    assert [(r[0], r[4]) for r in _rows(result)] == [(changed, 2.0)]


@pytest.mark.parametrize("seed", range(10))
def test_matches_the_reference(seed):
    """The vectorised comparison agrees with the straightforward reference on random frames.

    Each belief draws its own set of cumulative probabilities, so deterministic and probabilistic beliefs follow one another,
    values repeat often (so that unchanged beliefs occur), some are NaN, and two different sources without ID join the new beliefs.
    """
    rng = np.random.default_rng(seed)
    no_id = [_FakeSource("no id 1", None), _FakeSource("no id 2", None)]

    def random_beliefs(sources: list, cps_options: list) -> BeliefsDataFrame:
        rows = []
        for event in range(rng.integers(1, 6)):
            for source in sources:
                for bt in rng.choice(8, size=rng.integers(1, 5), replace=False):
                    for cp in cps_options[rng.integers(0, len(cps_options))]:
                        value = (
                            float(rng.integers(0, 3)) if rng.random() > 0.1 else np.nan
                        )
                        rows.append((event, int(bt), source, cp, value))
        return _beliefs(rows)

    def comparable(bdf: BeliefsDataFrame) -> list[tuple]:
        return sorted(
            (str(es), str(bt), source.name, cp, None if pd.isna(value) else value)
            for es, bt, source, cp, value in _rows(bdf)
        )

    for _ in range(10):
        sources = [A, B, _FakeSource("C", 3)][: rng.integers(1, 4)]
        cps_options = [[0.5], [0.2, 0.5, 0.8]]
        stored = random_beliefs(sources, cps_options)
        candidates = random_beliefs(sources + no_id, cps_options)
        expected = _reference(candidates, stored)
        result = _drop_unchanged_beliefs_compared_to(candidates, stored)
        assert comparable(result) == comparable(expected)


# Saving through a session: each frame is filtered with drop_unchanged_beliefs, then added.

EVENT_START = pd.Timestamp("2026-01-01T05:00:00+00:00")


def at(hhmm: str) -> pd.Timestamp:
    return pd.Timestamp("2026-01-01T" + hhmm + ":00+00:00")


def frame(sensor, source, beliefs: list[tuple[str, float]], by_horizon: bool):
    """Deterministic beliefs about one event, given as (belief time, value) pairs."""
    bdf = BeliefsDataFrame(
        [
            tb.TimedBelief(
                sensor=sensor,
                source=source,
                event_start=EVENT_START,
                belief_time=at(belief_time),
                event_value=value,
            )
            for belief_time, value in beliefs
        ]
    )
    # Frames come indexed either way, and both must be judged alike.
    return bdf.convert_index_from_belief_time_to_horizon() if by_horizon else bdf


def save(bdf) -> None:
    """Save only what drop_unchanged_beliefs keeps, as a caller of this package would."""
    kept = drop_unchanged_beliefs(
        bdf, timed_belief_class=DBTimedBelief, session=session
    )
    DBTimedBelief.add_to_session(session, kept)
    session.flush()


def stored(sensor) -> list[tuple[str, float]]:
    """Every belief on record about the sensor, as (belief time, value) pairs in belief-time order."""
    bdf = DBTimedBelief.search_session(
        session=session, sensor=sensor, most_recent_beliefs_only=False
    ).convert_index_from_belief_horizon_to_time()
    return sorted(
        (belief_time.strftime("%H:%M"), value)
        for belief_time, value in zip(bdf.belief_times, bdf["event_value"])
    )


by_time_and_by_horizon = pytest.mark.parametrize(
    "by_horizon", [False, True], ids=["indexed-by-belief-time", "indexed-by-horizon"]
)


@pytest.fixture
def sensor_and_source(time_slot_sensor, test_source_a):
    session.flush()  # so that the source has an ID
    return time_slot_sensor, test_source_a


@by_time_and_by_horizon
def test_db_a_value_that_changes_back_within_one_save_is_kept(
    sensor_and_source, by_horizon
):
    """A value that changes and changes back within one save is a change, not a repeat of an earlier belief."""
    sensor, source = sensor_and_source
    save(
        frame(
            sensor,
            source,
            [("00:00", 10.0), ("01:00", 12.0), ("02:00", 10.0)],
            by_horizon,
        )
    )
    assert stored(sensor) == [("00:00", 10.0), ("01:00", 12.0), ("02:00", 10.0)]


@by_time_and_by_horizon
def test_db_a_value_that_changes_back_across_two_saves_is_kept(
    sensor_and_source, by_horizon
):
    """The stored 10 is not the belief right before the new 10: the 12 in the same save is."""
    sensor, source = sensor_and_source
    save(frame(sensor, source, [("00:00", 10.0)], by_horizon))
    save(frame(sensor, source, [("01:00", 12.0), ("02:00", 10.0)], by_horizon))
    assert stored(sensor) == [("00:00", 10.0), ("01:00", 12.0), ("02:00", 10.0)]


@by_time_and_by_horizon
def test_db_a_repeat_of_the_stored_belief_is_dropped(sensor_and_source, by_horizon):
    """A belief that says the same as the stored belief right before it is not saved again."""
    sensor, source = sensor_and_source
    save(frame(sensor, source, [("00:00", 10.0)], by_horizon))
    save(frame(sensor, source, [("01:00", 10.0), ("02:00", 12.0)], by_horizon))
    assert stored(sensor) == [("00:00", 10.0), ("02:00", 12.0)]


@by_time_and_by_horizon
def test_db_of_repeated_beliefs_in_one_save_the_earliest_is_kept(
    sensor_and_source, by_horizon
):
    """Of a run of equal beliefs, the earliest is kept, so the value is known from the moment it was first believed."""
    sensor, source = sensor_and_source
    save(
        frame(
            sensor,
            source,
            [("00:00", 10.0), ("01:00", 10.0), ("02:00", 12.0), ("03:00", 12.0)],
            by_horizon,
        )
    )
    assert stored(sensor) == [("00:00", 10.0), ("02:00", 12.0)]


def test_db_a_probabilistic_belief_that_changes_back_within_one_save_is_kept(
    sensor_and_source,
):
    """A probabilistic belief is compared as a whole with the belief right before it, and kept whole."""
    sensor, source = sensor_and_source
    distributions = {
        "00:00": {0.1587: 9.0, 0.5: 10.0, 0.8413: 11.0},
        "01:00": {0.1587: 9.0, 0.5: 12.0, 0.8413: 11.0},  # only the median changed
        "02:00": {0.1587: 9.0, 0.5: 10.0, 0.8413: 11.0},  # and changed back
    }
    save(
        BeliefsDataFrame(
            [
                tb.TimedBelief(
                    sensor=sensor,
                    source=source,
                    event_start=EVENT_START,
                    belief_time=at(belief_time),
                    cumulative_probability=cp,
                    event_value=value,
                )
                for belief_time, distribution in distributions.items()
                for cp, value in distribution.items()
            ]
        )
    )
    assert sorted({belief_time for belief_time, _ in stored(sensor)}) == [
        "00:00",
        "01:00",
        "02:00",
    ]
    assert len(stored(sensor)) == 9


def test_db_a_deterministic_duplicate_saved_alongside_a_probabilistic_belief_is_dropped(
    sensor_and_source,
):
    """A deterministic belief is recognised as unchanged also when the same save holds a probabilistic one.

    Adding it again at the same belief time would violate the unique constraint.
    """
    sensor, source = sensor_and_source
    save(frame(sensor, source, [("00:00", 10.0)], by_horizon=False))
    later_event = EVENT_START + sensor.event_resolution
    save(
        BeliefsDataFrame(
            [
                tb.TimedBelief(
                    sensor=sensor,
                    source=source,
                    event_start=EVENT_START,
                    belief_time=at("00:00"),
                    event_value=10.0,
                ),
            ]
            + [
                tb.TimedBelief(
                    sensor=sensor,
                    source=source,
                    event_start=later_event,
                    belief_time=at("00:00"),
                    cumulative_probability=cp,
                    event_value=value,
                )
                for cp, value in [(0.1587, 9.0), (0.5, 10.0), (0.8413, 11.0)]
            ]
        )
    )
    assert len(stored(sensor)) == 4


@pytest.mark.parametrize(
    "already_stored", [False, True], ids=["nothing-stored", "already-stored"]
)
@by_time_and_by_horizon
def test_db_an_exact_duplicate_within_one_save_is_saved_once(
    sensor_and_source, by_horizon, already_stored
):
    """A row that occurs twice in one save is saved once, rather than failing the save on the unique constraint."""
    sensor, source = sensor_and_source
    if already_stored:
        save(frame(sensor, source, [("01:00", 12.0)], by_horizon))
    bdf = frame(sensor, source, [("00:00", 10.0), ("01:00", 12.0)], by_horizon)
    doubled = pd.concat([bdf, bdf.iloc[[-1]]])
    assert doubled.index.duplicated().any(), "the frame holds one row twice"
    assert (
        not drop_unchanged_beliefs(
            doubled, timed_belief_class=DBTimedBelief, session=session
        )
        .index.duplicated()
        .any()
    )
    save(doubled)
    assert stored(sensor) == [("00:00", 10.0), ("01:00", 12.0)]


def test_db_another_sources_beliefs_do_not_count(sensor_and_source, test_source_b):
    """Only the same source's stored beliefs are compared: another source holding the same value does not make a belief unchanged."""
    sensor, source = sensor_and_source
    session.flush()
    save(frame(sensor, test_source_b, [("00:00", 10.0)], by_horizon=False))
    save(frame(sensor, source, [("01:00", 10.0)], by_horizon=False))
    assert stored(sensor) == [("00:00", 10.0), ("01:00", 10.0)]


@pytest.mark.parametrize(
    "by_horizon", [False, True], ids=["by-belief-time", "by-horizon"]
)
@pytest.mark.parametrize(
    "level_order",
    [
        CANONICAL_ORDER,
        ["event_start", "belief_time", "cumulative_probability", "source"],
    ],
    ids=["canonical", "non-canonical"],
)
def test_the_frame_comes_back_indexed_and_ordered_as_given(by_horizon, level_order):
    """The kept rows come back as rows of the given frame: same index type, level order and row order, also for a mixed or empty frame."""
    bdf = _beliefs(
        [
            (1, 3, A, 0.5, 2.0),  # ex-post: kept
            (
                0,
                -1,
                A,
                0.5,
                1.0,
            ),  # ex-ante, same as the belief right before it: dropped
            (0, -2, A, 0.5, 1.0),  # ex-ante: kept
            (0, 2, A, 0.5, 1.0),  # ex-post: kept (compared with ex-post beliefs only)
            (1, 0, A, 0.5, 2.0),  # ex-ante: kept
        ]
    ).reorder_levels(level_order)
    if by_horizon:
        bdf = bdf.convert_index_from_belief_time_to_horizon()
    # Put the rows in an order of our own, with ex-post rows first, as the frame may have been sorted on construction.
    order = [(1, 3), (0, -1), (0, -2), (0, 2), (1, 0)]
    position = {
        ((es - _T0) // pd.Timedelta(hours=1), (bt - _T0) // pd.Timedelta(hours=1)): i
        for i, (es, bt) in enumerate(zip(bdf.event_starts, bdf.belief_times))
    }
    bdf = bdf.iloc[[position[key] for key in order]]
    assert bdf.belief_horizons[0] <= pd.Timedelta(0), "the frame starts ex-post"

    result = drop_unchanged_beliefs(bdf)
    expected = bdf.iloc[[0, 2, 3, 4]]
    assert list(result.index.names) == list(bdf.index.names)
    assert result.index.equals(expected.index)
    assert result["event_value"].tolist() == expected["event_value"].tolist()

    empty = drop_unchanged_beliefs(bdf.iloc[0:0])
    assert empty.empty
    assert list(empty.index.names) == list(bdf.index.names)


def test_a_session_without_a_belief_class_is_refused():
    """A session alone would silently skip the stored beliefs, so it is refused, as is a belief class alone."""
    bdf = _beliefs([(0, -1, A, 0.5, 1.0)])
    with pytest.raises(ValueError):
        drop_unchanged_beliefs(bdf, session=session)
    with pytest.raises(ValueError):
        drop_unchanged_beliefs(bdf, timed_belief_class=DBTimedBelief)
