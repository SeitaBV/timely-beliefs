from datetime import datetime, timedelta

import pandas as pd
import pytest
import pytz

from timely_beliefs import BeliefsDataFrame, BeliefSource, Sensor, TimedBelief, read_csv


def test_most_common_event_frequency_with_gaps(time_slot_sensor, test_source_a):
    """
    Gaps are allowed as long as they are integer multiples of the base resolution.
    event_frequency should be None, but most_common_event_frequency should still
    infer the base resolution.
    """
    start = pytz.timezone("utc").localize(datetime(2000, 1, 3, 9))

    # Construct beliefs with a 1-hour gap (15-min base resolution)
    beliefs = [
        TimedBelief(
            sensor=time_slot_sensor,
            source=test_source_a,
            event_start=start + timedelta(minutes=m),
            belief_time=start,
            event_value=i,
        )
        for i, m in enumerate([0, 15, 30, 90, 105])
    ]

    bdf = BeliefsDataFrame(sensor=time_slot_sensor, beliefs=beliefs)

    # Gappy data means event_frequency cannot be determined
    assert bdf.event_frequency is None or pd.isna(bdf.event_frequency)

    # But base resolution is still clear
    assert bdf.most_common_event_frequency == timedelta(minutes=15)


def test_most_common_event_frequency_regular_data(time_slot_sensor, test_source_a):
    """
    For regular data, most_common_event_frequency should match event_frequency.
    """
    start = pytz.timezone("utc").localize(datetime(2000, 1, 3, 9))

    beliefs = [
        TimedBelief(
            sensor=time_slot_sensor,
            source=test_source_a,
            event_start=start + timedelta(hours=h),
            belief_time=start,
            event_value=h,
        )
        for h in range(4)
    ]

    bdf = BeliefsDataFrame(sensor=time_slot_sensor, beliefs=beliefs)

    # For data with no gaps, both should be equal
    assert bdf.event_frequency == timedelta(hours=1)
    assert bdf.most_common_event_frequency == timedelta(hours=1)


def read_events(tmp_path, resolution: str, event_starts: list) -> BeliefsDataFrame:
    """Write a file with the given event starts in Amsterdam, and read it for a sensor with the given resolution."""
    tz = "Europe/Amsterdam"
    path = str(tmp_path / "events.csv")
    pd.DataFrame(
        {"event_start": event_starts, "event_value": range(len(event_starts))}
    ).to_csv(path, index=False)
    return read_csv(
        path,
        Sensor("test", timezone=tz, event_resolution=resolution),
        source=BeliefSource("test"),
        belief_time=pd.Timestamp("2027-01-01", tz=tz),
        timezone=tz,
    )


@pytest.mark.parametrize(
    "resolution, event_starts",
    [
        # days around each clock change
        ("P1D", ["2026-03-27", "2026-03-28", "2026-03-29", "2026-03-30", "2026-03-31"]),
        ("P1D", ["2026-10-24", "2026-10-25", "2026-10-26", "2026-10-27"]),
        # months and years of different lengths, also with a gap
        ("P1M", ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01"]),
        ("P1M", ["2026-01-01", "2026-02-01", "2026-04-01", "2026-05-01"]),
        ("P3M", ["2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01"]),
        ("P1Y", ["2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01"]),
    ],
)
def test_read_events_that_are_regular_on_the_calendar(
    tmp_path, resolution, event_starts
):
    df = read_events(tmp_path, resolution, event_starts)
    assert list(df.event_starts) == [
        pd.Timestamp(start, tz="Europe/Amsterdam") for start in event_starts
    ]


@pytest.mark.parametrize(
    "resolution, event_starts, message",
    [
        ("P1D", ["2026-03-28 00:00", "2026-03-29 00:00", "2026-03-30 01:00"], "1 days"),
        ("P1M", ["2026-01-01", "2026-02-01", "2026-03-02"], "days"),
        ("P3M", ["2026-01-01", "2026-04-01", "2026-07-01", "2026-08-01"], "3 calendar"),
        ("PT24H", ["2026-03-28", "2026-03-29", "2026-03-30", "2026-03-31"], "1 days"),
    ],
)
def test_refuse_events_that_are_irregular_on_the_calendar(
    tmp_path, resolution, event_starts, message
):
    with pytest.raises(ValueError, match=f"Most common frequency: .*{message}"):
        read_events(tmp_path, resolution, event_starts)
