import math
from datetime import datetime, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pytest
import pytz
from pytest import approx

from timely_beliefs import (
    BeliefsDataFrame,
    BeliefSource,
    NominalDuration,
    Sensor,
    TimedBelief,
)
from timely_beliefs.beliefs import utils as belief_utils
from timely_beliefs.beliefs.classes import downsample_beliefs_data_frame
from timely_beliefs.beliefs.probabilistic_utils import probabilistic_nan_aggregate
from timely_beliefs.beliefs.utils import resample_instantaneous_events
from timely_beliefs.examples.beliefs_data_frames import sixteen_probabilistic_beliefs
from timely_beliefs.utils import (
    parse_resolution,
    replace_multi_index_level,
    resolution_to_bins,
)


@pytest.fixture(scope="function", autouse=True)
def df_wxyz(
    test_source_a: BeliefSource, test_source_b: BeliefSource
) -> Callable[[Sensor, int, int, int, int, Optional[datetime]], BeliefsDataFrame]:
    """Convenient BeliefsDataFrame to run tests on.
    For a single sensor, it contains w events, for each of which x beliefs by y sources each (max 2),
    described by z probabilistic values (max 3).
    """

    sources = [test_source_a, test_source_b]  # expand to increase max y
    cps = [0.1587, 0.5, 0.8413]  # expand to increase max z

    def f(
        sensor: Sensor, w: int, x: int, y: int, z: int, start: Optional[datetime] = None
    ):
        if start is None:
            start = datetime(2000, 1, 3, 9, tzinfo=pytz.utc)

        # Build up a BeliefsDataFrame with various events, beliefs, sources and probabilistic accuracy (for a single sensor)
        beliefs = [
            TimedBelief(
                source=sources[s],
                sensor=sensor,
                event_value=1000 * e + 100 * b + 10 * s + p,
                belief_time=datetime(2000, 1, 1, tzinfo=pytz.utc) + timedelta(hours=b),
                event_start=start + timedelta(hours=e),
                cumulative_probability=cps[p],
            )
            for e in range(w)  # w events
            for b in range(x)  # x beliefs
            for s in range(y)  # y sources
            for p in range(z)  # z cumulative probabilities
        ]
        return BeliefsDataFrame(sensor=sensor, beliefs=beliefs)

    return f


@pytest.fixture(scope="function", autouse=True)
def df_4323(
    time_slot_sensor: Sensor,
    test_source_a: BeliefSource,
    test_source_b: BeliefSource,
    df_wxyz: Callable[
        [Sensor, int, int, int, int, Optional[datetime]], BeliefsDataFrame
    ],
) -> BeliefsDataFrame:
    """Convenient BeliefsDataFrame to run tests on.
    For a single sensor, it contains 4 events, for each of which 3 beliefs by 2 sources each, described by 3
    probabilistic values.
    Note that the event resolution of the sensor is 15 minutes.
    """
    start = pytz.timezone("utc").localize(datetime(2000, 1, 3, 9))
    return df_wxyz(time_slot_sensor, 4, 3, 2, 3, start)


@pytest.fixture(scope="function", autouse=True)
def df_4111(
    time_slot_sensor: Sensor,
    test_source_a: BeliefSource,
    test_source_b: BeliefSource,
    df_wxyz: Callable[
        [Sensor, int, int, int, int, Optional[datetime]], BeliefsDataFrame
    ],
) -> BeliefsDataFrame:
    """Convenient BeliefsDataFrame to run tests on.
    For a single sensor, it contains 4 events, for each of which 1 belief by 1 source, described by 1
    deterministic value.
    Note that the event resolution of the sensor is 15 minutes, while the frequency of the events is hourly.
    """
    start = pytz.timezone("utc").localize(datetime(2000, 1, 3, 9))
    return df_wxyz(time_slot_sensor, 4, 1, 1, 1, start)


@pytest.fixture(scope="function", autouse=True)
def df_instantaneous_8111(
    instantaneous_sensor: Sensor,
    test_source_a: BeliefSource,
    test_source_b: BeliefSource,
    df_wxyz: Callable[
        [Sensor, int, int, int, int, Optional[datetime]], BeliefsDataFrame
    ],
) -> BeliefsDataFrame:
    """Convenient BeliefsDataFrame to run tests on.
    For a single sensor, it contains 8 events, for each of which 1 beliefs by 1 source each, described by 1
    probabilistic value.
    Note that the event resolution of the sensor is 15 minutes, while the event frequency is 1 hour.
    """
    start = pytz.timezone("utc").localize(datetime(2000, 1, 3, 9))
    return df_wxyz(instantaneous_sensor, 8, 1, 1, 1, start)


def test_replace_index_level_with_intersect(df_4323):
    """Test replacing an index level.
    First test deterministic beliefs, then probabilistic beliefs."""

    df = df_4323.xs(0.5, level="cumulative_probability", drop_level=False)
    df = replace_multi_index_level(
        df,
        "event_start",
        pd.date_range(
            start=df.index.get_level_values(0)[0],
            periods=1,
            freq=df.sensor.event_resolution,
        ),
        intersection=True,
    )
    assert len(df.index) == 6  # 2 sources each having 3 deterministic beliefs
    df = replace_multi_index_level(df, "event_start", pd.Index([]), intersection=True)
    assert len(df.index) == 0

    df = df_4323
    df = replace_multi_index_level(
        df,
        "event_start",
        pd.date_range(
            start=df.index.get_level_values(0)[0],
            periods=1,
            freq=df.sensor.event_resolution,
        ),
        intersection=True,
    )
    assert (
        len(df.index) == 18
    )  # 2 sources each having 3 probabilistic beliefs with 3 probabilistic values
    df = replace_multi_index_level(df, "event_start", pd.Index([]), intersection=True)
    assert len(df.index) == 0


def test_resample_empty_frame(time_slot_sensor):
    """Test resampling an empty frame does assign the requested event_resolution."""
    bdf = BeliefsDataFrame(sensor=time_slot_sensor)
    bdf2 = bdf.resample_events(timedelta(minutes=5))
    assert bdf.event_resolution == timedelta(
        minutes=15
    ), "expected no inplace operation"
    assert bdf2.sensor.event_resolution == timedelta(
        minutes=15
    ), "Sensor expected to retain original resolution"
    assert bdf2.event_resolution == timedelta(
        minutes=5
    ), "BeliefsDataFrame expected to get new resolution"


def test_downsample_twice_upsample_once(df_4323):
    """Test piping of resampling methods.
    First resample to daily values, then two-daily values, then back to daily values.
    Even with all original values falling within a single day,
    the final result should have separate (and equal) values for two days."""
    df = df_4323.xs(0.5, level="cumulative_probability", drop_level=False)
    df = df.resample_events(timedelta(days=1))
    assert df.event_resolution == timedelta(days=1)
    assert (
        df.index.get_level_values(level="event_start").nunique() == 1
    )  # All events fall within the same day
    assert df.index.get_level_values(level="event_start")[0] == pd.Timestamp(
        datetime(2000, 1, 3), tz="utc"
    )  # The day starts at midnight, although the data starts at 9 AM
    assert (
        len(df.index) == 6
    )  # 2 sources each having 3 deterministic beliefs about 1 event
    assert df["event_value"].values.tolist() == [
        1501 + 100 * b + 10 * s for b in range(3) for s in range(2)
    ]
    assert len(df.knowledge_times.unique()) == 1
    assert df.knowledge_times.unique()[0] == pd.Timestamp(
        "2000-01-04 00:00", tzinfo=pytz.utc
    )

    df = df.resample_events(timedelta(days=2))
    assert df.event_resolution == timedelta(days=2)
    assert (
        df.index.get_level_values(level="event_start").nunique() == 1
    )  # All events fall within the same 2 days
    assert (
        len(df.index) == 6
    )  # 2 sources each having 3 deterministic beliefs about 1 event
    assert df["event_value"].values.tolist() == [
        1501 + 100 * b + 10 * s for b in range(3) for s in range(2)
    ]
    assert len(df.knowledge_times.unique()) == 1
    assert df.knowledge_times.unique()[0] == pd.Timestamp(
        "2000-01-04 00:00", tzinfo=pytz.utc
    )  # Periods of 2 days are counted from January 1st, 1970, so this one started on January 2nd

    df = df.resample_events(timedelta(days=1))
    assert df.event_resolution == timedelta(days=1)
    assert (
        df.index.get_level_values(level="event_start").nunique() == 2
    )  # We have events for both days now
    assert (
        len(df.index) == 12
    )  # 2 sources each having 3 deterministic beliefs about 2 events
    assert df["event_value"].values.tolist() == [
        1501 + 100 * b + 10 * s + 0 * e
        for e in range(2)
        for b in range(3)
        for s in range(2)
    ]
    assert len(df.knowledge_times.unique()) == 2
    assert df.knowledge_times.unique()[0] == pd.Timestamp(
        "2000-01-03 00:00", tzinfo=pytz.utc
    )
    assert df.knowledge_times.unique()[1] == pd.Timestamp(
        "2000-01-04 00:00", tzinfo=pytz.utc
    )


def test_upsample_probabilistic(df_4323, test_source_a: BeliefSource):
    """Test upsampling probabilistic beliefs."""
    df = df_4323
    df = df.resample_events(timedelta(minutes=5))
    assert df.event_resolution == timedelta(minutes=5)
    assert (
        df.index.get_level_values(level="event_start").nunique() == 3 * 4
    )  # We have 3 events per quarterhour now
    assert df.xs(datetime(2000, 1, 1, tzinfo=pytz.utc), level="belief_time").xs(
        test_source_a, level="source"
    )["event_value"].values.tolist()[0:9] == [0, 1, 2, 0, 1, 2, 0, 1, 2]


def test_upsample_beliefs_of_different_probabilistic_depth():
    """Upsampling adds no cumulative probabilities to a belief that did not have them.

    Here, a probabilistic and a deterministic belief are held about the same event.
    """
    sensor = Sensor("price", event_resolution=timedelta(hours=1))
    source = BeliefSource("ENTSO-E")
    event_start = datetime(2021, 3, 28, 16, tzinfo=pytz.utc)
    beliefs = [
        TimedBelief(
            sensor=sensor,
            source=source,
            event_start=event_start,
            belief_time=datetime(2021, 3, 27, 9, tzinfo=pytz.utc),
            cumulative_probability=cp,
            event_value=value,
        )
        for cp, value in ((0.2, 20.0), (0.5, 21.0))
    ] + [
        TimedBelief(
            sensor=sensor,
            source=source,
            event_start=event_start,
            belief_time=datetime(2021, 3, 27, 11, tzinfo=pytz.utc),
            cumulative_probability=0.5,
            event_value=21.0,
        )
    ]
    df = BeliefsDataFrame(beliefs).resample_events(timedelta(minutes=30))
    assert len(df) == 2 * 3  # 2 half-hours, each with the 3 original rows
    later_belief = df.xs(
        datetime(2021, 3, 27, 11, tzinfo=pytz.utc), level="belief_time"
    )
    assert set(later_belief.index.get_level_values("cumulative_probability")) == {0.5}
    assert not df["event_value"].isna().any()


def test_downsample_probabilistic(df_4323, test_source_a: BeliefSource):
    """Test downsampling probabilistic beliefs."""
    df = df_4323
    df = df.resample_events(timedelta(hours=2))
    assert df.event_resolution == timedelta(hours=2)
    # Half of the events are binned together, with two 3-valued probabilistic beliefs turned into one 5-valued belief
    assert len(df) == 72 / 2 + 72 / 2 * 5 / 6
    cdf = (
        df.xs(datetime(2000, 1, 3, 10, tzinfo=pytz.utc), level="event_start")
        .xs(datetime(2000, 1, 1, tzinfo=pytz.utc), level="belief_time")
        .xs(test_source_a, level="source")
    )
    cdf_p = cdf.index.get_level_values(level="cumulative_probability")
    assert cdf_p[0] == approx(
        0.1587**2
    )  # 1 combination yields the 1st unique possible outcome
    assert cdf_p[1] - cdf_p[0] == approx(
        (0.1587 * (0.5 - 0.1587)) * 2
    )  # 2 combinations yield the 2nd outcome
    assert cdf_p[2] - cdf_p[1] == approx(
        0.1587 * (1.0 - 0.5) * 2 + (0.5 - 0.1587) ** 2
    )  # 3 for the 3rd
    assert cdf_p[3] - cdf_p[2] == approx(
        ((0.5 - 0.1587) * (1.0 - 0.5)) * 2
    )  # 2 for the 4th
    assert cdf_p[4] - cdf_p[3] == approx((1.0 - 0.5) ** 2)  # 1 for the 5th


def probabilistic_beliefs_with_one_belief_time() -> BeliefsDataFrame:
    """Two hourly events, each with a 50% chance of 1 and a 50% chance of 2, all believed at the same time."""
    return BeliefsDataFrame(
        pd.DataFrame(
            [
                (event_start, pd.Timestamp("2024-12-01", tz="UTC"), "a", cp, value)
                for event_start in pd.date_range(
                    "2025-01-01", periods=2, freq="1h", tz="UTC"
                )
                for cp, value in [(0.5, 1.0), (1.0, 2.0)]
            ],
            columns=[
                "event_start",
                "belief_time",
                "source",
                "cumulative_probability",
                "event_value",
            ],
        ),
        sensor=Sensor("test", event_resolution=timedelta(hours=1)),
    )


@pytest.mark.parametrize("keep_only_most_recent_belief", [False, True])
def test_downsample_probabilistic_with_one_belief_time(keep_only_most_recent_belief):
    """The distribution is kept if all probabilistic beliefs share one belief time."""
    df = probabilistic_beliefs_with_one_belief_time().resample_events(
        timedelta(hours=2),
        keep_only_most_recent_belief=keep_only_most_recent_belief,
    )
    assert df.event_resolution == timedelta(hours=2)
    # 25% chance of (1, 1), 50% chance of (1, 2) or (2, 1), and 25% chance of (2, 2)
    cdf_p = df.index.get_level_values("cumulative_probability")
    assert list(cdf_p) == approx([0.25, 0.75, 1])
    assert list(df["event_value"]) == approx([1, 1.5, 2])


def test_upsample_probabilistic_with_one_belief_time():
    """Each sub-event gets the distribution of the original event."""
    df = probabilistic_beliefs_with_one_belief_time().resample_events(
        timedelta(minutes=30)
    )
    assert df.event_resolution == timedelta(minutes=30)
    assert df.lineage.number_of_events == 4
    cdf_p = df.index.get_level_values("cumulative_probability")
    assert list(cdf_p) == approx([0.5, 1] * 4)
    assert list(df["event_value"]) == approx([1, 2] * 4)


def test_upsample_probabilistic_with_one_belief_time_to_instantaneous():
    """The boundary policy still applies when resampling to instantaneous events."""
    df = probabilistic_beliefs_with_one_belief_time()
    df["event_value"] += [4, 4, 0, 0]
    df = df.resample_events(timedelta(0), boundary_policy="max")
    assert df.event_resolution == timedelta(0)
    # The boundary at 01:00 takes the values of the first event, which are higher
    assert list(df["event_value"]) == approx([5, 6, 5, 6, 1, 2])


# def test_downsample_probabilistic_with_autocorrelation(df_4323):
#     """Test downsampling probabilistic beliefs with autocorrelation (apply a copula)."""
#     df = df_4323
#     df.compute_autocorrelation()
#     df = df.resample_events(timedelta(hours=2))
#     assert df.event_resolution == timedelta(hours=2)
#     # Half of the events are binned together, with two 3-valued probabilistic beliefs turned into one 5-valued belief
#     assert len(df) == 72/2 + 72/2*5/6


def test_rolling_horizon_probabilistic(df_4323):
    """Test whether probabilistic beliefs stay probabilistic when selecting a rolling horizon."""
    df = df_4323.rolling_viewpoint(belief_horizon=timedelta(days=2))
    assert (
        len(df) == 4 * 1 * 2 * 3
    )  # 4 events, 1 belief, 2 sources and 3 probabilistic values


# This test drops rows inplace on purpose, which pandas 3.1 deprecates (PDEP-8)
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_percentages_and_accuracy_of_probabilistic_model(df_4323: BeliefsDataFrame):
    df = df_4323
    assert df.lineage.number_of_probabilistic_beliefs == 24
    assert df.lineage.percentage_of_probabilistic_beliefs == 1
    assert df.lineage.percentage_of_deterministic_beliefs == 0
    assert df.lineage.probabilistic_depth == 3
    assert df.lineage.probabilistic_depth == df.probabilistic_depth_per_belief.mean()

    df = sixteen_probabilistic_beliefs()
    assert df.lineage.number_of_probabilistic_beliefs == 16
    assert df.lineage.percentage_of_probabilistic_beliefs == 1
    assert df.lineage.percentage_of_deterministic_beliefs == 0
    assert df.lineage.probabilistic_depth == (8 * 3 + 8 * 2) / 16
    assert df.lineage.probabilistic_depth == df.probabilistic_depth_per_belief.mean()

    # Check lineage is updated even in case of an inplace operation
    df.drop(df.head(20).index, inplace=True)
    assert df.lineage.number_of_probabilistic_beliefs == 8
    assert df.lineage.percentage_of_probabilistic_beliefs == 1
    assert df.lineage.percentage_of_deterministic_beliefs == 0
    assert df.lineage.probabilistic_depth == (4 * 3 + 4 * 2) / 8
    assert df.lineage.probabilistic_depth == df.probabilistic_depth_per_belief.mean()


def test_downsample_once_upsample_once_around_dst(
    time_slot_sensor: Sensor,
    df_wxyz: Callable[
        [Sensor, int, int, int, int, Optional[datetime]], BeliefsDataFrame
    ],
):
    """Fast track resampling is enabled because the data contains 1 deterministic belief per event and a unique belief time and source."""
    downsampled_event_resolution = NominalDuration(days=1)
    upsampled_event_resolution = timedelta(minutes=10)
    start = pytz.timezone("Europe/Amsterdam").localize(datetime(2020, 3, 29, 0))
    time_slot_sensor.timezone = "Europe/Amsterdam"  # whose calendar decides on days
    df = df_wxyz(
        time_slot_sensor, 25, 1, 1, 1, start
    )  # 1 deterministic belief per event
    df.iloc[0] = np.nan  # introduce 1 NaN value
    print(df)

    # Downsample the original frame
    df_resampled_1 = df.resample_events(downsampled_event_resolution)
    print(df_resampled_1)
    # todo: uncomment if this is ever fixed: https://github.com/pandas-dev/pandas/issues/35248
    # assert df_resampled_1.index.get_level_values("event_start")[1] == pd.Timestamp(start) + event_resolution_1
    assert len(df_resampled_1) == 2  # the data falls in 2 days
    assert df_resampled_1.sensor == df.sensor
    assert df_resampled_1.event_resolution == downsampled_event_resolution
    assert df_resampled_1["event_value"].isnull().sum() == 0

    # Upsample the original frame
    df_resampled_2 = df.resample_events(
        upsampled_event_resolution, keep_nan_values=True
    )
    pd.set_option("display.max_rows", None)
    print(df_resampled_2)
    assert len(df_resampled_2) == len(df) * math.ceil(
        df.event_resolution / df_resampled_2.event_resolution
    )
    # The number of NaN values has increased by a factor equal to the resample ratio
    assert df_resampled_2["event_value"].isnull().sum() == df[
        "event_value"
    ].isnull().sum() * math.ceil(df.event_resolution / df_resampled_2.event_resolution)

    # Upsample the downsampled frame
    df_resampled_3 = df_resampled_1.resample_events(upsampled_event_resolution)
    print(df_resampled_3)
    assert (
        len(df_resampled_3)
        == len(df_resampled_1) * timedelta(hours=24) / df_resampled_3.event_resolution
        - timedelta(hours=1) / upsampled_event_resolution
    )  # the first of the two days has 23 hours
    assert (
        df_resampled_3.index.get_level_values("event_start")[1]
        == pd.Timestamp(start) + upsampled_event_resolution
    )
    assert df_resampled_3.sensor == df.sensor
    assert df_resampled_3.event_resolution == upsampled_event_resolution
    assert df_resampled_3["event_value"].isnull().sum() == 0


def test_resample_with_belief_horizon(df_4323: BeliefsDataFrame):
    # GH 25
    df = df_4323.convert_index_from_belief_time_to_horizon()
    assert "belief_horizon" in df.index.names
    df = df.resample_events(timedelta(hours=1))
    assert df.sensor == df_4323.sensor
    assert "belief_horizon" in df.index.names
    assert df.event_frequency == df_4323.event_frequency
    assert df.head(2).event_frequency == df_4323.event_frequency
    assert df.head(1).event_frequency == df_4323.event_frequency
    assert df.head(0).event_frequency == df_4323.event_frequency


@pytest.mark.parametrize("keep_only_most_recent_belief", [False, True])
@pytest.mark.parametrize("source_names", [["a"], ["a", "b"]])
@pytest.mark.parametrize("belief_delay", [None, timedelta(minutes=5)])
@pytest.mark.parametrize(
    "from_resolution, to_resolution",
    [
        ("PT15M", "PT1H"),
        ("PT15M", "PT5M"),
        ("PT15M", "PT0M"),
        ("P1D", "P1M"),
        ("P1D", "PT12H"),
    ],
)
def test_resampling_with_belief_horizons_keeps_belief_times(
    from_resolution,
    to_resolution,
    belief_delay,
    source_names,
    keep_only_most_recent_belief,
):
    """Resampling gives the same beliefs, whether the frame is indexed by belief time or by belief horizon.

    The beliefs are formed at one belief time, or else each at a given delay after its event ended.
    """
    sensor = Sensor("test", event_resolution=from_resolution, timezone="UTC")
    resolution = pd.Timedelta(from_resolution)
    sources = [BeliefSource(name) for name in source_names]
    df = BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                source,
                event_start=event_start,
                belief_time=(
                    pd.Timestamp("2024-12-01", tz="UTC")
                    if belief_delay is None
                    else event_start + resolution + belief_delay
                ),
                event_value=value,
            )
            for source in sources
            for value, event_start in enumerate(
                pd.date_range("2025-01-01", periods=4, freq=resolution, tz="UTC")
            )
        ]
    )
    kwargs = dict(keep_only_most_recent_belief=keep_only_most_recent_belief)
    expected = df.resample_events(to_resolution, **kwargs)
    if belief_delay is None:
        assert set(expected.index.get_level_values("belief_time")) == {
            pd.Timestamp("2024-12-01", tz="UTC")
        }

    result = df.convert_index_from_belief_time_to_horizon().resample_events(
        to_resolution, **kwargs
    )
    assert "belief_horizon" in result.index.names
    assert result.event_resolution == expected.event_resolution
    assert result.sensor == sensor
    result = result.convert_index_from_belief_horizon_to_time()
    pd.testing.assert_frame_equal(
        pd.DataFrame(result.reset_index()),
        pd.DataFrame(expected.reset_index()),
        check_dtype=False,
    )


def test_groupby_preserves_metadata(df_4323: BeliefsDataFrame):
    df = df_4323
    grouper = df.groupby("event_start")
    groups = list(grouper.__iter__())
    slice_0 = groups[0][1]
    assert slice_0.sensor == df.sensor
    df_2 = grouper.apply(lambda x: x.head(1))
    assert df_2.sensor == df.sensor


def test_downsample_instantaneous(df_instantaneous_8111):
    """Check resampling instantaneous events from hourly readings to 2-hourly readings.

    Given data for 9, 10, 11, 12, 13, 14, 15 and 16 o'clock,
    we expect to get out only data for 10, 12, 14 and 16 o'clock, with the original event resolution.

    Then try again with the resampling method 'first', which takes the first reading within 2-hour periods.
    We then expect to get out data for 8, 10, 12, 14 and 16 o'clock, with an updated event resolution.
    """
    pd.set_option("display.max_rows", None)
    print(df_instantaneous_8111)
    assert df_instantaneous_8111.event_frequency == timedelta(hours=1)

    # Downsample the original frame
    downsampled_event_resolution = timedelta(hours=2)
    df_resampled_1 = df_instantaneous_8111.resample_events(downsampled_event_resolution)
    print(df_resampled_1)
    df_expected_1 = df_instantaneous_8111[
        df_instantaneous_8111.index.get_level_values("event_start").isin(
            pd.to_datetime(
                [
                    "2000-01-03 10:00:00+00:00",
                    "2000-01-03 12:00:00+00:00",
                    "2000-01-03 14:00:00+00:00",
                    "2000-01-03 16:00:00+00:00",
                ]
            )
        )
    ]
    pd.testing.assert_frame_equal(
        df_resampled_1, df_expected_1, check_dtype=False
    )  # dtype is converted to float, due to introduction of np.nan values
    # original resolution kept
    assert df_resampled_1.event_resolution == df_instantaneous_8111.event_resolution
    # frequency updated
    assert df_resampled_1.event_frequency == downsampled_event_resolution

    df_resampled_2 = resample_instantaneous_events(
        df_instantaneous_8111, downsampled_event_resolution, method="first"
    )
    print(df_resampled_2)
    df_expected_2 = df_instantaneous_8111[
        df_instantaneous_8111.index.get_level_values("event_start").isin(
            pd.to_datetime(
                [
                    "2000-01-03 9:00:00+00:00",
                    "2000-01-03 10:00:00+00:00",
                    "2000-01-03 12:00:00+00:00",
                    "2000-01-03 14:00:00+00:00",
                    "2000-01-03 16:00:00+00:00",
                ]
            )
        )
    ]
    # replace 9 AM with 8 AM
    index_levels = df_expected_2.index.names
    df_expected_2 = df_expected_2.reset_index()
    df_expected_2.loc[
        df_expected_2["event_start"] == "2000-01-03 9:00:00+00:00", "event_start"
    ] = pd.Timestamp("2000-01-03 8:00:00+00:00")
    df_expected_2 = df_expected_2.set_index(index_levels)

    pd.testing.assert_frame_equal(df_resampled_2, df_expected_2, check_dtype=True)
    # resolution updated
    assert df_resampled_2.event_resolution == downsampled_event_resolution
    # frequency updated
    assert df_resampled_2.event_frequency == downsampled_event_resolution

    # Check that the event frequency is not lost when taking a slice
    assert df_resampled_2.head(2).event_frequency == downsampled_event_resolution
    assert df_resampled_2.head(1).event_frequency == downsampled_event_resolution
    assert df_resampled_2.head(0).event_frequency == downsampled_event_resolution


def test_upsample_to_instantaneous(df_4111, test_source_a: BeliefSource):
    """Test upsampling deterministic beliefs about time slot event to instantaneous events."""
    df = df_4111
    df = df.resample_events(timedelta(minutes=0))
    assert df.event_resolution == timedelta(minutes=0)
    expected_values = [0, 0, 1000, 1000, 2000, 2000, 3000, 3000]
    expected_event_starts = [
        pd.Timestamp("2000-01-03T09:00+00"),
        pd.Timestamp("2000-01-03T09:15+00"),
        pd.Timestamp("2000-01-03T10:00+00"),
        pd.Timestamp("2000-01-03T10:15+00"),
        pd.Timestamp("2000-01-03T11:00+00"),
        pd.Timestamp("2000-01-03T11:15+00"),
        pd.Timestamp("2000-01-03T12:00+00"),
        pd.Timestamp("2000-01-03T12:15+00"),
    ]
    pd.testing.assert_index_equal(
        df.index.get_level_values(level="event_start"),
        pd.DatetimeIndex(expected_event_starts, name="event_start"),
    )
    assert df["event_value"].values.tolist() == expected_values


def make_input_df(start_hour: int) -> pd.DataFrame:
    start = pd.Timestamp("2026-02-04 00:00:00+01:00")

    event_starts = pd.date_range(
        start=start,
        periods=24,
        freq="1h",
    )

    df = pd.DataFrame(
        {
            "event_start": event_starts,
            "belief_time": pd.Timestamp("2026-02-03 11:19:45.121642+01:00"),
            "source": "toy-user",
            "cumulative_probability": 0.5,
            "event_value": range(len(event_starts)),
        }
    )
    df = df.iloc[start_hour : start_hour + 6]

    return df.set_index(
        ["event_start", "belief_time", "source", "cumulative_probability"]
    ).sort_index()


@pytest.mark.parametrize("start_hour", [6, 7])
@pytest.mark.parametrize(
    ["resolution", "expected_length", "expected_delta"],
    [
        (timedelta(hours=1), 6, 1),
        (timedelta(hours=2), 3, 2),
        (timedelta(hours=3), 2, 3),
    ],
)
def test_downsample_beliefs_df_alignment(
    start_hour, resolution, expected_length, expected_delta
):
    df = make_input_df(start_hour)

    col_att_dict = {
        "event_value": "mean",
        "source": "first",
        "belief_time": "max",
        "cumulative_probability": "mean",
    }

    result = downsample_beliefs_data_frame(
        df,
        event_resolution=resolution,
        col_att_dict=col_att_dict,
    )
    assert len(result) == expected_length
    assert result.index.get_level_values("event_start")[0].hour == start_hour
    assert (result.diff()[1:] == expected_delta).all().all()


def test_upsample_to_instantaneous_keep_only_most_recent_belief():
    """Test that resampling from non-instantaneous to instantaneous with keep_only_most_recent_belief=True
    produces exactly one belief per event_start (no duplicates at boundaries).

    Bug: at boundaries between events with different belief times, two entries would appear
    for the same event_start with different belief times, despite keep_only_most_recent_belief=True.
    """
    from timely_beliefs import BeliefSource, Sensor

    sensor = Sensor(name="test-sensor", event_resolution=timedelta(minutes=15))
    source = BeliefSource(name="test-source")
    start = datetime(2000, 1, 3, 9, tzinfo=pytz.utc)
    belief_time_old = datetime(2000, 1, 1, tzinfo=pytz.utc)
    belief_time_new = datetime(2000, 1, 2, tzinfo=pytz.utc)  # more recent

    # Three consecutive 15-minute events; the last event has a newer belief time
    beliefs = [
        TimedBelief(
            source=source,
            sensor=sensor,
            event_value=1.0,
            belief_time=belief_time_old,
            event_start=start,
            cumulative_probability=0.5,
        ),
        TimedBelief(
            source=source,
            sensor=sensor,
            event_value=2.0,
            belief_time=belief_time_old,
            event_start=start + timedelta(minutes=15),
            cumulative_probability=0.5,
        ),
        TimedBelief(
            source=source,
            sensor=sensor,
            event_value=3.0,
            belief_time=belief_time_new,
            event_start=start + timedelta(minutes=30),
            cumulative_probability=0.5,
        ),
    ]
    bdf = BeliefsDataFrame(sensor=sensor, beliefs=beliefs)

    # Without keep_only_most_recent_belief, the boundary at 9:30 has two entries
    # (one from each adjacent event, with their respective belief times)
    result_all = bdf.resample_events(timedelta(0))
    boundary_entries = result_all[
        result_all.index.get_level_values("event_start")
        == pd.Timestamp("2000-01-03T09:30+00")
    ]
    assert (
        len(boundary_entries) == 2
    ), "Expected 2 entries at the boundary (one per adjacent event belief time)"

    # With keep_only_most_recent_belief=True, each event_start should appear exactly once
    result = bdf.resample_events(timedelta(0), keep_only_most_recent_belief=True)
    assert result.event_resolution == timedelta(0)
    event_starts = result.index.get_level_values("event_start")
    assert event_starts.nunique() == len(
        result
    ), "Expected exactly one belief per event_start after keep_only_most_recent_belief=True"

    # Verify the value at the boundary (9:30) comes from the most recent belief (belief_time_new)
    boundary_entry = result[event_starts == pd.Timestamp("2000-01-03T09:30+00")]
    assert len(boundary_entry) == 1
    assert boundary_entry["event_value"].iloc[0] == 3.0
    assert boundary_entry.index.get_level_values("belief_time")[0] == pd.Timestamp(
        belief_time_new
    )


RESAMPLING_TEST_VALUES = [3, 1, np.nan, 4, 2, 8, 5, 7]


def quarter_hourly_beliefs(
    source_names: list[str],
    belief_times: list[str],
    cumulative_probabilities: list[float] | None = None,
    values: list[float] = RESAMPLING_TEST_VALUES,
) -> BeliefsDataFrame:
    """The same quarter-hourly values for each source and belief time, going up by 1 with each cumulative probability."""
    sensor = Sensor("test", event_resolution=timedelta(minutes=15))
    return BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                source,
                event_start=event_start,
                belief_time=pd.Timestamp(belief_time, tz="UTC"),
                cumulative_probability=cp,
                event_value=value + i,
            )
            for source in map(BeliefSource, source_names)
            for belief_time in belief_times
            for i, cp in enumerate(cumulative_probabilities or [0.5])
            for event_start, value in zip(
                pd.date_range(
                    "2025-01-01 10:00", periods=len(values), freq="15min", tz="UTC"
                ),
                values,
            )
        ]
    )


@pytest.mark.parametrize("by_horizon", [False, True])
@pytest.mark.parametrize(
    "source_names, belief_times",
    [
        (["A"], ["2024-12-31"]),
        (["A", "B"], ["2024-12-31"]),
        (["A"], ["2024-12-30", "2024-12-31"]),
    ],
    ids=["one belief per event", "two sources", "two belief times"],
)
@pytest.mark.parametrize(
    "method, downsampled, upsampled",
    [
        ("mean", [8 / 3, 22 / 4], [3, 3, 3, 1, 1, 1]),
        ("sum", [8, 22], [1, 1, 1, 1 / 3, 1 / 3, 1 / 3]),
        ("max", [4, 8], [3, 3, 3, 1, 1, 1]),
        ("min", [1, 2], [3, 3, 3, 1, 1, 1]),
        ("first", [3, 2], [3, 3, 3, 1, 1, 1]),
        ("last", [4, 7], [3, 3, 3, 1, 1, 1]),
    ],
)
def test_resampling_methods(
    method, downsampled, upsampled, source_names, belief_times, by_horizon
):
    """Each method gives the same values, however many sources and belief times there are, and ignores missing values."""
    df = quarter_hourly_beliefs(source_names, belief_times)
    if by_horizon:
        df = df.convert_index_from_belief_time_to_horizon()
    for resolution, expected in (
        (timedelta(hours=1), downsampled),
        (timedelta(minutes=5), upsampled),
    ):
        resampled = df.resample_events(
            resolution, method=method, keep_only_most_recent_belief=False
        )
        assert resampled.event_resolution == resolution
        assert resampled.index.names == df.index.names
        if by_horizon:
            if len(belief_times) == 1 and len(source_names) == 1:
                # Each event has its own horizon, so there is one belief per event
                assert list(resampled["event_value"])[: len(expected)] == approx(
                    expected
                )
                continue
            resampled = resampled.convert_index_from_belief_horizon_to_time()
        beliefs = resampled.groupby(level=["source", "belief_time"])
        assert len(beliefs) == len(source_names) * len(belief_times)
        for _, belief in beliefs:
            assert list(belief["event_value"])[: len(expected)] == approx(expected)


@pytest.mark.parametrize("source_names", [["A"], ["A", "B"]])
@pytest.mark.parametrize(
    "method, expected",
    [("mean", 2), ("sum", 4), ("max", 3), ("min", 1), ("first", 3), ("last", 1)],
)
def test_resampling_methods_ignore_missing_values_at_the_edges(
    method, expected, source_names
):
    """The first and last values of an hour are those of the first and last quarter-hours that have one."""
    df = quarter_hourly_beliefs(
        source_names, ["2024-12-31"], values=[np.nan, 3, 1, np.nan]
    )
    df = df.resample_events(
        timedelta(hours=1), method=method, keep_only_most_recent_belief=True
    )
    assert list(df["event_value"]) == [expected] * len(source_names)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("mean", {1: 0.25, 1.5: 0.5, 2: 0.25}),
        ("sum", {2: 0.25, 3: 0.5, 4: 0.25}),
        ("max", {1: 0.25, 2: 0.75}),
        ("min", {1: 0.75, 2: 0.25}),
        ("first", {1: 0.5, 2: 0.5}),
        ("last", {1: 0.5, 2: 0.5}),
    ],
)
def test_resampling_methods_on_probabilistic_beliefs(method, expected):
    """Two events, each with equal chances of 1 and 2, make up one event with the chances of each outcome."""
    df = quarter_hourly_beliefs(["A", "B"], ["2024-12-31"], [0.5, 1], values=[1, 1])
    df = df.resample_events(timedelta(minutes=30), method=method)
    for _, belief in df.groupby(level="source"):
        assert list(belief["event_value"]) == approx(list(expected.keys()))
        assert list(belief.index.get_level_values("cumulative_probability")) == approx(
            np.cumsum(list(expected.values()))
        )


@pytest.mark.parametrize("method", ["mean", "sum", "max", "min", "first", "last"])
def test_resampling_one_event_keeps_close_values_apart(method):
    """An event made up of one other event has the same chances, also of values that are close together."""
    df = quarter_hourly_beliefs(["A", "B"], ["2024-12-31"], [0.5, 1], values=[1])
    df["event_value"] /= 10
    df = df.resample_events(timedelta(hours=1), method=method)
    for _, belief in df.groupby(level="source"):
        assert list(belief["event_value"]) == approx([0.1, 0.2])
        assert list(belief.index.get_level_values("cumulative_probability")) == approx(
            [0.5, 1]
        )


@pytest.mark.parametrize(
    "method, expected",
    [("first", [10, 11]), ("last", [40, 41])],
)
@pytest.mark.parametrize("n_missing", [0, 1])
def test_first_and_last_are_exact_on_probabilistic_beliefs(method, expected, n_missing):
    """The chances of the first and last values are not estimated, however many events there are."""
    missing = [np.nan] * n_missing
    df = quarter_hourly_beliefs(
        ["A", "B"],
        ["2024-12-31"],
        [0.5, 1],
        values=[*missing, 10, 20, 30, 40, *missing],
    )
    df = df.resample_events(
        timedelta(hours=2),
        method=method,
        keep_only_most_recent_belief=True,
    )
    for _, belief in df.groupby(level="source"):
        assert list(belief["event_value"]) == expected
        assert list(belief.index.get_level_values("cumulative_probability")) == [0.5, 1]


@pytest.mark.parametrize("keep_nan_values", [False, True])
@pytest.mark.parametrize("resolution", ["PT15M", "P1M"])
@pytest.mark.parametrize("method", ["mean", "sum", "max"])
def test_upsampling_does_not_fill_missing_values(method, resolution, keep_nan_values):
    """A missing value stays missing, rather than taking the value of another source or event."""
    sensor = Sensor("test", event_resolution=resolution)
    starts = pd.date_range(
        "2025-01-01",
        periods=2,
        freq="15min" if resolution == "PT15M" else "MS",
        tz="UTC",
    )
    values = {("A", 0): 3, ("B", 0): np.nan, ("A", 1): np.nan, ("B", 1): 6}
    df = BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                BeliefSource(source),
                event_start=starts[i],
                belief_time=pd.Timestamp("2024-12-31", tz="UTC"),
                event_value=value,
            )
            for (source, i), value in values.items()
        ]
    )
    df = df.resample_events(
        "PT5M" if resolution == "PT15M" else "P1D",
        method=method,
        keep_only_most_recent_belief=True,
        keep_nan_values=keep_nan_values,
    )
    n_per_event = [3, 3] if resolution == "PT15M" else [31, 28]
    for (source, i), value in values.items():
        event_end = starts[i + 1] if i == 0 else None
        event_starts = df.index.get_level_values("event_start")
        in_event = event_starts < event_end if event_end else event_starts >= starts[1]
        names = df.index.get_level_values("source").map(lambda s: s.name)
        result = df["event_value"][in_event & (names == source)]
        if np.isnan(value):
            assert len(result) == (n_per_event[i] if keep_nan_values else 0)
            assert result.isna().all()
        else:
            share = value / n_per_event[i] if method == "sum" else value
            assert list(result) == approx([share] * n_per_event[i])


@pytest.mark.parametrize("n_values", [2, 4])
@pytest.mark.parametrize("source_names", [["A"], ["A", "B"]])
@pytest.mark.parametrize("method", ["mean", "sum", "max", "min", "first", "last"])
def test_downsampling_only_missing_values(method, source_names, n_values):
    """An hour without any value gets one belief per source, without a value (so its sum is not 0)."""
    df = quarter_hourly_beliefs(
        source_names, ["2024-12-31"], values=[np.nan] * n_values
    )
    df = df.resample_events(
        timedelta(hours=1), method=method, keep_only_most_recent_belief=True
    )
    assert len(df) == len(source_names)
    assert df["event_value"].isna().all()


def beliefs_revised_after_a_day(
    old: dict[str, list[float]], new: dict[str, list[float]]
) -> BeliefsDataFrame:
    """Quarter-hourly events, for which each source replaces its old values by its new values a day later."""
    sensor = Sensor("test", event_resolution=timedelta(minutes=15))
    sources = {name: BeliefSource(name) for name in old}
    return BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                sources[name],
                event_start=event_start,
                belief_time=pd.Timestamp(belief_time, tz="UTC"),
                event_value=value,
            )
            for belief_time, values in (("2024-12-01", old), ("2024-12-02", new))
            for name in values
            for event_start, value in zip(
                pd.date_range(
                    "2025-01-01", periods=len(values[name]), freq="15min", tz="UTC"
                ),
                values[name],
            )
        ]
    )


@pytest.mark.parametrize("by_horizon", [False, True])
@pytest.mark.parametrize("source_names", [["a"], ["a", "b"]])
@pytest.mark.parametrize(
    "method, expected",
    [
        ("mean", 250),
        ("sum", 1000),
        ("max", 400),
        ("min", 100),
        ("first", 100),
        ("last", 400),
    ],
)
def test_downsampling_only_the_most_recent_beliefs(
    method, expected, source_names, by_horizon
):
    """Older beliefs about the same events do not affect the result."""
    df = beliefs_revised_after_a_day(
        old={name: [1, 2, 3, 4000] for name in source_names},
        new={name: [100, 200, 300, 400] for name in source_names},
    )
    if by_horizon:
        df = df.convert_index_from_belief_time_to_horizon()
    result = df.resample_events(
        timedelta(hours=1), method=method, keep_only_most_recent_belief=True
    )
    assert list(result["event_value"]) == approx([expected] * len(source_names))
    assert result.event_resolution == timedelta(hours=1)
    assert result.sensor == df.sensor
    assert result.index.names == df.index.names
    if not by_horizon:
        assert set(result.index.get_level_values("belief_time")) == {
            pd.Timestamp("2024-12-02", tz="UTC")
        }


@pytest.mark.parametrize("source_names", [["a"], ["a", "b"]])
def test_upsampling_only_the_most_recent_beliefs(source_names):
    """Each sub-event gets the most recent belief only."""
    df = beliefs_revised_after_a_day(
        old={name: [1, 2] for name in source_names},
        new={name: [100, 200] for name in source_names},
    )
    result = df.resample_events(timedelta(minutes=5), keep_only_most_recent_belief=True)
    for name in source_names:
        values = result[result.index.get_level_values("source").map(str) == name]
        assert list(values["event_value"]) == 3 * [100] + 3 * [200]


def test_resampling_only_the_most_recent_beliefs_with_missing_values():
    """A missing value does not replace an older value, and events without any value are kept."""
    nan = np.nan
    df = beliefs_revised_after_a_day(
        # Source b revises nothing, and misses its first value
        old={"a": [1, 2, 3, nan], "b": [nan, 10, 10, 10]},
        new={"a": [100, nan, 300, nan]},
    )
    kwargs = dict(keep_only_most_recent_belief=True)
    result = df.resample_events(timedelta(hours=1), **kwargs)
    assert list(result["event_value"]) == approx([(100 + 2 + 300) / 3, 10])
    assert set(result.index.get_level_values("event_start")) == {
        pd.Timestamp("2025-01-01", tz="UTC")
    }
    result = df.resample_events(timedelta(minutes=5), keep_nan_values=True, **kwargs)
    assert len(result) == 2 * 4 * 3
    assert result["event_value"].isna().sum() == 2 * 3


@pytest.mark.parametrize("source_names", [["A"], ["A", "B"]])
def test_sum_over_a_gap_is_not_zero(source_names):
    """An hour without any beliefs gets no value."""
    df = quarter_hourly_beliefs(source_names, ["2024-12-31"], values=[1] * 12)
    hours = df.index.get_level_values("event_start").hour
    df = df[hours != 11].resample_events(timedelta(hours=1), method="sum")
    assert list(df["event_value"].dropna()) == [4, 4] * len(source_names)


@pytest.mark.parametrize(
    "method, monthly, daily",
    [
        ("sum", 31 * 2, 2 / 31),
        ("max", 2, 2),
        ("first", 2, 2),
    ],
)
def test_resampling_methods_with_calendar_units(method, monthly, daily):
    """Calendar months are split and aggregated by their own number of days, also for several sources."""

    def beliefs(resolution: str, starts: pd.DatetimeIndex) -> BeliefsDataFrame:
        sensor = Sensor(
            "test", event_resolution=resolution, timezone="Europe/Amsterdam"
        )
        return BeliefsDataFrame(
            [
                TimedBelief(
                    sensor,
                    source,
                    event_start=start,
                    belief_time=pd.Timestamp("2024-12-31", tz="UTC"),
                    event_value=2,
                )
                for source in map(BeliefSource, ("A", "B"))
                for start in starts
            ]
        )

    days = pd.date_range("2025-03-01", periods=31, freq="D", tz="Europe/Amsterdam")
    per_month = beliefs("P1D", days).resample_events("P1M", method=method)
    assert list(per_month["event_value"]) == approx([monthly] * 2)
    per_day = beliefs("P1M", days[:1]).resample_events("P1D", method=method)
    assert list(per_day["event_value"]) == approx([daily] * 31 * 2)


def test_resampling_with_an_unknown_method():
    """A method that is not supported is refused."""
    with pytest.raises(NotImplementedError):
        quarter_hourly_beliefs(["A", "B"], ["2024-12-31"]).resample_events(
            timedelta(hours=1), method="median"
        )
    with pytest.raises(ValueError, match="Unsupported resampling method 'median'"):
        quarter_hourly_beliefs(["A"], ["2024-12-31"]).resample_events(
            timedelta(minutes=5), method="median"
        )


@pytest.mark.parametrize("method", ["mean", "sum", "max", "min", "first", "last"])
@pytest.mark.parametrize(
    "from_resolution, freq, to_resolution",
    [("PT15M", "15min", "PT1H"), ("P1M", "MS", "P3M")],
)
def test_downsampling_single_values_agrees_with_joining_distributions(
    monkeypatch, from_resolution, freq, to_resolution, method
):
    """Beliefs that are single values are aggregated without joining distributions, with the same result."""
    sensor = Sensor("test", event_resolution=from_resolution)
    # The data starts halfway the first new event, and its last new event only has missing values
    starts = pd.date_range(
        "2025-02-01 00:30" if freq == "15min" else "2025-02-01",
        periods=8,
        freq=freq,
        tz="UTC",
    )
    df = BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                source,
                event_start=event_start,
                belief_time=pd.Timestamp("2024-12-31", tz="UTC"),
                event_value=value * factor,
            )
            for source, factor in ((BeliefSource("A"), 1), (BeliefSource("B"), 10))
            for event_start, value in zip(
                starts, [3, 1, np.nan, 4, 2, 8] + 2 * [np.nan]
            )
        ]
    )
    bins = pd.Grouper(freq=resolution_to_bins(parse_resolution(to_resolution)), level=0)
    expected = df.groupby([bins, "source"], group_keys=False).apply(
        lambda x: probabilistic_nan_aggregate(
            x, parse_resolution(to_resolution), df.event_resolution, method=method
        )
    )

    def fail(*args, **kwargs):
        raise AssertionError("There are no distributions to join.")

    monkeypatch.setattr(belief_utils, "probabilistic_nan_aggregate", fail)
    result = df.resample_events(
        to_resolution, method=method, keep_only_most_recent_belief=True
    )
    assert list(result["event_value"]) == approx(
        list(expected["event_value"]), nan_ok=True
    )
    for level in ("belief_time", "source", "cumulative_probability"):
        assert list(result.index.get_level_values(level)) == list(
            expected.index.get_level_values(level)
        )
    # New events start on the clock or with the calendar, instead of with the data
    new_starts = {
        "PT1H": [f"2025-02-01 0{hour}:00" for hour in range(3)],
        "P3M": ["2025-01-01", "2025-04-01", "2025-07-01"],
    }[to_resolution]
    assert list(result.event_starts) == [
        pd.Timestamp(start, tz="UTC") for start in new_starts for _ in range(2)
    ]


@pytest.mark.parametrize("n_belief_times", [1, 2])
def test_upsampling_does_not_repeat_beliefs(n_belief_times):
    """Each belief is repeated for its own sub-events only, and keeps its own belief time.

    It is not repeated at the belief times of other events,
    which would make the number of beliefs grow with the square of the number of events.
    """
    sensor = Sensor("test", event_resolution=timedelta(minutes=15))
    df = BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                source,
                event_start=event_start,
                belief_time=event_start + timedelta(minutes=15 + s, hours=b),
                event_value=100 * s + 10 * e + b,
            )
            for s, source in enumerate(map(BeliefSource, ["A", "B"]))
            for e, event_start in enumerate(
                pd.date_range("2025-01-01", periods=4, freq="15min", tz="UTC")
            )
            for b in range(n_belief_times)
        ]
    )
    result = df.resample_events(timedelta(minutes=5))
    assert len(result) == 3 * len(df)
    index = result.index.to_frame(index=False)
    index["event_start"] = index["event_start"].dt.floor("15min")
    assert list(result["event_value"]) == [
        df["event_value"][tuple(belief)] for belief in index.itertuples(index=False)
    ]


@pytest.mark.parametrize("method", ["mean", "first", "last"])
def test_downsampling_does_not_depend_on_the_order_of_rows(method):
    """Beliefs are aggregated in order of event start, also if the frame is not sorted."""
    df = quarter_hourly_beliefs(["A", "B"], ["2024-12-31"], values=[3, 1, 4, 2])
    expected = df.resample_events(timedelta(hours=1), method=method)
    result = df.iloc[::-1].resample_events(timedelta(hours=1), method=method)
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("keep_nan_values", [False, True])
def test_upsampling_beliefs_that_became_unknown(keep_nan_values):
    """A missing value that is newer than a known value only shows up if we ask for missing values."""
    df = quarter_hourly_beliefs(
        ["A", "B"], ["2024-12-30", "2024-12-31"], values=[3, 1]
    ).sort_index()
    df.iloc[2, 0] = np.nan  # the newer belief of A about the first event
    result = df.resample_events(timedelta(minutes=5), keep_nan_values=keep_nan_values)
    assert len(result) == 3 * (len(df) if keep_nan_values else len(df) - 1)
    assert result["event_value"].isna().sum() == (3 if keep_nan_values else 0)


def beliefs_at(
    event_starts: list[str] | pd.DatetimeIndex,
    values: list[float] | None = None,
    source_names: tuple[str, ...] = ("A",),
    resolution: timedelta = timedelta(minutes=15),
    timezone: str = "Europe/Amsterdam",
    belief_times: tuple[str, ...] = ("2020-01-01",),
) -> BeliefsDataFrame:
    """Beliefs about events starting at the given local times. By default, their values count up from 0."""
    if not isinstance(event_starts, pd.DatetimeIndex):
        event_starts = pd.DatetimeIndex(event_starts, tz=timezone)
    values = range(len(event_starts)) if values is None else values
    sensor = Sensor("test", event_resolution=resolution, timezone=timezone)
    return BeliefsDataFrame(
        [
            TimedBelief(
                sensor,
                source,
                event_start=event_start,
                belief_time=pd.Timestamp(belief_time, tz="UTC"),
                event_value=value,
            )
            for source in [BeliefSource(name) for name in source_names]
            for belief_time in belief_times
            for event_start, value in zip(event_starts, values)
        ]
    ).sort_index()  # Events in the hour that the clock repeats may be out of order


def local_times(df: BeliefsDataFrame) -> list[str]:
    return [start.strftime("%d %H:%M %z") for start in df.event_starts.unique()]


BOTH_TRACKS = pytest.mark.parametrize("source_names", [("A",), ("A", "B")])


@BOTH_TRACKS
@pytest.mark.parametrize(
    "origin, expected, values",
    [
        ("clock", ["01:00", "02:00", "03:00"], [0.5, 3.5, 6.5]),
        ("start", ["01:30", "02:30"], [1.5, 5.5]),
    ],
)
def test_downsampling_starts_on_the_clock_or_with_the_data(
    source_names, origin, expected, values
):
    starts = pd.date_range(
        "2025-01-01 01:30", periods=8, freq="15min", tz="Europe/Amsterdam"
    )
    df = beliefs_at(starts, source_names=source_names)
    # The order of the rows does not matter
    for frame in (df, df.iloc[::-1]):
        result = frame.resample_events(timedelta(hours=1), origin=origin)
        assert local_times(result) == [f"01 {start} +0100" for start in expected]
        assert (
            list(result.xs(result.sources[0], level="source")["event_value"]) == values
        )


@BOTH_TRACKS
@pytest.mark.parametrize("method, values", [("first", [0, 2]), ("last", [1, 5])])
def test_downsampling_on_the_clock_takes_first_and_last_by_time(
    source_names, method, values
):
    starts = pd.date_range(
        "2025-01-01 01:30", periods=6, freq="15min", tz="Europe/Amsterdam"
    )
    df = beliefs_at(starts, source_names=source_names).iloc[::-1]
    result = df.resample_events(timedelta(hours=1), origin="clock", method=method)
    result = result.xs(result.sources[0], level="source")
    assert list(result["event_value"]) == values


@BOTH_TRACKS
@pytest.mark.parametrize("origin", ["clock", "start"])
def test_downsampling_an_event_whose_first_value_is_missing(source_names, origin):
    """The event starts when it starts, not with its first value (see GH issue 295)."""
    starts = [f"2025-01-01 10:{minute}" for minute in ("00", "15", "30", "45")]
    df = beliefs_at(starts, [np.nan, 3, 1, 4], source_names)
    result = df.resample_events(timedelta(hours=1), origin=origin, method="sum")
    assert local_times(result) == ["01 10:00 +0100"]
    assert list(result["event_value"]) == [8] * len(source_names)


def test_downsampling_probabilistic_beliefs_whose_first_event_is_missing():
    """Joining distributions starts events on the clock, too."""
    df = probabilistic_beliefs_with_one_belief_time()  # from midnight, for 2 hours
    df = df[df.event_starts.hour == 1].resample_events(timedelta(hours=2))
    assert list(df.event_starts.unique()) == [pd.Timestamp("2025-01-01", tz="UTC")]


@BOTH_TRACKS
@pytest.mark.parametrize(
    "day, hours, expected",
    [
        # At 02:00, the clock moves to 03:00
        (
            "2025-03-30",
            2,
            {"00:00 +0100": 4, "01:00 +0100": 2, "04:00 +0200": 4, "06:00 +0200": 4},
        ),
        # At 03:00, the clock moves back to 02:00
        (
            "2025-10-26",
            2,
            {"00:00 +0200": 4, "02:00 +0200": 2, "02:00 +0100": 4, "04:00 +0100": 4},
        ),
        (
            "2025-10-26",
            1,
            {"00:00 +0200": 2, "01:00 +0200": 2, "02:00 +0200": 2, "02:00 +0100": 2},
        ),
        # Days start at midnight, however long they last
        ("2025-03-30", 24, {"00:00 +0100": 46}),
        ("2025-10-26", 24, {"00:00 +0200": 50}),
    ],
)
def test_downsampling_on_the_clock_when_it_changes(source_names, day, hours, expected):
    """Each value counts once, and new events after the clock change start on the clock again."""
    starts = pd.date_range(day, periods=60, freq="30min", tz="Europe/Amsterdam")
    df = beliefs_at(starts, [1] * 60, source_names, timedelta(minutes=30))
    result = df.resample_events(timedelta(hours=hours), origin="clock", method="sum")
    result = result.xs(result.sources[0], level="source")
    assert result["event_value"].sum() == 60
    result = result.iloc[: len(expected)]
    times = [start.strftime("%H:%M %z") for start in result.event_starts]
    assert dict(zip(times, result["event_value"])) == expected


@BOTH_TRACKS
@pytest.mark.parametrize("hours", [1, 2, 3, 5, 24, 48])
@pytest.mark.parametrize("day", ["2025-03-29", "2025-10-25"])
def test_downsampling_on_the_clock_does_not_depend_on_other_data(
    source_names, day, hours
):
    """Leaving out what came before gives the same new events, except for those cut through."""
    starts = pd.date_range(day, periods=72, freq="1h", tz="Europe/Amsterdam")
    df = beliefs_at(starts, source_names=source_names, resolution=timedelta(hours=1))
    all_events = df.resample_events(timedelta(hours=hours), origin="clock")
    for cut in range(1, 72, 5):
        some_events = df[df.event_starts >= starts[cut]].resample_events(
            timedelta(hours=hours), origin="clock"
        )
        assert some_events.event_starts.isin(all_events.event_starts).all()
        whole = some_events[some_events.event_starts >= starts[cut]]
        pd.testing.assert_frame_equal(
            whole, all_events[all_events.event_starts.isin(whole.event_starts)]
        )


@BOTH_TRACKS
def test_downsampling_on_the_clock_of_the_sensor(source_names):
    """New events follow the timezone of the sensor, also if the event starts are in another one."""
    starts = pd.date_range(
        "2025-01-01 10:15", periods=6, freq="15min", tz="Asia/Kolkata"
    )
    df = beliefs_at(starts, source_names=source_names, timezone="Asia/Kolkata")
    result = df.convert_timezone_of_event_timing_index("UTC").resample_events(
        timedelta(hours=1), origin="clock"
    )
    assert local_times(result) == ["01 04:30 +0000", "01 05:30 +0000"]


def test_downsampling_a_day_without_midnight():
    """In Cairo, the clock moved from 00:00 to 01:00 on April 30th, 2010.

    The date is old on purpose: the lowest supported pytz doesn't know that Egypt has changed its clocks again since 2023.
    """
    starts = pd.date_range("2010-04-29 22:00", periods=5, freq="1h", tz="Africa/Cairo")
    df = beliefs_at(starts, resolution=timedelta(hours=1), timezone="Africa/Cairo")
    result = df.resample_events(timedelta(days=1), origin="clock")
    assert local_times(result) == ["29 00:00 +0200", "30 01:00 +0300"]


def test_downsampling_on_the_clock_over_a_gap():
    """Hours without any beliefs are left out."""
    df = beliefs_at(["2025-01-01 01:30", "2025-01-01 05:30"])
    result = df.resample_events(timedelta(hours=1), origin="clock")
    assert local_times(result) == ["01 01:00 +0100", "01 05:00 +0100"]
    assert result.sensor == df.sensor
    assert result.event_resolution == timedelta(hours=1)


def test_downsampling_with_an_unknown_origin():
    with pytest.raises(ValueError, match="Unknown origin 'epoch'"):
        beliefs_at(["2025-01-01"]).resample_events(timedelta(hours=1), origin="epoch")


@pytest.mark.parametrize(
    "resolution, expected",
    [
        (timedelta(hours=1), ["10:00", "12:00"]),
        (timedelta(hours=2), ["10:00", "12:00"]),
        ("P1D", []),
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(source_names=("A", "B")),
        dict(belief_times=("2020-01-01", "2020-01-02")),
        dict(source_names=("A", "B"), belief_times=("2020-01-01", "2020-01-02")),
    ],
)
def test_resampling_instantaneous_readings_with_several_beliefs(
    resolution, expected, kwargs
):
    """Each source and belief time gives the same as when resampled by itself."""
    starts = pd.date_range(
        "2025-01-01 09:45", periods=12, freq="15min", tz="Europe/Amsterdam"
    )
    values = [*range(5), np.nan, *range(6, 12)]  # the value at 11:00 is missing
    df = beliefs_at(starts, values, resolution=timedelta(0), **kwargs)
    result = df.resample_events(resolution)
    assert local_times(result) == [f"01 {time} +0100" for time in expected]
    assert result.event_resolution == timedelta(0)
    assert result.sensor == df.sensor
    for (source, belief_time), beliefs in df.groupby(level=["source", "belief_time"]):
        alone = beliefs.resample_events(resolution)
        in_result = result[
            (result.sources == source) & (result.belief_times == belief_time)
        ]
        assert list(in_result["event_value"]) == list(alone["event_value"])
        assert list(in_result.event_starts) == list(alone.event_starts)


def test_resampling_only_the_most_recent_instantaneous_readings():
    df = beliefs_at(
        ["2025-01-01 10:00", "2025-01-01 10:15"],
        resolution=timedelta(0),
        source_names=("A", "B"),
        belief_times=("2020-01-01", "2020-01-02"),
    )
    result = df.resample_events(timedelta(hours=1), keep_only_most_recent_belief=True)
    assert len(result) == 2  # one per source
    assert set(result.belief_times) == {pd.Timestamp("2020-01-02", tz="UTC")}
