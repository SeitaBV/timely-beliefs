import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import pytz

import timely_beliefs as tb
from timely_beliefs.beliefs.utils import convert_to_timezone
from timely_beliefs.examples import get_example_df, get_examples_path
from timely_beliefs.tests.utils import assert_metadata_is_retained


@pytest.fixture(scope="module")
def csv_file(tmpdir_factory):
    """Save BeliefsDataFrame to csv."""

    get_example_df().to_csv("test.csv")
    yield
    os.remove("test.csv")


@pytest.fixture(scope="module")
def csv_nat_file(tmpdir_factory):
    """Save BeliefsDataFrame to csv, after including a NaT value."""

    df = get_example_df().reset_index()
    df.iloc[0, 1] = pd.NaT
    df = df.set_index(
        ["event_start", "belief_time", "source", "cumulative_probability"]
    )
    df.to_csv("test_NaT.csv")
    yield
    os.remove("test_NaT.csv")


def test_load_beliefs(csv_file):
    """Test loading BeliefsDataFrame from csv.
    The saved file does not contain the sensor information, and the sources are saved by their name.
    Therefore, we test the following functionality:
    - The user should specify the sensor upon loading
    - The user should be warned that the loaded sources are not of type BeliefSource.
    - The user should have the possibility to look up the saved source names by passing a list of sources.
    """

    # Load beliefs with pd.read_csv
    df = pd.read_csv("test.csv")
    df_copy = df.copy()
    with pytest.warns(UserWarning, match="created"):
        bdf = tb.BeliefsDataFrame(df, sensor=tb.Sensor("Sensor Y"))
    assert bdf.sensor.name == "Sensor Y"

    # Check that input frame was not altered
    # GH 34
    pd.testing.assert_frame_equal(df, df_copy)

    # Now load beliefs with tb.read_csv
    # No lookup should issue warning
    with pytest.warns(UserWarning, match="looking them up"):
        bdf = tb.read_csv("test.csv", sensor=tb.Sensor("Sensor Y"))
    for s in bdf.index.get_level_values("source"):
        assert isinstance(
            s, tb.BeliefSource
        )  # Source names automatically get converted to sources
    assert all(c == tb.BeliefSource for c in bdf.sources.map(type))

    # This lookup should fail
    with pytest.raises(ValueError, match="not in list"):
        tb.read_csv(
            "test.csv",
            sensor=tb.Sensor("Sensor Y"),
            look_up_sources=[tb.BeliefSource(name="Source X")],
        )

    # This lookup should succeed
    source_a, source_b = tb.BeliefSource("Source A"), tb.BeliefSource("Source B")
    bdf = tb.read_csv(
        "test.csv", sensor=tb.Sensor("Sensor Y"), look_up_sources=[source_a, source_b]
    )
    assert bdf.sensor.name == "Sensor Y"
    assert source_a in bdf.index.get_level_values("source")
    assert source_b in bdf.index.get_level_values("source")
    assert isinstance(bdf.index.get_level_values("event_start")[0], datetime)
    assert isinstance(bdf.index.get_level_values("belief_time")[0], datetime)


def test_load_beliefs_with_nat_values(csv_nat_file):
    """Test loading BeliefsDataFrame from csv containing one NaT belief_time value.

    The NaT value is an empty cell in the belief time column.
    The relevant row should be skipped, as requested using the combination of na_values and keep_default_na.
    """

    # Load beliefs with tb.read_csv
    df = tb.read_csv(
        "test_NaT.csv",
        sensor=tb.Sensor("Sensor Y"),
        source=tb.BeliefSource("Source A"),
        timezone="Europe/Amsterdam",
        na_values=[""],  # tells pd.read_csv to treat empty cells as NaN values
        keep_default_na=False,
    )
    assert len(df) == len(get_example_df()) - 1


def test_load_timezone_naive_data():
    """Test loading timezone naive time series data from csv.

    The test data is around a DST transition that lead to duplicate indices.
    """

    # Load only datetime and value columns with tb.read_csv
    sensor = tb.Sensor("Sensor X")
    source = tb.BeliefSource("Source A")
    path = os.path.join(get_examples_path(), "timezone_naive_sample.csv")
    timezone = "Europe/Amsterdam"
    df = tb.read_csv(
        path=path,
        timezone=timezone,
        sensor=sensor,
        source=source,
        belief_horizon=timedelta(0),
        usecols=["datetime", "value"],
    )
    assert len(df.event_starts.unique()) == 6

    # Load also the column describing when the data was recorded
    df = tb.read_csv(
        path=path,
        timezone=timezone,
        sensor=sensor,
        source=source,
        usecols=["datetime", "recorded", "value"],
    )
    assert len(df.event_starts.unique()) == 6

    # Reload while filtering by a column that ends up in the BeliefsDataFrame
    df = tb.read_csv(
        path=path,
        timezone=timezone,
        sensor=sensor,
        source=source,
        usecols=["datetime", "recorded", "value"],
        filter_by_column={"recorded": "2022-10-09 00:00"},
    )
    assert len(df.event_starts.unique()) == 5

    # Reload while filtering by a column that does not end up in the BeliefsDataFrame
    df = tb.read_csv(
        path=path,
        timezone=timezone,
        sensor=sensor,
        source=source,
        usecols=["datetime", "recorded", "value"],
        filter_by_column={"sensor": "X"},
    )
    assert len(df.event_starts.unique()) == 5
    assert "sensor" not in df.columns.names


def test_load_locale_datetime_data():
    """Test loading timezone naive time series data from csv.

    The test data is around a DST transition that lead to duplicate indices.
    """

    # Load only datetime and value columns with tb.read_csv
    sensor = tb.Sensor("Sensor X")
    source = tb.BeliefSource("Source A")
    path = os.path.join(get_examples_path(), "locale_datetime_sample.csv")
    timezone = "Europe/Amsterdam"
    df = tb.read_csv(
        path=path,
        timezone=timezone,
        sensor=sensor,
        source=source,
        belief_horizon=timedelta(0),
        usecols=["datetime", "value"],
        datetime_column_split=" - ",
    )
    assert len(df.event_starts.unique()) == 6


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ([], {}),
        ([pd.DataFrame()], {}),
        ([pd.Series()], {}),
        ([], {"sensor": tb.Sensor("test")}),
    ],
)
def test_empty_beliefs(args, kwargs):
    """Test construction of empty BeliefsDataFrame."""

    bdf = tb.BeliefsDataFrame(*args, **kwargs)
    assert bdf.empty
    if bdf.sensor:
        assert bdf.sensor.name == "test"
    else:
        assert bdf.event_resolution is None
    assert "event_value" in bdf
    for name in ["event_start", "belief_time", "source", "cumulative_probability"]:
        assert name in bdf.index.names

    # Check that initializing with self returns a copy of self
    # GH 34
    bdf_copy = bdf.copy()
    bdf = tb.BeliefsDataFrame(bdf)
    pd.testing.assert_frame_equal(bdf_copy, bdf)


@pytest.mark.parametrize(
    "missing_column_name, data, present_column_names",
    [
        (
            "event_start",
            [
                [1, datetime(2000, 1, 1, tzinfo=pytz.utc), 3, 4],
                [5, datetime(2000, 1, 1, tzinfo=pytz.utc), 7, 8],
            ],
            ["source", "belief_time", "cumulative_probability", "event_value"],
        ),
        (
            "belief_time",
            [
                [datetime(2000, 1, 1, tzinfo=pytz.utc), 2, 3, 4],
                [datetime(2000, 1, 1, tzinfo=pytz.utc), 6, 7, 8],
            ],
            ["event_start", "source", "cumulative_probability", "event_value"],
        ),
        (
            "source",
            [
                [
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    3,
                    4,
                ],
                [
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    7,
                    8,
                ],
            ],
            ["event_start", "belief_time", "cumulative_probability", "event_value"],
        ),
        (
            "event_value",
            [
                [
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    3,
                    4,
                ],
                [
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    datetime(2000, 1, 1, tzinfo=pytz.utc),
                    7,
                    8,
                ],
            ],
            ["event_start", "belief_time", "cumulative_probability", "source"],
        ),
    ],
)
def test_incomplete_beliefs(missing_column_name, data, present_column_names):
    """Test exceptions are thrown when input data is missing required column headers.
    Only cumulative_probability can be missed, since it is has a default value."""
    df = pd.DataFrame(data, columns=present_column_names)

    with pytest.raises(KeyError, match=missing_column_name):
        tb.BeliefsDataFrame(df)


@pytest.mark.parametrize(
    "invalid_column, data, column_names",
    [
        (
            "event_start",
            [[1, timedelta(), 3, 4]],
            ["event_start", "belief_horizon", "event_value", "source"],
        ),  # event_start is not a datetime
        (
            "event_start",
            [[datetime(2000, 1, 1), timedelta(), 3, 4]],
            ["event_start", "belief_horizon", "event_value", "source"],
        ),  # event_start is missing timezone
        (
            "belief_horizon",
            [[datetime(2000, 1, 1, tzinfo=pytz.utc), 2, 3, 4]],
            ["event_start", "belief_horizon", "event_value", "source"],
        ),  # belief_horizon is not a timedelta
        (
            "belief_time",
            [[datetime(2000, 1, 1, tzinfo=pytz.utc), 2, 3, 4]],
            ["event_start", "belief_time", "event_value", "source"],
        ),  # belief_time is not a datetime
        (
            "source",
            [[datetime(2000, 1, 1, tzinfo=pytz.utc), timedelta(), 3, None]],
            ["event_start", "belief_horizon", "event_value", "source"],
        ),  # source is None
    ],
)
def test_invalid_beliefs(invalid_column, data, column_names):
    """Test exceptions are thrown when input data is of the wrong type."""
    df = pd.DataFrame(data, columns=column_names)
    with pytest.raises(TypeError, match=invalid_column):
        tb.BeliefsDataFrame(df)


@pytest.mark.parametrize(
    "df_or_s, kwargs",
    [
        (
            pd.DataFrame(
                [[datetime(2000, 1, 1, tzinfo=pytz.utc), timedelta(), 3, 4]],
                columns=["event_start", "belief_horizon", "source", "event_value"],
            ),
            {"sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1))},
        ),
        (
            pd.DataFrame(
                [
                    [
                        datetime(2000, 1, 1, tzinfo=pytz.utc),
                        datetime(2000, 1, 1, hour=1, tzinfo=pytz.utc),
                        3,
                        4,
                    ]
                ],
                columns=["event_start", "belief_time", "source", "event_value"],
            ),
            {"sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1))},
        ),
        (
            pd.DataFrame(
                [[datetime(2000, 1, 1, tzinfo=pytz.utc), timedelta(), 4]],
                columns=["event_start", "belief_horizon", "event_value"],
            ),
            {
                "sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                "source": 3,
            },
        ),  # move source to keyword argument
        (
            pd.DataFrame(
                [[datetime(2000, 1, 1, tzinfo=pytz.utc), 4]],
                columns=["event_start", "event_value"],
            ),
            {
                "sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                "source": 3,
                "belief_horizon": timedelta(),
            },
        ),  # move source and belief_horizon to keyword argument
        (
            pd.DataFrame([[4]], columns=["event_value"]),
            {
                "sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                "source": 3,
                "belief_horizon": timedelta(),
                "event_start": datetime(2000, 1, 1, tzinfo=pytz.utc),
            },
        ),  # move source, belief_horizon and event_start to keyword argument
        (
            pd.Series([4]),
            {
                "sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                "source": 3,
                "belief_horizon": timedelta(),
                "event_start": datetime(2000, 1, 1, tzinfo=pytz.utc),
            },
        ),  # move source, belief_horizon and event_start to keyword argument and use Series instead of DataFrame
        (
            pd.Series(
                [4], index=pd.DatetimeIndex([datetime(2000, 1, 1, tzinfo=pytz.utc)])
            ),
            {
                "sensor": tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                "source": 3,
                "belief_horizon": timedelta(),
            },
        ),  # move source and belief_horizon keyword argument and use Series instead of DataFrame
    ],
)
def test_belief_setup_with_data_frame(df_or_s, kwargs):
    """Test different ways of setting up the same BeliefsDataFrame."""
    df_or_s_copy = df_or_s.copy()

    with pytest.warns(UserWarning, match="created"):
        bdf = tb.BeliefsDataFrame(df_or_s, **kwargs)
    assert bdf.event_starts[0] == datetime(2000, 1, 1, tzinfo=pytz.utc)
    assert (
        bdf.belief_times[0]
        == datetime(2000, 1, 1, tzinfo=pytz.utc) + bdf.event_resolution
    )
    assert bdf.belief_horizons[0] == timedelta()
    assert bdf.sources[0].name == "3"
    assert bdf.values[0] == 4

    # Check that input data frame or series was not altered
    # GH 34
    if isinstance(df_or_s, pd.DataFrame):
        pd.testing.assert_frame_equal(df_or_s, df_or_s_copy)
    elif isinstance(df_or_s, pd.Series):
        pd.testing.assert_series_equal(df_or_s, df_or_s_copy)

    # Check that initializing with self returns a copy of self
    # GH 34
    bdf_copy = bdf.copy()
    bdf = tb.BeliefsDataFrame(bdf)
    pd.testing.assert_frame_equal(bdf_copy, bdf)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (
            [],
            {
                "beliefs": [
                    tb.TimedBelief(
                        tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                        tb.BeliefSource(3),
                        4,
                        event_start=datetime(2000, 1, 1, tzinfo=pytz.utc),
                        belief_horizon=timedelta(),
                    )
                ]
            },
        ),
        (
            [
                [
                    tb.TimedBelief(
                        tb.Sensor(name="temp", event_resolution=timedelta(hours=1)),
                        tb.BeliefSource(3),
                        4,
                        event_start=datetime(2000, 1, 1, tzinfo=pytz.utc),
                        belief_horizon=timedelta(),
                    )
                ]
            ],
            {},
        ),
    ],
)
def test_belief_setup_with_timed_beliefs(args, kwargs):
    """Test different ways of setting up the same BeliefsDataFrame."""
    bdf = tb.BeliefsDataFrame(*args, **kwargs)
    assert bdf.event_starts[0] == datetime(2000, 1, 1, tzinfo=pytz.utc)
    assert (
        bdf.belief_times[0]
        == datetime(2000, 1, 1, tzinfo=pytz.utc) + bdf.event_resolution
    )
    assert bdf.belief_horizons[0] == timedelta()
    assert bdf.sources[0].name == "3"
    assert bdf.values[0] == 4
    tb.BeliefsDataFrame()


@pytest.mark.parametrize(
    "custom_event_resolution",
    [None, timedelta(0), timedelta(minutes=7, seconds=30), timedelta(hours=1)],
)
def test_converting_between_data_frame_and_series_retains_metadata(
    custom_event_resolution,
):
    """
    Test whether slicing of a BeliefsDataFrame into a BeliefsSeries retains the metadata.
    Test whether expanding dimensions of a BeliefsSeries into a BeliefsDataFrame retains the metadata.
    GH 220: Ensure event_resolution is retained even when it differs from sensor.event_resolution.
    """
    example_df = get_example_df()
    if custom_event_resolution is not None:
        example_df.event_resolution = custom_event_resolution
    df = example_df
    series = df["event_value"]
    assert_metadata_is_retained(
        series,
        original_df=example_df,
        is_series=True,
        event_resolution=custom_event_resolution,
    )

    # Test direct BeliefsSeries constructor
    series_constructed = tb.BeliefsSeries(series)
    assert_metadata_is_retained(
        series_constructed,
        original_df=example_df,
        is_series=True,
        event_resolution=custom_event_resolution,
    )

    # Test to_frame()
    df_from_to_frame = series.to_frame()
    assert_metadata_is_retained(
        df_from_to_frame,
        original_df=example_df,
        event_resolution=custom_event_resolution,
    )

    # Test BeliefsDataFrame(series)
    df_from_constructor = tb.BeliefsDataFrame(series)
    assert_metadata_is_retained(
        df_from_constructor,
        original_df=example_df,
        event_resolution=custom_event_resolution,
    )


def test_slicing_after_setting_metadata_retains_new_metadata():
    """Test whether slicing a column after changing the metadata of a BeliefsDataFrame returns the new metadata.

    GH 220: pandas caches sliced columns, so slicing before changing the metadata used to return the stale metadata on the next slice.
    """
    df = get_example_df()
    assert df["event_value"].event_resolution == timedelta(minutes=15)

    df.event_resolution = timedelta(minutes=7, seconds=30)
    assert df["event_value"].event_resolution == timedelta(minutes=7, seconds=30)

    other_sensor = tb.Sensor("other", event_resolution=timedelta(hours=1))
    df.sensor = other_sensor
    assert df["event_value"].sensor == other_sensor


def test_dropping_index_levels_retains_metadata():
    example_df = get_example_df()
    df = example_df.copy()
    df.index = df.index.get_level_values("event_start")  # drop all other index levels
    assert_metadata_is_retained(df, original_df=example_df)


@pytest.mark.parametrize("drop_level", [True, False])
def test_slicing_retains_metadata(drop_level):
    """
    Test whether slicing the index of a BeliefsDataFrame retains the metadata.
    """
    example_df = get_example_df()
    df = example_df
    df = df.xs("2000-01-03 10:00:00+00:00", level="event_start", drop_level=drop_level)
    print(df)
    assert_metadata_is_retained(df, original_df=example_df)


@pytest.mark.parametrize("resolution", [timedelta(minutes=30), timedelta(hours=2)])
def test_mean_resampling_retains_metadata(resolution):
    """
    Test whether mean resampling retains the metadata.

    Fails with pandas==1.0.0
    Succeeds with pandas==1.1.0
    """
    example_df = get_example_df()
    df = example_df
    df = df.resample(resolution, level="event_start").mean()
    print(df)
    assert_metadata_is_retained(
        df,
        original_df=example_df,
        event_resolution=example_df.event_resolution,
    )  # todo: the event_resolution metadata is only updated when resampling using df.resample_events(). A reason to override the original resample method, or otherwise something to document.


@pytest.mark.parametrize("resolution", [timedelta(minutes=30), timedelta(hours=2)])
def _test_agg_resampling_retains_metadata(resolution):
    """
    Test whether aggregate resampling retains the metadata.

    Fails with pandas==1.1.5
    """
    example_df = get_example_df()
    df = example_df
    df = df.reset_index(level=["belief_time", "source", "cumulative_probability"])
    df = df.resample(resolution).agg(
        {
            "event_value": np.nanmean,
            "source": "first",  # keep the only source
            "belief_time": "max",  # keep the latest belief
            "cumulative_probability": "prod",  # assume independent variables
        }
    )
    df = df.set_index(["belief_time", "source", "cumulative_probability"], append=True)
    print(df)
    assert_metadata_is_retained(
        df,
        original_df=example_df,
        event_resolution=example_df.event_resolution,
    )  # todo: the event_resolution metadata is only updated when resampling using df.resample_events(). A reason to override the original resample method, or otherwise something to document.


@pytest.mark.parametrize(
    "test_df",
    [
        "example_df",
        "empty_df",
    ],
)
def test_groupby_retains_metadata(test_df):
    """Test whether grouping by index level retains the metadata.

    Succeeds with pandas==1.0.0
    Fails with pandas==1.1.0
    Fixed with pandas==1.1.5
    Fails with pandas==1.3.0
    """
    if test_df == "example_df":
        original_df = get_example_df()
    elif test_df == "empty_df":
        original_df = tb.BeliefsDataFrame(sensor=tb.Sensor(name="test", unit="W"))
    else:
        raise NotImplementedError
    df = original_df.copy()

    def assert_function(x):
        print(x)
        assert_metadata_is_retained(x, original_df=original_df)
        return x

    df = df.groupby(level="event_start", group_keys=False).apply(
        lambda x: assert_function(x)
    )
    assert_metadata_is_retained(df, original_df=original_df)


def test_copy_series_retains_name_and_metadata():
    # GH 41
    df = get_example_df()
    sensor = df.sensor
    s = df["event_value"]
    assert s.sensor == sensor
    name = s.name
    s_copy = s.copy()
    assert s_copy.name == name
    assert s_copy.sensor == sensor


def test_init_from_beliefs_data_frame():
    """Check that input BeliefsDataFrame was not altered."""
    # GH 34
    df = get_example_df().rename(columns={"event_value": "reference_value"})
    df_copy = df.copy()
    tb.BeliefsDataFrame(df)
    pd.testing.assert_frame_equal(df, df_copy)


def test_init_from_beliefs_series():
    """Check that input BeliefsSeries was not altered."""
    # GH 34
    df = get_example_df().rename(columns={"event_value": "reference_value"})
    s = df["reference_value"]
    df_copy = df.copy()
    s_copy = s.copy()

    # check method using to_frame
    bdf = s.to_frame()
    pd.testing.assert_frame_equal(df, df_copy)  # original bdf was not altered
    pd.testing.assert_frame_equal(
        bdf, df_copy
    )  # new bdf retains altered column of original bdf
    pd.testing.assert_series_equal(s, s_copy)  # input BeliefsSeries was not altered

    # check method using class init
    bdf = tb.BeliefsDataFrame(s)
    pd.testing.assert_frame_equal(df, df_copy)  # original bdf was not altered
    pd.testing.assert_frame_equal(
        bdf, df_copy
    )  # new bdf retains altered column of original bdf
    pd.testing.assert_series_equal(s, s_copy)  # input BeliefsSeries was not altered


def test_groupby_does_not_retain_temporary_attribute():
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "y"])
    df.a = "b"
    assert df.a == "b"
    df2 = df.groupby("x", group_keys=False).apply(lambda x: x)
    assert not hasattr(df2, "a")
    df3 = df.groupby("x", group_keys=False).sum()
    assert not hasattr(df3, "a")


@pytest.mark.parametrize(
    "att, args",
    [
        # ("all", []),
        # ("any", []),
        # ("count", []),
        ("first", []),
        ("last", []),
        ("max", []),
        # ("mean", []),
        # ("median", []),
        ("min", []),
        ("prod", []),
        # ("sem", []),
        # ("size", []),
        # ("std", []),
        ("sum", []),
        # ("var", []),
        # ("apply", [lambda x: x]),
        # ("apply", [np.max])
        # ("apply", [np.min])
        # ("apply", [np.nanmean]),
        ("agg", ["first"]),
        ("agg", ["max"]),
        # ("agg", ["mean"]),
        ("agg", ["min"]),
        ("agg", ["sum"]),
        # ("agg", [{"y": "min"}]),
        # ("agg", [{"x": "min", "y": "max"}]),
    ],
)
def test_groupby_retains_subclass_attribute(att, args):
    """Checks on metadata propagation for subclassed DataFrames under groupby operations.

    Commented-out parameter combinations fail with pandas==1.1.5
    The relevant issue has to do with calling finalize after operations:
    see https://github.com/pandas-dev/pandas/issues/28283
    """

    METADATA = ["a"]

    class SubclassedSeries(pd.Series):
        _metadata = METADATA

        @property
        def _constructor(self):
            return SubclassedSeries

        @property
        def _constructor_expanddim(self):
            return SubclassedDataFrame

    class SubclassedDataFrame(pd.DataFrame):
        _metadata = METADATA

        @property
        def _constructor(self):
            return SubclassedDataFrame

        @property
        def _constructor_sliced(self):
            return SubclassedSeries

    df = SubclassedDataFrame([[1, 2], [3, 4]], columns=["x", "y"])
    df.a = "b"
    assert df.a == "b"
    df2 = getattr(df.groupby("x", group_keys=False), att)(*args)
    print(df2)
    assert df2.a == "b"


@pytest.mark.parametrize("constant", [1, -1, 3.14, timedelta(hours=1), ["TiledString"]])
def test_multiplication_with_constant_retains_metadata(constant):
    """Check whether the metadata is still there after multiplication."""
    # GH 35
    example_df = get_example_df()
    df = example_df * constant
    assert_metadata_is_retained(df, original_df=example_df)

    # Also check suggested workarounds from GH 35
    if constant == -1:
        df = -example_df
        assert_metadata_is_retained(df, original_df=example_df)

        df = example_df.abs()
        assert_metadata_is_retained(df, original_df=example_df)


def test_load_data_with_mixed_offsets(tmp_path):
    """Test loading timezone aware data whose offset changes across both DST transitions.

    Pandas 3 raises on such mixed offsets, where pandas 2 returned objects.
    """
    path = tmp_path / "mixed_offsets.csv"
    path.write_text(
        "datetime,value\n"
        "2024-03-31T01:00:00+01:00,31\n"
        "2024-03-31T03:00:00+02:00,27.6\n"
        "2024-10-27T02:00:00+02:00,15.6\n"
        "2024-10-27T02:00:00+01:00,13.4\n"
    )
    df = tb.read_csv(
        path=str(path),
        timezone="Europe/Amsterdam",
        sensor=tb.Sensor("Sensor X", timezone="Europe/Amsterdam"),
        source=tb.BeliefSource("Source A"),
        belief_horizon=timedelta(0),
        usecols=["datetime", "value"],
    )
    assert list(df.event_starts.tz_convert("UTC")) == [
        pd.Timestamp("2024-03-31T00:00", tz="UTC"),
        pd.Timestamp("2024-03-31T01:00", tz="UTC"),
        pd.Timestamp("2024-10-27T00:00", tz="UTC"),
        pd.Timestamp("2024-10-27T01:00", tz="UTC"),
    ]
    assert list(df["event_value"]) == [31, 27.6, 15.6, 13.4]


@pytest.mark.parametrize("with_belief_time", [True, False])
def test_load_day_first_data_with_mixed_offsets(tmp_path, with_belief_time):
    """Test that dayfirst also applies to datetimes with a mixed offset, in both datetime columns.

    The clock changes on 27 October 2024, and 3 November can be mistaken for March 11.
    """
    rows = [
        ("27/10/2024 02:00+0200", "26/10/2024 12:00+0200", 1),
        ("27/10/2024 02:00+0100", "26/10/2024 12:00+0200", 2),
        ("03/11/2024 02:00+0100", "02/11/2024 12:00+0100", 3),
    ]
    path = tmp_path / "day_first.csv"
    path.write_text(
        "event_start,belief_time,event_value\n"
        + "".join(",".join(map(str, row)) + "\n" for row in rows)
    )
    df = tb.read_csv(
        path=str(path),
        timezone="Europe/Amsterdam",
        sensor=tb.Sensor("Sensor X", timezone="Europe/Amsterdam"),
        source=tb.BeliefSource("Source A"),
        dayfirst=True,
        **(
            {"usecols": ["event_start", "belief_time", "event_value"]}
            if with_belief_time
            else {
                "usecols": ["event_start", "event_value"],
                "belief_horizon": timedelta(0),
            }
        ),
    )
    assert list(df.event_starts.tz_convert("UTC")) == [
        pd.Timestamp("2024-10-27T00:00", tz="UTC"),
        pd.Timestamp("2024-10-27T01:00", tz="UTC"),
        pd.Timestamp("2024-11-03T01:00", tz="UTC"),
    ]
    assert list(df["event_value"]) == [1, 2, 3]
    if with_belief_time:
        assert list(df.belief_times.tz_convert("UTC")) == [
            pd.Timestamp("2024-10-26T10:00", tz="UTC"),
            pd.Timestamp("2024-10-26T10:00", tz="UTC"),
            pd.Timestamp("2024-11-02T11:00", tz="UTC"),
        ]


@pytest.mark.parametrize("aware_first", [True, False])
def test_convert_to_timezone_refuses_aware_with_naive(aware_first):
    """Test that naive datetimes among timezone aware ones are refused, rather than silently taken to be in UTC.

    For example, a spreadsheet column with both date cells (naive datetimes) and texts with an offset.
    """
    datetimes = ["2024-10-27T02:00:00+02:00", datetime(2024, 10, 27, 5)]
    if not aware_first:
        datetimes.reverse()
    with pytest.raises(ValueError, match="Cannot mix"):
        convert_to_timezone(
            pd.Series(datetimes, dtype="object"),
            timezone_to_convert_to="Europe/Amsterdam",
            timezone_to_localize_to="Europe/Amsterdam",
        )
