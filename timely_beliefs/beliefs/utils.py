from __future__ import annotations

import math
import warnings
from datetime import datetime, timedelta
from typing import Literal, Union, get_args

import numpy as np
import pandas as pd
import pytz
from packaging import version
from pandas.core.groupby import DataFrameGroupBy
from pandas.tseries.frequencies import to_offset
from sqlalchemy.orm import Session

from timely_beliefs import BeliefSource, Sensor
from timely_beliefs import utils as tb_utils
from timely_beliefs.beliefs import classes
from timely_beliefs.beliefs.probabilistic_utils import (
    calculate_crps,
    get_expected_belief,
    get_median_belief,
    probabilistic_nan_aggregate,
)
from timely_beliefs.nominal_duration import NominalDuration, format_iso_duration
from timely_beliefs.sources import utils as source_utils

TimedeltaLike = Union[timedelta, str, pd.Timedelta]
# How to aggregate the values of events when downsampling (see BeliefsDataFrame.resample_events)
ResamplingMethod = Literal["mean", "sum", "max", "min", "first", "last"]
RESAMPLING_METHODS = get_args(ResamplingMethod)
# Where new events start when downsampling (see BeliefsDataFrame.resample_events)
ResamplingOrigin = Literal["start", "clock"]
RESAMPLING_ORIGINS = get_args(ResamplingOrigin)


def validate_resampling_origin(origin: str | None):
    if origin is not None and origin not in RESAMPLING_ORIGINS:
        raise ValueError(
            f"Unknown origin '{origin}'. Use one of {RESAMPLING_ORIGINS}, or None for the default."
        )


def select_most_recent_belief(
    df: "classes.BeliefsDataFrame",
    keep_nan_events: bool = False,
) -> "classes.BeliefsDataFrame":
    """Drop all but most recent (non-NaN) belief.

    :param keep_nan_events: If True, keep the most recent NaN belief about events for which a source has no other beliefs.
                            By default, such events are dropped, if any event has several beliefs by the same source.
    """

    if df.empty or df.lineage.unique_beliefs_per_event_per_source:
        return df

    if "belief_horizon" in df.index.names:
        timing_level, agg = "belief_horizon", "min"
    elif "belief_time" in df.index.names:
        timing_level, agg = "belief_time", "max"
    else:
        raise KeyError(
            "No belief_horizon or belief_time index level found in DataFrame."
        )
    event_level = "event_start" if "event_start" in df.index.names else "event_end"

    def level_codes(index: pd.MultiIndex, names: list) -> list:
        return [index.codes[index.names.index(name)] for name in names]

    # Drop NaN beliefs (i.e. beliefs whose event values are all NaN)
    # before selecting the most recent
    valid = pd.Series(df["event_value"].to_numpy()).notna()
    keep = (
        valid.groupby(level_codes(df.index, [event_level, timing_level, "source"]))
        .transform("any")
        .to_numpy()
    )
    if keep_nan_events:
        has_value = valid.groupby(level_codes(df.index, [event_level, "source"]))
        keep = keep | ~has_value.transform("any").to_numpy()
    if not keep.all():
        df = df[keep]
        if df.empty:
            return df

    # Keep the most recent belief per event and source, i.e. the minimum
    # belief horizon (or the maximum belief time), retaining all of its
    # probabilistic (cumulative probability) rows
    timing_values = df.index.get_level_values(timing_level)
    extreme = (
        pd.Series(timing_values.asi8)
        .groupby(level_codes(df.index, [event_level, "source"]))
        .transform(agg)
        .to_numpy()
    )
    return df[timing_values.asi8 == extreme]


def upsample_event_start(
    df: "classes.BeliefsDataFrame",
    output_resolution: timedelta,
    input_resolution: timedelta,
    fill_method: str | None = "ffill",
    split: bool = False,
) -> "classes.BeliefsDataFrame":
    """Upsample event_start (which must be the first index level) from input_resolution to output_resolution.

    :param split: If True, split each event value evenly over its sub-events, rather than repeating it.
    """

    # Check input
    if output_resolution > input_resolution:
        raise ValueError(
            f"Cannot use an upsampling policy to downsample from {input_resolution} to {output_resolution}."
        )
    if df.empty:
        return df

    # Ensure MultiIndex and event_start is first
    if df.index.names[0] != "event_start":
        raise KeyError("event_start must be the first index level.")

    # Special case: upsampling to instantaneous events (output_resolution == 0)
    # In this case, we cannot create multiple time points within an event,
    # so we just return the data as-is (with the understanding that timedelta(0) represents instantaneous events)
    if output_resolution == timedelta(0):
        return df.copy()

    if isinstance(input_resolution, NominalDuration):
        # Repeat each row as often as needed to cover its event
        positions, starts, shares = tb_utils.split_events(
            pd.DatetimeIndex(df.index.get_level_values("event_start")),
            input_resolution,
            output_resolution,
            getattr(getattr(df, "sensor", None), "timezone", None),
        )
        index = df.index[positions].to_frame()
        index["event_start"] = starts
        df = df.iloc[positions].copy()
        df.index = pd.MultiIndex.from_frame(index)
        if split:
            df["event_value"] = df["event_value"] * shares
        return df

    # Compute upsampling factor
    factor = int(input_resolution / output_resolution)
    if factor <= 1:
        return df.copy()

    # Repeat each event_start factor times, offset by output_resolution * k
    event_starts = df.index.get_level_values("event_start")
    offsets = np.arange(factor) * output_resolution
    expanded_event_starts = np.add.outer(event_starts.to_numpy(), offsets).ravel()

    # Repeat other index levels accordingly
    new_levels = []
    for name in df.index.names[1:]:
        vals = df.index.get_level_values(name).to_numpy()
        new_levels.append(np.repeat(vals, factor))

    # Combine into a new MultiIndex
    new_index = pd.MultiIndex.from_arrays(
        [expanded_event_starts, *new_levels], names=df.index.names
    )

    # Reindex to expanded grid
    df_expanded = df.reindex(df.index.repeat(factor))
    df_expanded.index = new_index
    if split:
        df_expanded["event_value"] /= factor

    if fill_method is None:
        return df_expanded
    elif fill_method == "ffill":
        # Each row is already repeated, so filling NaN values would copy another event, source or belief time
        return df_expanded
    else:
        raise NotImplementedError(f"Unknown fill method: {fill_method}")


def respect_event_resolution(grouper: DataFrameGroupBy, resolution):
    """Resample to make sure the df slice contains events with the same frequency as the given resolution.
    The input BeliefsDataFrame (see below) should represent beliefs about sequential sub-events formed by a single source
    at a single unique belief time.
    Extra beliefs are added with nan values.

    :Example:

    >>> df = df.groupby([pd.Grouper(freq="1D", level="event_start"), "belief_time", "source"], group_keys=False).pipe(respect_event_resolution, timedelta(hours=1))

    So don't pass a BeliefsDataFrame directly, but pipe it so that we receive a DataFrameGroupBy object, which we can
    iterate over to obtain a BeliefsDataFrame slice for a unique belief time, source and (in our example) day of
    events. We then make sure an event is stated explicitly for (in our example) each hour.
    """

    # We need to loop over each belief time in this slice, and reindex such that each subslice has rows for each event. Then recombine.

    # Get a list of n groups, one group for each belief_time with info about how we sliced and the actual slice
    groups = list(grouper.__iter__())

    # Describe the event_start bin for the slices (we take the first, because the slices share the same event_start bin)
    bin_size = grouper.keys[0].freq
    bin_start = groups[0][0][0]
    bin_end = bin_start + bin_size

    # Build up our new BeliefsDataFrame (by copying over and emptying the rows, the metadata should be copied over)
    df = groups[0][1].copy().iloc[0:0]
    for (
        group
    ) in (
        groups
    ):  # Loop over the groups (we grouped by unique belief time and unique source)
        # Get the BeliefsDataFrame for a unique belief time and source
        df_slice = group[1]
        if not df_slice.empty:
            lvl0 = initialize_index(
                start=bin_start,
                end=bin_end,
                resolution=resolution,
            )
            df = pd.concat(
                [
                    df,
                    tb_utils.replace_multi_index_level(
                        df_slice, level="event_start", index=lvl0, intersection=True
                    ),
                ],
                axis=0,
            )

    return df


def propagate_beliefs(
    df: "classes.BeliefsDataFrame",
) -> "classes.BeliefsDataFrame":
    """Propagate beliefs over time by filling NaN values.

    We do this by assuming beliefs propagate over time (ceteris paribus, you still believe what you believed before).
    That is, the most recent belief about an event is valid until a new belief is formed.
    If no previous belief has been formed for a certain event, the original NaN valued row will be kept.
    Requires deterministic data.

    For example:

                                                                                          temp_air  wind_speed  cloud_cover
    event_start               belief_time               source    cumulative_probability
    2022-07-01 02:00:00+02:00 2022-06-30 15:10:30+02:00 simulator 0.5                          NaN         NaN         0.94
                              2022-07-01 01:10:41+02:00 simulator 0.5                        13.61         NaN          NaN
                              2022-07-01 02:10:32+02:00 simulator 0.5                          NaN        2.88          NaN

    Becomes:

                                                                                          temp_air  wind_speed  cloud_cover
    event_start               belief_time               source    cumulative_probability
    2022-07-01 02:00:00+02:00 2022-06-30 15:10:30+02:00 simulator 0.5                          NaN         NaN         0.94
                              2022-07-01 01:10:41+02:00 simulator 0.5                        13.61         NaN         0.94
                              2022-07-01 02:10:32+02:00 simulator 0.5                        13.61        2.88         0.94
    """
    if df.lineage.probabilistic_depth != 1:
        raise NotImplementedError(
            "Propagating probabilistic beliefs is not yet implemented. Please file a GitHub issue."
        )
    return df.groupby(level=["event_start", "source"], group_keys=False).ffill()


def align_belief_times(
    df: "classes.BeliefsDataFrame",
    unique_belief_times,
) -> "classes.BeliefsDataFrame":
    """Align belief times such that each event has the same set of unique belief times.

    We do this by assuming beliefs propagate over time (ceteris paribus, you still believe what you believed before).
    That is, the most recent belief about an event is valid until a new belief is formed.
    If no previous belief has been formed, a row is still explicitly included with a NaN value.
    The input BeliefsDataFrame should represent beliefs about a single event formed by a single source.
    """

    if df.lineage.probabilistic_depth > 1:
        # Convert probabilistic beliefs: long → wide
        df_wide = beliefs_long_to_wide(df)

        # Reindex the belief_time level for each event_start/source combination
        # (this ensures each event has a full set of unique_belief_times)
        idx = pd.MultiIndex.from_product(
            [
                df_wide.index.get_level_values("event_start").unique(),
                unique_belief_times,
                df_wide.index.get_level_values("source").unique(),
            ],
            names=["event_start", "belief_time", "source"],
        )
        df_wide = df_wide.reindex(idx)

        # Compute forward-filled version within each (event_start, source) group
        ffilled = df_wide.groupby(level=["event_start", "source"]).ffill()

        # Only apply ffill to rows where *all* columns were NaN originally
        mask = df_wide.isna().all(axis=1)
        df_wide = df_wide.where(~mask, ffilled).dropna(how="all")

        # Convert probabilistic beliefs: wide → long
        df_aligned = beliefs_wide_to_long(df_wide)
    else:
        # Reindex the belief_time level for each event_start/source/cp combination
        # (this ensures each event has a full set of unique_belief_times)
        idx = pd.MultiIndex.from_product(
            [
                df.index.get_level_values("event_start").unique(),
                unique_belief_times,
                df.index.get_level_values("source").unique(),
                df.index.get_level_values("cumulative_probability").unique(),
            ],
            names=["event_start", "belief_time", "source", "cumulative_probability"],
        )
        df_aligned = (
            df.reindex(idx)
            .groupby(level=["event_start", "source", "cumulative_probability"])
            .ffill()
            .dropna(how="all")
        )

    # Preserve metadata (sensor, event_resolution, etc.)
    for attr in ("sensor", "event_resolution"):
        if hasattr(df, attr):
            setattr(df_aligned, attr, getattr(df, attr))

    return df_aligned


def beliefs_long_to_wide(df: "classes.BeliefsDataFrame") -> "classes.BeliefsDataFrame":
    """
    Convert a BeliefsDataFrame with 'cumulative_probability' in the index
    to a wide format where each cumulative_probability becomes a separate column.

    Output index: (event_start, belief_time, source)
    Output columns: event_value_<cp>
    """
    # Ensure cumulative_probability is a level in the index
    if "cumulative_probability" not in df.index.names:
        raise ValueError("Expected 'cumulative_probability' in the index")

    # Pivot the event_value column to wide format
    df_wide = (
        df["event_value"].unstack("cumulative_probability").rename_axis(columns=None)
    )

    # Optionally label columns explicitly (use the cp as suffix)
    df_wide.columns = ["event_value_{:g}".format(cp) for cp in df_wide.columns]

    return df_wide


def beliefs_wide_to_long(
    df_wide: "classes.BeliefsDataFrame",
) -> "classes.BeliefsDataFrame":
    """
    Convert a wide-format BeliefsDataFrame (with columns event_value_<cp>)
    back to the long format where 'cumulative_probability' is an index level.
    """
    # Identify columns that encode cumulative probabilities
    value_cols = [c for c in df_wide.columns if c.startswith("event_value_")]

    if not value_cols:
        raise ValueError("No event_value_<cp> columns found")

    # Extract cumulative probabilities from column names
    cps = [float(c.split("_")[-1]) for c in value_cols]

    # Melt back to long format
    df_long = (
        df_wide[value_cols]
        .rename(columns=dict(zip(value_cols, cps)))
        .stack()  # stack cps into a new level
        # Drop the cps a belief does not have, which pandas 3's stack no longer drops by itself
        .dropna()
        .rename("event_value")
        .to_frame()
    )

    df_long.index = df_long.index.set_names(
        ["event_start", "belief_time", "source", "cumulative_probability"]
    )

    return df_long


def get_event_bins(
    event_starts: pd.DatetimeIndex,
    resolution: timedelta | NominalDuration,
    origin: datetime | None,
    timezone: str | None,
) -> pd.DatetimeIndex | pd.Grouper:
    """Get what to group a frame with event starts in its index by, to combine its events into longer ones.

    See floor_event_starts for the origin. Calendar units always follow the calendar.
    """
    if isinstance(resolution, NominalDuration):
        return pd.Grouper(
            freq=tb_utils.resolution_to_bins(resolution), level="event_start"
        )
    return tb_utils.floor_event_starts(
        event_starts, resolution, origin, timezone
    ).rename("event_start")


def downsample_deterministic_beliefs(
    df: "classes.BeliefsDataFrame",
    output_resolution: timedelta | NominalDuration,
    input_resolution: timedelta | NominalDuration,
    method: str = "mean",
    origin: datetime | None = None,
) -> "classes.BeliefsDataFrame":
    """Aggregate the values of sequential events per belief time and source, given that each belief is a single value.

    This gives the same result as computing a joint probability distribution for each new event
    (see probabilistic_nan_aggregate), but handles all new events at once.
    Accordingly, the one outcome of each new event has a cumulative probability of 1.
    """
    source_codes, _ = pd.factorize(df.index.get_level_values("source").to_numpy())
    beliefs = pd.DataFrame(
        {
            "belief_time": df.index.get_level_values("belief_time"),
            "source": source_codes,
            "value": df["event_value"].to_numpy(dtype=float),
            "row": np.arange(len(df)),
        },
        index=df.event_starts.rename("event_start"),
    ).sort_index(kind="stable")

    weights = None
    if method == "mean":
        weights = tb_utils.get_mean_weights(beliefs.index, input_resolution)
    if weights is not None:
        beliefs["value"] *= weights
        beliefs["weight"] = np.where(beliefs["value"].isna(), np.nan, weights)

    bins = beliefs.groupby(
        [
            get_event_bins(
                beliefs.index,
                output_resolution,
                origin,
                df._calendar_timezone,
            ),
            "belief_time",
            "source",
        ]
    )
    if weights is not None:
        values = bins["value"].sum(min_count=1) / bins["weight"].sum(min_count=1)
    elif method == "sum":
        # Without any value, the sum is unknown, rather than 0
        values = bins["value"].sum(min_count=1)
    else:
        values = getattr(bins["value"], method)()

    # The first belief in each bin represents the bin
    joined = df.iloc[bins["row"].first().to_numpy()].copy()
    joined.index = pd.MultiIndex.from_arrays(
        [
            # Start each event with its bin, also if the data starts later
            values.index.get_level_values(0),
            joined.index.get_level_values("belief_time"),
            joined.index.get_level_values("source"),
            np.ones(len(joined)),
        ],
        names=["event_start", "belief_time", "source", "cumulative_probability"],
    )
    joined["event_value"] = values.to_numpy()
    return joined


def join_beliefs(
    df: "classes.BeliefsDataFrame",
    output_resolution: timedelta,
    input_resolution: timedelta,
    distribution: str | None = None,
    method: str = "mean",
    origin: datetime | None = None,
) -> "classes.BeliefsDataFrame":
    """
    Determine the joint belief about the time-aggregated event.
    The input BeliefsDataFrame slice should represent beliefs about sequential sub-events formed by a single source
    at a single unique belief time (in case of downsampling), or about a single super-event (in case of upsampling).
    The slice may contain deterministic beliefs (which require a single row) and probabilistic beliefs (which require
    multiple rows).
    """

    if output_resolution > input_resolution:
        # Create new BeliefsDataFrame with downsampled event_start
        to_nominal = isinstance(output_resolution, NominalDuration)
        if input_resolution == timedelta(0) or not (
            tb_utils.fits_in(input_resolution, output_resolution)
            if to_nominal
            else output_resolution % input_resolution == timedelta(0)
        ):
            raise NotImplementedError(
                "Cannot downsample from resolution %s to %s."
                % (input_resolution, output_resolution)
            )

        beliefs = [
            df.index.get_level_values(level)
            for level in ("event_start", "belief_time", "source")
        ]
        if (
            distribution is None
            and list(df.columns) == ["event_value"]
            and not pd.MultiIndex.from_arrays(beliefs).has_duplicates
        ):
            # Each belief is a single value, so there are no distributions to join
            return downsample_deterministic_beliefs(
                df, output_resolution, input_resolution, method=method, origin=origin
            )

        def join_bin(x: "classes.BeliefsDataFrame") -> "classes.BeliefsDataFrame":
            joined = probabilistic_nan_aggregate(
                x,
                output_resolution,
                input_resolution,
                distribution=distribution,
                method=method,
            )
            # Start the event with its bin, also if the data starts later
            joined.index = joined.index.set_levels([x.name[0]], level="event_start")
            return joined

        df = df.groupby(
            [
                get_event_bins(
                    df.event_starts, output_resolution, origin, df._calendar_timezone
                ),
                "belief_time",
                "source",
            ],
            group_keys=False,
        ).apply(join_bin)
    else:
        # Create new BeliefsDataFrame with upsampled event_start
        if output_resolution == timedelta(0):
            # Special case: upsampling to instantaneous events
            # Expand each event into multiple instantaneous moments
            df = upsample_event_start(df, output_resolution, input_resolution)
        elif not (
            tb_utils.fits_in(output_resolution, input_resolution)
            if isinstance(input_resolution, NominalDuration)
            else input_resolution % output_resolution == timedelta(0)
        ):
            raise NotImplementedError(
                "Cannot upsample from resolution %s to %s."
                % (input_resolution, output_resolution)
            )
        else:
            df = upsample_event_start(
                df, output_resolution, input_resolution, split=method == "sum"
            )
    return df


def match_calendar_units(
    df: "classes.BeliefsDataFrame", event_resolution: timedelta | NominalDuration
) -> timedelta | NominalDuration:
    """Get the resolution to resample the events from, in the units of the given resolution to resample them to.

    For example, P1D becomes PT24H (or the other way around) if there is no clock change during any of the events.
    Raises a NotImplementedError if the events cannot be resampled because of the calendar units of either resolution.
    """
    from_resolution = df.event_resolution
    if event_resolution == timedelta(0) or not any(
        isinstance(resolution, NominalDuration)
        for resolution in (from_resolution, event_resolution)
    ):
        return from_resolution

    def ends(resolution: timedelta | NominalDuration) -> pd.DatetimeIndex:
        return tb_utils.add_resolution(
            df.event_starts, resolution, df._calendar_timezone
        )

    # Units that make no difference for these events
    alternatives = [event_resolution]
    if isinstance(from_resolution, NominalDuration):
        if from_resolution.days and not from_resolution.months:
            alternatives.append(
                timedelta(days=from_resolution.days) + from_resolution.time
            )
    elif from_resolution and not from_resolution % timedelta(days=1):
        alternatives.append(NominalDuration(days=from_resolution.days))
    for resolution in alternatives:
        if isinstance(resolution, NominalDuration) == isinstance(
            event_resolution, NominalDuration
        ) and ends(from_resolution).equals(ends(resolution)):
            from_resolution = resolution
            break

    from_to = f"from {format_iso_duration(df.event_resolution)} to {format_iso_duration(event_resolution)}"
    if (
        from_resolution == event_resolution
        or not isinstance(from_resolution, NominalDuration)
        and not isinstance(event_resolution, NominalDuration)
    ):
        return from_resolution
    if isinstance(event_resolution, NominalDuration) and tb_utils.fits_in(
        from_resolution, event_resolution
    ):
        if event_resolution.months and "event_start" not in df.index.names:
            raise NotImplementedError(
                f"Cannot downsample {from_to} by event_end. Please convert the index to event_start first."
            )
        return from_resolution
    if isinstance(from_resolution, NominalDuration) and tb_utils.fits_in(
        event_resolution, from_resolution
    ):
        return from_resolution
    raise NotImplementedError(
        f"Cannot resample {from_to}, because neither is made up of a whole number of the other."
    )


def resample_event_start(
    df: "classes.BeliefsDataFrame",
    output_resolution: timedelta,
    input_resolution: timedelta,
    distribution: str | None = None,
    keep_only_most_recent_belief: bool = False,
    method: str = "mean",
    keep_nan_values: bool = False,
    origin: ResamplingOrigin = "clock",
) -> "classes.BeliefsDataFrame":
    """For a unique source. Also assumes belief_time is one of the index levels.

    :param keep_nan_values: If False, drop NaN values when upsampling.
    :param origin: Where new events start when downsampling (see BeliefsDataFrame.resample_events).
    """

    if input_resolution == output_resolution:
        return df

    # Look up the first event before leaving out missing values
    first_event_start = df.event_starts.min() if origin == "start" else None

    # Determine unique set of belief times, sorted from past to present
    unique_belief_times = np.sort(df.index.get_level_values("belief_time").unique())

    if keep_only_most_recent_belief:
        # faster
        df = tb_utils.replace_multi_index_level(
            df, "belief_time", pd.Index([unique_belief_times[-1]] * len(df))
        )
    elif output_resolution > input_resolution:
        # slower
        # Propagate beliefs so that each event has the same set of unique belief times
        # (when upsampling, each belief is about a single event already, so it keeps its own belief time)
        df = align_belief_times(df, unique_belief_times)

    # Resample to make sure the df slice contains events with the same frequency as the input_resolution
    # (make nan rows if you have to)
    # Todo: this is only necessary when the resampling policy for the event value needs to take into account nan values within the slice,
    #  so move it closer to the join_beliefs() method
    # df = df.groupby(
    #     [pd.Grouper(freq=to_offset(output_resolution).freqstr, level="event_start"), "belief_time", "source"]
    # ).pipe(respect_event_resolution, input_resolution)

    # For each unique belief time, determine the joint belief about the time-aggregated event
    df = join_beliefs(
        df,
        output_resolution,
        input_resolution,
        distribution=distribution,
        method=method,
        origin=first_event_start,
    )
    if output_resolution < input_resolution and not keep_nan_values:
        df = df.dropna()

    return df


def load_time_series(
    event_value_series: pd.Series,
    sensor: Sensor,
    source: BeliefSource | pd.Series,
    belief_horizon: timedelta | pd.Series,
    cumulative_probability: float = 0.5,
) -> list["classes.TimedBelief"]:
    """Turn series entries into TimedBelief objects."""
    beliefs = []
    if isinstance(belief_horizon, timedelta):
        belief_horizon_series = pd.Series(
            belief_horizon, index=event_value_series.index
        )
    else:
        belief_horizon_series = belief_horizon
    if isinstance(source, BeliefSource):
        source_series = pd.Series(BeliefSource, index=event_value_series.index)
    else:
        source_series = source
    for time, value, h, s in zip(
        pd.to_datetime(event_value_series.index),
        event_value_series.values,
        belief_horizon_series.values,
        source_series.values,
    ):
        beliefs.append(
            classes.TimedBelief(
                sensor=sensor,
                source=s,
                value=value,
                event_start=time,
                belief_horizon=h,
                cumulative_probability=cumulative_probability,
            )
        )
    return beliefs


def compute_accuracy_scores(
    df: "classes.BeliefsDataFrame",
    lite_metrics: bool = False,
    baseline_source: BeliefSource | None = None,
) -> "classes.BeliefsDataFrame":
    """Compute the following accuracy scores:
    - mean absolute error (mae)
    - mean absolute percentage error (mape)
    - weighted absolute percentage error (wape)

    For probabilistic forecasts, the MAE is computed as the Continuous Ranked Probability Score (CRPS),
    which is a generalisation of the MAE. Metrics similar to MAPE and WAPE are obtained by dividing the CRPS over
    the absolute reference observations or the average absolute reference observation (of the events that were scored),
    respectively.
    The returned reference_value column stays signed (the mean of all events) and is not the WAPE denominator.
    For your convenience, hopefully, we left the column names unchanged.
    For probabilistic reference observations, the CRPS takes into account all possible outcomes,
    and the MAPE and WAPE divide by the expected absolute reference observation E|Y| (rather than by the absolute value
    of the middle observation), which equals |y| for a deterministic reference observation.
    The returned reference_value column is still the middle observation (cp=0.5) for probabilistic reference observations.

    With lite_metrics, the MAPE and WAPE are skipped, but their denominator is returned
    (abs_reference_value column: the mean expected absolute reference observation of the events that were scored),
    so callers can still compute the WAPE over several calls (as the accuracy chart does).

    If a baseline source is given, also compute the CRPS skill score (crpss) of each source with respect to it:
    crpss = 1 - CRPS / CRPS_baseline, see compute_skill_scores.
    Without a baseline source, no crpss column is added.
    """

    # Todo: put back checks when BeliefsDataFrame validation works after an index level becomes an attribute
    # # Check input
    # if not df_forecast.lineage.unique_beliefs_per_event_per_source:
    #     raise ValueError(
    #         "BeliefsDataFrame slice with forecasts must describe a single belief per source per event."
    #     )
    # if not df_observation.lineage.unique_beliefs_per_event_per_source:
    #     raise ValueError(
    #         "BeliefsDataFrame slice with observations must describe a single belief per source per event."
    #     )

    # Calculate the continuous ranked probability score
    df_scores = df.groupby(level=["event_start", "source"], group_keys=False).apply(
        lambda x: calculate_crps(x)
    )

    # Rename to mae, and calculate mape and wape if needed
    df_scores = df_scores.rename(
        columns={"crps": "mae"}
    )  # Technically, we have yet to take the mean
    abs_reference_value = df_scores.pop("abs_reference_value")
    if baseline_source is not None:
        event_scores = df_scores["mae"].copy()
    if lite_metrics is False:
        df_scores["mape"] = (df_scores["mae"] / abs_reference_value).replace(
            [np.inf, -np.inf], np.nan
        )
    df_scores["abs_reference_value"] = abs_reference_value.where(
        df_scores["mae"].notna()
    )
    df_scores = df_scores.groupby(level="source", group_keys=False).mean()
    if lite_metrics is False:
        abs_reference_mean = df_scores.pop("abs_reference_value")
        df_scores["wape"] = (df_scores["mae"] / abs_reference_mean).replace(
            [np.inf, -np.inf], np.nan
        )
    if baseline_source is not None:
        df_scores["crpss"] = compute_skill_scores(
            event_scores, baseline_source
        ).reindex(df_scores.index)

    return df_scores


def compute_skill_scores(
    event_scores: pd.Series, baseline_source: BeliefSource
) -> pd.Series:
    """Compute the CRPS skill score of each source with respect to a baseline source:

        crpss = 1 - mean(CRPS) / mean(CRPS_baseline)

    For deterministic beliefs, the CRPS equals the absolute error, so this is the MAE skill score.
    A score of 1 is perfect, 0 means as good as the baseline and a negative score means worse than the baseline.
    Unlike MAPE and WAPE, it does not divide by the reference values,
    so it stays meaningful for references near zero or with mixed signs.

    Each source is compared with the baseline over the events scored for both,
    and the mean scores are divided (rather than averaging per-event ratios),
    so a single event the baseline got exactly right cannot blow up the score.
    The score is NaN where there is nothing to compare, or where the baseline is perfect (zero CRPS).

    :param event_scores: CRPS (mae) per event and source, indexed by event_start and source
    :param baseline_source: the source whose beliefs serve as the baseline forecast
    :returns: Series with the skill score per source
    """
    scores = event_scores.unstack("source")
    if baseline_source not in scores.columns:
        return pd.Series(np.nan, index=scores.columns, name="crpss")
    baseline = scores[baseline_source]
    # Only compare events that were scored for both the source and the baseline
    common = scores.notna() & baseline.notna().to_numpy()[:, None]
    mean_scores = scores.where(common).mean()
    mean_baseline_scores = (
        pd.DataFrame({source: baseline for source in scores.columns})
        .where(common)
        .mean()
    )
    skill = 1 - mean_scores / mean_baseline_scores
    return skill.replace([np.inf, -np.inf], np.nan).rename("crpss")


def set_reference(
    df: "classes.BeliefsDataFrame",
    reference_belief_time: datetime,
    reference_belief_horizon: timedelta,
    reference_source: BeliefSource,
    return_reference_type: str = "full",
) -> "classes.BeliefsDataFrame":
    # If applicable, decide which horizon or time provides the beliefs to serve as the reference
    if reference_belief_time is None:
        if reference_belief_horizon is None:
            reference_df = select_most_recent_belief(df)
        else:
            reference_df = select_most_recent_belief(
                df[
                    df.index.get_level_values("belief_horizon")
                    >= reference_belief_horizon
                ]
            )
    else:
        if reference_belief_horizon is None:
            df = df.convert_index_from_belief_horizon_to_time()
            reference_df = select_most_recent_belief(
                df[df.index.get_level_values("belief_time") <= reference_belief_time]
            )
        else:
            raise ValueError(
                "Cannot pass both a reference belief time and a reference belief horizon."
            )

    # If applicable, decide which source provides the beliefs that serve as the reference
    if reference_source is not None:
        reference_df = reference_df.set_event_value_from_source(reference_source)

    # Take a deterministic value of the beliefs as the reference value
    if return_reference_type == "mean":
        reference_df = reference_df.for_each_belief(get_expected_belief)
    elif return_reference_type == "median":
        reference_df = reference_df.for_each_belief(get_median_belief)
    elif return_reference_type != "full":
        raise ValueError(
            f"Unknown return_reference_type {return_reference_type}: use 'full', 'mean' or 'median'."
        )

    belief_timing_col = (
        "belief_time" if "belief_time" in reference_df.index.names else "belief_horizon"
    )
    reference_df = reference_df.droplevel(
        ["event_start", belief_timing_col, "cumulative_probability"]
        if return_reference_type != "full"
        else ["event_start", belief_timing_col]
    ).rename(columns={"event_value": "reference_value"})

    # Set the reference values for each belief
    return pd.concat(
        [reference_df] * df.lineage.number_of_belief_horizons,
        keys=df.lineage.belief_horizons,
        names=(
            ["belief_horizon", "source"]
            if return_reference_type != "full"
            else ["belief_horizon", "source", "cumulative_probability"]
        ),
    )


def read_csv(  # noqa C901
    path: str,
    sensor: "classes.Sensor",
    source: "classes.BeliefSource" = None,
    look_up_sources: list["classes.BeliefSource"] = None,
    belief_horizon: timedelta = None,
    belief_time: datetime = None,
    cumulative_probability: float = None,
    resample: bool | TimedeltaLike = False,
    timezone: str | None = None,
    filter_by_column: dict = None,
    event_ends_after: datetime = None,
    event_starts_before: datetime = None,
    datetime_column_split: str | None = None,
    transformations: list[dict] = None,
    **kwargs,
) -> "classes.BeliefsDataFrame":
    """Utility function to load a BeliefsDataFrame from a csv file or xls sheet (see example/temperature.csv).

    You still need to set the sensor and the source for the BeliefsDataFrame; the csv file only contains their names.
    In case the csv file contains multiple source names, you can pass a list of sources.
    Each source name will be replaced by the actual source.

    :param path:                    Path (or url) to the csv file.
    :param sensor:                  The sensor to which the data pertains.
    :param source:                  Optionally, set a specific source for the read-in data.
                                    If not set, the look_up_sources parameter must be used.
    :param look_up_sources:         Optionally, pass a list of sources used to look up source names from the csv file.
                                    If not set, the source parameter must be used.
    :param belief_horizon:          Optionally, set a specific belief horizon for the read-in data.
    :param belief_time:             Optionally, set a specific belief time for the read-in data.
    :param cumulative_probability:  Optionally, set a specific cumulative probability for the read-in data.
    :param resample:                Optionally, resample to the event resolution of the sensor.
                                    Set to True to infer the input resolution, or use a timedelta to set it explicitly.
                                    Only implemented for the special read case of 2-column data (see below).
    :param timezone:                Optionally, localize timezone naive datetimes to a specific timezone.
                                    Accepts IANA timezone names (e.g. UTC or Europe/Amsterdam).
                                    If not set and timezone naive datetimes are read in, the data is localized to UTC.
    :param filter_by_column:        Select a subset of rows by filtering on a specific value for a specific column.
                                    For example: {4: 1995} selects all rows where column 4 contains the value 1995.
    :param event_ends_after:        Optionally, keep only events that end after this datetime.
                                    Exclusive for non-instantaneous events, inclusive for instantaneous events.
                                    Note that the first event may transpire partially before this datetime.
    :param event_starts_before:     Optionally, keep only events that start before this datetime.
                                    Exclusive for non-instantaneous events, inclusive for instantaneous events.
                                    Note that the last event may transpire partially after this datetime.
    :param floor_event_start:       Whether to floor the event_start datetime to the sensor event_resolution.
    :param ceil_event_start:        Whether to ceil the event_start datetime to the sensor event_resolution.
    :param round_event_start:       Whether to round the event_start datetime to the sensor event_resolution.
    :param datetime_column_split:   Optionally, help parse the datetime column by splitting according to some string.
                                    For example:
                                            "1 jan 2022 00:00 - 1 jan 2022 01:00"
                                        with
                                            datetime_column_split = " - "
                                        becomes
                                            "1 jan 2022 00:00"
                                        which can then be parsed as a datetime.
    :param transformations:         Optionally, pass a transformations list to apply on the resulting BeliefsDataFrame.
                                    Each transformation defines a Pandas method along with args and kwargs.
                                    Examples:
                                        # Add 1
                                        {
                                            "func": "add",
                                            "args": [1],
                                        }
                                        # Multiply by 100, after filling NaN values with 1
                                        {
                                            "func": "multiply",
                                            "args": [100],
                                            "kwargs": {"fill_value": 1},
                                        }

    Also supports the case of a csv file with just 2 columns and 1 header row (a quite common time series format).
    In this case no special header names are required, but the first column has to contain the event starts,
    and the second column has to contain the event values.
    In case the event starts are local times (timezone naive), they must be localized to a timezone,
    by passing the relevant IANA timezone name (e.g. timezone='UTC' or timezone='Europe/Amsterdam').
    You also need to pass explicit values for the belief horizon/time and cumulative probability,
    in addition to the sensor and source.
    If needed, the time series may be resampled to the event resolution of the sensor, using resample=True.
    This is the only case that supports resampling.

    Also supports the case of a csv file with just 3 columns and 1 header row.
    In this case no special header names are required, but the first two columns have to contain the event starts
    and belief times, respectively, and the third column has to contain the event values.
    In case event starts and belief times are local times (timezone naive), they must be localized to a timezone,
    by passing the relevant IANA timezone name (e.g. timezone='UTC' or timezone='Europe/Amsterdam').

    Consult pandas documentation for which additional kwargs can be passed to pandas.read_csv or pandas.read_excel.
    Useful examples are parse_dates=True, infer_datetime_format=True (for read_csv)
    and sheet_name (sheet number or name, for read_excel).

    To write a BeliefsDataFrame to a csv file, just use the pandas way:

    >>> df.to_csv()

    """
    original_usecols = kwargs.get("usecols", []).copy()
    if filter_by_column:
        # Also read in any extra columns used to filter the read-in data
        kwargs["usecols"] += [
            col
            for col in filter_by_column.keys()
            if col not in kwargs.get("usecols", [])
        ]
    ext = find_out_extension(path)

    dayfirst = kwargs.pop("dayfirst", None)
    floor_event_start = kwargs.pop("floor_event_start", False)
    ceil_event_start = kwargs.pop("ceil_event_start", False)
    round_event_start = kwargs.pop("round_event_start", False)

    if ext.lower() == "csv":
        df = pd.read_csv(path, **kwargs)
    elif ext.lower() in ("xlsm", "xlsx", "xls"):
        df = pd.read_excel(path, **kwargs)  # requires openpyxl
    else:
        raise TypeError(
            f"Extension {ext} not recognized. Accepted file extensions are csv, xlsm, xlsx and xls."
        )

    if filter_by_column:
        # Filter the read-in data
        for col, val in filter_by_column.items():
            df = df[df[col] == val]
        # Remove the extra columns used to filter
        df = df.drop(
            columns=[
                col for col in filter_by_column.keys() if col not in original_usecols
            ]
        )

    # Preserve order of usecols
    if "usecols" in kwargs:
        df = df[[col for col in kwargs["usecols"] if col in df.columns]]

    # Special cases for simple time series
    df = interpret_special_read_cases(
        df, sensor, resample, timezone, dayfirst, split=datetime_column_split
    )

    # Exclude rows with NaN or NaT values
    keep_nan_values = kwargs.get("keep_default_na", True)
    if not keep_nan_values:
        df = df.dropna()

    if event_ends_after:
        event_ends = tb_utils.add_resolution(
            df["event_start"], sensor.event_resolution, sensor.timezone
        )
        if sensor.event_resolution == timedelta(0):
            df = df[event_ends >= event_ends_after]
        else:
            df = df[event_ends > event_ends_after]
    if event_starts_before:
        if sensor.event_resolution == timedelta(0):
            df = df[df["event_start"] <= event_starts_before]
        else:
            df = df[df["event_start"] < event_starts_before]

    if resample:
        resolution = resample if not isinstance(resample, bool) else None
        df = resample_events(
            df, sensor, keep_nan_values=keep_nan_values, resolution=resolution
        )

    # Apply optionally set belief timing
    if belief_horizon is not None and belief_time is not None:
        raise ValueError("Cannot set both a belief horizon and a belief time.")
    elif belief_horizon is not None:
        df["belief_horizon"] = belief_horizon
    elif belief_time is not None:
        df["belief_time"] = belief_time

    # Apply optionally set source, or look up sources
    df = fill_in_sources(df, source, look_up_sources, ext)

    # Apply optionally set cumulative probability
    if cumulative_probability is not None:
        df["cumulative_probability"] = cumulative_probability

    rounding_unit = sensor.event_resolution
    if isinstance(rounding_unit, NominalDuration) and (
        ceil_event_start or floor_event_start or round_event_start
    ):
        if rounding_unit != NominalDuration(days=1):
            raise NotImplementedError(
                f"Cannot round event starts to {rounding_unit}. For calendar units, only P1D is supported."
            )
        rounding_unit = "D"
    if ceil_event_start:
        df["event_start"] = df["event_start"].dt.ceil(rounding_unit)
    elif floor_event_start:
        df["event_start"] = df["event_start"].dt.floor(rounding_unit)
    elif round_event_start:
        df["event_start"] = df["event_start"].dt.round(rounding_unit)

    # Drop exact duplicate rows (same event_start, value, ...)
    df = df.drop_duplicates()

    # Check for irregular event_start intervals for non-instantaneous sensors
    event_starts = pd.Series(df["event_start"].unique())

    # Only check if we have at least 3 rows to compare intervals
    if len(event_starts) > 2 and sensor.event_resolution != timedelta(0):
        diffs = get_event_intervals(event_starts, sensor.event_resolution)

        if not diffs.empty:
            # Most common time step
            mode_diff = diffs.mode().iloc[0]

            # Allow gaps that are integer multiples of the base step
            multiples = diffs / mode_diff

            # floating precision safety
            is_integer_multiple = (multiples.round(6) % 1) == 0

            irregular = diffs[~is_integer_multiple]

            if not irregular.empty:
                # Just show the first problematic start to keep error readable
                first_problematic_start = event_starts.loc[irregular.index[0]]

                if not isinstance(mode_diff, timedelta):
                    mode_diff = f"{mode_diff:.0f} calendar months"
                raise ValueError(
                    "Could not infer a regular event frequency from the data. "
                    f"Most common frequency: {mode_diff}. "
                    f"Number of irregular intervals: {len(irregular)}. "
                    "First irregular event start: "
                    f"{first_problematic_start}."
                )

    # Construct BeliefsDataFrame
    bdf = classes.BeliefsDataFrame(df, sensor=sensor)

    # Apply transformations
    if transformations:
        bdf = apply_transformations(bdf, transformations)

    return bdf


def get_event_intervals(
    event_starts: pd.Series, resolution: timedelta | NominalDuration
) -> pd.Series:
    """Get the intervals between subsequent event starts, given in the timezone of the sensor.

    For a resolution with calendar units, these are intervals on the calendar, on which each month is as long as the next,
    just like each day. In case of calendar months, the interval is given as a number of months,
    unless the events do not all start at the same moment of the month.
    """
    event_starts = pd.to_datetime(event_starts)
    if isinstance(resolution, NominalDuration):
        event_starts = event_starts.dt.tz_localize(None)
        if resolution.months:
            months = 12 * event_starts.dt.year + event_starts.dt.month
            since_start_of_month = event_starts - event_starts.dt.to_period(
                "M"
            ).dt.to_timestamp().astype(event_starts.dtype)
            if since_start_of_month.nunique() == 1:
                return months.diff().dropna()
    return event_starts.diff().dropna()


def apply_transformations(
    bdf: classes.BeliefsDataFrame, transformations: list[dict]
) -> classes.BeliefsDataFrame:
    for transformation in transformations:
        bdf = getattr(bdf, transformation["func"])(
            *transformation.get("args", []), **transformation.get("kwargs", {})
        )
    return bdf


def find_out_extension(path: str):
    """Returns 'csv' unless another extension can be inferred from the path."""
    if isinstance(path, str):
        return path.split(".")[-1]
    elif hasattr(path, "filename"):
        # For example, supports werkzeug.datastructures.FileStorage objects
        return path.filename.split(".")[-1]
    # We'll let Pandas attempt to read the path as a CSV file
    return "csv"


def fill_in_sources(
    df: pd.DataFrame,
    source: "classes.BeliefSource" | None,
    look_up_sources: list["classes.BeliefSource"] | None,
    ext: str,
) -> pd.DataFrame:
    """Fill the 'source' column with BeliefSource objects.

    :param df:              DataFrame whose 'source' column (if there is one), only contains source names.
    :param source:          If set, the 'source' column is filled with this BeliefSource.
    :param look_up_sources: If set, the source names in the 'source' column are replaced
                            with the corresponding BeliefSource from this list.
    :param ext:             File extension as a string, used in warning or error messages.
    """
    if source is not None:
        df["source"] = source_utils.ensure_source_exists(source)
    elif "source" in df.columns:
        if look_up_sources is not None:
            source_names = df["source"].unique()
            look_up_source_names = [source.name for source in look_up_sources]
            sources_by_name = {
                source_name: look_up_sources[look_up_source_names.index(source_name)]
                for source_name in source_names
            }
            df["source"] = df["source"].map(sources_by_name)
        else:
            warnings.warn(
                f"Sources are stored in {ext} file by their name or id. Please specify a list of BeliefSources for looking them up."
            )
    else:
        raise Exception(f"No source specified in {ext} file, please set a source.")
    return df


def interpret_special_read_cases(
    df: pd.DataFrame,
    sensor: "classes.Sensor",
    resample: bool,
    timezone: str | None,
    dayfirst: bool | None,
    split: str | None = None,
) -> pd.DataFrame:
    """Interpret the read-in data, either as event starts and event values (2 cols),
    or as event starts, belief times and event values (3 cols).
    """
    if resample and len(df.columns) != 2:
        raise NotImplementedError("Resampling is not supported for this import case.")

    if len(df.columns) == 2:
        # datetime in 1st column and value in 2nd column
        df.columns = ["event_start", "event_value"]
        if split is not None:
            df["event_start"] = df["event_start"].str.split(split, expand=True)[0]
        df["event_start"] = convert_to_timezone(
            df["event_start"],
            timezone_to_convert_to=sensor.timezone,
            timezone_to_localize_to=timezone,
            dayfirst=bool(dayfirst),
        )
    elif len(df.columns) == 3:
        # datetimes in 1st and 2nd column, and value in 3rd column
        df.columns = ["event_start", "belief_time", "event_value"]
        if split is not None:
            df["event_start"] = df["event_start"].str.split(split, expand=True)[0]
        df["event_start"] = convert_to_timezone(
            df["event_start"],
            timezone_to_convert_to=sensor.timezone,
            timezone_to_localize_to=timezone,
            dayfirst=bool(dayfirst),
        )
        df["belief_time"] = convert_to_timezone(
            df["belief_time"],
            timezone_to_convert_to=sensor.timezone,
            timezone_to_localize_to=timezone,
            dayfirst=bool(dayfirst),
        )
    return df


def resample_events(
    df: pd.DataFrame,
    sensor: "classes.Sensor",
    keep_nan_values: bool,
    resolution: TimedeltaLike | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.set_index("event_start")
    if resolution is not None:
        resolution = tb_utils.parse_resolution(resolution)
        index = initialize_index(
            start=df.index[0], end=df.index[-1] + resolution, resolution=resolution
        )
        df = df.reindex(index)
    if df.index.freq is None and len(df) > 2:
        # Try to infer the event resolution from the event frequency
        df.index.freq = pd.infer_freq(df.index)
    if df.index.freq is None:
        raise NotImplementedError(
            "Resampling is not supported for data without a discernible frequency."
        )
    frequency = tb_utils.offset_to_resolution(df.index.freq)
    if frequency > sensor.event_resolution:
        # Upsample by forward filling
        df.event_resolution = frequency
        df = upsample_beliefs_data_frame(
            df, sensor.event_resolution, keep_nan_values=keep_nan_values
        )
    else:
        # Downsample by computing the mean event_value and max belief_time
        if "belief_time" in df.columns:
            df = df.resample(tb_utils.resolution_to_bins(sensor.event_resolution)).agg(
                {"event_value": np.mean, "belief_time": np.max}
            )
        else:
            df = df.resample(tb_utils.resolution_to_bins(sensor.event_resolution)).agg(
                {"event_value": np.mean}
            )
    return df.reset_index()


def convert_to_timezone(
    s: pd.Series,
    timezone_to_convert_to: str,
    timezone_to_localize_to: str | None,
    dayfirst: bool = False,
) -> pd.Series:
    """Convert the timezone of the series to the given timezone.

    In case the series contains naive datetimes, they are first localized using the 'timezone_to_localize_to' parameter.

    :param s:                           series with datetime representations
    :param timezone_to_convert_to:      timezone to which all datetimes are converted
    :param timezone_to_localize_to:     optional timezone for localizing timezone naive datetimes
    :param dayfirst:                    if True, read texts such as "10/11/2024" as 10 November rather than 11 October
    :raises:                            TypeError in case naive datetimes are passed without a timezone to localize to
    :raises:                            ValueError in case naive datetimes are mixed with timezone aware datetimes
    """
    # For example, a spreadsheet column with date cells holds datetime objects
    has_naive_datetimes = s.dtype == "object" and any(
        isinstance(dt, datetime) and dt.tzinfo is None for dt in s.dropna()
    )
    # Convert to datetime (works for timezone naive datetimes, and timezone aware datetime with a shared offset)
    try:
        s = pd.to_datetime(s, dayfirst=dayfirst)
    except ValueError:
        # Since pandas 3, datetimes with a mixed offset (e.g. across a DST transition) raise instead of becoming objects
        s = pd.to_datetime(s, utc=True, dayfirst=dayfirst)
    if s.dtype == "object":
        # Reattempt conversion for timezone aware datetimes with a mixed offset (pandas<3)
        s = pd.to_datetime(s, utc=True, dayfirst=dayfirst)
    if s.dt.tz is not None and has_naive_datetimes:
        # Pandas silently took the naive datetimes to be in UTC (with utc=True, and pandas 1 without it, too)
        raise ValueError("Cannot mix timezone aware with timezone naive datetimes.")
    if s.dt.tz is None:
        if timezone_to_localize_to is None:
            raise TypeError(
                f"The timely-beliefs package does not work with timezone-naive datetimes. Please specify a timezone to which to localize your data (e.g. the timezone of the sensor, which is '{timezone_to_convert_to}')."
            )
        elif timezone_to_localize_to != timezone_to_convert_to:
            warnings.warn(
                f"Converting the timezone of the data from {timezone_to_localize_to} to {timezone_to_convert_to}."
            )
        s = s.dt.tz_localize(timezone_to_localize_to, ambiguous="infer")
    return s.dt.tz_convert(timezone_to_convert_to)


# Supports updated function signature of pd.date_range.
# From pandas>=1.4.0, it is clear that 'closed' will be replaced by 'inclusive'.
if version.parse(pd.__version__) >= version.parse("1.4.0"):

    def initialize_index(
        start: datetime,
        end: datetime,
        resolution: timedelta | NominalDuration | str,
        inclusive: str = "left",
    ) -> pd.DatetimeIndex:
        """Initialize DatetimeIndex for event starts."""
        resolution = tb_utils.parse_resolution(resolution)
        return pd.date_range(
            start=start,
            end=end,
            freq=tb_utils.resolution_to_offset(resolution),
            inclusive=inclusive,
            name="event_start",
        )

else:

    def initialize_index(
        start: datetime,
        end: datetime,
        resolution: timedelta | NominalDuration | str,
        inclusive: str = "left",
    ) -> pd.DatetimeIndex:
        """Initialize DatetimeIndex for event starts."""
        resolution = tb_utils.parse_resolution(resolution)
        return pd.date_range(
            start=start, end=end, freq=resolution, closed=inclusive, name="event_start"
        )


def is_pandas_structure(x):
    return isinstance(x, (pd.DataFrame, pd.Series))


def is_tb_structure(x):
    return isinstance(x, (classes.BeliefsDataFrame, classes.BeliefsSeries))


def extreme_timedeltas_not_equal(
    td_a: timedelta | pd.Timedelta,
    td_b: timedelta,
) -> bool:
    """Workaround for pd.Timedelta(...) != timedelta.max (or min)
    See pandas GH49021.
    """
    if isinstance(td_a, pd.Timedelta):
        td_a = td_a.to_pytimedelta()
    return td_a != td_b


# Resampling methods that derive a property of each period of events, so they set the event resolution to the period
PERIOD_RESAMPLING_METHODS = (
    "mean",
    "max",
    "min",
    "median",
    "count",
    "nunique",
    "first",
    "last",
    "ohlc",
    "prod",
    "size",
    "sem",
    "std",
    "sum",
    "var",
    "quantile",
)
# Resampling methods that derive intermediate events, so they leave the event resolution unaffected
INTERMEDIATE_RESAMPLING_METHODS = (
    "asfreq",
    "interpolate",
    "ffill",
    "bfill",
    "pad",
    "backfill",
    "nearest",
)


def resampling_method_updates_event_resolution(method: str) -> bool:
    """Tell whether resampling with the given method changes the event resolution to the resampling period.

    Methods that derive a property of a period of events (typically used for downsampling) update the event resolution.
    Methods that derive intermediate events (typically used for upsampling) leave it unaffected.
    """
    if method in PERIOD_RESAMPLING_METHODS:
        return True
    if method in INTERMEDIATE_RESAMPLING_METHODS:
        return False
    raise NotImplementedError(
        f"Please file a GitHub ticket for timely-beliefs to support the '{method}' method."
    )


def resample_by_calendar(
    df: pd.DataFrame,
    resolution: NominalDuration,
    method: str,
    sensor: "classes.Sensor" | None,
) -> pd.DataFrame:
    """Resample a frame indexed by event start, stepping through the calendar of the sensor.

    Without a sensor, step through the calendar of the timezone of the index.
    The result is indexed in the original timezone.
    """
    event_timezone = df.index.tz
    if sensor is not None:
        df = df.tz_convert(sensor.timezone)
    # Pandas steps through the calendar of the index by itself
    df = getattr(df.resample(tb_utils.resolution_to_bins(resolution)), method)()
    return df if sensor is None else df.tz_convert(event_timezone)


def resample_instantaneous_events(
    df: pd.DataFrame | "classes.BeliefsDataFrame",
    resolution: timedelta,
    method: str | None = None,
    dropna: bool = True,
) -> pd.DataFrame | "classes.BeliefsDataFrame":
    """Resample data representing instantaneous events.

    Requires instantaneous data, where `df.event_resolution` (or `df.sensor.event_resolution`) equals `timedelta(0)`.
    Raises `ValueError` if a non-zero event resolution is encountered,
    and `NotImplementedError` for a resampling method that is not supported.

    Updates the event frequency of the resulting data frame, and possibly also its event resolution.
    The event resolution is only updated if the resampling method computes a characteristic of a period of events,
    like 'mean' or 'first'.

    Note that, for resolutions over 1 hour, the data frequency may not turn out to be constant per se.
    This is due to DST transitions:
    - The duration between events is typically longer for the fall DST transition.
    - The duration between events is typically shorter for the spring DST transition.
    This is done to keep the data frequency in step with midnight in the sensor's timezone.
    """

    sensor = getattr(df, "sensor", None)
    event_resolution = getattr(df, "event_resolution", None)
    if event_resolution is None and sensor is not None:
        event_resolution = getattr(sensor, "event_resolution", None)
    if event_resolution is not None and event_resolution != timedelta(0):
        raise ValueError(
            f"resample_instantaneous_events only supports instantaneous data (event_resolution == timedelta(0)), but received event_resolution of {event_resolution}."
        )

    # Default resampling method for instantaneous sensors
    if method is None:
        method = "asfreq"
    updates_event_resolution = resampling_method_updates_event_resolution(method)

    if df.empty:
        resampled_df = df.copy()
        if updates_event_resolution:
            resampled_df.event_resolution = resolution
        return resampled_df

    # Use event_start as the only index level
    index_levels = df.index.names
    levels_to_reset = [lvl for lvl in index_levels if lvl != "event_start"]
    df = df.reset_index(level=levels_to_reset)

    if isinstance(resolution, NominalDuration):
        resampled_df_offsets = [resample_by_calendar(df, resolution, method, sensor)]
        unique_offsets = []
    else:
        resampled_df_offsets = []
        unique_offsets = df.index.map(lambda x: x.utcoffset()).unique()
    # Resample the data in each unique fixed timezone offset that belongs to the given IANA timezone, then recombine
    for offset in unique_offsets:
        df_offset = df.copy()
        # Convert all the data to given timezone offset
        df_offset.index = df.index.tz_convert(
            pytz.FixedOffset(offset.seconds // 60)
        )  # offset is max 1439 minutes, so we don't need to check offset.days
        # Resample all the data in the given timezone offset, using the given method
        resampled_df_offset = getattr(df_offset.resample(resolution), method)()
        # Convert back to the original timezone
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            resampled_df_timezone = resampled_df_offset.tz_convert(df.index.tz)
        elif isinstance(df, classes.BeliefsDataFrame):
            # As a backup, use the original timezone from the BeliefsDataFrame's sensor
            resampled_df_timezone = resampled_df_offset.tz_convert(df.sensor.timezone)
        else:
            raise ValueError("Missing original timezone.")
        # See which resampled rows still fall in the given offset, in this timezone
        resampled_df_timezone = resampled_df_timezone[
            resampled_df_timezone.index.map(lambda x: x.utcoffset()) == offset
        ]
        resampled_df_offsets.append(resampled_df_timezone)
    resampled_df = pd.concat(resampled_df_offsets).sort_index()

    # If possible, infer missing frequency
    if resampled_df.index.freq is None and len(resampled_df) > 2:
        resampled_df.index.freq = tb_utils.infer_frequency(resampled_df.index)

    # Restore the original index levels
    resampled_df["event_start"] = resampled_df.index
    resampled_df = resampled_df.set_index(index_levels)

    if updates_event_resolution:
        resampled_df.event_resolution = resolution

    if dropna:
        return resampled_df.dropna()
    return resampled_df


def resample_instantaneous_beliefs(
    df: "classes.BeliefsDataFrame",
    resolution: timedelta | NominalDuration,
    keep_only_most_recent_belief: bool = False,
) -> "classes.BeliefsDataFrame":
    """Resample instantaneous events by keeping the values at the start of each resampled event.

    Unlike resample_instantaneous_events, this supports several beliefs per event (by several sources, at several times or probabilistic),
    by keeping all beliefs about the events that resample_instantaneous_events would keep.
    """
    if df.lineage.number_of_events == len(df):
        return resample_instantaneous_events(df, resolution)
    if keep_only_most_recent_belief:
        df = select_most_recent_belief(df)
    events = pd.DataFrame(
        {"event_value": 0.0},
        index=df.event_starts.unique().sort_values().rename("event_start"),
    )
    events.sensor = df.sensor
    kept = resample_instantaneous_events(events, resolution).index
    return df[df.event_starts.isin(kept)].dropna().sort_index()


def meta_repr(
    tb_structure: "classes.BeliefsDataFrame" | "classes.BeliefsSeries",
) -> str:
    """Returns a string representation of all metadata.

    For example:
    >>> from timely_beliefs.examples import get_example_df
    >>> df = get_example_df()
    >>> meta_repr(df)
    'sensor: <Sensor: weight>, event_resolution: 0:15:00'
    """
    return ", ".join(
        [
            ": ".join([attr, str(getattr(tb_structure, attr))])
            for attr in tb_structure._metadata
        ]
    )


def convert_to_instantaneous(
    df: "classes.BeliefsDataFrame",
    boundary_policy: str,
):
    """Convert non-instantaneous events to instantaneous events.

    Expects event_start as the sole index, and belief_time, source, cumulative_probability and event_value as columns.

    :param df:              frame to convert
    :param boundary_policy: 'min', 'max' or 'first'
    """
    df2 = df.copy()
    df2.index = tb_utils.add_resolution(
        df2.index,
        df.event_resolution,
        getattr(getattr(df, "sensor", None), "timezone", None),
    )
    df = df.set_index(["belief_time", "source", "cumulative_probability"], append=True)
    df2 = df2.set_index(
        ["belief_time", "source", "cumulative_probability"], append=True
    )
    df = pd.concat([df, df2], axis=1)
    if boundary_policy == "first":
        s = df.bfill(axis=1).iloc[:, 0]
    else:
        s = getattr(df, boundary_policy)(axis=1).rename("event_value")
    df = s.sort_index().reset_index(
        level=["belief_time", "source", "cumulative_probability"]
    )
    df.event_resolution = timedelta(0)
    return df


def upsample_calendar_events(
    df: "classes.BeliefsDataFrame" | pd.DataFrame,
    event_resolution: timedelta | NominalDuration,
    keep_nan_values: bool,
    method: ResamplingMethod,
) -> "classes.BeliefsDataFrame":
    """Upsample events with calendar units, splitting up each event on its own, because they differ in duration.

    See upsample_beliefs_data_frame for the parameters.
    """
    if method not in RESAMPLING_METHODS:
        raise ValueError(f"Unsupported resampling method '{method}'.")
    levels = []
    if isinstance(df, classes.BeliefsDataFrame):
        levels = [lvl for lvl in df.index.names if lvl != "event_start"]
    from_resolution = df.event_resolution
    timezone = getattr(getattr(df, "sensor", None), "timezone", None)
    if levels:
        df = df.reset_index(level=levels)
    positions, starts, shares = tb_utils.split_events(
        pd.DatetimeIndex(df.index), from_resolution, event_resolution, timezone
    )
    df = df.iloc[positions].copy()
    df.index = starts.rename("event_start")
    if method == "sum":
        df["event_value"] = df["event_value"] * shares
    if not keep_nan_values:
        df = df.dropna()
    if levels:
        df = df.set_index(levels, append=True)
    df.event_resolution = event_resolution
    return df


def upsample_beliefs_data_frame(
    df: "classes.BeliefsDataFrame" | pd.DataFrame,
    event_resolution: timedelta,
    keep_nan_values: bool = False,
    boundary_policy: str = "first",
    method: ResamplingMethod = "mean",
) -> "classes.BeliefsDataFrame":
    """Because simply doing df.resample().ffill() does not correctly resample the last event in the data frame.

    :param df:                  In case of a regular pd.DataFrame, make sure to set df.event_resolution before passing it to this function.
    :param event_resolution:    Resolution to upsample to.
    :param keep_nan_values:     If True, place back resampled NaN values. Drops NaN values by default.
    :param boundary_policy:     When upsampling to instantaneous events,
                                take the 'max', 'min' or 'first' value at event boundaries.
    :param method:              If 'sum', we upsample by splitting evenly.
                                If 'mean', 'max', 'min', 'first' or 'last', we upsample by forward filling.
    """
    if df.empty:
        df.event_resolution = event_resolution
        return df
    if event_resolution == timedelta(0):
        return convert_to_instantaneous(
            df=df,
            boundary_policy=boundary_policy,
        )
    from_event_resolution = df.event_resolution
    if from_event_resolution == timedelta(0):
        raise NotImplementedError("Cannot upsample from zero event resolution.")
    if isinstance(from_event_resolution, NominalDuration):
        return upsample_calendar_events(df, event_resolution, keep_nan_values, method)
    resample_ratio = pd.to_timedelta(to_offset(from_event_resolution)) / pd.Timedelta(
        event_resolution
    )
    if keep_nan_values:
        # Back up NaN values.
        # We are flagging the positions of the NaN values in the original data with a unique number.
        # The unique number is the series' L1 norm + 1, which is guaranteed not to exist within the series.
        # For example, for x = [-2, 2, 0, 1, 0.5]  =>  y = L1 norm + 1 = 5.5 + 1 = 6.5
        # The ( + 1 ) is needed for the special case of a series with only a single non-zero value.
        # For example, for x = [0, 2, 0, 0, 0]  =>  y = L1 norm + 1 = 2 + 1 = 3
        unique_event_value_not_in_df = df["event_value"].abs().sum() + 1
        df = df.fillna(unique_event_value_not_in_df)
    if isinstance(df, classes.BeliefsDataFrame):
        start = df.event_starts[0]
        end = df.event_starts[-1] + from_event_resolution
    else:
        start = df.index[0]
        end = df.index[-1] + from_event_resolution
    new_index = initialize_index(
        start=start,
        end=end,
        resolution=event_resolution,
    )
    # Reindex to introduce NaN values, then forward fill by the number of steps
    # needed to have the new resolution cover the old resolution.
    # For example, when resampling from a resolution of 30 to 20 minutes (NB frequency is 1 hour):
    # event_start               event_value
    # 2020-03-29 10:00:00+02:00 1000.0
    # 2020-03-29 11:00:00+02:00 NaN
    # 2020-03-29 12:00:00+02:00 2000.0
    # After reindexing
    # event_start               event_value
    # 2020-03-29 10:00:00+02:00 1000.0
    # 2020-03-29 10:20:00+02:00 NaN
    # 2020-03-29 10:40:00+02:00 NaN
    # 2020-03-29 11:00:00+02:00 NaN
    # 2020-03-29 11:20:00+02:00 NaN
    # 2020-03-29 11:40:00+02:00 NaN
    # 2020-03-29 12:00:00+02:00 2000.0
    # 2020-03-29 12:20:00+02:00 NaN
    # 2020-03-29 12:40:00+02:00 NaN
    # After filling a limited number of NaN values (ceil(30/20)-1 == 1)
    # event_start               event_value
    # 2020-03-29 10:00:00+02:00 1000.0
    # 2020-03-29 10:20:00+02:00 1000.0
    # 2020-03-29 10:40:00+02:00 NaN
    # 2020-03-29 11:00:00+02:00 NaN
    # 2020-03-29 11:20:00+02:00 NaN
    # 2020-03-29 11:40:00+02:00 NaN
    # 2020-03-29 12:00:00+02:00 2000.0
    # 2020-03-29 12:20:00+02:00 2000.0
    # 2020-03-29 12:40:00+02:00 NaN
    if isinstance(df, classes.BeliefsDataFrame):
        index_levels = df.index.names
        levels_to_reset = [lvl for lvl in index_levels if lvl != "event_start"]
        df = df.reset_index(level=levels_to_reset)
    df = df.reindex(new_index)
    if method not in RESAMPLING_METHODS:
        raise ValueError(f"Unsupported resampling method '{method}'.")
    df = df.ffill(
        limit=math.ceil(resample_ratio) - 1 if resample_ratio > 1 else None,
    )
    if method == "sum":
        df["event_value"] /= resample_ratio
    df = df.dropna()
    if isinstance(df, classes.BeliefsDataFrame):
        df = df.set_index(levels_to_reset, append=True)
    if keep_nan_values:
        # place back original NaN values
        df = df.replace(unique_event_value_not_in_df, np.nan)
    df.event_resolution = event_resolution
    return df


def drop_unchanged_beliefs(
    bdf: classes.BeliefsDataFrame,
    timed_belief_class: type[classes.TimedBeliefDBMixin] | None = None,
    session: Session | None = None,
) -> classes.BeliefsDataFrame:
    """Drop beliefs that say the same as the belief right before them.

    A belief is unchanged if the belief right before it, about the same event and from the same source,
    gives the same value for each cumulative probability.
    "Right before" is in belief-time order, among the beliefs in the frame and, if a session is given, the ones already stored,
    so a value that changes and changes back is kept, also when the whole change is in one frame.
    Of a run of equal beliefs, the earliest is kept, so a value is known from the moment it was first believed.
    This is the rule of FlexMeasures' drop_unchanged_beliefs (FlexMeasures PR #2687).

    Ex-ante and ex-post beliefs are compared separately, so that the oldest ex-post belief is kept,
    even if it does not deviate from the most recent ex-ante belief.
    A probabilistic belief is compared whole, and kept whole if any of its cumulative probabilities changed.

    :param bdf:                 the beliefs to filter
    :param timed_belief_class:  the database class of the beliefs (a TimedBeliefDBMixin subclass), to look up stored beliefs
    :param session:             if given (together with timed_belief_class), also compare with the beliefs stored for the frame's sensor,
                                which is useful to prevent cluttering up a database with unchanged beliefs,
                                and to prevent duplicate key violations when the same beliefs are saved again
    :returns:                   the beliefs that are not unchanged, as rows of the given frame,
                                with its index (index type and level order) and in its row order, also when the frame is empty
    :raises ValueError:         if only one of timed_belief_class and session is given
    """
    if (session is None) != (timed_belief_class is None):
        raise ValueError(
            "To compare with stored beliefs, pass both session and timed_belief_class; to compare within the frame only, pass neither."
        )
    if bdf.empty:
        return bdf
    is_ex_ante = np.asarray(bdf.belief_horizons > timedelta(0))
    if is_ex_ante.all() or not is_ex_ante.any():
        return bdf[_kept_rows(bdf, timed_belief_class, session)]
    # Ex-ante and ex-post beliefs are compared separately; the kept rows of both stay in the frame's row order.
    is_kept = np.zeros(len(bdf), dtype=bool)
    for is_kind in (is_ex_ante, ~is_ex_ante):
        is_kept[is_kind] = _kept_rows(bdf[is_kind], timed_belief_class, session)
    return bdf[is_kept]


def _kept_rows(
    bdf: classes.BeliefsDataFrame,
    timed_belief_class: type[classes.TimedBeliefDBMixin] | None,
    session: Session | None,
) -> np.ndarray:
    """Which rows of bdf (all ex-ante or all ex-post beliefs) to keep, compared with the stored beliefs of the same kind, if a session is given."""
    bdf_db = None
    stored_sources = [
        source
        for source in bdf.lineage.sources
        if getattr(source, "id", None) is not None
    ]
    if session is not None and stored_sources:
        # Look up the stored beliefs of the same kind (ex-ante or ex-post) and from the same sources,
        # so that each new belief can be compared with the one right before it.
        lookup = (
            dict(horizons_at_least=timedelta(0))
            if bdf.belief_horizons[0] > timedelta(0)
            else dict(horizons_at_most=timedelta(0))
        )
        bdf_db = timed_belief_class.search_session(
            session=session,
            sensor=bdf.sensor,
            event_ends_after=bdf.event_starts.min(),
            event_starts_before=bdf.event_ends.max(),
            source=stored_sources,
            most_recent_beliefs_only=False,
            **lookup,
        )
    return _is_kept(bdf, bdf_db)


def _drop_unchanged_beliefs_compared_to(
    bdf: classes.BeliefsDataFrame,
    bdf_db: classes.BeliefsDataFrame | None,
) -> classes.BeliefsDataFrame:
    """Drop the beliefs in bdf that say the same as the belief right before them, among the beliefs in bdf and bdf_db together.

    Returns rows of bdf, as given (see _is_kept).
    """
    if bdf.empty:
        return bdf
    return bdf[_is_kept(bdf, bdf_db)]


def _is_kept(
    bdf: classes.BeliefsDataFrame,
    bdf_db: classes.BeliefsDataFrame | None,
) -> np.ndarray:
    """Which rows of bdf say something else than the belief right before them, among the beliefs in bdf and bdf_db together.

    Assumes either all ex-ante beliefs or all ex-post beliefs. Three cases are handled:

    1. An unchanged belief: the belief right before it says the same, whether that belief is stored or in bdf; it is dropped.
    2. An exact duplicate: a belief with the same belief time is stored with the same value.
       A stored belief counts as coming right before a new one at the same belief time, so it is dropped.
       A different value at the same belief time is kept, leaving it to the caller to replace or refuse the stored one.
    3. A repeated row: the same row occurs more than once in bdf, as when overlapping chunks are concatenated; it is kept once.

    Sources are compared by ID where they have one, because the frame's sources may be detached copies of the stored ones.
    Either frame may be indexed by belief time or by belief horizon, with its levels in any order;
    the result is a boolean mask over the rows of bdf, in its row order, so the frame's index needs no conversion.
    """
    rows = _belief_keys_per_row(bdf)
    repeated = rows.duplicated().to_numpy()
    new = _beliefs_as_distributions(rows[~repeated])
    if bdf_db is not None and not bdf_db.empty:
        stored = _beliefs_as_distributions(_belief_keys_per_row(bdf_db))
        # Only the events and sources in bdf matter.
        stored = stored[
            stored["event_start"].isin(new["event_start"])
            & stored["source_id"].isin(new["source_id"])
        ]
    else:
        stored = new.iloc[0:0]

    # Line up all beliefs about each event from each source in belief-time order,
    # with a stored belief coming right before a new one at the same belief time.
    sequence = pd.concat(
        [stored.assign(is_new=False), new.assign(is_new=True)], ignore_index=True
    ).sort_values(["event_start", "source_id", "belief_time", "is_new"])
    previous = sequence.groupby(["event_start", "source_id"], sort=False)[
        "distribution"
    ].shift()
    unchanged = sequence["distribution"] == previous
    kept = sequence[sequence["is_new"] & ~unchanged]

    # Keep every row of each kept belief, once.
    belief_keys = ["event_start", "source_id", "belief_time"]
    is_kept = pd.MultiIndex.from_frame(rows[belief_keys]).isin(
        pd.MultiIndex.from_frame(kept[belief_keys])
    )
    return is_kept & ~repeated


def _source_keys(index: pd.MultiIndex) -> np.ndarray:
    """The ID of each row's source, or a negative number unique to each source that has no ID.

    Each distinct source is looked up once, and its key is spread over its rows through the index's codes.
    A source without an ID (not stored, or not flushed yet) matches no stored belief,
    and two such sources must not be taken for one and the same source.
    """
    level = index.names.index("source")
    keys = []
    without_id = 0
    for source in index.levels[level]:
        source_id = getattr(source, "id", None)
        if source_id is None:
            without_id += 1
            keys.append(-without_id)
        else:
            keys.append(source_id)
    return np.asarray(keys, dtype="int64")[index.codes[level]]


def _belief_keys_per_row(bdf: classes.BeliefsDataFrame) -> pd.DataFrame:
    """The event start, source key, belief time, cumulative probability and value of each row, in the frame's row order.

    Works for a frame indexed by belief time or by belief horizon, with its levels in any order.
    Times are given in UTC, so that keys from frames in different time zones line up:
    a time in the hour that a clock change repeats equals its UTC instant, but hashes differently (PEP 495 leaves fold out of the hash).
    """
    return pd.DataFrame(
        {
            "event_start": pd.DatetimeIndex(bdf.event_starts).tz_convert("UTC"),
            "source_id": _source_keys(bdf.index),
            "belief_time": pd.DatetimeIndex(bdf.belief_times).tz_convert("UTC"),
            "cumulative_probability": bdf.index.get_level_values(
                "cumulative_probability"
            ),
            "event_value": bdf["event_value"].to_numpy(),
        }
    )


def _beliefs_as_distributions(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per belief, holding its whole distribution as a tuple of (cumulative probability, value) pairs.

    Takes the rows of a frame as _belief_keys_per_row describes them.
    """
    rows = rows.sort_values(
        ["event_start", "source_id", "belief_time", "cumulative_probability"]
    )
    belief_keys = ["event_start", "source_id", "belief_time"]
    # A missing value repeats a missing value, so NaN is replaced by None, which equals itself.
    values = rows["event_value"].astype(object).where(rows["event_value"].notna(), None)
    if not rows.duplicated(belief_keys).any():
        # Deterministic beliefs (one row each) need no grouping.
        # Each is still wrapped as a tuple of pairs, so that it compares equal to the same belief from the grouped path below.
        rows["distribution"] = [
            ((probability, value),)
            for probability, value in zip(rows["cumulative_probability"], values)
        ]
        return rows[belief_keys + ["distribution"]].reset_index(drop=True)
    rows["pair"] = list(zip(rows["cumulative_probability"], values))
    return (
        rows.groupby(belief_keys, sort=False)["pair"]
        .agg(tuple)
        .rename("distribution")
        .reset_index()
    )
