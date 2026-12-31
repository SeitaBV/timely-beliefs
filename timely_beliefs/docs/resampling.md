# Resampling

BeliefsDataFrames come with a custom resample method `.resample_events()` to infer new beliefs about underlying events over time (upsampling) or aggregated events over time (downsampling).

Resampling a BeliefsDataFrame can be an expensive operation, especially when the frame contains probabilistic beliefs.
When downsampling, so can having many different belief times, unless you pass `keep_only_most_recent_belief=True`.

## Table of contents

1. [Upsampling](#upsampling)
1. [Downsampling](#downsampling)

## Upsampling

Each belief is repeated for its own sub-events, and keeps its own belief time.
Missing values are left out, unless you pass `keep_nan_values=True`.

Upsample to events with a resolution of 5 minutes:

    >>> from datetime import timedelta
    >>> import timely_beliefs as tb
    >>> df = tb.examples.get_example_df()
    >>> df5m = df.resample_events(timedelta(minutes=5))
    >>> df5m.sort_index(level=["belief_time", "source"]).head(9)
                                                                                         event_value
    event_start               belief_time               source   cumulative_probability
    2000-01-03 09:00:00+00:00 2000-01-01 00:00:00+00:00 Source A 0.1587                         90.0
                                                                 0.5000                        100.0
                                                                 0.8413                        110.0
    2000-01-03 09:05:00+00:00 2000-01-01 00:00:00+00:00 Source A 0.1587                         90.0
                                                                 0.5000                        100.0
                                                                 0.8413                        110.0
    2000-01-03 09:10:00+00:00 2000-01-01 00:00:00+00:00 Source A 0.1587                         90.0
                                                                 0.5000                        100.0
                                                                 0.8413                        110.0
    sensor: <Sensor: weight>, event_resolution: 0:05:00

When resampling, the event resolution of the underlying sensor remains the same (it's still a fixed property of the sensor):

    >>> df.sensor.event_resolution == df5m.sensor.event_resolution
    True

However, the event resolution of the BeliefsDataFrame is updated, as well as knowledge horizons and knowledge times: 

    >>> df5m.event_resolution
    datetime.timedelta(seconds=300)
    >>> -df.knowledge_horizons[0]  # note negative horizons denote "after the fact", and the original resolution was 15 minutes
    Timedelta('0 days 00:15:00')
    >>> -df5m.knowledge_horizons[0]
    Timedelta('0 days 00:05:00')

See [Keeping track of time](timing.md#event-resolution-vs-event-frequency) for details on how event resolution relates to event frequency during resampling.

## Downsampling

Downsample to events with a resolution of 2 hours:

    >>> df2h = df.resample_events(timedelta(hours=2))
    >>> df2h.sort_index(level=["belief_time", "source"]).head(15)
                                                                                         event_value
    event_start               belief_time               source   cumulative_probability
    2000-01-03 08:00:00+00:00 2000-01-01 00:00:00+00:00 Source A 0.158700                       90.0
                                                                 0.500000                      100.0
                                                                 1.000000                      110.0
    2000-01-03 10:00:00+00:00 2000-01-01 00:00:00+00:00 Source A 0.025186                      225.0
                                                                 0.079350                      235.0
                                                                 0.133514                      240.0
                                                                 0.212864                      245.0
                                                                 0.329350                      250.0
                                                                 0.408700                      255.0
                                                                 0.579350                      260.0
                                                                 0.750000                      265.0
                                                                 1.000000                      275.0
    2000-01-03 12:00:00+00:00 2000-01-01 00:00:00+00:00 Source A 0.158700                      360.0
                                                                 0.500000                      400.0
                                                                 1.000000                      440.0
    sensor: <Sensor: weight>, event_resolution: 2:00:00
    >>> -df2h.knowledge_horizons[0]
    Timedelta('0 days 02:00:00')

Notice the time-aggregation of probabilistic beliefs about the two events between 10 AM and noon.
Three possible outcomes for both events led to nine possible worlds, because downsampling assumes by default that the values indicate discrete possible outcomes.

### Where new events start

New events start on the clock of the sensor or with the first recorded event.
Use `origin` to choose:

    >>> df.resample_events(timedelta(hours=2), origin="clock")

| `origin` | New events start | Quarter-hourly values from 1:30 on give hours from |
|---|---|---|
| `"clock"` | at whole multiples of the resolution on the clock | 1:00, 2:00, 3:00, ... (the first one is only partly recorded) |
| `"start"` | with the first recorded event, counting on in absolute time | 1:30, 2:30, 3:30, ... |

With `"clock"`, new events start at the same times for any part of the data, so you can resample one part after the other.

By default, new events start with the first recorded one if all beliefs come from one source, are not probabilistic,
and were formed at the same time (or if you pass `keep_only_most_recent_belief=True`).
Otherwise, they start on the clock, as in the example above.

Some details:

- Calendar units, such as `"P1D"` and `"P1M"`, always follow the calendar.
- `"clock"` counts from local midnight, so events of 2 hours start at even hours. Starting them at 1:00, 3:00 and so on is not supported.
- `"start"` means the same as in Pandas. `"clock"` has no equivalent there: `"start_day"` and `"epoch"` count in absolute time, so events of 2 hours or more can be an hour off after a clock change.
- On the clock, resolutions that don't fit in a day are counted from January 1st, 1970. For example, 7 times 24 hours starts on a Thursday.
- If the clock changes, events of 2 hours or more don't fit in that day a whole number of times.
  With `"clock"`, two of the new events then overlap, but each value still counts only once, in an event that it falls within.
  For example, when the clock moves from 2:00 to 3:00 in spring, the value from 3:00 to 4:00 gives an event of 2 hours that starts at 1:00.
- Resolutions of whole days start at midnight, so on a day when the clock changes, `timedelta(hours=24)` combines the values of 23 or 25 hours.

## Resampling methods

By default, downsampling takes the mean, which suits values such as power and prices.
Use `method` to aggregate in another way, for example for the energy used in each event:

    >>> df.resample_events(timedelta(hours=2), method="sum")

| `method` | Downsampling | Upsampling | For example |
|---|---|---|---|
| `"mean"` (default) | mean | repeats each value | power, prices |
| `"sum"` | sum | splits each value evenly | energy |
| `"max"`, `"min"` | highest or lowest value | repeats each value | limits |
| `"first"`, `"last"` | first or last value | repeats each value | readings taken at the start or end of each event |

Missing values are ignored, so `"first"` takes the first value there is.
Probabilistic beliefs are combined in the same way as for the mean, assuming the events are independent.
With more than 3 events in one, the probabilities are estimated from random draws, except for `"first"` and `"last"`, which are exact.
Instantaneous sensors only support the default, which keeps the values at the start of each resampled event, for each source and belief time.
