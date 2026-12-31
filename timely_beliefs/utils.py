from __future__ import annotations

import operator
import re
import warnings
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np
import pandas as pd
import pytz
from pandas.tseries.frequencies import to_offset

from timely_beliefs.nominal_duration import NominalDuration, parse_iso_duration


def parse_timedelta_like(
    td: timedelta | str | pd.Timedelta,
    variable_name: str | None = None,
) -> timedelta:
    """Parse timedelta like objects as a datetime.timedelta object.

    The interpretation of M (month), Y and y (year) units as a timedelta is ambiguous (e.g. td="1Y").
    For these cases, Pandas (since 0.25) gives a FutureWarning, warning that support for these units will be removed.
    This function throws a ValueError in case Pandas gives a FutureWarning.
    https://pandas.pydata.org/docs/whatsnew/v0.25.0.html#deprecations
    It also throws a ValueError for ISO 8601 durations with months or years, because Pandas reads P1M as 1 minute.
    Use parse_resolution for those.

    :param td: timedelta-like object
    :param variable_name: used to give a better error message in case the variable failed to parse
    :return: timedelta
    """
    try:
        with warnings.catch_warnings():
            # Only the FutureWarning is ours to turn into a ValueError.
            # Other warnings (e.g. a DeprecationWarning pandas 2 emits on numpy 2.5) reach the caller unchanged.
            warnings.simplefilter("error", FutureWarning)
            if isinstance(td, str):
                if re.match(r"[-+]?P[^T]*[MY]", td):
                    raise ValueError("the length of a month or year varies.")
                try:
                    td = pd.Timedelta(td)
                except ValueError as e:
                    # catch cases like "H" -> "1H"
                    if "unit abbreviation w/o a number" in str(e):
                        td = pd.Timedelta(f"1{td}")
                    else:
                        # Reraise needed since pandas==2.0.0 throws a ValueError for ambiguous timedelta, rather than a FutureWarning
                        raise e
            if isinstance(td, pd.Timedelta):
                td = td.to_pytimedelta()
    except (ValueError, FutureWarning) as e:
        raise ValueError(
            f"Could not parse {variable_name if variable_name else 'timedelta'} {td}, because {e}"
        )
    return td


def parse_resolution(
    resolution: timedelta | NominalDuration | str | pd.Timedelta | None,
    variable_name: str = "event_resolution",
) -> timedelta | NominalDuration | None:
    """Parse an event resolution, which is either an absolute duration (a timedelta) or has calendar units (a NominalDuration).

    ISO 8601 durations with calendar units (such as P1M or P1D) and pandas offsets of days (such as 1D) have calendar units.
    Anything else is parsed like parse_timedelta_like does, so timedelta(days=1) is 24 hours, just like PT24H.
    """
    if isinstance(resolution, NominalDuration):
        return resolution
    if isinstance(resolution, pd.offsets.Day):
        return NominalDuration(days=resolution.n)
    if isinstance(resolution, str):
        if match := re.fullmatch(r"(\d*)D", resolution):
            return NominalDuration(days=int(match[1] or 1))
        try:
            return parse_iso_duration(resolution)
        except ValueError:
            pass
    return parse_timedelta_like(resolution, variable_name)


def parse_datetime_like(
    dt: datetime | str | pd.Timestamp | pd.Series, variable_name: str | None = None
) -> datetime | pd.DatetimeIndex | pd.Series:
    """Parse datetime-like objects as a datetime.datetime object.

    :param dt: datetime-like object
    :param variable_name: used to give a better error message in case the variable failed to parse
    :return: timezone-aware datetime
    """
    try:
        if isinstance(dt, str):
            dt = pd.Timestamp(dt)
        if isinstance(dt, pd.Timestamp):
            dt = dt.to_pydatetime()
        # Skip Series that hold datetimes already,
        # because pd.to_datetime would still create Timestamps from them, to decide whether to cache its parsing
        if isinstance(dt, pd.Series) and not pd.api.types.is_datetime64_any_dtype(dt):
            dt = pd.to_datetime(dt)
    except ValueError as e:
        raise ValueError(
            f"Could not parse {variable_name if variable_name else 'datetime'} {dt}, because {e}"
        )
    return enforce_tz(dt, variable_name)


def parse_datetime_bound(
    dt: datetime | str | pd.Timestamp, variable_name: str | None = None
) -> datetime:
    """Parse a datetime-like search bound as a timezone-aware datetime.datetime object in UTC.

    Search bounds are shifted by timedeltas (such as an event resolution or a knowledge horizon).
    Adding a timedelta to a datetime.datetime is wall-clock arithmetic within its tzinfo,
    which for a zoneinfo.ZoneInfo (the default tzinfo of pandas 3) is off by an hour
    whenever the result crosses a DST transition, and also resets the fold attribute,
    so that a datetime within the repeated hour of a backward DST transition moves to its first occurrence.
    In UTC, adding a timedelta is absolute arithmetic, which is what the search filters need.

    :param dt: datetime-like object
    :param variable_name: used to give a better error message in case the variable failed to parse
    :return: timezone-aware datetime in UTC
    """
    return parse_datetime_like(dt, variable_name).astimezone(timezone.utc)


def to_utc(dt: datetime) -> datetime:
    """Convert a timezone-aware datetime.datetime to UTC.

    Subtracting two datetimes that share a tzinfo is wall-clock arithmetic,
    which for a zoneinfo.ZoneInfo (the default tzinfo of pandas 3) is off by an hour
    whenever there is a DST transition between them. In UTC, the difference is absolute.
    """
    return dt.astimezone(timezone.utc)


def shift_datetime(dt: datetime, td: timedelta) -> datetime:
    """Shift a timezone-aware datetime.datetime by a timedelta in absolute time, keeping its timezone.

    Adding a timedelta to a datetime.datetime is wall-clock arithmetic within its tzinfo,
    which for a zoneinfo.ZoneInfo (the default tzinfo of pandas 3) is off by an hour
    whenever the result crosses a DST transition (see also parse_datetime_bound).
    Here, the shift is done in UTC, after which the result is converted back to the original timezone.

    A pytz timezone is the exception: its tzinfo has a constant UTC offset, so adding a timedelta is absolute already.
    The result then keeps the UTC offset of dt, also if another offset is valid at the shifted time.

    :param dt: timezone-aware datetime
    :param td: timedelta to add (use a negative timedelta to shift back in time)
    :return: timezone-aware datetime in the timezone of dt
    """
    if isinstance(dt.tzinfo, pytz.BaseTzInfo):
        return dt + td
    return (to_utc(dt) + td).astimezone(dt.tzinfo)


def enforce_tz(
    dt: datetime | pd.DatetimeIndex | pd.Series, variable_name: str | None = None
) -> datetime | pd.DatetimeIndex | pd.Series:
    """Raise exception in case of a timezone-naive datetime.

    :param dt: datetime, pd.DatetimeIndex or pd.Series
    :param variable_name: used to give a better error message in case the variable contained a timezone-naive datetime
    :return: timezone-aware datetime
    """
    if isinstance(dt, pd.Series):
        if len(dt) == 0:
            return dt
        elif dt.dt.tz is None:
            raise TypeError(
                f"The timely-beliefs package does not work with timezone-naive datetimes. Please localize your {variable_name if variable_name else 'Series'} starting with {dt[0]}."
            )
        return dt
    elif isinstance(dt, pd.DatetimeIndex):
        if len(dt) == 0:
            return dt
        elif dt.tz is None:
            raise TypeError(
                f"The timely-beliefs package does not work with timezone-naive datetimes. Please localize your {variable_name if variable_name else 'DatetimeIndex'} starting with {dt[0]}."
            )
        return dt
    elif not hasattr(dt, "tzinfo") or dt.tzinfo is None:
        raise TypeError(
            f"The timely-beliefs package does not work with timezone-naive datetimes. Please localize your {variable_name if variable_name else 'datetime'} {dt}."
        )
    return dt


def resolution_to_offset(
    resolution: timedelta | NominalDuration,
) -> timedelta | pd.DateOffset:
    """Turn a resolution into the offset that pandas steps by when building date ranges.

    Pandas 2 reads a timedelta of a whole number of days as calendar days, so we turn it into hours.
    For resampling and grouping, use resolution_to_bins instead.
    """
    if isinstance(resolution, NominalDuration):
        return resolution.to_offset()
    td = pd.Timedelta(resolution)
    if td and td == pd.Timedelta(days=td.days):
        return pd.offsets.Hour(24 * td.days)
    return resolution


def offset_to_resolution(offset: pd.DateOffset) -> timedelta | NominalDuration:
    """Turn a frequency, as inferred by pandas, into the resolution of events that follow each other up."""
    for cls, months in (
        (pd.offsets.MonthBegin, 1),
        (pd.offsets.QuarterBegin, 3),
        (pd.offsets.YearBegin, 12),
    ):
        if isinstance(offset, cls):
            return NominalDuration(months=months * offset.n)
    if isinstance(offset, pd.offsets.Day):
        return NominalDuration(days=offset.n)
    return pd.Timedelta(offset).to_pytimedelta()


def resolution_to_bins(
    resolution: timedelta | NominalDuration,
) -> timedelta | pd.DateOffset:
    """Turn a resolution into the offset that pandas resamples or groups by, given that it cannot do so by a DateOffset of months.

    Calendar months, quarters and years become bins that start on the first day of the calendar month, quarter or year,
    regardless of when the data starts.
    Pandas has no such bins for other numbers of months: it would start counting from the first month in the data.
    """
    if isinstance(resolution, NominalDuration) and (
        resolution.months or resolution.time
    ):
        months, days, time = resolution.parts
        if not days and not time:
            if months == 1:
                return pd.offsets.MonthBegin()
            if months == 3:
                return pd.offsets.QuarterBegin(startingMonth=1)
            if months % 12 == 0:
                return pd.offsets.YearBegin(months // 12)
        raise NotImplementedError(
            f"Cannot resample to {resolution}. For calendar units, only whole days, P1M, P3M and whole years are supported."
        )
    return resolution_to_offset(resolution)


def floor_event_starts(
    event_starts: pd.DatetimeIndex,
    resolution: timedelta,
    origin: datetime | None = None,
    timezone=None,
) -> pd.DatetimeIndex:
    """Get the start of the longer event that each event belongs to.

    :param event_starts:    timezone-aware event starts
    :param resolution:      absolute duration of the longer events (calendar units have their own bins, see resolution_to_bins)
    :param origin:          start of one of the longer events, to count the others from in absolute time.
                            By default, count from midnight on January 1st, 1970, on the clock of the timezone,
                            so where they start does not depend on what other events there are.
                            Next to a clock change, each event then keeps to the UTC offset at its own start,
                            so it always falls within the longer event, but two longer events can overlap.
                            Longer events of whole days start at local midnight.
    :param timezone:        the timezone of that clock (defaults to that of the event starts)
    :returns:               the start of the longer event, for each event, in the timezone of the event starts
    """
    if origin is not None:
        return origin + (event_starts - origin) // resolution * pd.Timedelta(resolution)
    local = event_starts if timezone is None else event_starts.tz_convert(timezone)
    wall_clock = local.tz_localize(None)
    floored = wall_clock.floor(resolution)
    if resolution % timedelta(days=1) == timedelta(0):
        # A day starts at the first of two midnights, or right after the clock change if that skips midnight
        starts = floored.tz_localize(
            local.tz,
            ambiguous=np.ones(len(local), dtype=bool),
            nonexistent="shift_forward",
        )
    else:
        starts = local - (wall_clock - floored)
    return starts.tz_convert(event_starts.tz)


def add_resolution(start, resolution: timedelta | NominalDuration, timezone=None):
    """Get the end of the event(s) with the given start(s).

    :param start:       timezone-aware datetime, DatetimeIndex or Series
    :param resolution:  an absolute duration is added in absolute time, and calendar units by stepping through the calendar
    :param timezone:    the timezone of that calendar (defaults to that of start)
    :returns:           the end(s) in the timezone of start
    """
    return _shift_by_resolution(start, resolution, timezone, operator.add)


def subtract_resolution(end, resolution: timedelta | NominalDuration, timezone=None):
    """Get the start of the event(s) with the given end(s). See add_resolution."""
    return _shift_by_resolution(end, resolution, timezone, operator.sub)


def _shift_by_resolution(dt, resolution, timezone, shift):
    if not isinstance(resolution, NominalDuration):
        if isinstance(dt, datetime):
            return shift_datetime(dt, shift(timedelta(0), resolution))
        return shift(dt, resolution)
    if isinstance(dt, pd.Series):
        return pd.Series(
            _shift_by_resolution(pd.DatetimeIndex(dt), resolution, timezone, shift),
            index=dt.index,
            name=dt.name,
        )
    if isinstance(dt, datetime):
        shifted = _shift_by_resolution(
            pd.DatetimeIndex([dt]), resolution, timezone, shift
        )[0]
        return shifted if isinstance(dt, pd.Timestamp) else shifted.to_pydatetime()
    local = dt if timezone is None else dt.tz_convert(timezone)
    return shift(local, resolution).tz_convert(dt.tz)


def fits_in(part: timedelta | NominalDuration, whole: NominalDuration) -> bool:
    """Whether a calendar period consists of a whole number of events with the given resolution, if these start with the period.

    A resolution of less than a day fits if it fits in 24 hours, regardless of clock changes.
    """
    months, days, time = whole.parts
    if time:
        return False
    if not isinstance(part, NominalDuration):
        return timedelta(0) < part < timedelta(days=1) and not timedelta(days=1) % part
    if part.time or (part.months and part.days):
        return False
    if part.months:
        return not days and months % part.months == 0
    if months:
        return part.days == 1
    return days % part.days == 0


def split_events(
    event_starts: pd.DatetimeIndex,
    from_resolution: NominalDuration,
    to_resolution: timedelta | NominalDuration,
    timezone=None,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Split events with calendar units into shorter events, starting over at the start of each event.

    :returns: for each shorter event, the position of the event it comes from, its start, and its share of the duration of that event
    """
    event_ends = add_resolution(event_starts, from_resolution, timezone)
    positions = np.arange(len(event_starts))
    if isinstance(to_resolution, NominalDuration):
        # Step from the start each time, so that months keep starting on the same day
        steps, all_positions, all_starts = 0, [], []
        starts = event_starts
        while len(positions):
            all_positions.append(positions)
            all_starts.append(starts)
            steps += 1
            starts = add_resolution(event_starts, steps * to_resolution, timezone)
            positions = np.flatnonzero(starts < event_ends)
            starts = starts[positions]
        positions = np.concatenate(all_positions)
        starts = all_starts[0].append(all_starts[1:])
        order = np.argsort(positions, kind="stable")
        positions, starts = positions[order], starts[order]
        return positions, starts, 1 / np.bincount(positions)[positions]
    step = pd.Timedelta(to_resolution)
    lengths = event_ends - event_starts
    counts = np.ceil(np.asarray(lengths / step, dtype=float)).astype(int)
    positions = np.repeat(positions, counts)
    steps = np.arange(len(positions)) - np.repeat(np.cumsum(counts) - counts, counts)
    starts = event_starts[positions] + pd.TimedeltaIndex(steps * step)
    # A clock change can leave less time for the last one
    durations = np.minimum(
        np.asarray((event_ends[positions] - starts) / step, dtype=float), 1
    )
    shares = durations / np.asarray(lengths[positions] / step, dtype=float)
    return positions, starts, shares


def get_mean_weights(
    event_starts: pd.DatetimeIndex, resolution: timedelta | NominalDuration | None
) -> np.ndarray | None:
    """Get the number of days in each event if it lasts a number of calendar months, to weigh the events by when taking their mean.

    Returns None for any other resolution, for which each event weighs the same.
    """
    if not isinstance(resolution, NominalDuration) or not resolution.months:
        return None
    local_starts = pd.DatetimeIndex(event_starts).tz_localize(None)
    return np.asarray(resolution.anchor(local_starts).days, dtype=float)


def infer_frequency(index: pd.DatetimeIndex) -> pd.DateOffset | None:
    """Infer the frequency of a DatetimeIndex as an offset, or return None if it cannot be inferred.

    Pandas 3.1 warns that pd.infer_freq will return an offset instead of a string,
    so we opt in to that behaviour where pandas offers it, and convert the string where it does not.
    """
    try:
        with pd.option_context("future.infer_freq_returns_offset", True):
            frequency = pd.infer_freq(index)
    except (AttributeError, KeyError):
        # The option does not exist before pandas 3.1, whose OptionError subclasses both of these
        frequency = pd.infer_freq(index)
    return to_offset(frequency) if frequency is not None else None


def all_of_type(seq: Sequence, element_type) -> bool:
    """Return true if all elements in sequence are of the same type."""
    for item in seq:
        if type(item) != element_type:
            return False
    return True


def move_columns_into_index(df: pd.DataFrame, columns: list[str]):
    """Set the given columns as the index levels of df itself, like set_index(columns, inplace=True) did.

    Pandas deprecates set_index(inplace=True) (PDEP-8),
    and code that must update a given frame (such as an __init__) cannot use the copy set_index returns.
    """
    index = pd.MultiIndex.from_frame(df[columns])
    for column in columns:
        del df[column]
    df.index = index


def replace_multi_index_level(
    df: "classes.BeliefsDataFrame",  # noqa: F821
    level: str,
    index: pd.Index,
    intersection: bool = False,
    sort: bool = True,
) -> "classes.BeliefsDataFrame":  # noqa: F821
    """Replace one of the index levels of the multi-indexed DataFrame. Returns a new DataFrame object.
    :param df: a BeliefsDataFrame (or just a multi-indexed DataFrame).
    :param level: the name of the index level to replace.
    :param index: the new index.
    :param intersection: policy for replacing the index level.
    If intersection is False then simply replace (note that the new index should have the same length as the old index).
    If intersection is True then add indices not contained in the old index and delete indices not contained in the new
    index. New rows have nan columns values and copies of the first row for other index levels (note that the resulting
    index is usually longer and contains values that were both in the old and new index, i.e. the intersection).
    :param sort: pass sort=False when the replacement index is order-preserving
    (e.g. a timezone conversion), to skip re-sorting the result.
    """
    # Todo: check whether timezone information is copied over correctly

    # Check input
    if intersection is False and len(index) != len(df.index):
        raise ValueError(
            "Cannot simply replace multi-index level with an index of different length than the original. "
            "Use intersection instead?"
        )
    if index.name is None:
        index.name = level

    new_index_values = []
    new_index_names = []
    if intersection is True:
        contained_in_old = index.isin(df.index.get_level_values(level))
        new_index_not_in_old = index[~contained_in_old]
        contained_in_new = df.index.get_level_values(level).isin(index)
        for i in df.index.names:
            if i == level:  # For the index level that should be replaced
                # Copy old values that the new index contains, and add new values that the old index does not contain
                new_index_values.append(
                    df.index.get_level_values(i)[contained_in_new].append(
                        new_index_not_in_old
                    )
                )
                new_index_names.append(index.name)
            else:  # For the other index levels
                # Copy old values that the new index contains, and add the first value to the new rows
                new_row_values = pd.Index(
                    [df.index.get_level_values(i)[0]] * len(new_index_not_in_old)
                )
                new_index_values.append(
                    df.index.get_level_values(i)[contained_in_new].append(
                        new_row_values
                    )
                )
                new_index_names.append(i)
    else:
        for i in df.index.names:
            if i == level:  # For the index level that should be replaced
                # Replace with new index
                new_index_values.append(index)
                new_index_names.append(index.name)
            else:  # For the other index levels
                # Copy all old values
                new_index_values.append(df.index.get_level_values(i))
                new_index_names.append(i)

    # Construct new MultiIndex
    mux = pd.MultiIndex.from_arrays(new_index_values, names=new_index_names)

    # Deep copy, so that mutating the returned frame never affects the caller's data
    # (pandas only guarantees that for a deep copy as long as copy-on-write is optional)
    df = df.copy(deep=True)
    # Apply new MultiIndex
    if intersection is True:
        # Reindex such that new rows get nan column values
        df = df.reindex(mux)
    else:
        # Replace the index
        df.index = mux
    return df.sort_index() if sort else df


def append_doc_of(fun):
    def decorator(f):
        if f.__doc__:
            f.__doc__ += fun.__doc__
        else:
            f.__doc__ = fun.__doc__
        return f

    return decorator


def replace_deprecated_argument(
    deprecated_arg_name: str,
    deprecated_arg_val: any,
    new_arg_name: str,
    new_arg_val: any,
    required_argument: bool = True,
) -> any:
    """Util function for replacing a deprecated argument in favour of a new argument.
    If new_arg_val was not already set, it is set to deprecated_arg_val together with a FutureWarning.
    """
    if required_argument is True and new_arg_val is None and deprecated_arg_val is None:
        raise ValueError(f"Missing argument: {new_arg_name}.")
    if deprecated_arg_val is not None:
        import warnings

        warnings.warn(
            f"Argument '{deprecated_arg_name}' will be replaced by '{new_arg_name}'. Replace '{deprecated_arg_name}' with '{new_arg_name}' to suppress this warning.",
            FutureWarning,
        )
        new_arg_val = deprecated_arg_val
    return new_arg_val


def remove_class_init_kwargs(cls, kwargs: dict) -> dict:
    """Remove kwargs used to initialize the given class."""
    params = list(cls.__init__.__code__.co_varnames)
    params.remove("self")
    for param in params:
        kwargs.pop(param, None)
    return kwargs
