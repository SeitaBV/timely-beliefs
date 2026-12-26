from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from sqlalchemy import Interval, String, cast, func, not_, or_
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.types import TypeDecorator

ISO_DURATION = re.compile(
    r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?"
    r"(?:T(?=\d)(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?"
)
# How Postgres writes an interval as text, given its default setting for intervalstyle (postgres),
# which is also the only setting for which its Python drivers load intervals
POSTGRES_INTERVAL = re.compile(
    r"(?:([-+]?\d+) years? ?)?(?:([-+]?\d+) mons? ?)?(?:([-+]?\d+) days? ?)?"
    r"(?:([-+]?)(\d+):(\d+):(\d+(?:\.\d+)?))?"
)

# How much longer or shorter a clock change can make a calendar day
CLOCK_CHANGE = timedelta(hours=1)


def _parts(duration: timedelta | NominalDuration) -> tuple[int, int, timedelta]:
    """Get the calendar months, calendar days and amount of time."""
    if isinstance(duration, NominalDuration):
        return duration.parts
    return 0, 0, duration


@lru_cache
def _days_in_months(months: int) -> tuple[int, int]:
    """Get the lowest and highest number of days in the given number of consecutive months."""
    # The Gregorian calendar repeats itself every 400 years
    starts = np.arange(400 * 12).astype("datetime64[M]")
    lengths = (starts + months).astype("datetime64[D]") - starts.astype("datetime64[D]")
    return int(lengths.min().astype(int)), int(lengths.max().astype(int))


def _bounds(months: int, days: int, time: timedelta) -> tuple[timedelta, timedelta]:
    """Get the shortest and longest absolute duration, not counting clock changes."""
    low, high = _days_in_months(months)
    return timedelta(days=low + days) + time, timedelta(days=high + days) + time


def parse_iso_duration(duration: str) -> timedelta | NominalDuration:
    """Parse an ISO 8601 duration: one with calendar units (such as P1M or P1D) as a NominalDuration, and others (such as PT24H) as a timedelta."""
    match = ISO_DURATION.fullmatch(duration)
    if match is None or not any(match.groups()):
        raise ValueError(f"Could not parse {duration!r} as an ISO 8601 duration.")
    years, months, weeks, days, hours, minutes = (
        int(group or 0) for group in match.groups()[:6]
    )
    return _from_parts(
        months=12 * years + months,
        days=7 * weeks + days,
        time=timedelta(hours=hours, minutes=minutes, seconds=float(match[7] or 0)),
    )


def parse_postgres_interval(interval: str) -> timedelta | NominalDuration:
    """Parse the text of a Postgres interval, such as '1 mon', '1 day' or '24:00:00'.

    Days next to a time of day, such as '1 day 12:00:00', are read as an absolute duration (here, 36 hours),
    because that is how database drivers write a timedelta of more than a day.
    """
    match = POSTGRES_INTERVAL.fullmatch(interval)
    if match is None or not interval:
        raise ValueError(
            f"Could not parse {interval!r} as a Postgres interval. Is the intervalstyle set to something else than 'postgres'?"
        )
    years, months, days = (int(group or 0) for group in match.groups()[:3])
    time = timedelta(
        hours=int(match[5] or 0),
        minutes=int(match[6] or 0),
        seconds=float(match[7] or 0),
    )
    if match[4] == "-":
        time = -time
    months += 12 * years
    if time and not months:
        return timedelta(days=days) + time
    return _from_parts(months, days, time)


def _from_parts(months: int, days: int, time: timedelta) -> timedelta | NominalDuration:
    return NominalDuration(months, days, time) if months or days else time


def format_iso_duration(duration: timedelta | NominalDuration) -> str:
    """Format as an ISO 8601 duration, in which only a NominalDuration has calendar units. So, a timedelta of 1 day becomes PT24H."""
    all_months, days, time = _parts(duration)
    if time < timedelta(0):
        raise ValueError(f"Cannot format a negative duration: {time}")
    years, months = divmod(all_months, 12)
    if months:
        years, months = 0, all_months
    date_part = "".join(
        f"{n}{unit}" for n, unit in ((years, "Y"), (months, "M"), (days, "D")) if n
    )
    minutes, seconds = divmod(time, timedelta(minutes=1))
    hours, minutes = divmod(minutes, 60)
    seconds = f"{seconds.seconds}.{seconds.microseconds:06}".rstrip("0").rstrip(".")
    time_part = "".join(
        f"{n}{unit}"
        for n, unit in ((hours, "H"), (minutes, "M"), (seconds, "S"))
        if n and n != "0"
    )
    if not date_part and not time_part:
        return "PT0H"
    return f"P{date_part}" + (f"T{time_part}" if time_part else "")


def localize_index(index: pd.DatetimeIndex, tz) -> pd.DatetimeIndex:
    """Localize naive datetimes that were found by stepping through the calendar.

    Like in Postgres, a step into the hour that a clock change skips ends an hour later,
    and a step into the hour that a clock change repeats ends in its second occurrence.
    """
    return index.tz_localize(
        tz,
        nonexistent=timedelta(hours=1),
        ambiguous=np.zeros(len(index), dtype=bool),
    )


@dataclass(frozen=True)
class NominalDuration:
    """A number of calendar months and calendar days, plus possibly an amount of time, such as P1M or P1D.

    How long it takes depends on when it starts: a month has 28 to 31 days, and a day with a clock change has 23 or 25 hours.
    So this is not a timedelta, which is an absolute duration: a calendar day (P1D) is not equal to 24 hours (PT24H).

    Adding one to a datetime, or to a pandas index or series of datetimes, steps through the calendar of their timezone:

    >>> month = NominalDuration.from_isoformat("P1M")
    >>> pd.Timestamp("2026-02-01") + month
    Timestamp('2026-03-01 00:00:00')
    >>> NominalDuration(days=1) == timedelta(hours=24)
    False

    Use anchor to get the absolute duration, given a start:

    >>> NominalDuration(days=1).anchor(pd.Timestamp("2026-03-29", tz="Europe/Amsterdam")) == timedelta(hours=23)
    True

    Durations can be ordered without a start only if the order is the same for every start, and otherwise a ValueError is raised:

    >>> timedelta(hours=2) < NominalDuration(days=1), NominalDuration(days=20) < month
    (True, True)
    >>> month < NominalDuration(days=30)
    Traceback (most recent call last):
    ...
    ValueError: Whether P1M is shorter than P30D depends on when they start. Compare their absolute durations instead, using anchor(start).
    """

    months: int = 0
    days: int = 0
    time: timedelta = timedelta(0)

    # Let numpy leave arithmetic with its arrays to this class
    __array_ufunc__ = None

    def __post_init__(self):
        if not self.months and not self.days:
            raise ValueError(
                "A nominal duration needs calendar months or days. Use a timedelta for an absolute duration."
            )
        if self.months < 0 or self.days < 0:
            raise ValueError("A nominal duration cannot be negative.")

    @property
    def parts(self) -> tuple[int, int, timedelta]:
        return self.months, self.days, self.time

    def __repr__(self) -> str:
        return f"NominalDuration('{self}')"

    def __str__(self) -> str:
        return self.isoformat()

    @classmethod
    def from_isoformat(cls, duration: str) -> NominalDuration:
        """Parse an ISO 8601 duration with calendar units, such as P1M or P1D."""
        parsed = parse_iso_duration(duration)
        if not isinstance(parsed, cls):
            raise ValueError(
                f"{duration} is an absolute duration, so use a timedelta instead."
            )
        return parsed

    def isoformat(self) -> str:
        """Format as an ISO 8601 duration, using years only for a multiple of 12 months."""
        return format_iso_duration(self)

    def to_offset(self) -> pd.DateOffset:
        """Convert to what pandas steps by."""
        if not self.months and not self.time:
            return pd.offsets.Day(self.days)
        return pd.DateOffset(
            months=self.months,
            days=self.days,
            seconds=self.time.days * 86400 + self.time.seconds,
            microseconds=self.time.microseconds,
        )

    def _shift(self, dt, sign: int):
        """Step through the calendar of the timezone of the given datetime(s), forward (sign=1) or back (sign=-1)."""
        if isinstance(dt, datetime):
            shifted = self._shift(pd.DatetimeIndex([dt]), sign)[0]
            return shifted if isinstance(dt, pd.Timestamp) else shifted.to_pydatetime()
        if isinstance(dt, pd.Series):
            return pd.Series(
                self._shift(pd.DatetimeIndex(dt), sign), index=dt.index, name=dt.name
            )
        if not pd.api.types.is_datetime64_any_dtype(getattr(dt, "dtype", None)):
            return NotImplemented
        index = pd.DatetimeIndex(dt)
        if sign < 0:
            index = index - self.time
        tz = index.tz
        index = index.tz_localize(None)
        for unit in ("months", "days"):
            if n := getattr(self, unit):
                index = index + pd.DateOffset(**{unit: sign * n})
        if tz is not None:
            index = localize_index(index, tz)
        if sign > 0:
            index = index + self.time
        return index

    def __add__(self, other):
        if isinstance(other, NominalDuration):
            return NominalDuration(
                self.months + other.months,
                self.days + other.days,
                self.time + other.time,
            )
        if isinstance(other, timedelta):
            return NominalDuration(self.months, self.days, self.time + other)
        return self._shift(other, 1)

    __radd__ = __add__

    def __rsub__(self, other):
        if isinstance(other, timedelta):
            return NotImplemented
        return self._shift(other, -1)

    def __mul__(self, n: int) -> NominalDuration:
        if not isinstance(n, int):
            return NotImplemented
        return NominalDuration(n * self.months, n * self.days, n * self.time)

    __rmul__ = __mul__

    def anchor(
        self, start: datetime | pd.DatetimeIndex
    ) -> timedelta | pd.TimedeltaIndex:
        """Get the absolute duration, given one or more starts, whose timezone decides on the calendar."""
        if isinstance(start, datetime):
            start = pd.Timestamp(start)
            return (start + self - start).to_pytimedelta()
        return start + self - start

    def bounds(self) -> tuple[timedelta, timedelta]:
        """Get the shortest and longest absolute duration, over all possible starts and timezones.

        This assumes that a clock change is by an hour at most, and that clocks do not end up more than an hour from where they started.
        """
        low, high = _bounds(*self.parts)
        return low - CLOCK_CHANGE, high + CLOCK_CHANGE

    def _compare(self, other: timedelta | NominalDuration) -> tuple[bool, ...]:
        """Tell whether self is certainly shorter than, at most as long as, at least as long as, and longer than other."""
        parts = [_parts(self), _parts(other)]
        # What both have in common does not matter, so P1M1D is longer than P1M
        common = [max(min(pair), 0 * pair[0]) for pair in zip(*parts)]
        parts = [tuple(part - c for part, c in zip(p, common)) for p in parts]
        (low, high), (other_low, other_high) = (_bounds(*p) for p in parts)
        # A clock change only matters if calendar units are compared with an amount of time
        has_calendar_units = any(months or days for months, days, _ in parts)
        has_time = any(time for *_, time in parts)
        margin = CLOCK_CHANGE if has_calendar_units and has_time else timedelta(0)
        return (
            high + margin < other_low,
            high + margin <= other_low,
            low - margin >= other_high,
            low - margin > other_high,
        )

    def _order(self, other, yes: int, no: int, relation: str) -> bool:
        if not isinstance(other, (timedelta, NominalDuration)):
            return NotImplemented
        certain = self._compare(other)
        if certain[yes]:
            return True
        if certain[no]:
            return False
        raise ValueError(
            f"Whether {self} is {relation} {format_iso_duration(other)} depends on when they start."
            " Compare their absolute durations instead, using anchor(start)."
        )

    def __lt__(self, other) -> bool:
        return self._order(other, 0, 2, "shorter than")

    def __le__(self, other) -> bool:
        return self._order(other, 1, 3, "at most as long as")

    def __ge__(self, other) -> bool:
        return self._order(other, 2, 0, "at least as long as")

    def __gt__(self, other) -> bool:
        return self._order(other, 3, 1, "longer than")


class interval_as_text(FunctionElement):
    """Select an interval as text on Postgres, because its Python drivers load an interval as a regular timedelta."""

    inherit_cache = True

    def __init__(self, interval):
        super().__init__(interval)
        self.type = interval.type


@compiles(interval_as_text)
def compile_interval(element, compiler, **kw):
    return compiler.process(element.clauses, **kw)


@compiles(interval_as_text, "postgresql")
def compile_interval_postgresql(element, compiler, **kw):
    return f"CAST({compiler.process(element.clauses, **kw)} AS TEXT)"


class NominalInterval(TypeDecorator):
    """An Interval column that tells calendar units from an absolute duration.

    A value is loaded as a NominalDuration if it has calendar units (such as '1 mon' or '1 day'), and otherwise as a timedelta (such as '24:00:00').
    The column in the database stays a regular interval, so this needs no migration.
    Other databases than Postgres store no calendar units, so there, only a timedelta can be saved.
    """

    impl = Interval
    cache_ok = True

    class comparator_factory(TypeDecorator.Comparator):
        """Postgres itself says that a day equals 24 hours, and that a month equals 30 days."""

        def __eq__(self, other):
            duration = parse_iso_duration(other) if isinstance(other, str) else other
            if isinstance(duration, NominalDuration) or (
                isinstance(duration, timedelta)
                and duration
                and not duration % timedelta(days=1)
            ):
                return cast(self.expr, String) == cast(
                    cast(format_iso_duration(duration), Interval), String
                )
            return super().__eq__(other)

        def __ne__(self, other):
            if isinstance(other, (str, timedelta, NominalDuration)):
                return not_(self == other)
            return super().__ne__(other)

        def in_(self, other):
            if isinstance(other, (list, tuple, set)):
                return or_(False, *(self == duration for duration in other))
            return super().in_(other)

        def not_in(self, other):
            return not_(self.in_(other))

    def column_expression(self, column):
        return interval_as_text(column)

    def process_bind_param(self, value, dialect):
        """Write durations in ISO 8601 notation, because the drivers would write a timedelta of 24 hours as a calendar day."""
        if isinstance(value, str):
            value = parse_iso_duration(value)
        if value is None:
            return None
        if dialect.name != "postgresql":
            if isinstance(value, NominalDuration):
                raise NotImplementedError(
                    f"Saving a duration with calendar units ({value}) requires a Postgres database."
                )
            return value
        if isinstance(value, NominalDuration) and value.time and not value.months:
            raise ValueError(
                f"Cannot save {value}, because days next to a time of day are read as an absolute duration."
            )
        if isinstance(value, timedelta) and value < timedelta(0):
            return value
        return format_iso_duration(value)

    def process_literal_param(self, value, dialect):
        return value

    def process_result_value(self, value, dialect):
        return parse_postgres_interval(value) if isinstance(value, str) else value

    def coerce_compared_value(self, op, value):
        """Bind only durations as an interval, and not, for instance, the datetime that a resolution is added to."""
        if value is None or isinstance(value, (timedelta, NominalDuration, str)):
            return self
        return self.impl_instance.coerce_compared_value(op, value)


def calendar_end(start, duration: NominalDuration, timezone: str):
    """SQL expression for the end of an event that starts at the given (timezone-aware) column, stepping through the calendar of the given timezone."""
    local_end = func.timezone(timezone, start) + cast(duration.isoformat(), Interval)
    return func.timezone(timezone, local_end)
