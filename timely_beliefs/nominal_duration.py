from __future__ import annotations

import re
from datetime import timedelta

import pandas as pd
from sqlalchemy import Interval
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


class NominalDuration(timedelta):
    """A timedelta that remembers how many calendar months and calendar days it stands for.

    As a timedelta, a month counts as 30 days, a year as 365 days and a day as 24 hours, which is how database drivers load them.
    This way, it can be used wherever a timedelta is expected. Use to_offset to step through the calendar instead.

    >>> month = NominalDuration.from_isoformat("P1M")
    >>> month == timedelta(days=30)
    True
    >>> month.isoformat()
    'P1M'
    >>> pd.Timestamp("2026-02-01") + month.to_offset()
    Timestamp('2026-03-01 00:00:00')

    It also tells a calendar day from 24 hours, although the two are equal as a timedelta:

    >>> NominalDuration(days=1).isoformat(), NominalDuration(time=timedelta(hours=24)).isoformat()
    ('P1D', 'PT24H')

    The result of any arithmetic is a regular timedelta.
    """

    nominal_months: int
    nominal_days: int
    time: timedelta

    # SQLAlchemy looks up the type of a value in a query by its exact class, so it needs telling that this timedelta is one, too
    __sa_type_engine__ = Interval()

    def __new__(cls, months: int = 0, days: int = 0, time: timedelta = timedelta(0)):
        """
        :param months: number of calendar months (use 12 for a year)
        :param days:   number of calendar days (use 7 for a week)
        :param time:   the part that is a fixed amount of time
        """
        years, remaining_months = divmod(months, 12)
        td = timedelta(days=365 * years + 30 * remaining_months + days) + time
        self = super().__new__(cls, td.days, td.seconds, td.microseconds)
        self.nominal_months = months
        self.nominal_days = days
        self.time = timedelta(0) + time  # a regular timedelta
        return self

    def __reduce__(self):
        """Support copying and pickling."""
        return type(self), self.parts

    def __repr__(self) -> str:
        return f"NominalDuration('{self.isoformat()}')"

    @property
    def parts(self) -> tuple[int, int, timedelta]:
        """Calendar months, calendar days and fixed time. Compare these to tell P1D from PT24H, or P1M from P30D."""
        return self.nominal_months, self.nominal_days, self.time

    @classmethod
    def from_timedelta(cls, td: timedelta) -> NominalDuration:
        """Count a whole number of days as calendar days, and anything else as a fixed amount of time."""
        if isinstance(td, cls):
            return td
        if td == timedelta(days=td.days):
            return cls(days=td.days)
        return cls(time=td)

    @classmethod
    def from_isoformat(cls, duration: str) -> NominalDuration:
        """Parse an ISO 8601 duration, such as P1M, P1D or PT24H."""
        match = ISO_DURATION.fullmatch(duration)
        if match is None or not any(match.groups()):
            raise ValueError(f"Could not parse {duration!r} as an ISO 8601 duration.")
        years, months, weeks, days, hours, minutes = (
            int(group or 0) for group in match.groups()[:6]
        )
        seconds = float(match[7] or 0)
        return cls(
            months=12 * years + months,
            days=7 * weeks + days,
            time=timedelta(hours=hours, minutes=minutes, seconds=seconds),
        )

    @classmethod
    def from_postgres(cls, interval: str) -> NominalDuration:
        """Parse the text of a Postgres interval, such as '1 mon', '1 day' or '24:00:00'.

        Days next to a time of day, such as '1 day 12:00:00', are read as fixed time (here, 36 hours),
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
            return cls(time=timedelta(days=days) + time)
        return cls(months=months, days=days, time=time)

    def isoformat(self) -> str:
        """Format as an ISO 8601 duration, using years only for a multiple of 12 months."""
        years, months = divmod(self.nominal_months, 12)
        if months:
            years, months = 0, self.nominal_months
        date_part = "".join(
            f"{n}{unit}"
            for n, unit in ((years, "Y"), (months, "M"), (self.nominal_days, "D"))
            if n
        )
        minutes, seconds = divmod(self.time, timedelta(minutes=1))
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

    def to_offset(self) -> pd.DateOffset | timedelta:
        """Convert to what pandas steps by: calendar months and days as an offset, while fixed time stays as it is.

        The exception is a whole number of 24 hours, which pandas 2 would read as calendar days if it were a timedelta.
        """
        if not self.nominal_months and not self.nominal_days:
            if self.time and self.time == timedelta(days=self.time.days):
                return pd.offsets.Hour(24 * self.time.days)
            return self
        if not self.nominal_months and not self.time:
            return pd.offsets.Day(self.nominal_days)
        return pd.DateOffset(
            months=self.nominal_months,
            days=self.nominal_days,
            seconds=self.time.days * 86400 + self.time.seconds,
            microseconds=self.time.microseconds,
        )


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
    """An Interval column that is loaded as a NominalDuration.

    The column in the database stays a regular interval, so this needs no migration.
    Other databases than Postgres store no calendar units: there, every whole number of days is loaded as calendar days.
    """

    impl = Interval
    cache_ok = True

    def column_expression(self, column):
        return interval_as_text(column)

    def process_bind_param(self, value, dialect):
        """Write calendar units as such. A regular timedelta is left to the driver, which writes every 24 hours as a day."""
        if isinstance(value, NominalDuration) and dialect.name == "postgresql":
            return value.isoformat()
        return value

    def process_literal_param(self, value, dialect):
        return value

    def process_result_value(self, value, dialect):
        if isinstance(value, str):
            return NominalDuration.from_postgres(value)
        if isinstance(value, timedelta):
            return NominalDuration.from_timedelta(value)
        return value

    def coerce_compared_value(self, op, value):
        """Bind only durations as an interval, and not, for instance, the datetime that a resolution is added to."""
        if value is None or isinstance(value, (timedelta, str)):
            return self
        return self.impl_instance.coerce_compared_value(op, value)

    def compare_values(self, x, y):
        """Let the session notice a change between two durations that are equal as a timedelta, such as P1D and PT24H."""
        if isinstance(x, timedelta) and isinstance(y, timedelta):
            x, y = (NominalDuration.from_timedelta(td).parts for td in (x, y))
        return x == y
