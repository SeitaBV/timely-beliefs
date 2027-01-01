from __future__ import annotations

import csv
import io
import logging
import math
import operator
import types
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, Callable, Type, Union

from packaging import version

if TYPE_CHECKING:
    import altair as alt
    from sktime.forecasting.base import BaseForecaster

import numpy as np
import pandas as pd
import pytz
from pandas.core.generic import NDFrame
from pandas.core.groupby import DataFrameGroupBy
from pandas.util._decorators import cache_readonly
from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Interval,
    Table,
    and_,
    cast,
    func,
    select,
    text,
    union_all,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.declarative import declared_attr
from sqlalchemy.ext.hybrid import hybrid_method, hybrid_property
from sqlalchemy.orm import Session, backref, relationship
from sqlalchemy.orm.util import AliasedClass
from sqlalchemy.schema import Index
from sqlalchemy.sql.elements import BinaryExpression, ColumnClause, TextClause
from sqlalchemy.sql.expression import Selectable
from sqlalchemy.sql.visitors import iterate

import timely_beliefs.utils as tb_utils
from timely_beliefs.beliefs import probabilistic_utils
from timely_beliefs.beliefs import utils as belief_utils
from timely_beliefs.beliefs.materialized_views import get_most_recent_beliefs_mview
from timely_beliefs.beliefs.utils import is_pandas_structure, is_tb_structure, meta_repr
from timely_beliefs.db_base import Base
from timely_beliefs.nominal_duration import (
    NominalDuration,
    calendar_end,
    localize_index,
)
from timely_beliefs.sensors import utils as sensor_utils
from timely_beliefs.sensors.classes import DBSensor, Sensor, SensorDBMixin
from timely_beliefs.sensors.func_store.knowledge_horizons import ex_ante, ex_post
from timely_beliefs.sources import utils as source_utils
from timely_beliefs.sources.classes import BeliefSource, DBBeliefSource

logger = logging.getLogger(__name__)

# Below this many beliefs, a multi-row INSERT is not worth replacing: COPY only starts
# to pay once the client-side cost of binding one parameter per value dominates.
COPY_THRESHOLD = 200

# How much CSV to hand the driver at a time. Rendering the whole frame up front would
# hold a second copy of it in memory, which for a batch of a million beliefs is tens of
# megabytes that buy nothing.
_COPY_CHUNK_SIZE = 1 << 20

# What a NULL looks like on the wire. COPY's own text format uses the same marker.
_COPY_NULL = "\\N"

METADATA = ["sensor", "event_resolution"]
DatetimeLike = Union[datetime, str, pd.Timestamp]
TimedeltaLike = Union[timedelta, str, pd.Timedelta]
JoinTarget = Union[
    Selectable,
    type,
    AliasedClass,
    types.FunctionType,
]

# Columns of the beliefs table that are constant within one (event_start, source_id)
# group, and can therefore be safely referenced by a custom filter criterion that is
# applied after (rather than before) the materialized view's MIN(belief_horizon)
# aggregation, without changing the outcome.
GROUP_CONSTANT_BELIEFS_COLUMNS = {"sensor_id", "event_start", "source_id"}


def _custom_criteria_are_group_constant(
    criteria: list[BinaryExpression],
    beliefs_table: Table,
    allowed_columns: set[str] = GROUP_CONSTANT_BELIEFS_COLUMNS,
) -> bool:
    """Return True iff every criterion only references columns that are constant
    within one (event_start, source_id) group of the beliefs table, so applying
    the criterion after the mview join yields the same result as applying it
    before the MIN(belief_horizon) aggregation in the fallback subquery.

    Conservative: any construct we cannot positively introspect (e.g. text()
    clauses, or bare columns without a known table) counts as not group-constant.
    """
    for criterion in criteria:
        for element in iterate(criterion):
            if isinstance(element, TextClause):
                # Cannot introspect literal SQL; assume unsafe.
                return False
            if isinstance(element, ColumnClause):
                if element.table is None:
                    # E.g. sqlalchemy.column("x") with no known table; assume unsafe.
                    return False
                if element.table is beliefs_table:
                    if element.name not in allowed_columns:
                        return False
                # Columns of other tables (e.g. reached via the source_id join)
                # are constant within a (event_start, source_id) group, so they
                # are safe regardless of their name.
    return True


class TimedBelief(object):
    """
    The basic description of a data point as a belief, which includes the following:
    - a sensor (what the belief is about)
    - an event (an instant or period of time that the belief is about)
    - a horizon (indicating when the belief was formed with respect to the event)
    - a source (who or what formed the belief)
    - a value (what was believed)
    - a cumulative probability (the likelihood of the value being equal or lower than stated)*

    * The default assumption is that the mean value is given (cp=0.5), but if no beliefs about possible other outcomes
    are given, then this will be treated as a deterministic belief (cp=1). As an alternative to specifying a cumulative
    probability explicitly, you can specify an integer number of standard deviations which is translated
    into a cumulative probability assuming a normal distribution (e.g. sigma=-1 becomes cp=0.1587).
    """

    event_start: datetime
    belief_horizon: timedelta
    event_value: float  # todo: allow string to represent beliefs about labels? But what would nominal data mean for the interpretation of cp?
    sensor: Sensor
    source: BeliefSource
    cumulative_probability: float

    def __init__(
        self,
        sensor: Sensor,
        source: BeliefSource | str | int,
        event_value: float | None = None,
        cumulative_probability: float | None = None,
        cp: float | None = None,
        sigma: float | None = None,
        event_start: DatetimeLike | None = None,
        event_time: DatetimeLike | None = None,
        belief_horizon: TimedeltaLike | None = None,
        belief_time: DatetimeLike | None = None,
    ):
        self.sensor = sensor
        self.source = source_utils.ensure_source_exists(source)
        self.event_value = event_value

        if [cumulative_probability, cp, sigma].count(None) not in (2, 3):
            raise ValueError(
                "Must specify either cumulative_probability, cp, sigma or none of them (0.5 is the default value)."
            )
        if cumulative_probability is not None:
            self.cumulative_probability = cumulative_probability
        elif cp is not None:
            self.cumulative_probability = cp
        elif sigma is not None:
            self.cumulative_probability = 1 / 2 + (math.erf(sigma / 2**0.5)) / 2
        else:
            self.cumulative_probability = 0.5

        if [event_start, event_time].count(None) != 1:
            raise ValueError("Must specify either an event_start or an event_time.")
        elif event_start is not None:
            self.event_start = tb_utils.parse_datetime_like(event_start, "event_start")
        elif event_time is not None:
            if self.sensor.event_resolution != timedelta():
                raise KeyError(
                    "Sensor has a non-zero resolution, so it doesn't measure instantaneous events. "
                    "Use event_start instead of event_time."
                )
            self.event_start = tb_utils.parse_datetime_like(event_time, "event_time")

        if [belief_horizon, belief_time].count(None) != 1:
            raise ValueError("Must specify either a belief_horizon or a belief_time.")
        elif belief_horizon is not None:
            self.belief_horizon = tb_utils.parse_timedelta_like(belief_horizon)
        elif belief_time is not None:
            belief_time = tb_utils.parse_datetime_like(belief_time, "belief_time")
            # Subtract in UTC: subtracting two datetimes that share a tzinfo is wall-clock arithmetic,
            # which is off by an hour if there is a DST transition between them
            self.belief_horizon = tb_utils.to_utc(
                self.sensor.knowledge_time(self.event_start, self.event_resolution)
            ) - tb_utils.to_utc(belief_time)

    def __repr__(self):
        return (
            "<TimedBelief: at %s, the value of %s is %.2f (by %s with horizon %s)>"
            % (
                self.event_start,
                self.sensor,
                self.event_value,
                self.source,
                self.belief_horizon,
            )
        )

    @hybrid_property
    def event_end(self) -> datetime:
        return tb_utils.add_resolution(
            self.event_start, self.sensor.event_resolution, self.sensor.timezone
        )

    @hybrid_property
    def knowledge_time(self) -> datetime:
        return self.sensor.knowledge_time(self.event_start, self.event_resolution)

    @hybrid_property
    def knowledge_horizon(self) -> timedelta:
        return self.sensor.knowledge_horizon(self.event_start, self.event_resolution)

    @hybrid_property
    def event_resolution(self) -> timedelta:
        return self.sensor.event_resolution

    @hybrid_property
    def belief_time(self) -> datetime:
        return tb_utils.shift_datetime(self.knowledge_time, -self.belief_horizon)

    @property
    def source_id(self):
        """Convenience method so these and DBTimedBelief can be treated equally"""
        if self.source is not None:
            return self.source.name
        return None


class TimedBeliefDBMixin(TimedBelief):
    """
    Mixin class for a table with beliefs.
    The fields source and sensor do not point to another table - overwrite them to make that happen.
    """

    @declared_attr
    def __table_args__(cls):
        return (
            Index(
                f"{cls.__tablename__}_search_session_idx",
                "event_start",
                "sensor_id",
                "source_id",
                postgresql_include=[
                    "belief_horizon",  # we use min() on this (most_recent_beliefs_only)
                ],
            ),
            Index(
                f"{cls.__tablename__}_search_session_singleevent_idx",
                "sensor_id",
                "event_start",
            ),
        )

    event_start = Column(DateTime(timezone=True), primary_key=True)
    belief_horizon = Column(Interval(), nullable=False, primary_key=True)
    cumulative_probability = Column(
        Float, nullable=False, primary_key=True, default=0.5
    )
    event_value = Column(Float, nullable=False)

    @declared_attr
    def sensor_id(cls):
        return Column(
            Integer(),
            ForeignKey("sensor.id", ondelete="CASCADE"),
            primary_key=True,
        )

    @declared_attr
    def source_id(cls):
        return Column(Integer, ForeignKey("belief_source.id"), primary_key=True)

    def __init__(
        self,
        sensor: DBSensor,
        source: DBBeliefSource,
        event_value: float | None = None,
        cumulative_probability: float | None = None,
        cp: float | None = None,
        sigma: float | None = None,
        event_start: DatetimeLike | None = None,
        event_time: DatetimeLike | None = None,
        belief_horizon: TimedeltaLike | None = None,
        belief_time: DatetimeLike | None = None,
    ):
        self.sensor_id = sensor.id
        self.source_id = source.id
        TimedBelief.__init__(
            self,
            sensor=sensor,
            source=source,
            event_value=event_value,
            cumulative_probability=cumulative_probability,
            cp=cp,
            sigma=sigma,
            event_start=event_start,
            event_time=event_time,
            belief_horizon=belief_horizon,
            belief_time=belief_time,
        )

    @classmethod
    def add_to_session(
        cls,
        session: Session,
        beliefs_data_frame: "BeliefsDataFrame",
        expunge_session: bool = False,
        allow_overwrite: bool = False,
        bulk_save_objects: bool = True,
        commit_transaction: bool = False,
    ):
        """Add a BeliefsDataFrame as timed beliefs to a database session.

        If you are adding lots of beliefs, it's most efficient to use expunge_session=True and allow_overwrite=False

        :param session:             the database session to use
        :param beliefs_data_frame:  the BeliefsDataFrame to be persisted
        :param expunge_session:     if True, all non-flushed instances are removed from the session before adding beliefs.
                                    Expunging can resolve problems you might encounter with states of objects in your session.
                                    When using this option, you might want to flush newly-created objects which are not beliefs
                                    (e.g. a sensor or data source object).
        :param allow_overwrite:     if True, new objects are merged
                                    if False, objects are added to the session or bulk saved
        :param bulk_save_objects:   if True, objects are bulk saved with session.bulk_save_objects(),
                                    which is quite fast but has several caveats, see:
                                    https://docs.sqlalchemy.org/orm/persistence_techniques.html#bulk-operations-caveats
                                    if False, objects are added to the session with session.add_all()
        :param commit_transaction:  if True, the session is committed
                                    if False, you can still add other data to the session
                                    and commit it all within an atomic transaction
        """
        if beliefs_data_frame.empty:
            return
        # Belief timing is stored as the belief horizon rather than as the belief time
        beliefs_data_frame = (
            beliefs_data_frame.convert_index_from_belief_time_to_horizon().reset_index()
        )
        if not bulk_save_objects:
            # Only the ORM path below writes these. The bulk path used to build them
            # too, which cost more than the write it was feeding: the sensor and source
            # backrefs pull every one of them into the session, so a batch of 29k
            # beliefs spent seconds in register_object during the flush, for objects
            # nothing ever reads.
            beliefs = [
                cls(sensor=beliefs_data_frame.sensor, **d)
                for d in beliefs_data_frame.to_dict("records")
            ]

        if expunge_session:
            session.expunge_all()

        if bulk_save_objects:
            # serialize sources and sensor, while adding new sources

            # serialize sources
            beliefs_data_frame["source_id"] = beliefs_data_frame["source"].map(
                operator.attrgetter("id")
            )

            # Add new sources
            newbies = pd.isnull(beliefs_data_frame["source_id"])
            if any(newbies):
                session.add_all(beliefs_data_frame.loc[newbies, "source"])
                session.flush()  # assign IDs
                beliefs_data_frame.loc[newbies, "source_id"] = beliefs_data_frame.loc[
                    newbies, "source"
                ].map(operator.attrgetter("id"))

            # serialize sensor
            beliefs_data_frame["sensor_id"] = beliefs_data_frame.sensor.id
            beliefs_data_frame = beliefs_data_frame.drop(columns=["source"])

            if _should_copy(session, cls.__table__, beliefs_data_frame):
                cls._copy_to_session(session, beliefs_data_frame, allow_overwrite)
            else:
                smt = insert(cls).values(beliefs_data_frame.to_dict("records"))

                if allow_overwrite:
                    smt = smt.on_conflict_do_update(
                        index_elements=[
                            "event_start",
                            "belief_horizon",
                            "source_id",
                            "sensor_id",
                            "cumulative_probability",
                        ],
                        set_=dict(event_value=smt.excluded.event_value),
                    )

                session.execute(smt)

        else:
            if allow_overwrite:
                for belief in beliefs:
                    session.merge(belief)
            else:
                session.add_all(beliefs)

        if commit_transaction:
            session.commit()

    @classmethod
    def _copy_to_session(
        cls,
        session: Session,
        beliefs_data_frame: pd.DataFrame,
        allow_overwrite: bool,
    ):
        """Write beliefs with PostgreSQL's COPY rather than a multi-row INSERT.

        A multi-row ``INSERT ... VALUES`` has to bind one parameter per value, so a
        frame of tens of thousands of beliefs is compiled into hundreds of thousands of
        bound parameters before the server sees anything. COPY streams the same rows as
        text, which is roughly an order of magnitude less work on the client and rather
        less on the server too.

        Without ``allow_overwrite`` the rows go straight into the table, so a conflict
        raises just as it would have. With ``allow_overwrite`` they go into a temporary
        table first, and a single INSERT ... SELECT carries the upsert. Duplicate keys
        within one call still raise, which is what the multi-row INSERT did as well.
        """
        columns = list(beliefs_data_frame.columns)
        table = cls.__table__
        quoted = ", ".join(f'"{c}"' for c in columns)

        if allow_overwrite:
            # A temporary table, because COPY has no ON CONFLICT clause of its own.
            # Created and dropped per batch: keeping one per connection saves no round
            # trip (both shapes are four statements) and only avoids some catalog
            # churn, in exchange for a definition that outlives the transaction on a
            # pooled connection and goes stale if a migration renames or drops one of
            # the columns written here.
            staging = f"tb_copy_{table.name}"
            session.execute(
                text(
                    f'CREATE TEMPORARY TABLE "{staging}" '
                    f'(LIKE "{table.name}" INCLUDING DEFAULTS) ON COMMIT DROP'
                )
            )
            target = staging
        else:
            target = table.name

        _copy_frame(session, target, columns, beliefs_data_frame)

        if allow_overwrite:
            session.execute(
                text(
                    f'INSERT INTO "{table.name}" ({quoted}) '
                    f'SELECT {quoted} FROM "{staging}" '
                    "ON CONFLICT (event_start, belief_horizon, source_id, sensor_id, "
                    "cumulative_probability) "
                    "DO UPDATE SET event_value = EXCLUDED.event_value"
                )
            )
            session.execute(text(f'DROP TABLE "{staging}"'))

    @classmethod
    def search_session(
        cls,
        session: Session,
        sensor: SensorDBMixin | int,
        sensor_class: Type[SensorDBMixin] | None = DBSensor,
        event_starts_after: datetime | None = None,
        event_ends_after: datetime | None = None,
        event_starts_before: datetime | None = None,
        event_ends_before: datetime | None = None,
        beliefs_after: datetime | None = None,
        beliefs_before: datetime | None = None,
        horizons_at_least: timedelta | None = None,
        horizons_at_most: timedelta | None = None,
        source: BeliefSource | list[BeliefSource] | None = None,
        most_recent_beliefs_only: bool = False,
        most_recent_events_only: bool = False,
        most_recent_only: bool = False,
        place_beliefs_in_sensor_timezone: bool = True,
        place_events_in_sensor_timezone: bool = True,
        custom_filter_criteria: list[BinaryExpression] | None = None,
        custom_join_targets: list[JoinTarget] | None = None,
        use_materialized_view: bool = True,
        most_recent_beliefs_mview: Table | None = None,
        mview_cutoff: datetime | None = None,
    ) -> "BeliefsDataFrame":
        """Search a database session for beliefs about sensor events.

        The optional arguments represent optional filters, with two exceptions:
        - sensor_class makes it possible to create a query on sensor subclasses
        - custom_join_targets makes it possible to add custom filters using other (incl. subclassed) targets

        A word about query speed:
        As data sets can become quite large (and get wrapped into a BeliefsDataFrame), we recommend to filter by sensor and source, as well as a time range, in order to limit processing time.
        You should also consider selecting only the most recent beliefs (for each event, there might have been more than one).
        Also, look into selecting only the most recent events (per source).
        These two latter tips decrease the dataset and thus post-processing time. They use sub-queries, though, so be sure to use the main filtering, as well, like time range.
        Finally, if you only need one most recent value (one result row), there is a fast-track (most_recent_only).

        :param session: the database session to use
        :param sensor: sensor to which the beliefs pertain, or its unique sensor id
        :param sensor_class: optionally pass the sensor (sub)class explicitly (only needed if you pass a sensor id instead of a sensor, and your sensor class is not DBSensor); the class should be mapped to a database table
        :param event_starts_after: only return beliefs about events that start after this datetime (inclusive)
        :param event_ends_after: only return beliefs about events that end after this datetime (exclusive for non-instantaneous events, inclusive for instantaneous events)
                                 note that the first event may transpire partially before this datetime
        :param event_starts_before: only return beliefs about events that start before this datetime (exclusive for non-instantaneous events, inclusive for instantaneous events)
                                    note that the last event may transpire partially after this datetime
        :param event_ends_before: only return beliefs about events that end before this datetime (inclusive)
        :param beliefs_after: only return beliefs formed after this datetime (inclusive)
        :param beliefs_before: only return beliefs formed before this datetime (inclusive)
        :param horizons_at_least: only return beliefs with a belief horizon equal or greater than this timedelta (for example, use timedelta(0) to get ante knowledge time beliefs)
        :param horizons_at_most: only return beliefs with a belief horizon equal or less than this timedelta (for example, use timedelta(0) to get post knowledge time beliefs)
        :param source: only return beliefs formed by the given source or list of sources. This speeds up your query, so if you know the source, let the query know.
        :param most_recent_beliefs_only: only return the most recent beliefs for each event from each source (minimum belief horizon)
        :param most_recent_events_only: only return (post knowledge time) beliefs for the most recent event (maximum event start) for each source
        :param most_recent_only: only looks up one most recent event and then only returns the most recent belief about that event that it finds. This is a considerable fast-track if only one most recent belief is all you need.
        :param place_beliefs_in_sensor_timezone: if True (the default), belief times are converted to the timezone of the sensor
        :param place_events_in_sensor_timezone: if True (the default), event starts are converted to the timezone of the sensor
        :param custom_filter_criteria: additional filters, such as ones that rely on subclasses
        :param custom_join_targets: additional join targets, to accommodate filters that rely on other targets (e.g. subclasses)
        :param use_materialized_view: whether to try searching the materialized view (see the timely_beliefs.beliefs.materialized_views module);
                                      only relevant when selecting the most recent beliefs, and ignored when belief timing filters are set
                                      (the view caches the global minimum belief horizon, so belief timing filters cannot be applied to it)
        :param most_recent_beliefs_mview: optionally pass the materialized view Table explicitly (skips looking it up in the database)
        :param mview_cutoff: only trust the materialized view for events starting before this datetime
                             (typically the time of its last refresh); later events are looked up in the beliefs table instead,
                             so they are not missed even if they were recorded after the last refresh
        :returns: a multi-index DataFrame with all relevant beliefs
        """
        sensor = cls._get_sensors(session, [sensor], sensor_class)[0]
        return cls._search_session_group(
            session=session,
            sensors=[sensor],
            event_starts_after=event_starts_after,
            event_ends_after=event_ends_after,
            event_starts_before=event_starts_before,
            event_ends_before=event_ends_before,
            beliefs_after=beliefs_after,
            beliefs_before=beliefs_before,
            horizons_at_least=horizons_at_least,
            horizons_at_most=horizons_at_most,
            source=source,
            most_recent_beliefs_only=most_recent_beliefs_only,
            most_recent_events_only=most_recent_events_only,
            most_recent_only=most_recent_only,
            place_beliefs_in_sensor_timezone=place_beliefs_in_sensor_timezone,
            place_events_in_sensor_timezone=place_events_in_sensor_timezone,
            custom_filter_criteria=custom_filter_criteria,
            custom_join_targets=custom_join_targets,
            use_materialized_view=use_materialized_view,
            most_recent_beliefs_mview=most_recent_beliefs_mview,
            mview_cutoff=mview_cutoff,
        )[0]

    @classmethod
    def search_session_multi(
        cls,
        session: Session,
        sensors: list[SensorDBMixin | int],
        sensor_class: Type[SensorDBMixin] | None = DBSensor,
        event_starts_after: datetime | None = None,
        event_ends_after: datetime | None = None,
        event_starts_before: datetime | None = None,
        event_ends_before: datetime | None = None,
        beliefs_after: datetime | None = None,
        beliefs_before: datetime | None = None,
        horizons_at_least: timedelta | None = None,
        horizons_at_most: timedelta | None = None,
        source: BeliefSource | list[BeliefSource] | None = None,
        most_recent_beliefs_only: bool = False,
        most_recent_events_only: bool = False,
        most_recent_only: bool = False,
        place_beliefs_in_sensor_timezone: bool = True,
        place_events_in_sensor_timezone: bool = True,
        custom_filter_criteria: list[BinaryExpression] | None = None,
        custom_join_targets: list[JoinTarget] | None = None,
        use_materialized_view: bool = True,
        most_recent_beliefs_mview: Table | None = None,
        mview_cutoff: datetime | None = None,
    ) -> list[BeliefsDataFrame]:
        """Search a database session for beliefs about the events of several sensors.

        This takes the same arguments as search_session, except that it takes a list of sensors (or sensor ids).
        It returns a list with one BeliefsDataFrame for each sensor, in the order of the given sensors,
        and each of these is the same as what search_session returns for that sensor.
        A sensor that is given more than once gets its own copy of the frame each time.

        The beliefs table is queried once for each group of sensors that share the timing properties that the given filters depend on,
        rather than once for each sensor.
        Without event or belief time filters, all sensors are in one group.
        Event filters that depend on the event end (event_ends_after, event_starts_before and event_ends_before) group sensors by event resolution.
        Belief time filters (beliefs_after and beliefs_before) group sensors by knowledge horizon.
        Searching for only the most recent belief (most_recent_only) queries each sensor on its own.

        :param sensors: sensors to which the beliefs pertain, or their unique sensor ids
        :returns: a list of multi-index DataFrames with all relevant beliefs, one for each sensor
        """
        sensors = cls._get_sensors(session, sensors, sensor_class)
        filters = dict(
            event_starts_after=event_starts_after,
            event_ends_after=event_ends_after,
            event_starts_before=event_starts_before,
            event_ends_before=event_ends_before,
            beliefs_after=beliefs_after,
            beliefs_before=beliefs_before,
            horizons_at_least=horizons_at_least,
            horizons_at_most=horizons_at_most,
            source=source,
            most_recent_beliefs_only=most_recent_beliefs_only,
            most_recent_events_only=most_recent_events_only,
            most_recent_only=most_recent_only,
            place_beliefs_in_sensor_timezone=place_beliefs_in_sensor_timezone,
            place_events_in_sensor_timezone=place_events_in_sensor_timezone,
            custom_filter_criteria=custom_filter_criteria,
            custom_join_targets=custom_join_targets,
            use_materialized_view=use_materialized_view,
            most_recent_beliefs_mview=most_recent_beliefs_mview,
            mview_cutoff=mview_cutoff,
        )

        # Sensors can share a query, if the query filters do not depend on how they differ
        uses_event_resolution = any(
            not pd.isnull(value)
            for value in (event_ends_after, event_starts_before, event_ends_before)
        )
        uses_knowledge_horizon = beliefs_after is not None or beliefs_before is not None
        n_sources = (
            0 if source is None else len(source) if isinstance(source, list) else 1
        )
        one_query_per_sensor = most_recent_only or (
            most_recent_beliefs_only and most_recent_events_only and n_sources == 1
        )

        def get_group(sensor: SensorDBMixin):
            if one_query_per_sensor:
                return sensor.id
            group = []
            if uses_event_resolution:
                group.append(sensor.event_resolution)
            if uses_knowledge_horizon:
                group.append(
                    sensor_utils.eval_verified_knowledge_horizon_fnc(
                        sensor.knowledge_horizon_fnc,
                        sensor.knowledge_horizon_par,
                        event_resolution=sensor.event_resolution,
                        get_bounds=True,
                    )
                )
                group.append(
                    sensor.knowledge_horizon_fnc in (ex_ante.__name__, ex_post.__name__)
                )
            if group and isinstance(sensor.event_resolution, NominalDuration):
                group.append(sensor.timezone)  # whose calendar decides on event ends
            return tuple(group)

        groups: dict = {}
        for sensor in {sensor.id: sensor for sensor in sensors}.values():
            groups.setdefault(get_group(sensor), []).append(sensor)

        results = {}
        for group in groups.values():
            for sensor, df in zip(
                group, cls._search_session_group(session, group, **filters)
            ):
                results[sensor.id] = df

        # A sensor that is given more than once gets a copy each time,
        # so that changing one result in place does not change the other.
        returned = set()
        output = []
        for sensor in sensors:
            df = results[sensor.id]
            output.append(df.copy() if sensor.id in returned else df)
            returned.add(sensor.id)
        return output

    @classmethod
    def _get_sensors(
        cls,
        session: Session,
        sensors: list[SensorDBMixin | int],
        sensor_class: Type[SensorDBMixin] | None = DBSensor,
    ) -> list[SensorDBMixin]:
        """Look up the sensors that were given by their id, using one query."""
        sensor_ids = [
            int(sensor) for sensor in sensors if isinstance(sensor, (int, np.integer))
        ]
        if not sensor_ids:
            return list(sensors)

        # Check for proper sensor class
        if not issubclass(sensor_class, SensorDBMixin):
            raise ValueError(
                f"sensor_class {sensor_class} is not a subclass of {SensorDBMixin}"
            )
        found = {
            sensor.id: sensor
            for sensor in session.execute(
                select(sensor_class).filter(sensor_class.id.in_(sensor_ids))
            ).scalars()
        }
        missing = sorted(set(sensor_ids) - set(found))
        if missing:
            raise ValueError(f"No such sensor(s): {missing}")
        return [
            found[int(sensor)] if isinstance(sensor, (int, np.integer)) else sensor
            for sensor in sensors
        ]

    @classmethod
    def _search_session_group(  # noqa: C901
        cls,
        session: Session,
        sensors: list[SensorDBMixin],
        event_starts_after: datetime | None = None,
        event_ends_after: datetime | None = None,
        event_starts_before: datetime | None = None,
        event_ends_before: datetime | None = None,
        beliefs_after: datetime | None = None,
        beliefs_before: datetime | None = None,
        horizons_at_least: timedelta | None = None,
        horizons_at_most: timedelta | None = None,
        source: BeliefSource | list[BeliefSource] | None = None,
        most_recent_beliefs_only: bool = False,
        most_recent_events_only: bool = False,
        most_recent_only: bool = False,
        place_beliefs_in_sensor_timezone: bool = True,
        place_events_in_sensor_timezone: bool = True,
        custom_filter_criteria: list[BinaryExpression] | None = None,
        custom_join_targets: list[JoinTarget] | None = None,
        use_materialized_view: bool = True,
        most_recent_beliefs_mview: Table | None = None,
        mview_cutoff: datetime | None = None,
    ) -> list[BeliefsDataFrame]:
        """Search a database session for beliefs about the events of a group of sensors, using one query.

        See search_session for the arguments.
        The sensors should share the timing properties that the filters depend on (search_session_multi takes care of that),
        because the first sensor stands in for all of them.
        The result has one BeliefsDataFrame for each sensor, in the order of the given sensors.
        """
        source_class = cls.source.property.mapper.class_

        # Check for timezone-aware datetime input, and convert it to UTC,
        # so that shifting a bound by a timedelta below is absolute arithmetic
        if not pd.isnull(event_starts_after):
            event_starts_after = tb_utils.parse_datetime_bound(
                event_starts_after, "event_starts_after"
            )
        if not pd.isnull(event_ends_after):
            event_ends_after = tb_utils.parse_datetime_bound(
                event_ends_after, "event_ends_after"
            )
        if not pd.isnull(event_starts_before):
            event_starts_before = tb_utils.parse_datetime_bound(
                event_starts_before, "event_starts_before"
            )
        if not pd.isnull(event_ends_before):
            event_ends_before = tb_utils.parse_datetime_bound(
                event_ends_before, "event_ends_before"
            )
        if not pd.isnull(beliefs_after):
            beliefs_after = tb_utils.parse_datetime_bound(
                beliefs_after, "belief_not_before"
            )
        if not pd.isnull(beliefs_before):
            beliefs_before = tb_utils.parse_datetime_bound(
                beliefs_before, "belief_before"
            )

        # The first sensor stands in for all sensors when it comes to their timing properties
        sensor = sensors[0]
        sensor_ids = [s.id for s in sensors]
        several_sensors = len(sensors) > 1

        def sensor_id_filter(sensor_id_col):
            if several_sensors:
                return sensor_id_col.in_(sensor_ids)
            return sensor_id_col == sensor_ids[0]

        # Several sensors share a query, so rows need to tell which sensor they belong to
        sensor_id_cols = [cls.sensor_id] if several_sensors else []

        # Parse source parameter
        sources: list = []
        if source is not None:
            sources = [source] if not isinstance(source, list) else source
            # Fast-track empty list of sources
            if sources == []:
                return [BeliefsDataFrame(sensor=s, beliefs=[]) for s in sensors]

        # Get bounds on the knowledge horizon (so we can already roughly filter by belief time)
        (
            knowledge_horizon_min,
            knowledge_horizon_max,
        ) = sensor_utils.eval_verified_knowledge_horizon_fnc(
            sensor.knowledge_horizon_fnc,
            sensor.knowledge_horizon_par,
            event_resolution=sensor.event_resolution,
            get_bounds=True,
        )

        # Events with calendar units differ in duration, so we first filter by bounds on their event end (so Postgres can use its indexes),
        # and then have Postgres step through the calendar to filter by their actual event end
        is_nominal = isinstance(sensor.event_resolution, NominalDuration)
        min_resolution, max_resolution = (
            sensor.event_resolution.bounds()
            if is_nominal
            else (sensor.event_resolution, sensor.event_resolution)
        )

        def get_event_end(event_start_col):
            return calendar_end(
                event_start_col, sensor.event_resolution, sensor.timezone
            )

        def apply_event_timing_filters(q, event_start_col=None):
            """Apply filters that concern the event time.

            By default, filters are applied to the beliefs table's event_start column.
            Pass event_start_col to apply the same (event_start-only) bounds to another
            selectable that has an event_start column of its own, such as the
            materialized view backing most_recent_beliefs_only queries. This lets those
            bounds be pushed down into the materialized view subquery, so Postgres can
            use its indexes instead of scanning (and hash-joining) the entire view.
            """
            if event_start_col is None:
                event_start_col = cls.event_start
            if not pd.isnull(event_starts_after):
                q = q.filter(event_start_col >= event_starts_after)
            if not pd.isnull(event_ends_after):
                if sensor.event_resolution == timedelta(0):
                    # inclusive
                    q = q.filter(event_start_col >= event_ends_after)
                else:
                    # exclusive
                    q = q.filter(event_start_col > event_ends_after - max_resolution)
                    if is_nominal:
                        q = q.filter(get_event_end(event_start_col) > event_ends_after)
            if not pd.isnull(event_starts_before):
                if sensor.event_resolution == timedelta(0):
                    # inclusive
                    q = q.filter(event_start_col <= event_starts_before)
                else:
                    # exclusive
                    q = q.filter(event_start_col < event_starts_before)
            if not pd.isnull(event_ends_before):
                q = q.filter(event_start_col <= event_ends_before - min_resolution)
                if is_nominal:
                    q = q.filter(get_event_end(event_start_col) <= event_ends_before)

            return q

        def apply_belief_timing_filters(q):
            """Apply filters that concern the belief timing.

            This includes any custom filter criteria and join targets.
            """

            # Apply rough belief time filter
            if not pd.isnull(
                beliefs_after
            ) and belief_utils.extreme_timedeltas_not_equal(
                knowledge_horizon_min, timedelta.min
            ):
                q = q.filter(
                    cls.event_start - cls.belief_horizon
                    >= beliefs_after + knowledge_horizon_min
                )
            if not pd.isnull(
                beliefs_before
            ) and belief_utils.extreme_timedeltas_not_equal(
                knowledge_horizon_max, timedelta.max
            ):
                q = q.filter(
                    cls.event_start - cls.belief_horizon
                    <= beliefs_before + knowledge_horizon_max
                )
            if is_nominal and sensor.knowledge_horizon_fnc == ex_post.__name__:
                # Apply exact belief time filter
                ex_post_horizon = sensor_utils.eval_verified_knowledge_horizon_fnc(
                    sensor.knowledge_horizon_fnc,
                    sensor.knowledge_horizon_par,
                    event_resolution=timedelta(0),
                )
                event_end = get_event_end(cls.event_start)
                if not pd.isnull(beliefs_after):
                    q = q.filter(
                        event_end - cls.belief_horizon
                        >= beliefs_after + ex_post_horizon
                    )
                if not pd.isnull(beliefs_before):
                    q = q.filter(
                        event_end - cls.belief_horizon
                        <= beliefs_before + ex_post_horizon
                    )

            # Apply belief horizon filter
            if not pd.isnull(horizons_at_least):
                q = q.filter(cls.belief_horizon >= horizons_at_least)
            if not pd.isnull(horizons_at_most):
                q = q.filter(cls.belief_horizon <= horizons_at_most)

            # Apply custom filter criteria and join targets
            if custom_filter_criteria is not None:
                q = q.filter(*custom_filter_criteria)
            if custom_join_targets is not None:
                for target in custom_join_targets:
                    q = q.join(target)

            return q

        # Main query
        # Select timing columns as epoch microseconds, so the driver returns integers
        # rather than datetime/timedelta objects - materializing Python objects
        # for each row dominates the fetch time of large results otherwise.
        # date_part is used rather than extract, because it returns float8 on all
        # PostgreSQL versions, whereas extract returns numeric since v14, which is
        # about 40% slower to compute (the cast keeps both out of Python as ints).
        # The float8 route is exact for the microsecond-precision values PostgreSQL
        # stores, as long as the epoch stays within 2**53 microseconds of 1970
        # (i.e. between the years 1685 and 2255, and for horizons under 285 years):
        # the double rounds to within a quarter microsecond, and the cast to bigint
        # rounds (rather than truncates) that back to the exact microsecond.
        q = select(
            cast(
                func.date_part("epoch", cls.event_start) * 1_000_000, BigInteger
            ).label("event_start"),
            cast(
                func.date_part("epoch", cls.belief_horizon) * 1_000_000, BigInteger
            ).label("belief_horizon"),
            cls.source_id,
            cls.cumulative_probability,
            cls.event_value,
            *sensor_id_cols,
        ).filter(sensor_id_filter(cls.sensor_id))

        q = apply_event_timing_filters(q)
        q = apply_belief_timing_filters(q)

        # Apply source filter
        if len(sources) > 0:
            q = q.join(source_class).filter(cls.source_id.in_([s.id for s in sources]))

        # Switch to fast-track if user wants both most recent events & beliefs and one source is requested.
        # In this case, we know only one row will be returned. (If only one source exists in the to-be-returned dataset,
        #  we'd get one row without filtering for source, but we cannot know if that happens before we query.)
        if (most_recent_beliefs_only and most_recent_events_only) and len(sources) == 1:
            most_recent_only = True
            most_recent_events_only = False
            most_recent_beliefs_only = False
        # Otherwise, we should not allow to mix the two most-recent-X approaches, for clarity
        elif (most_recent_beliefs_only or most_recent_events_only) and (
            most_recent_only
        ):
            raise ValueError(
                "most_recent_events|beliefs_only can not be used with most_recent_only."
            )
        if most_recent_only and several_sensors:
            raise ValueError("most_recent_only can only be used with one sensor.")

        # Apply most recent beliefs filter as subquery
        rank_most_recent_beliefs = False
        most_recent_beliefs_only_incompatible_criteria = (
            beliefs_before is not None or beliefs_after is not None
        ) and sensor.knowledge_horizon_fnc not in (ex_ante.__name__, ex_post.__name__)
        if (
            most_recent_beliefs_only
            and not most_recent_beliefs_only_incompatible_criteria
        ):

            def most_recent_beliefs_subquery():
                """Select the minimum belief horizon per event per source, from the beliefs table."""
                subq = select(
                    cls.event_start,
                    cls.source_id,
                    func.min(cls.belief_horizon).label("most_recent_belief_horizon"),
                    *sensor_id_cols,
                )
                # Apply event and belief timing filters to the subquery, too,
                # before taking the minimum horizon (the former is crucial for speed)
                subq = apply_event_timing_filters(subq)
                subq = apply_belief_timing_filters(subq)
                return subq.filter(sensor_id_filter(cls.sensor_id)).group_by(
                    cls.event_start, cls.source_id, *sensor_id_cols
                )

            # The materialized view caches the global minimum belief horizon,
            # so it cannot be used when belief timing filters (rough belief-time
            # bounds or horizon bounds) are set, since the fallback subquery
            # applies those filters BEFORE taking MIN(belief_horizon), whereas
            # the mview only has the unfiltered global minimum cached. Likewise,
            # it cannot be used for custom filter criteria whose truth value can
            # vary within a (event_start, source_id) group of the beliefs table
            # (e.g. a criterion on event_value or belief_horizon), for the same
            # reason: the fallback subquery applies custom_filter_criteria before
            # the MIN, so the mview join (which applies them after) could
            # silently drop an event whose globally-most-recent belief happens
            # to fail the criterion, even though an earlier belief for that event
            # would have passed it.
            mview = None
            custom_criteria_ok = (
                custom_filter_criteria is None
                or len(custom_filter_criteria) == 0
                or _custom_criteria_are_group_constant(
                    custom_filter_criteria, cls.__table__
                )
            )
            if (
                use_materialized_view
                and pd.isnull(horizons_at_least)
                and pd.isnull(horizons_at_most)
                and pd.isnull(beliefs_after)
                and pd.isnull(beliefs_before)
                and custom_criteria_ok
            ):
                mview = (
                    most_recent_beliefs_mview
                    if most_recent_beliefs_mview is not None
                    else get_most_recent_beliefs_mview(session)
                )
            elif (
                use_materialized_view
                and pd.isnull(horizons_at_least)
                and pd.isnull(horizons_at_most)
                and pd.isnull(beliefs_after)
                and pd.isnull(beliefs_before)
                and not custom_criteria_ok
            ):
                logger.debug(
                    "Bypassing the materialized view for most_recent_beliefs_only, "
                    "because the given custom filter criteria could not be verified "
                    "as constant within a (event_start, source_id) group of the "
                    "beliefs table."
                )
            if mview is not None:
                mview_select = select(
                    mview.c.event_start,
                    mview.c.source_id,
                    mview.c.most_recent_belief_horizon,
                    *([mview.c.sensor_id] if several_sensors else []),
                ).filter(sensor_id_filter(mview.c.sensor_id))
                # Push the same event_start bounds down into the mview select, so
                # Postgres can use the mview's indexes instead of scanning (and
                # hash-joining) the entire view.
                mview_select = apply_event_timing_filters(
                    mview_select, mview.c.event_start
                )
                if mview_cutoff is not None:
                    # Only trust the view for events starting before the cutoff;
                    # look up later events in the beliefs table instead, so events
                    # recorded after the view's last refresh are not missed.
                    subq = union_all(
                        mview_select.filter(mview.c.event_start < mview_cutoff),
                        most_recent_beliefs_subquery().filter(
                            cls.event_start >= mview_cutoff
                        ),
                    ).subquery()
                else:
                    subq = mview_select.subquery()
            else:
                subq = None
            if subq is not None:
                q = q.join(
                    subq,
                    and_(
                        cls.event_start == subq.c.event_start,
                        cls.source_id == subq.c.source_id,
                        cls.belief_horizon == subq.c.most_recent_belief_horizon,
                        *(
                            [cls.sensor_id == subq.c.sensor_id]
                            if several_sensors
                            else []
                        ),
                    ),
                )
            else:
                # Without a materialized view, rank the beliefs in a single pass (see below),
                # rather than joining the beliefs table to its own GROUP BY:
                # when Postgres underestimates the number of beliefs in the window,
                # it runs that GROUP BY once per belief, taking quadratic time.
                rank_most_recent_beliefs = True

        # Apply most recent events filter as subquery
        if most_recent_events_only:

            subq_most_recent_events = select(
                cls.source_id,
                func.max(cls.event_start).label("most_recent_event_start"),
                *sensor_id_cols,
            )
            subq_most_recent_events = apply_event_timing_filters(
                subq_most_recent_events
            )
            subq_most_recent_events = apply_belief_timing_filters(
                subq_most_recent_events
            )
            subq_most_recent_events = (
                subq_most_recent_events.filter(sensor_id_filter(cls.sensor_id))
                .group_by(cls.source_id, *sensor_id_cols)
                .subquery()
            )
            q = q.join(
                subq_most_recent_events,
                and_(
                    cls.source_id == subq_most_recent_events.c.source_id,
                    cls.event_start
                    == subq_most_recent_events.c.most_recent_event_start,
                    *(
                        [cls.sensor_id == subq_most_recent_events.c.sensor_id]
                        if several_sensors
                        else []
                    ),
                ),
            )

        # Apply fast-track most-recent-only approach
        # Note that currently, this only works for a deterministic belief. A probabilistic belief would have multiple rows
        # (sharing the same event start and belief horizon).
        if most_recent_only:
            q = q.order_by(cls.event_start.desc(), cls.belief_horizon.asc()).limit(1)

        # Keep the beliefs with the minimum horizon per event per source.
        # rank() rather than row_number() or DISTINCT ON,
        # so that all rows tied at the minimum horizon survive (e.g. the quantiles of a probabilistic belief).
        # This goes last, so the ranking sees exactly the rows the query selects.
        if rank_most_recent_beliefs:
            ranked = q.add_columns(
                func.rank()
                .over(
                    partition_by=(cls.event_start, cls.source_id, *sensor_id_cols),
                    order_by=cls.belief_horizon,
                )
                .label("horizon_rank")
            ).subquery()
            q = select(
                ranked.c.event_start,
                ranked.c.belief_horizon,
                ranked.c.source_id,
                ranked.c.cumulative_probability,
                ranked.c.event_value,
                *([ranked.c.sensor_id] if several_sensors else []),
            ).filter(ranked.c.horizon_rank == 1)

        # Useful debugging code, let's keep it here
        # from sqlalchemy.dialects import postgresql
        # print("\nQuery for beliefs:\n")
        # print(q.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
        # print("\n\n")

        # Build our DataFrame of beliefs
        # Execute on the Core connection to skip needless ORM row processing;
        # flush first to retain the visibility of pending beliefs that
        # the ORM's autoflush would otherwise have taken care of
        if session.autoflush:
            session.flush()
        # Fetch plain tuples from the driver's cursor: every column is a number (see above),
        # so SQLAlchemy's Row objects would only add a Python object per row
        result = session.connection().execute(q)
        try:
            rows = result.cursor.fetchall()
        finally:
            result.close()
        if not rows:
            return [BeliefsDataFrame(sensor=s) for s in sensors]

        # Read each column straight into a typed array, rather than transposing the
        # rows first, which would hold a second copy of the whole result in memory
        def column(i: int, dtype) -> np.ndarray:
            return np.fromiter(
                map(operator.itemgetter(i), rows), dtype=dtype, count=len(rows)
            )

        df = pd.DataFrame(
            {
                "event_start": pd.to_datetime(column(0, np.int64), unit="us", utc=True),
                "source_id": column(2, np.int64),
                "cumulative_probability": column(3, float),
                "event_value": column(4, float),
            }
        )
        belief_horizons = pd.to_timedelta(column(1, np.int64), unit="us")

        # Fill in sources
        if source is None:
            source_ids = df["source_id"].unique().tolist()
            sources = session.scalars(
                select(source_class).filter(source_class.id.in_(source_ids))
            ).all()
        # Fill in each source once, rather than once per row:
        # factorizing the integer source ids is cheap, whereas hashing a source object is not,
        # and BeliefsDataFrame only needs to handle the categories of a categorical column
        source_map = {source.id: source for source in sources}
        codes, unique_source_ids = pd.factorize(df.pop("source_id"))
        categories = [source_map[source_id] for source_id in unique_source_ids]
        # Put the categories in source order, so the source level of the index is sorted, too,
        # and pandas can sort and check the index by its codes rather than comparing sources row by row
        df["source"] = pd.Categorical.from_codes(
            codes, categories=categories
        ).reorder_categories(sorted(categories))

        def finish(sensor, df, belief_horizons) -> BeliefsDataFrame:
            """Turn the rows of one sensor into its BeliefsDataFrame."""

            # Compute belief times directly (cf. the belief_times property),
            # so the BeliefsDataFrame is constructed with its final index right away,
            # rather than building a belief_horizon index first and replacing it afterwards
            event_starts = pd.DatetimeIndex(df["event_start"])
            knowledge_times = sensor.knowledge_time(
                event_starts, sensor.event_resolution
            )
            df["belief_time"] = knowledge_times - belief_horizons

            # Build our BeliefsDataFrame
            df = BeliefsDataFrame(df, sensor=sensor).sort_index()

            # Actually filter by belief time
            if beliefs_after is not None:
                df = df[df.index.get_level_values("belief_time") >= beliefs_after]
            if beliefs_before is not None:
                df = df[df.index.get_level_values("belief_time") <= beliefs_before]

            # Select most recent beliefs using postprocessing in case of incompatible search criteria
            if (
                most_recent_beliefs_only
                and most_recent_beliefs_only_incompatible_criteria
            ):
                df = belief_utils.select_most_recent_belief(df)

            # Convert timezone of beliefs and events to sensor timezone
            if place_beliefs_in_sensor_timezone:
                df = df.convert_timezone_of_belief_timing_index(sensor.timezone)
            if place_events_in_sensor_timezone:
                df = df.convert_timezone_of_event_timing_index(sensor.timezone)

            return df

        if not several_sensors:
            return [finish(sensor, df, belief_horizons)]

        # Split the rows by sensor, in one pass over the rows
        # (comparing all rows with each sensor would cost O(rows x sensors))
        row_sensor_ids = column(5, np.int64)
        positions = (
            pd.Series(row_sensor_ids).groupby(row_sensor_ids, sort=False).indices
        )
        results = []
        for s in sensors:
            i = positions.get(s.id)
            if i is None:
                results.append(BeliefsDataFrame(sensor=s))
                continue
            results.append(
                finish(s, df.take(i).reset_index(drop=True), belief_horizons[i])
            )
        return results


class DBTimedBelief(Base, TimedBeliefDBMixin):
    """Database representation of TimedBelief.
    We get fields from the Mixin and configure sensor and source relationships.
    We are not sure why the relationships cannot live in the Mixin as declared attributes,
    but they have to be here (thus other custom implementations need to include them, as well).
    """

    __tablename__ = "timed_beliefs"

    sensor = relationship(
        "DBSensor",
        backref=backref(
            "beliefs", lazy=True, cascade="all, delete-orphan", passive_deletes=True
        ),
    )
    source = relationship(
        "DBBeliefSource",
        backref=backref(
            "beliefs", lazy=True, cascade="all, delete-orphan", passive_deletes=True
        ),
    )

    def __init__(
        self,
        sensor: DBSensor,
        source: DBBeliefSource,
        event_value: float | None = None,
        cumulative_probability: float | None = None,
        cp: float | None = None,
        sigma: float | None = None,
        event_start: DatetimeLike | None = None,
        event_time: DatetimeLike | None = None,
        belief_horizon: TimedeltaLike | None = None,
        belief_time: DatetimeLike | None = None,
    ):
        TimedBeliefDBMixin.__init__(
            self,
            sensor=sensor,
            source=source,
            event_value=event_value,
            cumulative_probability=cumulative_probability,
            cp=cp,
            sigma=sigma,
            event_start=event_start,
            event_time=event_time,
            belief_horizon=belief_horizon,
            belief_time=belief_time,
        )
        Base.__init__(self)


def _metadata_carried_by(other: NDFrame, metadata: list[str]) -> list[str]:
    """Select the metadata names that other carries, so __finalize__ does not overwrite metadata with None.

    Like pandas' own __finalize__, we only inherit metadata that the other object declares.
    Since pandas 3, binary operations also finalize their result with the other operand,
    which may be a plain pandas object, for example one wrapping a constant.
    """
    return [name for name in metadata if name in getattr(other, "_metadata", [])]


class BeliefsSeries(pd.Series):
    """Just for slicing, to keep around the metadata."""

    _metadata = METADATA

    # Pre-Pandas 2.0, call __finalize__() after construction to inherit metadata.
    if version.parse(pd.__version__) < version.parse("2.0.0"):

        @property
        def _constructor(self):
            def f(*args, **kwargs):
                return BeliefsSeries(*args, **kwargs).__finalize__(
                    self, method="inherit"
                )

            return f

    else:

        @property
        def _constructor(self):
            return partial(BeliefsSeries)

        if version.parse(pd.__version__) >= version.parse("2.0.0"):

            def _constructor_from_mgr(self, mgr, axes):
                s = BeliefsSeries._from_mgr(mgr, axes)
                for name in self._metadata:
                    object.__setattr__(s, name, getattr(self, name, None))
                return s

            def _constructor_expanddim_from_mgr(self, mgr, axes):
                df = BeliefsDataFrame._from_mgr(mgr, axes)
                for name in self._metadata:
                    object.__setattr__(df, name, getattr(self, name, None))
                return df

    @property
    def _constructor_expanddim(self):
        def f(*args, **kwargs):
            """Call __finalize__() after construction to inherit metadata."""
            # adapted from https://github.com/pandas-dev/pandas/issues/19850#issuecomment-367934440
            return BeliefsDataFrame(*args, **kwargs).__finalize__(
                self, method="inherit"
            )

        # workaround from https://github.com/pandas-dev/pandas/issues/32860#issuecomment-697993089
        f._get_axis_number = super(BeliefsSeries, self)._get_axis_number

        return f

    def __finalize__(self, other, method=None, **kwargs):
        """Propagate metadata from other to self."""
        if not isinstance(other, NDFrame):
            return self
        for name in _metadata_carried_by(other, self._metadata):
            object.__setattr__(self, name, getattr(other, name, None))
        if hasattr(other, "name"):
            object.__setattr__(self, "name", getattr(other, "name"))
        return self

    def __init__(self, *args, **kwargs):
        sensor: Sensor | None = kwargs.pop("sensor", None)
        event_resolution: TimedeltaLike | None = kwargs.pop("event_resolution", None)
        super().__init__(*args, **kwargs)
        if len(args) > 0 and isinstance(args[0], (BeliefsSeries, BeliefsDataFrame)):
            if sensor is None:
                sensor = getattr(args[0], "sensor", None)
            if event_resolution is None:
                event_resolution = getattr(args[0], "event_resolution", None)
        assign_sensor_and_event_resolution(self, sensor, event_resolution)
        return

    def __repr__(self):
        """Add the sensor and event resolution to the string representation of the BeliefsSeries."""
        return super().__repr__() + "\n" + meta_repr(self)

    @property
    def event_frequency(self) -> timedelta | None:
        """Duration between observations of events.

        :returns: a timedelta for regularly spaced observations
                  None for irregularly spaced observations
        """
        if len(self) < 2:
            return self.event_resolution
        elif len(self) == 2:
            # Pandas cannot infer an event frequency, but we can (try)
            return abs(self.event_starts[-1] - self.event_starts[0])
        try:
            return pd.Timedelta(pd.infer_freq(self.index.unique("event_start")))
        except ValueError as exc:
            if str(exc) == "unit abbreviation w/o a number":
                return pd.Timedelta(
                    f"1{pd.infer_freq(self.index.unique('event_start'))}"
                )


class BeliefsDataFrame(pd.DataFrame):
    """Beliefs about a sensor.
    A BeliefsDataFrame object is a pandas.DataFrame with the following specific data columns and MultiIndex levels:

    columns: ["event_value"]
    index levels: ["event_start", "belief_time", "source", "cumulative_probability"]

    To initialize, pass sensor=Sensor("sensor_name"), together with data through one of these methods:
        Method 1:   pass a list of TimedBelief objects.
        Method 2:   pass a pandas DataFrame with columns ["event_start", "belief_time", "source", "event_value"]
                    - Optional column: "cumulative_probability" (the default is 0.5)
                    - Alternatively, use keyword arguments to replace columns containing unique values for each belief
        Method 3:   pass a pandas Series with DatetimeIndex and keyword arguments for "belief_time" or "belief_horizon", and "source"
                    - Alternatively, use the "event_start" keyword argument to ignore the index

    In addition to the standard DataFrame constructor arguments,
    BeliefsDataFrame also accepts the following keyword arguments:

    :param beliefs: a list of TimedBelief objects used to initialize the BeliefsDataFrame
    :param sensor: the Sensor object that each belief pertains to
    :param source: the source of each belief in the input DataFrame (a BeliefSource, str or int)
    :param event_start: the start of the event that each belief pertains to (a datetime)
    :param belief_time: the time at which each belief was formed (a datetime) - use this as alternative to belief_horizon
    :param belief_horizon: how long before (the event could be known) each belief was formed (a timedelta) - use this as alternative to belief_time
    :param cumulative_probability: a float in the range [0, 1] describing the cumulative probability of each belief - use this e.g. to initialize a BeliefsDataFrame containing only the values at 95% cumulative probability
    """

    _metadata = METADATA

    @property
    def _constructor(self):
        def f(*args, **kwargs):
            """Call __finalize__() after construction to inherit metadata."""
            return BeliefsDataFrame(*args, **kwargs).__finalize__(
                self, method="inherit"
            )

        return f

    if version.parse(pd.__version__) >= version.parse("2.0.0"):

        def _constructor_from_mgr(self, mgr, axes):
            df = BeliefsDataFrame._from_mgr(mgr, axes)
            for name in self._metadata:
                object.__setattr__(df, name, getattr(self, name, None))
            return df

        def _constructor_sliced_from_mgr(self, mgr, axes):
            s = BeliefsSeries._from_mgr(mgr, axes)
            for name in self._metadata:
                object.__setattr__(s, name, getattr(self, name, None))
            return s

    @property
    def _constructor_sliced(self):
        def f(*args, **kwargs):
            """Call __finalize__() after construction to inherit metadata."""
            # adapted from https://github.com/pandas-dev/pandas/issues/19850#issuecomment-367934440
            return BeliefsSeries(*args, **kwargs).__finalize__(self, method="inherit")

        return f

    def __finalize__(self, other, method=None, **kwargs):
        """Propagate metadata from other to self."""
        # merge operation: using metadata of the left object

        # Check if sources have unique names
        if hasattr(other, "objs"):
            sources = []
            for df in other.objs:
                if "source" in df.index:
                    sources.extend(
                        df.index.get_level_values(level="source")
                        .unique()
                        .to_numpy(dtype="object")
                    )
            sources = set(sources)
            source_names = set(source.name for source in sources)
            if len(source_names) != len(sources):
                raise ValueError(
                    "Source names must be unique. Cannot initialise BeliefsDataFrame given the following unique sources:\n%s"
                    % sources
                )

        if method == "merge":
            for name in self._metadata:
                object.__setattr__(self, name, getattr(other.left, name, None))
        # concat operation: using metadata of the first object
        elif method == "concat":
            for name in self._metadata:
                object.__setattr__(self, name, getattr(other.objs[0], name, None))
        elif isinstance(other, NDFrame):
            for name in _metadata_carried_by(other, self._metadata):
                object.__setattr__(self, name, getattr(other, name, None))
        return self

    def __setattr__(self, name, value):
        """Clear the cache of sliced columns when metadata changes, so slicing afterwards does not return stale metadata.

        Pandas caches each BeliefsSeries it slices from a DataFrame column,
        and a cached BeliefsSeries keeps the metadata it was sliced with.
        """
        if name in self._metadata and "_item_cache" in self.__dict__:
            self._clear_item_cache()
        super().__setattr__(name, value)

    def _update_inplace(self, result, *args, **kwargs) -> None:
        """Clear our cached properties, such as probabilistic_depth_per_belief, after an inplace operation.

        Pandas 2 cleared them itself, but pandas 3 no longer does.
        """
        super()._update_inplace(result, *args, **kwargs)
        self.__dict__.get("_cache", {}).clear()

    def __init__(  # noqa: C901 todo: refactor, e.g. by detecting initialization method
        self, *args, **kwargs
    ):
        """Initialise a multi-index DataFrame with beliefs about a unique sensor."""

        # Initialized with a BeliefsSeries or BeliefsDataFrame
        if len(args) > 0 and isinstance(args[0], (BeliefsSeries, BeliefsDataFrame)):
            super().__init__(*args, **kwargs)
            assign_sensor_and_event_resolution(
                self, args[0].sensor, args[0].event_resolution
            )
            return

        # Obtain parameters that are specific to our DataFrame subclass
        sensor: Sensor = kwargs.pop("sensor", None)
        event_resolution: TimedeltaLike = kwargs.pop("event_resolution", None)
        source: BeliefSource | str | int = kwargs.pop("source", None)
        source: BeliefSource = source_utils.ensure_source_exists(
            source, allow_none=True
        )
        event_start: DatetimeLike = kwargs.pop("event_start", None)
        belief_time: DatetimeLike = kwargs.pop("belief_time", None)
        belief_horizon: datetime = kwargs.pop("belief_horizon", None)
        cumulative_probability: float = kwargs.pop("cumulative_probability", None)
        beliefs: list[TimedBelief] = kwargs.pop("beliefs", None)
        if beliefs is None:  # check if args contains a list of beliefs
            for i, arg in enumerate(args):
                if isinstance(arg, list):
                    if all(isinstance(b, TimedBelief) for b in arg):
                        args = list(args)
                        beliefs = args.pop(
                            i
                        )  # arg contains beliefs, and we simultaneously remove it from args
                        args = tuple(args)
                        break

        # Define our columns and indices
        columns = ["event_value"]
        indices = ["event_start", "belief_time", "source", "cumulative_probability"]
        default_types = {
            "event_value": float,
            "event_start": datetime,
            "event_end": datetime,
            "belief_time": datetime,
            "belief_horizon": timedelta,
            "source": BeliefSource,
            "cumulative_probability": float,
        }

        # Pick an initialization method
        if beliefs:
            # Method 1

            # Call the pandas DataFrame constructor with the right input
            kwargs["columns"] = columns

            # Check for different sensors
            unique_sensors = set(belief.sensor for belief in beliefs)
            if len(unique_sensors) != 1:
                raise ValueError("BeliefsDataFrame cannot describe multiple sensors.")
            sensor = list(unique_sensors)[0]

            # Check for different sources with the same name
            unique_sources = set(str(belief.source) for belief in beliefs)
            unique_source_string_representations = set(
                str(source) for source in unique_sources
            )
            if len(unique_source_string_representations) != len(unique_sources):
                raise ValueError(
                    "String representations of sources must be unique. Cannot initialise BeliefsDataFrame given the following unique sources:\n%s"
                    % unique_sources
                )

            # Construct data and index from beliefs before calling super class
            # Sort times in UTC, because Python compares two datetimes with the same ZoneInfo by their wall-clock time,
            # which doesn't tell apart the hour that the clock repeats
            beliefs = sorted(
                set(beliefs),
                key=lambda b: (
                    b.event_start.astimezone(timezone.utc),
                    b.belief_time.astimezone(timezone.utc),
                    b.source,
                    b.cumulative_probability,
                ),
            )
            kwargs["data"] = [[getattr(i, j) for j in columns] for i in beliefs]
            kwargs["index"] = pd.MultiIndex.from_tuples(
                [[getattr(i, j) for j in indices] for i in beliefs], names=indices
            )
            super().__init__(*args, **kwargs)

        else:
            # Method 2 and 3

            # Interpret initialisation with a pandas Series (preprocessing step of method 3)
            if len(args) > 0 and isinstance(args[0], pd.Series):
                args = list(args)
                args[0] = args[0].copy()  # avoid inplace operations
                args[0] = args[0].to_frame(name="event_value")
                if isinstance(args[0].index, pd.DatetimeIndex) and event_start is None:
                    args[0].index.name = "event_start"
                    args[0] = args[0].reset_index()
                args = tuple(args)
            elif len(args) > 0 and isinstance(args[0], pd.DataFrame):
                # Avoid inplace operations on the input DataFrame
                args = list(args)
                args[0] = args[0].copy()  # avoid inplace operations
                args = tuple(args)

            super().__init__(*args, **kwargs)

            if len(args) == 0 or (self.empty and is_pandas_structure(args[0])):
                set_columns_and_indices_for_empty_frame(
                    self, columns, indices, default_types
                )
            elif is_pandas_structure(args[0]) and not is_tb_structure(args[0]):
                # Set (possibly overwrite) each index level to a unique value if set explicitly
                if source is not None:
                    self["source"] = source_utils.ensure_source_exists(source)
                elif "source" not in self:
                    raise KeyError("DataFrame should contain column named 'source'.")
                if event_start is not None:
                    self["event_start"] = tb_utils.parse_datetime_like(
                        event_start, "event_start"
                    )
                elif "event_start" not in self and "event_end" not in self:
                    raise KeyError(
                        "DataFrame should contain column named 'event_start' or 'event_end'."
                    )
                else:
                    self["event_start"] = tb_utils.parse_datetime_like(
                        self["event_start"], "event_start"
                    )
                if belief_time is not None:
                    self["belief_time"] = tb_utils.parse_datetime_like(
                        belief_time, "belief_time"
                    )
                elif belief_horizon is not None:
                    self["belief_horizon"] = belief_horizon
                elif "belief_time" not in self and "belief_horizon" not in self:
                    raise KeyError(
                        "DataFrame should contain column named 'belief_time' or 'belief_horizon'."
                    )
                elif "belief_time" in self:
                    self["belief_time"] = tb_utils.parse_datetime_like(
                        self["belief_time"], "belief_time"
                    )
                elif not pd.api.types.is_timedelta64_dtype(
                    self["belief_horizon"]
                ) and self["belief_horizon"].dtype not in (timedelta, pd.Timedelta):
                    raise TypeError(
                        "belief_horizon should be of type datetime.timedelta or pandas.Timedelta."
                    )
                if cumulative_probability is not None:
                    self["cumulative_probability"] = cumulative_probability
                elif "cumulative_probability" not in self:
                    self["cumulative_probability"] = 0.5
                if "event_value" not in self:
                    raise KeyError(
                        "DataFrame should contain column named 'event_value'."
                    )

                # Check for correct types and convert if possible
                for col in ("event_start", "belief_time"):
                    if col in self and not pd.api.types.is_datetime64_any_dtype(
                        self[col]
                    ):
                        self[col] = pd.to_datetime(self[col])
                self["source"] = source_utils.ensure_sources_exists(self["source"])

                # Set index levels and metadata
                if "belief_horizon" in self and "belief_time" not in self:
                    indices = [
                        "belief_horizon" if index == "belief_time" else index
                        for index in indices
                    ]
                if "event_end" in self and "event_start" not in self:
                    indices = [
                        "event_end" if index == "event_start" else index
                        for index in indices
                    ]
                # An __init__ cannot replace self, so move the columns into the index ourselves,
                # since pandas deprecates set_index(inplace=True) (PDEP-8)
                tb_utils.move_columns_into_index(self, indices)
                source_level = self.index.levels[self.index.names.index("source")]
                if isinstance(source_level, pd.CategoricalIndex):
                    # Keep the source level an object Index,
                    # as if the frame had been built from a column of source objects
                    self.index = self.index.set_levels(
                        source_level.astype(object), level="source"
                    )

        assign_sensor_and_event_resolution(
            self, sensor, tb_utils.parse_resolution(event_resolution)
        )

    def append_from_time_series(
        self,
        event_value_series: pd.Series,
        source: BeliefSource,
        belief_horizon: timedelta | pd.Series,
        cumulative_probability: float = 0.5,
    ) -> "BeliefsDataFrame":
        """Append beliefs from time series entries into this BeliefsDataFrame. Sensor is assumed to be the same.
        Returns a new BeliefsDataFrame object."""
        beliefs = belief_utils.load_time_series(
            event_value_series,
            self.sensor,
            source,
            belief_horizon,
            cumulative_probability,
        )
        return self.append(BeliefsDataFrame(sensor=self.sensor, beliefs=beliefs))

    def _replace_multi_index_level(
        self, level: str, by: Any, sort: bool = True
    ) -> "BeliefsDataFrame":
        if isinstance(by, (datetime, pd.Timestamp)):
            by = pd.DatetimeIndex(data=[by] * len(self.index), name=level)
        elif not isinstance(by, pd.Index):
            by = pd.Index(data=[by] * len(self.index), name=level)
        return tb_utils.replace_multi_index_level(self, level, by, sort=sort)

    def convert_index_from_belief_time_to_horizon(self) -> "BeliefsDataFrame":
        return self._replace_multi_index_level("belief_time", self.belief_horizons)

    def convert_index_from_belief_horizon_to_time(self) -> "BeliefsDataFrame":
        return self._replace_multi_index_level("belief_horizon", self.belief_times)

    def convert_index_from_event_end_to_start(self) -> "BeliefsDataFrame":
        return self._replace_multi_index_level(
            "event_end", self.event_starts.rename("event_start")
        )

    def convert_index_from_event_start_to_end(self) -> "BeliefsDataFrame":
        return self._replace_multi_index_level(
            "event_start", self.event_ends.rename("event_end")
        )

    def convert_timezone_of_belief_timing_index(
        self, timezone: str | pytz.timezone
    ) -> "BeliefsDataFrame":
        if "belief_horizon" in self.index.names:
            return self  # timedeltas don't have timezones
        elif "belief_time" in self.index.names:
            return self._convert_timezone_of_index_level("belief_time", timezone)
        else:
            raise ValueError(
                "Missing level 'belief_horizon' or 'belief_time' in index."
            )

    def convert_timezone_of_event_timing_index(
        self, timezone: str | pytz.timezone
    ) -> "BeliefsDataFrame":
        if "event_end" in self.index.names:
            return self._convert_timezone_of_index_level("event_end", timezone)
        elif "event_start" in self.index.names:
            return self._convert_timezone_of_index_level("event_start", timezone)
        else:
            raise ValueError("Missing level 'event_start' or 'event_end' in index.")

    def _convert_timezone_of_index_level(
        self, level: str, timezone: str | pytz.timezone
    ) -> "BeliefsDataFrame":
        """Convert the timezone of a datetime index level.

        Timezone conversion preserves the actual instants, so neither the codes nor
        the sort order of the index change: the unique level values can be converted
        directly, and no re-sorting is needed.

        Like replace_multi_index_level, this returns a frame with its own data.
        """
        i = self.index.names.index(level)
        level_values = self.index.levels[i]
        if isinstance(level_values, pd.DatetimeIndex) and level_values.tz is not None:
            df = self.copy(deep=True)
            df.index = self.index.set_levels(
                level_values.tz_convert(timezone), level=level
            )
            return df
        # Fallback for naive or object-dtype levels
        return self._replace_multi_index_level(
            level,
            pd.to_datetime(self.index.get_level_values(level), utc=True).tz_convert(
                timezone
            ),
            sort=False,
        )

    def drop_belief_time_or_horizon_index_level(self) -> "BeliefsDataFrame":
        return self.droplevel(
            "belief_horizon" if "belief_horizon" in self.index.names else "belief_time"
        )

    def set_event_value_from_source(
        self, reference_source: BeliefSource
    ) -> "BeliefsDataFrame":
        return self.groupby(level="event_start", group_keys=False).apply(
            lambda x: x.groupby(level="source", group_keys=False).pipe(
                probabilistic_utils.set_truth, reference_source
            )
        )

    @cache_readonly
    def probabilistic_depth_per_belief(self):
        """Return the number of probabilistic values per belief."""
        return self.droplevel("cumulative_probability").index.value_counts()

    @cache_readonly
    def probabilistic_depth_count(self):
        """Return a count of the number of probabilistic values per belief.

        For example, this frame contains 8 beliefs described by 3 probabilistic values,
        and another 8 described by 2 probabilistic values.

        >>> from timely_beliefs.examples.beliefs_data_frames import sixteen_probabilistic_beliefs
        >>> sixteen_probabilistic_beliefs().probabilistic_depth_count
        count
        3    8
        2    8
        Name: count, dtype: int64
        """
        return self.probabilistic_depth_per_belief.value_counts()

    @property
    def event_frequency(self) -> timedelta | None:
        """Duration between observations of events.

        :returns: a timedelta for regularly spaced observations
                  None for irregularly spaced observations
        """
        unique_event_starts = self.index.unique("event_start")
        if len(unique_event_starts) < 2:
            return self.event_resolution
        elif len(unique_event_starts) == 2:
            # Pandas cannot infer an event frequency, but we can (try)
            return abs(unique_event_starts[-1] - unique_event_starts[0])
        frequency = tb_utils.infer_frequency(unique_event_starts)
        if frequency is None:
            return None
        try:
            return pd.Timedelta(frequency)
        except ValueError:
            # A frequency without a fixed duration, such as a month
            return None

    @property
    def most_common_event_frequency(self) -> timedelta:
        """Most common duration between event starts.

        Unlike event_frequency, this also works when the data contains gaps,
        as long as the gaps are integer multiples of the base resolution.
        """
        # If data is perfectly regular, reuse inferred frequency
        freq = self.event_frequency
        if not pd.isna(freq):
            return freq

        event_starts = pd.to_datetime(self.event_starts.unique())

        diffs = pd.Series(event_starts).sort_values().diff().dropna()

        return diffs.mode().iloc[0]

    @property
    def knowledge_times(self) -> pd.DatetimeIndex:
        return self.sensor.knowledge_time(self.event_starts, self.event_resolution)

    @property
    def knowledge_horizons(self) -> pd.TimedeltaIndex:
        return self.sensor.knowledge_horizon(self.event_starts, self.event_resolution)

    @property
    def belief_times(self) -> pd.DatetimeIndex:
        if "belief_time" in self.index.names:
            return self.index.get_level_values("belief_time")
        else:
            return (self.knowledge_times - self.belief_horizons).rename("belief_time")

    @property
    def belief_horizons(self) -> pd.TimedeltaIndex:
        if "belief_horizon" in self.index.names:
            return self.index.get_level_values("belief_horizon")
        else:
            return (
                pd.DatetimeIndex(self.knowledge_times).tz_convert("UTC")
                - pd.DatetimeIndex(self.belief_times).tz_convert("UTC")
            ).rename("belief_horizon")

    @property
    def event_starts(self) -> pd.DatetimeIndex:
        if "event_start" in self.index.names:
            return pd.DatetimeIndex(self.index.get_level_values("event_start"))
        else:
            return pd.DatetimeIndex(
                tb_utils.subtract_resolution(
                    self.event_ends, self.event_resolution, self._calendar_timezone
                )
            )

    @property
    def event_ends(self) -> pd.DatetimeIndex:
        if "event_end" in self.index.names:
            return pd.DatetimeIndex(self.index.get_level_values("event_end"))
        else:
            return pd.DatetimeIndex(
                tb_utils.add_resolution(
                    self.event_starts, self.event_resolution, self._calendar_timezone
                )
            )

    @property
    def _calendar_timezone(self) -> str | None:
        """The timezone of the calendar that a resolution with calendar units refers to. If None, use the timezone of the event starts."""
        return getattr(self.sensor, "timezone", None)

    @property
    def _event_timing_index(self) -> pd.DatetimeIndex:
        level = "event_start" if "event_start" in self.index.names else "event_end"
        return self.index.get_level_values(level)

    def _is_in_other_timezone(self) -> bool:
        """Whether the event timing index has another timezone than the sensor."""
        if self._calendar_timezone is None:
            return False
        calendar_timezone = pd.DatetimeIndex([], tz=self._calendar_timezone).tz
        return str(self._event_timing_index.tz) != str(calendar_timezone)

    @property
    def sources(self) -> pd.Index:
        """Shorthand to list the source of each belief in the BeliefsDataFrame."""
        # Todo: subclass pd.Index to create a BeliefSourceIndex?
        return self.index.get_level_values("source")

    @property
    def event_time_window(self) -> tuple[datetime, datetime]:
        start, end = self.index.get_level_values("event_start")[[0, -1]]
        end = tb_utils.add_resolution(
            end, self.event_resolution, self._calendar_timezone
        )
        return start, end

    @hybrid_method
    def for_each_belief(
        self, fnc: Callable = None, *args: Any, **kwargs: Any
    ) -> "BeliefsDataFrame" | DataFrameGroupBy:
        """Convenient function to apply a function to each belief in the BeliefsDataFrame.
        A belief is a group with unique event start, belief time and source.
        Each individual belief may be deterministic (defined by a single row), or probabilistic (multiple rows).
        If no function is given, return the GroupBy object.

        :Example:

        >>> # Apply some function that accepts a DataFrame, a positional argument and a keyword argument
        >>> df.for_each_belief(some_function, True, a=1)
        >>> # Pipe some other function that accepts a GroupBy object, a positional argument and a keyword argument
        >>> df.for_each_belief().pipe(some_other_function, True, a=1)
        >>> # If you want to call this method within another groupby function, pass the df group explicitly
        >>> df.for_each_belief(some_function, True, a=1, df=df)
        """
        return self._for_each_belief(fnc, False, *args, **kwargs)

    def _for_each_belief(
        self, fnc: Callable, collective_beliefs: bool, *args: Any, **kwargs: Any
    ) -> "BeliefsDataFrame" | DataFrameGroupBy:
        """
        If collective_beliefs is True, just group by event start and belief time.
        Otherwise, group beliefs by source, too.
        """
        df = kwargs.pop("df", self)
        index_names = []
        index_names.extend(
            ["event_start"]
            if "event_start" in df.index.names
            else ["event_end"] if "event_end" in df.index.names else []
        )
        index_names.extend(
            ["belief_time"]
            if "belief_time" in df.index.names
            else ["belief_horizon"] if "belief_horizon" in df.index.names else []
        )
        if collective_beliefs is False:
            index_names.append("source")
        gr = df.groupby(level=index_names, group_keys=False)
        if fnc is not None:
            return gr.apply(lambda x: fnc(x, *args, **kwargs))
        return gr

    @hybrid_method
    def for_each_collective_belief(
        self, fnc: Callable = None, *args: Any, **kwargs: Any
    ) -> "BeliefsDataFrame" | DataFrameGroupBy:
        """Convenient function to apply a function to each collective belief in the BeliefsDataFrame.
        A collective belief is a group with unique event start and belief time, which may contain multiple sources.
        Each individual belief may be deterministic (defined by a single row), or probabilistic (multiple rows).
        If no function is given, return the GroupBy object.

        :Example:

        >>> # Apply some function that accepts a DataFrame, a positional argument and a keyword argument
        >>> df.for_each_collective_belief(some_function, True, a=1)
        >>> # Pipe some other function that accepts a GroupBy object, a positional argument and a keyword argument
        >>> df.for_each_collective_belief().pipe(some_other_function, True, a=1)
        >>> # If you want to call this method within another groupby function, pass the df group explicitly
        >>> df.for_each_collective_belief(some_function, True, a=1, df=df)
        """
        return self._for_each_belief(fnc, True, *args, **kwargs)

    @hybrid_method
    def make_deterministic(self) -> "BeliefsDataFrame":
        if self.lineage.probabilistic_depth > 1:
            return self.for_each_belief(probabilistic_utils.get_expected_belief)
        return self

    @hybrid_method
    def belief_history(
        self,
        event_start: DatetimeLike,
        belief_time_window: tuple[DatetimeLike | None, DatetimeLike | None] = (
            None,
            None,
        ),
        belief_horizon_window: tuple[TimedeltaLike | None, TimedeltaLike | None] = (
            None,
            None,
        ),
        keep_event_start: bool = False,
    ) -> "BeliefsDataFrame":
        """Select all beliefs about a single event, identified by the event's start time.
        Optionally select a history of beliefs formed within a certain time window.
        Alternatively, select a history of beliefs formed a certain horizon window before knowledge time (with negative
        horizons indicating post knowledge time).

        :Example:

        >>> # Select beliefs formed before June 20th 2018
        >>> df.belief_history(event_start, belief_time_window=(None, datetime(2018, 6, 20, tzinfo=utc)))
        >>> # Select beliefs formed from 5 to 10 hours before knowledge time
        >>> df.belief_history(event_start, belief_horizon_window=(timedelta(hours=5), timedelta(hours=10)))
        >>> # Select beliefs formed from 2 hours after to 10 hours before knowledge time
        >>> df.belief_history(event_start, belief_horizon_window=(timedelta(hours=-2), timedelta(hours=10)))

        :param event_start: start time of the event
        :param belief_time_window: optional tuple specifying a time window within which beliefs should have been formed
        :param belief_horizon_window: optional tuple specifying a horizon window
               (e.g. between 1 and 2 hours before the event value could have been known)
        """

        if self.empty:
            return self

        df = self.xs(
            tb_utils.parse_datetime_like(event_start, "event_start"),
            level="event_start",
            drop_level=False,
        ).sort_index()
        if belief_time_window[0] is not None:
            df = df[
                df.index.get_level_values("belief_time")
                >= tb_utils.parse_datetime_like(belief_time_window[0], "belief_time")
            ]
        if belief_time_window[1] is not None:
            df = df[
                df.index.get_level_values("belief_time")
                <= tb_utils.parse_datetime_like(belief_time_window[1], "belief_time")
            ]
        if belief_horizon_window != (None, None):
            if belief_time_window != (None, None):
                raise ValueError(
                    "Cannot pass both a belief time window and belief horizon window."
                )
            df = df.convert_index_from_belief_time_to_horizon()
            if belief_horizon_window[0] is not None:
                df = df[
                    df.index.get_level_values("belief_horizon")
                    >= tb_utils.parse_timedelta_like(belief_horizon_window[0])
                ]
            if belief_horizon_window[1] is not None:
                df = df[
                    df.index.get_level_values("belief_horizon")
                    <= tb_utils.parse_timedelta_like(belief_horizon_window[1])
                ]
            df = df.convert_index_from_belief_horizon_to_time()
        if not keep_event_start:
            df = df.droplevel("event_start")
        return df

    @hybrid_method
    def fixed_viewpoint(
        self,
        belief_time: DatetimeLike = None,
        belief_time_window: tuple[DatetimeLike | None, DatetimeLike | None] = (
            None,
            None,
        ),
        update_belief_times: bool = False,
    ) -> "BeliefsDataFrame":
        """Select the most recent belief about each event at a given belief time.
        NB: with a fixed viewpoint the horizon increases as you look further ahead.
        Alternatively, select the most recent belief formed within a certain time window. This allows setting a maximum
        freshness of the data.

        :Example:

        >>> # Select the latest beliefs formed before June 6th 2018 about each event
        >>> df.fixed_viewpoint(belief_time=datetime(2018, 6, 6))
        >>> # Or equivalently:
        >>> df.fixed_viewpoint(belief_time_window=(None, datetime(2018, 6, 6, tzinfo=utc)))
        >>> # Select the latest beliefs formed from June 1st to June 6th (up to June 6th 0:00 AM)
        >>> df.fixed_viewpoint(belief_time_window=(datetime(2018, 6, 1, tzinfo=utc), datetime(2018, 6, 6, tzinfo=utc)))

        :param belief_time: datetime indicating the belief should be formed at least before or at this time
        :param belief_time_window: optional tuple specifying a time window within which beliefs should have been formed
        :param update_belief_times: if True, update the belief time of each belief with the given fixed viewpoint
        """

        if self.empty:
            return self

        if belief_time is not None:
            if belief_time_window != (None, None):
                raise ValueError(
                    "Cannot pass both a belief time and belief time window."
                )
            belief_time_window = (None, belief_time)
        df = self
        if "belief_time" not in df.index.names:
            df = df.convert_index_from_belief_horizon_to_time()
        if belief_time_window[0] is not None:
            df = df[
                df.index.get_level_values("belief_time")
                >= tb_utils.parse_datetime_like(belief_time_window[0], "belief_time")
            ]
        if belief_time_window[1] is not None:
            df = df[
                df.index.get_level_values("belief_time")
                <= tb_utils.parse_datetime_like(belief_time_window[1], "belief_time")
            ]
        df = belief_utils.select_most_recent_belief(df)
        if update_belief_times is True:
            return df._replace_multi_index_level(
                level="belief_time",
                by=belief_time_window[1],
            )
        else:
            return df

    @hybrid_method
    def rolling_viewpoint(
        self,
        belief_horizon: TimedeltaLike = None,
        belief_horizon_window: tuple[TimedeltaLike | None, TimedeltaLike | None] = (
            None,
            None,
        ),
    ) -> "BeliefsDataFrame":
        """Select the most recent belief about each event,
        at least some duration in advance of knowledge time (pass a positive belief_horizon),
        or at most some duration after knowledge time (pass a negative belief_horizon).
        NB: with a rolling viewpoint the horizon stays the same, because your viewpoint moves with you as you look further ahead.
        Alternatively, select the most recent belief formed within a certain horizon window before knowledge time (with
        negative horizons indicating post knowledge time). This allows setting a maximum acceptable freshness of the
        data.

        :Example:

        >>> # Select the latest belief formed about each event at least 1 day beforehand
        >>> df.rolling_viewpoint(belief_horizon=timedelta(days=1))
        >>> # Or equivalently:
        >>> df.rolling_viewpoint(belief_horizon_window=(timedelta(days=1), None))
        >>> # Select the latest belief formed about each event at least 1 day, but at most 2 days, beforehand
        >>> df.rolling_viewpoint(belief_horizon_window=(timedelta(days=1), timedelta(days=2)))

        :param belief_horizon: timedelta indicating the belief should be formed at least this duration before knowledge time
        :param belief_horizon_window: optional tuple specifying a horizon window
               (e.g. between 1 and 2 days before the event value could have been known)
        """

        if self.empty:
            return self

        if belief_horizon is not None:
            if belief_horizon_window != (None, None):
                raise ValueError(
                    "Cannot pass both a belief horizon and belief horizon window."
                )
            belief_horizon_window = (belief_horizon, None)
        df = self
        if "belief_horizon" not in df.index.names:
            df = df.convert_index_from_belief_time_to_horizon()
        if belief_horizon_window[0] is not None:
            df = df[
                df.index.get_level_values("belief_horizon")
                >= tb_utils.parse_timedelta_like(belief_horizon_window[0])
            ]
        if belief_horizon_window[1] is not None:
            df = df[
                df.index.get_level_values("belief_horizon")
                <= tb_utils.parse_timedelta_like(belief_horizon_window[1])
            ]
        return belief_utils.select_most_recent_belief(df)

    @hybrid_method
    def resample_events(
        self,
        event_resolution: TimedeltaLike,
        distribution: str | None = None,
        keep_only_most_recent_belief: bool = False,
        keep_nan_values: bool = False,
        boundary_policy: str = "first",
        method: belief_utils.ResamplingMethod = "mean",
        origin: belief_utils.ResamplingOrigin | None = None,
    ) -> "BeliefsDataFrame":
        """Aggregate over multiple events (downsample) or split events into multiple sub-events (upsample).

        Resampling events in a BeliefsDataFrames can be quite a slow operation, depending on the complexity of the data.
        In general, resampling events may need to deal with:
        - the distinction between event resolution (the duration of events) and event frequency (the duration between event starts)
          todo: this distinction was introduced in timely-beliefs==1.15.0 and still needs to be incorporated in code
        - upsampling or downsampling
          note: this function supports both
        - different resampling methods: 'mean', 'sum', 'max', 'min', 'first' and 'last' ('interpolate' may be implemented later)
          note: - the names of the resampling methods are relevant to downsampling
                - corresponding methods are picked for upsampling:
                  - equal split (upsampling) for 'sum' (downsampling)
                  - 'ffill' (upsampling) for all others
          todo: allow to derive a default from a sensor attribute
        - different event resolutions (e.g. instantaneous recordings vs. hourly averages)
          note: for instantaneous sensors, this function only supports keeping the values at the start of each resampled event
        - daylight savings time (DST) transitions
          note: for instantaneous sensors, this function resamples such that events coincide with midnight in both DST and non-DST
          note: for other sensors, use origin="clock" to do the same
        - combining beliefs with different belief times
          note: for BeliefsDataFrames with multiple belief times per event, consider keep_only_most_recent_belief=True for a significant speed boost
        - combining beliefs from different sources
          note: resampling is currently done separately for each source
        - joining marginal probability distributions

        Each of the above aspects needs a carefully thought out and tested implementation.
        Quite a few cases have been implemented in detail already, such as:
        - a quite general (but slow) implementation for sensors recording average flows.
        - a much faster implementation for some less complex cases
        - a separate implementation for BeliefsDataFrames with instantaneous recordings,
          which is robust against DST transitions.

        If you encounter a case that is not supported yet, we invite you to open a GitHub ticket and describe your case.

        Finally, a note on why we named this function 'resample_events'.
        BeliefsDataFrames record the timing of events, the timing of beliefs, sources and probabilities.
        It is conceivable to resample any of these, for example:
        - resample belief times to show how beliefs about an event change every day
        - resample sources to show how model versions improved accuracy
        - resample probabilities given some distribution to show how that affects extreme outcomes and risk

        Although the term, when applied to time series, usually is about resampling events,
        we wanted the function name to be explicit about what we resample.

        :param event_resolution: duration of events after resampling (except for instantaneous sensors, in which case
                                 it is the duration between events after resampling: the event frequency).
        :param distribution: Type of probability distribution to assume when taking the mean over probabilistic values.
                             Supported distributions are 'discrete', 'normal' and 'uniform'.
        :param keep_only_most_recent_belief: If True, resample only the most recent (non-NaN) belief about each event by each source,
                                             and assign the most recent belief time to each event after resampling.
        :param keep_nan_values: If True, place back resampled NaN values. Drops NaN values by default.
        :param boundary_policy: When upsampling to instantaneous events,
                                take the 'max', 'min' or 'first' value at event boundaries.
        :param method: How to aggregate event values when downsampling:
                       'mean' (e.g. for power or prices), 'sum' (e.g. for energy),
                       'max' or 'min' (e.g. for limits),
                       or 'first' or 'last' (e.g. for readings taken at the start or end of each event).
                       NaN values are ignored, so 'first' takes the first value there is.
                       When upsampling, 'sum' splits each value evenly, and all others repeat it.
                       For instantaneous sensors, only the default is supported,
                       which keeps the values at the start of each resampled event.
        :param origin: Where new events start when downsampling:
                       - 'clock': at whole multiples of the resolution on the clock of the sensor (hours at 1:00, 2:00, etc.),
                         even if the first of them is only partly recorded. New events then start at the same times
                         for any part of the data. Next to a clock change, events of several hours can overlap.
                         Multiples are counted from local midnight, so events of 2 hours start at even hours.
                         Pandas has no such origin: its 'start_day' and 'epoch' count in absolute time, also across clock changes.
                       - 'start': with the first recorded event, counting on from there in absolute time (like 'start' in Pandas).
                       By default, new events start with the first recorded one if all beliefs are from one source, not probabilistic,
                       and formed at the same time (or only the most recent ones are kept). Otherwise, they start on the clock.
                       Makes no difference for resolutions with calendar units, which follow the calendar,
                       nor for instantaneous sensors, which always keep the values on the clock.
        """
        belief_utils.validate_resampling_origin(origin)
        event_resolution = tb_utils.parse_resolution(event_resolution)
        if event_resolution == self.event_resolution:
            return self
        df = self.copy()  # avoid inplace operation

        if df.empty:
            df.event_resolution = event_resolution
            return df

        # Resample instantaneous sensors
        # The event resolution stays zero, but the event frequency is updated
        if df.event_resolution == timedelta(0):
            if method != "mean":
                raise NotImplementedError("Please file a GitHub ticket.")
            return belief_utils.resample_instantaneous_beliefs(
                df, event_resolution, keep_only_most_recent_belief
            )

        # Belief horizons are relative to when events end, which changes with their resolution, but belief times stay as they are
        if "belief_horizon" in df.index.names:
            return (
                df.convert_index_from_belief_horizon_to_time()
                .resample_events(
                    event_resolution,
                    distribution=distribution,
                    keep_only_most_recent_belief=keep_only_most_recent_belief,
                    keep_nan_values=keep_nan_values,
                    boundary_policy=boundary_policy,
                    method=method,
                    origin=origin,
                )
                .convert_index_from_belief_time_to_horizon()
            )

        # Events with calendar units start and end by the calendar of the sensor
        if isinstance(event_resolution, NominalDuration) and df._is_in_other_timezone():
            event_timezone = df._event_timing_index.tz
            return (
                df.convert_timezone_of_event_timing_index(df._calendar_timezone)
                .resample_events(
                    event_resolution,
                    distribution=distribution,
                    keep_only_most_recent_belief=keep_only_most_recent_belief,
                    keep_nan_values=keep_nan_values,
                    boundary_policy=boundary_policy,
                    method=method,
                    origin=origin,
                )
                .convert_timezone_of_event_timing_index(event_timezone)
            )

        # Take care of calendar units, whose duration depends on the events at hand
        from_resolution = belief_utils.match_calendar_units(df, event_resolution)
        df.event_resolution = from_resolution
        if from_resolution == event_resolution:
            return df
        downsampling = event_resolution > from_resolution

        # Drop older beliefs before they can be combined with the most recent ones
        df = (
            belief_utils.select_most_recent_belief(df, keep_nan_events=True)
            if keep_only_most_recent_belief
            else df
        )

        # fast track a common case where each event has only one deterministic belief by the same source, and:
        # - only the most recent belief is needed, or
        # - we are upsampling, or
        # - all beliefs share a common belief time
        # probabilistic beliefs only take the fast track towards instantaneous events, which keeps each distribution as is
        if (
            df.lineage.number_of_beliefs == df.lineage.number_of_events
            and (
                df.lineage.number_of_probabilistic_beliefs == 0
                or event_resolution == timedelta(0)
            )
            and (
                keep_only_most_recent_belief
                or not downsampling
                or df.lineage.number_of_belief_times == 1
            )
            and df.lineage.number_of_sources == 1
        ):
            if downsampling:
                # downsample
                column_functions = {
                    "event_value": method,
                    "source": "first",  # keep the only source
                    "belief_time": "max",  # keep only most recent belief
                    "cumulative_probability": "mean",  # we just have one point on each CDF
                }
                df = downsample_beliefs_data_frame(
                    df, event_resolution, column_functions, origin=origin or "start"
                )
            else:
                # upsample
                df = df.reset_index(
                    level=["belief_time", "source", "cumulative_probability"]
                )
                df = belief_utils.upsample_beliefs_data_frame(
                    df=df,
                    event_resolution=event_resolution,
                    keep_nan_values=keep_nan_values,
                    boundary_policy=boundary_policy,
                    method=method,
                )
                df = df.set_index(
                    ["belief_time", "source", "cumulative_probability"], append=True
                )
                if keep_only_most_recent_belief:
                    df = belief_utils.select_most_recent_belief(df)

        # slow track in case each event has more than 1 belief or probabilistic beliefs
        else:
            if method not in belief_utils.RESAMPLING_METHODS:
                raise NotImplementedError("Please file a GitHub ticket.")
            df = belief_utils.resample_event_start(
                df,
                output_resolution=event_resolution,
                input_resolution=from_resolution,
                distribution=distribution,
                keep_only_most_recent_belief=keep_only_most_recent_belief,
                method=method,
                keep_nan_values=keep_nan_values,
                origin=origin or "clock",
            ).sort_index()

            # Update metadata with new resolution
            df.event_resolution = event_resolution

            # Put back lost metadata (because groupby statements still tend to lose it)
            df.sensor = self.sensor

        return df

    @hybrid_method
    def form_beliefs(
        self,
        belief_time: datetime,
        source: BeliefSource,
        event_start: datetime = None,
        event_time_window: tuple[datetime, datetime] | None = (
            None,
            None,
        ),
        forecaster: "BaseForecaster" | None = None,
        concatenate: bool = False,
    ):
        """Form new beliefs by applying a given forecaster.

        Note that the result may contain NaN values, for example, when the BeliefsDataFrame contains insufficient data.

        :param belief_time:       Time at which the forecasts where made
                                  (any belief after this time will be inaccessible to the forecaster).
        :param source:            Source to assign the newly formed beliefs to.
        :param event_start:       Set this to forecast a single event with the given start time.
        :param event_time_window: Set this to forecast all events within the given time window.
        :param forecaster:        Forecasting model. Currently, only sktime models are supported.
                                  The default forecaster simply repeats the last known value.
                                  Hint: set a seasonal periodicity to obtain a more reasonable (baseline) forecast.
                                  For example:
                                      >>> periodicity = pd.Timedelta("PT1W")
                                      >>> forecaster = NaiveForecaster(sp=periodicity // df.event_resolution)
        :param concatenate:       If True, the new beliefs are concatenated with the original BeliefsDataFrame.
                                  If False, the new beliefs are returned (use pd.concat to add them yourself).
        """
        from sktime.forecasting.base import BaseForecaster

        if forecaster is None:
            from sktime.forecasting.naive import NaiveForecaster

            forecaster = NaiveForecaster(strategy="last")
        if event_start is not None:
            if event_time_window != (None, None):
                raise ValueError(
                    "Cannot pass both an event start and event start window."
                )
            event_start = tb_utils.parse_datetime_like(event_start, "event_start")
            event_time_window = (
                event_start,
                tb_utils.add_resolution(
                    event_start, self.event_resolution, self._calendar_timezone
                ),
            )

        # Check assumptions
        if self.sensor.knowledge_time(event_time_window[0]) < belief_time:
            # No backcasting
            raise NotImplementedError("Backcasting is not implemented.")
        if self.lineage.number_of_sources > 1:
            # Single source only
            raise NotImplementedError(
                "Cannot form new beliefs given multi-sourced data. Consider picking 1 source, e.g. using: df = df[df.index.get_level_values('source') == df.lineage.sources[0]]"
            )
        if self.lineage.probabilistic_depth != 1:
            # Deterministic beliefs only
            raise NotImplementedError(
                "Cannot form new beliefs given probabilistic data. Consider pre-computing deterministic beliefs, e.g. using: df = df.make_deterministic()"
            )
        if self.lineage.number_of_beliefs != self.lineage.number_of_events:
            # One belief per event
            raise NotImplementedError(
                "Cannot form new beliefs given multiple beliefs about the same event. Consider picking a single belief per event, e.g. using: df = belief_utils.select_most_recent_belief(df)"
            )

        df = self

        # Step through the calendar of the sensor, in case of calendar units
        tz = event_time_window[0].tzinfo
        is_nominal = isinstance(df.event_resolution, NominalDuration)
        calendar_tz = (self._calendar_timezone or tz) if is_nominal else pytz.utc

        # Do NOT use future data to predict NOR to fit
        belief_horizon_in_index = False
        if "belief_horizon" in df.index.names:
            belief_horizon_in_index = True
            df = df.convert_index_from_belief_horizon_to_time()
        df = df[df.index.get_level_values("belief_time") <= belief_time]

        if df.empty:
            # skip sktime, which expects a non-empty frame
            # A daily index steps by calendar days, so on a 23-hour day a 24-hour window would hold 2 events
            index = (
                pd.DatetimeIndex([event_start], name="event_start")
                if event_start is not None
                else belief_utils.initialize_index(
                    start=pd.Timestamp(event_time_window[0]).tz_convert(calendar_tz),
                    end=pd.Timestamp(event_time_window[1]).tz_convert(calendar_tz),
                    resolution=df.event_resolution,
                ).tz_convert(tz)
            )
            y_pred = pd.Series(data=np.nan, index=index)
        else:
            # Simplify index
            df.index = df.index.droplevel(
                [lvl for lvl in df.index.names if lvl != "event_start"]
            )

            # Convert to naive datetimes, which sktime expects: in UTC, or in local time in case of calendar units,
            # because only there do these events have a regular frequency
            event_time_window = tuple(
                pd.Timestamp(dt).tz_convert(calendar_tz).tz_localize(None)
                for dt in event_time_window
            )
            df.index = df.index.tz_convert(calendar_tz).tz_localize(None)

            # Resample to the resolution the data already has, just to set the index frequency, which sktime expects
            # The new index ends just before the start of the first forecast (which may introduce trailing NaN values),
            # as sktime expects no gap between the indices of the input and forecasts when applying seasonal periodicity.
            df = df.reindex(
                belief_utils.initialize_index(
                    df.index[0],
                    event_time_window[0],
                    resolution=df.event_resolution,
                )
            )
            df = df.resample(tb_utils.resolution_to_bins(df.event_resolution)).mean()

            # todo: if forecaster does not handle missing values, impute intermediate missing values and forecast trailing missing values

            # Apply model
            if isinstance(forecaster, BaseForecaster):
                forecast_event_starts = belief_utils.initialize_index(
                    event_time_window[0],
                    event_time_window[1],
                    resolution=df.event_resolution,
                )
                forecaster.fit(
                    pd.Series(df["event_value"]),
                    pd.DataFrame(df.loc[:, df.columns != "event_value"]),
                )
                y_pred = forecaster.predict(forecast_event_starts)
            else:
                raise NotImplementedError("Consider opening a GitHub issue.")

            # Relocalize to requested timezone
            y_pred.index = localize_index(y_pred.index, calendar_tz).tz_convert(tz)

        # Prepare results as BeliefsDataframe
        new_df = BeliefsDataFrame(
            y_pred, source=source, belief_time=belief_time, sensor=df.sensor
        )
        if belief_horizon_in_index:
            new_df = new_df.convert_index_from_belief_time_to_horizon()
        if concatenate:
            return pd.concat([self, new_df])
        return new_df

    def _check_baseline_source(self, baseline_source: BeliefSource | None):
        if baseline_source is not None and baseline_source not in self.lineage.sources:
            raise ValueError(
                f"Baseline source {baseline_source} not found in BeliefsDataFrame."
            )

    def accuracy(
        self,
        t: datetime | timedelta = None,
        reference_belief_horizon: timedelta = None,
        reference_source: BeliefSource = None,
        lite_metrics: bool = False,
        baseline_source: BeliefSource = None,
    ) -> "BeliefsDataFrame":
        """Simply get the accuracy of beliefs about events, at a given time (pass a datetime), at a given horizon
        (pass a timedelta), or as a function of horizon (the default).

        By default, the accuracy is determined with respect to the most recent beliefs held by the same source.
        Optionally, set a reference source to determine accuracy with respect to beliefs held by a specific source.

        By default, the accuracy is determined with respect to the most recent beliefs.

        By default, the mean absolute error (MAE), the mean absolute percentage error (MAPE) and
        the weighted absolute percentage error (WAPE) are returned.
        Optionally, set a baseline source to also return the CRPS skill score (crpss) with respect to that source.

        For more options, use df.fixed_viewpoint_accuracy() or df.rolling_viewpoint_accuracy() instead.

        :param t: optional datetime or timedelta for a fixed or rolling viewpoint, respectively
        :param reference_belief_horizon: optional timedelta to indicate that
               the accuracy should be determined with respect to the latest belief at this duration past knowledge time
        :param reference_source: optional BeliefSource to indicate that
               the accuracy should be determined with respect to the beliefs held by the given source
        :param lite_metrics: if True, skip calculation of MAPE and WAPE
        :param baseline_source: optional BeliefSource whose beliefs serve as the baseline forecast,
               to add the CRPS skill score (crpss) of each source with respect to it:
               1 - CRPS / CRPS_baseline (1 is perfect, 0 is as good as the baseline, negative is worse)
        """

        df = self
        df._check_baseline_source(baseline_source)
        if t is None:
            # Set reference values if needed
            if (
                reference_belief_horizon is not None
                or reference_source is not None
                or "reference_value" not in df.columns
            ):
                df = df.set_reference_values(
                    reference_belief_horizon=reference_belief_horizon,
                    reference_source=reference_source,
                )

            return pd.concat(
                [
                    df.rolling_viewpoint_accuracy(
                        h,
                        lite_metrics=lite_metrics,
                        baseline_source=baseline_source,
                    )
                    for h in df.lineage.belief_horizons
                ],
                keys=df.lineage.belief_horizons,
                names=["belief_horizon"],
            )

        elif isinstance(t, datetime):
            return df.fixed_viewpoint_accuracy(
                t,
                reference_source=reference_source,
                lite_metrics=lite_metrics,
                baseline_source=baseline_source,
            )
        elif isinstance(t, timedelta):
            return df.rolling_viewpoint_accuracy(
                t,
                reference_source=reference_source,
                lite_metrics=lite_metrics,
                baseline_source=baseline_source,
            )

    def fixed_viewpoint_accuracy(
        self,
        belief_time: datetime = None,
        belief_time_window: tuple[datetime | None, datetime | None] = (
            None,
            None,
        ),
        reference_belief_time: datetime = None,
        reference_belief_horizon: timedelta = None,
        reference_source: BeliefSource = None,
        lite_metrics: bool = False,
        baseline_source: BeliefSource = None,
    ) -> "BeliefsDataFrame":
        """Get the accuracy of beliefs about events at a given time.

        Alternatively, select the accuracy of beliefs formed within a certain time window. This allows setting a maximum
        acceptable freshness of the data.

        By default, the accuracy is determined with respect to the reference values in the `reference_value` column.
        This column is created if it does not exist, or if one of the following reference parameters is not None.
        By default, the reference values are the most recent beliefs held by the same source.
        - Optionally, set a reference belief time to determine accuracy with respect to beliefs at a specific time.
        - Alternatively, set a reference belief horizon instead of a reference belief time.
        - Optionally, set a reference source to determine accuracy with respect to beliefs held by a specific source.
        These options allow to define what is considered to be true at a certain time.

        By default, the mean absolute error (MAE), the mean absolute percentage error (MAPE) and
        the weighted absolute percentage error (WAPE) are returned.
        Optionally, set a baseline source to also return the CRPS skill score (crpss) with respect to that source.

        :Example:

        >>> from datetime import datetime
        >>> from pytz import utc
        >>> from timely_beliefs.examples import get_example_df
        >>> df = get_example_df()
        >>> # Select the accuracy of beliefs held about each event on June 2nd (midnight)
        >>> df.fixed_viewpoint_accuracy(belief_time=datetime(2013, 6, 2, tzinfo=utc))
        >>> # Or equivalently:
        >>> df.fixed_viewpoint_accuracy(belief_time_window=(None, datetime(2013, 6, 2, tzinfo=utc)))
        >>> # Select the accuracy of beliefs formed about each event on June 1st
        >>> df.fixed_viewpoint_accuracy(belief_time_window=(datetime(2013, 6, 1, tzinfo=utc), datetime(2013, 6, 2, tzinfo=utc)))
        >>> # Select the accuracy of beliefs held on June 2nd with respect to beliefs held on June 10th
        >>> df.fixed_viewpoint_accuracy(belief_time=datetime(2013, 6, 2, tzinfo=utc), reference_belief_time=datetime(2013, 6, 10, tzinfo=utc))
        >>> # Select the accuracy of beliefs held on June 2nd with respect to 1 day past knowledge time
        >>> df.fixed_viewpoint_accuracy(belief_time=datetime(2013, 6, 2, tzinfo=utc), reference_belief_horizon=timedelta(days=-1))
        >>> # Select the accuracy of beliefs held on June 2nd with respect to the latest belief formed by the first source
        >>> df.fixed_viewpoint_accuracy(belief_time=datetime(2013, 6, 2, tzinfo=utc), reference_source=df.lineage.sources[0])
                                       mae      mape      wape
        source
        <BeliefSource Source A>    0.00000  0.000000  0.000000
        <BeliefSource Source B>  125.85325  0.503413  0.503413

        :param belief_time: datetime indicating the belief should be formed at this time at the latest
        :param belief_time_window: optional tuple specifying a time window in which the belief should have been formed
               (e.g. between June 1st and 2nd)
        :param reference_belief_time: optional datetime to indicate that
               the accuracy should be determined with respect to the latest belief held at this time
        :param reference_belief_horizon: optional timedelta to indicate that
               the accuracy should be determined with respect to the latest belief at this duration past knowledge time
        :param reference_source: optional BeliefSource to indicate that
               the accuracy should be determined with respect to the beliefs held by the given source
        :param lite_metrics: if True, skip calculation of MAPE and WAPE
        :param baseline_source: optional BeliefSource whose beliefs serve as the baseline forecast,
               to add the CRPS skill score (crpss) of each source with respect to it:
               1 - CRPS / CRPS_baseline (1 is perfect, 0 is as good as the baseline, negative is worse)
        :returns: BeliefsDataFrame with columns for mae, mape and wape (and optionally, the reference values), indexed by source only
        """
        df = self
        df._check_baseline_source(baseline_source)

        # Set reference values if needed
        if (
            reference_belief_time is not None
            or reference_belief_horizon is not None
            or reference_source is not None
            or "reference_value" not in df.columns
        ):
            df = df.set_reference_values(
                reference_belief_time=reference_belief_time,
                reference_belief_horizon=reference_belief_horizon,
                reference_source=reference_source,
            )

        # Take a fixed viewpoint
        df = df.fixed_viewpoint(belief_time, belief_time_window)

        return belief_utils.compute_accuracy_scores(
            df, lite_metrics=lite_metrics, baseline_source=baseline_source
        )

    def rolling_viewpoint_accuracy(
        self,
        belief_horizon: timedelta = None,
        belief_horizon_window: tuple[timedelta | None, timedelta | None] = (
            None,
            None,
        ),
        reference_belief_horizon: timedelta = None,
        reference_source: BeliefSource = None,
        lite_metrics: bool = False,
        baseline_source: BeliefSource = None,
    ) -> "BeliefsDataFrame":
        """Get the accuracy of beliefs about events at a given horizon.

        Alternatively, set a horizon window to select the accuracy of beliefs formed within a certain time window before
        knowledge time (with negative horizons indicating post knowledge time).
        This allows setting a maximum acceptable freshness of the data.

        By default, the accuracy is determined with respect to the reference values in the `reference_value` column.
        This column is created if it does not exist, or if one of the following reference parameters is not None.
        By default, the reference values are the most recent beliefs held by the same source.
        - Optionally, set a reference belief horizon to determine accuracy with respect to beliefs at a specific horizon.
        - Optionally, set a reference source to determine accuracy with respect to beliefs held by a specific source.
        These options allow defining what is considered to be true at a certain time after an event.

        By default, the mean absolute error (MAE), the mean absolute percentage error (MAPE) and
        the weighted absolute percentage error (WAPE) are returned.
        Optionally, set a baseline source to also return the CRPS skill score (crpss) with respect to that source.

        :Example:

        >>> # Select the accuracy of beliefs formed about each event at least 1 day beforehand
        >>> df.rolling_viewpoint_accuracy(belief_horizon=timedelta(days=1))
        >>> # Or equivalently:
        >>> df.rolling_viewpoint_accuracy(belief_horizon_window=(timedelta(days=1), None))
        >>> # Select the accuracy of beliefs formed about each event at least 1 day, but at most 2 days, beforehand
        >>> df.rolling_viewpoint_accuracy(belief_horizon_window=(timedelta(days=1), timedelta(days=2)))
        >>> # Select the accuracy of beliefs formed 10 days beforehand with respect to 1 day past knowledge time
        >>> df.rolling_viewpoint_accuracy(belief_horizon=timedelta(days=10), reference_belief_horizon=timedelta(days=-1))
        >>> # Select the accuracy of beliefs formed 10 days beforehand with respect to the latest belief formed by the first source
        >>> df.rolling_viewpoint_accuracy(belief_horizon=timedelta(days=10), reference_source=df.lineage.sources[0])

        :param belief_horizon: timedelta indicating the belief should be formed at least this duration before knowledge time
        :param belief_horizon_window: optional tuple specifying a horizon window
               (e.g. between 1 and 2 days before the event value could have been known)
        :param reference_belief_horizon: optional timedelta to indicate that
               the accuracy should be determined with respect to the latest belief at this duration past knowledge time
        :param reference_source: optional BeliefSource to indicate that
               the accuracy should be determined with respect to the beliefs held by the given source
        :param lite_metrics: if True, skip calculation of MAPE and WAPE
        :param baseline_source: optional BeliefSource whose beliefs serve as the baseline forecast,
               to add the CRPS skill score (crpss) of each source with respect to it:
               1 - CRPS / CRPS_baseline (1 is perfect, 0 is as good as the baseline, negative is worse)
        """
        df = self
        df._check_baseline_source(baseline_source)

        # Set reference values if needed
        if (
            reference_belief_horizon is not None
            or reference_source is not None
            or "reference_value" not in df.columns
        ):
            df = df.set_reference_values(
                reference_belief_horizon=reference_belief_horizon,
                reference_source=reference_source,
            )

        # Take a rolling viewpoint
        df = df.rolling_viewpoint(belief_horizon, belief_horizon_window)

        return belief_utils.compute_accuracy_scores(
            df, lite_metrics=lite_metrics, baseline_source=baseline_source
        )

    def plot(
        self,
        show_accuracy: bool = False,
        active_fixed_viewpoint_selector: bool = True,
        reference_source: BeliefSource = None,
        intuitive_forecast_horizon: bool = True,
        interpolate: bool = True,
        event_value_range: tuple[float | None, float | None] = (None, None),
    ) -> "alt.LayerChart":
        """Visualize the BeliefsDataFrame in an interactive Altair chart.

        :param show_accuracy: Set to False to plot time series data only
        :param active_fixed_viewpoint_selector: If true, fixed viewpoint beliefs can be selected
        :param reference_source: BeliefSource to indicate that
               the accuracy should be determined with respect to the beliefs held by the given source
        :param intuitive_forecast_horizon: If true, horizons are shown with respect to event start rather than knowledge time
        :param interpolate: If True, the time series chart shows a user-friendly interpolated line
               rather than more accurate stripes indicating average values
        :param event_value_range: Optionally set explicit limits on the range of event values (for axis scaling).
               For example:
               (0, 3)  # lower limit is 0, upper limit is 3
               (None, 3)  # lower limit is taken from the plotted data, upper limit is 3
               (0, None)  # lower limit is 0, upper limit is taken from the plotted data
               (bdf["event_value"].min(), bdf["event_value"].max())  # limits are taken from the event value range of bdf
               (None, None)  # default, limits are taken from the plotted data
        :returns: Altair chart object with a vega-lite representation (for more information, see reference below).

        >>> chart = df.plot(df.lineage.sources[0])
        >>> chart.save("chart.json")
        >>> chart.serve()

        References
        ----------
        Altair: Declarative Visualization in Python.
            https://altair-viz.github.io
        """
        from timely_beliefs.visualization import utils as visualization_utils

        return visualization_utils.plot(
            self,
            show_accuracy=show_accuracy,
            active_fixed_viewpoint_selector=active_fixed_viewpoint_selector,
            reference_source=reference_source,
            intuitive_forecast_horizon=intuitive_forecast_horizon,
            interpolate=interpolate,
            event_value_range=event_value_range,
        )

    @staticmethod
    def plot_ridgeline_fixed_viewpoint(
        reference_time: datetime,
        df: "BeliefsDataFrame",
        future_only: bool = False,
        distribution: str = "uniform",
        event_value_window: tuple[float, float] = None,
    ) -> "alt.FacetChart":
        """Create a ridgeline plot of the latest beliefs held at a certain reference time.

        :param reference_time: datetime, reference to determine belief horizons
        :param df: BeliefsDataFrame
        :param future_only: if True mask the past
        :param distribution: string, distribution name to use (discrete, normal or uniform)
        :param event_value_window: optional tuple specifying an event value window for the x-axis
               (e.g. plot temperatures between -1 and 21 degrees Celsius)
        """
        from timely_beliefs.visualization import utils as visualization_utils

        if df.lineage.number_of_sources > 1:
            raise ValueError(
                "Cannot create plot beliefs from multiple sources. BeliefsDataFrame must contain beliefs from a single source."
            )

        if future_only is True:
            df = df[df.index.get_level_values("event_start") >= reference_time]
        df = df.fixed_viewpoint(
            reference_time, update_belief_times=True
        ).convert_index_from_belief_time_to_horizon()

        return visualization_utils.ridgeline_plot(
            df, True, distribution, event_value_window
        )

    @staticmethod
    def plot_ridgeline_belief_history(
        event_start: datetime,
        df: "BeliefsDataFrame",
        past_only: bool = False,
        distribution: str = "uniform",
        event_value_window: tuple[float, float] = None,
    ) -> "alt.FacetChart":
        """Create a ridgeline plot of the belief history about a specific event.

        :param event_start: datetime, indicating the start time of the event for which to plot the belief history
        :param df: BeliefsDataFrame
        :param past_only: if True mask the future (i.e. mask any updates of beliefs after knowledge time)
        :param distribution: string, distribution name to use (discrete, normal or uniform)
        :param event_value_window: optional tuple specifying an event value window for the x-axis
               (e.g. plot temperatures between -1 and 21 degrees Celsius)
        """
        from timely_beliefs.visualization import utils as visualization_utils

        if df.lineage.number_of_sources > 1:
            raise ValueError(
                "Cannot create plot beliefs from multiple sources. BeliefsDataFrame must contain beliefs from a single source."
            )

        df = df.belief_history(
            event_start=event_start,
            belief_horizon_window=(timedelta(hours=0) if past_only else None, None),
            keep_event_start=True,
        ).convert_index_from_belief_time_to_horizon()

        return visualization_utils.ridgeline_plot(
            df, False, distribution, event_value_window
        )

    def set_reference_values(
        self,
        reference_belief_time: datetime = None,
        reference_belief_horizon: timedelta = None,
        reference_source: BeliefSource = None,
        return_reference_type: str = "full",
    ) -> "BeliefsDataFrame":
        """Add a column with reference values.
        By default, the reference will be the probabilistic value of the most recent belief held by the same source.
        To set a deterministic reference, use either return_expected_value or return_middle_value.
        Optionally, set a reference belief horizon.
        Optionally, set a reference source present in the BeliefsDataFrame.
        These options allow defining what is considered to be true at a certain time after an event.

        :param reference_belief_time: optional datetime to indicate that
               the accuracy should be determined with respect to the latest belief held at this time
        :param reference_belief_horizon: optional timedelta to indicate that
               the accuracy should be determined with respect to the latest belief at this duration past knowledge time
        :param reference_source: optional BeliefSource to indicate that
               the accuracy should be determined with respect to the beliefs held by the given source
        :param return_reference_type: valid strings are:
               - "full": a probabilistic reference using the full distribution
               - "mean": a deterministic reference using the mean value
               - "median": a deterministic reference using the median value
        """

        df = self

        reference_df = df.groupby(level="event_start", group_keys=True).apply(
            lambda x: belief_utils.set_reference(
                x,
                reference_belief_time=reference_belief_time,
                reference_belief_horizon=reference_belief_horizon,
                reference_source=reference_source,
                return_reference_type=return_reference_type,
            )
        )

        # Concat to add a column while keeping original cp index level
        if return_reference_type != "full":
            if "belief_time" in df.index.names:
                df = df.convert_index_from_belief_time_to_horizon()
                df = pd.concat(
                    [df, reference_df.reindex(df.index, method="pad")], axis=1
                )
                return df.convert_index_from_belief_horizon_to_time()
            else:
                return pd.concat(
                    [df, reference_df.reindex(df.index, method="pad")], axis=1
                )
        if "belief_time" in df.index.names:
            df = df.convert_index_from_belief_time_to_horizon()
            df = pd.concat([df, reference_df], axis=1)
            return df.convert_index_from_belief_horizon_to_time()
        return pd.concat([df, reference_df], axis=1)

    def __repr__(self):
        """Add the sensor and event resolution to the string representation of the BeliefsDataFrame."""
        return super().__repr__() + "\n" + meta_repr(self)


def set_columns_and_indices_for_empty_frame(df, columns, indices, default_types):
    """Set appropriate columns and indices for the empty BeliefsDataFrame."""
    if "belief_horizon" in df and "belief_time" not in df:
        indices = [
            "belief_horizon" if index == "belief_time" else index for index in indices
        ]
    if "event_end" in df and "event_start" not in df:
        indices = [
            "event_end" if index == "event_start" else index for index in indices
        ]
    for col in columns + indices:
        df[col] = None

        # Set the pandas types where needed
        if default_types[col] == datetime:
            df[col] = pd.to_datetime(df[col]).dt.tz_localize("utc")
        elif default_types[col] == timedelta:
            df[col] = pd.to_timedelta(df[col])
        elif default_types[col] in (int, float):
            df[col] = pd.to_numeric(df[col])

    # Update the caller's frame, as set_index(inplace=True) did before pandas deprecated it (PDEP-8)
    tb_utils.move_columns_into_index(df, indices)  # todo: pandas GH30517


def assign_sensor_and_event_resolution(df, sensor, event_resolution):
    """Set the Sensor metadata (including timing properties of the sensor)."""

    # https://github.com/SeitaBV/timely-beliefs/issues/145
    # if not isinstance(sensor, Sensor):
    #     import warnings
    #
    #     warnings.warn(
    #         "'sensor' field needs to be of type 'Sensor'. This constraint will be enforced in an upcoming version.",
    #         FutureWarning,
    #         # stacklevel=6,
    #     )
    #
    #     # TODO: raise ValueError(...)

    df.sensor = sensor
    df.event_resolution = (
        event_resolution
        if event_resolution is not None
        else sensor.event_resolution if sensor else None
    )


def downsample_beliefs_data_frame(
    df: BeliefsDataFrame,
    event_resolution: timedelta,
    col_att_dict: dict[str, str],
    origin: belief_utils.ResamplingOrigin = "start",
) -> BeliefsDataFrame:
    """Because df.resample().agg() doesn't behave nicely for subclassed DataFrames,
    we aggregate each index level and column separately against the resampled event_start level,
    and then recombine them afterwards.

    The mean event value of calendar months is weighed by their number of days.
    """
    index_levels = df.index.names
    belief_timing_col = (
        "belief_time" if "belief_time" in index_levels else "belief_horizon"
    )
    event_timing_col = "event_start" if "event_start" in index_levels else "event_end"
    levels_to_reset = [lvl for lvl in index_levels if lvl != event_timing_col]
    weights = None
    if col_att_dict.get("event_value") == "mean":
        weights = tb_utils.get_mean_weights(
            df.index.get_level_values(event_timing_col),
            getattr(df, "event_resolution", None),
        )
    # Calendar days, months and years start with the calendar, instead of with the data
    is_nominal = isinstance(event_resolution, NominalDuration)
    bins = None
    if origin == "clock" and not is_nominal:
        df = df.sort_index()
        bins = tb_utils.floor_event_starts(
            df.event_starts, event_resolution, timezone=df._calendar_timezone
        ).rename("event_start")
    df = df.reset_index(level=levels_to_reset)

    def aggregate(column: pd.DataFrame, att: str, **kwargs) -> pd.DataFrame:
        if bins is not None:
            resampler = column.groupby(bins)
        else:
            resampler = column.resample(
                tb_utils.resolution_to_bins(event_resolution),
                **({} if is_nominal else {"origin": "start"}),
            )
        return getattr(resampler, att)(**kwargs)

    def aggregate_column(col: str, att: str) -> pd.DataFrame:
        column = df[col].to_frame()
        if col == "event_value" and att == "sum":
            # Without any value, the sum is unknown, rather than 0
            return aggregate(column, att, min_count=1)
        if col != "event_value" or weights is None:
            return aggregate(column, att)
        return aggregate(column.mul(weights, axis=0), "sum") / aggregate(
            column.notna().mul(weights, axis=0), "sum"
        )

    df = pd.concat(
        [aggregate_column(col, att) for col, att in col_att_dict.items()],
        axis=1,
    ).set_index([belief_timing_col, "source", "cumulative_probability"], append=True)
    df.event_resolution = event_resolution
    return df


def _should_copy(session: Session, table: Table, frame: pd.DataFrame) -> bool:
    """Whether this batch of beliefs is worth streaming with COPY.

    COPY is PostgreSQL-only, so any other backend keeps the multi-row INSERT.
    """
    if len(frame) < COPY_THRESHOLD:
        return False
    bind = session.get_bind()
    if bind is None or bind.dialect.name != "postgresql":
        return False
    # A column the frame leaves out falls back to the table's own DEFAULT under COPY,
    # and a default declared in Python (as cumulative_probability's 0.5 is) never
    # reaches the table. INSERT fills those in itself, so let it.
    return not any(
        column.default is not None and column.name not in frame.columns
        for column in table.columns
    )


class _CsvRows(io.TextIOBase):
    """The frame's rows as CSV, rendered while the driver reads them.

    Only ``read`` is used: psycopg2's ``copy_expert`` pulls from it, and the psycopg 3
    branch pushes what it returns.
    """

    def __init__(self, frame: pd.DataFrame, columns: list[str]):
        frame = frame[columns]
        for column in columns:
            if isinstance(frame[column].dtype, pd.StringDtype):
                # A text column marks a missing value as NaN (pandas 3's default str dtype) or as pd.NA,
                # so turn both into None: in a text column, they stand for NULL rather than for a NaN float.
                frame = frame.assign(
                    **{
                        column: frame[column]
                        .astype(object)
                        .where(frame[column].notna(), None)
                    }
                )
        self._rows = frame.itertuples(index=False, name=None)
        self._buffer = io.StringIO()
        self._writer = csv.writer(self._buffer, lineterminator="\n")
        self._pending = ""

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> str:
        while size is None or size < 0 or len(self._pending) < size:
            self._buffer.seek(0)
            self._buffer.truncate(0)
            rows = list(islice(self._rows, 1000))
            if not rows:
                break
            self._writer.writerows(
                [_as_copy_value(value) for value in row] for row in rows
            )
            self._pending += self._buffer.getvalue()
        if size is None or size < 0:
            chunk, self._pending = self._pending, ""
            return chunk
        chunk, self._pending = self._pending[:size], self._pending[size:]
        return chunk

    def readline(self, size: int | None = -1) -> str:  # pragma: no cover
        raise io.UnsupportedOperation("_CsvRows is read-in-chunks only")


def _copy_frame(
    session: Session,
    table_name: str,
    columns: list[str],
    frame: pd.DataFrame,
) -> None:
    """Stream a frame into a PostgreSQL table with COPY, inside the session's transaction.

    The rows are written as CSV: PostgreSQL reads an unquoted empty field as NULL, and
    the csv module handles quoting and escaping, which hand-rolled text formatting
    tends to get wrong on exactly the values that are rare enough not to show up in
    testing.
    """
    reader = _CsvRows(frame, columns)

    quoted = ", ".join(f'"{c}"' for c in columns)
    # An explicit NULL marker, rather than CSV's default of an unquoted empty field,
    # which would make an empty string in a text column indistinguishable from NULL.
    # No column of a belief is text, but a table built on this mixin may well add one.
    # A text value that is itself "\\N" would come back as NULL, which is the same
    # corner COPY's own text format has always had.
    statement = (
        f'COPY "{table_name}" ({quoted}) FROM STDIN '
        f"WITH (FORMAT csv, NULL '{_COPY_NULL}')"
    )

    # Go through session.connection() so the COPY joins the session's transaction and
    # is rolled back with it.
    connection = session.connection()
    dialect = connection.dialect
    try:
        with connection.connection.driver_connection.cursor() as cursor:
            if hasattr(cursor, "copy_expert"):  # psycopg2
                cursor.copy_expert(statement, reader)
            else:  # psycopg 3
                with cursor.copy(statement) as copy:
                    while chunk := reader.read(_COPY_CHUNK_SIZE):
                        copy.write(chunk)
    except dialect.dbapi.Error as error:
        # Driving the cursor directly means SQLAlchemy never sees the failure, so a
        # unique violation would surface as a raw psycopg error rather than as
        # IntegrityError. Wrap it the way an ordinary execute would have.
        raise DBAPIError.instance(
            statement, None, error, dialect.dbapi.Error, dialect=dialect
        ) from error


def _as_copy_value(value):
    """Render one value the way PostgreSQL's CSV COPY parser expects it.

    Called once per cell, which is where most of a batch now goes: about 175,000
    calls for 29,000 beliefs, and roughly three quarters of the time spent building
    the payload. That is deliberate, and was measured rather than assumed. Converting
    column-wise instead and handing the frame to ``DataFrame.to_csv`` renders the same
    payload about 1.7x faster, but costs two things worth more than the time:

    - ``to_csv``'s ``na_rep`` cannot tell a missing value from a NaN, so a NaN event
      value would be written as the NULL marker and break on event_value's NOT NULL
      constraint, which is the regression this function's NaN branch exists to avoid.
    - ``to_csv`` renders the whole payload as one string, which is what _CsvRows was
      written to avoid holding for a batch of a million beliefs.

    Both are answerable -- special-case the float columns, chunk the frame -- but only
    by rebuilding column-wise what this does per value, and the whole batch would come
    out around 20% faster in return.
    """
    if value is None or value is pd.NaT or value is pd.NA:
        # The NULL marker, which is what a bound None was. An empty field is left to
        # mean an empty string, so a nullable text column can hold either.
        return _COPY_NULL
    if isinstance(value, float) and math.isnan(value):
        # Not NULL: a bound NaN went into a float column as NaN, and PostgreSQL's float
        # input accepts "NaN", so this path stores what the multi-row INSERT stored.
        # Leaving the field empty would instead break on a NOT NULL column such as
        # event_value.
        return "NaN"
    if isinstance(value, (pd.Timedelta, timedelta)):
        # An interval literal, rather than str(timedelta), whose "1 day, 2:00:00" form
        # PostgreSQL does not accept. Formatted as days and HH:MM:SS.ffffff via integer
        # division to preserve microsecond resolution and negative signs without
        # exceeding 32-bit integer limits on single interval fields in PostgreSQL <= 14 (#261).
        total_us = value // timedelta(microseconds=1)
        sign = "-" if total_us < 0 else ""
        days, rest = divmod(abs(total_us), 86_400_000_000)
        hours, rest = divmod(rest, 3_600_000_000)
        minutes, rest = divmod(rest, 60_000_000)
        seconds, micros = divmod(rest, 1_000_000)
        if days:
            return f"{sign}{days} days {sign}{hours:02d}:{minutes:02d}:{seconds:02d}.{micros:06d}"
        return f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}.{micros:06d}"
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value
