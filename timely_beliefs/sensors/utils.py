from __future__ import annotations

from datetime import datetime, timedelta
from inspect import getfullargspec, getmembers, isfunction

import pandas as pd
from isodate import (
    ISO8601Error,
    datetime_isoformat,
    duration_isoformat,
    parse_datetime,
    parse_duration,
)

from timely_beliefs.nominal_duration import NominalDuration
from timely_beliefs.sensors.func_store import knowledge_horizons
from timely_beliefs.sensors.func_store.utils import (  # noqa F401; third parties may have historically imported datetime_x_days_ago_at_y_oclock from here
    datetime_x_days_ago_at_y_oclock,
)


def jsonify_time_dict(d: dict) -> dict:
    """Convert datetime and timedelta values in the dict to iso string format"""
    d2 = {}
    for k, v in d.items():
        if isinstance(v, datetime):
            d2[k] = datetime_isoformat(v)
        elif isinstance(v, timedelta):
            d2[k] = duration_isoformat(v)
        else:
            d2[k] = v
    return d2


def unjsonify_time_dict(d: dict) -> dict:
    """Convert datetime and timedelta values in the dict to iso string format"""
    d2 = {}
    for k, v in d.items():
        if isinstance(v, str):
            try:
                d2[k] = parse_duration(v)
            except ISO8601Error:
                try:
                    d2[k] = parse_datetime(v)
                except ISO8601Error:
                    d2[k] = v
        else:
            d2[k] = v
    return d2


# A dictionary with function specification (incl. Callable objects) supported in our function store, indexed by their function names.
FUNC_STORE: dict = {
    o[0]: {
        "fnc": o[1],
        "args": getfullargspec(o[1]).args,
    }
    for o in getmembers(knowledge_horizons, isfunction)
}


def eval_verified_knowledge_horizon_fnc(
    requested_fnc_name: str,
    par: dict,
    event_start: datetime | pd.DatetimeIndex | None = None,
    event_resolution: timedelta | pd.TimedeltaIndex | NominalDuration | None = None,
    get_bounds: bool = False,
) -> timedelta | tuple[timedelta, timedelta]:
    """Evaluate knowledge horizon function to return a knowledge horizon.
    Only function names that represent Callable objects in our function store can be evaluated.
    If get_bounds is True, a tuple is returned with bounds on the possible return value.

    An event resolution with calendar units is only supported to get bounds. Otherwise, pass its absolute duration for the given event start.

    Note that all knowledge horizons are anchored to the event start.
    Some knowledge horizon functions depend on the actual event start,
    while others depend only on the event resolution, or neither.
    """
    if get_bounds and isinstance(event_resolution, NominalDuration):
        # How long an event lasts depends on when it starts
        all_bounds = [
            eval_verified_knowledge_horizon_fnc(
                requested_fnc_name, par, event_start, duration, get_bounds=True
            )
            for duration in event_resolution.bounds()
        ]
        return min(low for low, _ in all_bounds), max(high for _, high in all_bounds)
    for verified_fnc_name, verified_fnc_specs in FUNC_STORE.items():
        verified_fnc = verified_fnc_specs["fnc"]
        if verified_fnc_name == requested_fnc_name:
            if {"event_start", "event_resolution"} < set(verified_fnc_specs["args"]):
                return verified_fnc(
                    event_start,
                    event_resolution,
                    **(unjsonify_time_dict(par)),
                    get_bounds=get_bounds,
                )
            elif "event_start" in verified_fnc_specs["args"]:
                # e.g. x_days_ago_at_y_oclock
                return verified_fnc(
                    event_start, **(unjsonify_time_dict(par)), get_bounds=get_bounds
                )
            elif "event_resolution" in verified_fnc_specs["args"]:
                # e.g. ex_post
                return verified_fnc(
                    event_resolution,
                    **(unjsonify_time_dict(par)),
                    get_bounds=get_bounds,
                )
            else:
                # e.g. ex_ante
                return verified_fnc(
                    **(unjsonify_time_dict(par)),
                    get_bounds=get_bounds,
                )
    raise Exception(
        "knowledge_horizon_fnc %s cannot be executed safely. Please register the function in the func_store."
        % requested_fnc_name
    )
