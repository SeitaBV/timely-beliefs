import re
from datetime import datetime, timedelta

import pytest
from pytz import utc

from timely_beliefs import BeliefsDataFrame, BeliefSource, Sensor, TimedBelief
from timely_beliefs.examples import get_example_df


def test_chart_creation():
    """Create a chart JSON object with vega-lite specifications."""
    example_df = get_example_df()
    with pytest.raises(ValueError) as v:
        example_df.plot()
    assert "Must set reference source." in str(v.value)

    chart = example_df.plot(
        show_accuracy=False, reference_source=example_df.lineage.sources[0]
    )
    chart.to_dict()  # this should not fail
    chart = example_df.plot(
        show_accuracy=True, reference_source=example_df.lineage.sources[0]
    )
    chart.to_dict()


def _accuracy_layers(spec: dict) -> list[dict]:
    """Find the chart layers that compute the accuracy vs horizon (1-WAPE) on the fly."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if any(t.get("as") == "on_the_fly_wape" for t in node.get("transform", [])):
                found.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(spec)
    return found


def _vega_expr(expr: str):
    """Turn the few Vega expressions used by the accuracy layer into a Python function of a datum."""
    py = re.sub(r"datum\.(\w+)", r'd.get("\1")', expr)
    py = py.replace("isValid(", "_is_valid(").replace("null", "None")
    py = re.sub(r"^(.+?) \? (.+?) : (.+)$", r"(\2 if \1 else \3)", py)
    return lambda d: eval(
        py,
        {"_is_valid": lambda x: x is not None and x == x, "abs": abs, "d": d},
    )


def _apply_accuracy_transforms(transforms: list[dict], data: list[dict]) -> list[dict]:
    """Apply the accuracy layer's transforms (as Vega does, selections left empty)."""
    rows = [dict(d) for d in data]
    for t in transforms:
        if "filter" in t:
            assert "selection" in t["filter"], t  # empty selections keep all rows
        elif "calculate" in t:
            f = _vega_expr(t["calculate"])
            for r in rows:
                r[t["as"]] = f(r)
        elif "joinaggregate" in t:
            groups = {}
            for r in rows:
                groups.setdefault(tuple(r[g] for g in t["groupby"]), []).append(r)
            for group in groups.values():
                for agg in t["joinaggregate"]:
                    assert agg["op"] == "mean", agg
                    # like Vega, mean ignores missing values
                    values = [
                        r.get(agg["field"])
                        for r in group
                        if r.get(agg["field"]) is not None
                        and r.get(agg["field"]) == r.get(agg["field"])
                    ]
                    for r in group:
                        r[agg["as"]] = sum(values) / len(values) if values else None
        else:
            raise NotImplementedError(t)
    return rows


@pytest.mark.parametrize(
    "prices",
    [
        [100.0, 120.0, 80.0, 60.0],
        [-100.0, -120.0, -80.0, -60.0],
        [-100.0, 120.0, -80.0, 90.0],
    ],
)
def test_chart_accuracy_with_signed_reference_values(prices):
    """The chart's accuracy (1-WAPE) should divide by absolute reference values, as compute_accuracy_scores does.

    The forecast is off by 10% of the (absolute) price per hour ahead, so its accuracy is 1 - 0.1 h, whatever the signs.
    """
    sensor = Sensor("price", event_resolution=timedelta(hours=1))
    truth_source = BeliefSource("actual")
    forecast_source = BeliefSource("forecast")
    t0 = datetime(2024, 1, 1, 0, tzinfo=utc)
    beliefs = []
    for i, price in enumerate(prices):
        for h in range(4):
            kwargs = dict(
                event_start=t0 + timedelta(hours=i), belief_horizon=timedelta(hours=h)
            )
            beliefs.append(TimedBelief(sensor, truth_source, price, **kwargs))
            beliefs.append(
                TimedBelief(sensor, forecast_source, price * (1 - 0.1 * h), **kwargs)
            )
    df = BeliefsDataFrame(beliefs)

    spec = df.plot(show_accuracy=True, reference_source=truth_source).to_dict()
    (data,) = spec["datasets"].values()
    layers = _accuracy_layers(spec)
    assert layers
    for layer in layers:
        rows = _apply_accuracy_transforms(layer["transform"], data)
        accuracy = {
            r["belief_horizon"]: r["accuracy"]
            for r in rows
            if r["source"] == str(forecast_source)
        }
        # intuitive forecast horizons: h hours before knowledge time is (h - 1) hours before the event (in minutes)
        for h in (1, 2, 3):
            table = df.rolling_viewpoint_accuracy(
                timedelta(hours=h), reference_source=truth_source
            ).loc[forecast_source]
            assert 1 - table["wape"] == pytest.approx(1 - 0.1 * h)
            assert accuracy[(h - 1) * 60.0] == pytest.approx(1 - 0.1 * h)


def test_chart_accuracy_with_probabilistic_reference_values():
    """The chart's accuracy (1-WAPE) should divide by the expected absolute reference value E|Y|,
    as compute_accuracy_scores does, also for a probabilistic reference straddling zero (with its median at 0).
    """
    sensor = Sensor("price", event_resolution=timedelta(hours=1))
    truth_source = BeliefSource("actual")
    forecast_source = BeliefSource("forecast")
    t0 = datetime(2024, 1, 1, 0, tzinfo=utc)
    reference = [(-100.0, 0.25), (0.0, 0.75), (100.0, 1.0)]
    beliefs = []
    for i in range(2):
        for h in range(3):
            kwargs = dict(
                event_start=t0 + timedelta(hours=i), belief_horizon=timedelta(hours=h)
            )
            for value, cp in reference:
                beliefs.append(
                    TimedBelief(
                        sensor, truth_source, value, cumulative_probability=cp, **kwargs
                    )
                )
            beliefs.append(TimedBelief(sensor, forecast_source, 10.0 * h, **kwargs))
    df = BeliefsDataFrame(beliefs)

    spec = df.plot(show_accuracy=True, reference_source=truth_source).to_dict()
    (data,) = spec["datasets"].values()
    layers = _accuracy_layers(spec)
    assert layers
    for layer in layers:
        rows = _apply_accuracy_transforms(layer["transform"], data)
        accuracy = {
            r["belief_horizon"]: r["accuracy"]
            for r in rows
            if r["source"] == str(forecast_source)
        }
        for h in (1, 2):
            table = df.rolling_viewpoint_accuracy(
                timedelta(hours=h), reference_source=truth_source
            ).loc[forecast_source]
            assert table["reference_value"] == 0  # the median would not do
            assert accuracy[(h - 1) * 60.0] == pytest.approx(1 - table["wape"])
