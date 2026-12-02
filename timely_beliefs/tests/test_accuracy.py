from datetime import datetime, timedelta
from statistics import NormalDist

import numpy as np
import pytest
from pytz import utc

from timely_beliefs import BeliefsDataFrame, BeliefSource, Sensor, TimedBelief
from timely_beliefs.beliefs.probabilistic_utils import (
    crps_ensemble,
    interpret_complete_cdf,
    partial_cdf,
)
from timely_beliefs.examples import get_example_df
from timely_beliefs.tests.utils import equal_lists


def test_setting_reference():
    """Set a column with reference values."""

    # Deterministic reference values
    example_df = get_example_df()
    df = example_df.set_reference_values(
        reference_source=example_df.lineage.sources[0],
        return_reference_type="mean",
    )
    assert isinstance(df, BeliefsDataFrame)  # Check if type is maintained
    assert df.sensor == example_df.sensor  # Check if sensor is kept
    assert equal_lists(
        df["reference_value"].values, [100] * 10 + [200] * 10 + [300] * 10 + [400] * 10
    )
    assert df.index.names == example_df.index.names

    # Probabilistic reference values
    df = example_df.set_reference_values(
        reference_source=example_df.lineage.sources[0],
        return_reference_type="full",
    )
    assert equal_lists(df["reference_value"].head(6).values, [99, 100, 101] * 2)

    # Todo: Test event with missing reference belief


def test_mae():
    """For deterministic forecasts, our scoring rule (continuous ranked probability score) should equal the mean
    absolute error."""
    df = get_example_df().xs(0.5, level="cumulative_probability", drop_level=False)
    mae = df.rolling_viewpoint_accuracy(
        timedelta(days=2, hours=9), reference_source=df.lineage.sources[0]
    )["mae"]
    assert (mae.values == np.array([0, (100 + 200 + 300 + 400) / 4])).all()
    mae = df.rolling_viewpoint_accuracy(
        timedelta(days=2, hours=10), reference_source=df.lineage.sources[0]
    )["mae"]
    assert (
        mae.values == np.array([0, (200 + 300 + 400) / 3])
    ).all()  # No forecast yet for the first event
    mae = df.rolling_viewpoint_accuracy(
        timedelta(days=2, hours=10), reference_source=df.lineage.sources[1]
    )["mae"]
    assert (
        mae.values == np.array([(200 + 300 + 400) / 3, 0])
    ).all()  # Same error, but by the other source
    mae = df.fixed_viewpoint_accuracy(
        datetime(2000, 1, 2, tzinfo=utc), reference_source=df.lineage.sources[0]
    )["mae"]
    assert (mae.values == np.array([0, (100 + 200 + 300 + 400) / 4])).all()
    mae = df.fixed_viewpoint_accuracy(
        datetime(2000, 1, 1, tzinfo=utc), reference_source=df.lineage.sources[0]
    )["mae"]
    assert (mae.values == np.array([0, (100 + 200 + 300 + 400) / 4])).all()
    mae = df.accuracy(timedelta(days=2, hours=9))["mae"]
    assert (mae.values == np.zeros(2)).all()
    mae = df.accuracy(datetime(2000, 1, 2, tzinfo=utc))["mae"]
    assert (mae.values == np.zeros(2)).all()


def test_crps():
    """For probabilistic forecasts, our scoring rule (continuous ranked probability score) tells more than just whether
    you got the expected value right."""
    df = get_example_df()
    crps = df.rolling_viewpoint_accuracy(
        timedelta(days=2, hours=9), reference_source=df.lineage.sources[0]
    )["mae"]
    assert (
        crps[df.lineage.sources[0]] > 0
    )  # Expected value was exactly right, but source 1 still forecast probabilistically
    assert (
        crps[df.lineage.sources[0]] == (0.1587 * 9 + 0.5 * 9) / 4
    )  # Actually, only the first out of 4 forecasts was off
    assert (
        125 < crps[df.lineage.sources[1]] < 250
    )  # Expected value was wrong by 250, but source 2 still forecast about 50% right


@pytest.mark.parametrize(
    "observation, values, probabilities, expected",
    [
        # A single member scores its absolute error.
        (3, [5], None, 2),
        # E|X - x| = 0.5 and E|X - X'| = 0.5, so the score is 0.5 - 0.25.
        (0, [0, 1], None, 0.25),
        # E|X - x| = 0.75 and E|X - X'| = 2 * 0.25 * 0.75, so the score is 0.75 - 0.1875.
        (0, [0, 1], [0.25, 0.75], 0.5625),
        # Probabilities are normalized, so only their ratio matters.
        (0, [0, 1], [1, 3], 0.5625),
    ],
)
def test_crps_ensemble(observation, values, probabilities, expected):
    """Check the CRPS of small ensembles against scores worked out by hand."""
    assert crps_ensemble(observation, values, probabilities) == pytest.approx(expected)


def test_interpret_complete_cdf_as_normal():
    """Fit a normal distribution through two points on its CDF: one standard deviation below the mean, and the mean."""
    (distribution,) = interpret_complete_cdf(
        [[NormalDist().cdf(-1), 0.5]], [[90, 100]], distribution="normal"
    )
    assert distribution.getMean()[0] == pytest.approx(100)
    assert distribution.getStandardDeviation()[0] == pytest.approx(10)


def test_interpret_complete_cdf_as_normal_needs_inner_probabilities():
    """A cumulative probability of 0 or 1 lies at an infinite distance from the mean, so it cannot pin down a normal distribution."""
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        interpret_complete_cdf([[0.5, 1]], [[100, 110]], distribution="normal")


def test_partial_cdf():

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.5, 1]), np.array([10, 20, 30]), (0, 0.2)
    )
    assert (cdf_p == np.array([0.5, 1])).all()
    assert (cdf_v == np.array([10, 20])).all()

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1587, 0.5, 1]), np.array([10, 20, 30]), (0, 0.1587)
    )
    assert (cdf_p == np.array([1])).all()
    assert (cdf_v == np.array([10])).all()

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0.2, 0.7)
    )
    assert equal_lists(cdf_p, [0.2, 0.6, 1])
    assert equal_lists(cdf_v, [20, 30, 40])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0.2, 0.5)
    )
    assert equal_lists(cdf_p, [1 / 3, 1])
    assert equal_lists(cdf_v, [20, 30])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0.3, 0.7)
    )
    assert equal_lists(cdf_p, [0.5, 1])
    assert equal_lists(cdf_v, [30, 40])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0.5, 1)
    )
    assert equal_lists(cdf_p, [1])
    assert equal_lists(cdf_v, [40])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0.4, 1)
    )
    assert equal_lists(cdf_p, [1 / 6, 1])
    assert equal_lists(cdf_v, [30, 40])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0, 0.3)
    )
    assert equal_lists(cdf_p, [1 / 3, 1])
    assert equal_lists(cdf_v, [10, 20])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0, 0.2)
    )
    assert equal_lists(cdf_p, [0.5, 1])
    assert equal_lists(cdf_v, [10, 20])

    cdf_p, cdf_v = partial_cdf(
        np.array([0.1, 0.3, 0.5, 1]), np.array([10, 20, 30, 40]), (0, 0.1)
    )
    assert equal_lists(cdf_p, [1])
    assert equal_lists(cdf_v, [10])


@pytest.mark.parametrize(
    "references, forecasts, expected_mae, expected_mape, expected_wape, expected_ref",
    [
        ([-100.0, -100.0], [-50.0, -50.0], 50.0, 0.5, 0.5, -100.0),
        ([-100.0, 100.0], [-50.0, 50.0], 50.0, 0.5, 0.5, 0.0),
        ([-100.0, 300.0], [-50.0, 200.0], 75.0, 5 / 12, 0.375, 100.0),
        ([300.0, 100.0], [np.nan, 50.0], 50.0, 0.5, 0.5, 200.0),
    ],
)
def test_mape_and_wape_with_signed_or_partial_references(
    references, forecasts, expected_mae, expected_mape, expected_wape, expected_ref
):
    """MAPE and WAPE should divide by absolute reference values over scored events."""
    sensor = Sensor("price", event_resolution=timedelta(hours=1))
    truth_source = BeliefSource("actual")
    forecast_source = BeliefSource("forecast")
    t0 = datetime(2024, 1, 1, 0, tzinfo=utc)

    beliefs = []
    for i, (ref_val, fcst_val) in enumerate(zip(references, forecasts, strict=True)):
        event_start = t0 + timedelta(hours=i)
        beliefs.append(
            TimedBelief(
                sensor,
                truth_source,
                ref_val,
                event_start=event_start,
                belief_horizon=timedelta(0),
            )
        )
        beliefs.append(
            TimedBelief(
                sensor,
                forecast_source,
                fcst_val,
                event_start=event_start,
                belief_horizon=timedelta(hours=1),
            )
        )

    df = BeliefsDataFrame(beliefs)
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1), reference_source=truth_source
    )
    assert isinstance(scores, BeliefsDataFrame)
    assert scores.sensor == sensor
    assert list(scores.columns) == ["reference_value", "mae", "mape", "wape"]
    row = scores.loc[forecast_source]
    assert row["mae"] == pytest.approx(expected_mae)
    assert row["mape"] == pytest.approx(expected_mape)
    assert row["wape"] == pytest.approx(expected_wape)
    assert row["reference_value"] == pytest.approx(expected_ref)


def _frame_with_truth_and_forecasts(
    references: list[float], forecasts: dict[str, list]
) -> tuple[BeliefsDataFrame, dict[str, BeliefSource]]:
    """Build a frame with hourly observations by an "actual" source, and forecasts by other sources made 1 hour ahead.

    Each forecast is either a number (deterministic), a list of (cumulative probability, value) tuples
    (probabilistic) or NaN (missing).
    """
    sensor = Sensor("price", event_resolution=timedelta(hours=1))
    sources = {name: BeliefSource(name) for name in ["actual", *forecasts]}
    t0 = datetime(2024, 1, 1, 0, tzinfo=utc)
    beliefs = []
    for i, ref_val in enumerate(references):
        event_start = t0 + timedelta(hours=i)
        beliefs.append(
            TimedBelief(
                sensor,
                sources["actual"],
                ref_val,
                event_start=event_start,
                belief_horizon=timedelta(0),
            )
        )
        for name, values in forecasts.items():
            value = values[i]
            if isinstance(value, list):
                for cp, v in value:
                    beliefs.append(
                        TimedBelief(
                            sensor,
                            sources[name],
                            v,
                            event_start=event_start,
                            belief_horizon=timedelta(hours=1),
                            cumulative_probability=cp,
                        )
                    )
            else:
                beliefs.append(
                    TimedBelief(
                        sensor,
                        sources[name],
                        value,
                        event_start=event_start,
                        belief_horizon=timedelta(hours=1),
                    )
                )
    return BeliefsDataFrame(beliefs), sources


def test_crps_skill_score_is_only_added_with_a_baseline():
    """Without a baseline source, the accuracy scores stay as they were."""
    df, sources = _frame_with_truth_and_forecasts(
        [100.0, 200.0], {"model": [90.0, 220.0], "baseline": [80.0, 160.0]}
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1), reference_source=sources["actual"]
    )
    assert list(scores.columns) == ["reference_value", "mae", "mape", "wape"]
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1), reference_source=sources["actual"], lite_metrics=True
    )
    assert list(scores.columns) == ["reference_value", "mae"]


@pytest.mark.parametrize("lite_metrics", [False, True])
def test_crps_skill_score_deterministic(lite_metrics):
    """For deterministic forecasts, the skill score is 1 - MAE / MAE_baseline, and the baseline itself scores 0."""
    df, sources = _frame_with_truth_and_forecasts(
        [100.0, 200.0, 300.0],
        {"model": [90.0, 220.0, 300.0], "baseline": [80.0, 160.0, 330.0]},
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1),
        reference_source=sources["actual"],
        baseline_source=sources["baseline"],
        lite_metrics=lite_metrics,
    )
    assert scores.columns[-1] == "crpss"
    assert scores.loc[sources["model"], "mae"] == pytest.approx(10)
    assert scores.loc[sources["baseline"], "mae"] == pytest.approx(30)
    assert scores.loc[sources["model"], "crpss"] == pytest.approx(1 - 10 / 30)
    assert scores.loc[sources["baseline"], "crpss"] == 0
    # The observations were not yet known 1 hour ahead, so there is nothing to compare them with
    assert np.isnan(scores.loc[sources["actual"], "crpss"])

    # The same scores come out of the other accuracy methods
    for other_scores in (
        df.fixed_viewpoint_accuracy(
            datetime(2024, 1, 1, 2, tzinfo=utc),
            reference_source=sources["actual"],
            baseline_source=sources["baseline"],
            lite_metrics=lite_metrics,
        ),
        df.accuracy(
            timedelta(hours=1),
            reference_source=sources["actual"],
            baseline_source=sources["baseline"],
            lite_metrics=lite_metrics,
        ),
    ):
        assert other_scores.loc[sources["model"], "crpss"] == pytest.approx(1 - 10 / 30)
    by_horizon = df.accuracy(
        reference_source=sources["actual"], baseline_source=sources["baseline"]
    )
    assert by_horizon.loc[
        (timedelta(hours=1), sources["model"]), "crpss"
    ] == pytest.approx(1 - 10 / 30)


def test_crps_skill_score_with_references_near_zero():
    """References near zero (and of mixed sign) make MAPE and WAPE explode, but leave the skill score meaningful."""
    df, sources = _frame_with_truth_and_forecasts(
        [0.001, -0.002, 0.0, 0.003],
        {
            "model": [1.001, -1.002, 1.0, -0.997],
            "baseline": [2.001, -2.002, -2.0, 2.003],
        },
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1),
        reference_source=sources["actual"],
        baseline_source=sources["baseline"],
    )
    assert scores.loc[sources["model"], "mae"] == pytest.approx(1)
    assert scores.loc[sources["model"], "wape"] > 100
    assert scores.loc[sources["model"], "crpss"] == pytest.approx(0.5)
    assert scores.loc[sources["baseline"], "crpss"] == 0


def test_crps_skill_score_probabilistic():
    """For probabilistic forecasts, the skill score compares CRPS values,
    so a sharper forecast around the truth beats a wider one with the same median."""
    wide = [(0.1587, 80.0), (0.5, 100.0), (1, 120.0)]
    sharp = [(0.1587, 95.0), (0.5, 100.0), (1, 105.0)]
    df, sources = _frame_with_truth_and_forecasts(
        [100.0, 100.0], {"model": [sharp, sharp], "baseline": [wide, wide]}
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1),
        reference_source=sources["actual"],
        baseline_source=sources["baseline"],
    )
    model_crps = scores.loc[sources["model"], "mae"]
    baseline_crps = scores.loc[sources["baseline"], "mae"]
    assert 0 < model_crps < baseline_crps
    assert scores.loc[sources["model"], "crpss"] == pytest.approx(
        1 - model_crps / baseline_crps
    )
    assert scores.loc[sources["model"], "crpss"] == pytest.approx(0.75)
    assert scores.loc[sources["baseline"], "crpss"] == 0

    # A deterministic forecast that is always right beats any probabilistic baseline
    df, sources = _frame_with_truth_and_forecasts(
        [100.0, 100.0], {"model": [100.0, 100.0], "baseline": [wide, wide]}
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1),
        reference_source=sources["actual"],
        baseline_source=sources["baseline"],
    )
    assert scores.loc[sources["model"], "crpss"] == 1


def test_crps_skill_score_over_common_events():
    """Each source is compared with the baseline over the events scored for both."""
    df, sources = _frame_with_truth_and_forecasts(
        [100.0, 200.0, 300.0],
        {"model": [np.nan, 210.0, 310.0], "baseline": [400.0, 180.0, 280.0]},
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1),
        reference_source=sources["actual"],
        baseline_source=sources["baseline"],
    )
    # The baseline's large error on the first event does not count for the model, which skipped that event
    assert scores.loc[sources["model"], "crpss"] == pytest.approx(1 - 10 / 20)
    assert scores.loc[sources["baseline"], "crpss"] == 0


def test_crps_skill_score_with_a_perfect_baseline():
    """A perfect baseline (zero CRPS) leaves no room for skill, so the score is undefined."""
    df, sources = _frame_with_truth_and_forecasts(
        [100.0, 200.0], {"model": [90.0, 200.0], "baseline": [100.0, 200.0]}
    )
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1),
        reference_source=sources["actual"],
        baseline_source=sources["baseline"],
    )
    assert np.isnan(scores.loc[sources["model"], "crpss"])
    assert np.isnan(scores.loc[sources["baseline"], "crpss"])


def test_crps_skill_score_needs_a_known_baseline_source():
    df, sources = _frame_with_truth_and_forecasts([100.0], {"model": [90.0]})
    with pytest.raises(ValueError, match="Baseline source"):
        df.rolling_viewpoint_accuracy(
            timedelta(hours=1),
            reference_source=sources["actual"],
            baseline_source=BeliefSource("unknown"),
        )
