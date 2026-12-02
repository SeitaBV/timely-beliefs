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


def _scores_against_probabilistic_reference(
    references, forecasts, lite_metrics=False
) -> BeliefsDataFrame:
    """Score forecasts against references, both given as one list of (value, cumulative probability) pairs per event."""
    sensor = Sensor("price", event_resolution=timedelta(hours=1))
    truth_source = BeliefSource("actual")
    forecast_source = BeliefSource("forecast")
    t0 = datetime(2024, 1, 1, 0, tzinfo=utc)

    beliefs = []
    for i, (reference, forecast) in enumerate(zip(references, forecasts, strict=True)):
        event_start = t0 + timedelta(hours=i)
        for source, distribution, horizon in (
            (truth_source, reference, timedelta(0)),
            (forecast_source, forecast, timedelta(hours=1)),
        ):
            for value, cp in distribution:
                beliefs.append(
                    TimedBelief(
                        sensor,
                        source,
                        value,
                        event_start=event_start,
                        belief_horizon=horizon,
                        cumulative_probability=cp,
                    )
                )
    df = BeliefsDataFrame(beliefs)
    scores = df.rolling_viewpoint_accuracy(
        timedelta(hours=1), reference_source=truth_source, lite_metrics=lite_metrics
    )
    return scores.loc[forecast_source]


# A reference distribution straddling zero, with its median at 0 and E|Y| = 0.25 * 100 + 0.5 * 0 + 0.25 * 100 = 50
STRADDLING = [(-100.0, 0.25), (0.0, 0.75), (100.0, 1.0)]
# A skewed reference distribution straddling zero, with its median at -10 and E|Y| = 0.5 * 10 + 0.5 * 200 = 105
SKEWED = [(-10.0, 0.5), (200.0, 1.0)]


@pytest.mark.parametrize(
    "references, forecasts, expected_mae, expected_mape, expected_wape, expected_ref",
    [
        # CRPS of 50 against the straddling reference is 0.25 * 150 + 0.5 * 50 + 0.25 * 50 = 75.
        # Dividing by |median| = 0 would leave MAPE and WAPE undefined; dividing by E|Y| = 50 gives 1.5.
        ([STRADDLING], [[(50.0, 0.5)]], 75.0, 1.5, 1.5, 0.0),
        # CRPS of 50 against the skewed reference is 0.5 * 60 + 0.5 * 150 = 105.
        # Dividing by |median| = 10 would give 10.5; dividing by E|Y| = 105 gives 1.
        ([SKEWED], [[(50.0, 0.5)]], 105.0, 1.0, 1.0, -10.0),
        # Mixed with a deterministic reference (|y| = 100, error 50):
        # MAPE is the mean of 1.5 and 0.5, WAPE is the mean CRPS (75 + 50) / 2 over the mean E|Y| (50 + 100) / 2.
        (
            [STRADDLING, [(100.0, 0.5)]],
            [[(50.0, 0.5)], [(50.0, 0.5)]],
            62.5,
            1.0,
            62.5 / 75,
            50.0,
        ),
        # Only scored events count towards the WAPE denominator (no forecast value for the second event).
        (
            [STRADDLING, SKEWED],
            [[(50.0, 0.5)], [(np.nan, 0.5)]],
            75.0,
            1.5,
            1.5,
            -5.0,
        ),
    ],
)
def test_mape_and_wape_with_probabilistic_references(
    references, forecasts, expected_mae, expected_mape, expected_wape, expected_ref
):
    """For probabilistic references, MAPE and WAPE should divide by the expected absolute reference value E|Y|.

    The reference_value column still holds the median of the reference.
    """
    row = _scores_against_probabilistic_reference(references, forecasts)
    assert list(row.index) == ["reference_value", "mae", "mape", "wape"]
    assert row["mae"] == pytest.approx(expected_mae)
    assert row["mape"] == pytest.approx(expected_mape)
    assert row["wape"] == pytest.approx(expected_wape)
    assert row["reference_value"] == pytest.approx(expected_ref)


@pytest.mark.parametrize(
    "references, expected_mae",
    [
        # A deterministic reference: E|Y| = |y| = 100
        ([(-100.0, 0.5)], 150.0),
        # A probabilistic reference that does not straddle zero: E|Y| = |E[Y]| = 100
        ([(-150.0, 0.5), (-50.0, 1.0)], 150.0),
    ],
)
def test_expected_absolute_reference_value_without_straddling(references, expected_mae):
    """Without straddling zero, E|Y| is the absolute value of the mean reference value."""
    row = _scores_against_probabilistic_reference([references], [[(50.0, 0.5)]])
    assert row["mae"] == pytest.approx(expected_mae)
    assert row["mape"] == pytest.approx(expected_mae / 100)
    assert row["wape"] == pytest.approx(expected_mae / 100)


def test_lite_metrics_return_the_wape_denominator():
    """With lite metrics, the WAPE denominator (mean E|Y| over scored events) is returned instead of MAPE and WAPE."""
    row = _scores_against_probabilistic_reference(
        [STRADDLING, [(100.0, 0.5)], SKEWED],
        [[(50.0, 0.5)], [(50.0, 0.5)], [(np.nan, 0.5)]],
        lite_metrics=True,
    )
    assert list(row.index) == ["reference_value", "mae", "abs_reference_value"]
    assert row["abs_reference_value"] == pytest.approx((50 + 100) / 2)
