# Metrics of probabilistic accuracy

## Table of contents

1. [Accuracy and error metrics](#accuracy-and-error-metrics)
1. [Probabilistic forecasts](#probabilistic-forecasts)
1. [Probabilistic reference](#probabilistic-reference)
1. [Skill score](#skill-score)
1. [References](#references)

## Accuracy and error metrics

To our knowledge, there is no standard metric for accuracy.
However, there are some standard metrics for what can be considered to be its opposite: error.
By default, we give back the Mean Absolute Error (MAE),
the Mean Absolute Percentage Error (MAPE)
and the Weighted Absolute Percentage Error (WAPE).
Each of these metrics is a representation of how wrong a belief is (believed to be),
with its convenience depending on use case.
For example, for intermittent demand time series (i.e. sparse data with lots of zero values) MAPE is not a useful metric.
For an intuitive representation of accuracy that works in many cases, we suggest to use:

    >>> df["accuracy"] = 1 - df["wape"]

With this definition:

- 100% accuracy denotes that all values are correct
- 50% accuracy denotes that, on average, the values are wrong by half of the absolute reference value
- 0% accuracy denotes that, on average, the values are wrong by exactly the absolute reference value (i.e. zeros or twice the reference value)
- negative accuracy denotes that, on average, the values are off-the-chart wrong (by more than the absolute reference value itself)

## Probabilistic forecasts

The previous metrics (MAE, MAPE and WAPE) are technically not defined for probabilistic beliefs.
However, there is a straightforward generalisation of MAE called the Continuous Ranked Probability Score (CRPS), which is used instead.
The other metrics follow by dividing over the absolute (deterministic) reference value.
For simplicity in usage of the `timely-beliefs` package,
the metrics names in the BeliefsDataFrame are the same regardless of whether the beliefs are deterministic or probabilistic.

## Probabilistic reference

It is possible that the reference itself is a probabilistic belief rather than a deterministic belief.
Our implementation of CRPS handles this case, too, by calculating the distance between the cumulative distribution functions of each forecast and reference [(Hans Hersbach, 2000)](#references).
As the denominator for calculating MAPE and WAPE, we use the expected absolute value of the probabilistic reference, E|Y| = Σ p<sub>i</sub> |y<sub>i</sub>|,
which generalises the absolute reference value |y| in the same way as the CRPS generalises the absolute error.
For a deterministic reference, it is simply |y|.
Unlike the absolute value of the reference's median, it does not vanish (or nearly vanish) for a reference distribution that straddles zero:
for example, -100, 0 or +100 with probabilities 25%, 50% and 25% gives E|Y| = 50, whereas its median is 0.
E|Y| is only zero if the whole reference distribution lies at zero.
The `reference_value` column still shows the reference's median.

## Skill score

MAPE and WAPE divide by the reference values, so they lose their meaning when the reference is near zero or changes sign
(as for prices, or the net load of a site with solar panels).
A scale-free alternative that does not divide by the reference is the skill score,
which instead compares the error of a forecast with the error of a baseline forecast.
Pass a baseline source to get the CRPS skill score (`crpss`) of each source with respect to that source:

    >>> df.rolling_viewpoint_accuracy(timedelta(hours=1), reference_source=actual, baseline_source=persistence)

With CRPS being the generalisation of MAE (see above), the CRPS skill score is defined as:

    crpss = 1 - CRPS / CRPS_baseline

With this definition:

- a skill of 1 denotes that all values are correct
- a skill of 0 denotes that the values are as good as those of the baseline (so the baseline itself scores 0)
- negative skill denotes that the values are worse than those of the baseline

Some notes:

- The `crpss` column is only added when a baseline source is given, so existing outputs stay the same.
- The baseline is a source in the same BeliefsDataFrame, scored like any other source (with the same reference and at the same viewpoint).
  Common choices for a baseline are a persistence forecast (the last observation known at the time of forecasting)
  or a climatological forecast (the distribution of past observations); add their beliefs to the frame under a source of their own.
- Each source is compared with the baseline over the events scored for both,
  and the skill is computed from the mean scores rather than as a mean of per-event ratios.
- If the baseline is perfect (its CRPS is zero), the skill score is undefined (NaN).

## References

- Hans Hersbach. [Decomposition of the Continuous Ranked Probability Score for Ensemble Prediction Systems](https://journals.ametsoc.org/doi/pdf/10.1175/1520-0434%282000%29015%3C0559%3ADOTCRP%3E2.0.CO%3B2) in Weather and Forecasting, Volume 15, No. 5, pages 559-570, 2000.
