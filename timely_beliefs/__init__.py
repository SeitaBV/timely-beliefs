# isort: skip_file
# flake8: noqa

from timely_beliefs.nominal_duration import (  # isort:skip
    NominalDuration,
    format_iso_duration,
    parse_iso_duration,
)
from timely_beliefs.sensors.classes import DBSensor, Sensor, SensorDBMixin  # isort:skip
from timely_beliefs.sources.classes import (  # isort:skip
    BeliefSource,
    BeliefSourceDBMixin,
    DBBeliefSource,
)
from timely_beliefs.beliefs.classes import (
    BeliefsDataFrame,
    BeliefsSeries,
    DBTimedBelief,
    TimedBelief,
    TimedBeliefDBMixin,
)
from timely_beliefs.beliefs.utils import load_time_series, read_csv, propagate_beliefs
from timely_beliefs.examples import beliefs_data_frames


from importlib.metadata import PackageNotFoundError, version

# Our way to get the version relies on setuptools_scm.
try:
    __version__ = version("timely_beliefs")
except PackageNotFoundError:
    # package is not installed
    __version__ = "Unknown"
