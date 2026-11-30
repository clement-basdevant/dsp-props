"""dsp-props: property-based testing for digital signal processing code."""

from . import core, generators, relations
from .api import (
    PROFILES,
    LTISpec,
    MultirateSpec,
    Profile,
    PropertyViolation,
    ReferenceSpec,
    Report,
    StreamingSpec,
    TransformSpec,
    equivalent,
    get_profile,
    lti_filter,
    resampler,
    set_profile,
    stateful,
    streaming,
    transform,
    verify,
)
from .array_api import array_api
from .core import calibrate
from .family import FamilySpec, family
from .regression import write_regression_tests
from .tolerances import PrecisionComparison, ToleranceFile

__version__ = "0.1.5"

__all__ = [
    "core",
    "generators",
    "relations",
    "transform",
    "equivalent",
    "ReferenceSpec",
    "calibrate",
    "array_api",
    "streaming",
    "lti_filter",
    "LTISpec",
    "resampler",
    "MultirateSpec",
    "stateful",
    "StreamingSpec",
    "verify",
    "Profile",
    "PROFILES",
    "get_profile",
    "set_profile",
    "Report",
    "TransformSpec",
    "PropertyViolation",
    "write_regression_tests",
    "family",
    "FamilySpec",
    "ToleranceFile",
    "PrecisionComparison",
]
