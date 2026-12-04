"""Long inputs of the nightly profile (idea 1.5): lengths beyond max_n, up to 2^16, on a few inputs."""

import numpy as np
import pytest
import scipy.signal as sg
from hypothesis import HealthCheck, given, settings
from hypothesis import seed as hseed

import dsp_props as dp
from dsp_props.api import Profile, lengthened
from dsp_props.generators import lengths, white_noise
from dsp_props.relations.equivalence import Equivalence

# Long phase only (one regular input per relation), up to 2^13 to keep the tests short.
LONG = Profile("long", 1, long_max_n=1 << 13, long_examples=20)

pytestmark = pytest.mark.full_examples  # the fast-profile cap would replace the profile


def test_only_nightly_has_long_inputs():
    assert dp.PROFILES["nightly"].long_max_n == 1 << 16
    assert dp.PROFILES["nightly"].long_examples == 20
    assert dp.PROFILES["fast"].long_max_n is None and dp.PROFILES["default"].long_max_n is None


def test_fault_beyond_max_n_found_and_shrunk():
    @dp.transform(inverse=np.fft.ifft, parseval=True)
    def fft_short_only(x):
        y = np.fft.fft(x)
        if len(x) > 1000:
            y[-1] = 0  # a code path of long inputs only
        return y

    assert dp.verify(fft_short_only, max_examples=200, raise_on_failure=False, seed=0).ok
    report = dp.verify(fft_short_only, profile=LONG, raise_on_failure=False, seed=0)
    assert "parseval" in report.long_checked
    failure = next(f for f in report.failures if f.relation == "parseval")
    assert 1000 < len(failure.example) <= 1025  # shrunk to the shortest long length that fails


def test_long_lengths_are_beyond_max_n():
    seen = []

    @dp.transform(kind="generic")
    def identity(x):
        seen.append(len(x))
        return np.array(x)

    report = dp.verify(identity, profile=LONG, seed=1)
    assert report.long_checked == ["linearity"]
    long = [n for n in seen if n > 512]
    assert long and max(long) <= 1 << 13
    assert "+20 inputs up to N=8192" in str(report)
    assert report.to_dict()["long_inputs"] == {"examples_per_relation": 20, "max_n": 1 << 13}


def test_declared_max_n_is_a_ceiling():
    seen = []

    @dp.transform(kind="generic", max_n=512)
    def identity(x):
        seen.append(len(x))
        return np.array(x)

    report = dp.verify(identity, profile=LONG, seed=1)
    assert report.long_checked == [] and max(seen) <= 512
    assert "long_inputs" not in report.to_dict()


def test_explicit_max_examples_replaces_the_profile():
    @dp.transform(kind="generic")
    def identity(x):
        return np.array(x)

    report = dp.verify(identity, profile=LONG, max_examples=3, seed=1)
    assert report.long_checked == []


def test_relations_without_long_inputs():
    b, a = sg.butter(2, 0.3)

    @dp.lti_filter(transfer=(b, a))
    def filt(x):
        return sg.lfilter(b, a, x)

    @dp.transform(inverse=np.fft.ifft)
    def fft(x):
        return np.fft.fft(x)

    assert "transfer function" not in dp.verify(filt, profile=LONG, seed=1).long_checked
    report = dp.verify(fft, profile=LONG, seed=1)
    assert "convolution theorem" not in report.long_checked  # O(N^2) direct convolution
    assert "linearity" in report.long_checked


def test_double_double_reference_is_capped(monkeypatch):
    import dsp_props.core.calibration as cal

    monkeypatch.setattr(cal, "longdouble_fft_is_extended", lambda: False)

    @dp.equivalent()
    @dp.transform(inverse=np.fft.ifft)
    def fft(x):
        return np.fft.fft(x)

    spec = fft.__dsp_props__
    assert spec.reference.max_n == cal.DOUBLEDOUBLE_MAX_N
    long = lengthened(Equivalence(), spec, 1 << 16)
    assert (long.min_n, long.max_n) == (513, cal.DOUBLEDOUBLE_MAX_N)


def test_family_members_are_lengthened():
    seen = []

    @dp.family(dp.generators.iir_coefficients(max_order=2))
    def lfilter(b, a):
        def f(x):
            seen.append(len(x))
            return sg.lfilter(b, a, x)

        return dp.lti_filter(transfer=(b, a))(f)

    report = dp.verify(lfilter, profile=LONG, relations=["linearity"], seed=1)
    assert report.long_checked == ["linearity"] and max(seen) > 512

    @dp.family(dp.generators.iir_coefficients(max_order=2))
    def bounded(b, a):
        return dp.lti_filter(transfer=(b, a), max_n=64)(lambda x: sg.lfilter(b, a, x))

    report = dp.verify(bounded, profile=LONG, relations=["linearity"], seed=1)
    assert report.ok and report.long_checked == []  # every member declares max_n: nothing to draw


def test_long_white_noise_is_noise():
    @hseed(0)
    @settings(max_examples=5, database=None, deadline=None, suppress_health_check=list(HealthCheck))
    @given(white_noise(1 << 14))
    def check(x):
        assert len(np.unique(x)) > len(x) // 2

    check()


def test_long_pathological_lengths():
    drawn = set()

    @hseed(0)
    @settings(max_examples=200, database=None, deadline=None, suppress_health_check=list(HealthCheck))
    @given(lengths(1 << 16, 513))
    def collect(n):
        assert 513 <= n <= 1 << 16
        drawn.add(n)

    collect()
    assert drawn & {32767, 32768, 32769, 65535, 65536}


def test_max_n_validation():
    with pytest.raises(ValueError, match="max_n"):
        dp.transform(max_n=0)
