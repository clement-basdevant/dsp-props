"""Hypothesis alone, no dsp-props: tests of the functions of the rediscovery corpus.

Written under the protocol of docs/hypothesis-baseline.md ("Historical bugs"): the parameters drawn
are those of the dsp-props declaration of the same function (benchmarks/bugcorpus/corpus.py), the
properties are what the documentation states, the inputs are real floats in [-1, 1] and the
tolerance is fixed. Each ``tests_<function>(r)`` takes a ``bugcorpus.remote.Remote`` (the old
release runs in its own interpreter) and returns the test functions, ready to call.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from numpy.testing import assert_allclose

TOL = dict(rtol=1e-7, atol=1e-9)
SETTINGS = settings(max_examples=200, database=None, deadline=None)
amp = st.floats(-10, 10)


def signal(min_n=1, max_n=128):
    return st.integers(min_n, max_n).flatmap(lambda n: hnp.arrays(float, n, elements=st.floats(-1, 1)))


def pair(min_n=1, max_n=128):
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(*[hnp.arrays(float, n, elements=st.floats(-1, 1))] * 2))


def blocks(x, cuts):
    return np.split(x, sorted(c % (len(x) + 1) for c in cuts))


cut_lists = st.lists(st.integers(0, 128), max_size=8)


def linear(f, params, min_n=1):
    @SETTINGS
    @given(params, pair(min_n), amp)
    def test_linear(p, xy, a):
        x, y = xy
        assert_allclose(f(p, a * x + y), a * f(p, x) + f(p, y), **TOL)
    return test_linear


def round_trip(f, inv, params, min_n=1):
    @SETTINGS
    @given(params, signal(min_n))
    def test_round_trip(p, x):
        assert_allclose(inv(p, f(p, x), len(x)), x, **TOL)
    return test_round_trip


def tests_upfirdn(r):
    call = r.fn("lambda h, x, up, down: scipy.signal.upfirdn(h, x, up, down)", "upfirdn")
    params = st.tuples(hnp.arrays(float, st.integers(1, 16), elements=st.floats(-1, 1)),
                       st.integers(1, 8), st.integers(1, 8))
    f = lambda p, x: call(p[0], x, p[1], p[2])  # noqa: E731

    @SETTINGS
    @given(params, signal())
    def test_definition(p, x):
        h, up, down = p
        upsampled = np.zeros(len(x) * up)
        upsampled[::up] = x
        full = np.convolve(upsampled, h)[: (len(x) - 1) * up + len(h)]
        assert_allclose(f(p, x), full[::down], **TOL)
    return [linear(f, params), test_definition]


def tests_decimate(r):
    r.setup("import scipy.signal as ss")
    call = r.fn(
        "lambda x, q, kind: ss.decimate(x, q, ftype=("
        "    kind if kind in ('iir', 'fir') else"
        "    ss.dlti(ss.firwin(10 * q + 1, 0.8 / q), [1.0]) if kind == 'dlti-fir' else"
        "    ss.dlti(*ss.cheby1(8, 0.05, 0.8 / q, output='zpk'))), zero_phase=False)", "decimate")
    params = st.tuples(st.integers(2, 8), st.sampled_from(["iir", "fir", "dlti-fir", "dlti-iir"]))
    f = lambda p, x: call(x, *p)  # noqa: E731

    @SETTINGS
    @given(params, pair(), st.integers(0, 128))
    def test_length_and_causality(p, xy, k):
        x, y = xy
        out = f(p, x)
        assert out.shape == (-(-len(x) // p[0]),)
        k = min(k, len(x)) // p[0] * p[0]
        assert_allclose(f(p, np.r_[x[:k], y[k:]])[: k // p[0]], out[: k // p[0]], **TOL)

    @SETTINGS
    @given(params, st.integers(256, 512), st.floats(-1, 1))
    def test_dc_gain(p, n, c):
        out = f(p, np.full(n, c))
        assert_allclose(out[len(out) // 2:], c, rtol=0.02, atol=1e-9)
    return [linear(f, params), test_length_and_causality, test_dc_gain]


def tests_dst(r):
    fwd = r.fn("lambda x, t, norm: scipy.fft.dst(x, type=t, norm=norm)", "dst")
    inv = r.fn("lambda X, t, norm: scipy.fft.idst(X, type=t, norm=norm)", "idst")
    params = st.tuples(st.sampled_from([1, 2, 3, 4]), st.sampled_from([None, "ortho"]))
    f = lambda p, x: fwd(x, *p)  # noqa: E731

    @SETTINGS
    @given(params, signal(min_n=2))
    def test_orthonormal(p, x):
        if p[1] == "ortho":
            assert_allclose(np.linalg.norm(f(p, x)), np.linalg.norm(x), **TOL)
    return [linear(f, params, min_n=2), round_trip(f, lambda p, X, n: inv(X, *p), params, min_n=2), test_orthonormal]


def tests_fht(r):
    fwd = r.fn("lambda a, dln, mu: scipy.fft.fht(a, dln, mu)", "fht")
    inv = r.fn("lambda A, dln, mu: scipy.fft.ifht(A, dln, mu)", "ifht")
    params = st.tuples(st.sampled_from([0.01, 0.05, 0.1]), st.sampled_from([0.0, 0.5, 1.0, 2.0]))
    f = lambda p, a: fwd(a, *p)  # noqa: E731
    return [linear(f, params), round_trip(f, lambda p, A, n: inv(A, *p), params)]


def tests_resample(r):
    call = r.fn("lambda x, num: scipy.signal.resample(x, num)", "resample")
    params = st.sampled_from([2, 3, 4])
    f = lambda L, x: call(x, L * len(x))  # noqa: E731

    @SETTINGS
    @given(params, signal())
    def test_interpolates(L, x):
        assert_allclose(f(L, x)[::L], x, **TOL)
    return [linear(f, params), round_trip(f, lambda L, y, n: call(y, n), params), test_interpolates]


def stable_polynomial(max_order):
    """Monic polynomial with real roots in (-0.9, 0.9): a stable denominator."""
    return st.lists(st.floats(-0.9, 0.9), max_size=max_order).map(lambda roots: np.poly(roots) if roots else np.ones(1))


def streaming(process, init, params):
    @SETTINGS
    @given(params, signal(), cut_lists)
    def test_blocks(p, x, cuts):
        whole, _ = process(p, x, init(p))
        z, parts = init(p), []
        for b in blocks(x, cuts):
            y, z = process(p, b, z)
            parts.append(y)
        assert_allclose(np.concatenate(parts), whole, **TOL)
    return test_blocks


def tests_lfilter(r):
    call = r.fn("lambda b, a, x, zi: scipy.signal.lfilter(b, a, x, zi=zi)", "lfilter")
    params = st.tuples(hnp.arrays(float, st.integers(1, 5), elements=st.floats(-1, 1)), stable_polynomial(4))
    process = lambda p, x, z: call(p[0], p[1], x, z)  # noqa: E731
    init = lambda p: np.zeros(max(len(p[0]), len(p[1])) - 1)  # noqa: E731
    return [streaming(process, init, params)]


def tests_sosfilt(r):
    call = r.fn("lambda sos, x, zi: scipy.signal.sosfilt(sos, x, zi=zi)", "sosfilt")
    section = st.tuples(hnp.arrays(float, 3, elements=st.floats(-1, 1)), stable_polynomial(2)).map(
        lambda ba: np.r_[ba[0], np.pad(ba[1], (0, 3 - len(ba[1])))])
    params = st.lists(section, min_size=1, max_size=3).map(np.array)
    process = lambda sos, x, z: call(sos, x, z)  # noqa: E731
    return [streaming(process, lambda sos: np.zeros((len(sos), 2)), params)]


def tests_short_time_fft(r):
    r.setup("import scipy.signal as ss")
    fwd = r.fn("lambda x, m, hop: ss.ShortTimeFFT(ss.windows.hann(m, sym=False), hop, fs=1.0).stft(x)", "stft")
    inv = r.fn("lambda S, m, hop, n: ss.ShortTimeFFT(ss.windows.hann(m, sym=False), hop, fs=1.0).istft(S, k1=n)",
               "istft")
    params = st.integers(4, 32).flatmap(lambda m: st.tuples(st.just(m), st.integers(1, m // 2)))
    f = lambda p, x: fwd(x, *p)  # noqa: E731
    return [linear(f, params, min_n=16), round_trip(f, lambda p, S, n: inv(S, *p, n), params, min_n=16)]


def tests_librosa_stft(r):
    fwd = r.fn("lambda y, n_fft, hop: __import__('librosa').stft(y, n_fft=n_fft, hop_length=hop,"
               " dtype=np.complex128)", "stft")
    inv = r.fn("lambda D, hop, n: __import__('librosa').istft(D, hop_length=hop, length=n, dtype=np.float64)",
               "istft")
    params = st.integers(2, 32).flatmap(lambda k: st.tuples(st.just(2 * k), st.integers(1, k // 2)))
    f = lambda p, y: fwd(y, *p)  # noqa: E731
    return [linear(f, params, min_n=64), round_trip(f, lambda p, D, n: inv(D, p[1], n), params, min_n=64)]


COEFS = st.sampled_from([0.0, 0.5, 0.9, 0.97, 1.0])


def tests_preemphasis(r):
    one = r.fn("lambda y, c: __import__('librosa').effects.preemphasis(y, coef=c)", "preemphasis")
    block = r.fn("lambda y, c, zi: __import__('librosa').effects.preemphasis(y, coef=c, zi=zi, return_zf=True)",
                 "preemphasis_block")

    @SETTINGS
    @given(COEFS, signal(min_n=2))
    def test_definition(c, x):
        assert_allclose(one(x, c)[1:], x[1:] - c * x[:-1], **TOL)  # y[0] depends on the default zi
    return [linear(lambda c, x: one(x, c), COEFS, min_n=2), test_definition,
            streaming(lambda c, x, z: block(x, c, z), lambda c: np.zeros(1), COEFS)]


def tests_deemphasis(r):
    de = r.fn("lambda y, c: __import__('librosa').effects.deemphasis(y, coef=c)", "deemphasis")
    pre = r.fn("lambda y, c: __import__('librosa').effects.preemphasis(y, coef=c)", "preemphasis")
    params = st.sampled_from([0.0, 0.5, 0.9, 0.97])

    @SETTINGS
    @given(params, signal(min_n=2))
    def test_input_unchanged(c, x):
        copy = x.copy()
        de(x, c)
        assert_allclose(x, copy, rtol=0, atol=0)
    f = lambda c, y: de(y, c)  # noqa: E731
    return [linear(f, params, min_n=2), round_trip(f, lambda c, y, n: pre(y, c), params, min_n=2), test_input_unchanged]


TESTS = {
    "upfirdn": tests_upfirdn, "decimate": tests_decimate, "dst": tests_dst, "fht": tests_fht,
    "resample": tests_resample, "lfilter": tests_lfilter, "sosfilt": tests_sosfilt,
    "ShortTimeFFT": tests_short_time_fft, "librosa.stft": tests_librosa_stft,
    "preemphasis": tests_preemphasis, "deemphasis": tests_deemphasis,
}
