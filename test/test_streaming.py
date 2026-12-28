"""Tests for module streaming (streaming sliced Wasserstein estimators)"""

# License: MIT License

import numpy as np
import pytest

import ot
from ot.streaming import (
    StreamingSlicedWasserstein,
    OneSidedStreamingSlicedWasserstein,
)
from ot._kll import KLL


def _reference_data(n, d, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randn(n, d)


# ---------------------------------------------------------------------------
# Vendored transcription of the reference implementation (StreamSW,
# arXiv:2505.06835, libs/kll.py + libs/streamsw.py + libs/sw.py). This is
# the parity arbiter for the port. The reference uses the global RNG; the
# transcription below draws from a seeded numpy.random.Generator instead,
# as required for deterministic comparison with the port.
# ---------------------------------------------------------------------------


class _RefCompactor(list):
    def __init__(self, alternate=True, rng=None):
        self.num_compaction = 0
        self.offset = 0
        self.alternate = alternate
        self.rng = rng

    def compact(self):
        if (self.num_compaction % 2 == 1) and self.alternate:
            self.offset = 1 - self.offset
        else:
            self.offset = int(self.rng.random() < 0.5)

        self.sort()

        last_item = None
        if (len(self) % 2 == 1):
            last_item = self.pop(-1)

        for i in range(self.offset, len(self), 2):
            yield self[i]

        self.clear()
        if last_item is not None:
            self.append(last_item)

        self.num_compaction += 1


class _RefKLL:
    def __init__(self, k, c=2.0 / 3.0, lazy=True, alternate=True, rng=None):
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if c <= 0.5 or c > 1.0:
            raise ValueError("c must larger than 0.5 and at most 1.0.")
        self.k = k
        self.c = c
        self.lazy = lazy
        self.alternate = alternate
        self.rng = rng
        self.compactors = []
        self.H = 0
        self.size = 0
        self.maxSize = 0
        self.grow()

    def grow(self):
        self.compactors.append(_RefCompactor(self.alternate, self.rng))
        self.H = len(self.compactors)
        self.maxSize = sum(self.capacity(height) for height in range(self.H))

    def capacity(self, height):
        depth = self.H - height - 1
        return int(np.ceil(self.c ** depth * self.k)) + 1

    def update(self, item):
        self.compactors[0].append(item)
        self.size += 1
        if self.size >= self.maxSize:
            self.compress()
            assert (self.size < self.maxSize)

    def update_batch(self, items):
        for item in items:
            self.update(item)

    def compress(self):
        for h in range(len(self.compactors)):
            if len(self.compactors[h]) >= self.capacity(h):
                if h + 1 >= self.H:
                    self.grow()
                self.compactors[h + 1].extend(self.compactors[h].compact())
                self.size = sum(len(c) for c in self.compactors)
                if (self.lazy):
                    break

    def empirical_distribution(self):
        supports = []
        weights = []
        for (h, items) in enumerate(self.compactors):
            supports.extend(item for item in items)
            weights.extend(2 ** h for item in items)
        return supports, weights


class _RefStreamSW:
    """Transcription of the reference StreamSW (numpy-only distance)."""

    def __init__(self, L, d, k, p=2, c=2.0 / 3.0, thetas=None, lazy=True,
                 alternate=True, seed=None):
        self.L = L
        self.d = d
        self.k = k
        self.c = c
        self.lazy = lazy
        self.p = p
        self.alternate = alternate
        self.rng = np.random.default_rng(seed)
        self.klls_mu = [_RefKLL(k=k, c=c, lazy=lazy, alternate=alternate,
                                rng=self.rng) for _ in range(L)]
        self.klls_nu = [_RefKLL(k=k, c=c, lazy=lazy, alternate=alternate,
                                rng=self.rng) for _ in range(L)]
        if thetas is None:
            self.theta = self.rng.standard_normal((L, d))
            self.theta = self.theta / np.sqrt(
                np.sum(self.theta ** 2, axis=1, keepdims=True))
        else:
            self.theta = thetas

    def update_mu(self, X):
        projected_X = np.dot(self.theta, X.T)  # Lxn
        for l in range(self.L):
            self.klls_mu[l].update_batch(projected_X[l])

    def update_nu(self, Y):
        projected_Y = np.dot(self.theta, Y.T)  # Lxn
        for l in range(self.L):
            self.klls_nu[l].update_batch(projected_Y[l])

    def compute_distance(self, X=None, Y=None):
        if X is not None:
            self.update_mu(X)
        if Y is not None:
            self.update_nu(Y)
        distances = []
        for l in range(self.L):
            supports_mu, weights_mu = self.klls_mu[l].empirical_distribution()
            supports_mu = np.array(supports_mu)
            weights_mu = np.array(weights_mu)
            weights_mu = weights_mu / np.sum(weights_mu)

            supports_nu, weights_nu = self.klls_nu[l].empirical_distribution()
            supports_nu = np.array(supports_nu)
            weights_nu = np.array(weights_nu)
            weights_nu = weights_nu / np.sum(weights_nu)

            distances.append(
                _ref_one_dimensional_wasserstein(
                    supports_mu, supports_nu, weights_mu, weights_nu, self.p
                )
            )
        return np.mean(distances) ** (1.0 / self.p)


class _RefOnesidedStreamSW(_RefStreamSW):
    def __init__(self, L, d, k, p=2, c=2.0 / 3.0, thetas=None, lazy=True,
                 alternate=True, seed=None):
        _RefStreamSW.__init__(self, L, d, k, p=p, c=c, thetas=thetas,
                              lazy=lazy, alternate=alternate, seed=seed)
        del self.klls_nu

    def update(self, X):
        projected_X = np.dot(self.theta, X.T)  # Lxn
        for l in range(self.L):
            self.klls_mu[l].update_batch(projected_X[l])

    def compute_distance(self, X, a, Y=None):
        if Y is not None:
            self.update(Y)
        projected_X = np.dot(self.theta, X.T)  # Lxn
        distances = []
        for l in range(self.L):
            supports_mu, weights_mu = self.klls_mu[l].empirical_distribution()
            supports_mu = np.array(supports_mu)
            weights_mu = np.array(weights_mu)
            weights_mu = weights_mu / np.sum(weights_mu)
            distances.append(
                _ref_one_dimensional_wasserstein(
                    supports_mu, projected_X[l], weights_mu, a, self.p
                )
            )
        return np.mean(distances) ** (1.0 / self.p)


def _ref_quantile_function(qs, cws, xs):
    n = xs.shape[0]
    idx = np.searchsorted(cws, qs, side="left")
    return xs[np.clip(idx, 0, n - 1)]


def _ref_one_dimensional_wasserstein(u_values, v_values, u_weights,
                                     v_weights, p=2):
    """Numpy transcription of the reference libs/sw.py quantile-based 1-D
    Wasserstein computation (returns W_p^p)."""
    u_sorter = np.argsort(u_values, kind="stable")
    u_values = u_values[u_sorter]
    u_weights = u_weights[u_sorter]

    v_sorter = np.argsort(v_values, kind="stable")
    v_values = v_values[v_sorter]
    v_weights = v_weights[v_sorter]

    u_cumweights = np.cumsum(u_weights)
    v_cumweights = np.cumsum(v_weights)

    qs = np.sort(np.concatenate((u_cumweights, v_cumweights)))
    u_quantiles = _ref_quantile_function(qs, u_cumweights, u_values)
    v_quantiles = _ref_quantile_function(qs, v_cumweights, v_values)

    qs = np.pad(qs, (1, 0))

    delta = qs[1:] - qs[:-1]
    diff_quantiles = np.abs(u_quantiles - v_quantiles)
    return np.sum(delta * np.power(diff_quantiles, p))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _make_streams(d=8, n=500, rounds=3, seed=0):
    """Several update rounds for each side of a two-sample stream."""
    rng = np.random.RandomState(seed)
    batches_mu = [rng.randn(n, d) for _ in range(rounds)]
    batches_nu = [rng.randn(n, d) for _ in range(rounds)]
    return batches_mu, batches_nu


def _feed(estimator, ref, batches_mu, batches_nu):
    for Xm, Yn in zip(batches_mu, batches_nu):
        estimator.update_mu(Xm)
        estimator.update_nu(Yn)
        ref.update_mu(Xm)
        ref.update_nu(Yn)


@pytest.mark.parametrize("L,k,p", [(8, 64, 2), (16, 128, 1)])
def test_streaming_parity_with_reference(L, k, p):
    """Decisive parity test: port vs vendored reference on fixed streams."""
    d, n, rounds, seed = 8, 500, 3, 42
    batches_mu, batches_nu = _make_streams(d=d, n=n, rounds=rounds, seed=seed)

    est = StreamingSlicedWasserstein(L=L, d=d, k=k, p=p, random_state=seed)
    ref = _RefStreamSW(L=L, d=d, k=k, p=p, seed=seed)
    _feed(est, ref, batches_mu, batches_nu)

    dist_port = est.compute_distance()
    dist_ref = ref.compute_distance()
    np.testing.assert_allclose(dist_port, dist_ref, rtol=1e-10, atol=1e-12)


def test_onesided_parity_with_reference():
    """Parity of the one-sided variant against the reference."""
    d, n, rounds, seed = 8, 500, 3, 42
    batches_mu, _ = _make_streams(d=d, n=n, rounds=rounds, seed=seed)
    rng = np.random.RandomState(123)
    X = rng.randn(n, d)
    a = np.ones(n) / n

    est = OneSidedStreamingSlicedWasserstein(
        L=8, d=d, k=64, p=2, random_state=seed)
    ref = _RefOnesidedStreamSW(L=8, d=d, k=64, p=2, seed=seed)
    for Xm in batches_mu:
        est.update(Xm)
        ref.update(Xm)

    np.testing.assert_allclose(
        est.compute_distance(X, a), ref.compute_distance(X, a),
        rtol=1e-10, atol=1e-12,
    )


def test_streaming_determinism():
    """Same random_state -> identical distances; different seed -> different."""
    d, n, seed = 8, 200, 7
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    Y = rng.randn(n, d) + 1.0

    est1 = StreamingSlicedWasserstein(L=8, d=d, k=64, random_state=seed)
    est2 = StreamingSlicedWasserstein(L=8, d=d, k=64, random_state=seed)
    est3 = StreamingSlicedWasserstein(L=8, d=d, k=64, random_state=seed + 1)

    for est in (est1, est2, est3):
        est.update_mu(X)
        est.update_nu(Y)

    d12 = est1.compute_distance()
    np.testing.assert_allclose(d12, est2.compute_distance())
    assert d12 != est3.compute_distance()

    # same seed also guarantees identical projections
    np.testing.assert_allclose(est1.theta, est2.theta)
    assert not np.allclose(est1.theta, est3.theta)


def test_kll_invariants():
    """Sketch invariants: size budget, capacity formula, weight semantics."""
    k, c = 64, 2.0 / 3.0
    kll = KLL(k=k, c=c, random_state=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    n = 20000
    kll.update_batch(rng.standard_normal(n))

    # size strictly below the capacity budget
    assert kll.size < kll.maxSize
    assert kll.size == sum(len(cmp_) for cmp_ in kll.compactors)
    # capacity formula matches ceil(c^(H-h-1) * k) + 1
    for h in range(kll.H):
        expected = int(np.ceil(c ** (kll.H - h - 1) * k)) + 1
        assert kll.capacity(h) == expected

    # empirical weights sum to the stream count weighted by 2^h
    supports, weights = kll.empirical_distribution()
    assert len(supports) == len(weights)
    expected_weight = sum(
        len(items) * 2 ** h
        for h, items in enumerate(kll.compactors)
    )
    assert sum(weights) == expected_weight
    # all values are tracked: rank at +inf recovers the (weighted) count
    total_weight = sum(weights)
    assert total_weight <= n
    assert kll.rank(float("inf")) == total_weight
    assert kll.rank(float("-inf")) == 0


def test_kll_validation_errors():
    with pytest.raises(ValueError):
        KLL(k=0)
    with pytest.raises(ValueError):
        KLL(k=10, c=0.5)
    with pytest.raises(ValueError):
        KLL(k=10, c=1.5)
    with pytest.raises(ValueError):
        StreamingSlicedWasserstein(L=8, d=4, k=-1)
    with pytest.raises(ValueError):
        StreamingSlicedWasserstein(L=8, d=4, k=10, c=0.4)
    with pytest.raises(ValueError):
        OneSidedStreamingSlicedWasserstein(L=8, d=4, k=0)
    with pytest.raises(ValueError):
        OneSidedStreamingSlicedWasserstein(L=8, d=4, k=10, c=1.1)


def test_streaming_convergence_sanity():
    """Distance grows with the mean shift, and larger k approaches the exact
    sliced Wasserstein distance (loose monotonicity check)."""
    n, d, L = 300, 8, 100
    rng = np.random.RandomState(0)
    X = rng.randn(n, d)
    Y_small = rng.randn(n, d)
    Y_large = Y_small + 3.0

    # fixed projections shared by the exact solver and both sketch sizes, so
    # only the sketch resolution varies between the comparisons
    theta = rng.randn(L, d)
    theta = theta / np.sqrt(np.sum(theta ** 2, axis=1, keepdims=True))

    # exact sliced Wasserstein on the same batches with the same directions
    # (pre-existing POT solver)
    exact_small = ot.sliced_wasserstein_distance(
        X, Y_small, n_projections=L, p=2, projections=theta.T)
    exact_large = ot.sliced_wasserstein_distance(
        X, Y_large, n_projections=L, p=2, projections=theta.T)
    assert exact_large > exact_small

    dists_small = {}
    dists_large = {}
    for k in (64, 1024):
        est_small = StreamingSlicedWasserstein(
            L=L, d=d, k=k, thetas=theta, random_state=0)
        est_small.update_mu(X)
        est_small.update_nu(Y_small)
        dists_small[k] = est_small.compute_distance()
        est_large = StreamingSlicedWasserstein(
            L=L, d=d, k=k, thetas=theta, random_state=0)
        est_large.update_mu(X)
        est_large.update_nu(Y_large)
        dists_large[k] = est_large.compute_distance()

    # monotonicity in the mean shift for both sketch sizes
    assert dists_large[64] > dists_small[64]
    assert dists_large[1024] > dists_small[1024]
    # larger k is closer to the exact distance (loose bound)
    assert abs(dists_large[1024] - exact_large) <= \
        abs(dists_large[64] - exact_large)
    assert abs(dists_small[1024] - exact_small) <= \
        abs(dists_small[64] - exact_small)


def test_port_uses_pot_1d_solver_equivalence():
    """POT's quantile-based 1-D Wasserstein equals the reference's
    hand-rolled implementation on the same supports/weights."""
    rng = np.random.default_rng(11)
    for trial in range(5):
        n_u = rng.integers(10, 100)
        n_v = rng.integers(10, 100)
        u = rng.standard_normal(n_u)
        v = rng.standard_normal(n_v) + rng.standard_normal()
        wu = rng.random(n_u)
        wu /= wu.sum()
        wv = rng.random(n_v)
        wv /= wv.sum()
        for p in (1, 2):
            pot_val = ot.wasserstein_1d(u, v, u_weights=wu, v_weights=wv, p=p)
            ref_val = _ref_one_dimensional_wasserstein(u, v, wu, wv, p)
            np.testing.assert_allclose(float(pot_val), ref_val, rtol=1e-10)


def test_streaming_torch_backend():
    """The estimators accept torch tensors (converted internally to numpy
    for the sketches) and give the same distances as numpy inputs."""
    torch = pytest.importorskip("torch")

    d, n, seed = 8, 200, 3
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    Y = rng.randn(n, d)
    a = np.full(n, 1.0 / n)

    # two-sided estimator fed torch tensors matches the numpy-fed one
    est_np = StreamingSlicedWasserstein(L=8, d=d, k=64, random_state=seed)
    est_np.update_mu(X)
    est_np.update_nu(Y)
    dist_np = est_np.compute_distance()

    est_t = StreamingSlicedWasserstein(L=8, d=d, k=64, random_state=seed)
    est_t.update_mu(torch.from_numpy(X))
    est_t.update_nu(torch.from_numpy(Y))
    dist_t = est_t.compute_distance()
    np.testing.assert_allclose(dist_np, dist_t)

    # same check for the one-sided estimator
    est_np_o = OneSidedStreamingSlicedWasserstein(
        L=8, d=d, k=64, random_state=seed)
    est_np_o.update(X)
    dist_np_o = est_np_o.compute_distance(Y, a)

    est_t_o = OneSidedStreamingSlicedWasserstein(
        L=8, d=d, k=64, random_state=seed)
    est_t_o.update(torch.from_numpy(X))
    dist_t_o = est_t_o.compute_distance(torch.from_numpy(Y),
                                        torch.from_numpy(a))
    np.testing.assert_allclose(dist_np_o, dist_t_o)


def test_streaming_identical_streams_zeroish_and_sizes():
    """Sanity: sizes report occupancy, reset clears sketches, same-stream
    distance is small."""
    d, n, seed = 4, 300, 5
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)

    est = StreamingSlicedWasserstein(L=4, d=d, k=32, random_state=seed)
    sizes_before = est.sizes()
    assert sizes_before == (0, 0)
    est.update_mu(X)
    est.update_nu(X.copy())
    sizes_after = est.sizes()
    assert sizes_after[0] > 0 and sizes_after[1] > 0

    dist = est.compute_distance()
    assert dist < 0.2  # same stream through both banks

    est.reset()
    assert est.sizes() == (0, 0)
