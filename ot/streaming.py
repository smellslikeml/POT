# -*- coding: utf-8 -*-
"""
Streaming sliced Wasserstein distance estimators.

This module implements the streaming sliced optimal transport estimator of
[21]_, in which the one-dimensional projections of two streams of samples
are summarized on-the-fly by KLL quantile sketches [20]_ instead of being
stored. Memory is bounded by the sketch (roughly :math:`O(L k \\log n)` for
:math:`L` projections of sketch size :math:`k`), regardless of the number of
samples seen so far.
"""

# Author: the POT authors
#
# License: MIT License

import numpy as np

from ._kll import KLL
from .lp import wasserstein_1d


def _check_generator(random_state):
    """Return a :class:`numpy.random.Generator` from a seed-like input.

    Accepts ``None``, an ``int``, a :class:`numpy.random.Generator`, or a
    :class:`numpy.random.RandomState` (whose bit stream is wrapped into a
    Generator-compatible interface for the ``random()`` and
    ``standard_normal()`` draws used here).
    """
    if random_state is None or random_state is np.random:
        return np.random.default_rng()
    if isinstance(random_state, (int, np.integer)):
        return np.random.default_rng(random_state)
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, np.random.RandomState):
        return random_state
    raise ValueError(
        "{} cannot be used to seed a numpy.random.Generator instance".format(
            random_state
        )
    )


class StreamingSlicedWasserstein:
    r"""
    Streaming estimator of the sliced Wasserstein distance between two
    sample streams [21]_.

    The distance between two distributions observed as *streams* of batches
    is estimated with :math:`L` random projections. For each projection the
    projected samples of both streams are summarized on-the-fly by a KLL
    quantile sketch [20]_ (no batch data is stored), and the distance is
    computed from the sketches' weighted empirical distributions: one 1-D
    Wasserstein distance per projection, averaged and rooted. Memory is
    bounded by the sketches, independently of the number of samples seen.

    .. warning::
        For reference parity, :meth:`compute_distance` accepts optional
        ``X``/``Y`` batches which are fed to the sketches **before**
        computing the distance: calling it with data has the side effect of
        updating the sketches. Use the explicit
        :meth:`update_mu`/:meth:`update_nu` then :meth:`compute_distance`
        (without arguments) pattern for a side-effect-free distance.

    Parameters
    ----------
    L : int
        Number of random projections.
    d : int
        Dimension of the samples.
    k : int
        Size parameter of each KLL sketch (must be positive); it controls
        the accuracy/memory trade-off of the estimator.
    p : float, optional
        Order of the Wasserstein distance (default is 2).
    c : float, optional
        KLL capacity shrink factor between levels, in :math:`]0.5, 1.0]`
        (default is 2/3).
    thetas : ndarray, shape (L, d), optional
        Projection matrix; if None, :math:`L` directions are drawn as
        standard normals and normalized to unit :math:`\ell_2` norm.
    lazy : bool, optional
        If True (default), the sketches compress at most one level per
        compaction.
    alternate : bool, optional
        If True (default), the sketch compaction offsets alternate
        deterministically instead of being drawn at random.
    random_state : int or numpy.random.Generator, optional
        Seed or generator driving both the projection draw and the sketch
        compaction randomness; two estimators built with the same
        ``random_state`` and fed the same batches return identical
        distances.

    Attributes
    ----------
    theta : ndarray, shape (L, d)
        Current projection matrix.
    klls_mu, klls_nu : list of KLL
        The two banks of :math:`L` KLL sketches summarizing each stream.

    References
    ----------
    .. [20] Karnin, Z., Lang, T., & Liberty, E. (2016). Optimal Quantile
            Approximation in Streams. IEEE 57th Annual Symposium on
            Foundations of Computer Science (FOCS).

    .. [21] Nguyen, K., Nguyen, T.-D., Ho, N. (2025). Streaming Sliced
            Optimal Transport. arXiv preprint arXiv:2505.06835.
    """

    def __init__(
        self,
        L,
        d,
        k,
        p=2,
        c=2.0 / 3.0,
        thetas=None,
        lazy=True,
        alternate=True,
        random_state=None,
    ):
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if c <= 0.5 or c > 1.0:
            raise ValueError("c must be larger than 0.5 and at most 1.0.")
        self.L = L
        self.d = d
        self.k = k
        self.c = c
        self.lazy = lazy
        self.p = p
        self.alternate = alternate
        self.random_state = _check_generator(random_state)
        self.klls_mu = [
            KLL(k=k, c=c, lazy=lazy, alternate=alternate,
                random_state=self.random_state)
            for _ in range(L)
        ]
        self.klls_nu = [
            KLL(k=k, c=c, lazy=lazy, alternate=alternate,
                random_state=self.random_state)
            for _ in range(L)
        ]
        if thetas is None:
            self.theta = self._draw_projections()
        else:
            self.theta = np.asarray(thetas, dtype=np.float64)

    def _draw_projections(self):
        theta = self.random_state.standard_normal((self.L, self.d))
        theta = theta / np.sqrt(
            np.sum(theta ** 2, axis=1, keepdims=True)
        )
        return theta

    def reset(self):
        """Re-initialize the sketch banks and redraw the projections."""
        self.klls_mu = [
            KLL(k=self.k, c=self.c, lazy=self.lazy, alternate=self.alternate,
                random_state=self.random_state)
            for _ in range(self.L)
        ]
        self.klls_nu = [
            KLL(k=self.k, c=self.c, lazy=self.lazy, alternate=self.alternate,
                random_state=self.random_state)
            for _ in range(self.L)
        ]
        self.theta = self._draw_projections()

    def sizes(self):
        """Current number of items stored in the :math:`\\mu` and
        :math:`\\nu` sketch banks, as a tuple."""
        return (
            sum(len(kll.items()) for kll in self.klls_mu),
            sum(len(kll.items()) for kll in self.klls_nu),
        )

    def update_mu(self, X):
        """Feed a batch ``X`` of shape ``(n, d)`` of the :math:`\\mu` stream
        into the :math:`\\mu` sketches."""
        X = np.asarray(X, dtype=np.float64)
        projected_X = np.dot(self.theta, X.T)  # (L, n)
        for l in range(self.L):
            self.klls_mu[l].update_batch(projected_X[l])

    def update_nu(self, Y):
        """Feed a batch ``Y`` of shape ``(n, d)`` of the :math:`\\nu` stream
        into the :math:`\\nu` sketches."""
        Y = np.asarray(Y, dtype=np.float64)
        projected_Y = np.dot(self.theta, Y.T)  # (L, n)
        for l in range(self.L):
            self.klls_nu[l].update_batch(projected_Y[l])

    def compute_distance(self, X=None, Y=None):
        """Compute the streaming sliced Wasserstein distance estimate.

        Parameters
        ----------
        X : ndarray, shape (n, d), optional
            Optional batch of the :math:`\\mu` stream, fed to the sketches
            before computing the distance (mutates the estimator).
        Y : ndarray, shape (n, d), optional
            Optional batch of the :math:`\\nu` stream, fed to the sketches
            before computing the distance (mutates the estimator).

        Returns
        -------
        float
            Estimate of :math:`W_p(\\mu, \\nu)`.
        """
        if X is not None:
            self.update_mu(X)
        if Y is not None:
            self.update_nu(Y)
        distances = np.empty(self.L)
        for l in range(self.L):
            supports_mu, weights_mu = self.klls_mu[l].empirical_distribution()
            weights_mu = np.asarray(weights_mu, dtype=np.float64)
            weights_mu = weights_mu / np.sum(weights_mu)
            supports_nu, weights_nu = self.klls_nu[l].empirical_distribution()
            weights_nu = np.asarray(weights_nu, dtype=np.float64)
            weights_nu = weights_nu / np.sum(weights_nu)
            # one 1-D Wasserstein per projection; POT's quantile-based
            # 1-D solver returns W_p^p for each column
            distances[l] = wasserstein_1d(
                np.asarray(supports_mu, dtype=np.float64),
                np.asarray(supports_nu, dtype=np.float64),
                u_weights=weights_mu,
                v_weights=weights_nu,
                p=self.p,
            )
        return float(np.mean(distances) ** (1.0 / self.p))


class OneSidedStreamingSlicedWasserstein:
    r"""
    One-sided streaming estimator of the sliced Wasserstein distance [21]_.

    Only the :math:`\mu` stream is summarized by a bank of :math:`L` KLL
    sketches [20]_; the distance is computed between the sketched empirical
    distribution and an explicit batch :math:`X` with weights ``a`` given at
    distance-computation time.

    Parameters
    ----------
    L : int
        Number of random projections.
    d : int
        Dimension of the samples.
    k : int
        Size parameter of each KLL sketch (must be positive).
    p : float, optional
        Order of the Wasserstein distance (default is 2).
    c : float, optional
        KLL capacity shrink factor between levels, in :math:`]0.5, 1.0]`
        (default is 2/3).
    thetas : ndarray, shape (L, d), optional
        Projection matrix; if None, drawn as standard normals normalized to
        unit :math:`\ell_2` norm.
    lazy : bool, optional
        If True (default), the sketches compress at most one level per
        compaction.
    alternate : bool, optional
        If True (default), the sketch compaction offsets alternate
        deterministically instead of being drawn at random.
    random_state : int or numpy.random.Generator, optional
        Seed or generator driving both the projection draw and the sketch
        compaction randomness.

    References
    ----------
    .. [20] Karnin, Z., Lang, T., & Liberty, E. (2016). Optimal Quantile
            Approximation in Streams. IEEE 57th Annual Symposium on
            Foundations of Computer Science (FOCS).

    .. [21] Nguyen, K., Nguyen, T.-D., Ho, N. (2025). Streaming Sliced
            Optimal Transport. arXiv preprint arXiv:2505.06835.
    """

    def __init__(
        self,
        L,
        d,
        k,
        p=2,
        c=2.0 / 3.0,
        thetas=None,
        lazy=True,
        alternate=True,
        random_state=None,
    ):
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if c <= 0.5 or c > 1.0:
            raise ValueError("c must be larger than 0.5 and at most 1.0.")
        self.L = L
        self.d = d
        self.k = k
        self.c = c
        self.lazy = lazy
        self.p = p
        self.alternate = alternate
        self.random_state = _check_generator(random_state)
        self.klls_mu = [
            KLL(k=k, c=c, lazy=lazy, alternate=alternate,
                random_state=self.random_state)
            for _ in range(L)
        ]
        if thetas is None:
            self.theta = self._draw_projections()
        else:
            self.theta = np.asarray(thetas, dtype=np.float64)

    def _draw_projections(self):
        theta = self.random_state.standard_normal((self.L, self.d))
        theta = theta / np.sqrt(
            np.sum(theta ** 2, axis=1, keepdims=True)
        )
        return theta

    def reset(self):
        """Re-initialize the sketch bank and redraw the projections."""
        self.klls_mu = [
            KLL(k=self.k, c=self.c, lazy=self.lazy, alternate=self.alternate,
                random_state=self.random_state)
            for _ in range(self.L)
        ]
        self.theta = self._draw_projections()

    def sizes(self):
        """Current number of items stored in the :math:`\\mu` sketch bank."""
        return sum(len(kll.items()) for kll in self.klls_mu)

    def update(self, X):
        """Feed a batch ``X`` of shape ``(n, d)`` of the :math:`\\mu` stream
        into the sketches."""
        X = np.asarray(X, dtype=np.float64)
        projected_X = np.dot(self.theta, X.T)  # (L, n)
        for l in range(self.L):
            self.klls_mu[l].update_batch(projected_X[l])

    def compute_distance(self, X, a, Y=None):
        """Compute the one-sided streaming sliced Wasserstein distance
        between the sketched :math:`\\mu` stream and the batch ``X``.

        Parameters
        ----------
        X : ndarray, shape (n, d)
            Batch of samples to compare with the sketched stream.
        a : ndarray, shape (n,)
            Weights of the samples in ``X`` (should sum to one, to match
            the normalized sketch weights).
        Y : ndarray, shape (n, d), optional
            Optional batch of the :math:`\\mu` stream, fed to the sketches
            before computing the distance (mutates the estimator).

        Returns
        -------
        float
            Estimate of :math:`W_p(\\mu, X_a)`.
        """
        if Y is not None:
            self.update(Y)
        X = np.asarray(X, dtype=np.float64)
        a = np.asarray(a, dtype=np.float64)
        projected_X = np.dot(self.theta, X.T)  # (L, n)
        distances = np.empty(self.L)
        for l in range(self.L):
            supports_mu, weights_mu = self.klls_mu[l].empirical_distribution()
            weights_mu = np.asarray(weights_mu, dtype=np.float64)
            weights_mu = weights_mu / np.sum(weights_mu)
            distances[l] = wasserstein_1d(
                np.asarray(supports_mu, dtype=np.float64),
                projected_X[l],
                u_weights=weights_mu,
                v_weights=a,
                p=self.p,
            )
        return float(np.mean(distances) ** (1.0 / self.p))
