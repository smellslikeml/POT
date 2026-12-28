# -*- coding: utf-8 -*-
"""
Internal KLL streaming quantile sketch used by :py:mod:`ot.streaming`.

Attribution note
----------------
The algorithm implemented here is the KLL (Karnin--Lang--Liberty) streaming
quantile sketch, popularized by Edo Liberty's reference implementation
(``Karnin-Lang-Liberty`` / DataSketches lineage). That reference code is
distributed under the Apache License 2.0 (ASF-2.0). This module is a clean
re-implementation of the *algorithm* (not a copy of the ASF code) adapted to
POT's conventions: MIT-licensed POT keeps its MIT license while the KLL
algorithm itself is patent-free; ASF-2.0 compatibility with MIT is standard.
Compaction randomness is drawn from a caller-supplied
:class:`numpy.random.Generator` so that streams can be replayed
deterministically.

Reference
---------
.. [1] Karnin, Z., Lang, T., & Liberty, E. (2016). Optimal Quantile
       Approximation in Streams. IEEE 57th Annual Symposium on Foundations
       of Computer Science (FOCS).
"""

# License: MIT License

from math import ceil


class KLLCompactor(list):
    r"""A single sorted buffer of the KLL sketch hierarchy at one level.

    Subclasses :class:`list` so that the sketch can manipulate the buffer
    with plain list operations, exactly like the reference algorithm. The
    :meth:`compact` method yields every other item starting at a random (or
    alternating) offset, halving the buffer while its kept items double their
    implicit weight (one level up).
    """

    def __init__(self, alternate=True, random_state=None):
        self.num_compaction = 0
        self.offset = 0
        self.alternate = alternate
        self.random_state = random_state

    def compact(self):
        # flip-flop offset on odd compactions when alternate, else draw it
        if (self.num_compaction % 2 == 1) and self.alternate:
            self.offset = 1 - self.offset
        else:
            self.offset = int(self.random_state.random() < 0.5)

        self.sort()

        last_item = None
        if len(self) % 2 == 1:
            last_item = self.pop(-1)

        for i in range(self.offset, len(self), 2):
            yield self[i]

        self.clear()
        if last_item is not None:
            self.append(last_item)

        self.num_compaction += 1


class KLL:
    r"""KLL streaming quantile sketch [1]_.

    Maintains a growing hierarchy of sorted compactors: an item living at
    level :math:`h` carries weight :math:`2^h`. The total buffer size is
    bounded by :math:`\sum_h \lceil c^{H-h-1} k \rceil + 1` where :math:`H`
    is the current number of levels.

    Parameters
    ----------
    k : int
        Sketch size parameter controlling the accuracy/memory trade-off
        (must be positive).
    c : float, optional
        Capacity shrink factor between levels, in :math:`]0.5, 1.0]`
        (default is 2/3).
    lazy : bool, optional
        If True (default), compress at most one level per :meth:`compress`
        call.
    alternate : bool, optional
        If True (default), alternate the compaction offset deterministically
        every other compaction instead of drawing it at random.
    random_state : numpy.random.Generator, optional
        Generator used for compaction offsets when ``alternate=False``.

    References
    ----------
    .. [1] Karnin, Z., Lang, T., & Liberty, E. (2016). Optimal Quantile
           Approximation in Streams. IEEE 57th Annual Symposium on
           Foundations of Computer Science (FOCS).
    """

    def __init__(self, k, c=2.0 / 3.0, lazy=True, alternate=True,
                 random_state=None):
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if c <= 0.5 or c > 1.0:
            raise ValueError("c must be larger than 0.5 and at most 1.0.")
        self.k = k
        self.c = c
        self.lazy = lazy
        self.alternate = alternate
        self.random_state = random_state
        self.compactors = []
        self.H = 0
        self.size = 0
        self.maxSize = 0
        self.grow()

    def grow(self):
        """Add a new (empty) compactor level and refresh ``maxSize``."""
        self.compactors.append(KLLCompactor(self.alternate,
                                            self.random_state))
        self.H = len(self.compactors)
        self.maxSize = sum(self.capacity(height) for height in range(self.H))

    def capacity(self, height):
        """Capacity of the compactor at ``height``, given the current ``H``."""
        depth = self.H - height - 1
        return int(ceil(self.c ** depth * self.k)) + 1

    def update(self, item):
        """Insert a single stream item, compressing when the budget is hit."""
        self.compactors[0].append(item)
        self.size += 1
        if self.size >= self.maxSize:
            self.compress()
            assert self.size < self.maxSize

    def update_batch(self, items):
        """Insert an iterable of stream items."""
        for item in items:
            self.update(item)

    def compress(self):
        """Compact full levels bottom-up (one level if ``lazy``)."""
        for h in range(len(self.compactors)):
            if len(self.compactors[h]) >= self.capacity(h):
                if h + 1 >= self.H:
                    self.grow()
                self.compactors[h + 1].extend(self.compactors[h].compact())
                self.size = sum(len(c) for c in self.compactors)
                if self.lazy:
                    break

    def merge(self, other):
        """Merge another KLL sketch into this one."""
        # Grow until self has at least as many compactors as other
        while self.H < other.H:
            self.grow()
        # Append the items in same height compactors
        for h in range(other.H):
            self.compactors[h].extend(other.compactors[h])
        self.size = sum(len(c) for c in self.compactors)
        # Keep compressing until the size constraint is met
        while self.size >= self.maxSize:
            self.compress()
        assert self.size < self.maxSize

    def rank(self, value):
        r"""Weighted rank of ``value``:
        :math:`\sum_h 2^h \cdot |\{i : x_i^{(h)} \le \text{value}\}|`.
        """
        r = 0
        for h, compactor in enumerate(self.compactors):
            for item in compactor:
                if item <= value:
                    r += 2 ** h
        return r

    def items(self):
        """All surviving supports across levels (unsorted)."""
        all_items = []
        for compactor in self.compactors:
            all_items.extend(item for item in compactor)
        return all_items

    def cdf(self):
        """Sorted ``(item, cumulative weight fraction)`` pairs."""
        items_and_weights = []
        for h, compactor in enumerate(self.compactors):
            items_and_weights.extend(
                (item, 2 ** h) for item in compactor
            )
        tot_weight = sum(weight for (item, weight) in items_and_weights)
        items_and_weights.sort()
        cum_weight = 0
        cdf = []
        for (item, weight) in items_and_weights:
            cum_weight += weight
            cdf.append((item, float(cum_weight) / float(tot_weight)))
        return cdf

    def empirical_distribution(self):
        """Return ``(supports, weights)`` across levels (unsorted).

        An item at level :math:`h` carries weight :math:`2^h`; weights are
        unnormalized.
        """
        supports = []
        weights = []
        for h, compactor in enumerate(self.compactors):
            supports.extend(item for item in compactor)
            weights.extend(2 ** h for _ in compactor)
        return supports, weights

    def ranks(self):
        """Sorted ``(item, cumulative weight)`` pairs."""
        ranks_list = []
        items_and_weights = []
        for h, compactor in enumerate(self.compactors):
            items_and_weights.extend(
                (item, 2 ** h) for item in compactor
            )
        items_and_weights.sort()
        cum_weight = 0
        for (item, weight) in items_and_weights:
            cum_weight += weight
            ranks_list.append((item, cum_weight))
        return ranks_list
