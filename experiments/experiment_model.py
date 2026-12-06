"""Instance families and ideal measurement sampling with Appendix H query accounting."""

from functools import lru_cache
import math
import random

import numpy as np

from quantum_bai import PI, Simulator, power_of_two, repetitions


CAP = 10**14
ESTIMATE_ACCURACY = 0.1
CLUSTER_PROFILES = {
    "fixed_wide": (.005, 0, (0, 1, 3, 5, 8, 12)),
    "scaled_wide": (8, -.75, (0, 1, 3, 6)),
}


class OutsideCostModel(Exception):
    """The variable-time estimate requires at least one arm in the right set."""


@lru_cache(maxsize=8192)
def flag_geometry(means, low, high):
    """Equation (6) with a linear flag probability in the unconstrained middle."""
    width = high - low
    left, right = high - width / 2, high - width / 8
    lower_end = means.searchsorted(left)
    right_start = means.searchsorted(right)
    right_count = len(means.values) - right_start
    if not right_count:
        raise OutsideCostModel
    tail = high - means.values[:right_start]
    core = math.hypot(1 / width, math.sqrt(float(np.sum(tail**-2)) / right_count))
    middle = means.values[lower_end:right_start]
    flagged = right_count + float(np.sum((middle - left) / (right - left)))
    return core, flagged / len(means.values)


class OrderedMeans:
    """Canonical block means for cached VTA geometry across labels and prices."""

    def __init__(self, values):
        self.key = tuple(sorted(values))
        self.values = np.asarray(self.key)
        self.hash = hash(self.key)

    def __hash__(self):
        return self.hash

    def __eq__(self, other):
        return isinstance(other, OrderedMeans) and self.key == other.key

    def searchsorted(self, edge):
        return int(np.searchsorted(self.values, edge))


def folded_cdf(probabilities, size):
    points = size * np.arcsin(np.sqrt(probabilities)) / PI
    outcomes = np.arange(size // 2 + 1)
    forward = (points[:, None] - outcomes + size / 2) % size - size / 2
    backward = (points[:, None] + outcomes + size / 2) % size - size / 2
    masses = np.square(np.sinc(forward) / np.sinc(forward / size))
    masses += np.square(np.sinc(backward) / np.sinc(backward / size))
    masses[:, [0, -1]] *= .5
    cdf = np.cumsum(masses, axis=1)
    return cdf / cdf[:, -1:]


@lru_cache(maxsize=1024)
def amplitude_cdf(probability, size):
    return folded_cdf(np.array([probability]), size)[0]


class GridSimulator(Simulator):
    def __init__(self, means, seed):
        super().__init__(means, random.Random(seed))
        self.ordered_means = {}
        self.array = np.asarray(means)
        self.vector_rng = np.random.default_rng(seed)

    def qelim_round(self, arms, size, confidence, kind, budget):
        if size > 2**17:
            return super().qelim_round(arms, size, confidence, kind, budget)
        repeats = repetitions(confidence)
        budget.charge(kind, len(arms) * repeats * (2 * size - 1))
        # A failed batch emits no estimates. Successful batches sample the
        # same folded Dirichlet law and independent median as estimate_angle.
        shape = repeats // 2 + 1
        quantiles = self.vector_rng.beta(shape, shape, len(arms))
        middle = np.empty(len(arms), dtype=np.int64)
        block = max(1, 500_000 // (size // 2 + 1))
        for start in range(0, len(arms), block):
            stop = min(start + block, len(arms))
            cdf = folded_cdf(self.array[arms[start:stop]], size)
            middle[start:stop] = np.sum(cdf < quantiles[start:stop, None], axis=1)
        return np.sin(PI * middle / size)**2

    def variable_time(self, arms, low, high, error, budget, *, estimate):
        if arms not in self.ordered_means:
            self.ordered_means[arms] = OrderedMeans(1.0 if i == -1 else self.means[i] for i in arms)
        core, probability = flag_geometry(self.ordered_means[arms], low, high)
        cost = core * math.log(len(arms) / (error * (high - low)))
        modeled = cost / ESTIMATE_ACCURACY if estimate else cost
        budget.charge("strong", math.ceil(getattr(self, "vta_factor", 1) * modeled))
        if not estimate:
            cut = high - (high - low) / 2
            top = high - (high - low) / 8
            weights = [max(0, min(1, (self.means[i] - cut) / (top - cut))) for i in arms]
            return self.rng.choices(arms, weights=weights, k=1)[0]
        minimum = math.asin(math.sqrt(1 / len(arms)))
        size = power_of_two(8 * PI / (ESTIMATE_ACCURACY * minimum))
        shape = repetitions(error) // 2 + 1
        quantile = self.rng.betavariate(shape, shape)
        outcome = np.searchsorted(amplitude_cdf(probability, size), quantile)
        return math.sin(PI * outcome / size)**2


def separation_tail_gaps(k):
    """Distinct far gaps from the separation family in the manuscript."""
    return (1 / 8 + rank / (8 * (k - 1)) for rank in range(1, k - 1))


def separation_means(k, comparable=False):
    closest_gap = 1 / 8 if comparable else k**-0.75
    return [0.5, 0.5 - closest_gap, *(0.5 - gap for gap in separation_tail_gaps(k))]


def clustered_means(k, gap, gap_multipliers):
    leaders = [0.99 - i * gap for i in gap_multipliers]
    n = k - len(leaders)
    low = [.04 / n * (.5 + j / (n - 1)) for j in range(n)]
    return leaders + low


def make_instance(design, k, seed):
    if design == "separation":
        means = separation_means(k)
    else:
        gap, exponent, multipliers = CLUSTER_PROFILES[design]
        means = clustered_means(k, gap * k**exponent, multipliers)
    rng = random.Random(seed)
    random.Random(rng.getrandbits(64)).shuffle(means)
    return means, .05, tuple(rng.getrandbits(64) for _ in range(3))
