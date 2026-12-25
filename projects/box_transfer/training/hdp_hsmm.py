"""Weak-limit HDP-HSMM with complete episodes and shifted Poisson durations.

Johnson & Willsky (2013). The number of occupied atoms is sampled, while
'limit' bounds the approximation. No episode is joined to the next one.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import gammaln, logsumexp

from discovery_hsmm import _decode, runs


@njit(cache=True)
def _lse(values):
    m = np.max(values)
    if not np.isfinite(m):
        return m
    total = 0.
    for v in values:
        if v > m - 40:
            total += np.exp(v - m)
    return m + np.log(total)


@njit(cache=True)
def _draw(values, u):
    m = np.max(values)
    weights = np.exp(values - m)
    target = u * weights.sum()
    for i, w in enumerate(weights):
        target -= w
        if target < 0:
            return i
    return np.argmax(values)


@njit(cache=True)
def _sample(prefix, initial, log_a, duration, uniform):
    """Log forward sum and backward segment draw. All inputs except uniforms are logs."""
    n, k = len(prefix)-1, len(initial)
    enter = np.empty((k, n+1))
    enter[:, 0] = initial
    end = np.empty((n+1, k))
    buf = np.empty(max(n, k))
    for t in range(1, n+1):
        for j in range(k):
            for d in range(1, t+1):
                buf[d-1] = enter[j, t-d] - prefix[t-d, j] + duration[d-1, j]
            end[t, j] = _lse(buf[:t]) + prefix[t, j]
        for j in range(k):
            for i in range(k):
                buf[i] = end[t, i] + log_a[i, j]
            enter[j, t] = _lse(buf[:k])
    path = np.empty(n, dtype=np.int64)
    t = n
    while t > 0:
        if t == n:
            j = _draw(end[n], uniform[t-1, 0])
        else:
            j = _draw(end[t] + log_a[:, path[t]], uniform[t-1, 0])
        for d in range(1, t+1):
            buf[d-1] = enter[j, t-d] - prefix[t-d, j] + duration[d-1, j]
        d = 1 + _draw(buf[:t], uniform[t-1, 1])
        path[t-d:t] = j
        t -= d
    return path, _lse(end[n])


def _log_dirichlet(rng, shapes):
    # Gamma(a) = Gamma(a+1) * U**(1/a) avoids zero draws for small concentrations.
    x = np.log(rng.gamma(shapes+1)) - rng.exponential(size=shapes.shape)/np.maximum(shapes, 1e-100)
    return x - logsumexp(x, axis=-1, keepdims=True)


def counts(paths, k):
    edges = np.zeros((k+1, k), int)  # last row is the start distribution
    for path in paths:
        z, _ = runs(path)
        edges[-1, z[0]] += 1
        np.add.at(edges, (z[:-1], z[1:]), 1)
    return edges


def transitions(edges, beta, alpha, gamma, rng):
    k = len(beta)
    # Unobserved self jumps before each actual exit restore conjugacy.
    augmented = edges.copy()
    exits = edges[:-1].sum(axis=1)
    active = np.flatnonzero(exits)
    b = np.clip(beta[active], 1e-12, 1-1e-12)
    leave = rng.beta(alpha*(1-b), alpha*b)
    augmented[active, active] = rng.negative_binomial(exits[active], np.maximum(leave, 1e-12))
    tables = np.zeros(k)
    for i, j in zip(*np.nonzero(augmented)):
        n = augmented[i, j]
        weight = alpha*beta[j]
        tables[j] += 1 + np.sum(rng.random(n-1) < weight/(weight+np.arange(1, n)))
    beta = np.exp(_log_dirichlet(rng, tables + gamma/k))
    logits = _log_dirichlet(rng, augmented + alpha*beta)
    initial = logits[-1].copy()
    log_a = logits[:-1]
    np.fill_diagonal(log_a, -np.inf)
    log_a -= logsumexp(log_a, axis=1, keepdims=True)
    return beta, initial, log_a


@dataclass
class Draw:
    beta: np.ndarray
    initial: np.ndarray
    log_a: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    rate: np.ndarray

    def log_duration(self, n):
        d = np.arange(n)[:, None]  # D = 1 + Poisson(rate)
        return d*np.log(self.rate) - self.rate - gammaln(d+1)

    def prefix(self, x):
        precision = 1/self.variance
        logp = ((x @ (self.mean*precision).T) - .5*(x*x) @ precision.T
                - .5*(self.mean**2*precision + np.log(2*np.pi*self.variance)).sum(axis=1))
        return np.vstack((np.zeros(len(self.beta)), logp.cumsum(axis=0)))

    def decode(self, x):
        return _decode(self.prefix(x), self.initial, self.log_a, self.log_duration(len(x)))


def resample(x, paths, beta, rng, alpha=6., gamma=6.):
    """Conjugate diagonal Gaussian, Gamma-Poisson and hierarchical transition updates."""
    k = len(beta)
    edges = counts(paths, k)
    beta, initial, log_a = transitions(edges, beta, alpha, gamma, rng)
    z = np.concatenate(paths)
    n = np.bincount(z, minlength=k)
    visits = edges.sum(axis=0)
    rate = rng.gamma(2. + n - visits, 1/(.2 + visits))
    # Independent Normal-Gamma per standardized feature, kappa=1, mean=0.
    sums = np.zeros((k, x.shape[1]))
    squares = np.zeros_like(sums)
    np.add.at(sums, z, x)
    np.add.at(squares, z, x*x)
    strength = n[:, None] + 1.
    center = sums / strength
    scale = 1 + .5*(squares - center*sums)
    variance = scale / rng.gamma(3 + n[:, None]*.5, size=center.shape)
    mean = rng.normal(center, np.sqrt(variance/strength))
    return Draw(beta, initial, log_a, mean, variance, rate)


def chain(sequences, limit, seed, steps, alpha=6., gamma=6.):
    if limit < 2 or not sequences or any(len(s) < 1 for s in sequences):
        raise ValueError("Need sequences and at least two available atoms")
    rng = np.random.default_rng(seed)
    x = np.concatenate(sequences).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    beta = rng.dirichlet(np.full(limit, gamma/limit))
    paths = []
    for seq in sequences:
        # Random blocks independent of actions, clock positions and other trials.
        sizes = rng.poisson(10., len(seq)) + 1
        paths.append(np.repeat(rng.choice(limit, len(seq), p=beta), sizes)[:len(seq)])
    cuts = np.cumsum(list(map(len, sequences)))[:-1]
    for step in range(steps):
        model = resample(x, paths, beta, rng, alpha, gamma)
        beta = model.beta
        duration = np.asfortranarray(model.log_duration(max(map(len, sequences))))
        paths, ll = [], 0.
        for data in np.split(x, cuts):
            prefix = np.asfortranarray(model.prefix(data))
            z, logp = _sample(prefix, model.initial, model.log_a, duration, rng.random((len(data), 2)))
            paths.append(z)
            ll += logp
        yield model, paths, ll
