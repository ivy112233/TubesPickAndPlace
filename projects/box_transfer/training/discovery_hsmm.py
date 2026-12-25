"""Gaussian HMM EM, empirical durations and explicit-duration HSMM decoding.

Based on Tanwani et al., IJRR 2021, sections 3.2–3.3. Each input sequence
starts independently. State IDs carry no ordering or task constraints.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp
from sklearn.cluster import KMeans


def runs(path):
    start = np.r_[0, np.flatnonzero(np.diff(path)) + 1]
    return path[start], np.diff(np.r_[start, len(path)])


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


@njit(cache=True)
def _posterior(likelihood, initial, transition):
    """Scaled forward/backward on a single episode, accumulating pair marginals."""
    n, k = likelihood.shape
    alpha = np.empty_like(likelihood)
    scales = np.empty(n)
    for t in range(n):
        prior = initial if t == 0 else alpha[t-1] @ transition
        alpha[t] = prior * likelihood[t]
        scales[t] = alpha[t].sum()
        alpha[t] /= scales[t]
    beta = np.ones(k)
    counts = np.zeros((k, k))
    for t in range(n-1, 0, -1):
        future = likelihood[t] * beta / scales[t]
        for i in range(k):
            for j in range(k):
                counts[i, j] += alpha[t-1, i] * transition[i, j] * future[j]
        alpha[t] *= beta
        beta = transition @ future
    alpha[0] *= beta
    return alpha, counts, np.log(scales).sum()


def emissions(x, means, covs):
    result = np.empty((len(x), len(means)))
    for j, (mean, cov) in enumerate(zip(means, covs)):
        chol = np.linalg.cholesky(cov)
        white = np.linalg.solve(chol, (x - mean).T)
        result[:, j] = (-.5 * ((white ** 2).sum(axis=0) + x.shape[1]*np.log(2*np.pi))
                        - np.log(chol.diagonal()).sum())
    return result


def moments(x, weights, reg):
    norm = normalize(weights.T)
    means = norm @ x
    covs = []
    for mean, w in zip(means, norm):
        z = x - mean
        covs.append((z.T * w) @ z + reg*np.eye(x.shape[1]))
    return means, np.array(covs)


def hmm_path(log_obs, initial, transition):
    scores = np.log(initial) + log_obs[0]
    log_a = np.log(transition)
    parent = np.empty(log_obs.shape, dtype=int)
    for t in range(1, len(log_obs)):
        options = scores[:, None] + log_a
        parent[t] = options.argmax(axis=0)
        scores = options.max(axis=0) + log_obs[t]
    path = np.empty(len(log_obs), dtype=int)
    path[-1] = scores.argmax()
    for t in range(len(path)-1, 0, -1):
        path[t-1] = parent[t, path[t]]
    return path


def duration_logpmf(mean, std, limit):
    d = np.arange(1, limit+1)[:, None]
    logp = -.5*((d - mean) / np.maximum(std, 1.))**2
    return logp - logsumexp(logp, axis=0)


@njit(cache=True)
def _decode(prefix, log_initial, log_transition, log_duration):
    # best_in[t,j] includes the cost of entering j at t, before emitting frame t.
    n, k = prefix.shape[0]-1, len(log_initial)
    best_in = np.empty((n+1, k))
    best_in[0] = log_initial
    parent = np.full((n+1, k), -1)
    start = np.zeros((n+1, k), dtype=np.int64)
    scores = np.empty(k)
    for end in range(1, n+1):
        scores[:] = -np.inf
        for d in range(1, min(end, len(log_duration))+1):
            t = end-d
            for j in range(k):
                score = best_in[t, j] + prefix[end, j] - prefix[t, j] + log_duration[d-1, j]
                if score > scores[j]:
                    scores[j] = score
                    start[end, j] = t
        best_in[end] = -np.inf
        for i in range(k):
            for j in range(k):
                value = scores[i] + log_transition[i, j]
                if value > best_in[end, j]:
                    best_in[end, j] = value
                    parent[end, j] = i
    j = np.argmax(scores)
    if not np.isfinite(scores[j]):
        raise ValueError("No valid HSMM path")
    path = np.empty(n, dtype=np.int64)
    while n:
        t = start[n, j]
        path[t:n] = j
        j = parent[t, j]
        n = t
    return path


@dataclass
class Model:
    initial: np.ndarray
    hmm_transition: np.ndarray
    means: np.ndarray
    covs: np.ndarray
    duration_mean: np.ndarray
    duration_std: np.ndarray
    segment_counts: np.ndarray
    limit: int
    log_likelihood: float
    iterations: int

    @property
    def transition(self):
        # Staying is represented once, by the duration model.
        a = self.hmm_transition.copy()
        np.fill_diagonal(a, 0.)
        return normalize(a)

    def predict(self, x, explicit=True):
        obs = emissions(x, self.means, self.covs)
        if not explicit:
            return hmm_path(obs, self.initial, self.hmm_transition)
        prefix = np.vstack((np.zeros(len(self.initial)), obs.cumsum(axis=0)))
        with np.errstate(divide="ignore"):
            log_a = np.log(self.transition)
        return _decode(prefix, np.log(self.initial), log_a,
                       duration_logpmf(self.duration_mean, self.duration_std, self.limit))


def fit(sequences, k, seed, max_iter=50, reg=.01):
    if k < 2 or not sequences or any(len(x) == 0 for x in sequences):
        raise ValueError("Expected nonempty sequences and K >= 2")
    x = np.ascontiguousarray(np.concatenate(sequences), dtype=np.float64)
    cuts = np.cumsum(list(map(len, sequences)))[:-1]
    labels = KMeans(k, n_init=1, random_state=seed).fit_predict(x)
    means, covs = moments(x, np.eye(k)[labels], reg)
    initial = np.ones(k) / k
    a = np.full((k, k), 1./k)
    previous = -np.inf
    for step in range(1, max_iter+1):
        log_obs = emissions(x, means, covs)
        offset = log_obs.max(axis=1)
        scaled = np.exp(log_obs - offset[:, None])
        parts = [_posterior(part, initial, a) for part in np.split(scaled, cuts)]
        ll = float(offset.sum() + sum(p[2] for p in parts))
        if step == max_iter or abs(ll - previous) < 1e-4 * len(x):
            break
        previous = ll
        gamma = np.concatenate([p[0] for p in parts])
        initial = normalize(sum(p[0][0] for p in parts) + 1e-3)
        a = normalize(sum(p[1] for p in parts) + 1e-3)
        means, covs = moments(x, gamma, reg)

    lengths = [[] for _ in range(k)]
    for obs in np.split(log_obs, cuts):
        ids, durations = runs(hmm_path(obs, initial, a))
        for s, d in zip(ids, durations):
            lengths[s].append(d)
    if not all(lengths):
        raise ValueError("Unused state in training paths. Reduce K or change seed.")
    return Model(initial, a, means, covs, np.array(list(map(np.mean, lengths))),
                 np.array(list(map(np.std, lengths))), np.array(list(map(len, lengths))),
                 2*max(map(len, sequences)), ll, step)
