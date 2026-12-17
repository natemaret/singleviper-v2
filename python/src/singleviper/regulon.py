"""ARACNe edge conversion, TF mode estimation, and VIPER regulon pruning."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr
from scipy.stats import rankdata
from .data import as_expression


@dataclass
class Regulon:
    targets: tuple[str, ...]
    tfmode: np.ndarray
    likelihood: np.ndarray

    def __post_init__(self):
        self.targets = tuple(str(x) for x in self.targets)
        self.tfmode = np.asarray(self.tfmode, dtype=float)
        self.likelihood = np.asarray(self.likelihood, dtype=float)
        if len(set(self.targets)) != len(self.targets) or any(not t for t in self.targets):
            raise ValueError("Regulon target names must be nonempty and unique")
        if self.tfmode.shape != (len(self.targets),) or self.likelihood.shape != self.tfmode.shape:
            raise ValueError("Regulon targets, tfmode, and likelihood must have the same length")
        if not np.isfinite(self.tfmode).all() or (np.abs(self.tfmode) > 1 + 1e-12).any():
            raise ValueError("tfmode must contain finite values between -1 and 1")
        if not np.isfinite(self.likelihood).all() or (self.likelihood < 0).any():
            raise ValueError("likelihood must be finite and nonnegative")
        if len(self.targets) and self.likelihood.max() <= 0:
            raise ValueError("A nonempty regulon needs at least one positive likelihood")

    def take(self, positions):
        pos = np.asarray(positions, dtype=int)
        return Regulon(tuple(self.targets[i] for i in pos), self.tfmode[pos], self.likelihood[pos])

    def intersect(self, genes):
        genes = set(genes)
        return self.take([i for i, target in enumerate(self.targets) if target in genes])


Network = dict[str, Regulon]


@dataclass
class TFModeFit:
    mu: np.ndarray
    sigma: np.ndarray
    weights: np.ndarray
    iterations: int = 0
    converged: bool = True


def fit_tfmode(correlations, *, max_iterations=1000, tolerance=1e-8):
    """Constrained three-normal ECM used by R viper::TFscore.

    The middle component's mean stays zero. Degenerate small networks fail
    explicitly instead of introducing R mixtools' random restart behavior.
    """
    x = np.asarray(correlations, dtype=float).ravel()
    if len(x) < 6 or not np.isfinite(x).all() or np.std(x) < 1e-8:
        raise ValueError("TF-mode mixture requires varied correlations; use positive mode or fixed TFModeFit")
    mu = np.array([-0.5, 0., 0.5])
    sigma = np.array([0.15, 0.25, 0.15])
    weights = np.array([0.2, 0.4, 0.4])

    def expectation():
        logp = (np.log(weights)[None, :] - np.log(sigma)[None, :]
                - 0.5 * ((x[:, None] - mu) / sigma) ** 2 - 0.5 * np.log(2 * np.pi))
        total = logsumexp(logp, axis=1)
        return np.exp(logp - total[:, None]), total.sum()

    posterior, previous = expectation()
    converged = False
    for iteration in range(1, max_iterations + 1):
        weights = posterior.mean(axis=0)
        if (weights < 1e-12).any():
            raise ValueError("TF-mode mixture lost a component; use positive mode or a fixed TFModeFit")
        mu = (posterior * x[:, None]).sum(axis=0) / (len(x) * weights)
        mu[1] = 0
        posterior, _ = expectation()
        weights = posterior.mean(axis=0)
        sigma = np.sqrt((posterior * (x[:, None] - mu) ** 2).sum(axis=0) / (len(x) * weights))
        if (sigma < 1e-8).any() or not np.isfinite(sigma).all():
            raise ValueError("Degenerate TF-mode mixture; use positive mode or a fixed TFModeFit")
        posterior, current = expectation()
        if current - previous <= tolerance:
            converged = True
            break
        previous = current
    if not converged:
        warnings.warn("TF-mode mixture reached the iteration limit", RuntimeWarning, stacklevel=2)
    return TFModeFit(mu, sigma, weights, iteration, converged)


def tfscore(correlations, fit):
    x = np.asarray(correlations)
    mu, sd = np.asarray(fit.mu), np.asarray(fit.sigma)
    if mu.shape != (3,) or sd.shape != (3,) or (sd <= 0).any():
        raise ValueError("TFModeFit requires three means and three positive standard deviations")
    positive = ndtr((x - mu[2]) / sd[2])
    negative = ndtr((mu[0] - x) / sd[0])
    neutral_upper = ndtr((mu[1] - x) / sd[1])
    neutral_lower = ndtr((x - mu[1]) / sd[1])
    return np.where(x >= 0, positive / (negative + neutral_upper + positive),
                    -negative / (negative + neutral_lower + positive))


def read_aracne(path):
    """Read headered ARACNe3 or headerless three-column edges without dropping an edge."""
    path = Path(path)
    with path.open() as stream:
        first = next((line.strip() for line in stream if line.strip()), "")
    if not first:
        raise ValueError(f"Empty ARACNe file: {path}")
    fields = first.split("\t")
    if len(fields) < 3:
        raise ValueError(f"ARACNe file needs at least three tab-separated columns: {path}")
    try:
        float(fields[2])
        header = None
    except ValueError:
        header = 0
    edges = pd.read_csv(path, sep="\t", header=header, usecols=[0, 1, 2], dtype={0: str, 1: str})
    edges.columns = ["regulator", "target", "mi"]
    if edges.empty:
        raise ValueError(f"ARACNe file contains no edges: {path}")
    return edges


def aracne_to_regulon(edges, expression, *, mode="positive", tfmode_fit=None):
    """Convert edges using the October runner's positive mode or signed older modes.

    `mixture` matches aracne2regulon's Spearman correlation and TFscore steps.
    `spearman` uses raw correlations. MI is normalized by the network maximum.
    Duplicate regulator/target edges keep the largest MI.
    """
    if mode not in {"positive", "spearman", "mixture"}:
        raise ValueError("mode must be positive, spearman, or mixture")
    data = as_expression(expression)
    edges = read_aracne(edges) if not isinstance(edges, pd.DataFrame) else edges.copy()
    if edges.shape[1] < 3:
        raise ValueError("Network requires regulator, target, and MI columns")
    edges = edges.iloc[:, :3]
    edges.columns = ["regulator", "target", "mi"]
    if edges.isna().any().any():
        raise ValueError("Network contains missing edge values")
    edges.regulator = edges.regulator.astype(str)
    edges.target = edges.target.astype(str)
    edges.mi = pd.to_numeric(edges.mi, errors="raise")
    if not np.isfinite(edges.mi).all() or (edges.mi < 0).any() or len(edges) == 0 or edges.mi.max() <= 0:
        raise ValueError("Network requires finite nonnegative MI and at least one positive edge")
    edges.mi /= edges.mi.max()
    edges = edges.sort_values("mi", ascending=False, kind="stable").drop_duplicates(["regulator", "target"])
    edges = edges[edges.target.isin(data.genes)]
    if mode != "positive":
        edges = edges[edges.regulator.isin(data.genes)]
        if data.shape[1] < 3:
            raise ValueError("Signed network conversion needs at least three expression samples")
        needed = pd.Index(sorted(set(edges.regulator) | set(edges.target)))
        if len(needed) == 0:
            raise ValueError("No network genes overlap expression")
        ranks = rankdata(data.subset(genes=needed).dense(), axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(ranks, axis=1, keepdims=True)
        ranks = np.divide(ranks, norm, out=np.zeros_like(ranks), where=norm > 0)
        r = needed.get_indexer(edges.regulator)
        t = needed.get_indexer(edges.target)
        valid = (norm[r, 0] > 0) & (norm[t, 0] > 0)
        correlations = np.clip((ranks[r] * ranks[t]).sum(axis=1), -1, 1)
        edges = edges.loc[valid].copy()
        edges["tfmode"] = correlations[valid]
        if mode == "mixture":
            fit = tfmode_fit or fit_tfmode(edges.tfmode.to_numpy())
            edges["tfmode"] = tfscore(edges.tfmode.to_numpy(), fit)
    else:
        edges["tfmode"] = 1.0
    if edges.empty:
        raise ValueError("No usable network edges overlap expression")
    return {str(reg): Regulon(tuple(df.target), df.tfmode.to_numpy(), df.mi.to_numpy())
            for reg, df in edges.groupby("regulator", sort=True)}


def prune_regulon(network, cutoff=50, *, adaptive=True, eliminate=False):
    """Match pruneRegulon, including eliminate applying only to nonadaptive pruning."""
    if cutoff < 1 or not np.isfinite(cutoff):
        raise ValueError("cutoff must be positive")
    result = {}
    for name, reg in network.items():
        if not reg.targets:
            continue
        pos = np.argsort(-reg.likelihood, kind="stable")
        if adaptive:
            pos = pos[np.cumsum((reg.likelihood[pos] / reg.likelihood.max()) ** 2) <= cutoff]
        else:
            pos = pos[:int(cutoff)]
            if eliminate and len(pos) < cutoff:
                continue
        if len(pos):
            result[name] = reg.take(pos)
    return result


def save_regulons(networks, path):
    """Portable JSON preserves network identity; repeated TFs are not overwritten."""
    if isinstance(networks, Mapping):
        networks = [networks]
    payload = {"format": "singleviper.regulons.v1", "networks": [
        {name: {"targets": reg.targets, "tfmode": reg.tfmode.tolist(), "likelihood": reg.likelihood.tolist()}
         for name, reg in network.items()} for network in networks]}
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def load_regulons(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != "singleviper.regulons.v1":
        raise ValueError("Unrecognized regulon format")
    result = [{name: Regulon(**reg) for name, reg in net.items()} for net in payload["networks"]]
    if not result or any(not net for net in result):
        raise ValueError("Regulon file contains an empty network")
    return result
