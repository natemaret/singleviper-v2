"""Native aREA and VIPER NES, including metaVIPER network integration.

Equations follow the installed R viper 1.42.0 implementation. The supported
path uses an analytic null, no bootstraps, and no pleiotropy correction.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtri
from scipy.stats import rankdata
from .data import as_expression


@dataclass
class EnrichmentResult:
    es: pd.DataFrame
    nes: pd.DataFrame


def area(expression, network, *, minsize=20, adaptive_size=False, method="auto", batch_size=256):
    """Analytic rank enrichment of signed, weighted target sets.

    R's matrix path uses a global shift for its unsigned rank statistic;
    its loop path uses a separate shift per cell. Both are reproduced.
    """
    data = as_expression(expression)
    if method not in {"auto", "matrix", "loop"} or batch_size < 1 or minsize < 0:
        raise ValueError("Invalid aREA method, batch size, or minsize")
    regs = {}
    for name, reg in network.items():
        reg = reg.intersect(data.genes)
        size = np.sum((reg.likelihood / reg.likelihood.max()) ** 2) if len(reg.targets) and adaptive_size else len(reg.targets)
        if len(reg.targets) and size >= minsize:
            regs[name] = reg
    if not regs:
        raise ValueError(f"No regulons have at least {minsize} measured targets")
    targets = set(t for reg in regs.values() for t in reg.targets)
    if method == "auto":
        method = "matrix" if len(targets) <= 1000 else "loop"
    signed_row, unsigned_row, columns, signed, unsigned = [], [], [], [], []
    factors = []
    for i, reg in enumerate(regs.values()):
        pos = data.genes.get_indexer(reg.targets)
        weights = reg.likelihood / reg.likelihood.sum()
        signed_row.extend([i] * len(pos))
        unsigned_row.extend([i] * len(pos))
        columns.extend(pos)
        signed.extend(reg.tfmode * weights)
        unsigned.extend((1 - np.abs(reg.tfmode)) * weights)
        factors.append(np.linalg.norm(reg.likelihood / reg.likelihood.max()))
    shape = (len(regs), data.shape[0])
    sm = sparse.csr_matrix((signed, (signed_row, columns)), shape=shape)
    um = sparse.csr_matrix((unsigned, (unsigned_row, columns)), shape=shape)
    scores = np.empty((len(regs), data.shape[1]))

    def ranks(start):
        values = data.values[:, start:start + batch_size]
        if sparse.issparse(values):
            values = values.toarray()
        return rankdata(values, axis=0, method="average") / (data.shape[0] + 1)

    global_max = 0
    if method == "matrix":
        for start in range(0, data.shape[1], batch_size):
            global_max = max(global_max, float(np.abs(ranks(start) - 0.5).max() * 2))
    for start in range(0, data.shape[1], batch_size):
        r = ranks(start)
        extreme = np.abs(r - 0.5) * 2
        maximum = global_max if method == "matrix" else extreme.max(axis=0, keepdims=True)
        unsigned_statistic = ndtri(extreme + (1 - maximum) / 2)
        signed_sum = sm @ ndtri(r)
        unsigned_sum = um @ unsigned_statistic
        sign = np.where(signed_sum < 0, -1, 1)
        scores[:, start:start + r.shape[1]] = (np.abs(signed_sum) + np.maximum(unsigned_sum, 0)) * sign
    es = pd.DataFrame(scores, index=list(regs), columns=data.cells)
    return EnrichmentResult(es, es.mul(np.asarray(factors), axis=0))


def viper(expression, regulons, *, minsize=25, adaptive_size=False, eset_filter=True,
          method="none", nes=True, mvws=1, area_method="auto", batch_size=256, combine="meta"):
    """VIPER default analytic NES and abs(NES)**mvws multi-network integration.

    `regulons` is a regulator-to-Regulon dict, or a sequence of such networks.
    Multiple networks force NES as in R. `method='scale'` uses sample SD.
    """
    data = as_expression(expression)
    if method not in {"none", "scale"}:
        raise ValueError("Supported signature methods are none and scale")
    if not np.isfinite(mvws) or mvws < 0:
        raise ValueError("mvws must be a finite nonnegative exponent")
    if method == "scale":
        frame = data.to_frame()
        sd = frame.std(axis=1, ddof=1)
        if (sd <= 0).any() or sd.isna().any():
            raise ValueError("Cannot scale constant genes; filter them or supply a signature")
        data = as_expression(frame.sub(frame.mean(axis=1), axis=0).div(sd, axis=0))
    networks = [regulons] if isinstance(regulons, Mapping) else list(regulons)
    if not networks:
        raise ValueError("At least one regulon network is required")
    if combine not in {"meta", "pool"}:
        raise ValueError("combine must be meta or pool")
    if combine == "pool" and len(networks) > 1:
        # Later R scripts do.call(c, regulons). Preserve each TF/cluster pair
        # with an unambiguous row ID instead of duplicate DataFrame indices.
        if eset_filter:
            universe = {name for network in networks for name in network}
            universe.update(t for network in networks for reg in network.values() for t in reg.targets)
            data = data.subset(genes=data.genes[data.genes.isin(universe)])
        pooled = {f"network_{i}::{name}": reg for i, network in enumerate(networks, 1) for name, reg in network.items()}
        result = area(data, pooled, minsize=minsize, adaptive_size=adaptive_size,
                      method=area_method, batch_size=batch_size)
        return result.nes if nes else result.es
    outputs = []
    for network in networks:
        current = data
        if eset_filter:
            universe = set(network) | {target for reg in network.values() for target in reg.targets}
            genes = data.genes[data.genes.isin(universe)]
            if not len(genes):
                raise ValueError("No network genes overlap expression")
            current = data.subset(genes=genes)
        result = area(current, network, minsize=minsize, adaptive_size=adaptive_size,
                      method=area_method, batch_size=batch_size)
        outputs.append(result.nes if nes or len(networks) > 1 else result.es)
    if len(outputs) == 1:
        return outputs[0]
    names = pd.Index(list(dict.fromkeys(name for frame in outputs for name in frame.index)))
    numerator = np.zeros((len(names), data.shape[1]))
    denominator = np.zeros_like(numerator)
    for output in outputs:
        values = output.reindex(names, fill_value=0).to_numpy()
        weights = np.abs(values) ** mvws
        numerator += values * weights
        denominator += weights
    # R returns NaN for all-zero integration; a deterministic zero is useful downstream.
    combined = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return pd.DataFrame(combined, index=names, columns=data.cells)
