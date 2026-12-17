"""Composable end-to-end SingleViper analysis with fixed reference/query networks."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from pathlib import Path
from collections.abc import Mapping
import json
import logging
import numpy as np
import pandas as pd
from scipy import sparse
from .data import ExpressionMatrix, as_expression, aligned_series, require_counts
from .preprocessing import normalize, log_expression, ReferenceScaler, variable_genes
from .clustering import cluster_cells, ClusteringResult
from .metacells import generate_metacells, MetacellResult
from .regulon import aracne_to_regulon, prune_regulon, save_regulons
from .enrichment import viper
from .annotation import annotate, AnnotationResult
from .aracne import ARACNeRunner
from .io import write_matrix

logger = logging.getLogger(__name__)


@dataclass
class SingleViperConfig:
    normalization: str = "log_cpm"
    reference_scale: str = "linear"
    query_scale: str = "linear"
    zscore: bool = True
    n_genes: int | None = 3000
    min_reference_sd: float | None = None
    max_reference_mean: float | None = None
    tfmode: str = "positive"
    prune_cutoff: int | None = None
    minsize: int = 25
    adaptive_size: bool = False
    eset_filter: bool = True
    network_combination: str = "pool"
    metric: str = "pearson"
    drop_constant_rows: bool = True
    metacell_source: str = "raw"
    size_threshold: int = 50
    n_metacell_neighbors: int = 5
    metacell_subset: int = 200
    query_prefixes: tuple[str, ...] = ("HUMAN_", "ERCC_")
    seed: int = 42
    batch_size: int = 256
    clustering: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.normalization not in {"log_cpm", "log1p", "none"}:
            raise ValueError("normalization must be log_cpm, log1p, or none")
        if self.tfmode not in {"positive", "spearman", "mixture"}:
            raise ValueError("Invalid TF mode")
        if self.network_combination not in {"pool", "meta"} or self.metric not in {"pearson", "spearman"}:
            raise ValueError("Invalid network combination or correlation metric")
        if self.metacell_source not in {"raw", "cpm_subset"} or self.minsize < 1 or self.batch_size < 1:
            raise ValueError("Invalid metacell source, minsize, or batch size")
        if self.n_genes is not None and self.n_genes < 2:
            raise ValueError("n_genes must be at least two or None")
        for scale in (self.reference_scale, self.query_scale):
            if scale not in {"linear", "log1p", "log2p1"}:
                raise ValueError("Input scales must be linear, log1p, or log2p1")


@dataclass
class SingleViperResult:
    reference_activity: pd.DataFrame
    query_activity: pd.DataFrame
    annotation: AnnotationResult
    expression_annotation: AnnotationResult
    reference_signature: pd.DataFrame
    query_signature: pd.DataFrame
    regulons: list
    config: SingleViperConfig
    clustering: ClusteringResult | None = None
    metacells: MetacellResult | None = None
    scaler: ReferenceScaler | None = None

    @property
    def labels(self):
        return self.annotation.labels

    def save(self, directory, *, include_scores=False, include_signatures=False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_matrix(self.reference_activity, directory / "reference_activity.tsv.gz")
        write_matrix(self.query_activity, directory / "query_activity.tsv.gz")
        self.annotation.predictions.to_csv(directory / "predictions.tsv", sep="\t")
        self.expression_annotation.predictions.to_csv(directory / "expression_predictions.tsv", sep="\t")
        if include_scores:
            for name, annotation in (("activity", self.annotation), ("expression", self.expression_annotation)):
                if annotation.scores is not None:
                    annotation.scores.to_csv(directory / f"{name}_correlations.tsv.gz", sep="\t")
        if include_signatures:
            write_matrix(self.reference_signature, directory / "reference_signature.tsv.gz")
            write_matrix(self.query_signature, directory / "query_signature.tsv.gz")
        if self.scaler:
            pd.DataFrame({"mean": self.scaler.mean, "sd": self.scaler.sd, "raw_sd": self.scaler.raw_sd}).to_csv(directory / "reference_scaling.tsv", sep="\t")
        if self.clustering:
            self.clustering.labels.to_csv(directory / "query_clusters.tsv", sep="\t")
            self.clustering.silhouette.to_csv(directory / "silhouette.tsv", sep="\t", index_label="resolution")
            self.clustering.pca.to_csv(directory / "query_pca.tsv.gz", sep="\t")
        save_regulons(self.regulons, directory / "regulons.json")
        metadata = {"config": asdict(self.config), "n_reference": self.reference_activity.shape[1],
                    "n_query": self.query_activity.shape[1], "n_activity_features": self.query_activity.shape[0],
                    "n_signature_genes": self.query_signature.shape[0]}
        (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def _linearize(data, scale):
    data = require_counts(data)
    if scale == "linear":
        return data
    values = data.values.copy()
    transform = np.expm1 if scale == "log1p" else lambda x: np.expm1(x * np.log(2))
    if sparse.issparse(values):
        values.data = transform(values.data)
    else:
        values = transform(values)
    return ExpressionMatrix(values, data.genes, data.cells)


class SingleViper:
    def __init__(self, config=None):
        self.config = config or SingleViperConfig()

    def fit_predict(self, reference, query, labels, *, regulons=None, network_files=None,
                    aracne_runner: ARACNeRunner | None = None, work_dir=None, clusters=None,
                    return_scores=False):
        """Build/query fixed networks, score both datasets, and transfer reference labels.

        Supply exactly one of regulons, network_files, or aracne_runner. Network
        inference requires a fresh work_dir and can use caller-supplied clusters.
        This method is transductive: feature intersection is determined jointly.
        """
        config = self.config
        if sum(x is not None for x in (regulons, network_files, aracne_runner)) != 1:
            raise ValueError("Supply exactly one of regulons, network_files, or aracne_runner")
        reference, query = as_expression(reference), as_expression(query)
        names = query.genes.to_numpy(copy=True).astype(object)
        for prefix in config.query_prefixes:
            names = np.array([name[len(prefix):] if name.startswith(prefix) else name for name in names], dtype=object)
        query = ExpressionMatrix(query.values, names, query.cells)
        labels = aligned_series(labels, reference.cells, "Reference labels")
        if config.normalization == "none":
            if config.reference_scale != "linear" or config.query_scale != "linear":
                raise ValueError("Use input scale linear when normalization='none' (already prepared values)")
        else:
            reference = _linearize(reference, config.reference_scale)
            query = _linearize(query, config.query_scale)
        logger.info("Preparing reference and query signatures")
        if config.normalization == "log_cpm":
            ref_norm, query_norm = normalize(reference), normalize(query)
        elif config.normalization == "log1p":
            ref_norm, query_norm = log_expression(reference), log_expression(query)
        else:
            ref_norm, query_norm = reference, query
        common = ref_norm.genes.intersection(query_norm.genes).sort_values()
        if len(common) < 2:
            raise ValueError("Reference and query need at least two overlapping genes")
        ref_norm, query_norm = ref_norm.subset(genes=common), query_norm.subset(genes=common)
        if config.n_genes is not None and len(common) > config.n_genes:
            selected = variable_genes(ref_norm, config.n_genes)
            ref_norm, query_norm = ref_norm.subset(genes=selected), query_norm.subset(genes=selected)
        ref_log, query_log = ref_norm.to_frame(), query_norm.to_frame()
        scaler = ReferenceScaler.fit(ref_log) if config.zscore or config.min_reference_sd is not None else None
        keep = pd.Series(True, index=ref_log.index)
        if config.min_reference_sd is not None:
            keep &= scaler.raw_sd > config.min_reference_sd
        if config.max_reference_mean is not None:
            keep &= ref_log.mean(axis=1).abs() < config.max_reference_mean
        if keep.sum() < 2:
            raise ValueError("Reference feature filtering left fewer than two genes")
        ref_signature = scaler.transform(ref_log).loc[keep] if config.zscore else ref_log.loc[keep]
        query_signature = scaler.transform(query_log).loc[keep] if config.zscore else query_log.loc[keep]
        clustering_result, metacell_result = None, None
        if aracne_runner is not None:
            if work_dir is None:
                raise ValueError("ARACNe inference requires work_dir")
            if clusters is None:
                logger.info("Clustering query cells and selecting resolution")
                options = {"seed": config.seed, **config.clustering}
                clustering_result = cluster_cells(query, **options)
                clusters = clustering_result.labels
            logger.info("Generating query metacells")
            metacell_result = generate_metacells(query, clusters, size_threshold=config.size_threshold,
                                                n_neighbors=config.n_metacell_neighbors, sub_size=config.metacell_subset,
                                                seed=config.seed, batch_size=config.batch_size)
            matrices = metacell_result.raw if config.metacell_source == "raw" else metacell_result.normalized
            logger.info("Running ARACNe3 on %s clusters", len(matrices))
            network_files = aracne_runner.run(matrices, Path(work_dir) / "aracne")
        if network_files is not None:
            network_files = list(network_files)
            if not network_files:
                raise ValueError("No ARACNe networks supplied")
            regulons = [aracne_to_regulon(path, query_norm, mode=config.tfmode) for path in network_files]
        else:
            regulons = [regulons] if isinstance(regulons, Mapping) else list(regulons)
        if config.prune_cutoff is not None:
            regulons = [prune_regulon(net, config.prune_cutoff) for net in regulons]
        if not regulons or any(not net for net in regulons):
            raise ValueError("Empty regulon network")
        logger.info("Scoring reference and query with %s fixed networks", len(regulons))
        viper_options = dict(minsize=config.minsize, adaptive_size=config.adaptive_size, eset_filter=config.eset_filter,
                             batch_size=config.batch_size, combine=config.network_combination)
        ref_activity = viper(ref_signature, regulons, **viper_options)
        query_activity = viper(query_signature, regulons, **viper_options)
        annotation_options = dict(metric=config.metric, drop_constant_rows=config.drop_constant_rows,
                                  batch_size=config.batch_size, return_scores=return_scores)
        logger.info("Transferring reference labels by %s correlation", config.metric)
        prediction = annotate(query_activity, ref_activity, labels, **annotation_options)
        baseline = annotate(query_signature, ref_signature, labels, **annotation_options)
        return SingleViperResult(ref_activity, query_activity, prediction, baseline, ref_signature,
                                 query_signature, regulons, config, clustering_result, metacell_result, scaler)
