"""SingleViper: regulatory-network activity followed by reference annotation."""
from .data import ExpressionMatrix
from .pipeline import SingleViper, SingleViperConfig, SingleViperResult
from .aracne import ARACNeRunner
from .regulon import Regulon, TFModeFit, aracne_to_regulon, prune_regulon, load_regulons, save_regulons
from .enrichment import area, viper
from .annotation import annotate, recode_labels
from .clustering import cluster_cells
from .metacells import generate_metacells
from .preprocessing import normalize, reference_zscore, qc_metrics, filter_counts
from .evaluation import thin_to_depth, evaluate, matched_fidelity
from .io import read_matrix, write_matrix, read_labels

__version__ = "0.1.0"

__all__ = ["ExpressionMatrix", "SingleViper", "SingleViperConfig", "SingleViperResult", "ARACNeRunner",
           "Regulon", "TFModeFit", "aracne_to_regulon", "prune_regulon", "load_regulons", "save_regulons",
           "area", "viper", "annotate", "recode_labels", "cluster_cells", "generate_metacells",
           "normalize", "reference_zscore", "qc_metrics", "filter_counts", "thin_to_depth", "evaluate", "matched_fidelity",
           "read_matrix", "write_matrix", "read_labels"]
