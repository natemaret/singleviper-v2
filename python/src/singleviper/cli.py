"""Command line entry point: python -m singleviper --help."""
import argparse
from dataclasses import fields
import json
import logging
from pathlib import Path
import sys
from .io import read_matrix, read_labels
from .pipeline import SingleViper, SingleViperConfig
from .regulon import load_regulons
from .aracne import ARACNeRunner


def main(argv=None):
    parser = argparse.ArgumentParser(description="SingleViper: fixed-network protein activity and reference label transfer")
    parser.add_argument("--reference", required=True, help="Reference TSV/CSV, 10X/Matrix Market directory, RDS, or h5ad")
    parser.add_argument("--query", required=True)
    parser.add_argument("--labels", required=True, help="TSV/CSV with sample ID first column and label column")
    parser.add_argument("--reference-assay", default="counts", help="R/AnnData assay; AnnData .X requires X explicitly")
    parser.add_argument("--query-assay", default="counts")
    parser.add_argument("--label-column", default="label")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--regulons", help="Previously saved regulons.json")
    source.add_argument("--networks", nargs="+", help="Existing ARACNe network TSV files")
    source.add_argument("--aracne", help="ARACNe3 executable for new network inference")
    parser.add_argument("--regulators", action="append", default=[], metavar="NAME=PATH", help="Repeat for tfs, cotfs, surface, sig")
    parser.add_argument("--clusters", help="Optional query sample ID / cluster TSV")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--aracne-args", default="[]", help="JSON list of additional ARACNe3 arguments")
    parser.add_argument("--config", help="JSON object with SingleViperConfig fields")
    parser.add_argument("--output", required=True, help="New, empty output directory")
    parser.add_argument("--save-scores", action="store_true")
    parser.add_argument("--save-signatures", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        settings = json.loads(Path(args.config).read_text()) if args.config else {}
        unknown = set(settings) - {field.name for field in fields(SingleViperConfig)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        config = SingleViperConfig(**settings)
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Output directory must be new or empty; existing results are never deleted")
        kwargs = {"return_scores": args.save_scores}
        if args.regulons:
            kwargs["regulons"] = load_regulons(args.regulons)
        elif args.networks:
            kwargs["network_files"] = args.networks
        else:
            regulator_files = {}
            for item in args.regulators:
                name, sep, path = item.partition("=")
                if not sep or not name or not path or name in regulator_files:
                    raise ValueError("Regulators must be unique NAME=PATH arguments")
                regulator_files[name] = path
            extra = json.loads(args.aracne_args)
            if not isinstance(extra, list) or any(not isinstance(arg, str) for arg in extra):
                raise ValueError("aracne-args must be a JSON list of strings")
            kwargs["aracne_runner"] = ARACNeRunner(args.aracne, regulator_files, threads=args.threads, seed=config.seed, extra_args=extra)
            kwargs["work_dir"] = output
        if args.clusters:
            kwargs["clusters"] = read_labels(args.clusters, column="cluster")
        reference = read_matrix(args.reference, assay=args.reference_assay)
        query = read_matrix(args.query, assay=args.query_assay)
        labels = read_labels(args.labels, column=args.label_column)
        result = SingleViper(config).fit_predict(reference, query, labels, **kwargs)
        result.save(output, include_scores=args.save_scores, include_signatures=args.save_signatures)
        print(f"Saved predictions for {len(result.labels)} cells to {output / 'predictions.tsv'}")
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"singleviper: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
