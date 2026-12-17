"""A runnable example requiring no R, network access, or ARACNe installation."""
import argparse
import numpy as np
import pandas as pd
from singleviper import SingleViper, SingleViperConfig, Regulon, evaluate


def make_data(seed=42):
    rng = np.random.default_rng(seed)
    genes = pd.Index([f"G{i}" for i in range(240)])
    reference_labels = np.repeat(["B cell", "T cell", "Myeloid"], 8)
    query_labels = np.repeat(["B cell", "T cell", "Myeloid"], 30)
    def counts(labels, prefix):
        rates = np.full((len(genes), len(labels)), 2.0)
        for i, label in enumerate(["B cell", "T cell", "Myeloid"]):
            rates[i * 80:(i + 1) * 80, labels == label] = 18.0
        return pd.DataFrame(rng.poisson(rates), index=genes, columns=[f"{prefix}{j}" for j in range(len(labels))])
    reference, query = counts(reference_labels, "ref"), counts(query_labels, "query")
    network = {f"TF{i}": Regulon(tuple(genes[i * 20:(i + 1) * 20]), np.ones(20), np.linspace(1, 0.4, 20)) for i in range(12)}
    return reference, query, pd.Series(reference_labels, index=reference.columns), pd.Series(query_labels, index=query.columns), network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="synthetic_output")
    args = parser.parse_args()
    reference, query, labels, truth, network = make_data()
    config = SingleViperConfig(n_genes=None, minsize=15)
    result = SingleViper(config).fit_predict(reference, query, labels, regulons=network)
    result.save(args.output)
    metrics = evaluate(result.labels, truth)
    print(f"Synthetic accuracy: {metrics.accuracy:.3f}; purity: {metrics.purity:.3f}")
    print(f"Predictions saved to {args.output}/predictions.tsv")


if __name__ == "__main__":
    main()
