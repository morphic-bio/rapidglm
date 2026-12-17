"""Expand the prepared Gasperini panel for the whole-screen benchmark.

Run in the directory produced by scripts/prepare_benchmark_data.py gasperini.
Output is about 0.93 GB. Preserve the input order of each control family.
"""
import csv
from pathlib import Path


def main():
    with Path("pairs.tsv").open() as f:
        pairs = list(csv.DictReader(f, delimiter="\t"))
    targets = sorted({p["target"] for p in pairs if p["kind"] == "discovery"})
    with Path("responses.mtx").open() as f:
        genes, cells, _ = map(int, next(line for line in f if not line.startswith("%")).split())
    negatives = [p for p in pairs if p["kind"] == "negative"]
    positives = [p for p in pairs if p["kind"] == "positive"]
    if (cells, genes, len(targets), len(negatives), len(positives)) != (207324, 7418, 3776, 5000, 130):
        raise ValueError("Expected the prepared Gasperini panel with the original sampling seed")
    with Path("pairs_tier3.tsv").open("x") as f:
        f.write("response\ttarget\tkind\n")
        suffixes = [f"\t{target}\tdiscovery\n" for target in targets]
        for i in range(genes):
            prefix = str(i)
            f.write("".join(prefix + suffix for suffix in suffixes))
        for p in negatives + positives:
            f.write(f"{p['response']}\t{p['target']}\t{p['kind']}\n")


if __name__ == "__main__":
    main()
