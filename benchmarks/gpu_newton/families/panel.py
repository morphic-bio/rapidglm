"""Simulated GLMs for the common six-column design in the CUDA trial."""
import hashlib
from pathlib import Path
import numpy as np

n, p, k = 100_000, 6, 96
families = ("gaussian", "poisson", "binomial", "nb")


def write(name, x):
    path = Path(name + ".f64")
    np.asarray(x, dtype="<f8", order="C").tofile(path)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    rng = np.random.default_rng(20261216)
    x = np.column_stack((np.ones(n), rng.normal(size=(n, p - 1))))
    write("design", x)
    for family in families:
        beta = rng.normal(0, 0.3 / np.sqrt(p), size=(k, p))
        beta[:, 0] = 0 if family == "binomial" else 0.5
        eta = beta @ x.T
        if family == "gaussian":
            y = rng.normal(eta)
        if family == "poisson":
            y = rng.poisson(np.exp(eta))
        if family == "binomial":
            y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
        if family == "nb":
            y = rng.negative_binomial(2, 2 / (2 + np.exp(eta)))
        write(family, y)
