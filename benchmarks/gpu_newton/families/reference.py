"""Time one-thread, in-memory statsmodels fits, including coefficient SEs."""
import gc
import time
import warnings
import numpy as np
import statsmodels
import statsmodels.api as sm
from threadpoolctl import threadpool_info
from panel import n, p, k, families


def fit(y):
    if family == "nb":
        m = sm.NegativeBinomial(y, x).fit(disp=False)
        assert m.mle_retvals["converged"]
        return np.r_[m.params[:-1], m.bse[:-1], 1 / m.params[-1]]
    m = sm.GLM(y, x, family=fam).fit()
    assert m.converged
    return np.r_[m.params, m.bse, 0.0]


if __name__ == "__main__":
    print(statsmodels.__version__, np.__version__, threadpool_info())
    assert all(t["num_threads"] == 1 for t in threadpool_info())
    warnings.simplefilter("error")
    x = np.fromfile("design.f64", "<f8").reshape(n, p)
    with open("python.times", "x") as times:
        for family in families:
            fam = dict(gaussian=sm.families.Gaussian(), poisson=sm.families.Poisson(),
                       binomial=sm.families.Binomial()).get(family)
            ys = np.fromfile(family + ".f64", "<f8").reshape(k, n)
            fit(ys[0])
            for count in [1, k]:
                for rep in range(1, 10 if count == 1 else 4):
                    gc.collect()
                    start = time.perf_counter()
                    out = np.array([fit(y) for y in ys[:count]])
                    elapsed = time.perf_counter() - start
                    assert np.isfinite(out).all() and elapsed > 0
                    print(family, "statsmodels", count, rep, elapsed*1000, file=times, flush=True)
                    if rep == 1:
                        np.savetxt(f"{family}-statsmodels-{count}.txt", out)
                    print(time.ctime(), family, count, rep, elapsed, flush=True)
