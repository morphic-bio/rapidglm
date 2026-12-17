# rapidglm (Python)

Bulk differential expression, SCEPTRE-method perturbation analysis, score scans,
cis-QTL mapping and batch GLM fits with the RapidGLM engine, plus statsmodels-compatible GLM
fitting.

The native fit, application and special-function entry points accept
`division="slow"` or `division="fast"`. The default `None` inherits
`RAPIDGLM_DIVISION`, read on first native use; the build default is `slow`.
An explicit value applies only to that call and its workers, and is restored
after errors. Application results record the resolved mode in
`result.attrs["division"]`.

## Applications (C interface)

```python
import rapidglm

# counts: samples x genes (array, DataFrame or SciPy sparse); design: samples x columns
res = rapidglm.bulk_de(design, counts, lfc_shrink="normal", threads=8)
res.attrs["size_factors"]

# responses: cells x genes; assignments: cells x guides
res = rapidglm.sceptre(design, responses, assignments, guides, pairs, moi="high", threads=8)
# every target against every response, without a list: rows for the pairs that
# pass pair QC, and a tally of the others by target
res, tally = rapidglm.sceptre_grid(design, responses, assignments, guides,
                                   discovery_targets, negative_targets, moi="high", threads=8)

# cis-QTL mapping (1.6.1): phenotypes samples x phenotypes, genotypes samples x variants
# (copies of allele 1: 0, 1, 2, NaN or negative = missing); the tables of `rapidglm qtl`
res = rapidglm.qtl(phenotypes, pheno_info, genotypes, variant_info, covariates,
                   family="nb", library_sizes=sizes, permutations=1000, threads=8)
res, pairs = rapidglm.qtl(..., nominal=True)   # also every variant-phenotype pair
```

`qtl` takes the samples in the same order in every input (nothing is matched by
ID). `pheno_info` has one row per phenotype with the columns `chrom`, `start`,
`end` and `id` (BED coordinates: zero-based, half-open); `variant_info` one row per
variant with `chrom`, `position` (1-based), `id` and optionally `allele1` and
`allele2`. Genotype calls are kept as PLINK's two-bit codes inside the library;
integer arrays use a byte per call on the way in. Variants on chromosomes without a
phenotype are ignored. Arguments are the CLI's `qtl` keys (`family`, `window`,
`permutations`, `min_maf`, `nominal`, `seed`, `threads`, `permutation_precision`,
`permutation_fits` and the generic model controls); see
[docs/CLI.md](../../docs/CLI.md#cis-qtl-mapping-qtl). It needs C API version 5
(`librapidglm_c` 1.6.1 or later).

For [CUDA SCEPTRE](../../docs/GPU_SCEPTRE_C_API.md), load the optional GPU
shared library and pass `device="cuda"` to `sceptre` or `sceptre_grid`.
`rapidglm.cuda_available()` checks availability. Inspect `res.attrs["gpu_draws"]`
for the number of draws that actually ran on the GPU.

With [C API version 8](../../docs/GPU_APPLICATION_C_API.md), pass
`device="cuda"` to `qtl` for Gaussian or NB permutations, `bulk_de` or
`rapidglm.deseq.DeseqDataSet` for DESeq2 dispersion searches and `edger_ql`
for TMM normalization. The default is `"cpu"`. Use `"auto"` for CPU fallback.
Check `result.attrs["device_used"]` or `dds.uns["device_used"]` after a fit.

`bulk_de`, `edger_ql`, `sceptre`, `scan`, `qtl` and `fit_batch` call `librapidglm_c` through
ctypes ([docs/C_API.md](../../docs/C_API.md)); nothing is compiled for Python.
Arguments take the CLI configuration keys and values
([docs/CLI.md](../../docs/CLI.md)). Results are pandas DataFrames with the
CLI's columns; run-level values are in `.attrs`. Gene names come from DataFrame
column names. Build the library and point the module at it:

```sh
cmake -S . -B build $(scripts/local_deps.sh) && cmake --build build --target rapidglm_c
export RAPIDGLM_C_LIBRARY=$PWD/build/librapidglm_c.so PYTHONPATH=$PWD/bindings/python
python3 bindings/python/tests/test_capi.py build/rapidglm
```

The test checks every column against the CLI bit for bit: bulk-de with
shrinkage, contrasts, joint LRTs and local trends; fit; permutation and
asymptotic scans; three SCEPTRE configurations; and `qtl` for the Gaussian,
Poisson and NB families with permutations at one and several threads, including
the nominal pairs, against PLINK and BED inputs of the CLI.

`rapidglm.special` has the engine's special functions for float64 arrays of any
shape: `log`, `log1p`, `exp`, `digamma` and `trigamma` (RapidGLM's; digamma and
trigamma for x >= 0) and `lgamma` (libm in slow mode; the own positive kernel
in fast mode), with `out=`, through the
same library; `tests/test_special.py` checks RapidGLM's against the C++ values
bit for bit and all of them against NumPy and SciPy.

## PyDESeq2-style interface

`rapidglm.deseq` offers PyDESeq2's workflow and argument names on the same
engine. It was designed from PyDESeq2's published documentation; no code is
shared.

```python
from rapidglm.deseq import DeseqDataSet, DeseqStats

dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~batch + condition", n_cpus=8)
dds.deseq2()
ds = DeseqStats(dds, contrast=["condition", "B", "A"])
ds.summary()          # ds.results_df: baseMean, log2FoldChange, lfcSE, stat, pvalue, padj
ds.lfc_shrink(coeff="condition[T.B]")  # normal prior
```

Design formulas give patsy's design matrices (factor and numeric main
effects, and interactions of terms present as main effects). A test run that
matches the dataset's own run is reused. Differences from PyDESeq2:
- `lfc_shrink` uses DESeq2's normal prior, not apeGLM;
- `varm["LFC"]` holds no full coefficient matrix;
- VST, plots, `lfc_null`, `alt_hypothesis`, `control_genes` and iterative size
  factors raise `NotImplementedError`.

`tests/test_deseq.py` checks design matrices against patsy and every result
column against `bulk_de`. On airway (`~cell + dex`) it checks them against the
CLI bit for bit.

## PyDESeq2 inference back end

PyDESeq2 (MIT) takes an `inference` object implementing its documented
`Inference` interface. `rapidglm.pydeseq2.RapidGLMInference` replaces its
per-gene NB fits (`irls`), dispersion estimates (`alpha_mle`) and Wald tests
with RapidGLM's batch versions. Everything else is PyDESeq2's own:

```python
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from rapidglm.pydeseq2 import RapidGLMInference

inference = RapidGLMInference(n_cpus=8)
dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", inference=inference)
dds.deseq2()
DeseqStats(dds, contrast=["condition", "B", "A"], inference=inference).summary()
```

The Wald test matches PyDESeq2's to rounding. The fit checks also compare
optima when fits and dispersions differ:
- PyDESeq2's IRLS floors means at `min_mu` while fitting;
- its L-BFGS-B stops early;
- genes that start at the dispersion floor keep it, as in DESeq2.

`tests/test_pydeseq2.py` checks each replaced method against PyDESeq2's on
identical inputs, and whole analyses against each other. The module was
written against PyDESeq2's published interface; PyDESeq2 is run as a black
box.

## statsmodels drop-in

```python
import statsmodels.api as sm
import rapidglm.statsmodels as rsm

result = rsm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(depth)).fit()
result.summary(); result.conf_int(); result.get_prediction(X_new)
```

`rsm.GLM` subclasses `statsmodels.api.GLM` and returns statsmodels
`GLMResults`, including robust covariances via `cov_type`. Gaussian (identity),
Poisson (log), binomial (logit, including trial counts) and negative binomial
with fixed alpha (log) are fitted natively with offsets, exposure, frequency
and variance weights. Other families or links, non-IRLS methods, extra fit
options and rank-deficient designs use statsmodels' own fitting (and so keep its
pseudo-inverse behaviour). `rapidglm.fit()` exposes the engine directly,
including negative binomial with maximum-likelihood theta.

Build from the repository root (pybind11 required):

```sh
cmake -S . -B build -DRAPIDGLM_PYTHON=ON -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir) \
      -DPython_EXECUTABLE=$(which python3) $(scripts/local_deps.sh)
cmake --build build --target _rapidglm
PYTHONPATH=bindings/python python3 bindings/python/tests/test_statsmodels.py
```

The module links the same LAPACKE/BLAS as the C++ library; set
`OPENBLAS_NUM_THREADS=1` when calling it from several threads.
