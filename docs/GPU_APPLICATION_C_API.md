# GPU cis-eQTL and bulk differential expression in Python and R

C API version 8 exposes the CUDA kernels used by the RapidGLM command-line
programs. Pass a chromosome or a count matrix in one call. The library
batches the work and returns the usual result tables. For high-MOI screens,
see [GPU SCEPTRE](GPU_SCEPTRE_C_API.md).

## Build and use

Follow the [CUDA build and installation instructions](GPU_SCEPTRE_C_API.md#build-and-install-on-linux).
Use the version 8 shared library from this checkout for both bindings.
Set `RAPIDGLM_C_LIBRARY` before importing Python's `rapidglm` and before
installing the R package. Set `CUDA_VISIBLE_DEVICES` before starting the
process to select a card. The current CUDA device must be logical device 0.

Python takes samples in rows. The following examples use zero-based
coefficient indices. Keep the sample order identical across inputs.

```python
import rapidglm

cis = rapidglm.qtl(
    expression, genes, genotypes, variants, covariates,
    family="gaussian", permutations=10000, seed=20261016,
    threads=8, device="cuda",
)
nb = rapidglm.qtl(
    counts, genes, genotypes, variants, covariates, library_sizes=sizes,
    family="nb", permutations=1000, seed=20261016,
    threads=8, device="cuda",
)
de = rapidglm.bulk_de(design, bulk_counts, coefficient=11, threads=8, device="cuda")
ql = rapidglm.edger_ql(design, bulk_counts, coefficient=11, threads=8, device="cuda")
print(cis.attrs["device_used"], cis.attrs["gpu_permutations"])
print(nb.attrs["gpu_null_attempts"], nb.attrs["gpu_null_retries"])
print(de.attrs["gpu_map_searches"], ql.attrs["gpu_tmm_samples"])
```

RapidGLM's `rapidglm.deseq.DeseqDataSet` also takes `device="cuda"`.
Read `dds.uns["device_used"]` after `dds.deseq2()`. Separate packages such as PyDESeq2 keep their own APIs.

R takes features in rows for phenotypes, genotypes and counts. The design
and covariates still have one row per sample. Coefficient indices start at 1.

```r
cis <- rapidglm::qtl(
  expression, genes, genotypes, variants, covariates,
  family = "gaussian", permutations = 10000, seed = 20261016,
  threads = 8, device = "cuda"
)
nb <- rapidglm::qtl(
  counts, genes, genotypes, variants, covariates, library_sizes = sizes,
  family = "nb", permutations = 1000, seed = 20261016,
  threads = 8, device = "cuda"
)
de <- rapidglm::bulk_de(bulk_counts, design, coefficient = 12, threads = 8, device = "cuda")
ql <- rapidglm::edger_ql(bulk_counts, design, coefficient = 12, threads = 8, device = "cuda")
attr(cis, "run")[c("device_used", "gpu_permutations")]
attr(nb, "run")[c("gpu_null_attempts", "gpu_null_retries")]
attr(de, "run")$gpu_map_searches
attr(ql, "run")$gpu_tmm_samples
```

## Which stages run on CUDA

All functions default to `device="cpu"`. Use `"cuda"` to require an eligible
configuration and a visible GPU. Use `"auto"` for CPU fallback if either is
missing. Automatic selection checks eligibility only. It does not predict
speed. Runtime errors such as failed CUDA allocations propagate to the caller.
The [C entry points](C_API.md#qtl-and-bulk-de-device-selection-c-api-version-8)
take the corresponding device flag on each call. The CLI environment
switches do not select the device for a binding call.

| Function | GPU work | Requirements and CPU work |
|---|---|---|
| Gaussian `qtl` | Permutation shuffles, projection and maximum scores | Unweighted projected model, single-precision permutations. Observed tests and beta calibration run on CPU. |
| NB `qtl` | Block scoring and eligible joint NB null refits | At most 4,096 samples and 128 design columns. Scoring uses windows with up to 32,768 variants and 16 million sample–variant entries. Larger windows stay on CPU. The specialized refit path requires eligible lockstep ML fits with default solver controls. |
| DESeq2-style `bulk_de` | Gene-wise and MAP dispersion searches | Binary design, at most 1,024 samples, 12 columns and 100 million count entries. CPU handles exceptional estimates, trend fitting, testing and adjustment. |
| edgeR-style `edger_ql` | TMM reference selection and trimming | TMM enabled, no supplied normalization factors, at most 100 million count entries. CPU sums the weighted values and runs the QL fits, moderation and testing. |

QTL needs a positive permutation budget. Nominal-only scans and Poisson
models use CPU. `device_used` reports the selected backend. Individual
windows, fits or searches may still use CPU. In the CUDA build inspect
`gpu_batches`, `gpu_permutations`, `gpu_variant_scores`, `gpu_shuffles`,
`gpu_null_attempts` and `gpu_null_retries` for QTL. For DE use
`gpu_gene_searches`, `gpu_map_searches` and `gpu_tmm_samples`, and their
corresponding `gpu_gene_retries`, `gpu_map_retries` and `gpu_tmm_retries`.
One GPU call at a time owns the shared application backend in each process.
CPU application calls can run concurrently with one another.


## Command line

Build the CLI and the optional bulk executable with the same CUDA configuration
as the shared library. The JSON input formats are in the [CLI guide](CLI.md).

```sh
cmake --build build-gpu -j4 --target rapidglm_cli rapidglm_gpu_de
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RAPIDGLM_GPU=gaussian build-gpu/rapidglm qtl gaussian.json
RAPIDGLM_GPU=nb RAPIDGLM_GPU_FIT=specialized build-gpu/rapidglm qtl nb.json
RAPIDGLM_DE=cuda build-gpu/rapidglm_gpu_de bulk-de bulk.json
RAPIDGLM_DE=cuda build-gpu/rapidglm_gpu_de edger-ql edger.json
```

The bulk executable also accepts `RAPIDGLM_DE=cpu` for a CPU comparison.
For small jobs, GPU startup and data transfers can outweigh time saved
in the accelerated stages. See [timings across three GPUs](GPU_THREE_CARD_BINDINGS.md).
