# Four GLM families on one GPU

This is a benchmark of the C++ routines. The trial fits one or many
responses. No released general-purpose GLM binding dispatches these calls to
a GPU. The CUDA paths for eQTL permutations and SCEPTRE resampling measure
different work.

## Reproduction

Build the CUDA Newton target in the source tree with CUDA 12.3, architecture
89 and GCC 11. The same tree supplies the headers.
Use an empty working directory containing the files from this directory.
Set ROOT to the checkout, BUILD to its CMake build directory, DEPS to the
directory containing liblapacke.a and its include directory, and GPU_LOCK
to the host's advisory lock file for the RTX 4080.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
bash build.sh "$ROOT" "$BUILD" "$DEPS"
python3 panel.py > input.sha256
taskset -c 20 Rscript --vanilla reference.R > R.log 2>&1 &
r_pid=$!
taskset -c 21 python3 reference.py > python.log 2>&1 &
python_pid=$!
bash run.sh "$GPU_LOCK" > queue.log 2>&1
wait "$r_pid"
wait "$python_pid"
python3 summarize.py
```

Use the recorded CPU affinity only on the matching topology. Each invocation
of families reads a matrix and one or 96 responses into memory before timing.
The data are doubles with contiguous rows of X and contiguous response
vectors. The CPU and GPU have their native host layouts ready at entry.
The program times calls, excluding process launch, disk I/O and validation.
The first GPU call in a process includes CUDA context and workspace setup.
It does not include starting the process or loading the executable.

## Calling the kernels

- Poisson and negative binomial use `gpu_newton::Solver(n,p,count)` followed
  by `run` with the tuned policy. For a single model set count to one. The
  optional resident policy uses one block per negative binomial response.
- The binomial benchmark calls `gpu_newton::assignments` on sufficient
  statistics. It requires a leading intercept, at most seven columns, binary
  outcomes and no offsets. The benchmark adds GPU products to form X'y from
  the dense responses and to calculate Fisher information for standard errors.
- For Gaussian regression, the benchmark uses cuBLAS for X'X and X'Y, the
  RapidGLM scaled Cholesky factor on the host for the six-column solve and
  covariance, and a CUDA kernel for squared residuals. These are new benchmark
  routines. They do not invoke the Gaussian cis-QTL permutation implementation.

The benchmark times all necessary transfers, including returning the compact
estimates and uncertainty. Each call starts from the data in host memory.
Warm calls reuse the workspace where available. They still process the
design and responses. The assignment solver also allocates its own scratch
space each time. The series measurement calls the one-response solver for all
96 distinct outcomes with the same workspace. The batch measurement uses the
identical inputs with a batch size of 96.

## Scope of the checks

The tests cover unweighted full-rank simulated data with no offsets, no
pathological cases and an interior solution. The harness stops for an
unresolved fit, unexpected shape or invalid standard error. It checks
coefficients, standard errors, log likelihood and NB size against CPU fits
on every measured call. External references have their own convergence and
covariance conventions. Their differences are recorded separately.
Timings on the shared workstation are exploratory and vary with other jobs
using the memory channels. R and Python make all 96 calls and extract standard
errors. We did not extrapolate from one response.
