# RapidGLM GPU speedups in the CLI, Python and R

The SCEPTRE timings here are for a subset. See the [whole screen](GPU_CRT.md) for the comparison with R SCEPTRE.

Each cell lists **CLI / Python / R**, in that order. Each speedup is the median
time for RapidGLM on eight CPU cores divided by its median CUDA time on
the same host in the same interface. A number below 1 means CPU was faster.
QTL row labels give permutations per gene.

## In-memory speedups (×)

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| SCEPTRE, Gasperini | 18.52 / 17.96 / 17.08 | 57.04 / 46.49 / 40.59 | 53.75 / 47.62 / 39.50 |
| Gaussian eQTL, 10,000 | 4.29 / 4.18 / 4.16 | 11.68 / 11.43 / 11.31 | 6.98 / 6.55 / 6.69 |
| NB eQTL, 64 | 6.70 / 6.37 / 6.42 | 13.45 / 13.57 / 13.31 | 10.24 / 9.36 / 9.67 |
| DESeq2 | 1.15 / 1.07 / 1.04 | 1.46 / 1.38 / 1.36 | 1.44 / 1.36 / 1.33 |
| edgeR | 1.09 / 0.98 / 0.96 | 1.10 / 0.98 / 1.02 | 1.08 / 0.93 / 0.94 |

## GPU call times (seconds)

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| SCEPTRE, Gasperini | 5.26 / 5.48 / 5.80 | 2.82 / 3.34 / 3.86 | 1.94 / 2.21 / 2.68 |
| Gaussian eQTL, 10,000 | 6.75 / 6.98 / 7.06 | 7.02 / 7.26 / 7.35 | 4.59 / 4.99 / 4.87 |
| NB eQTL, 64 | 6.60 / 7.03 / 6.92 | 6.64 / 6.73 / 6.85 | 4.06 / 4.52 / 4.36 |
| DESeq2 | 2.88 / 3.24 / 3.41 | 3.93 / 4.36 / 4.79 | 3.29 / 3.63 / 4.02 |
| edgeR | 0.94 / 1.24 / 1.42 | 2.04 / 2.62 / 2.91 | 1.19 / 1.62 / 2.02 |
| NB eQTL, 1,000 | 75.37 / 76.34 / 76.36 | 44.63 / 42.24 / 42.60 | 23.63 / 24.33 / 24.22 |

Each run used eight host cores. The RTX 4060 used Core i9-13900KF performance
cores and the RTX 4080 used efficiency cores of the same CPU model. Both
workstations had concurrent CPU work. The RTX 6000 Ada used Threadripper
PRO 5965WX cores. The absolute timings include differences in host hardware
and allocation.

## CPU call times (seconds)

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| SCEPTRE, Gasperini | 97.41 / 98.36 / 99.06 | 161.04 / 155.43 / 156.61 | 104.08 / 105.30 / 105.82 |
| Gaussian eQTL, 10,000 | 28.93 / 29.19 / 29.36 | 82.02 / 82.96 / 83.13 | 32.06 / 32.71 / 32.57 |
| NB eQTL, 64 | 44.22 / 44.75 / 44.44 | 89.26 / 91.26 / 91.22 | 41.52 / 42.33 / 42.16 |
| DESeq2 | 3.30 / 3.47 / 3.56 | 5.74 / 6.03 / 6.51 | 4.72 / 4.94 / 5.33 |
| edgeR | 1.02 / 1.22 / 1.36 | 2.24 / 2.56 / 2.95 | 1.29 / 1.51 / 1.90 |

## Fresh-process speedups (×)

The process timer includes program or interpreter startup, input decoding,
computation, result conversion and output. In-memory timers start with the
input matrices already loaded. The CLI timer covers its C++ application
function. The binding timers include marshaling inputs and constructing the
return object. The bulk CLI overlaps CUDA initialization with input loading.
The first binding call initializes CUDA inside the call timer.

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| SCEPTRE, Gasperini | 17.05 / 16.25 / 12.54 | 45.03 / 34.87 / 21.28 | 39.20 / 26.65 / 18.44 |
| Gaussian eQTL, 10,000 | 4.20 / 3.98 / 3.82 | 11.41 / 10.50 / 9.88 | 6.68 / 5.35 / 5.62 |
| NB eQTL, 64 | 6.56 / 6.03 / 5.82 | 13.13 / 12.36 / 11.51 | 9.71 / 7.43 / 7.91 |
| DESeq2 | 1.08 / 1.05 / 1.02 | 1.34 / 1.20 / 1.16 | 1.29 / 1.22 / 1.13 |
| edgeR | 0.95 / 0.97 / 0.98 | 1.04 / 0.99 / 1.02 | 0.94 / 0.95 / 0.98 |

### GPU process times (seconds)

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| SCEPTRE, Gasperini | 5.74 / 6.09 / 8.08 | 3.59 / 4.49 / 7.53 | 2.68 / 4.02 / 5.92 |
| Gaussian eQTL, 10,000 | 6.91 / 7.44 / 7.90 | 7.20 / 7.96 / 8.54 | 4.82 / 6.35 / 5.98 |
| NB eQTL, 64 | 6.76 / 7.49 / 7.77 | 6.81 / 7.43 / 8.03 | 4.29 / 5.87 / 5.46 |
| DESeq2 | 3.60 / 4.04 / 7.44 | 4.90 / 6.24 / 11.03 | 4.21 / 5.59 / 9.70 |
| edgeR | 1.65 / 2.09 / 5.50 | 2.98 / 4.11 / 9.15 | 2.11 / 3.60 / 7.74 |
| NB eQTL, 1,000 | 75.54 / 76.82 / 77.19 | 44.81 / 42.89 / 43.75 | 23.87 / 25.68 / 25.33 |

### CPU process times (seconds)

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| SCEPTRE, Gasperini | 97.90 / 99.01 / 101.35 | 161.80 / 156.45 / 160.26 | 104.90 / 107.21 / 109.18 |
| Gaussian eQTL, 10,000 | 29.03 / 29.60 / 30.15 | 82.17 / 83.58 / 84.35 | 32.22 / 34.00 / 33.60 |
| NB eQTL, 64 | 44.32 / 45.15 / 45.24 | 89.40 / 91.87 / 92.44 | 41.67 / 43.61 / 43.17 |
| DESeq2 | 3.90 / 4.25 / 7.57 | 6.55 / 7.49 / 12.76 | 5.43 / 6.82 / 10.93 |
| edgeR | 1.57 / 2.02 / 5.41 | 3.11 / 4.06 / 9.35 | 1.99 / 3.44 / 7.55 |

## Repeated calls in a single session (×)

These cells list **Python / R**. Each language loaded one thyroid panel,
warmed up once on each backend, and alternated order across four timed
rounds. The benchmark checked that the repeated tables reproduced the
first result on the same backend.

| Application | RTX 4060 | RTX 4080 | RTX 6000 Ada |
|---|---:|---:|---:|
| DESeq2 | 1.13 / 1.10 | 1.44 / 1.39 | 1.46 / 1.40 |
| edgeR | 1.03 / 1.02 | 1.07 / 1.09 | 1.06 / 1.06 |

## Workloads and agreement

- **SCEPTRE** used the high-MOI Gasperini subset
  with 207,324 cells, 96 genes, 100 targets, 9,600 listed pairs and 9,220
  passing QC. Both backends used direct empirical counting with independent
  alias-Philox draws, 499 for screening and 99,999 total for 182 continuing
  pairs. All runs used 22,709,780 draws, with identical p-values and BH
  adjustments. This subset had zero discoveries. These are timings for
  matched RapidGLM work on a subset. The full screen, the adaptive preset
  and the reference R package require separate comparisons.
- **Geuvadis chromosome 22** used 580 genes, 462 samples, 89,287 variants,
  42 covariates and ±1 Mb windows. Gaussian mapping used inverse-normalized
  expression. NB used counts and library-size offsets. Each GPU at 1,000
  NB permutations ran 580,000 null refits and scored 2,732,676,000
  variant–permutation combinations. This depth has one GPU run per
  interface. The CPU comparison uses 64 permutations per gene.
- **Thyroid** used 28,769 genes, 647 samples and the last of 12 binary design
  columns. DESeq2 offloads gene-wise and MAP dispersion estimation. The
  edgeR CUDA path handles TMM reference selection and trimming. QL fits,
  moderation and testing run on the CPU.

For the first CLI output on each card, the three pairwise comparisons agreed
on all lead variants and all threshold decisions. The largest cross-system
difference in Gaussian beta p-values was 3.06 × 10⁻⁸ or less. NB beta
p-values differed by less than 8 × 10⁻¹³ at either depth. The checks counted
261 Gaussian, 210 NB (64) and 209 NB (1,000) genes with unadjusted
gene-level beta p ≤ 0.05. This cutoff is a reproducibility check without
correction across genes. DESeq2 had 7,178 genes at adjusted p ≤ 0.10 and
edgeR had 5,730 at FDR ≤ 0.05.
