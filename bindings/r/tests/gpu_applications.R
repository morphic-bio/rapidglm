# Run against an R installation linked to the CUDA-enabled shared library.
if (Sys.getenv("RAPIDGLM_TEST_CUDA") == "1") {
  library(rapidglm)
  set.seed(418)
  n <- 160L
  x <- cbind(1, rep(0:1, n / 2))
  y <- matrix(rnbinom(n * 512L, size = 3, mu = 25), nrow = 512L)
  cpu <- bulk_de(y, x, threads = 2)
  gpu <- bulk_de(y, x, device = "cuda", threads = 2)
  run <- attr(gpu, "run")
  stopifnot(attr(cpu, "run")$device_used == "cpu", run$device_used == "cuda",
            run$gpu_gene_searches > 0, run$gpu_map_searches > 0,
            identical(cpu$status, gpu$status), isTRUE(all.equal(cpu$padj, gpu$padj, tolerance = 1e-6)))
  cpu <- edger_ql(y, x, threads = 2)
  gpu <- edger_ql(y, x, device = "cuda", threads = 2)
  run <- attr(gpu, "run")
  stopifnot(run$device_used == "cuda", run$gpu_tmm_samples > 0,
            identical(attr(cpu, "run")$norm_factors, run$norm_factors),
            identical(cpu$FDR, gpu$FDR))
  fallback <- edger_ql(y, x, normalization = "none", device = "auto", threads = 2)
  stopifnot(attr(fallback, "run")$device_used == "cpu")

  g <- matrix(rbinom(n * 40L, 2, 0.3), nrow = 40L)
  variants <- data.frame(id = paste0("v", 1:40), chrom = "22", position = 1:40)
  info <- data.frame(id = letters[1:3], chrom = "22", start = 1:3, end = 1:3)
  z <- cbind(rnorm(n), rnorm(n))
  for (family in c("gaussian", "nb", "gaussian")) {
    test <- function(device) qtl(y[1:3, ], info, g, variants, z, family = family, device = device,
                                 permutations = 65, threads = 2, seed = 7)
    gpu <- test("cuda")
    cpu <- test("cpu")
    run <- attr(gpu, "run")
    stopifnot(run$device_used == "cuda", attr(cpu, "run")$gpu_permutations == 0,
              run$gpu_permutations > 0, run$gpu_variant_scores > 0,
              identical(cpu$lead_variant, gpu$lead_variant),
              identical(cpu$permutation_p, gpu$permutation_p))
    if (family == "nb") stopifnot(run$gpu_null_attempts > 0)
    else stopifnot(run$gpu_shuffles > 0, run$gpu_null_attempts == 0)
  }
  cat("CUDA bulk DE, edgeR and QTL R checks passed\n")
}
