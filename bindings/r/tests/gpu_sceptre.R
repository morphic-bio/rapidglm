# Set RAPIDGLM_TEST_CUDA=1 after installing against a CUDA-enabled librapidglm_c.
if (Sys.getenv("RAPIDGLM_TEST_CUDA") == "1") {
  library(rapidglm)
  set.seed(418)
  n <- 1200L
  y <- matrix(rnbinom(n * 3L, size = 3, mu = 4), nrow = 3L)
  a <- matrix(rbinom(n * 4L, 1, 0.02), nrow = 4L)
  x <- cbind(1, rnorm(n))
  guides <- data.frame(id = letters[1:4], target = LETTERS[1:4], non_targeting = FALSE)
  pairs <- expand.grid(target = guides$target, response = 1:3, stringsAsFactors = FALSE)
  pairs$kind <- "discovery"
  test <- function(device, ...) sceptre(y, a, x, guides, pairs, moi = "high", cell_qc = FALSE,
                                        min_nonzero = 1, device = device, threads = 2, ...)
  for (method in c("alias_philox", "hazard", "hazard_philox")) {
    x[, 2] <- rnorm(n)
    gpu <- test("cuda", crt_draw = method, budgets = c(99, 999))
    run <- attr(gpu, "run")
    stopifnot(run$device_used == "cuda", run$crt_draw_used == method,
              run$gpu_draws == sum(gpu$draws), run$gpu_counted_pairs == nrow(pairs),
              all(gpu$approximation == 0))
    cpu <- test("cpu", crt_draw = method, budgets = c(99, 999), approximation = "no_approximation")
    stopifnot(attr(cpu, "run")$gpu_draws == 0)
    for (key in c("response", "target", "status", "draws", "p_value", "adjusted_p"))
      stopifnot(identical(cpu[[key]], gpu[[key]]))
  }
  adaptive <- test("cuda", gasperini_tier2 = TRUE)
  grid <- sceptre_grid(y, a, x, guides, guides$target, moi = "high", cell_qc = FALSE,
                       min_nonzero = 1, device = "auto", gasperini_tier2 = TRUE, threads = 2)
  stopifnot(attr(grid, "run")$device_used == "cuda",
            attr(grid, "run")$crt_draw_used == "alias_philox",
            sum(attr(grid, "tally")$passing) == nrow(pairs),
            identical(grid$draws, adaptive$draws), identical(grid$p_value, adaptive$p_value),
            identical(grid$adjusted_p, adaptive$adjusted_p))
  # SCEPTRE 0.99.0's stages with the draws and every model on the device.
  device <- test("cuda", legacy_gpu = TRUE, seed = 7)
  run <- attr(device, "run")
  stopifnot(run$device_used == "cuda", run$crt_draw_used == "alias_philox",
            all(device$draws %in% c(499, 5498)), run$gpu_draws == sum(device$draws),
            run$gpu_null_attempts > 0, run$gpu_null_retries == 0,
            run$gpu_assignment_attempts > 0, run$gpu_assignment_retries == 0,
            run$cpu_effect_fits == 0, !is.null(run$legacy_bounded_nulls),
            run$legacy_dense_pairs == 0,
            identical(device, test("auto", legacy_gpu = TRUE, seed = 7)))
  # The seed is the run's: other draws, the same statistics.
  other <- test("cuda", legacy_gpu = TRUE, seed = 8)
  stopifnot(identical(device$statistic, other$statistic), !identical(device$p_value, other$p_value))
  # A setting that needs the CPU is an error, not a slower run.
  for (case in list(list("cpu"), list("cuda", legacy = TRUE), list("cuda", crt_draw = "hazard"),
                    list("cuda", fit_check = "strict"), list("cuda", gasperini_tier2 = TRUE)))
    stopifnot(inherits(try(do.call(test, c(case, list(legacy_gpu = TRUE))), silent = TRUE),
                       "try-error"))
  # A target assigned in many cells has no alias table: the device draws its cells too.
  a[1, ] <- rbinom(n, 1, 0.3)
  dense <- test("cuda", legacy_gpu = TRUE, seed = 7)
  run <- attr(dense, "run")
  stopifnot(run$legacy_dense_pairs > 0,
            run$legacy_dense_pairs == sum(dense$target == "A" & dense$draws > 0),
            run$gpu_draws == sum(dense$draws), run$gpu_null_retries == 0,
            run$gpu_assignment_retries == 0, run$cpu_effect_fits == 0,
            inherits(try(test("cuda", legacy_gpu = TRUE, crt_draw = "hazard_philox"),
                         silent = TRUE), "try-error"))
  cat("CUDA SCEPTRE R checks passed\n")
}
