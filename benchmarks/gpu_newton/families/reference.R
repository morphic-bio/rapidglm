# Usage: Rscript --vanilla reference.R
options(digits = 17, warn = 2)
n <- 100000L
p <- 6L
k <- 96L
read <- function(name, size) {
    x <- readBin(paste0(name, ".f64"), double(), size, endian = "little")
    stopifnot(length(x) == size, all(is.finite(x)))
    x
}
X <- matrix(read("design", n*p), n, p, byrow = TRUE)
invisible(loadNamespace("MASS"))
cat(R.version.string, as.character(packageVersion("MASS")), sessionInfo()$BLAS, "\n")
for (model in c("gaussian", "poisson", "binomial", "nb")) {
    ys <- lapply(asplit(matrix(read(model, n*k), n, k), 2L), as.vector)
    fam <- switch(model, gaussian=gaussian(), poisson=poisson(), binomial=binomial())
    for (tool in if (model == "nb") "glm.nb" else c("glm", "glm.fit")) {
        fit <- function(y) {
            m <- switch(tool, glm=stats::glm(y ~ X - 1, family=fam),
                        glm.fit=stats::glm.fit(X, y, family=fam),
                        glm.nb=MASS::glm.nb(y ~ X - 1))
            if (tool == "glm.fit") class(m) <- c("glm","lm")
            stopifnot(m$converged, m$rank == p)
            c(unname(m$coefficients), unname(coef(summary(m))[,2L]),
              if (model == "nb") m$theta else 0)
        }
        run <- function(count) {
            out <- matrix(0, count, 2L*p + 1L)
            for (j in seq_len(count)) out[j,] <- fit(ys[[j]])
            out
        }
        tmp <- run(1L)
        stopifnot(all(is.finite(tmp)))
        for (count in c(1L, k)) {
            for (rep in seq_len(if (count == 1L) 9L else 3L)) {
                gc()
                start <- proc.time()[["elapsed"]]
                results <- run(count)
                elapsed <- proc.time()[["elapsed"]] - start
                stopifnot(all(is.finite(results)), elapsed > 0)
                cat(model, tool, count, rep, elapsed*1000, "\n", file="R.times", append=TRUE)
                if (rep == 1L)
                    write.table(results, sprintf("%s-%s-%d.txt", model,tool,count),
                                quote=FALSE, row.names=FALSE, col.names=FALSE)
                cat(format(Sys.time(),tz="UTC"), model, tool, count, rep, elapsed, "\n")
            }
        }
    }
}
