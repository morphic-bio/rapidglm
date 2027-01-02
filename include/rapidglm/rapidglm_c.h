/* RapidGLM C interface: a stable C ABI over the header-only C++ library, for
 * language bindings (Python, Rust, Julia, R, ...). Link against librapidglm_c.
 *
 * Conventions
 * - Every call that can fail returns RAPIDGLM_OK (0) or an error code; the
 *   message of the last error on the calling thread is rapidglm_last_error().
 *   No C++ exception crosses this interface.
 * - Dense matrices are row-major. Sparse matrices are compressed sparse column
 *   (CSC) with observations (samples, cells) as rows and features as columns,
 *   sorted unique row indices within each column, and size_t indices.
 * - Option structs start with `struct_size`; fill them with the matching
 *   *_init function first, then change fields. Fields are only ever appended,
 *   so a caller built against an older header keeps working: fields beyond its
 *   struct_size take their defaults. rapidglm_fit_options is embedded in other
 *   option structs and therefore never grows; new model settings are appended
 *   to the outer structs.
 * - Results are tables (rapidglm_table) owned by the caller and released with
 *   rapidglm_table_free. Columns are numeric (double; NaN for missing) or text;
 *   their names match the CLI's output tables. Run-level values are scalars or
 *   vectors on the table.
 */
#ifndef RAPIDGLM_C_H
#define RAPIDGLM_C_H

#include <stddef.h>
#include <stdint.h>

#if defined(RAPIDGLM_CUDA_C_API) && defined(__GNUC__)
#pragma GCC visibility push(default)
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* Version 8: optional device selection for bulk DE, edgeR QL and cis-QTL.
 * Version 7: optional CUDA SCEPTRE entry points. Existing option structs
 * and CPU entry points are unchanged.
 * Version 6 was used only by development builds.
 * Version 5 (1.6.1): rapidglm_qtl, cis-QTL mapping, with rapidglm_qtl_options,
 * rapidglm_qtl_genotypes and rapidglm_qtl_phenotypes. Nothing of version 4 changed.
 * Version 4 (1.6.0): the crt_draw_used scalar of the sceptre and scan tables,
 * the special functions rapidglm_<f>_array and rapidglm_special_path,
 * null_start and batch_scoring appended to rapidglm_sceptre_options, and the
 * null_start_used, null_refined and null_cold_refits scalars of the
 * rapidglm_sceptre table. Version 3 was used only by development builds. */
#define RAPIDGLM_C_API_VERSION 8

enum { RAPIDGLM_OK = 0, RAPIDGLM_ERROR_INVALID = 1, RAPIDGLM_ERROR_FAILED = 2 };

/* The _ex application functions add one device argument before the output
 * pointers (SCEPTRE also has a Tier 2 flag). CPU keeps the normal implementation.
 * CUDA requires an eligible configuration and CUDA device 0. AUTO selects CPU
 * when configuration or device is ineligible. Inspect device_used on the primary
 * result and the application-specific GPU counters for actual work done. */
enum { RAPIDGLM_DEVICE_CPU = 0, RAPIDGLM_DEVICE_CUDA = 1, RAPIDGLM_DEVICE_AUTO = 2 };
int rapidglm_cuda_available(void);

/* Library version string, C API version and the last error on this thread. */
const char *rapidglm_version(void);
int rapidglm_c_api_version(void);
const char *rapidglm_last_error(void);
/* Thread-local division option. INHERIT uses RAPIDGLM_DIVISION or the build
 * default. Setting an option returns the previous raw option through previous
 * when non-NULL; restore it after a scoped call. Worker threads inherit it.
 * rapidglm_division_mode returns the resolved mode, or -2 on invalid environment. */
enum { RAPIDGLM_DIVISION_INHERIT = -1, RAPIDGLM_DIVISION_SLOW = 0, RAPIDGLM_DIVISION_FAST = 1 };
int rapidglm_set_division(int mode, int *previous);
int rapidglm_division_mode(void);

typedef struct {
    size_t rows, cols;
    const double *values; /* rows x cols, row-major */
} rapidglm_dense;

typedef struct {
    size_t rows, cols;        /* observations x features */
    const size_t *column_ptr; /* cols + 1 entries */
    const size_t *row_index;  /* column_ptr[cols] entries */
    const double *values;     /* column_ptr[cols] entries */
} rapidglm_sparse;

/* Result tables. */
typedef struct rapidglm_table rapidglm_table;
enum { RAPIDGLM_COLUMN_NUMERIC = 0, RAPIDGLM_COLUMN_TEXT = 1 };
size_t rapidglm_table_rows(const rapidglm_table *table);
size_t rapidglm_table_columns(const rapidglm_table *table);
const char *rapidglm_table_column_name(const rapidglm_table *table, size_t column);
int rapidglm_table_column_type(const rapidglm_table *table, size_t column);
/* Pointer to `rows` doubles owned by the table, or NULL if no such numeric column. */
const double *rapidglm_table_numeric(const rapidglm_table *table, const char *name);
/* Text cell, or NULL if no such text column or row. */
const char *rapidglm_table_text(const rapidglm_table *table, const char *name, size_t row);
/* Run-level values: names, a scalar (NaN if absent) or a vector (NULL if absent). */
size_t rapidglm_table_scalars(const rapidglm_table *table);
const char *rapidglm_table_scalar_name(const rapidglm_table *table, size_t index);
double rapidglm_table_scalar(const rapidglm_table *table, const char *name);
size_t rapidglm_table_vectors(const rapidglm_table *table);
const char *rapidglm_table_vector_name(const rapidglm_table *table, size_t index);
const double *rapidglm_table_vector(const rapidglm_table *table, const char *name, size_t *length);
void rapidglm_table_free(rapidglm_table *table);

/* GLM fitting. */
enum {
    RAPIDGLM_GAUSSIAN = 0,
    RAPIDGLM_POISSON = 1,
    RAPIDGLM_BINOMIAL = 2,
    RAPIDGLM_NEGATIVE_BINOMIAL = 3
};
enum { RAPIDGLM_DISPERSION_ML = 0, RAPIDGLM_DISPERSION_MOMENT = 1, RAPIDGLM_DISPERSION_FIXED = 2 };

typedef struct {
    size_t struct_size;
    int family;            /* default RAPIDGLM_NEGATIVE_BINOMIAL */
    int dispersion;        /* default RAPIDGLM_DISPERSION_ML */
    double theta;          /* NB size: fixed value or starting value (default 10) */
    double tolerance;      /* default 1e-9 */
    double ridge;          /* default 0 */
    size_t max_iterations; /* default 100 */
    const double *offset;  /* NULL or one per observation */
    const double *weights; /* NULL or one per observation */
    int robust;            /* HC0 covariance */
    int cox_reid;          /* Cox-Reid adjusted NB ML dispersion */
    int singular_ok;       /* alias dependent columns (R-style) instead of failing */
} rapidglm_fit_options;
void rapidglm_fit_options_init(rapidglm_fit_options *options);

/* Fits every response column. Columns: feature, status, theta, theta_boundary,
 * log_likelihood, iterations, beta<j>, se<j>, wald_p<j>, boundary<j>. */
int rapidglm_fit_batch(const rapidglm_dense *design, const rapidglm_sparse *responses,
                       const rapidglm_fit_options *options, int threads, rapidglm_table **result);

/* Bulk differential expression (DESeq2 procedure); counts are samples x genes. */
enum { RAPIDGLM_SIZE_FACTORS_RATIO = 0, RAPIDGLM_SIZE_FACTORS_POSCOUNTS = 1 };
enum { RAPIDGLM_TREND_PARAMETRIC = 0, RAPIDGLM_TREND_LOCAL = 1, RAPIDGLM_TREND_MEAN = 2 };
enum { RAPIDGLM_SHRINK_NONE = 0, RAPIDGLM_SHRINK_NORMAL = 1 };

typedef struct {
    size_t struct_size;
    size_t coefficient;      /* tested column (default: the last) */
    const double *contrasts; /* NULL, or contrast_rows x columns, row-major */
    size_t contrast_rows;    /* 1 row: a contrast; several: a joint (LRT) test */
    int lrt;                 /* likelihood ratio test instead of Wald */
    int size_factor_method;
    const double *size_factors; /* NULL or one per sample (used as given) */
    int trend;
    double min_mean, outlier_sd, cooks_cutoff, alpha;
    int keep_minimum_start, cooks_filter, independent_filtering;
    size_t min_replicates_for_replace;
    int lfc_shrinkage;
    uint64_t seed;
    int threads;
    double min_dispersion; /* default 1e-8 */
    double max_dispersion; /* default 0: max(10, samples) */
    int legacy_cooks;      /* default 1: Cook's distances with DESeq2's robust dispersion as in
                              PyDESeq2; 0: RapidGLM's own estimator */
} rapidglm_bulk_options;
void rapidglm_bulk_options_init(rapidglm_bulk_options *options);

/* Columns: gene, status, baseMean, log2FoldChange, lfcSE, stat, pvalue, padj,
 * dispGeneEst, dispFit, dispMAP, dispersion, dispOutlier, maxCooks, replaced,
 * log2FoldChangeShrunk, lfcSEShrunk. Scalars: asymptotic_dispersion,
 * extra_poisson, log_residual_variance, prior_variance, cooks_cutoff,
 * filter_threshold, filter_theta, replaced_genes. Vectors: size_factors,
 * lfc_prior_variance. */
int rapidglm_bulk_de(const rapidglm_dense *design, const rapidglm_sparse *counts,
                     const rapidglm_bulk_options *options, rapidglm_table **result);
/* Binary designs. gpu_gene_searches and gpu_map_searches count dispersion searches. */
int rapidglm_bulk_de_ex(const rapidglm_dense *design, const rapidglm_sparse *counts,
                        const rapidglm_bulk_options *options, int device, rapidglm_table **result);

/* Benjamini-Hochberg adjustment after bulk_de's independent filtering on the
 * mean of normalized counts (baseMean), for re-adjusting a bulk_de table at
 * another alpha. padj receives n values (NaN for filtered genes and missing
 * p-values); threshold (may be NULL) the baseMean cut (NaN without filtering). */
int rapidglm_bulk_adjust(const double *pvalue, const double *base_mean, size_t n, double alpha,
                         int independent_filtering, double *padj, double *threshold);

/* Building blocks of the bulk procedure for callers running their own pipeline
 * (for example a PyDESeq2 inference back end). counts, fitted and hat are
 * observations x features (row-major); coefficients features x design columns
 * (natural log scale). Output arrays are allocated by the caller.
 *
 * NB fits at a fixed dispersion per feature with log size-factor offsets;
 * coefficients clamped to [min_beta, max_beta]; fitted = s_i exp(x_i' beta);
 * hat = diag(W^1/2 X (X'WX)^-1 X'W^1/2), W = mu / (1 + dispersion mu).
 * converged[j] = 0 marks failed fits (their outputs are NaN). */
int rapidglm_nb_fixed_fits(const rapidglm_dense *design, const rapidglm_dense *counts,
                           const double *size_factors, const double *dispersions, double tolerance,
                           size_t max_iterations, double min_beta, double max_beta, int threads,
                           double *coefficients, double *fitted, double *hat, int *converged);
/* The same fits as DESeq2 and PyDESeq2's irls make them: fitted counts floored at
 * min_mu inside the iterations (ridge 1e-6, coefficients within [min_beta,
 * max_beta], deviance tolerance `tolerance`, at most max_iterations steps);
 * fitted = the unfloored means, hat from the floored weights. converged is 0
 * for failure, 1 for IRLS convergence, 2 for native bounded-optimizer convergence. */
int rapidglm_nb_floored_fits(const rapidglm_dense *design, const rapidglm_dense *counts,
                             const double *size_factors, const double *dispersions, double min_mu,
                             double tolerance, size_t max_iterations, double min_beta,
                             double max_beta, int threads, double *coefficients, double *fitted,
                             double *hat, int *converged);
/* Dispersions at fixed means `mu` from `start`: NB likelihood, Cox-Reid adjusted
 * when cox_reid, plus a normal prior on log dispersion centred at log(start)
 * when prior_variance > 0 (MAP estimates); clamped to the bounds. With
 * keep_minimum_start (and no prior), features starting at min_dispersion keep it,
 * as the procedure's line search does from that flat start. */
int rapidglm_nb_dispersions(const rapidglm_dense *design, const rapidglm_dense *counts,
                            const rapidglm_dense *mu, const double *start, double min_dispersion,
                            double max_dispersion, double prior_variance, int cox_reid,
                            int keep_minimum_start, int threads, double *dispersions,
                            int *converged);

/* Quasi-likelihood differential expression following edgeR 4's default
 * workflow (filterByExpr, TMM, glmQLFit, glmQLFTest); counts are samples x genes. */
typedef struct {
    size_t struct_size;
    size_t coefficient;      /* tested column (default: the last) */
    const double *contrasts; /* NULL, or contrast_rows x columns, row-major */
    size_t contrast_rows;    /* 1 row: a contrast; several: a joint test */
    int filter;              /* filter by expression (default 1) */
    double min_count, min_total_count, large_n, min_prop; /* defaults 10, 15, 10, 0.7 */
    int tmm;                    /* TMM factors (default 1); 0: factors of 1 */
    const double *norm_factors; /* NULL or one per sample, used as given */
    double dispersion;          /* NB dispersion; NaN (default): estimated */
    double prior_count;         /* of the log fold changes (default 0.125) */
    int threads;
} rapidglm_ql_options;
void rapidglm_ql_options_init(rapidglm_ql_options *options);

/* Columns: gene, status, total, AveLogCPM, logFC, coefficient,
 * unshrunk_coefficient, F, PValue, FDR, deviance, deviance_adj, df_residual_adj,
 * s2, s2_prior, s2_post, df_total. Scalars: dispersion, top_proportion,
 * average_ql_dispersion, df_prior, minimum_group, kept, top_genes. Vectors:
 * library_sizes, filtered_library_sizes, norm_factors, effective_library_sizes. */
int rapidglm_edger_ql(const rapidglm_dense *design, const rapidglm_sparse *counts,
                      const rapidglm_ql_options *options, rapidglm_table **result);
/* Requires TMM without supplied factors. gpu_tmm_samples counts samples processed. */
int rapidglm_edger_ql_ex(const rapidglm_dense *design, const rapidglm_sparse *counts,
                         const rapidglm_ql_options *options, int device, rapidglm_table **result);

/* Perturbation (SCEPTRE-method) workflow. */
enum { RAPIDGLM_PAIR_DISCOVERY = 0, RAPIDGLM_PAIR_NEGATIVE = 1, RAPIDGLM_PAIR_POSITIVE = 2 };
enum {
    RAPIDGLM_INTEGRATION_UNION = 0,
    RAPIDGLM_INTEGRATION_SINGLETON = 1,
    RAPIDGLM_INTEGRATION_BONFERRONI = 2
};
enum { RAPIDGLM_SIDE_BOTH = 0, RAPIDGLM_SIDE_LEFT = 1, RAPIDGLM_SIDE_RIGHT = 2 };
enum { RAPIDGLM_NULL_SCEPTRE = 0, RAPIDGLM_NULL_DIRECT = 1 };
enum { RAPIDGLM_EFFECTS_SIGNIFICANT = 0, RAPIDGLM_EFFECTS_ALL = 1, RAPIDGLM_EFFECTS_NONE = 2 };
/* CRT label samplers. hazard (the default) needs the processor's AES
 * instructions and draws with thinned (the default of releases before 1.6.0)
 * without them; result tables state the sampler used as crt_draw_used. */
enum { RAPIDGLM_CRT_THINNED = 0, RAPIDGLM_CRT_DIRECT = 1, RAPIDGLM_CRT_HAZARD = 2 };
/* Acceptance of the skew-normal fit: strict also checks the tail on the
 * statistic's side; ks is the check of releases before 1.0.0. */
enum {
    RAPIDGLM_FIT_CHECK_STRICT = 0,
    RAPIDGLM_FIT_CHECK_KS = 1,
    /* SCEPTRE only. KS with shared target draws unless confirming small p-values. */
    RAPIDGLM_FIT_CHECK_AUTO = 2,
    /* High-MOI SCEPTRE only. Package CRT stream, independent fit and tail checks. */
    RAPIDGLM_FIT_CHECK_LEGACY = 3,
    /* High-MOI SCEPTRE on CUDA only (1.9.8). The stages, tail rule and size
     * estimate of RAPIDGLM_FIT_CHECK_LEGACY, with the draws generated and every
     * model fitted on the device from options->seed. Requires crt_draw
     * RAPIDGLM_CRT_ALIAS_PHILOX or RAPIDGLM_CRT_HAZARD_PHILOX and a run on
     * CUDA. There is no CPU fallback, also with RAPIDGLM_DEVICE_AUTO. */
    RAPIDGLM_FIT_CHECK_LEGACY_GPU = 4
};
#define RAPIDGLM_CONFIRM_AUTO ((size_t)-1)
/* With identity keys, shared draws depend on the seed and target (guide for
 * a per-guide test). Independent streams also use the response ID. With
 * position keys the position of the target or pair determines the stream. */
enum { RAPIDGLM_STREAMS_IDENTITY = 0, RAPIDGLM_STREAMS_POSITION = 1 };
/* The family within which p-values of a kind are adjusted. tested: the pairs
 * that pass pair QC; the other pairs get no adjusted p-value (NaN). listed:
 * every listed pair, those that fail pair QC counting with p = 1 (releases
 * before 1.3.0). */
enum { RAPIDGLM_FAMILY_TESTED = 0, RAPIDGLM_FAMILY_LISTED = 1 };
/* How a pair's null is started with NT controls and RAPIDGLM_NULL_SCEPTRE.
 * refine (the default): one Fisher-scoring step from the response's null on
 * all retained cells, using additive totals, then exact passes over the pair's
 * cells to the cold fit's convergence criteria (a pair that does not converge
 * is fitted cold). cold: every pair fitted from scratch, as before 1.6.0. */
enum { RAPIDGLM_NULL_START_REFINE = 0, RAPIDGLM_NULL_START_COLD = 1 };

typedef struct {
    size_t struct_size;
    rapidglm_fit_options model; /* response model (default NB ML) */
    int null_model;             /* default RAPIDGLM_NULL_SCEPTRE */
    int high_moi;               /* default 0 */
    int nt_controls;            /* default: 1 for low MOI, 0 (complement) for high */
    int crt;                    /* default: 0 (permutations) for low MOI, 1 for high */
    int integration, side, approximate, effect_fits;
    const size_t *budgets; /* NULL (499, 4999, 19999) or n_budgets increasing values */
    size_t n_budgets;
    double screen; /* empirical screen of the first stage (default 0.02) */
    int cell_qc, assignment_qc;
    size_t min_nonzero;
    double alpha, lower_quantile, upper_quantile, max_mito;
    const double *qc_total, *qc_detected, *qc_mito; /* NULL or one per cell */
    uint64_t seed;
    int threads;
    int bonferroni; /* Bonferroni instead of BH adjustment of discovery pairs */
    int crt_draw;   /* default RAPIDGLM_CRT_HAZARD */
    int fit_check;  /* default RAPIDGLM_FIT_CHECK_AUTO */
    /* Draws on which a skew-normal p-value too small for the last budget to
     * check is confirmed (strict check). Default RAPIDGLM_CONFIRM_AUTO: ten
     * times the last budget (199999 for the default budgets). Off when 0 or not
     * above the last budget. */
    size_t confirm_draws;
    int stream_keys; /* default RAPIDGLM_STREAMS_IDENTITY */
    /* With identity keys: NULL (a response is identified by its column) or one
     * ID per response column, distinct strings that stay with the response
     * (gene names, say) when the matrix changes its columns. */
    const char *const *response_ids;
    int family; /* default RAPIDGLM_FAMILY_TESTED */
    /* Hypotheses in the discovery, negative-control and positive-control
     * families when a family is larger than its pairs at hand (a caller that
     * lists only some of them; those not listed count with p = 1). Default 0:
     * the pairs at hand. */
    size_t family_size[3];
    int null_start; /* default RAPIDGLM_NULL_START_REFINE */
    /* CRT with complement controls: score each response's pairs together, all
     * their draws of a stage in one pass (default 1). The records are those of
     * scoring the pairs one by one (0). */
    int batch_scoring;
} rapidglm_sceptre_options;
/* high_moi selects the MOI-dependent defaults (control group, mechanism). */
void rapidglm_sceptre_options_init(rapidglm_sceptre_options *options, int high_moi);

/* design: cells x covariates; responses: cells x genes; assignments: cells x
 * guides (binary calls). Guides: id, target and non-targeting flag per column of
 * `assignments`. Pairs: response column, target name and kind. Columns:
 * response, target, guide, kind, status, cells, nonzero_treatment,
 * nonzero_control, draws, approximation, statistic, p_value, adjusted_p (NaN
 * for a pair outside its adjustment family), log2fc, log2fc_se,
 * sceptre_mean_ratio, mean_ratio_log2. Scalars: retained_cells,
 * calibration_rejections, power_rejections, discovery_rejections, null_fits
 * (null models fitted), crt_draw_used (the RAPIDGLM_CRT_* sampler used),
 * null_start_used (the RAPIDGLM_NULL_START_* used), null_refined (pair nulls
 * refined from the response's reference), null_cold_refits (pairs fitted cold
 * because refining did not converge),
 * gpu_effect_fits and cpu_effect_fits (effects of discoveries fitted on each
 * device after the adjustment), legacy_bounded_nulls (with
 * RAPIDGLM_FIT_CHECK_LEGACY_GPU, response models whose size is at a bound of
 * the package's estimate) and,
 * for <kind> in discovery, negative and positive, pairs_listed_<kind>,
 * pairs_passing_qc_<kind> and family_size_<kind> (the size of the adjustment
 * family). */
int rapidglm_sceptre(const rapidglm_dense *design, const rapidglm_sparse *responses,
                     const rapidglm_sparse *assignments, size_t n_guides,
                     const char *const *guide_ids, const char *const *guide_targets,
                     const int *guide_non_targeting, size_t n_pairs, const size_t *pair_responses,
                     const char *const *pair_targets, const int *pair_kinds,
                     const rapidglm_sceptre_options *options, rapidglm_table **result);

/* rapidglm_sceptre for a grid request: every pair of some targets and some
 * responses, without a list of the pairs. Discovery targets are tested against
 * each grid response as discovery pairs, negative targets (of non-targeting
 * guides) as negative controls; grid_responses holds n_grid_responses distinct
 * response columns (0, NULL: every response). Pair QC is decided for the whole
 * grid first, and only the pairs that pass it get a record: `result` has those
 * rows (by response in the order requested, then discovery and negative
 * targets in the order given), then the rows of the n_pairs further pairs
 * (may be 0), which are listed as for rapidglm_sceptre (positive controls,
 * say) and may not repeat a pair of the grid in its kind. The records are
 * those rapidglm_sceptre gives for a list of the same pairs, and the
 * adjustment families those of listing every pair of the grid: with
 * RAPIDGLM_FAMILY_LISTED the pairs that fail pair QC are counted without being
 * listed, and pairs_listed_<kind> counts every pair of the grid. Needs
 * identity stream keys. `result`: columns and scalars as for rapidglm_sceptre.
 * `tally` (may be NULL): one row per grid target and kind, discovery targets
 * first, with the columns target, kind, requested, passing, few_treatment (too
 * few treated cells with a nonzero count) and few_control (enough of those, too
 * few such control cells); requested = passing + few_treatment + few_control. */
int rapidglm_sceptre_grid(const rapidglm_dense *design, const rapidglm_sparse *responses,
                          const rapidglm_sparse *assignments, size_t n_guides,
                          const char *const *guide_ids, const char *const *guide_targets,
                          const int *guide_non_targeting, size_t n_discovery,
                          const char *const *discovery_targets, size_t n_negative,
                          const char *const *negative_targets, size_t n_grid_responses,
                          const size_t *grid_responses, size_t n_pairs,
                          const size_t *pair_responses, const char *const *pair_targets,
                          const int *pair_kinds, const rapidglm_sceptre_options *options,
                          rapidglm_table **result, rapidglm_table **tally);

/* Device selection for SCEPTRE. The old functions select CPU.
 * CUDA requires high-MOI CRT with complement controls. AUTO falls back to
 * CPU for unsupported inputs or when no GPU is available. Explicit CUDA
 * fails in those cases. The optional Philox samplers require a CUDA build
 * even for CPU comparisons. For backend defaults, set options->approximate
 * to RAPIDGLM_APPROXIMATE_AUTO (fitted on CPU, empirical on GPU unless a
 * fit check or positive confirmation budget is requested). 0 and 1 still
 * explicitly select empirical and fitted tails. gasperini_tier2=1 requests
 * the CLI's adaptive Tier 2 schedule, requiring alias_philox and CUDA.
 * Scalars device_used, gpu_draws, gpu_batches, gpu_counted_pairs and
 * gpu_cache_passes report the backend and work actually offloaded. */
enum { RAPIDGLM_CRT_ALIAS_PHILOX = 3, RAPIDGLM_CRT_HAZARD_PHILOX = 4 };
/* Returned in crt_draw_used when legacy compatibility is active. */
enum { RAPIDGLM_CRT_LEGACY_MT19937 = 5 };
enum { RAPIDGLM_APPROXIMATE_AUTO = -1 };
int rapidglm_sceptre_ex(const rapidglm_dense *design, const rapidglm_sparse *responses,
                        const rapidglm_sparse *assignments, size_t n_guides,
                        const char *const *guide_ids, const char *const *guide_targets,
                        const int *guide_non_targeting, size_t n_pairs,
                        const size_t *pair_responses, const char *const *pair_targets,
                        const int *pair_kinds, const rapidglm_sceptre_options *options, int device,
                        int gasperini_tier2, rapidglm_table **result);
int rapidglm_sceptre_grid_ex(const rapidglm_dense *design, const rapidglm_sparse *responses,
                             const rapidglm_sparse *assignments, size_t n_guides,
                             const char *const *guide_ids, const char *const *guide_targets,
                             const int *guide_non_targeting, size_t n_discovery,
                             const char *const *discovery_targets, size_t n_negative,
                             const char *const *negative_targets, size_t n_grid_responses,
                             const size_t *grid_responses, size_t n_pairs,
                             const size_t *pair_responses, const char *const *pair_targets,
                             const int *pair_kinds, const rapidglm_sceptre_options *options,
                             int device, int gasperini_tier2, rapidglm_table **result,
                             rapidglm_table **tally);

/* Score scan: each response's null model fitted once, many predictors tested. */
enum {
    RAPIDGLM_CALIBRATION_ASYMPTOTIC = 0,
    RAPIDGLM_CALIBRATION_PERMUTATION = 1,
    RAPIDGLM_CALIBRATION_CRT = 2
};

typedef struct {
    size_t struct_size;
    rapidglm_fit_options model;
    int null_model; /* default RAPIDGLM_NULL_DIRECT */
    int calibration, side, approximate, effect_fits;
    const size_t *budgets;
    size_t n_budgets;
    double screen;        /* default 0 */
    const size_t *strata; /* NULL or one per observation (permutation only) */
    double alpha;
    size_t min_nonzero;
    int bonferroni;
    uint64_t seed;
    int threads;
    int crt_draw;         /* default RAPIDGLM_CRT_HAZARD */
    int fit_check;        /* default RAPIDGLM_FIT_CHECK_STRICT */
    size_t confirm_draws; /* as for rapidglm_sceptre_options */
} rapidglm_scan_options;
void rapidglm_scan_options_init(rapidglm_scan_options *options);

/* predictors: observations x predictors. Pairs: NULL (all response x predictor
 * pairs) or n_pairs response/predictor indices with optional family names.
 * Columns: response, predictor, family, status, statistic, p_value, adjusted_p,
 * estimate, standard_error, effect, effect_se, draws, approximation. Scalar:
 * crt_draw_used (the RAPIDGLM_CRT_* sampler used). */
int rapidglm_scan(const rapidglm_dense *design, const rapidglm_sparse *responses,
                  const rapidglm_sparse *predictors, size_t n_pairs, const size_t *pair_responses,
                  const size_t *pair_predictors, const char *const *pair_families,
                  const rapidglm_scan_options *options, rapidglm_table **result);

/* Cis-QTL mapping (since C API version 5): for each phenotype, the variants
 * within `window` bases of its anchor are tested one at a time against a
 * covariate-only null model, and the strongest variant's gene-level p-value is
 * calibrated by permutations. The same analysis as `rapidglm qtl` (docs/CLI.md,
 * "Cis-QTL mapping"), with the inputs in memory. Unlike the matrices above,
 * phenotypes and genotypes are feature-major, as a phenotype BED and a PLINK
 * .bed store them: the values of one phenotype, or the calls of one variant,
 * are contiguous. */
enum { RAPIDGLM_QTL_PRECISION_SINGLE = 0, RAPIDGLM_QTL_PRECISION_DOUBLE = 1 };
enum { RAPIDGLM_QTL_FITS_LOCKSTEP = 0, RAPIDGLM_QTL_FITS_SEPARATE = 1 };

typedef struct {
    size_t struct_size;
    /* Response model: family RAPIDGLM_GAUSSIAN, RAPIDGLM_POISSON or
     * RAPIDGLM_NEGATIVE_BINOMIAL (the default; binomial is not a QTL family),
     * dispersion, theta, tolerance, ridge, max_iterations, robust and cox_reid
     * as for rapidglm_fit_batch. offset and weights must be NULL (offsets come
     * from library_sizes); singular_ok is not used. */
    rapidglm_fit_options model;
    int64_t window;            /* cis window in bases; default 1000000 */
    size_t permutations;       /* 0: nominal results only; else at least 10; default 1000 */
    int nominal;               /* also return every variant-phenotype pair; default 0 */
    uint64_t seed;             /* default 1 */
    int threads;               /* default 1 */
    double min_maf;            /* variants below it (in these samples) are left out; default 0 */
    int permutation_precision; /* RAPIDGLM_QTL_PRECISION_*; default single */
    int permutation_fits;      /* RAPIDGLM_QTL_FITS_*; default lockstep */
} rapidglm_qtl_options;
void rapidglm_qtl_options_init(rapidglm_qtl_options *options);

/* Phenotypes: values has one row per phenotype and one column per sample
 * (row-major). id, chrom, start and end hold one entry per phenotype, as the
 * columns of a phenotype BED do: zero-based half-open coordinates, so the anchor
 * is [start + 1, end]; start = end anchors at that coordinate. */
typedef struct {
    rapidglm_dense values;
    const char *const *id;
    const char *const *chrom;
    const int64_t *start;
    const int64_t *end;
} rapidglm_qtl_phenotypes;

/* Genotypes: calls has one row per variant and one column (byte) per sample
 * (row-major): the number of copies of allele 1 (0, 1 or 2), negative for a
 * missing call (replaced by the variant's mean in these samples). Any other
 * value is an error. The calls are kept as PLINK's two-bit codes. chrom,
 * position (1-based, as a .bim) and id hold one entry per variant; allele1 and
 * allele2 (may be NULL, or hold NULL entries: reported as NA) name the alleles.
 * Chromosome names must match those of the phenotypes literally; variants on
 * chromosomes without a phenotype are ignored, as `rapidglm qtl` ignores them
 * (and so they are not counted in the variants scalar). */
typedef struct {
    size_t variants, samples;
    const int8_t *calls;
    const char *const *chrom;
    const int64_t *position;
    const char *const *id;
    const char *const *allele1;
    const char *const *allele2;
} rapidglm_qtl_genotypes;

/* Samples are the same, in the same order, in phenotypes, genotypes,
 * covariates and library_sizes. covariates (may be NULL): samples x covariates,
 * row-major, without an intercept (one is added). library_sizes (may be NULL;
 * counts only): one positive size per sample, converted to log offsets.
 *
 * result: the cis table, one row per phenotype in the order given, with the
 * columns of PREFIX.cis.tsv: phenotype_id, chrom, start (anchor start, 1-based),
 * end, variants, status, lead_variant, lead_position, allele1, allele2,
 * statistic, p_value, estimate, standard_error, theta, permutations,
 * permutations_failed, permutation_p, beta_p, beta_k, beta_n, reference_ncp.
 * Text columns: phenotype_id, chrom, status, lead_variant, allele1, allele2
 * ("NA" without a lead variant or alleles); the others are numeric (NaN where
 * the CLI prints NA, including lead_position). Scalars: samples, phenotypes,
 * phenotypes_tested, variants (after min_maf), covariates, window,
 * permutations, min_maf, threads, permutations_refitted (lockstep fits that
 * fit() redid), permutation_precision_used (RAPIDGLM_QTL_PRECISION_*; NaN
 * without permutations) and permutation_fits_used (RAPIDGLM_QTL_FITS_*; NaN when
 * no count-model refits are made).
 * nominal (may be NULL): the pairs, with the columns of PREFIX.nominal.tsv:
 * phenotype_id, variant, position, distance (from the anchor start), statistic,
 * p_value, estimate, standard_error; no rows unless options->nominal. */
int rapidglm_qtl(const rapidglm_qtl_phenotypes *phenotypes, const rapidglm_qtl_genotypes *genotypes,
                 const rapidglm_dense *covariates, const double *library_sizes,
                 const rapidglm_qtl_options *options, rapidglm_table **result,
                 rapidglm_table **nominal);
/* Gaussian (single precision) and NB permutations. gpu_permutations and
 * gpu_variant_scores count GPU work. Nominal tests and lead variants stay on CPU. */
int rapidglm_qtl_ex(const rapidglm_qtl_phenotypes *phenotypes,
                    const rapidglm_qtl_genotypes *genotypes, const rapidglm_dense *covariates,
                    const double *library_sizes, const rapidglm_qtl_options *options, int device,
                    rapidglm_table **result, rapidglm_table **nominal);

/* Special functions of double over arrays (include/rapidglm/vmath.hpp; since C
 * API version 3): out[i] = f(x[i]) for n values; out may equal x. log, log1p,
 * exp, digamma and trigamma are RapidGLM's (digamma and trigamma for x >= 0, NaN
 * below; METHODS.md), the same bits on every processor; lgamma is the C
 * library's lgamma_r. Return RAPIDGLM_ERROR_INVALID when n > 0 and x or out is
 * NULL. */
int rapidglm_log_array(const double *x, double *out, size_t n);
int rapidglm_log1p_array(const double *x, double *out, size_t n);
int rapidglm_exp_array(const double *x, double *out, size_t n);
int rapidglm_lgamma_array(const double *x, double *out, size_t n);
int rapidglm_digamma_array(const double *x, double *out, size_t n);
int rapidglm_trigamma_array(const double *x, double *out, size_t n);
/* The path those functions take on this processor: "avx2", "neon" or "portable". */
const char *rapidglm_special_path(void);

#ifdef __cplusplus
}
#endif

#if defined(RAPIDGLM_CUDA_C_API) && defined(__GNUC__)
#pragma GCC visibility pop
#endif
#endif /* RAPIDGLM_C_H */
