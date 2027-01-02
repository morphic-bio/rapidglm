// C interface over the RapidGLM C++ library (include/rapidglm/rapidglm_c.h).
#include <rapidglm/rapidglm.hpp>
#include <rapidglm/rapidglm_c.h>

#include "qtl_run.hpp"

#ifdef RAPIDGLM_CUDA_C_API
#include <cuda_runtime_api.h>
#include <mutex>
#include <shared_mutex>
#endif
#include <array>
#include <cstring>
#include <deque>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace rapidglm;

struct rapidglm_table {
    struct Column {
        std::string name;
        int type = RAPIDGLM_COLUMN_NUMERIC;
        Vector numbers;
        std::vector<std::string> text;
    };
    rapidglm_table() {
        scalars.emplace_back("division_mode", static_cast<int>(vmath::division_mode()));
    }
    std::size_t rows = 0;
    std::deque<Column> columns; // stable references while columns are added
    std::vector<std::pair<std::string, double>> scalars;
    std::vector<std::pair<std::string, Vector>> vectors;
    Vector &numeric(const std::string &name) {
        columns.push_back({name, RAPIDGLM_COLUMN_NUMERIC, Vector(rows, rapidglm::nan), {}});
        return columns.back().numbers;
    }
    std::vector<std::string> &text(const std::string &name) {
        columns.push_back({name, RAPIDGLM_COLUMN_TEXT, {}, std::vector<std::string>(rows)});
        return columns.back().text;
    }
    const Column *find(const char *name, int type) const {
        if (!name)
            return nullptr;
        for (const auto &c : columns)
            if (c.type == type && c.name == name)
                return &c;
        return nullptr;
    }
};

namespace {
thread_local std::string last_error;

template <class Function> int guarded(Function function) {
    try {
        function();
        last_error.clear();
        return RAPIDGLM_OK;
    } catch (const std::invalid_argument &e) {
        last_error = e.what();
        return RAPIDGLM_ERROR_INVALID;
    } catch (const std::exception &e) {
        last_error = e.what();
        return RAPIDGLM_ERROR_FAILED;
    } catch (...) {
        last_error = "unknown error";
        return RAPIDGLM_ERROR_FAILED;
    }
}
// The caller's options over this version's defaults: a caller built against an
// older header passes a shorter struct, and the fields it lacks keep their defaults.
template <class Options, class... Init>
Options effective(const Options *o, void (*init)(Options *, Init...), Init... arguments) {
    require(o != nullptr && o->struct_size >= sizeof(std::size_t) &&
                o->struct_size <= sizeof(Options),
            "options must be initialized with the matching *_init function");
    Options c;
    init(&c, arguments...);
    std::memcpy(static_cast<void *>(&c), o, o->struct_size);
    c.struct_size = sizeof(Options);
    return c;
}
Matrix dense(const rapidglm_dense *m) {
    require(m != nullptr && m->rows > 0 && m->cols > 0 && m->values != nullptr,
            "invalid dense matrix");
    Matrix x(m->rows, m->cols);
    std::copy(m->values, m->values + m->rows * m->cols, x.values.begin());
    x.validate();
    return x;
}
SparseCSC sparse(const rapidglm_sparse *m) {
    require(m != nullptr && m->column_ptr != nullptr, "invalid sparse matrix");
    SparseCSC s;
    s.rows = m->rows;
    s.cols = m->cols;
    s.column_ptr.assign(m->column_ptr, m->column_ptr + m->cols + 1);
    const auto nnz = s.column_ptr.back();
    require(nnz == 0 || (m->row_index != nullptr && m->values != nullptr), "invalid sparse matrix");
    s.row_index.assign(m->row_index, m->row_index + nnz);
    s.values.assign(m->values, m->values + nnz);
    s.validate();
    return s;
}
Vector optional_vector(const double *values, std::size_t n) {
    return values ? Vector(values, values + n) : Vector();
}
Family family(int f) {
    require(f >= RAPIDGLM_GAUSSIAN && f <= RAPIDGLM_NEGATIVE_BINOMIAL, "unknown family");
    return static_cast<Family>(f);
}
FitOptions fit_options(const rapidglm_fit_options &c, std::size_t n) {
    FitOptions o;
    o.family = family(c.family);
    require(c.dispersion >= RAPIDGLM_DISPERSION_ML && c.dispersion <= RAPIDGLM_DISPERSION_FIXED,
            "unknown dispersion");
    o.dispersion = static_cast<Dispersion>(c.dispersion);
    o.theta = c.theta;
    o.tolerance = c.tolerance;
    o.ridge = c.ridge;
    o.max_iterations = c.max_iterations;
    o.offset = optional_vector(c.offset, n);
    o.weights = optional_vector(c.weights, n);
    o.robust = c.robust != 0;
    o.cox_reid = c.cox_reid != 0;
    o.singular_ok = c.singular_ok != 0;
    return o;
}
Side side(int s) {
    require(s >= RAPIDGLM_SIDE_BOTH && s <= RAPIDGLM_SIDE_RIGHT, "unknown side");
    return s == RAPIDGLM_SIDE_LEFT    ? Side::left
           : s == RAPIDGLM_SIDE_RIGHT ? Side::right
                                      : Side::both;
}
EffectFits effect_fits(int e) {
    require(e >= RAPIDGLM_EFFECTS_SIGNIFICANT && e <= RAPIDGLM_EFFECTS_NONE, "unknown effect fits");
    return e == RAPIDGLM_EFFECTS_ALL    ? EffectFits::all
           : e == RAPIDGLM_EFFECTS_NONE ? EffectFits::none
                                        : EffectFits::significant;
}
CrtDraw crt_draw(int d) {
    require(d >= RAPIDGLM_CRT_THINNED && d <= RAPIDGLM_CRT_HAZARD, "unknown crt_draw");
    return d == RAPIDGLM_CRT_DIRECT   ? CrtDraw::direct
           : d == RAPIDGLM_CRT_HAZARD ? CrtDraw::hazard
                                      : CrtDraw::thinned;
}
// The sampler that draws CRT labels for crt_draw `d`, as RAPIDGLM_CRT_*:
// hazard needs the processor's AES instructions and is otherwise thinned.
double crt_draw_used(int d) {
    return d == RAPIDGLM_CRT_HAZARD && !aes_instructions() ? RAPIDGLM_CRT_THINNED : d;
}
FitCheck fit_check(int c) {
    require(c == RAPIDGLM_FIT_CHECK_STRICT || c == RAPIDGLM_FIT_CHECK_KS, "unknown fit_check");
    return c == RAPIDGLM_FIT_CHECK_KS ? FitCheck::ks : FitCheck::strict;
}
void budgets(ResampleOptions &r, const std::size_t *values, std::size_t n) {
    if (values)
        r.budgets.assign(values, values + n);
}
std::string text_or_empty(const char *const *values, std::size_t i) {
    require(values != nullptr && values[i] != nullptr, "missing text value");
    return values[i];
}
StreamKeys stream_keys(int k) {
    require(k == RAPIDGLM_STREAMS_IDENTITY || k == RAPIDGLM_STREAMS_POSITION,
            "unknown stream_keys");
    return k == RAPIDGLM_STREAMS_POSITION ? StreamKeys::position : StreamKeys::identity;
}
AdjustmentFamily adjustment_family(int f) {
    require(f == RAPIDGLM_FAMILY_TESTED || f == RAPIDGLM_FAMILY_LISTED,
            "unknown adjustment family");
    return f == RAPIDGLM_FAMILY_LISTED ? AdjustmentFamily::listed : AdjustmentFamily::tested;
}
// The inputs of the perturbation workflow shared by rapidglm_sceptre and
// rapidglm_sceptre_grid.
std::vector<Guide> sceptre_guides(std::size_t n, const char *const *ids, const char *const *targets,
                                  const int *non_targeting) {
    std::vector<Guide> guides(n);
    for (std::size_t j = 0; j < n; ++j)
        guides[j] = {text_or_empty(ids, j), text_or_empty(targets, j),
                     non_targeting && non_targeting[j] != 0};
    return guides;
}
std::vector<Pair> sceptre_pairs(std::size_t n, const std::size_t *responses,
                                const char *const *targets, const int *kinds) {
    require(n == 0 || (responses && kinds), "pair arrays required");
    std::vector<Pair> pairs(n);
    for (std::size_t k = 0; k < n; ++k) {
        require(kinds[k] >= RAPIDGLM_PAIR_DISCOVERY && kinds[k] <= RAPIDGLM_PAIR_POSITIVE,
                "unknown pair kind");
        pairs[k] = {responses[k], text_or_empty(targets, k),
                    kinds[k] == RAPIDGLM_PAIR_NEGATIVE   ? PairKind::negative_control
                    : kinds[k] == RAPIDGLM_PAIR_POSITIVE ? PairKind::positive_control
                                                         : PairKind::discovery};
    }
    return pairs;
}
SceptreOptions sceptre_options(const rapidglm_sceptre_options &c, std::size_t cells,
                               std::size_t responses) {
    SceptreOptions o;
    o.model = fit_options(c.model, cells);
    require(c.null_model == RAPIDGLM_NULL_SCEPTRE || c.null_model == RAPIDGLM_NULL_DIRECT,
            "unknown null model");
    o.null_model =
        c.null_model == RAPIDGLM_NULL_SCEPTRE ? FitMethod::sceptre_null : FitMethod::direct;
    o.high_moi = c.high_moi != 0;
    o.nt_controls = c.nt_controls != 0;
    o.crt = c.crt != 0;
    require(c.integration >= RAPIDGLM_INTEGRATION_UNION &&
                c.integration <= RAPIDGLM_INTEGRATION_BONFERRONI,
            "unknown integration");
    o.integration = c.integration == RAPIDGLM_INTEGRATION_SINGLETON    ? Integration::singleton
                    : c.integration == RAPIDGLM_INTEGRATION_BONFERRONI ? Integration::bonferroni
                                                                       : Integration::union_guides;
    o.resampling.side = side(c.side);
    o.resampling.approximate = c.approximate != 0;
    const bool legacy_gpu = c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY_GPU;
    if (c.fit_check != RAPIDGLM_FIT_CHECK_AUTO && c.fit_check != RAPIDGLM_FIT_CHECK_LEGACY &&
        !legacy_gpu)
        o.resampling.fit_check = fit_check(c.fit_check);
    o.resampling.confirm = c.confirm_draws;
    budgets(o.resampling, c.budgets, c.n_budgets);
    o.resampling.screen = c.screen;
    o.resampling.seed = c.seed;
    o.effect_fits = effect_fits(c.effect_fits);
    o.cell_qc = c.cell_qc != 0;
    o.assignment_qc = c.assignment_qc != 0;
    o.min_nonzero = c.min_nonzero;
    o.alpha = c.alpha;
    o.lower_quantile = c.lower_quantile;
    o.upper_quantile = c.upper_quantile;
    o.max_mito = c.max_mito;
    o.threads = c.threads;
    o.bonferroni_adjustment = c.bonferroni != 0;
#ifndef RAPIDGLM_CUDA_C_API
    require(!legacy_gpu, "legacy_gpu requires a RAPIDGLM_CUDA_C_API build; legacy is the mode "
                         "that runs on the CPU");
#endif
    require(!legacy_gpu || c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX ||
                c.crt_draw == RAPIDGLM_CRT_HAZARD_PHILOX,
            "legacy_gpu draws on the device: crt_draw must be alias_philox or hazard_philox");
    if (c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY) {
        require(c.crt_draw >= 0 && c.crt_draw <= RAPIDGLM_CRT_LEGACY_MT19937, "invalid crt_draw");
    } else if (c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX ||
               c.crt_draw == RAPIDGLM_CRT_HAZARD_PHILOX) {
#ifdef RAPIDGLM_CUDA_C_API
        require(o.crt, "Philox samplers require CRT");
        o.crt_draw = c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX ? CrtDraw::alias_philox
                                                             : CrtDraw::hazard_philox;
#else
        throw std::invalid_argument("Philox samplers require a RAPIDGLM_CUDA_C_API build");
#endif
    } else {
        o.crt_draw = crt_draw(c.crt_draw);
    }
    o.stream_keys = stream_keys(c.stream_keys);
    if (c.response_ids)
        for (std::size_t j = 0; j < responses; ++j)
            o.response_ids.push_back(text_or_empty(c.response_ids, j));
    o.family = adjustment_family(c.family);
    std::copy(c.family_size, c.family_size + 3, o.family_size.begin());
    require(c.null_start == RAPIDGLM_NULL_START_REFINE || c.null_start == RAPIDGLM_NULL_START_COLD,
            "unknown null start");
    o.null_start = c.null_start == RAPIDGLM_NULL_START_COLD ? NullStart::cold : NullStart::refine;
    o.batch_scoring = c.batch_scoring != 0;
    if (c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY)
        o.use_legacy();
    else if (legacy_gpu)
        o.use_legacy_gpu();
    return o;
}
#ifdef RAPIDGLM_CUDA_C_API
// The CLI configures its workers once. In a binding, protect that shared
// configuration for the whole call, while still allowing concurrent CPU calls.
std::shared_mutex application_mutex;
#endif
struct ApplicationExecution {
    bool cuda = false;
#ifdef RAPIDGLM_CUDA_C_API
    std::shared_lock<std::shared_mutex> cpu_lock;
    std::unique_lock<std::shared_mutex> gpu_lock;
    ~ApplicationExecution() {
        if (gpu_lock.owns_lock())
            gpu_trial::end_screen();
    }
#endif
    void select(int device, bool eligible, const char *unsupported) {
        require(device >= RAPIDGLM_DEVICE_CPU && device <= RAPIDGLM_DEVICE_AUTO, "unknown device");
        require(device != RAPIDGLM_DEVICE_CUDA || eligible, unsupported);
        cuda = device != RAPIDGLM_DEVICE_CPU && eligible && rapidglm_cuda_available();
        require(cuda || device != RAPIDGLM_DEVICE_CUDA,
                "CUDA requires a RAPIDGLM_CUDA_C_API build and CUDA device 0");
#ifdef RAPIDGLM_CUDA_C_API
        if (cuda) {
            gpu_lock = std::unique_lock<std::shared_mutex>(application_mutex);
            gpu_trial::clear_error();
        } else
            cpu_lock = std::shared_lock<std::shared_mutex>(application_mutex);
#endif
    }
    void record_device(rapidglm_table &t) const {
        t.scalars.emplace_back("device_used", cuda ? RAPIDGLM_DEVICE_CUDA : RAPIDGLM_DEVICE_CPU);
    }
};
struct SceptreExecution : ApplicationExecution {
    void configure(SceptreOptions &o, const rapidglm_sceptre_options &c, int device, bool tier2,
                   const Matrix &x) {
        const bool legacy_gpu = c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY_GPU;
        require(!tier2 || (c.fit_check != RAPIDGLM_FIT_CHECK_LEGACY && !legacy_gpu),
                "legacy cannot use adaptive CUDA options");
        const bool eligible =
            o.high_moi && o.crt && !o.nt_controls && o.batch_scoring && x.cols <= 7 &&
            x.rows <= 1000000 &&
            (c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY || c.crt_draw == RAPIDGLM_CRT_HAZARD ||
             c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX || c.crt_draw == RAPIDGLM_CRT_HAZARD_PHILOX);
        select(device, eligible,
               "CUDA requires high-MOI batched CRT, complement controls, hazard "
               "or Philox sampling, <=7 design columns and <=1000000 cells");
        require(cuda || !tier2, "gasperini_tier2 requires eligible device=cuda or device=auto");
        // The device mode never falls back to the host, also with device=auto.
        require(cuda || !legacy_gpu,
                "legacy_gpu draws and fits on the device: it requires device=cuda (or device=auto "
                "with an eligible configuration and a GPU); legacy is the mode that runs on the "
                "CPU");
        auto &r = o.resampling;
        if (c.approximate == RAPIDGLM_APPROXIMATE_AUTO)
            r.approximate = !cuda || c.fit_check != RAPIDGLM_FIT_CHECK_AUTO ||
                            (r.confirm != ResampleOptions::automatic_confirm && r.confirm > 0);
#ifdef RAPIDGLM_CUDA_C_API
        if (!cuda)
            return;
        if (c.fit_check == RAPIDGLM_FIT_CHECK_AUTO)
            r.fit_check = FitCheck::strict;
        if (!r.approximate && !c.budgets)
            r.budgets = {499, 4999999};
        using namespace gpu_trial;
        configure_crt();
        if (tier2)
            require(!r.approximate && r.side == Side::both && r.screen == 0.02 &&
                        r.budgets == std::vector<std::size_t>{499, 4999999} &&
                        c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX && crt_tuning.counts,
                    "gasperini_tier2 requires two-sided empirical alias_philox device counts, "
                    "screen 0.02 and budgets [499, 4999999]");
        crt_tuning.gasperini_tier2 = tier2;
        crt_tuning.seven_columns = x.cols == 7;
        mode = Mode::crt;
        crt_mode = c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX ? CrtMode::fused : CrtMode::packed;
        philox_hazard = c.crt_draw != RAPIDGLM_CRT_HAZARD;
        configure_fits(true);
        require(!legacy_gpu || (fit_mode != FitMode::cpu && binomial_assignments),
                "legacy_gpu fits the models on the device: unset RAPIDGLM_GPU_FIT=cpu and "
                "RAPIDGLM_GPU_ASSIGNMENT=cpu, or use legacy");
        if (c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY) {
            crt_mode = CrtMode::original;
            philox_hazard = false;
            fit_mode = FitMode::cpu;
            binomial_assignments = false;
        }
        // legacy_gpu also draws a target assigned in many cells on the device.
        direct_enabled = legacy_gpu && c.crt_draw == RAPIDGLM_CRT_ALIAS_PHILOX;
        begin_screen();
#endif
    }
    void record(rapidglm_table &t) const {
        record_device(t);
        auto add = [&](const char *name, std::uint64_t count) {
            t.scalars.emplace_back(name, static_cast<double>(count));
        };
#ifdef RAPIDGLM_CUDA_C_API
        if (cuda) {
            const auto stats = gpu_trial::crt_stats();
            const auto fits = gpu_trial::fit_stats();
            add("gpu_draws", stats.draws);
            add("gpu_batches", stats.batches);
            add("gpu_counted_pairs", stats.counted_pairs);
            add("gpu_cache_passes", stats.cache_passes);
            add("gpu_largest_cache_bytes", stats.largest_cache_bytes);
            add("gpu_null_attempts", fits.null_attempts);
            add("gpu_null_retries", fits.null_retries);
            add("gpu_assignment_attempts", fits.assignment_attempts);
            add("gpu_assignment_retries", fits.assignment_retries);
            return;
        }
#endif
        for (auto name : {"gpu_draws", "gpu_batches", "gpu_counted_pairs", "gpu_cache_passes",
                          "gpu_largest_cache_bytes", "gpu_null_attempts", "gpu_null_retries",
                          "gpu_assignment_attempts", "gpu_assignment_retries"})
            add(name, 0);
    }
};
CellQC sceptre_qc(const rapidglm_sceptre_options &c, std::size_t cells) {
    CellQC qc;
    qc.total_counts = optional_vector(c.qc_total, cells);
    qc.detected_features = optional_vector(c.qc_detected, cells);
    qc.mitochondrial_fraction = optional_vector(c.qc_mito, cells);
    return qc;
}
std::unique_ptr<rapidglm_table> sceptre_table(const SceptreResult &r, int crt_draw) {
    auto t = std::make_unique<rapidglm_table>();
    t->rows = r.tests.size();
    auto &response = t->numeric("response");
    auto &target = t->text("target");
    auto &guide = t->text("guide");
    auto &kind = t->numeric("kind");
    auto &status = t->text("status");
    auto &cells = t->numeric("cells");
    auto &nt = t->numeric("nonzero_treatment");
    auto &nc = t->numeric("nonzero_control");
    auto &draws = t->numeric("draws");
    auto &approximation = t->numeric("approximation");
    auto &statistic = t->numeric("statistic");
    auto &p = t->numeric("p_value");
    auto &q = t->numeric("adjusted_p");
    auto &lfc = t->numeric("log2fc");
    auto &lfc_se = t->numeric("log2fc_se");
    auto &ratio = t->numeric("sceptre_mean_ratio");
    auto &ratio_log2 = t->numeric("mean_ratio_log2");
    for (std::size_t i = 0; i < r.tests.size(); ++i) {
        const auto &e = r.tests[i];
        response[i] = static_cast<double>(e.response);
        target[i] = e.target;
        guide[i] = e.guide;
        kind[i] = static_cast<int>(e.kind);
        status[i] = e.status;
        cells[i] = static_cast<double>(e.cells);
        nt[i] = static_cast<double>(e.nonzero_treatment);
        nc[i] = static_cast<double>(e.nonzero_control);
        draws[i] = static_cast<double>(e.draws);
        approximation[i] = e.approximation;
        statistic[i] = e.statistic;
        p[i] = e.p_value;
        q[i] = e.adjusted_p;
        lfc[i] = e.log2fc;
        lfc_se[i] = e.log2fc_se;
        ratio[i] = e.sceptre_mean_ratio;
        ratio_log2[i] = e.mean_ratio_log2;
    }
    t->scalars = {{"retained_cells", static_cast<double>(r.retained_cells)},
                  {"calibration_rejections", static_cast<double>(r.calibration_rejections)},
                  {"power_rejections", static_cast<double>(r.power_rejections)},
                  {"discovery_rejections", static_cast<double>(r.discovery_rejections)},
                  {"null_fits", static_cast<double>(r.null_fits)},
                  {"crt_draw_used", crt_draw_used(crt_draw)},
                  {"null_start_used", r.null_start_used == NullStart::refine
                                          ? double(RAPIDGLM_NULL_START_REFINE)
                                          : double(RAPIDGLM_NULL_START_COLD)},
                  {"null_refined", static_cast<double>(r.null_refined)},
                  {"null_cold_refits", static_cast<double>(r.null_cold_refits)},
                  {"gpu_effect_fits", static_cast<double>(r.effects_on_gpu)},
                  {"cpu_effect_fits", static_cast<double>(r.effects_on_cpu)},
                  {"legacy_bounded_nulls", static_cast<double>(r.legacy_bounded_nulls)},
                  {"legacy_dense_pairs", static_cast<double>(r.legacy_dense_pairs)}};
    t->scalars.emplace_back("division_mode", static_cast<int>(vmath::division_mode()));
    // By kind, in the order of RAPIDGLM_PAIR_*.
    const auto by_kind = [&](const char *name, const std::array<std::size_t, 3> &counts) {
        const char *const kinds[] = {"discovery", "negative", "positive"};
        for (std::size_t k = 0; k < 3; ++k)
            t->scalars.emplace_back(std::string(name) + kinds[k], static_cast<double>(counts[k]));
    };
    by_kind("pairs_listed_", r.pairs_listed);
    by_kind("pairs_passing_qc_", r.pairs_passing_qc);
    by_kind("family_size_", r.family_size);
    return t;
}
// Cis-QTL mapping.
void fill_qtl_columns(rapidglm_table &t, const char *const *names, std::size_t count,
                      bool (*is_text)(const std::string &)) {
    for (std::size_t k = 0; k < count; ++k) {
        if (is_text(names[k]))
            t.text(names[k]);
        else
            t.numeric(names[k]);
    }
}
Vector &numeric_ref(rapidglm_table &t, const char *name) {
    for (auto &c : t.columns)
        if (c.type == RAPIDGLM_COLUMN_NUMERIC && c.name == name)
            return c.numbers;
    throw std::logic_error(std::string("no column ") + name);
}
std::vector<std::string> &text_ref(rapidglm_table &t, const char *name) {
    for (auto &c : t.columns)
        if (c.type == RAPIDGLM_COLUMN_TEXT && c.name == name)
            return c.text;
    throw std::logic_error(std::string("no column ") + name);
}
// An optional text entry: NA when the array or the entry is missing.
std::string optional_text(const char *const *values, std::size_t i) {
    return values && values[i] ? values[i] : "NA";
}
} // namespace

extern "C" {

const char *rapidglm_version(void) {
    return rapidglm::version;
}
int rapidglm_set_division(int mode, int *previous) {
    return guarded([&] {
        const auto old = vmath::set_division(static_cast<DivisionMode>(mode));
        if (previous)
            *previous = static_cast<int>(old);
    });
}
int rapidglm_division_mode(void) {
    int mode = -2;
    guarded([&] { mode = static_cast<int>(vmath::division_mode()); });
    return mode;
}
int rapidglm_cuda_available(void) {
#ifdef RAPIDGLM_CUDA_C_API
    int count = 0, current = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 &&
           cudaGetDevice(&current) == cudaSuccess && current == 0;
#else
    return 0;
#endif
}

int rapidglm_c_api_version(void) {
    return RAPIDGLM_C_API_VERSION;
}
const char *rapidglm_last_error(void) {
    return last_error.c_str();
}

size_t rapidglm_table_rows(const rapidglm_table *t) {
    return t ? t->rows : 0;
}
size_t rapidglm_table_columns(const rapidglm_table *t) {
    return t ? t->columns.size() : 0;
}
const char *rapidglm_table_column_name(const rapidglm_table *t, size_t k) {
    return t && k < t->columns.size() ? t->columns[k].name.c_str() : nullptr;
}
int rapidglm_table_column_type(const rapidglm_table *t, size_t k) {
    return t && k < t->columns.size() ? t->columns[k].type : -1;
}
const double *rapidglm_table_numeric(const rapidglm_table *t, const char *name) {
    const auto *c = t ? t->find(name, RAPIDGLM_COLUMN_NUMERIC) : nullptr;
    return c ? c->numbers.data() : nullptr;
}
const char *rapidglm_table_text(const rapidglm_table *t, const char *name, size_t row) {
    const auto *c = t ? t->find(name, RAPIDGLM_COLUMN_TEXT) : nullptr;
    return c && row < c->text.size() ? c->text[row].c_str() : nullptr;
}
size_t rapidglm_table_scalars(const rapidglm_table *t) {
    return t ? t->scalars.size() : 0;
}
const char *rapidglm_table_scalar_name(const rapidglm_table *t, size_t k) {
    return t && k < t->scalars.size() ? t->scalars[k].first.c_str() : nullptr;
}
double rapidglm_table_scalar(const rapidglm_table *t, const char *name) {
    if (t && name)
        for (const auto &s : t->scalars)
            if (s.first == name)
                return s.second;
    return rapidglm::nan;
}
size_t rapidglm_table_vectors(const rapidglm_table *t) {
    return t ? t->vectors.size() : 0;
}
const char *rapidglm_table_vector_name(const rapidglm_table *t, size_t k) {
    return t && k < t->vectors.size() ? t->vectors[k].first.c_str() : nullptr;
}
const double *rapidglm_table_vector(const rapidglm_table *t, const char *name, size_t *length) {
    if (t && name)
        for (const auto &v : t->vectors)
            if (v.first == name) {
                if (length)
                    *length = v.second.size();
                return v.second.data();
            }
    if (length)
        *length = 0;
    return nullptr;
}
void rapidglm_table_free(rapidglm_table *t) {
    delete t;
}

void rapidglm_fit_options_init(rapidglm_fit_options *o) {
    if (!o)
        return;
    std::memset(o, 0, sizeof *o);
    o->struct_size = sizeof *o;
    o->family = RAPIDGLM_NEGATIVE_BINOMIAL;
    o->dispersion = RAPIDGLM_DISPERSION_ML;
    o->theta = 10;
    o->tolerance = 1e-9;
    o->max_iterations = 100;
}

int rapidglm_fit_batch(const rapidglm_dense *design, const rapidglm_sparse *responses,
                       const rapidglm_fit_options *options, int threads, rapidglm_table **result) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        const auto c = effective(options, rapidglm_fit_options_init);
        const auto x = dense(design);
        const auto y = sparse(responses);
        const auto fits = fit_batch(x, y, fit_options(c, x.rows), threads);
        auto t = std::make_unique<rapidglm_table>();
        t->rows = fits.size();
        auto &feature = t->numeric("feature");
        auto &status = t->text("status");
        auto &theta = t->numeric("theta");
        auto &theta_boundary = t->numeric("theta_boundary");
        auto &ll = t->numeric("log_likelihood");
        auto &iterations = t->numeric("iterations");
        for (std::size_t i = 0; i < fits.size(); ++i) {
            feature[i] = static_cast<double>(i);
            status[i] = status_name(fits[i].status);
            theta[i] = fits[i].theta;
            theta_boundary[i] = fits[i].theta_boundary;
            ll[i] = fits[i].log_likelihood;
            iterations[i] = static_cast<double>(fits[i].iterations);
        }
        for (std::size_t j = 0; j < x.cols; ++j) {
            auto &beta = t->numeric("beta" + std::to_string(j));
            auto &se = t->numeric("se" + std::to_string(j));
            auto &p = t->numeric("wald_p" + std::to_string(j));
            auto &boundary = t->numeric("boundary" + std::to_string(j));
            for (std::size_t i = 0; i < fits.size(); ++i) {
                const auto &f = fits[i];
                if (f.coefficients.size() == x.cols) {
                    beta[i] = f.coefficients[j];
                    const bool robust = f.robust_covariance.rows != 0;
                    const auto test = wald_test(f, j, Side::both, robust);
                    se[i] = robust ? test.standard_error : f.standard_errors[j];
                    p[i] = test.p_value;
                }
                boundary[i] = !f.boundary_coefficients.empty() && f.boundary_coefficients[j];
            }
        }
        *result = t.release();
    });
}

void rapidglm_bulk_options_init(rapidglm_bulk_options *o) {
    if (!o)
        return;
    std::memset(o, 0, sizeof *o);
    const BulkOptions d;
    o->struct_size = sizeof *o;
    o->coefficient = SIZE_MAX; // the last column
    o->size_factor_method = RAPIDGLM_SIZE_FACTORS_RATIO;
    o->trend = RAPIDGLM_TREND_PARAMETRIC;
    o->min_mean = d.min_mean;
    o->min_dispersion = d.min_dispersion;
    o->max_dispersion = d.max_dispersion;
    o->legacy_cooks = d.legacy_cooks;
    o->outlier_sd = d.outlier_sd;
    o->cooks_cutoff = d.cooks_cutoff;
    o->alpha = d.alpha;
    o->keep_minimum_start = d.keep_minimum_start;
    o->cooks_filter = d.cooks_filter;
    o->independent_filtering = d.independent_filtering;
    o->min_replicates_for_replace = d.min_replicates_for_replace;
    o->lfc_shrinkage = RAPIDGLM_SHRINK_NONE;
    o->seed = d.seed;
    o->threads = 1;
}

int rapidglm_bulk_de(const rapidglm_dense *design, const rapidglm_sparse *counts,
                     const rapidglm_bulk_options *options, rapidglm_table **result) {
    return rapidglm_bulk_de_ex(design, counts, options, RAPIDGLM_DEVICE_CPU, result);
}

int rapidglm_bulk_de_ex(const rapidglm_dense *design, const rapidglm_sparse *counts,
                        const rapidglm_bulk_options *options, int device, rapidglm_table **result) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        const auto c = effective(options, rapidglm_bulk_options_init);
        const auto x = dense(design);
        const auto y = sparse(counts);
        BulkOptions o;
        o.coefficient = c.coefficient == SIZE_MAX ? x.cols - 1 : c.coefficient;
        if (c.contrasts) {
            require(c.contrast_rows > 0, "contrast_rows must be positive");
            o.hypothesis.contrasts = Matrix(c.contrast_rows, x.cols);
            std::copy(c.contrasts, c.contrasts + c.contrast_rows * x.cols,
                      o.hypothesis.contrasts.values.begin());
        }
        o.lrt = c.lrt != 0;
        require(c.size_factor_method == RAPIDGLM_SIZE_FACTORS_RATIO ||
                    c.size_factor_method == RAPIDGLM_SIZE_FACTORS_POSCOUNTS,
                "unknown size factor method");
        o.size_factor_method = c.size_factor_method == RAPIDGLM_SIZE_FACTORS_POSCOUNTS
                                   ? SizeFactorMethod::poscounts
                                   : SizeFactorMethod::ratio;
        o.size_factors = optional_vector(c.size_factors, x.rows);
        require(c.trend >= RAPIDGLM_TREND_PARAMETRIC && c.trend <= RAPIDGLM_TREND_MEAN,
                "unknown trend");
        o.trend = static_cast<DispersionTrend>(c.trend);
        o.min_mean = c.min_mean;
        o.min_dispersion = c.min_dispersion;
        o.max_dispersion = c.max_dispersion;
        o.legacy_cooks = c.legacy_cooks != 0;
        o.outlier_sd = c.outlier_sd;
        o.cooks_cutoff = c.cooks_cutoff;
        o.alpha = c.alpha;
        o.keep_minimum_start = c.keep_minimum_start != 0;
        o.cooks_filter = c.cooks_filter != 0;
        o.independent_filtering = c.independent_filtering != 0;
        o.min_replicates_for_replace = c.min_replicates_for_replace;
        require(c.lfc_shrinkage == RAPIDGLM_SHRINK_NONE ||
                    c.lfc_shrinkage == RAPIDGLM_SHRINK_NORMAL,
                "unknown shrinkage");
        o.lfc_shrinkage =
            c.lfc_shrinkage == RAPIDGLM_SHRINK_NORMAL ? LfcShrinkage::normal : LfcShrinkage::none;
        o.seed = c.seed;
        o.threads = c.threads;
        ApplicationExecution execution;
        const bool eligible = x.rows && x.rows <= 1024 && x.cols && x.cols <= 12 && y.cols &&
                              y.cols <= 100000000 / x.rows &&
                              std::all_of(x.values.begin(), x.values.end(),
                                          [](double v) { return v == 0 || v == 1; });
        execution.select(device, eligible,
                         "CUDA bulk DE requires a binary design, <=1024 samples, "
                         "<=12 columns and <=100M entries");
#ifdef RAPIDGLM_CUDA_C_API
        gpu_newton::DeStats stats;
        if (execution.cuda)
            o.gpu_stats = &stats;
#endif
        const auto r = bulk_de(x, y, o);
        auto t = std::make_unique<rapidglm_table>();
        t->rows = r.genes.size();
        auto &gene = t->numeric("gene");
        auto &status = t->text("status");
        std::vector<std::pair<const char *, double BulkGene::*>> fields = {
            {"baseMean", &BulkGene::base_mean},
            {"log2FoldChange", &BulkGene::log2_fold_change},
            {"lfcSE", &BulkGene::lfc_se},
            {"stat", &BulkGene::statistic},
            {"pvalue", &BulkGene::p_value},
            {"padj", &BulkGene::adjusted_p},
            {"dispGeneEst", &BulkGene::dispersion_gene},
            {"dispFit", &BulkGene::dispersion_trend},
            {"dispMAP", &BulkGene::dispersion_map},
            {"dispersion", &BulkGene::dispersion}};
        for (std::size_t i = 0; i < r.genes.size(); ++i) {
            gene[i] = static_cast<double>(i);
            status[i] = r.genes[i].status;
        }
        for (const auto &[name, field] : fields) {
            auto &column = t->numeric(name);
            for (std::size_t i = 0; i < r.genes.size(); ++i)
                column[i] = r.genes[i].*field;
        }
        auto &outlier = t->numeric("dispOutlier");
        auto &cooks = t->numeric("maxCooks");
        auto &replaced = t->numeric("replaced");
        auto &shrunk = t->numeric("log2FoldChangeShrunk");
        auto &shrunk_se = t->numeric("lfcSEShrunk");
        for (std::size_t i = 0; i < r.genes.size(); ++i) {
            const auto &g = r.genes[i];
            outlier[i] = g.dispersion_outlier;
            cooks[i] = g.max_cooks;
            replaced[i] = g.replaced;
            shrunk[i] = g.shrunken_lfc;
            shrunk_se[i] = g.shrunken_lfc_se;
        }
        t->scalars = {{"asymptotic_dispersion", r.asymptotic_dispersion},
                      {"extra_poisson", r.extra_poisson},
                      {"log_residual_variance", r.log_residual_variance},
                      {"prior_variance", r.prior_variance},
                      {"cooks_cutoff", r.cooks_cutoff},
                      {"filter_threshold", r.filter_threshold},
                      {"filter_theta", r.filter_theta},
                      {"replaced_genes", static_cast<double>(r.replaced_genes)}};
        t->scalars.emplace_back("division_mode", static_cast<int>(vmath::division_mode()));
        execution.record_device(*t);
#ifdef RAPIDGLM_CUDA_C_API
        t->scalars.emplace_back("gpu_gene_searches", stats.gene_searches);
        t->scalars.emplace_back("gpu_gene_retries", stats.gene_retries);
        t->scalars.emplace_back("gpu_map_searches", stats.map_searches);
        t->scalars.emplace_back("gpu_map_retries", stats.map_retries);
#endif
        t->vectors = {{"size_factors", r.size_factors},
                      {"lfc_prior_variance", r.lfc_prior_variance}};
        *result = t.release();
    });
}

void rapidglm_ql_options_init(rapidglm_ql_options *o) {
    if (!o)
        return;
    std::memset(o, 0, sizeof *o);
    const QlOptions d;
    o->struct_size = sizeof *o;
    o->coefficient = SIZE_MAX; // the last column
    o->filter = d.filter;
    o->min_count = d.min_count;
    o->min_total_count = d.min_total_count;
    o->large_n = d.large_n;
    o->min_prop = d.min_prop;
    o->tmm = d.tmm;
    o->dispersion = d.dispersion;
    o->prior_count = d.prior_count;
    o->threads = 1;
}

int rapidglm_edger_ql(const rapidglm_dense *design, const rapidglm_sparse *counts,
                      const rapidglm_ql_options *options, rapidglm_table **result) {
    return rapidglm_edger_ql_ex(design, counts, options, RAPIDGLM_DEVICE_CPU, result);
}

int rapidglm_edger_ql_ex(const rapidglm_dense *design, const rapidglm_sparse *counts,
                         const rapidglm_ql_options *options, int device, rapidglm_table **result) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        const auto c = effective(options, rapidglm_ql_options_init);
        const auto x = dense(design);
        const auto y = sparse(counts);
        Hypothesis h =
            Hypothesis::coefficient(x.cols, c.coefficient == SIZE_MAX ? x.cols - 1 : c.coefficient);
        if (c.contrasts) {
            require(c.contrast_rows > 0, "contrast_rows must be positive");
            h.contrasts = Matrix(c.contrast_rows, x.cols);
            std::copy(c.contrasts, c.contrasts + c.contrast_rows * x.cols,
                      h.contrasts.values.begin());
            h.null_space(); // validates the rows
        }
        QlOptions o;
        o.filter = c.filter != 0;
        o.min_count = c.min_count;
        o.min_total_count = c.min_total_count;
        o.large_n = c.large_n;
        o.min_prop = c.min_prop;
        o.tmm = c.tmm != 0;
        o.norm_factors = optional_vector(c.norm_factors, x.rows);
        o.dispersion = c.dispersion;
        o.prior_count = c.prior_count;
        o.threads = c.threads;
        ApplicationExecution execution;
        execution.select(device, o.tmm && !c.norm_factors && x.rows && y.cols <= 100000000 / x.rows,
                         "CUDA edgeR requires TMM, no supplied norm_factors and <=100M entries");
#ifdef RAPIDGLM_CUDA_C_API
        gpu_newton::DeStats stats;
        if (execution.cuda)
            o.gpu_stats = &stats;
#endif
        const auto r = edger_ql(x, y, h, o);
        auto t = std::make_unique<rapidglm_table>();
        t->rows = r.genes.size();
        auto &gene = t->numeric("gene");
        auto &status = t->text("status");
        for (std::size_t i = 0; i < r.genes.size(); ++i) {
            gene[i] = static_cast<double>(i);
            status[i] = r.genes[i].status;
        }
        const std::vector<std::pair<const char *, double QlGene::*>> fields = {
            {"total", &QlGene::total},
            {"AveLogCPM", &QlGene::ave_log_cpm},
            {"logFC", &QlGene::log_fc},
            {"coefficient", &QlGene::coefficient},
            {"unshrunk_coefficient", &QlGene::unshrunk_coefficient},
            {"F", &QlGene::f},
            {"PValue", &QlGene::p_value},
            {"FDR", &QlGene::fdr},
            {"deviance", &QlGene::deviance},
            {"deviance_adj", &QlGene::deviance_adj},
            {"df_residual_adj", &QlGene::df_residual_adj},
            {"s2", &QlGene::s2},
            {"s2_prior", &QlGene::s2_prior},
            {"s2_post", &QlGene::s2_post},
            {"df_total", &QlGene::df_total}};
        for (const auto &[name, field] : fields) {
            auto &column = t->numeric(name);
            for (std::size_t i = 0; i < r.genes.size(); ++i)
                column[i] = r.genes[i].*field;
        }
        t->scalars = {{"dispersion", r.dispersion},
                      {"top_proportion", r.top_proportion},
                      {"average_ql_dispersion", r.scale},
                      {"df_prior", r.df_prior},
                      {"minimum_group", r.minimum_group},
                      {"kept", static_cast<double>(r.kept)},
                      {"top_genes", static_cast<double>(r.top_genes)}};
        t->scalars.emplace_back("division_mode", static_cast<int>(vmath::division_mode()));
        execution.record_device(*t);
#ifdef RAPIDGLM_CUDA_C_API
        t->scalars.emplace_back("gpu_tmm_samples", stats.tmm_samples);
        t->scalars.emplace_back("gpu_tmm_retries", stats.tmm_retries);
#endif
        t->vectors = {{"library_sizes", r.library_sizes},
                      {"filtered_library_sizes", r.filtered_library_sizes},
                      {"norm_factors", r.norm_factors},
                      {"effective_library_sizes", r.effective_library_sizes}};
        *result = t.release();
    });
}

void rapidglm_qtl_options_init(rapidglm_qtl_options *o) {
    if (!o)
        return;
    std::memset(o, 0, sizeof *o);
    o->struct_size = sizeof *o;
    rapidglm_fit_options_init(&o->model);
    o->window = 1'000'000;
    o->permutations = 1000;
    o->nominal = 0;
    o->seed = 1;
    o->threads = 1;
    o->min_maf = 0;
    o->permutation_precision = RAPIDGLM_QTL_PRECISION_SINGLE;
    o->permutation_fits = RAPIDGLM_QTL_FITS_LOCKSTEP;
}

int rapidglm_qtl(const rapidglm_qtl_phenotypes *phenotypes, const rapidglm_qtl_genotypes *genotypes,
                 const rapidglm_dense *covariates, const double *library_sizes,
                 const rapidglm_qtl_options *options, rapidglm_table **result,
                 rapidglm_table **nominal) {
    return rapidglm_qtl_ex(phenotypes, genotypes, covariates, library_sizes, options,
                           RAPIDGLM_DEVICE_CPU, result, nominal);
}

int rapidglm_qtl_ex(const rapidglm_qtl_phenotypes *phenotypes,
                    const rapidglm_qtl_genotypes *genotypes, const rapidglm_dense *covariates,
                    const double *library_sizes, const rapidglm_qtl_options *options, int device,
                    rapidglm_table **result, rapidglm_table **nominal) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        const auto c = effective(options, rapidglm_qtl_options_init);
        require(phenotypes != nullptr && genotypes != nullptr, "phenotypes and genotypes required");
        const auto values = dense(&phenotypes->values); // phenotypes x samples
        const std::size_t n = values.cols, count = values.rows;
        require(phenotypes->id && phenotypes->chrom && phenotypes->start && phenotypes->end,
                "phenotype IDs, chromosomes and coordinates required");
        require(genotypes->samples == n, "QTL input dimensions mismatch");
        require(genotypes->variants == 0 ||
                    (genotypes->calls && genotypes->chrom && genotypes->position && genotypes->id),
                "variant calls, chromosomes, positions and IDs required");
        std::vector<CisPhenotype> phenotype_list;
        std::set<std::string> chromosomes;
        for (std::size_t p = 0; p < count; ++p) {
            phenotype_list.push_back(qtl_run::bed_phenotype(
                p, text_or_empty(phenotypes->id, p), text_or_empty(phenotypes->chrom, p),
                phenotypes->start[p], phenotypes->end[p]));
            chromosomes.insert(phenotype_list.back().chrom);
        }
        // The design: an intercept and the covariates.
        Matrix x = qtl_run::intercept_design(n);
        if (covariates) {
            const auto z = dense(covariates);
            require(z.rows == n, "covariates need one row per sample");
            x = Matrix(n, 1 + z.cols);
            for (std::size_t i = 0; i < n; ++i) {
                x(i, 0) = 1;
                for (std::size_t k = 0; k < z.cols; ++k)
                    x(i, 1 + k) = z(i, k);
            }
            x.validate();
        }
        // Calls of the variants on the phenotypes' chromosomes, as two-bit codes.
        Genotypes g;
        g.samples = n;
        const std::size_t stride = g.call_bytes();
        std::vector<std::size_t> origin; // the caller's index of each variant kept
        for (std::size_t v = 0; v < genotypes->variants; ++v) {
            const std::string chrom = text_or_empty(genotypes->chrom, v);
            if (!chromosomes.count(chrom))
                continue;
            g.hard_calls.resize(g.hard_calls.size() + stride);
            require(
                qtl_run::pack_calls(genotypes->calls + v * n, n,
                                    g.hard_calls.data() + g.hard_calls.size() - stride),
                "a genotype call must be 0, 1 or 2 copies of allele 1, or negative for missing");
            g.chrom.push_back(chrom);
            g.position.push_back(genotypes->position[v]);
            origin.push_back(v);
        }
        g.variants = origin.size();
        const auto keep = qtl_run::filter_min_maf(g, c.min_maf);
        if (!keep.empty()) {
            std::size_t kept = 0;
            for (std::size_t v = 0; v < keep.size(); ++v)
                if (keep[v])
                    origin[kept++] = origin[v];
            origin.resize(kept);
        }
        const auto responses = qtl_run::nonzero_responses(
            n, count, [&](std::size_t p, std::size_t i) { return values(p, i); });
        CisQtlOptions o;
        require(c.model.family != RAPIDGLM_BINOMIAL,
                "QTL mapping supports gaussian, poisson and nb");
        require(c.model.offset == nullptr && c.model.weights == nullptr,
                "offset and weights are not QTL settings (use library_sizes for offsets)");
        o.model = fit_options(c.model, n);
        o.model.singular_ok = false;
        if (library_sizes) {
            qtl_run::require_count_family(o.model);
            o.model.offset = qtl_run::log_library_sizes(Vector(library_sizes, library_sizes + n));
        }
        o.window = c.window;
        o.permutations = c.permutations;
        o.nominal = c.nominal != 0;
        o.seed = c.seed;
        require(c.threads >= 1, "threads must be positive");
        o.threads = c.threads;
        require(c.permutation_precision == RAPIDGLM_QTL_PRECISION_SINGLE ||
                    c.permutation_precision == RAPIDGLM_QTL_PRECISION_DOUBLE,
                "unknown permutation_precision");
        o.permutation_precision = c.permutation_precision == RAPIDGLM_QTL_PRECISION_SINGLE
                                      ? PermutationPrecision::single_precision
                                      : PermutationPrecision::double_precision;
        require(c.permutation_fits == RAPIDGLM_QTL_FITS_LOCKSTEP ||
                    c.permutation_fits == RAPIDGLM_QTL_FITS_SEPARATE,
                "unknown permutation_fits");
        o.permutation_fits = c.permutation_fits == RAPIDGLM_QTL_FITS_LOCKSTEP
                                 ? PermutationFits::lockstep
                                 : PermutationFits::separate;
        ApplicationExecution execution;
        const bool gaussian = detail::qtl_projected_permutations(o.model) &&
                              o.permutation_precision == PermutationPrecision::single_precision;
        const bool nb = o.model.family == Family::negative_binomial && n <= 4096 && x.cols <= 128;
        execution.select(device, o.permutations && (gaussian || nb),
                         "CUDA QTL requires permutations and either projected single-precision "
                         "Gaussian scores or NB with <=4096 samples and <=128 design columns");
#ifdef RAPIDGLM_CUDA_C_API
        if (execution.cuda) {
            using namespace gpu_trial;
            mode = gaussian ? Mode::gaussian : Mode::nb;
            if (nb)
                configure_fits(true);
            begin_screen();
        }
#endif
        const auto r = cis_qtl(x, responses, g, phenotype_list, o);
        const auto info = qtl_run::run_info(o, r);

        auto cis = std::make_unique<rapidglm_table>();
        cis->rows = r.genes.size();
        fill_qtl_columns(*cis, qtl_run::cis_columns.data(), qtl_run::cis_columns.size(),
                         qtl_run::cis_column_is_text);
        {
            auto &id = text_ref(*cis, "phenotype_id");
            auto &chrom = text_ref(*cis, "chrom");
            auto &status = text_ref(*cis, "status");
            auto &lead_variant = text_ref(*cis, "lead_variant");
            auto &allele1 = text_ref(*cis, "allele1");
            auto &allele2 = text_ref(*cis, "allele2");
            auto &start = numeric_ref(*cis, "start");
            auto &end = numeric_ref(*cis, "end");
            auto &variants = numeric_ref(*cis, "variants");
            auto &lead_position = numeric_ref(*cis, "lead_position");
            auto &permutations = numeric_ref(*cis, "permutations");
            auto &failed = numeric_ref(*cis, "permutations_failed");
            const std::pair<const char *, double CisQtlGene::*> fields[] = {
                {"statistic", &CisQtlGene::statistic},
                {"p_value", &CisQtlGene::p_value},
                {"estimate", &CisQtlGene::estimate},
                {"standard_error", &CisQtlGene::standard_error},
                {"theta", &CisQtlGene::theta},
                {"permutation_p", &CisQtlGene::permutation_p},
                {"beta_p", &CisQtlGene::beta_p},
                {"beta_k", &CisQtlGene::beta_k},
                {"beta_n", &CisQtlGene::beta_n},
                {"reference_ncp", &CisQtlGene::reference_ncp}};
            for (std::size_t f = 0; f < r.genes.size(); ++f) {
                const auto &ph = phenotype_list[f];
                const auto &gene = r.genes[f];
                id[f] = ph.id;
                chrom[f] = ph.chrom;
                start[f] = static_cast<double>(ph.start);
                end[f] = static_cast<double>(ph.end);
                variants[f] = static_cast<double>(gene.variants);
                status[f] = gene.status;
                permutations[f] = static_cast<double>(gene.permutations);
                failed[f] = static_cast<double>(gene.permutations_failed);
                if (std::isfinite(gene.statistic)) {
                    const std::size_t v = origin[gene.lead];
                    lead_variant[f] = text_or_empty(genotypes->id, v);
                    lead_position[f] = static_cast<double>(g.position[gene.lead]);
                    allele1[f] = optional_text(genotypes->allele1, v);
                    allele2[f] = optional_text(genotypes->allele2, v);
                } else {
                    lead_variant[f] = allele1[f] = allele2[f] = "NA";
                }
            }
            for (const auto &[name, field] : fields) {
                auto &column = numeric_ref(*cis, name);
                for (std::size_t f = 0; f < r.genes.size(); ++f)
                    column[f] = r.genes[f].*field;
            }
        }
        cis->scalars = {
            {"samples", static_cast<double>(n)},
            {"phenotypes", static_cast<double>(count)},
            {"phenotypes_tested", static_cast<double>(info.tested)},
            {"variants", static_cast<double>(g.variants)},
            {"covariates", static_cast<double>(x.cols - 1)},
            {"window", static_cast<double>(o.window)},
            {"permutations", static_cast<double>(o.permutations)},
            {"min_maf", c.min_maf},
            {"threads", static_cast<double>(o.threads)},
            {"permutations_refitted", static_cast<double>(info.refitted)},
            {"permutation_precision_used", o.permutations == 0 ? rapidglm::nan
                                           : info.single_scores
                                               ? double(RAPIDGLM_QTL_PRECISION_SINGLE)
                                               : double(RAPIDGLM_QTL_PRECISION_DOUBLE)},
            {"permutation_fits_used", info.refits ? double(c.permutation_fits) : rapidglm::nan}};
        cis->scalars.emplace_back("division_mode", static_cast<int>(vmath::division_mode()));

        execution.record_device(*cis);
#ifdef RAPIDGLM_CUDA_C_API
        const auto stats = execution.cuda ? gpu_trial::qtl_stats() : gpu_trial::QtlStats{};
        const auto fits = execution.cuda ? gpu_trial::fit_stats() : gpu_trial::FitStats{};
        cis->scalars.emplace_back("gpu_batches", stats.batches);
        cis->scalars.emplace_back("gpu_permutations", stats.permutations);
        cis->scalars.emplace_back("gpu_variant_scores", stats.scores);
        cis->scalars.emplace_back("gpu_shuffles", stats.shuffles);
        cis->scalars.emplace_back("gpu_null_attempts", fits.null_attempts);
        cis->scalars.emplace_back("gpu_null_retries", fits.null_retries);
#endif
        std::unique_ptr<rapidglm_table> pairs;
        if (nominal) {
            pairs = std::make_unique<rapidglm_table>();
            pairs->rows = r.nominal.size();
            fill_qtl_columns(*pairs, qtl_run::nominal_columns.data(),
                             qtl_run::nominal_columns.size(), qtl_run::nominal_column_is_text);
            auto &id = text_ref(*pairs, "phenotype_id");
            auto &variant = text_ref(*pairs, "variant");
            auto &position = numeric_ref(*pairs, "position");
            auto &distance = numeric_ref(*pairs, "distance");
            auto &statistic = numeric_ref(*pairs, "statistic");
            auto &p = numeric_ref(*pairs, "p_value");
            auto &estimate = numeric_ref(*pairs, "estimate");
            auto &se = numeric_ref(*pairs, "standard_error");
            for (std::size_t k = 0; k < r.nominal.size(); ++k) {
                const auto &pair = r.nominal[k];
                const auto &ph = phenotype_list[pair.phenotype];
                id[k] = ph.id;
                variant[k] = text_or_empty(genotypes->id, origin[pair.variant]);
                position[k] = static_cast<double>(g.position[pair.variant]);
                distance[k] = static_cast<double>(g.position[pair.variant] - ph.start);
                statistic[k] = pair.statistic;
                p[k] = pair.p_value;
                estimate[k] = pair.estimate;
                se[k] = pair.standard_error;
            }
        }
        *result = cis.release();
        if (nominal)
            *nominal = pairs.release();
    });
}

int rapidglm_bulk_adjust(const double *pvalue, const double *base_mean, size_t n, double alpha,
                         int independent_filtering, double *padj, double *threshold) {
    return guarded([&] {
        require(n == 0 || (pvalue && base_mean && padj), "arrays required");
        require(alpha > 0 && alpha < 1, "alpha must be in (0, 1)");
        const auto r =
            independent_filter(Vector(pvalue, pvalue + n), Vector(base_mean, base_mean + n), alpha,
                               independent_filtering != 0);
        std::copy(r.adjusted_p.begin(), r.adjusted_p.end(), padj);
        if (threshold)
            *threshold = r.threshold;
    });
}

int rapidglm_nb_fixed_fits(const rapidglm_dense *design, const rapidglm_dense *counts,
                           const double *size_factors, const double *dispersions, double tolerance,
                           size_t max_iterations, double min_beta, double max_beta, int threads,
                           double *coefficients, double *fitted, double *hat, int *converged) {
    return guarded([&] {
        const auto x = dense(design);
        const auto y = dense(counts);
        require(size_factors && dispersions && coefficients && fitted && hat && converged,
                "arrays required");
        const auto r = nb_fixed_fits(x, y, Vector(size_factors, size_factors + x.rows),
                                     Vector(dispersions, dispersions + y.cols), tolerance,
                                     max_iterations, min_beta, max_beta, threads);
        std::copy(r.coefficients.values.begin(), r.coefficients.values.end(), coefficients);
        std::copy(r.fitted.values.begin(), r.fitted.values.end(), fitted);
        std::copy(r.hat.values.begin(), r.hat.values.end(), hat);
        std::copy(r.converged.begin(), r.converged.end(), converged);
    });
}

int rapidglm_nb_floored_fits(const rapidglm_dense *design, const rapidglm_dense *counts,
                             const double *size_factors, const double *dispersions, double min_mu,
                             double tolerance, size_t max_iterations, double min_beta,
                             double max_beta, int threads, double *coefficients, double *fitted,
                             double *hat, int *converged) {
    return guarded([&] {
        const auto x = dense(design);
        const auto y = dense(counts);
        require(size_factors && dispersions && coefficients && fitted && hat && converged,
                "arrays required");
        const auto r = nb_floored_fits(x, y, Vector(size_factors, size_factors + x.rows),
                                       Vector(dispersions, dispersions + y.cols), min_mu, tolerance,
                                       max_iterations, min_beta, max_beta, threads);
        std::copy(r.coefficients.values.begin(), r.coefficients.values.end(), coefficients);
        std::copy(r.fitted.values.begin(), r.fitted.values.end(), fitted);
        std::copy(r.hat.values.begin(), r.hat.values.end(), hat);
        std::copy(r.converged.begin(), r.converged.end(), converged);
    });
}

int rapidglm_nb_dispersions(const rapidglm_dense *design, const rapidglm_dense *counts,
                            const rapidglm_dense *mu, const double *start, double min_dispersion,
                            double max_dispersion, double prior_variance, int cox_reid,
                            int keep_minimum_start, int threads, double *dispersions,
                            int *converged) {
    return guarded([&] {
        const auto x = dense(design);
        const auto y = dense(counts);
        const auto means = dense(mu);
        require(start && dispersions && converged, "arrays required");
        const auto [d, ok] = nb_dispersions(x, y, means, Vector(start, start + y.cols),
                                            min_dispersion, max_dispersion, prior_variance,
                                            cox_reid != 0, threads, keep_minimum_start != 0);
        std::copy(d.begin(), d.end(), dispersions);
        std::copy(ok.begin(), ok.end(), converged);
    });
}

void rapidglm_sceptre_options_init(rapidglm_sceptre_options *o, int high_moi) {
    if (!o)
        return;
    std::memset(o, 0, sizeof *o);
    const SceptreOptions d;
    o->struct_size = sizeof *o;
    rapidglm_fit_options_init(&o->model);
    o->null_model = RAPIDGLM_NULL_SCEPTRE;
    o->high_moi = high_moi != 0;
    o->nt_controls = !high_moi;
    o->crt = high_moi != 0;
    o->integration = RAPIDGLM_INTEGRATION_UNION;
    o->side = RAPIDGLM_SIDE_BOTH;
    o->approximate = 1;
    o->effect_fits = RAPIDGLM_EFFECTS_SIGNIFICANT;
    o->crt_draw = RAPIDGLM_CRT_HAZARD;
    o->screen = d.resampling.screen;
    o->fit_check = RAPIDGLM_FIT_CHECK_AUTO;
    o->confirm_draws = d.resampling.confirm;
    o->cell_qc = d.cell_qc;
    o->assignment_qc = d.assignment_qc;
    o->min_nonzero = d.min_nonzero;
    o->alpha = d.alpha;
    o->lower_quantile = d.lower_quantile;
    o->upper_quantile = d.upper_quantile;
    o->max_mito = d.max_mito;
    o->seed = 1;
    o->threads = 1;
    o->stream_keys = RAPIDGLM_STREAMS_IDENTITY;
    o->family = RAPIDGLM_FAMILY_TESTED;
    o->null_start = RAPIDGLM_NULL_START_REFINE;
    o->batch_scoring = d.batch_scoring;
}

int rapidglm_sceptre(const rapidglm_dense *design, const rapidglm_sparse *responses,
                     const rapidglm_sparse *assignments, size_t n_guides,
                     const char *const *guide_ids, const char *const *guide_targets,
                     const int *guide_non_targeting, size_t n_pairs, const size_t *pair_responses,
                     const char *const *pair_targets, const int *pair_kinds,
                     const rapidglm_sceptre_options *options, rapidglm_table **result) {
    return rapidglm_sceptre_ex(design, responses, assignments, n_guides, guide_ids, guide_targets,
                               guide_non_targeting, n_pairs, pair_responses, pair_targets,
                               pair_kinds, options, RAPIDGLM_DEVICE_CPU, 0, result);
}

int rapidglm_sceptre_ex(const rapidglm_dense *design, const rapidglm_sparse *responses,
                        const rapidglm_sparse *assignments, size_t n_guides,
                        const char *const *guide_ids, const char *const *guide_targets,
                        const int *guide_non_targeting, size_t n_pairs,
                        const size_t *pair_responses, const char *const *pair_targets,
                        const int *pair_kinds, const rapidglm_sceptre_options *options, int device,
                        int gasperini_tier2, rapidglm_table **result) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        require(options != nullptr, "options required");
        const auto c = effective(options, rapidglm_sceptre_options_init, options->high_moi);
        const auto x = dense(design);
        const auto y = sparse(responses);
        const auto a = sparse(assignments);
        const auto guides = sceptre_guides(n_guides, guide_ids, guide_targets, guide_non_targeting);
        const auto pairs = sceptre_pairs(n_pairs, pair_responses, pair_targets, pair_kinds);
        auto o = sceptre_options(c, x.rows, y.cols);
        SceptreExecution execution;
        execution.configure(o, c, device, gasperini_tier2 != 0, x);
        const auto r = sceptre(x, y, a, guides, pairs, sceptre_qc(c, x.rows), o);
        auto t = sceptre_table(r, c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY
                                      ? int(RAPIDGLM_CRT_LEGACY_MT19937)
                                      : c.crt_draw);
        execution.record(*t);
        *result = t.release();
    });
}

int rapidglm_sceptre_grid(const rapidglm_dense *design, const rapidglm_sparse *responses,
                          const rapidglm_sparse *assignments, size_t n_guides,
                          const char *const *guide_ids, const char *const *guide_targets,
                          const int *guide_non_targeting, size_t n_discovery,
                          const char *const *discovery_targets, size_t n_negative,
                          const char *const *negative_targets, size_t n_grid_responses,
                          const size_t *grid_responses, size_t n_pairs,
                          const size_t *pair_responses, const char *const *pair_targets,
                          const int *pair_kinds, const rapidglm_sceptre_options *options,
                          rapidglm_table **result, rapidglm_table **tally) {
    return rapidglm_sceptre_grid_ex(
        design, responses, assignments, n_guides, guide_ids, guide_targets, guide_non_targeting,
        n_discovery, discovery_targets, n_negative, negative_targets, n_grid_responses,
        grid_responses, n_pairs, pair_responses, pair_targets, pair_kinds, options,
        RAPIDGLM_DEVICE_CPU, 0, result, tally);
}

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
                             rapidglm_table **tally) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        require(options != nullptr, "options required");
        const auto c = effective(options, rapidglm_sceptre_options_init, options->high_moi);
        const auto x = dense(design);
        const auto y = sparse(responses);
        const auto a = sparse(assignments);
        const auto guides = sceptre_guides(n_guides, guide_ids, guide_targets, guide_non_targeting);
        SceptreGrid grid;
        for (std::size_t k = 0; k < n_discovery; ++k)
            grid.discovery_targets.push_back(text_or_empty(discovery_targets, k));
        for (std::size_t k = 0; k < n_negative; ++k)
            grid.negative_targets.push_back(text_or_empty(negative_targets, k));
        require(n_grid_responses == 0 || grid_responses, "grid responses required");
        if (n_grid_responses)
            grid.responses.assign(grid_responses, grid_responses + n_grid_responses);
        grid.pairs = sceptre_pairs(n_pairs, pair_responses, pair_targets, pair_kinds);
        auto o = sceptre_options(c, x.rows, y.cols);
        SceptreExecution execution;
        execution.configure(o, c, device, gasperini_tier2 != 0, x);
        const auto r = sceptre_grid(x, y, a, guides, grid, sceptre_qc(c, x.rows), o);
        auto t = sceptre_table(r.result, c.fit_check == RAPIDGLM_FIT_CHECK_LEGACY
                                             ? int(RAPIDGLM_CRT_LEGACY_MT19937)
                                             : c.crt_draw);
        execution.record(*t);
        if (tally) {
            auto counts = std::make_unique<rapidglm_table>();
            counts->rows = r.tally.size();
            auto &target = counts->text("target");
            auto &kind = counts->numeric("kind");
            auto &requested = counts->numeric("requested");
            auto &passing = counts->numeric("passing");
            auto &few_treatment = counts->numeric("few_treatment");
            auto &few_control = counts->numeric("few_control");
            for (std::size_t i = 0; i < r.tally.size(); ++i) {
                const auto &e = r.tally[i];
                target[i] = e.target;
                kind[i] = static_cast<int>(e.kind);
                requested[i] = static_cast<double>(e.requested);
                passing[i] = static_cast<double>(e.passing);
                few_treatment[i] = static_cast<double>(e.few_treatment);
                few_control[i] = static_cast<double>(e.few_control);
            }
            *tally = counts.release();
        }
        *result = t.release();
    });
}

void rapidglm_scan_options_init(rapidglm_scan_options *o) {
    if (!o)
        return;
    std::memset(o, 0, sizeof *o);
    const ScanOptions d;
    o->struct_size = sizeof *o;
    rapidglm_fit_options_init(&o->model);
    o->null_model = RAPIDGLM_NULL_DIRECT;
    o->calibration = RAPIDGLM_CALIBRATION_PERMUTATION;
    o->side = RAPIDGLM_SIDE_BOTH;
    o->approximate = 1;
    o->effect_fits = RAPIDGLM_EFFECTS_SIGNIFICANT;
    o->crt_draw = RAPIDGLM_CRT_HAZARD;
    o->screen = d.resampling.screen;
    o->confirm_draws = d.resampling.confirm;
    o->alpha = d.alpha;
    o->min_nonzero = d.min_nonzero;
    o->seed = 1;
    o->threads = 1;
}

int rapidglm_scan(const rapidglm_dense *design, const rapidglm_sparse *responses,
                  const rapidglm_sparse *predictors, size_t n_pairs, const size_t *pair_responses,
                  const size_t *pair_predictors, const char *const *pair_families,
                  const rapidglm_scan_options *options, rapidglm_table **result) {
    return guarded([&] {
        require(result != nullptr, "result pointer required");
        const auto c = effective(options, rapidglm_scan_options_init);
        const auto x = dense(design);
        const auto y = sparse(responses);
        const auto g = sparse(predictors);
        std::vector<ScanPair> pairs;
        if (n_pairs) {
            require(pair_responses && pair_predictors, "pair arrays required");
            for (std::size_t k = 0; k < n_pairs; ++k)
                pairs.push_back({pair_responses[k], pair_predictors[k],
                                 pair_families && pair_families[k] ? pair_families[k] : "all"});
        }
        ScanOptions o;
        o.model = fit_options(c.model, x.rows);
        require(c.null_model == RAPIDGLM_NULL_SCEPTRE || c.null_model == RAPIDGLM_NULL_DIRECT,
                "unknown null model");
        o.null_model =
            c.null_model == RAPIDGLM_NULL_SCEPTRE ? FitMethod::sceptre_null : FitMethod::direct;
        require(c.calibration >= RAPIDGLM_CALIBRATION_ASYMPTOTIC &&
                    c.calibration <= RAPIDGLM_CALIBRATION_CRT,
                "unknown calibration");
        o.calibration = static_cast<Calibration>(c.calibration);
        o.resampling.side = side(c.side);
        o.resampling.approximate = c.approximate != 0;
        o.resampling.fit_check = fit_check(c.fit_check);
        o.resampling.confirm = c.confirm_draws;
        budgets(o.resampling, c.budgets, c.n_budgets);
        o.resampling.screen = c.screen;
        o.resampling.seed = c.seed;
        o.effect_fits = effect_fits(c.effect_fits);
        if (c.strata)
            o.strata.assign(c.strata, c.strata + x.rows);
        o.alpha = c.alpha;
        o.min_nonzero = c.min_nonzero;
        o.bonferroni = c.bonferroni != 0;
        o.threads = c.threads;
        o.crt_draw = crt_draw(c.crt_draw);
        const auto r = score_scan(x, y, g, pairs, o);
        auto t = std::make_unique<rapidglm_table>();
        t->rows = r.size();
        auto &response = t->numeric("response");
        auto &predictor = t->numeric("predictor");
        auto &family_column = t->text("family");
        auto &status = t->text("status");
        auto &statistic = t->numeric("statistic");
        auto &p = t->numeric("p_value");
        auto &q = t->numeric("adjusted_p");
        auto &estimate = t->numeric("estimate");
        auto &se = t->numeric("standard_error");
        auto &effect = t->numeric("effect");
        auto &effect_se = t->numeric("effect_se");
        auto &draws = t->numeric("draws");
        auto &approximation = t->numeric("approximation");
        for (std::size_t i = 0; i < r.size(); ++i) {
            const auto &e = r[i];
            response[i] = static_cast<double>(e.response);
            predictor[i] = static_cast<double>(e.predictor);
            family_column[i] = e.family;
            status[i] = e.status;
            statistic[i] = e.statistic;
            p[i] = e.p_value;
            q[i] = e.adjusted_p;
            estimate[i] = e.estimate;
            se[i] = e.standard_error;
            effect[i] = e.effect;
            effect_se[i] = e.effect_se;
            draws[i] = static_cast<double>(e.draws);
            approximation[i] = e.approximation;
        }
        t->scalars = {{"crt_draw_used", crt_draw_used(c.crt_draw)}};
        t->scalars.emplace_back("division_mode", static_cast<int>(vmath::division_mode()));
        *result = t.release();
    });
}

} // extern "C"

namespace {
int special(const double *x, double *out, size_t n,
            void (*f)(const double *, double *, std::size_t)) {
    return guarded([&] {
        require(n == 0 || (x && out), "arrays required");
        f(x, out, n);
    });
}
} // namespace

int rapidglm_log_array(const double *x, double *out, size_t n) {
    return special(x, out, n, vmath::log_array);
}
int rapidglm_log1p_array(const double *x, double *out, size_t n) {
    return special(x, out, n, vmath::log1p_array);
}
int rapidglm_exp_array(const double *x, double *out, size_t n) {
    return special(x, out, n, vmath::exp_array);
}
int rapidglm_lgamma_array(const double *x, double *out, size_t n) {
    return special(x, out, n, vmath::lgamma_array);
}
int rapidglm_digamma_array(const double *x, double *out, size_t n) {
    return special(x, out, n, vmath::digamma_array);
}
int rapidglm_trigamma_array(const double *x, double *out, size_t n) {
    return special(x, out, n, vmath::trigamma_array);
}
const char *rapidglm_special_path(void) {
    return vmath::path();
}
