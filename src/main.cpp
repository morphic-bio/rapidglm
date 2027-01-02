#include "edger_cli.hpp"
#include "io.hpp"
#include "pareto_cli.hpp"
#include "qtl_cli.hpp"
#include "tiles.hpp"
#ifdef RAPIDGLM_CUDA_TRIAL
#include <rapidglm/gpu_trial.hpp>
#endif
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <future>
#include <iostream>
#include <optional>
#include <sys/resource.h>
#include <unistd.h>
using namespace rapidglm;
namespace io = rapidglm::cli;
#ifdef RAPIDGLM_GPU_ADAPTIVE
#include "adaptive_controls.hpp"
#endif
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << version << '\n';
            return 0;
        }
        if (argc < 2 || (argc == 2 && std::string(argv[1]) == "--help")) {
            std::cout << "rapidglm " << version
                      << "\nUsage: rapidglm "
                         "<fit|scan|sceptre|bulk-de|edger-ql|pseudobulk-de|da-lr|dose-trend|qtl> "
                         "config.json [--legacy or --legacy-gpu for sceptre]\nResponses: "
                         "feature-by-observation "
                         "MatrixMarket; design: "
                         "observation-by-predictor numeric TSV.\nSee docs/CLI.md for the "
                         "configuration contract.\n";
            return 0;
        }
        // --legacy replays SCEPTRE 0.99.0 on the host; --legacy-gpu runs its
        // stages and tail rule with draws and fits on the device.
        const auto mode_name = [](const char *a) {
            return std::string(a) == "--legacy" || std::string(a) == "--legacy-gpu";
        };
        const bool mode_flag = argc == 4 && std::string(argv[1]) == "sceptre" &&
                               (mode_name(argv[2]) || mode_name(argv[3]));
        if (mode_flag && mode_name(argv[2]))
            std::swap(argv[2], argv[3]);
        const bool legacy_flag = mode_flag && std::string(argv[3]) == "--legacy";
        const bool legacy_gpu_flag = mode_flag && std::string(argv[3]) == "--legacy-gpu";
        require(argc == 3 || mode_flag, "expected command and JSON configuration");
        std::string command = argv[1];
        require(command == "fit" || command == "scan" || command == "sceptre" ||
                    command == "bulk-de" || command == "pseudobulk-de" || command == "da-lr" ||
                    command == "dose-trend" || command == "qtl" || command == "edger-ql",
                "unknown command");
        if (const char *gpu = std::getenv("RAPIDGLM_GPU"); gpu && *gpu) {
#ifdef RAPIDGLM_CUDA_TRIAL
            if (command == "qtl" && std::string(gpu) == "nb")
                gpu_trial::mode = gpu_trial::Mode::nb;
            else if (command == "qtl" && std::string(gpu) == "gaussian")
                gpu_trial::mode = gpu_trial::Mode::gaussian;
            else if (command == "sceptre" && std::string(gpu) == "crt")
                gpu_trial::mode = gpu_trial::Mode::crt;
            else
                throw std::invalid_argument(
                    "RAPIDGLM_GPU expects nb or gaussian for qtl or crt for sceptre");
            if (gpu_trial::mode == gpu_trial::Mode::crt)
                gpu_trial::configure_crt();
            std::atexit(gpu_trial::report);
#else
            (void)gpu;
            throw std::invalid_argument("RAPIDGLM_GPU requires a RAPIDGLM_CUDA_TRIAL build");
#endif
        }
        if (const char *crt = std::getenv("RAPIDGLM_GPU_CRT"); crt && *crt) {
#ifdef RAPIDGLM_CUDA_TRIAL
            require(gpu_trial::mode == gpu_trial::Mode::crt,
                    "RAPIDGLM_GPU_CRT needs RAPIDGLM_GPU=crt");
            if (std::string(crt) == "sums")
                gpu_trial::crt_mode = gpu_trial::CrtMode::sums;
            else if (std::string(crt) == "project")
                gpu_trial::crt_mode = gpu_trial::CrtMode::project;
            else if (std::string(crt) == "resident")
                gpu_trial::crt_mode = gpu_trial::CrtMode::resident;
            else if (std::string(crt) == "packed")
                gpu_trial::crt_mode = gpu_trial::CrtMode::packed;
            else
                throw std::invalid_argument(
                    "RAPIDGLM_GPU_CRT expects sums, project, resident or packed");
#else
            throw std::invalid_argument("RAPIDGLM_GPU_CRT requires a RAPIDGLM_CUDA_TRIAL build");
#endif
        }
#ifdef RAPIDGLM_GPU_FITS
        gpu_trial::configure_fits();
#else
        for (const char *key : {"RAPIDGLM_GPU_FIT", "RAPIDGLM_GPU_ASSIGNMENT"})
            if (const char *value = std::getenv(key);
                value && *value && std::string(value) != "cpu")
                throw std::invalid_argument(
                    std::string(key) + " requires RAPIDGLM_GPU_NEWTON and RAPIDGLM_CUDA_TRIAL");
#endif
        auto start = std::chrono::steady_clock::now();
        double sceptre_call_seconds = -1;
        double bulk_call_seconds = -1;
#ifdef RAPIDGLM_DE_TRIAL
        require(command == "bulk-de" || command == "edger-ql",
                "rapidglm_gpu_de supports bulk-de and edger-ql");
#endif
        bool gpu_crt = false;
#ifdef RAPIDGLM_CUDA_TRIAL
        gpu_crt = gpu_trial::mode == gpu_trial::Mode::crt;
#endif
        io::Tree config;
        auto config_file = io::input(argv[2]);
        std::string config_text((std::istreambuf_iterator<char>(config_file)),
                                std::istreambuf_iterator<char>());
        std::istringstream config_stream(config_text);
        boost::property_tree::read_json(config_stream, config);
        // legacy_mode is the replay on the host, legacy_gpu the device mode;
        // legacy_scheme holds for both (the package's stages and tail rule).
        const bool legacy_mode = legacy_flag || config.get<bool>("legacy", false);
        const bool legacy_gpu = legacy_gpu_flag || config.get<bool>("legacy_gpu", false);
        const bool legacy_scheme = legacy_mode || legacy_gpu;
        require(!config.count("legacy") || command == "sceptre", "legacy is a sceptre setting");
        require(!config.count("legacy_gpu") || command == "sceptre",
                "legacy_gpu is a sceptre setting");
        require(!legacy_flag || config.get<bool>("legacy", true), "conflicting legacy options");
        require(!legacy_gpu_flag || config.get<bool>("legacy_gpu", true),
                "conflicting legacy options");
        require(!legacy_mode || !legacy_gpu,
                "legacy and legacy_gpu are two modes: legacy replays the package's draws and "
                "fits on the host, legacy_gpu draws and fits on the device");
        const bool adaptive = config.get<bool>("adaptive_empirical", false);
        const bool dynamic = config.get<bool>("dynamic_confirmation", false);
        require(!dynamic || (adaptive && config.count("estimation_seed") &&
                             !config.count("deep_confirmation") && !config.count("pareto_rule") &&
                             !config.count("pareto_controls") && !config.count("pareto_holdout")),
                "dynamic_confirmation requires adaptive_empirical and estimation_seed without "
                "fixed-depth or Pareto settings");
        require(dynamic || (!config.count("estimation_seed") && !config.count("confirmation_cap") &&
                            !config.count("confirmation_confidence")),
                "estimation_seed, confirmation_cap and confirmation_confidence require "
                "dynamic_confirmation");
        const bool gpu_direct = config.get<bool>("gpu_direct", adaptive);
        const bool tier2 = config.get<bool>("gasperini_tier2", false);
        if (legacy_gpu) {
#ifdef RAPIDGLM_GPU_FITS
            // The device mode never takes the host's fits or draws. A setting
            // that would send them there is an error, not a slower run.
            require(gpu_crt, "legacy_gpu requires RAPIDGLM_GPU=crt; legacy is the mode that "
                             "runs on the CPU");
            require(gpu_trial::fit_mode != gpu_trial::FitMode::cpu &&
                        gpu_trial::binomial_assignments,
                    "legacy_gpu fits the models on the device: unset RAPIDGLM_GPU_FIT=cpu and "
                    "RAPIDGLM_GPU_ASSIGNMENT=cpu, or use legacy");
            require(!config.count("checkpoint_dir"),
                    "legacy_gpu cannot use checkpoint_dir, whose tiles fit the models on the "
                    "CPU; the device divides the targets itself");
            const auto sampler = config.get<std::string>("crt_draw", "alias_philox");
            require(sampler == "alias_philox" || sampler == "hazard_philox",
                    "legacy_gpu draws on the device: crt_draw must be alias_philox or "
                    "hazard_philox");
#else
            throw std::invalid_argument("legacy_gpu requires a CUDA build with GPU fits "
                                        "(RAPIDGLM_CUDA_TRIAL and RAPIDGLM_GPU_NEWTON)");
#endif
        }
        if (legacy_scheme) {
#ifdef RAPIDGLM_GPU_FITS
            if (gpu_crt && legacy_mode) {
                gpu_trial::fit_mode = gpu_trial::FitMode::cpu;
                gpu_trial::binomial_assignments = false;
            }
#endif
            require(!adaptive && !gpu_direct && !tier2 && !config.count("pareto_controls") &&
                        !config.count("pareto_rule"),
                    "legacy cannot use adaptive, direct GPU or Pareto options");
            require(config.get<std::string>("fit_check", "ks") == "ks",
                    "legacy replaces the KS check and cannot use strict checking");
        }
        require(!gpu_direct || (command == "sceptre" && gpu_crt && !tier2),
                "gpu_direct requires sceptre and RAPIDGLM_GPU=crt without gasperini_tier2");
        require(!adaptive || (gpu_direct && config.count("confirmation_seed") &&
                              config.count("prior_m") && config.count("prior_r")),
                "adaptive_empirical requires gpu_direct, confirmation_seed, prior_m and prior_r");
        require(adaptive || (!config.count("confirmation_seed") && !config.count("prior_m") &&
                             !config.count("prior_r")),
                "confirmation_seed and planning values require adaptive_empirical");
        require(adaptive || (!config.count("stop_risk") && !config.count("stop_margin") &&
                             !config.count("deep_confirmation")),
                "stop_risk, stop_margin and deep_confirmation require adaptive_empirical");
#ifdef RAPIDGLM_CUDA_TRIAL
        // legacy_gpu draws every target on the device, so its fused kernel
        // also has the draws of a target assigned in many cells.
        gpu_trial::direct_enabled =
            gpu_direct ||
            (legacy_gpu && config.get<std::string>("crt_draw", "alias_philox") == "alias_philox");
#endif
        if (config.count("gpu_large_batch")) {
            require(command == "sceptre" && gpu_crt,
                    "gpu_large_batch requires sceptre and RAPIDGLM_GPU=crt");
#ifdef RAPIDGLM_CUDA_TRIAL
            gpu_trial::configure_crt(config.get<bool>("gpu_large_batch"));
#endif
        }
        require(!tier2 || gpu_crt, "gasperini_tier2 requires RAPIDGLM_GPU=crt");
        const bool train_pareto = config.count("pareto_controls");
        const bool apply_pareto = config.count("pareto_rule");
        const bool holdout = config.count("pareto_holdout") || config.count("pareto_folds");
        require(!holdout || (adaptive && apply_pareto && config.count("pareto_holdout") == 1 &&
                             config.count("pareto_folds") == 1),
                "pareto_holdout and pareto_folds require each other and an adaptive pareto_rule");
        std::optional<ParetoFallback> fallback;
        if (config.count("pareto_fallback")) {
            require(train_pareto || apply_pareto,
                    "pareto_fallback needs pareto_controls or pareto_rule");
            fallback = io::parse_fallback(config);
        }
        std::unique_ptr<ParetoCalibration> training;
        std::optional<ParetoRule> frozen;
        if (train_pareto || apply_pareto) {
            require(command == "sceptre", "Pareto is a sceptre option");
            require(!tier2 && !(adaptive && train_pareto),
                    "Pareto fitting requires the ordinary score-return workflow");
            require(config.count("pareto_controls") + config.count("pareto_rule") == 1,
                    "supply exactly one of pareto_controls and pareto_rule");
            if (train_pareto) {
                require(!config.count("targets") && !config.count("checkpoint_dir"),
                        "fit Pareto settings on a single explicit control panel");
                training = std::make_unique<ParetoCalibration>(
                    io::read_pareto_controls(config.get<std::string>("pareto_controls")));
            } else
                frozen = io::read_pareto_rule(config.get<std::string>("pareto_rule"));
        }
        const vmath::DivisionScope division(
            config.count("division") ? vmath::parse_division(config.get<std::string>("division"))
                                     : DivisionMode::inherit);
        std::map<std::string, std::string> hashes;
        hashes[argv[2]] = io::file_sha1(argv[2]);
        for (const auto key : {"pareto_controls", "pareto_rule", "pareto_holdout", "pareto_folds"})
            if (config.count(key)) {
                const auto path = config.get<std::string>(key);
                hashes[path] = io::file_sha1(path);
            }
        if (command == "qtl")
            return io::run_qtl(config, argv[2], hashes, start);
        if (command == "edger-ql")
            return io::run_edger_ql(config, argv[2], hashes, start);
#ifdef RAPIDGLM_DE_TRIAL
        auto startup = gpu_newton::start_context();
#endif
        // A tiled run keeps its inputs' fingerprints in the checkpoint directory:
        // a file whose size and modification time are those recorded there is not
        // read again to hash it (each tile task is a process of its own).
        const auto fingerprint_directory =
            command == "sceptre" ? config.get<std::string>("checkpoint_dir", "") : std::string();
        auto known_inputs = fingerprint_directory.empty()
                                ? std::map<std::string, io::tiles::InputFingerprint>()
                                : io::tiles::read_input_fingerprints(fingerprint_directory);
        bool new_fingerprints = false;
        // The recorded fingerprint of `path`, or its size and time for a new record.
        const auto recorded = [&](const std::string &path) {
            auto stamp = io::tiles::input_stamp(path);
            const auto found = known_inputs.find(path);
            if (stamp && found != known_inputs.end() && found->second.same_file(*stamp))
                stamp->sha1 = found->second.sha1;
            return stamp;
        };
        const auto remember = [&](const std::string &path,
                                  std::optional<io::tiles::InputFingerprint> stamp,
                                  const std::string &sha1) {
            hashes[path] = sha1;
            // A file modified in the last seconds is not recorded: a further change
            // could leave its size and time as they are now.
            if (stamp && stamp->sha1.empty() &&
                stamp->seconds + 2 <= static_cast<std::int64_t>(std::time(nullptr))) {
                stamp->sha1 = sha1;
                known_inputs[path] = *stamp;
                new_fingerprints = true;
            }
        };
        for (const char *key :
             {"design", "covariates", "offset", "weights", "assignments", "guides", "pairs",
              "targets", "grid_responses", "response_ids", "units", "group", "qc_total",
              "qc_detected", "qc_mito", "predictors", "strata", "size_factor_values"})
            if (auto path = config.get_optional<std::string>(key))
                if (!path->empty()) {
                    const auto stamp = recorded(*path);
                    remember(*path, stamp,
                             stamp && !stamp->sha1.empty() ? stamp->sha1 : io::file_sha1(*path));
                }
        // The responses are the large input: their fingerprint is computed on its
        // own thread while they are parsed and analysed, and collected when it is
        // first needed (the tile plan, or the run record).
        const auto responses_path = config.get<std::string>("responses");
        const auto responses_stamp = recorded(responses_path);
        std::future<std::string> responses_hash;
        if (responses_stamp && !responses_stamp->sha1.empty())
            hashes[responses_path] = responses_stamp->sha1;
        else
            responses_hash = std::async(std::launch::async, io::file_sha1, responses_path);
        const auto finish_hashes = [&] {
            if (responses_hash.valid())
                remember(responses_path, responses_stamp, responses_hash.get());
            if (new_fingerprints && !fingerprint_directory.empty()) {
                io::tiles::write_input_fingerprints(fingerprint_directory, known_inputs);
                new_fingerprints = false;
            }
        };
        // The perturbation workflow reads counts one response at a time, from the
        // compact count matrix; `responses` then carries the dimensions only.
        // Responses that are not counts (other response models) use the general
        // container.
        SparseCSC responses;
        CountMatrix counts;
        bool count_matrix = command == "sceptre";
        if (count_matrix)
            try {
                counts = io::read_market_counts(responses_path, config.get<int>("threads", 1));
                responses.rows = counts.rows;
                responses.cols = counts.cols;
            } catch (const io::NotCountTable &) {
                count_matrix = false;
            }
        if (!count_matrix)
            responses = io::read_market(responses_path);
        Matrix design = config.count("design")
                            ? io::read_matrix(config.get<std::string>("design"))
                            : io::formula_design(config.get<std::string>("covariates"),
                                                 config.get<std::string>("formula"));
        require(!gpu_crt || design.cols <= 7,
                "CUDA CRT supports at most 7 design columns including the intercept");
#ifdef RAPIDGLM_CUDA_TRIAL
        if (gpu_crt)
            gpu_trial::crt_tuning.seven_columns = design.cols == 7;
#endif
        auto options = io::fit_options(config);
        const auto dispersion_mode = config.get<std::string>("dispersion", "ml");
        require((dispersion_mode != "shared" && dispersion_mode != "trend") ||
                    (command != "sceptre" && command != "da-lr" && command != "scan"),
                "dispersion=shared/trend is not supported by the scan, sceptre or da-lr commands");
        int threads = config.get<int>("threads", 1);
        require(threads > 0, "threads must be positive");
        std::string prefix = config.get<std::string>("output");
        require(!prefix.empty(), "output prefix required");
        auto directory = std::filesystem::path(prefix).parent_path();
        if (!directory.empty())
            std::filesystem::create_directories(directory);
        std::ofstream out(prefix + ".tsv.tmp");
        require(static_cast<bool>(out), "cannot create result table");
        auto publish_results = [&] {
            out.close();
            require(static_cast<bool>(out), "failed writing results");
            std::filesystem::rename(prefix + ".tsv.tmp", prefix + ".tsv");
        };
        std::size_t failures = 0, retained = responses.rows, calibration = 0, power = 0,
                    discoveries = 0, samplers_cached = 0, samplers_rebuilt = 0,
                    sampler_cache_mb = 0, null_fits = 0, null_refined = 0, null_cold_refits = 0,
                    legacy_bounded_nulls = 0, legacy_dense_pairs = 0, effects_on_gpu = 0,
                    effects_on_cpu = 0;
        // The null start of NT-control pairs (sceptre): asked for and used.
        const auto null_start = config.get<std::string>("null_start", "refine");
        bool null_start_refine_used = false;
        // By kind (discovery, negative control, positive control).
        std::array<std::size_t, 3> pairs_listed{}, pairs_passing_qc{}, family_sizes{};
        std::uint64_t seed = config.get<std::uint64_t>("seed", 1);
        QuasiLikelihoodResult quasi;
        BulkResult bulk;
        std::optional<io::TileRun> tiled;
        const auto null_model =
            config.get<std::string>("null_model", command == "scan" ? "direct" : "sceptre");
        require(command == "sceptre" || command == "scan" || !config.count("null_model"),
                "null_model is a scan or sceptre setting");
        // Per-feature ML Wald and LR tests were anticonservative in the pseudobulk
        // mock-comparison null with eight replicates; the quasi-likelihood test was
        // calibrated (validation/QL_TEST.json).
        const auto test =
            config.get<std::string>("test", command != "pseudobulk-de"                    ? "wald"
                                            : options.family == Family::negative_binomial ? "ql"
                                                                                          : "lr");
        const auto effect_fits = config.get<std::string>("effect_fits", "significant");
        const bool fractional =
            command == "sceptre" && config.get<bool>("fractional_assignments", false);
        const auto crt_draw =
            config.get<std::string>("crt_draw", fractional && gpu_crt               ? "direct"
                                                : tier2 || gpu_direct || legacy_gpu ? "alias_philox"
                                                                                    : "hazard");
        std::string approx;
        std::size_t held_fitted = 0, held_excluded = 0;
        bool prior_exceeded = false;
        double frozen_cutoff = 0.;
        std::size_t initial_calls = 0, uncertain_calls = 0, uncertain_pairs = 0;
        std::vector<std::size_t> resolved_budgets;
        bool reuse_draws = false;
        std::string fit_check_name;
        const bool batch_scoring = config.get<bool>("batch_scoring", true);
        const bool shared_screen = config.get<bool>("shared_screen", false);
        const bool sequential_screen = config.get<bool>("sequential_screen", false);
        const double early_stop_p = config.get<double>("early_stop_p", 0.0);
        const auto stream_keys = config.get<std::string>("stream_keys", "identity");
        const auto adjustment_family = config.get<std::string>("adjustment_family", "tested");
        // A grid request: targets against responses, without a list of the pairs.
        const auto targets_path = config.get<std::string>("targets", "");
        const bool grid_request = !targets_path.empty();
        const auto response_ids_path = config.get<std::string>("response_ids", "");
        const auto presence_strata = config.get<std::size_t>("presence_strata", 10);
        // Entries, those below 1, and the sums of both (the run record).
        std::size_t presence_entries = 0, fractional_entries = 0;
        double presence_sum = 0, fractional_sum = 0;
        if (fractional) {
            require(!gpu_direct && !adaptive && !tier2,
                    "fractional_assignments excludes gpu_direct, gasperini_tier2 and "
                    "adaptive_empirical");
#ifdef RAPIDGLM_CUDA_TRIAL
            if (gpu_crt) {
                require(
                    crt_draw == "direct" && gpu_trial::crt_mode == gpu_trial::CrtMode::original,
                    "fractional CUDA requires crt_draw direct and no RAPIDGLM_GPU_CRT override");
                require(
                    batch_scoring && !sequential_screen && !shared_screen && !early_stop_p &&
                        !config.get<bool>("reuse_draws", false),
                    "fractional CUDA requires independent batched draws without early stopping");
#ifdef RAPIDGLM_GPU_FITS
                // Fractional assignments use host fits; asking for others is an error.
                for (const char *key : {"RAPIDGLM_GPU_FIT", "RAPIDGLM_GPU_ASSIGNMENT"})
                    if (const char *value = std::getenv(key); value && *value)
                        require(std::string(value) == "cpu",
                                "fractional CUDA requires host null and propensity fits");
                gpu_trial::fit_mode = gpu_trial::FitMode::cpu;
                gpu_trial::binomial_assignments = false;
#endif
#ifdef RAPIDGLM_GPU_ADAPTIVE
                if (const auto reason =
                        gpu_trial::fractional_limit(design.rows, design.cols, threads)) {
                    gpu_trial::cpu_reason = reason;
                    gpu_trial::mode = gpu_trial::Mode::cpu;
                    std::cerr << "Fractional CUDA draws using CPU (" << reason << ")\n";
                }
#endif
            }
#endif
        }
        io::require(!config.count("presence_strata") || fractional,
                    "presence_strata needs fractional_assignments");
        const auto fractional_effect = config.get<std::string>("fractional_effect", "log_linear");
        io::require(!config.count("fractional_effect") || fractional,
                    "fractional_effect needs fractional_assignments");
        require(fractional_effect == "log_linear" || fractional_effect == "mixture",
                "fractional_effect must be log_linear/mixture");
        for (const char *key : {"reuse_draws",
                                "null_start",
                                "fractional_assignments",
                                "presence_strata",
                                "fractional_effect",
                                "batch_scoring",
                                "shared_screen",
                                "shared_screen_p",
                                "sequential_screen",
                                "early_stop_p",
                                "draw_cache_mb",
                                "sampler_cache_mb",
                                "checkpoint_dir",
                                "phase",
                                "tile",
                                "tile_targets",
                                "tile_responses",
                                "stream_keys",
                                "response_ids",
                                "adjustment_family",
                                "family_size_discovery",
                                "family_size_negative",
                                "family_size_positive",
                                "targets",
                                "grid_responses"})
            io::require(command == "sceptre" || !config.count(key),
                        std::string(key) + " is a sceptre setting");
        for (const char *key : {"effect_fits", "crt_draw", "fit_check", "confirm_draws"})
            io::require(command == "sceptre" || command == "scan" || !config.count(key),
                        std::string(key) + " is a scan or sceptre setting");
        // hazard needs the processor's AES instructions; without them it draws
        // with the thinned sampler. Runs that draw CRT labels warn of it, and the
        // run record states the sampler used (crt_draw_used).
        const bool hazard_fallback = !legacy_mode && crt_draw == "hazard" && !aes_instructions();
        const auto warn_hazard_fallback = [&] {
            if (hazard_fallback)
                std::cerr
                    << "warning: this processor has no AES instructions, so crt_draw hazard "
                       "draws with the thinned sampler (the same law, from thinned's stream)\n";
        };
        const auto calibration_name = config.get<std::string>("calibration", "permutation");
        for (const char *key : {"calibration", "predictors", "strata"})
            require(command == "scan" || !config.count(key),
                    "calibration, predictors and strata are scan settings");
        for (const char *key : {"coefficients", "contrast"})
            require(command == "bulk-de" || command == "pseudobulk-de" || command == "dose-trend" ||
                        !config.count(key),
                    "coefficients and contrast are bulk-de, pseudobulk-de and dose-trend settings");
        std::optional<Hypothesis> tested;
        double screen = 0;       // empirical screen of resampled tests (scan, sceptre)
        std::size_t confirm = 0; // their confirmation draws in effect
        require(command == "scan" || command == "sceptre" || !config.count("screen"),
                "screen is a scan or sceptre setting");
        for (const char *key :
             {"size_factors", "size_factor_values", "trend", "min_mean", "keep_minimum_start",
              "outlier_sd", "cooks_filter", "cooks_cutoff", "min_replicates_for_replace",
              "independent_filtering", "lfc_shrink", "legacy_cooks"})
            require(command == "bulk-de" || !config.count(key),
                    "size_factors, size_factor_values, trend, min_mean, keep_minimum_start, "
                    "outlier_sd, cooks_filter, cooks_cutoff, min_replicates_for_replace, "
                    "independent_filtering, lfc_shrink and legacy_cooks are bulk-de settings");
        if (command == "scan") {
            require(null_model == "direct" || null_model == "sceptre",
                    "null_model must be direct/sceptre");
            require(calibration_name == "asymptotic" || calibration_name == "permutation" ||
                        calibration_name == "crt",
                    "calibration must be asymptotic/permutation/crt");
            require(effect_fits == "all" || effect_fits == "significant" || effect_fits == "none",
                    "effect_fits must be all/significant/none");
            require(crt_draw == "thinned" || crt_draw == "direct" || crt_draw == "hazard",
                    "crt_draw must be thinned/direct/hazard");
            auto predictors = io::read_market(config.get<std::string>("predictors"));
            ScanOptions o;
            o.model = options;
            o.null_model = null_model == "sceptre" ? FitMethod::sceptre_null : FitMethod::direct;
            o.calibration = calibration_name == "asymptotic" ? Calibration::asymptotic
                            : calibration_name == "crt"      ? Calibration::crt
                                                             : Calibration::permutation;
            o.crt_draw = crt_draw == "direct"   ? CrtDraw::direct
                         : crt_draw == "hazard" ? CrtDraw::hazard
                                                : CrtDraw::thinned;
            if (o.calibration == Calibration::crt)
                warn_hazard_fallback();
            o.effect_fits = effect_fits == "all"           ? EffectFits::all
                            : effect_fits == "significant" ? EffectFits::significant
                                                           : EffectFits::none;
            o.resampling = io::resample_options(config, seed);
            screen = o.resampling.screen;
            confirm = o.resampling.confirm;
            for (double v : io::read_vector(config.get<std::string>("strata", ""))) {
                require(v >= 0 && std::floor(v) == v, "strata must be nonnegative integers");
                o.strata.push_back(static_cast<std::size_t>(v));
            }
            o.alpha = config.get<double>("alpha", 0.1);
            o.min_nonzero = config.get<std::size_t>("min_nonzero", 0);
            auto adjustment = config.get<std::string>("adjustment", "BH");
            require(adjustment == "BH" || adjustment == "bonferroni", "invalid adjustment");
            o.bonferroni = adjustment == "bonferroni";
            o.parallel_draws = config.get<bool>("parallel_draws", true);
            o.parallel_pairs = config.get<bool>("parallel_pairs", true);
            o.warm_start_effects = config.get<bool>("warm_start_effects", true);
            o.threads = threads;
            std::vector<ScanPair> pairs;
            if (auto path = config.get_optional<std::string>("pairs"); path && !path->empty()) {
                auto table = io::read_table(*path);
                require(!table.empty() && table[0].size() >= 2 && table[0][0] == "response" &&
                            table[0][1] == "predictor" &&
                            (table[0].size() == 2 || table[0][2] == "family"),
                        "pairs header must be response,predictor[,family] (tab separated)");
                for (std::size_t i = 1; i < table.size(); ++i) {
                    const auto &row = table[i];
                    require(row.size() == table[0].size(), "pairs row has the wrong column count");
                    double response = io::number(row[0]), predictor = io::number(row[1]);
                    require(response >= 0 && std::floor(response) == response && predictor >= 0 &&
                                std::floor(predictor) == predictor,
                            "pair indices must be nonnegative integers");
                    pairs.push_back({static_cast<std::size_t>(response),
                                     static_cast<std::size_t>(predictor),
                                     row.size() > 2 ? row[2] : "all"});
                }
                require(!pairs.empty(), "pairs file has no rows");
            }
            auto results = score_scan(design, responses, predictors, pairs, o);
            io::scan_table(out, results);
            for (const auto &r : results) {
                failures += !std::isfinite(r.p_value);
                discoveries += r.status.rfind("ok", 0) == 0 && r.adjusted_p <= o.alpha;
            }
        } else if (command == "bulk-de") {
            require(options.family == Family::negative_binomial && dispersion_mode == "ml" &&
                        !config.count("cox_reid") && options.ridge == 0 && !options.robust &&
                        options.offset.empty() && options.weights.empty(),
                    "bulk-de fits NB models with its own dispersion estimates and size factors; "
                    "omit dispersion, cox_reid, ridge, robust, offset and weights");
            BulkOptions o;
            tested = io::hypothesis(config, design.cols);
            o.hypothesis = *tested;
            require(test == "wald" || test == "lrt", "bulk-de test must be wald/lrt");
            o.lrt = test == "lrt";
            const auto sf = config.get<std::string>("size_factors", "ratio");
            require(sf == "ratio" || sf == "poscounts", "size_factors must be ratio/poscounts");
            o.size_factor_method =
                sf == "poscounts" ? SizeFactorMethod::poscounts : SizeFactorMethod::ratio;
            o.size_factors = io::read_vector(config.get<std::string>("size_factor_values", ""));
            const auto trend = config.get<std::string>("trend", "parametric");
            require(trend == "parametric" || trend == "local" || trend == "mean",
                    "trend must be parametric/local/mean");
            o.trend = trend == "local"  ? DispersionTrend::local
                      : trend == "mean" ? DispersionTrend::mean
                                        : DispersionTrend::parametric;
            o.min_mean = config.get<double>("min_mean", 0.5);
            o.keep_minimum_start = config.get<bool>("keep_minimum_start", true);
            o.outlier_sd = config.get<double>("outlier_sd", 2);
            o.cooks_filter = config.get<bool>("cooks_filter", true);
            o.cooks_cutoff = config.get<double>("cooks_cutoff", 0);
            o.legacy_cooks = config.get<bool>("legacy_cooks", true);
            o.min_replicates_for_replace = config.get<std::size_t>("min_replicates_for_replace", 7);
            o.independent_filtering = config.get<bool>("independent_filtering", true);
            o.alpha = config.get<double>("alpha", 0.1);
            const auto shrink = config.get<std::string>("lfc_shrink", "none");
            require(shrink == "none" || shrink == "normal", "lfc_shrink must be none/normal");
            o.lfc_shrinkage = shrink == "normal" ? LfcShrinkage::normal : LfcShrinkage::none;
            o.seed = seed;
            o.threads = threads;
#ifdef RAPIDGLM_DE_TRIAL
            if (startup.valid())
                startup.get();
#endif
            const auto call_start = std::chrono::steady_clock::now();
            bulk = bulk_de(design, responses, o);
            bulk_call_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - call_start)
                    .count();
            io::bulk_table(out, bulk.genes, o.lfc_shrinkage == LfcShrinkage::normal);
            std::ofstream filter_table(prefix + ".filter.tsv");
            filter_table << "theta\trejections\tfit\n";
            for (std::size_t k = 0; k < bulk.filter_rejections.size(); ++k)
                filter_table << std::setprecision(17) << bulk.filter_rejections[k].first << '\t'
                             << bulk.filter_rejections[k].second << '\t' << bulk.filter_fit[k]
                             << '\n';
            require(static_cast<bool>(filter_table), "failed writing filter table");
            for (const auto &g : bulk.genes) {
                failures += !std::isfinite(g.p_value);
                discoveries += std::isfinite(g.adjusted_p) && g.adjusted_p < o.alpha;
            }
        } else if (command == "sceptre") {
            require(null_model == "direct" || null_model == "sceptre", "unknown null_model");
            require(null_model != "sceptre" ||
                        (config.get<std::string>("dispersion", "ml") == "ml" &&
                         options.family == Family::negative_binomial && options.ridge == 0),
                    "null_model=sceptre (the default) requires family=nb, dispersion=ml and "
                    "ridge=0; set null_model=direct for other response models");
            auto assignments = io::read_market(config.get<std::string>("assignments"));
            auto guide_table = io::read_table(config.get<std::string>("guides"));
            // With a grid request the listed pairs are optional (positive controls, say).
            const auto pair_table =
#ifdef RAPIDGLM_GPU_ADAPTIVE
                adaptive ||
#endif
                        (grid_request && config.get<std::string>("pairs", "").empty())
                    ? std::vector<std::vector<std::string>>({{"response", "target", "kind"}})
                    : io::read_table(config.get<std::string>("pairs"));
            require(guide_table[0] == std::vector<std::string>({"id", "target", "non_targeting"}),
                    "guides header must be id,target,non_targeting (tab separated)");
            require(pair_table[0] == std::vector<std::string>({"response", "target", "kind"}),
                    "pairs header must be response,target,kind (tab separated)");
            std::vector<Guide> guides;
            for (std::size_t i = 1; i < guide_table.size(); ++i) {
                auto &r = guide_table[i];
                require(r[2] == "0" || r[2] == "1", "non_targeting must be 0/1");
                guides.push_back({r[0], r[1], r[2] == "1"});
            }
            std::vector<Pair> pairs;
            for (std::size_t i = 1; i < pair_table.size(); ++i) {
                auto &r = pair_table[i];
                require(r[2] == "discovery" || r[2] == "negative" || r[2] == "positive",
                        "unknown pair kind");
                double index = io::number(r[0]);
                require(index >= 0 && std::floor(index) == index && index < responses.cols,
                        "invalid response index");
                pairs.push_back({static_cast<std::size_t>(index), r[1],
                                 r[2] == "negative"   ? PairKind::negative_control
                                 : r[2] == "positive" ? PairKind::positive_control
                                                      : PairKind::discovery});
            }
            SceptreOptions o;
            o.pareto_controls = training.get();
            o.pareto_rule = frozen;
            o.pareto_fallback = fallback;
            o.model = options;
            o.null_model = null_model == "sceptre" ? FitMethod::sceptre_null : FitMethod::direct;
            o.threads = threads;
            auto moi = config.get<std::string>("moi", "low");
            require(moi == "low" || moi == "high", "MOI must be low/high");
            o.high_moi = moi == "high";
            auto control =
                config.get<std::string>("control_group", o.high_moi ? "complement" : "nt_cells");
            require(control == "complement" || control == "nt_cells", "invalid control group");
            o.nt_controls = control == "nt_cells";
            auto mechanism = config.get<std::string>("resampling_mechanism",
                                                     o.high_moi ? "crt" : "permutations");
            require(mechanism == "crt" || mechanism == "permutations",
                    "invalid resampling mechanism");
            o.crt = mechanism == "crt";
            if (legacy_mode) {
                require(crt_draw == "hazard" || crt_draw == "thinned" || crt_draw == "direct" ||
                            crt_draw == "alias_philox" || crt_draw == "hazard_philox",
                        "invalid crt_draw");
            } else if (crt_draw == "alias_philox") {
#ifdef RAPIDGLM_CUDA_TRIAL
                require(o.crt, "alias_philox requires CRT resampling");
                require(gpu_trial::crt_mode == gpu_trial::CrtMode::original,
                        "alias_philox selects the fused kernel, unset RAPIDGLM_GPU_CRT");
                o.crt_draw = gpu_direct ? CrtDraw::alias_philox_direct : CrtDraw::alias_philox;
                gpu_trial::philox_hazard = true;
                if (gpu_trial::mode == gpu_trial::Mode::crt)
                    gpu_trial::crt_mode = gpu_trial::CrtMode::fused;
#else
                throw std::invalid_argument("alias_philox requires a RAPIDGLM_CUDA_TRIAL build");
#endif
            } else if (crt_draw == "hazard_philox") {
#ifdef RAPIDGLM_CUDA_TRIAL
                require(o.crt, "hazard_philox requires CRT resampling");
                o.crt_draw = CrtDraw::hazard_philox;
                gpu_trial::philox_hazard = true;
                // The original kernel takes precomputed ARS keys. Philox
                // needs the per-pair seed and test ID in a CUDA tile.
                if (gpu_trial::mode == gpu_trial::Mode::crt &&
                    gpu_trial::crt_mode == gpu_trial::CrtMode::original)
                    gpu_trial::crt_mode = gpu_trial::CrtMode::resident;
#else
                throw std::invalid_argument("hazard_philox requires a RAPIDGLM_CUDA_TRIAL build");
#endif
            } else {
                require(crt_draw == "thinned" || crt_draw == "direct" || crt_draw == "hazard",
                        "crt_draw must be thinned/direct/hazard");
                o.crt_draw = crt_draw == "direct"   ? CrtDraw::direct
                             : crt_draw == "hazard" ? CrtDraw::hazard
                                                    : CrtDraw::thinned;
            }
            if (o.crt)
                warn_hazard_fallback();
            auto integration = config.get<std::string>("integration", "union");
            require(integration == "union" || integration == "singleton" ||
                        integration == "bonferroni",
                    "invalid guide integration");
            o.integration = integration == "union"       ? Integration::union_guides
                            : integration == "singleton" ? Integration::singleton
                                                         : Integration::bonferroni;
            auto side = config.get<std::string>("side", "both");
            require(side == "left" || side == "right" || side == "both", "invalid side");
            o.resampling.side = side == "left"    ? Side::left
                                : side == "right" ? Side::right
                                                  : Side::both;
            // An explicit fit check or positive confirmation budget requests a fitted tail.
            const bool empirical = gpu_crt && !legacy_scheme && !config.count("fit_check") &&
                                   config.get<std::size_t>("confirm_draws", 0) == 0;
            approx = config.get<std::string>("approximation",
                                             empirical ? "no_approximation" : "skew_normal");
            require(approx == "skew_normal" || approx == "no_approximation",
                    "invalid approximation");
            o.resampling.approximate = approx == "skew_normal";
            if (gpu_crt) {
                require(o.crt && !o.nt_controls, "GPU CRT requires CRT with complement controls");
                if (fractional)
                    o.reuse_draws = false;
                if (o.resampling.approximate)
                    o.resampling.fit_check = FitCheck::strict;
                else {
                    o.resampling.budgets = {499, adaptive ? 199999u : 4999999u};
#ifdef RAPIDGLM_CUDA_TRIAL
                    // Packed hazard preserves the CPU stream and counts on the device.
                    if (crt_draw == "hazard" && gpu_trial::crt_mode == gpu_trial::CrtMode::original)
                        gpu_trial::crt_mode = gpu_trial::CrtMode::packed;
#endif
                }
            }
            if (config.count("fit_check"))
                o.resampling.fit_check = io::fit_check(config);
            if (config.count("confirm_draws"))
                o.resampling.confirm = config.get<std::size_t>("confirm_draws");
            o.resampling.fit_check = o.effective_fit_check();
            fit_check_name = legacy_scheme                            ? "legacy"
                             : o.resampling.fit_check == FitCheck::ks ? "ks"
                                                                      : "strict";
            o.resampling.seed = seed;
            if (auto budgets = config.get_child_optional("budgets")) {
                o.resampling.budgets.clear();
                for (auto &v : *budgets)
                    o.resampling.budgets.push_back(v.second.get_value<std::size_t>());
            }
            if (legacy_gpu)
                o.use_legacy_gpu();
            else if (legacy_mode)
                o.use_legacy();
            resolved_budgets = o.resampling.budgets;
            if (frozen && !adaptive && frozen->learned_draws && !resolved_budgets.empty() &&
                frozen->learned_draws != resolved_budgets.back())
                std::cerr << "Warning: Pareto rule learned_draws " << frozen->learned_draws
                          << " differs from final draw budget " << resolved_budgets.back() << '\n';
            o.resampling.screen = config.get<double>("screen", adaptive ? 0. : o.resampling.screen);
            screen = o.resampling.screen;
            o.resampling.confirm = io::confirm_draws(config, o.resampling);
            confirm = o.resampling.confirm;
            o.fractional_assignments = fractional;
            if (training || frozen)
                (void)o.counted_fallback();
            o.presence_strata = presence_strata;
            o.fractional_effect = fractional_effect == "mixture" ? FractionalEffect::mixture
                                                                 : FractionalEffect::log_linear;
            if (fractional)
                for (double v : assignments.values) {
                    ++presence_entries;
                    presence_sum += v;
                    if (v < 1) {
                        ++fractional_entries;
                        fractional_sum += v;
                    }
                }
            o.cell_qc = config.get<bool>("cell_qc", true);
            o.assignment_qc = config.get<bool>("assignment_qc", true);
            o.parallel_draws = config.get<bool>("parallel_draws", true);
            o.parallel_pairs = config.get<bool>("parallel_pairs", true);
            // Every target's CRT sampler is kept unless that would take more than
            // half of the machine's memory.
            const auto pages = ::sysconf(_SC_PHYS_PAGES), page = ::sysconf(_SC_PAGE_SIZE);
            const std::size_t half_memory_mb =
                pages > 0 && page > 0
                    ? static_cast<std::size_t>(pages) / 2 * static_cast<std::size_t>(page) >> 20
                    : 4096;
            sampler_cache_mb = config.get<std::size_t>("sampler_cache_mb", half_memory_mb);
            o.sampler_cache_bytes = sampler_cache_mb << 20;
            const auto warn_samplers = [&](std::size_t rebuilt) {
                if (rebuilt)
                    std::cerr << "warning: the CRT samplers of " << rebuilt
                              << " target(s) did not fit sampler_cache_mb (" << sampler_cache_mb
                              << ") and were rebuilt for every pair, which is slow; raise "
                                 "sampler_cache_mb"
                              << (adaptive ? "\n"
                                           : ", or use checkpoint_dir without tile sizes, which "
                                             "splits the targets into blocks that fit\n");
            };
            if (config.count("reuse_draws"))
                o.reuse_draws = config.get<bool>("reuse_draws");
            o.batch_scoring = batch_scoring;
            o.shared_screen = shared_screen;
            reuse_draws = o.reuse_by_target();
#ifdef RAPIDGLM_CUDA_TRIAL
            if (gpu_direct) {
                require(o.high_moi && !o.resampling.approximate && !reuse_draws &&
                            !sequential_screen && !shared_screen && !early_stop_p &&
                            batch_scoring && crt_draw == "alias_philox" &&
                            gpu_trial::crt_tuning.counts && !o.resampling.confirm,
                        "gpu_direct requires independent high-MOI alias_philox empirical "
                        "device counts");
#ifdef RAPIDGLM_GPU_ADAPTIVE
                t3::plan_device(design, o);
#endif
            }
            if (tier2) {
                require(o.high_moi && !o.resampling.approximate && !reuse_draws &&
                            !sequential_screen && !shared_screen && !early_stop_p &&
                            batch_scoring && o.resampling.side == Side::both && screen == 0.02 &&
                            resolved_budgets == std::vector<std::size_t>{499, 4999999} &&
                            crt_draw == "alias_philox" && gpu_trial::crt_tuning.counts,
                        "gasperini_tier2 requires independent two-sided high-MOI alias_philox "
                        "device counts, screen 0.02 and budgets [499, 4999999]");
                gpu_trial::crt_tuning.gasperini_tier2 = true;
            }
#endif
            require(null_start == "refine" || null_start == "cold",
                    "null_start must be refine/cold");
            o.null_start = null_start == "cold" ? NullStart::cold : NullStart::refine;
            o.resampling.sequential_screen = sequential_screen;
            io::require(std::isfinite(early_stop_p) && early_stop_p >= 0 && early_stop_p < 1,
                        "early_stop_p must be in [0, 1); 0 turns it off");
            o.resampling.early_stop = early_stop_p;
            o.shared_screen_p = config.get<double>("shared_screen_p", o.shared_screen_p);
            io::require(shared_screen || !config.count("shared_screen_p"),
                        "shared_screen_p needs shared_screen");
            o.draw_cache_bytes = config.get<std::size_t>("draw_cache_mb", 8192) << 20;
            o.warm_start_effects = config.get<bool>("warm_start_effects", true);
            require(effect_fits == "all" || effect_fits == "significant" || effect_fits == "none",
                    "effect_fits must be all/significant/none");
            o.effect_fits = effect_fits == "all"           ? EffectFits::all
                            : effect_fits == "significant" ? EffectFits::significant
                                                           : EffectFits::none;
            o.min_nonzero = config.get<std::size_t>("min_nonzero", 7);
            o.alpha = config.get<double>("alpha", 0.1);
            o.lower_quantile = config.get<double>("qc_lower", 0.01);
            o.upper_quantile = config.get<double>("qc_upper", 0.99);
            o.max_mito = config.get<double>("max_mito", 0.2);
            auto adjustment = config.get<std::string>("adjustment", "BH");
            require(adjustment == "BH" || adjustment == "bonferroni", "invalid adjustment");
            o.bonferroni_adjustment = adjustment == "bonferroni";
            require(stream_keys == "identity" || stream_keys == "position",
                    "stream_keys must be identity/position");
            o.stream_keys = stream_keys == "position" ? StreamKeys::position : StreamKeys::identity;
            if (!response_ids_path.empty())
                o.response_ids = io::read_lines(response_ids_path);
            require(adjustment_family == "tested" || adjustment_family == "listed",
                    "adjustment_family must be tested/listed");
            o.family =
                adjustment_family == "listed" ? AdjustmentFamily::listed : AdjustmentFamily::tested;
            o.family_size = {config.get<std::size_t>("family_size_discovery", 0),
                             config.get<std::size_t>("family_size_negative", 0),
                             config.get<std::size_t>("family_size_positive", 0)};
            CellQC qc;
            qc.total_counts = io::read_vector(config.get<std::string>("qc_total", ""));
            qc.detected_features = io::read_vector(config.get<std::string>("qc_detected", ""));
            qc.mitochondrial_fraction = io::read_vector(config.get<std::string>("qc_mito", ""));
            // A grid request is run as sceptre_grid() runs it: pair QC of the whole
            // grid first, then the pairs that pass it and the listed pairs as a
            // list, with the families of listing every pair of the grid.
            io::require(grid_request || !config.count("grid_responses"),
                        "grid_responses needs targets");
            std::vector<PairTally> tally;
            std::array<std::size_t, 3> grid_pairs{};
            if (grid_request) {
                require(o.stream_keys == StreamKeys::identity,
                        "a grid request needs identity stream keys (a list has the positions)");
                const auto target_table = io::read_table(targets_path);
                require(target_table[0] == std::vector<std::string>({"target", "kind"}),
                        "targets header must be target,kind (tab separated)");
                SceptreGrid grid;
                for (std::size_t i = 1; i < target_table.size(); ++i) {
                    const auto &r = target_table[i];
                    require(r[1] == "discovery" || r[1] == "negative",
                            "target kind must be discovery/negative");
                    (r[1] == "negative" ? grid.negative_targets : grid.discovery_targets)
                        .push_back(r[0]);
                }
                if (config.count("grid_responses")) {
                    for (double v : io::read_vector(config.get<std::string>("grid_responses"))) {
                        require(v >= 0 && std::floor(v) == v && v < responses.cols,
                                "invalid response index");
                        grid.responses.push_back(static_cast<std::size_t>(v));
                    }
                    require(!grid.responses.empty(), "grid_responses file has no rows");
                }
                auto checked =
                    count_matrix
                        ? sceptre_pair_qc(design, counts, assignments, guides, grid, qc, o)
                        : sceptre_pair_qc(design, responses, assignments, guides, grid, qc, o);
                // The rows of listing every pair of the grid and the listed pairs
                // (a listed pair may not repeat a pair of the grid in its kind).
                grid.pairs = pairs;
                grid_pairs = rapidglm::detail::grid_rows(guides, grid, checked.tally, o);
                if (o.family == AdjustmentFamily::listed)
                    for (std::size_t k = 0; k < 3; ++k)
                        if (!o.family_size[k])
                            o.family_size[k] = grid_pairs[k];
                checked.passing.insert(checked.passing.end(), pairs.begin(), pairs.end());
                pairs = std::move(checked.passing);
                tally = std::move(checked.tally);
            }
            SceptreResult result;
            const auto checkpoint = config.get<std::string>("checkpoint_dir", "");
#ifdef RAPIDGLM_GPU_ADAPTIVE
            std::optional<io::AdaptiveControls> controls;
            t3::Depths depths{};
            if (adaptive) {
                for (const char *key : {"phase", "tile", "tile_targets", "tile_responses"})
                    io::require(!config.count(key),
                                std::string(key) + " incompatible with adaptive_empirical");
                require(count_matrix && !grid_request && checkpoint.empty() && screen == 0 &&
                            resolved_budgets == std::vector<std::size_t>{499, 199999} &&
                            !o.family_size[0] && !o.family_size[1] && !o.family_size[2],
                        "adaptive_empirical requires explicit pairs, a count matrix, "
                        "no family override, no checkpoint_dir and adaptive budgets");
                std::size_t excluded = 0;
                const auto call_start = std::chrono::steady_clock::now();
                if (holdout) {
                    t3::validate_plan(config, prefix, o);
                    controls.emplace(config, hashes, counts.cols);
                    controls->prepare(design, counts, assignments, guides, qc, o,
                                      config.get<std::uint64_t>("confirmation_seed"));
                    held_fitted = controls->fixed.size();
                    held_excluded = controls->excluded;
                }
                result = t3::run(config, prefix, design, counts, assignments, guides, qc, o,
                                 excluded, &depths, controls ? &controls->targets : nullptr);
                prior_exceeded = depths.prior_exceeded;
                frozen_cutoff = depths.frozen_cutoff;
                initial_calls = depths.initial_calls;
                uncertain_calls = depths.uncertain_calls;
                uncertain_pairs = depths.uncertain_pairs;
                sceptre_call_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - call_start)
                        .count();
                failures += excluded;
                samplers_cached = result.samplers_cached;
                samplers_rebuilt = result.samplers_rebuilt;
                null_fits = result.null_fits;
            } else
#endif
                if (checkpoint.empty()) {
                for (const char *key : {"phase", "tile", "tile_targets", "tile_responses"})
                    io::require(!config.count(key), std::string(key) + " needs checkpoint_dir");
                const auto call_start = std::chrono::steady_clock::now();
                result = count_matrix
                             ? sceptre(design, counts, assignments, guides, pairs, qc, o)
                             : sceptre(design, responses, assignments, guides, pairs, qc, o);
                sceptre_call_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - call_start)
                        .count();
                samplers_cached = result.samplers_cached;
                samplers_rebuilt = result.samplers_rebuilt;
                null_fits = result.null_fits;
                null_start_refine_used = result.null_start_used == NullStart::refine;
                null_refined = result.null_refined;
                null_cold_refits = result.null_cold_refits;
                legacy_bounded_nulls = result.legacy_bounded_nulls;
                legacy_dense_pairs = result.legacy_dense_pairs;
            } else {
                tiled.emplace();
                tiled->directory = checkpoint;
                tiled->phase = config.get<std::string>("phase", "all");
                tiled->tile = config.get<std::size_t>("tile", 0);
                // Few targets per tile bound the host's store of shared draws.
                const bool store_draws = reuse_draws && (!gpu_crt || legacy_mode);
                tiled->tile_targets = config.get<std::size_t>("tile_targets", store_draws ? 64 : 0);
                tiled->tile_responses =
                    config.get<std::size_t>("tile_responses", store_draws ? 0 : 256);
                tiled->automatic = !store_draws && !config.count("tile_targets") &&
                                   !config.count("tile_responses");
                // Inputs and settings that change results; not threads, scheduling,
                // cache sizes, paths of the output or of the configuration itself.
                std::vector<std::string> parts;
                const std::function<void(const std::string &, const io::Tree &)> flatten =
                    [&](const std::string &path, const io::Tree &tree) {
                        parts.push_back(path + "=" + tree.data());
                        std::size_t k = 0;
                        for (const auto &child : tree)
                            flatten(path + "/" + std::to_string(k++) + ":" + child.first,
                                    child.second);
                    };
                static const std::set<std::string> volatile_keys = {
                    "phase",          "tile",           "threads",        "output",
                    "checkpoint_dir", "parallel_draws", "parallel_pairs", "sampler_cache_mb",
                    "draw_cache_mb",  "batch_scoring",  "gpu_large_batch"};
                for (const auto &entry : config)
                    if (!volatile_keys.count(entry.first))
                        flatten(entry.first, entry.second);
                // A default that changes results is part of the plan, so that a
                // checkpoint written under another default is not resumed.
                if (!config.count("approximation") && !o.resampling.approximate)
                    parts.push_back("default:approximation=no_approximation");
                if (!config.count("budgets") && gpu_crt && !o.resampling.approximate)
                    parts.push_back("default:budgets=499,4999999");
                if (legacy_mode)
                    parts.push_back("legacy=sceptre-0.99.0");
                if (!config.count("fit_check"))
                    parts.push_back("default:fit_check=" + fit_check_name);
                if (!config.count("reuse_draws") && reuse_draws)
                    parts.push_back("default:reuse_draws=true");
                if (!config.count("confirm_draws"))
                    parts.push_back("default:confirm_draws=" + std::to_string(confirm));
#ifdef RAPIDGLM_CUDA_TRIAL
                // The block reduction uses a different FP64 order from the CPU reference.
                if (gpu_trial::crt_mode == gpu_trial::CrtMode::fused)
                    parts.push_back("alias_philox:gpu-fused-v1");
#endif
                if (!config.count("stream_keys"))
                    parts.push_back("default:stream_keys=identity");
                if (!config.count("adjustment_family"))
                    parts.push_back("default:adjustment_family=tested");
                if (!config.count("null_start"))
                    parts.push_back("default:null_start=refine");
                if (fractional && !config.count("presence_strata"))
                    parts.push_back("default:presence_strata=" + std::to_string(presence_strata));
                // So are the CRT sampler and hazard's fallback without AES
                // instructions: tiles drawn with and without them are not merged.
                if (o.crt && !config.count("crt_draw"))
                    parts.push_back("default:crt_draw=" + crt_draw);
                if (o.crt && hazard_fallback)
                    parts.push_back("crt_draw_used=thinned");
                finish_hashes();
                for (const auto &entry : hashes)
                    if (entry.first != argv[2])
                        parts.push_back(entry.first + "#" + entry.second);
                std::sort(parts.begin(), parts.end());
                io::Sha1 fingerprint;
                for (const auto &part : parts)
                    fingerprint.update(part.data(), part.size() + 1);
                tiled->fingerprint = fingerprint.hex();
                auto merged = count_matrix ? io::sceptre_tiled(*tiled, design, counts, assignments,
                                                               guides, pairs, qc, o)
                                           : io::sceptre_tiled(*tiled, design, responses,
                                                               assignments, guides, pairs, qc, o);
                samplers_rebuilt = tiled->samplers_rebuilt;
                null_fits = tiled->null_fits;
                null_start_refine_used = tiled->null_refine;
                null_refined = tiled->null_refined;
                null_cold_refits = tiled->null_cold_refits;
                if (!merged) {
                    warn_samplers(samplers_rebuilt);
                    out.close();
                    std::filesystem::remove(prefix + ".tsv.tmp");
                    std::cout << "phase " << tiled->phase << ": " << tiled->computed
                              << " tile(s) computed of " << tiled->tiles << " in "
                              << tiled->directory << '\n';
                    return 0;
                }
                result = std::move(*merged);
            }
            warn_samplers(samplers_rebuilt);
            effects_on_gpu = result.effects_on_gpu;
            effects_on_cpu = result.effects_on_cpu;
            if (training)
                io::write_pareto_rule(prefix + ".pareto.json", *training,
                                      hashes.at(config.get<std::string>("pareto_controls")),
                                      hashes.at(config.get<std::string>("pairs")));
            io::pair_table(out, result.tests, apply_pareto);
#ifdef RAPIDGLM_GPU_ADAPTIVE
            if (controls) {
                // Recounting cannot change discovery rows. Publish them now,
                // but only write a run record once all control checks succeed.
                publish_results();
                const auto recount_start = std::chrono::steady_clock::now();
                controls->check(prefix, design, counts, assignments, guides, qc, o, depths,
                                config.get<std::uint64_t>("confirmation_seed"));
                sceptre_call_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - recount_start)
                        .count();
            }
#endif
            retained = result.retained_cells;
            calibration = result.calibration_rejections;
            power = result.power_rejections;
            discoveries = result.discovery_rejections;
            for (const auto &r : result.tests)
                failures += !std::isfinite(r.p_value);
            // A grid request lists every pair of the grid, tested or not.
            pairs_listed = grid_request ? grid_pairs : result.pairs_listed;
            pairs_passing_qc = result.pairs_passing_qc;
            family_sizes = result.family_size;
            if (grid_request) {
                std::ofstream tally_file(prefix + ".tally.tsv");
                io::tally_table(tally_file, tally);
                require(static_cast<bool>(tally_file), "failed writing tally output");
            }
            std::ofstream qq(prefix + ".qq.tsv");
            qq << "expected\tobserved\tlower_95\tupper_95\n";
            for (const auto &q : result.calibration_qq)
                qq << std::setprecision(17) << q.expected << '\t' << q.observed << '\t' << q.lower
                   << '\t' << q.upper << '\n';
            require(static_cast<bool>(qq), "failed writing QQ output");
        } else {
            if (command == "pseudobulk-de" && config.count("units")) {
                auto values = io::read_vector(config.get<std::string>("units"));
                std::vector<std::size_t> units;
                for (double v : values) {
                    require(v >= 0 && std::floor(v) == v && v < design.rows,
                            "invalid aggregation unit");
                    units.push_back(static_cast<std::size_t>(v));
                }
                responses = aggregate_pseudobulk(responses, units, design.rows);
            }
            require(design.rows == responses.rows, "design and response observations differ");
            const auto &mode = dispersion_mode;
            Vector trend;
            if (mode == "shared") {
                options.theta = estimate_shared_theta(design, responses, options, threads);
                options.dispersion = Dispersion::fixed;
            }
            if (mode == "trend") {
                require(command == "fit",
                        "estimated trend currently requires the fit command; supply fixed feature "
                        "dispersions through the C++ API for tests");
                trend = estimate_dispersion_trend(responses,
                                                  fit_batch(design, responses, options, threads));
            }
            if (command == "fit") {
                auto fits = fit_batch(design, responses, options, threads, trend);
                io::fits_table(out, fits);
                for (const auto &f : fits)
                    failures += !f.ok();
            } else if (command == "da-lr") {
                auto group = io::read_vector(config.get<std::string>("group"));
                auto tests = differential_accessibility(design, responses, group, options, threads);
                io::regression_table(out, tests);
                for (const auto &t : tests)
                    failures += !t.test.valid;
            } else {
                tested = io::hypothesis(config, design.cols);
                require(test == "wald" || test == "lr" || test == "ql", "test must be wald/lr/ql");
                if (test == "ql") {
                    require(dispersion_mode == "ml" && !config.count("cox_reid"),
                            "test=ql estimates Cox-Reid adjusted ML dispersions itself; leave "
                            "dispersion at ml and omit cox_reid");
                    quasi = quasi_likelihood_tests(design, responses, options, *tested, threads);
                    io::regression_table(out, quasi.tests, &quasi.features);
                    for (const auto &t : quasi.tests)
                        failures += !t.test.valid;
                } else {
                    auto tests = regression_tests(design, responses, options, *tested, test == "lr",
                                                  threads);
                    io::regression_table(out, tests);
                    for (const auto &t : tests)
                        failures += !t.test.valid;
                }
            }
        }
        if (out.is_open())
            publish_results();
        double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        struct rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        double load[3] = {0, 0, 0};
        getloadavg(load, 3);
        std::ofstream record(prefix + ".run.json");
        require(static_cast<bool>(record), "cannot create run record");
        record << "{\n  \"version\": ";
        io::quoted(record, version);
        record << ",\n  \"command\": ";
        io::quoted(record, command);
        if (sceptre_call_seconds >= 0)
            record << ",\n  \"sceptre_call_seconds\": " << std::setprecision(17)
                   << sceptre_call_seconds;
        if (bulk_call_seconds >= 0)
            record << ",\n  \"bulk_call_seconds\": " << std::setprecision(17) << bulk_call_seconds;
        if (training || frozen) {
            record << ",\n  \"pareto\": {\"mode\":\"" << (training ? "train" : "apply") << "\",";
            const auto rule = training ? training->rule() : *frozen;
            io::rule_fields(record, rule);
            record << ",\"assignment_kind\":\"" << io::assignment_kind(rule) << "\"";
            record << ",\"pareto_fallback\":\"" << io::fallback_name(rule) << "\"";
            record << ",\"learned_draws\":" << rule.learned_draws;
            record << "}";
        }
#ifdef RAPIDGLM_LAPACK_SOLVES
        record << ",\n  \"lapack_solves\": true";
#else
        record << ",\n  \"lapack_solves\": false";
#endif
        record << ",\n  \"config_path\": ";
        io::quoted(record, argv[2]);
        record << ",\n  \"division\": ";
        io::quoted(record, vmath::division_name());
#ifdef RAPIDGLM_CUDA_TRIAL
        gpu_trial::write_record(record);
#ifdef RAPIDGLM_GPU_ADAPTIVE
        if (gpu_trial::cpu_reason)
            record << ",\n  \"gpu_trial\": {\"mode\": \"cpu\", \"fallback\": \""
                   << gpu_trial::cpu_reason << "\", \"crt_draws\": 0, \"device_counted_pairs\": 0}";
#endif
#endif
        record << ",\n  \"parameters\": ";
        record << config_text;
        if (command == "bulk-de") {
            record << ",\n  \"test\": ";
            io::quoted(record, test);
            record << std::setprecision(17) << ",\n  \"size_factors\": [";
            for (std::size_t i = 0; i < bulk.size_factors.size(); ++i)
                record << (i ? "," : "") << bulk.size_factors[i];
            record << "],\n  \"trend\": ";
            io::quoted(record, bulk.trend);
            const auto number = [&](const char *name, double v) {
                record << ",\n  \"" << name << "\": ";
                if (std::isfinite(v))
                    record << v;
                else
                    record << "null";
            };
            number("asymptotic_dispersion", bulk.asymptotic_dispersion);
            number("extra_poisson", bulk.extra_poisson);
            number("log_residual_variance", bulk.log_residual_variance);
            number("prior_variance", bulk.prior_variance);
            number("cooks_cutoff", bulk.cooks_cutoff);
            record << ",\n  \"cooks_dispersion\": \""
                   << (config.get<bool>("legacy_cooks", true) ? "legacy_pydeseq2" : "rapidglm")
                   << "\"";
            number("filter_threshold", bulk.filter_threshold);
            number("filter_theta", bulk.filter_theta);
            record << ",\n  \"replaced_genes\": " << bulk.replaced_genes;
            record << ",\n  \"lfc_prior_variance\": [";
            for (std::size_t c = 0; c < bulk.lfc_prior_variance.size(); ++c)
                record << (c ? "," : "") << bulk.lfc_prior_variance[c];
            record << "]";
        }
        if (command == "scan") {
            record << ",\n  \"null_model\": ";
            io::quoted(record, null_model);
            record << ",\n  \"calibration\": ";
            io::quoted(record, calibration_name);
            record << ",\n  \"effect_fits\": ";
            io::quoted(record, effect_fits);
            record << ",\n  \"crt_draw\": ";
            io::quoted(record, crt_draw);
            record << ",\n  \"crt_draw_used\": ";
            io::quoted(record, hazard_fallback ? "thinned" : crt_draw);
            record << ",\n  \"screen\": " << screen;
        }
        if (command == "sceptre") {
            record << ",\n  \"null_model\": ";
            io::quoted(record, null_model);
            record << ",\n  \"null_fit_method\": ";
            io::quoted(record, legacy_scheme             ? "sceptre_099_poisson_nb_ml_mm_pilot"
                               : null_model == "sceptre" ? "poisson_coefficients_conditional_nb_ml"
                                                         : "direct_glm");
            record << ",\n  \"score_numerator\": ";
            io::quoted(record,
                       null_model == "sceptre" ? "sceptre_uncorrected" : "nuisance_projected");
            record << ",\n  \"effect_fit_method\": "
                   << (fractional_effect == "mixture" ? "\"mixture_one_parameter\""
                                                      : "\"direct_glm\"");
            if (fractional)
                record << ",\n  \"assignment_mode\": \"presence\",\n  \"presence_strata\": "
                       << presence_strata << ",\n  \"presence_entries\": " << presence_entries
                       << ",\n  \"presence_sum\": " << std::setprecision(17) << presence_sum
                       << ",\n  \"fractional_entries\": " << fractional_entries
                       << ",\n  \"fractional_sum\": " << fractional_sum;
            record << ",\n  \"effect_fits\": ";
            io::quoted(record, effect_fits);
            record << ",\n  \"fit_check\": ";
            io::quoted(record, fit_check_name);
            if (legacy_mode)
                record << ",\n  \"legacy\": true,\n  \"crt_seed_used\": 4";
            else if (legacy_gpu)
                record << ",\n  \"legacy_gpu\": true,\n  \"crt_seed_used\": " << seed
                       << ",\n  \"legacy_bounded_nulls\": " << legacy_bounded_nulls
                       << ",\n  \"legacy_dense_pairs\": " << legacy_dense_pairs;
            record << ",\n  \"approximation\": ";
            io::quoted(record, approx);
            record << ",\n  \"budgets\": [";
            for (std::size_t i = 0; i < resolved_budgets.size(); ++i)
                record << (i ? ", " : "") << resolved_budgets[i];
            record << "]";
            record << ",\n  \"confirm_draws\": " << confirm;
            record << ",\n  \"crt_draw\": ";
            io::quoted(record, crt_draw);
            record << ",\n  \"crt_draw_used\": ";
            io::quoted(record, legacy_mode       ? "legacy_mt19937"
                               : hazard_fallback ? "thinned"
                                                 : crt_draw);
            if (command == "sceptre") {
                record << ",\n  \"count_matrix\": " << (count_matrix ? "true" : "false");
                record << ",\n  \"reuse_draws\": " << (reuse_draws ? "true" : "false");
                record << ",\n  \"batch_scoring\": " << (batch_scoring ? "true" : "false");
                record << ",\n  \"shared_screen\": " << (shared_screen ? "true" : "false");
                record << ",\n  \"sequential_screen\": " << (sequential_screen ? "true" : "false");
                record << ",\n  \"early_stop_p\": " << early_stop_p;
                if (shared_screen)
                    record << ",\n  \"shared_screen_p\": "
                           << config.get<double>("shared_screen_p", 0.05);
                record << ",\n  \"samplers\": {\"cache_mb\": " << sampler_cache_mb
                       << ", \"cached_targets\": " << samplers_cached
                       << ", \"targets_rebuilt_per_pair\": " << samplers_rebuilt << "}";
                record << ",\n  \"stream_keys\": ";
                io::quoted(record, stream_keys);
                record << ",\n  \"response_ids\": "
                       << (response_ids_path.empty() ? "false" : "true");
                record << ",\n  \"adjustment_family\": ";
                io::quoted(record, adjustment_family);
                const auto by_kind = [&](const char *name, const std::array<std::size_t, 3> &n) {
                    record << ",\n  \"" << name << "\": {\"discovery\": " << n[0]
                           << ", \"negative\": " << n[1] << ", \"positive\": " << n[2] << "}";
                };
                by_kind("pairs_listed", pairs_listed);
                by_kind("pairs_passing_qc", pairs_passing_qc);
                by_kind("family_size", family_sizes);
                record << ",\n  \"null_fits\": " << null_fits;
                record << ",\n  \"effects_fitted\": {\"gpu\": " << effects_on_gpu
                       << ", \"cpu\": " << effects_on_cpu << "}";
                record << ",\n  \"null_start\": ";
                io::quoted(record, null_start);
                record << ",\n  \"null_start_used\": "
                       << (null_start_refine_used ? "\"refine\"" : "\"cold\"")
                       << ",\n  \"null_refined\": " << null_refined
                       << ",\n  \"null_cold_refits\": " << null_cold_refits;
                if (grid_request)
                    record << ",\n  \"grid\": true";
            }
            if (tiled)
                record << ",\n  \"tiles\": {\"count\": " << tiled->tiles
                       << ", \"computed_here\": " << tiled->computed
                       << ", \"computed_seconds\": " << std::setprecision(6)
                       << tiled->computed_seconds << ", \"tile_targets\": " << tiled->tile_targets
                       << ", \"tile_responses\": " << tiled->tile_responses << "}";
            if (gpu_direct)
                record << ",\n  \"gpu_direct\": true";
            if (holdout)
                record << ",\n  \"held_fitted\": " << held_fitted
                       << ",\n  \"held_excluded\": " << held_excluded;
            // The stopping rule in effect; the defaults are those of the adaptive screen.
            // Written apart from the record's stream, whose precision other fields set.
            const auto setting = [](double x) {
                std::ostringstream text;
                text << std::setprecision(15) << x;
                return text.str();
            };
            if (adaptive) {
                record << ",\n  \"prior_exceeded\": " << (prior_exceeded ? "true" : "false")
                       << ",\n  \"confirmation_seed\": "
                       << config.get<std::uint64_t>("confirmation_seed")
                       << ",\n  \"prior_m\": " << config.get<std::size_t>("prior_m")
                       << ",\n  \"prior_r\": " << config.get<std::size_t>("prior_r")
                       << ",\n  \"stop_risk\": " << setting(config.get<double>("stop_risk", 0.005))
                       << ",\n  \"stop_margin\": "
                       << setting(config.get<double>("stop_margin", 1.5))
                       << ",\n  \"dynamic_confirmation\": " << (dynamic ? "true" : "false");
                if (dynamic) {
                    std::ostringstream exact;
                    exact << std::setprecision(17) << frozen_cutoff;
                    record << ",\n  \"estimation_seed\": "
                           << config.get<std::uint64_t>("estimation_seed")
                           << ",\n  \"estimation_draws\": 999999"
                           << ",\n  \"confirmation_cap\": "
                           << config.get<std::size_t>("confirmation_cap", 50000000)
                           << ",\n  \"confirmation_confidence\": "
                           << setting(config.get<double>("confirmation_confidence", .999))
                           << ",\n  \"initial_calls\": " << initial_calls
                           << ",\n  \"frozen_cutoff\": " << exact.str()
                           << ",\n  \"uncertain_pairs\": " << uncertain_pairs
                           << ",\n  \"uncertain_calls\": " << uncertain_calls;
                } else
                    record << ",\n  \"deep_confirmation\": "
                           << (config.get<bool>("deep_confirmation", true) ? "true" : "false");
            }
            record << ",\n  \"resampling_policy\": "
                   << (adaptive     ? "\"adaptive_empirical\""
                       : tier2      ? "\"gasperini_tier2\""
                       : screen > 0 ? "\"empirical_screen\""
                                    : "\"rapidglm\"")
                   << ",\n  \"screen\": " << screen;
        }
        if (tested) {
            record << ",\n  \"hypothesis\": ";
            io::hypothesis_record(record, *tested);
        }
        if (command == "pseudobulk-de" || command == "dose-trend") {
            record << ",\n  \"test\": ";
            io::quoted(record, test);
            if (test == "ql") {
                record << ",\n  \"ql_dispersion\": \"cox_reid_adjusted_ml\""
                       << ",\n  \"ql_dispersion_features\": " << quasi.dispersion_features
                       << ",\n  \"ql_trend_window\": " << quasi.trend_window
                       << ",\n  \"ql_abundance_trend\": "
                       << (quasi.abundance_trend ? "true" : "false")
                       << ",\n  \"ql_df_prior\": " << std::setprecision(17) << quasi.df_prior;
            }
        }
        record << ",\n  \"input_sha1\": {";
        bool first = true;
        finish_hashes();
        for (const auto &entry : hashes) {
            if (!first)
                record << ',';
            first = false;
            io::quoted(record, entry.first);
            record << ':';
            io::quoted(record, entry.second);
        }
        record << "}";
        record << ",  \"seed\": " << seed << ",\n  \"threads\": " << threads
               << ",\n  \"observations\": " << responses.rows
               << ",\n  \"features\": " << responses.cols << ",\n  \"retained_cells\": " << retained
               << ",\n  \"invalid_tests_or_fits\": " << failures
               << ",\n  \"calibration_rejections\": " << calibration
               << ",\n  \"power_rejections\": " << power
               << ",\n  \"discovery_rejections\": " << discoveries
               << ",\n  \"wall_seconds\": " << std::setprecision(17) << seconds
               << ",\n  \"peak_rss_kib\": " << usage.ru_maxrss << ",\n  \"load_average\": ["
               << load[0] << ',' << load[1] << ',' << load[2] << "],\n  \"api_frozen\": false\n}\n";
        record.close();
        require(static_cast<bool>(record), "failed writing run record");
        std::cout << prefix << ".tsv (" << failures << " invalid rows; " << seconds << " s)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "rapidglm: " << e.what() << '\n';
        return 2;
    }
}
