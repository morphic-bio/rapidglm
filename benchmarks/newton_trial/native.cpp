// Single-core, full-data fit benchmark. Timings exclude input, preparation,
// result serialization and symbolization. Do not time with the sampler on.
#include "profile.hpp"
#include "qtl_cli.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace rapidglm;
int main(int argc, char **argv) {
    if (argc < 9) {
        std::cerr << "usage: native gas|qtl poisson|fixed|joint count repeats hz prefix "
                     "responses design [libraries]\n";
        return 2;
    }
    const std::string task = argv[1], model = argv[2], prefix = argv[6];
    const int count = std::stoi(argv[3]), repeats = std::stoi(argv[4]), hz = std::stoi(argv[5]);
    require(count > 0 && repeats > 0 && (!hz || (hz >= 10 && hz <= 100000)), "bad sizes");
    Matrix x;
    std::vector<Vector> y(count);
    FitOptions opt;
    if (task == "qtl" && argc == 10) {
        auto bed = cli::read_phenotype_bed(argv[7]);
        x = cli::covariate_design(argv[8], bed.samples);
        opt.offset = cli::library_offsets(argv[9], bed.samples);
        require(std::size_t(count) <= bed.values.size(), "too many genes");
        for (int i = 0; i < count; ++i)
            y[i] = bed.values[i * bed.values.size() / count];
    } else {
        require(task == "gas" && argc == 9, "bad inputs");
        auto counts = cli::read_market_counts(argv[7]);
        x = cli::read_matrix(argv[8]);
        require(std::size_t(count) <= counts.cols, "too many genes");
        for (int i = 0; i < count; ++i)
            y[i] = counts.column(i * counts.cols / count);
    }
    require(model == "poisson" || model == "fixed" || model == "joint", "bad family");
    opt.family = model == "poisson" ? Family::poisson : Family::negative_binomial;
    opt.dispersion = model == "fixed" ? Dispersion::fixed : Dispersion::ml;
    opt.theta = 10;
    opt.design = prepare_design(x);
    opt.retain_observations = false;
    std::vector<FitResult> results(count);
    results[0] = fit(x, y[0], opt);
#ifdef RAPIDGLM_STEP_TRIAL
    if (auto *choice = std::getenv("RAPIDGLM_FIRST_STEP"))
        detail::trial_first_step = std::stod(choice);
    require(detail::trial_first_step >= 1 && detail::trial_first_step <= 2, "invalid trial step");
    detail::trial_evaluations = detail::trial_retries = 0;
#endif
    using Clock = std::chrono::steady_clock;
    if (hz)
        sample_pc::start(hz);
    const auto start = Clock::now();
    std::size_t iterations = 0, bad = 0;
    double check = 0;
    for (int r = 0; r < repeats; ++r) {
        for (int i = 0; i < count; ++i) {
            results[i] = fit(x, y[i], opt);
            iterations += results[i].iterations;
            bad += !results[i].ok();
            if (results[i].ok())
                check += results[i].log_likelihood;
        }
    }
    const double time = std::chrono::duration<double>(Clock::now() - start).count();
    if (hz)
        sample_pc::stop((prefix + ".pcs").c_str());
    std::cout << prefix << ' ' << std::setprecision(12) << time << ' ' << iterations << ' ' << bad
              << ' ' << check << ' ' << sample_pc::used
#ifdef RAPIDGLM_STEP_TRIAL
              << ' ' << detail::trial_evaluations << ' ' << detail::trial_retries
#endif
              << '\n';
    std::ofstream out(prefix + ".tsv");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(17);
    for (const auto &f : results) {
        out << status_name(f.status) << '\t' << f.has_boundary() << '\t' << f.theta_boundary << '\t'
            << f.iterations << '\t' << f.log_likelihood << '\t' << f.theta;
        for (const auto *v : {&f.coefficients, &f.standard_errors})
            for (double b : *v)
                out << '\t' << b;
        out << '\n';
    }
}
