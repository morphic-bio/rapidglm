        // Benchmark only. This routine follows BH and cannot alter selection.
        if (std::getenv("STUDY_EFFECT_BATCH") && !selected.empty()) {
            const std::size_t n = cells.size(), p = common_design.cols + 1;
            require(n == 207324 && p == 7 && o.high_moi && o.crt && o.warm_start_effects &&
                        o.integration == Integration::union_guides && !o.nt_controls &&
                        !shard.results && common_options.weights.empty() &&
                        common_options.family == Family::negative_binomial &&
                        common_options.dispersion == Dispersion::ml && common_options.ridge == 0 &&
                        !common_options.robust && !common_options.cox_reid &&
                        common_options.start.empty(),
                    "unexpected model for effect study");
            const Vector off = common_options.offset.empty() ? Vector(n, 0) : common_options.offset;
            require(off.size() == n, "effect study offset");
            const auto limit = std::stoul(std::getenv("STUDY_EFFECT_BATCH"));
            require(limit > 0 && limit <= 256, "effect batch");
            std::vector<std::size_t> jobs;
            for (auto k : selected) {
                const auto &fit = effect_starts[row_task[k]];
                if (fit && fit->ok() && !fit->has_boundary() && !fit->theta_boundary &&
                    fit->coefficients.size() == 6 && fit->theta > common_options.theta_min &&
                    fit->theta < common_options.theta_max)
                    jobs.push_back(k);
            }
            std::vector<unsigned char> finished(result.tests.size());
            std::unique_ptr<gpu_newton::Solver> solver;
            std::size_t previous = 0;
            for (std::size_t at = 0; at < jobs.size(); at += limit) {
                const auto m = std::min<std::size_t>(limit, jobs.size() - at);
                if (m != previous) {
                    solver.reset();
                    solver = std::make_unique<gpu_newton::Solver>(n, p, m);
                    previous = m;
                }
                Vector ys(n * m);
                std::vector<unsigned char> g(n * m);
                std::vector<gpu_newton::Result> starts(m), models(m);
                parallel_for(m, o.threads, [&](auto j) {
                    const auto id = row_task[jobs[at + j]];
                    const auto &task = tasks[id];
                    const auto &treatment = membership(task).treatment;
                    const auto y = responses.column(task.pair.response);
                    const auto &fit = *effect_starts[id];
                    std::copy(fit.coefficients.begin(), fit.coefficients.end(), starts[j].beta);
                    starts[j].theta = fit.theta;
                    for (std::size_t i = 0; i < n; ++i) {
                        ys[j * n + i] = y[cells[i]];
                        g[j * n + i] = treatment[cells[i]];
                    }
                });
                solver->effects(common_design.values.data(), off.data(), ys.data(), g.data(),
                                starts.data(), models.data());
                for (std::size_t j = 0; j < m; ++j) {
                    const auto &u = models[j];
                    const auto k = jobs[at + j];
                    if (u.status || !std::isfinite(u.beta[p - 1]) || !std::isfinite(u.se[p - 1]) ||
                        !(u.se[p - 1] > 0) ||
                        !(u.theta > common_options.theta_min && u.theta < common_options.theta_max))
                        continue;
                    auto &r = result.tests[k];
                    r.log2fc = u.beta[p - 1] / std::log(2.);
                    r.log2fc_se = u.se[p - 1] / std::log(2.);
                    finished[k] = 1;
                }
            }
            selected.erase(std::remove_if(selected.begin(), selected.end(),
                                          [&](auto k) { return finished[k]; }),
                           selected.end());
        }
