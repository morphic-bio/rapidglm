#pragma once
#include <memory>

// Trial-only extensions for the unweighted six-column panel.
namespace panel {
constexpr int p = 6, triangle = p * (p + 1) / 2;
class Products {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Products(int n, int k);
    ~Products();
    // X is row-major, Y response-major. Set gram null for Bernoulli.
    void upload(const double *x, const double *y, double *xy, double *gram);
    // Per response, return RSS for Gaussian, or loglik and lower Fisher triangle for logit.
    void evaluate(const double *beta, bool logit, double *out);
};
} // namespace panel
