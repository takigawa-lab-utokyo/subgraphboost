#ifndef SUBGRAPHBOOST_STAT_SUM_H_
#define SUBGRAPHBOOST_STAT_SUM_H_

#include <cstdint>

namespace subgraphboost {

// First- and second-order loss statistics accumulated over a set of samples.
// The search only ever compares sums, never individual samples, so this is the
// single currency exchanged between the sample table, the split objective and
// the pruning bound.
struct StatSum {
  double gradient = 0.0;
  double hessian = 0.0;
  std::uint64_t samples = 0;

  void add(double sample_gradient, double sample_hessian) {
    gradient += sample_gradient;
    hessian += sample_hessian;
    ++samples;
  }
};

// Statistics of `total` minus those of the part sent to one child.
inline StatSum complement(const StatSum& total, const StatSum& part) {
  StatSum rest;
  rest.gradient = total.gradient - part.gradient;
  rest.hessian = total.hessian - part.hessian;
  rest.samples = total.samples - part.samples;
  return rest;
}

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_STAT_SUM_H_
