#include "subgraphboost/split_objective.h"

#include <stdexcept>

#include "subgraphboost/subset_bound.h"

namespace subgraphboost {

std::unique_ptr<SubsetBound> NewtonObjective::make_bound(
    const SampleStats& stats, const BoundSpec& spec) const {
  return make_subset_bound(*this, stats, spec);
}

std::unique_ptr<SplitObjective> make_objective(const ObjectiveSpec& spec) {
  if (!(spec.lambda > 0.0))
    throw std::runtime_error("lambda must be positive for the Newton objective");
  return std::unique_ptr<SplitObjective>(
      new NewtonObjective(spec.lambda, spec.gamma));
}

}  // namespace subgraphboost
