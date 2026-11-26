#ifndef SUBGRAPHBOOST_SPLIT_OBJECTIVE_H_
#define SUBGRAPHBOOST_SPLIT_OBJECTIVE_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "subgraphboost/stat_sum.h"

namespace subgraphboost {

class SampleStats;
class SubsetBound;
struct BoundSpec;

// A split objective policy.
//
// Write T for the samples reaching the current tree node and S subset T for the
// samples the candidate split sends to the right child.  Every policy has the
// separable form
//
//     gain(S) = score(S) + score(T \ S) - score(T) - penalty,
//
// is therefore symmetric under S <-> T \ S, and is defined only on feasible
// pairs of children.  The search maximizes gain(S) over the sets S induced by
// (pattern, threshold) pairs; it never inspects the formulas below.
class SplitObjective {
 public:
  virtual ~SplitObjective() = default;

  // Name used in the JSON report and in error messages.
  virtual const char* name() const = 0;

  // score(child): the value one child contributes to the node objective.
  virtual double child_score(const StatSum& child) const = 0;

  // gain(S) as above.  Only meaningful when feasible(selected, total).
  virtual double gain(const StatSum& selected, const StatSum& total) const = 0;

  // Domain condition of the policy itself.  The search additionally applies the
  // user's --min-child-hessian and --min-child-size constraints, which are
  // not part of this condition: a descendant may satisfy them where its
  // ancestor does not.  Only the opt-in Hessian-weight bound uses the former, in
  // the form that holds for every descendant alike; see subset_bound.h.
  virtual bool feasible(const StatSum& selected,
                        const StatSum& total) const = 0;

  // gain of the degenerate split S = {} (equivalently S = T): the value the
  // descendant bound falls back to when no proper subset is feasible.
  virtual double no_split_gain() const = 0;

  // Antimonotone upper bound of the kind `spec` names over the subsets of a
  // pattern support; see subset_bound.h.  The returned object borrows `stats`,
  // which must outlive it.
  virtual std::unique_ptr<SubsetBound> make_bound(
      const SampleStats& stats, const BoundSpec& spec) const = 0;

 protected:
  // Shared domain condition: a split with an empty child is not a split.
  // A child is nonempty when it holds a sample (which may carry zero Hessian)
  // or positive Hessian mass; the latter covers the convex-hull points of the
  // Hessian-weight bound, which carry statistics but no sample count.
  static bool both_children_nonempty(const StatSum& selected,
                                     const StatSum& total) {
    return nonempty(selected) && nonempty(complement(total, selected));
  }

 private:
  static bool nonempty(const StatSum& part) {
    return part.samples > 0 || part.hessian > 0.0;
  }
};

// Regularized second-order Newton gain (the XGBoost-style split criterion):
//
//     score(C)  = 1/2 * (sum_C g)^2 / (sum_C h + lambda)
//     weight(C) = -(sum_C g) / (sum_C h + lambda)
//     gain(S)   = score(S) + score(T\S) - score(T) - gamma.
class NewtonObjective final : public SplitObjective {
 public:
  NewtonObjective(double lambda, double gamma)
      : lambda_(lambda), gamma_(gamma) {}

  const char* name() const override { return "newton"; }

  double child_score(const StatSum& child) const override {
    return 0.5 * child.gradient * child.gradient / (child.hessian + lambda_);
  }

  double gain(const StatSum& selected, const StatSum& total) const override {
    const StatSum other = complement(total, selected);
    return child_score(selected) + child_score(other) - child_score(total) -
           gamma_;
  }

  bool feasible(const StatSum& selected, const StatSum& total) const override {
    return both_children_nonempty(selected, total);
  }

  // Not splitting still pays the split penalty in the sense used by the bound:
  // it is the largest gain reachable without separating any sample.
  double no_split_gain() const override { return -gamma_; }

  std::unique_ptr<SubsetBound> make_bound(
      const SampleStats& stats, const BoundSpec& spec) const override;

 private:
  double lambda_;
  double gamma_;
};

// Which policy to build, with its hyper-parameters.  Kept separate from the
// classes so that command-line parsing never touches objective internals.
struct ObjectiveSpec {
  double lambda = 1.0;
  double gamma = 0.0;
};

// Builds the policy and validates its hyper-parameters.  Throws
// std::runtime_error for an inadmissible combination.
std::unique_ptr<SplitObjective> make_objective(const ObjectiveSpec& spec);

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_SPLIT_OBJECTIVE_H_
