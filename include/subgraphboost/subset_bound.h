#ifndef SUBGRAPHBOOST_SUBSET_BOUND_H_
#define SUBGRAPHBOOST_SUBSET_BOUND_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "subgraphboost/sample_stats.h"
#include "subgraphboost/split_objective.h"
#include "subgraphboost/stat_sum.h"

namespace subgraphboost {

// Upper bound on the gain of every split reachable below the pattern currently
// visited by the enumerator.
//
// Presence support is antimonotone along the enumeration tree even though image
// counts themselves are not: a descendant pattern occurs only in graphs where
// its ancestor occurs.  Hence the set S selected by *any* count threshold of
// *any* descendant is a subset of the ancestor's support.  A bound over all
// subsets of the support therefore prunes the entire subtree soundly.
class SubsetBound {
 public:
  virtual ~SubsetBound() = default;
  // max { gain(S) : S subset of `support` }, or an upper bound on it.  Minus
  // infinity states that no descendant split is admissible at all.
  virtual double upper_bound(const SupportSet& support) const {
    return upper_bound(support, std::numeric_limits<double>::infinity());
  }
  // The same bound, except that once the value is known to exceed `stop` the
  // scan may end early and return any value above `stop`.  A caller that only
  // compares the bound with `stop` gets the same answer for less work.
  virtual double upper_bound(const SupportSet& support, double stop) const = 0;
};

// Which relaxation of the descendants' splits a bound maximizes over.
struct BoundSpec {
  enum class Kind {
    // Every subset of the support, the support bound B of the paper; see
    // SupportBound.  make_subset_bound() tightens it with the minimum child
    // size where that costs nothing extra (see SizeLimitedBound), which
    // App. A.4 allows: any value between B_{m,l} and B returns the same split.
    kSupport,
    // Only subsets whose two children both carry `min_child_hessian`; see
    // HessianWeightBound.
    kHessianWeight,
  };
  Kind kind = Kind::kSupport;
  double min_child_hessian = 0.0;
  // Minimum child size l: both children of an admissible split hold at least
  // this many examples.  The default imposes nothing beyond nonempty children.
  std::size_t min_child_size = 1;
};

// Visits the members of a support in increasing gradient/Hessian ratio, ties
// by gradient and then by id, passing each member's gradient and Hessian.  Ranks are marked in a
// bitset that stays zero between calls: a call scans and clears only the words
// between its lowest and highest rank, so it costs O(|support| + span/64).  A
// support of a few members is sorted instead, which visits the same order.
// The scan ends early, leaving the bitset clear, once `visit` returns false.
class RatioOrderWalk {
 public:
  explicit RatioOrderWalk(const SampleStats& stats)
      : stats_(stats), rank_bits_((stats.ratio_order().size() + 63) / 64, 0) {}

  template <class Visit>
  void operator()(const SupportSet& support, Visit&& visit) const {
    const double* gradient = stats_.gradient_by_rank().data();
    const double* hessian = stats_.hessian_by_rank().data();
    const auto emit = [&](unsigned rank) {
      return visit(gradient[rank], hessian[rank]);
    };
    if (support.size() * kSortFactor < rank_bits_.size()) {
      ranks_.clear();
      for (unsigned id : support.ids()) ranks_.push_back(stats_.ratio_rank(id));
      std::sort(ranks_.begin(), ranks_.end());
      for (unsigned rank : ranks_)
        if (!emit(rank)) return;
      return;
    }
    std::size_t low = rank_bits_.size(), high = 0;
    for (unsigned id : support.ids()) {
      const unsigned rank = stats_.ratio_rank(id);
      const std::size_t word = rank / 64;
      rank_bits_[word] |= std::uint64_t(1) << (rank % 64);
      low = std::min(low, word);
      high = std::max(high, word);
    }
    for (std::size_t word = low; word <= high && word < rank_bits_.size(); ++word) {
      auto bits = rank_bits_[word];
      rank_bits_[word] = 0;
      while (bits) {
        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(bits));
        bits &= bits - 1;
        if (!emit(static_cast<unsigned>(word * 64 + bit))) {
          std::fill(rank_bits_.begin() + word, rank_bits_.begin() + high + 1, 0);
          return;
        }
      }
    }
  }

 private:
  // Sorting k ranks beats scanning the bitset once k is this many times
  // smaller than the number of words.
  static constexpr std::size_t kSortFactor = 8;
  const SampleStats& stats_;
  mutable std::vector<std::uint64_t> rank_bits_;
  mutable std::vector<unsigned> ranks_;
};

// Shared state of the bounds below: the policy, the node statistics and the
// node-invariant terms of the gain.
//
// The policy is a template parameter, chosen once per invocation, so the O(|S|)
// scans call gain() without virtual dispatch.
template <class Objective>
class RatioOrderScan : public SubsetBound {
 protected:
  RatioOrderScan(const Objective& objective, const SampleStats& stats)
      : objective_(objective),
        stats_(stats),
        walk_(stats),
        parent_score_(objective.child_score(stats.total())),
        no_split_gain_(objective.no_split_gain()) {}

  StatSum support_sum(const SupportSet& support) const {
    if (support.has_sum()) return support.sum();
    StatSum whole;
    for (unsigned id : support.ids())
      whole.add(stats_.gradient(id), stats_.hessian(id));
    return whole;
  }

  double gain(const StatSum& selected, const StatSum& total) const {
    const StatSum other = complement(total, selected);
    // Keep the policy's left-associative arithmetic while reusing the invariant
    // parent term: score(selected) + score(other) - score(total) + no_split.
    return (objective_.child_score(selected) + objective_.child_score(other) -
            parent_score_) +
           no_split_gain_;
  }

  const Objective& objective_;
  const SampleStats& stats_;
  const RatioOrderWalk walk_;
  const double parent_score_;
  const double no_split_gain_;
};

// Bound obtained by scanning the gradient/Hessian ratio order.
//
// For a separable objective whose child score is a convex function of the child
// statistics, the subsets of a support that maximize gain are extreme points of
// the achievable (sum g, sum h) region, which are exactly the prefixes and the
// suffixes of the samples ordered by g_i / h_i.  The Newton objective satisfies
// this, so the scan below gives the exact subset optimum (Theorem 1 of the paper).
template <class Objective>
class SupportBound final : public RatioOrderScan<Objective> {
  using Base = RatioOrderScan<Objective>;

 public:
  SupportBound(const Objective& objective, const SampleStats& stats)
      : Base(objective, stats) {}

  using SubsetBound::upper_bound;
  double upper_bound(const SupportSet& support, double stop) const override {
    const StatSum& total = this->stats_.total();
    const StatSum whole = this->support_sum(support);
    double best = this->objective_.no_split_gain();
    if (best > stop) return best;
    StatSum prefix;
    this->walk_(support, [&](double gradient, double hessian) {
      prefix.add(gradient, hessian);
      if (this->objective_.feasible(prefix, total))
        best = std::max(best, this->gain(prefix, total));
      const StatSum suffix = complement(whole, prefix);
      if (this->objective_.feasible(suffix, total))
        best = std::max(best, this->gain(suffix, total));
      return !(best > stop);
    });
    return best;
  }
};

// The ratio-order bound restricted to the splits --min-child-hessian admits.
//
// A split is admissible only if both children carry Hessian mass m:
//
//     m <= H(A) <= H(T) - m,
//
// where A is the set it sends to the right child.  The constraint concerns A
// relative to the node, not the pattern that induces A, so it binds every
// descendant split exactly as it binds the ancestor's and may enter the bound.
// (What may not is the ancestor's *own* failure to meet it: a descendant can
// cut a different A out of the same support.)
//
// The points (G(A), H(A)) of the subsets of a support span a zonotope whose
// boundary consists of the ratio-order prefix chain and the suffix chain.  The
// gain is convex in (G, H) - each child score is a
// supremum of functions affine in (G, H) - so its maximum over the zonotope cut
// by the Hessian constraint is attained at a vertex of the cut polygon: a chain vertex inside
// the band m <= H <= H(T) - m or a crossing of a chain edge with H = m or H = H(T) - m.  Crossings
// are points of the convex hull rather than realizable subsets, so unlike
// SupportBound this is an upper bound, not the constrained subset optimum.
//
// Its value lies below the support bound and is minus infinity
// when no subset meets the Hessian constraint: a node in which no descendant can produce an
// admissible split is then pruned at once instead of traversed in full.
template <class Objective>
class HessianWeightBound final : public RatioOrderScan<Objective> {
  using Base = RatioOrderScan<Objective>;

 public:
  HessianWeightBound(const Objective& objective, const SampleStats& stats,
                   double min_child_hessian)
      : Base(objective, stats),
        low_(min_child_hessian),
        high_(stats.total().hessian - min_child_hessian) {}

  using SubsetBound::upper_bound;
  double upper_bound(const SupportSet& support, double stop) const override {
    const StatSum& total = this->stats_.total();
    const StatSum whole = this->support_sum(support);
    double best = -std::numeric_limits<double>::infinity();
    // Chain vertices are realizable subsets and keep their sample count, so a
    // vertex of zero-Hessian samples is still a nonempty child.  Crossings lie
    // strictly inside (0, H(T)) in Hessian, which already makes both children
    // nonempty.
    const auto offer = [&](const StatSum& point) {
      if (point.hessian < low_ || point.hessian > high_) return;
      if (this->objective_.feasible(point, total))
        best = std::max(best, this->gain(point, total));
    };
    // The far end of one chain edge, and the edge's crossings with the Hessian limits.
    const auto edge = [&](const StatSum& from, const StatSum& to) {
      offer(to);
      for (const double level : {low_, high_}) {
        if ((from.hessian - level) * (to.hessian - level) >= 0) continue;
        const double t = (level - from.hessian) / (to.hessian - from.hessian);
        StatSum crossing;
        crossing.gradient = from.gradient + t * (to.gradient - from.gradient);
        crossing.hessian = level;
        offer(crossing);
      }
    };
    StatSum prefix;
    this->walk_(support, [&](double gradient, double hessian) {
      StatSum next = prefix;
      next.add(gradient, hessian);
      edge(prefix, next);
      edge(complement(whole, prefix), complement(whole, next));
      prefix = next;
      return !(best > stop);
    });
    return best;
  }

 private:
  const double low_;
  const double high_;
};

// Tightens a bound with the child size limits of BoundSpec, in the two cases
// where the size-constrained subset optimum is as cheap as the scan itself.
//
// Every admissible right child A' of a descendant split lies in the support A
// and has lo <= |A'| <= n - lo, where lo is the minimum child size and n the
// node size.
//
// * |A| = lo: the only admissible A' is A itself, so the bound is gain(A).
// * Constant Hessian c over the node (squared losses; logistic loss while all
//   margins agree): the Hessian of A' is c |A'|, so --min-child-hessian becomes
//   a size limit as well.  For a fixed size k the gain is convex in G(A'), so
//   among the k-subsets it peaks at the k smallest or the k largest gradients,
//   which are the ratio-order prefix and suffix of size k (for c = 0 too, as
//   equal ratios are ordered by gradient).  With c = 0 no child carries a
//   positive --min-child-hessian, so no split is admissible.  Scanning only the
//   admissible sizes gives the exact constrained optimum.
//
// Otherwise the wrapped bound is used unchanged.  Minus infinity again states
// that no descendant split is admissible.
template <class Objective>
class SizeLimitedBound final : public RatioOrderScan<Objective> {
  using Base = RatioOrderScan<Objective>;

 public:
  SizeLimitedBound(const Objective& objective, const SampleStats& stats,
                   const BoundSpec& spec, std::unique_ptr<SubsetBound> inner)
      : Base(objective, stats),
        inner_(std::move(inner)),
        min_child_hessian_(spec.min_child_hessian) {
    const std::size_t n = stats.total().samples;
    lo_ = std::max<std::size_t>(spec.min_child_size, 1);
    hi_ = n > spec.min_child_size ? n - spec.min_child_size : 0;
    const auto& ids = stats.active_ids();
    constant_ = !ids.empty();
    for (unsigned id : ids)
      if (stats.hessian(id) != stats.hessian(ids.front())) constant_ = false;
    // Without any limit the wrapped bound is already the subset optimum, and
    // it alone accounts for the degenerate split no_split_gain() stands for.
    limited_ = constant_ || lo_ > 1 ||
               min_child_hessian_ > 0;
    if (!constant_) return;
    // Children of fewer than `need` samples carry less than the minimum
    // Hessian; the margin keeps rounding of the sums on the permissive side.
    std::size_t need = 0;
    if (min_child_hessian_ > 0)
      need = stats.hessian(ids.front()) > 0
                 ? static_cast<std::size_t>(std::ceil(
                       min_child_hessian_ / stats.hessian(ids.front()) * (1 - 1e-9)))
                 : n + 1;
    constant_lo_ = std::max(lo_, need);
    const std::size_t rest = std::max(spec.min_child_size, need);
    constant_hi_ = n > rest ? n - rest : 0;
  }

  using SubsetBound::upper_bound;
  double upper_bound(const SupportSet& support, double stop) const override {
    if (!limited_) return inner_->upper_bound(support, stop);
    if (constant_) return constant_scan(support, stop);
    if (support.size() == lo_) return whole_support(support);
    return inner_->upper_bound(support, stop);
  }

 private:
  double whole_support(const SupportSet& support) const {
    constexpr double none = -std::numeric_limits<double>::infinity();
    if (support.size() > hi_) return none;
    const StatSum& total = this->stats_.total();
    const StatSum whole = this->support_sum(support);
    // The split itself sums A in another order: reject only clear violations.
    const double margin = 1e-9 * total.hessian;
    if (whole.hessian + margin < min_child_hessian_ ||
        total.hessian - whole.hessian + margin < min_child_hessian_)
      return none;
    if (!this->objective_.feasible(whole, total)) return none;
    return this->gain(whole, total);
  }

  double constant_scan(const SupportSet& support, double stop) const {
    const StatSum& total = this->stats_.total();
    const StatSum whole = this->support_sum(support);
    const std::size_t size = support.size();
    double best = -std::numeric_limits<double>::infinity();
    const auto admissible = [&](std::size_t k) {
      return k >= constant_lo_ && k <= constant_hi_;
    };
    StatSum prefix;
    std::size_t k = 0;
    this->walk_(support, [&](double gradient, double hessian) {
      prefix.add(gradient, hessian);
      ++k;
      if (admissible(k) && this->objective_.feasible(prefix, total))
        best = std::max(best, this->gain(prefix, total));
      if (admissible(size - k)) {
        const StatSum suffix = complement(whole, prefix);
        if (this->objective_.feasible(suffix, total))
          best = std::max(best, this->gain(suffix, total));
      }
      return !(best > stop);
    });
    return best;
  }

  std::unique_ptr<SubsetBound> inner_;
  double min_child_hessian_;
  std::size_t lo_ = 1, hi_ = 0;
  bool constant_ = false, limited_ = false;
  std::size_t constant_lo_ = 1, constant_hi_ = 0;
};

// Builds the bound `spec` asks for over the policy's own objective, tightened
// by the child size limits where SizeLimitedBound can do so exactly.
template <class Objective>
std::unique_ptr<SubsetBound> make_subset_bound(const Objective& objective,
                                               const SampleStats& stats,
                                               const BoundSpec& spec) {
  std::unique_ptr<SubsetBound> bound;
  if (spec.kind == BoundSpec::Kind::kHessianWeight)
    bound = std::make_unique<HessianWeightBound<Objective>>(
        objective, stats, spec.min_child_hessian);
  else
    bound = std::make_unique<SupportBound<Objective>>(objective, stats);
  return std::make_unique<SizeLimitedBound<Objective>>(objective, stats, spec,
                                                       std::move(bound));
}

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_SUBSET_BOUND_H_
