#ifndef SUBGRAPHBOOST_SPLIT_SEARCH_H_
#define SUBGRAPHBOOST_SPLIT_SEARCH_H_

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "subgraphboost/feature_map.h"
#include "subgraphboost/pattern_source.h"
#include "subgraphboost/sample_stats.h"
#include "subgraphboost/split_objective.h"
#include "subgraphboost/stat_sum.h"
#include "subgraphboost/subset_bound.h"

namespace subgraphboost {

// Search constraints that are independent of the objective policy.
struct SearchConfig {
  // Minimum child size l: both children hold at least this many examples, so
  // a pattern contained in fewer examples is pruned with its extensions.
  unsigned int min_child_size = 1;
  double min_child_hessian = 0.0;  // minimum child Hessian m
  FeatureMode feature = FeatureMode::kCount;
  bool pruning = true;  // use the antimonotone bound
  // Exhaustive search recording the bound and the attainable gain of every
  // pattern, one record per pattern written to bound_tightness_dump.
  bool bound_tightness = false;
  std::string bound_tightness_dump;
  bool timing = false;
  bool memo = false;  // reuse the sweep of an earlier, equal count vector
  // Relaxation the pruning bound maximizes over; see BoundSpec.
  BoundSpec::Kind bound = BoundSpec::Kind::kSupport;
};

// Traversal statistics, reported for reproducibility.
struct SearchCounters {
  unsigned long visited_patterns = 0;
  unsigned long pruned_support = 0;
  unsigned long pruned_bound = 0;
  unsigned long materialized = 0;
  unsigned long count_cache_hits = 0;
  unsigned long valid_splits = 0;
  unsigned long bound_checks = 0;
  double bound_seconds = 0, count_seconds = 0, evaluate_seconds = 0;
};

// The best (pattern, threshold) pair found.  `counts` spans the whole corpus so
// that the caller can route every graph - including held-out ones - without a
// second subgraph matcher.
struct SplitCandidate {
  bool exists = false;
  double gain = 0.0;
  std::uint64_t threshold = 0;
  std::string pattern;
  std::vector<std::uint64_t> counts;
  // counts holds presence bits (binary mode) rather than occurrence counts.
  bool presence = false;
};

// Summary of an exhaustive --bound-tightness search.  The attainable gain of a
// pattern is the best feasible split gain over the pattern and its
// extensions (inclusive) or over its proper extensions only; a valid bound is
// never below either.
struct BoundTightnessReport {
  bool enabled = false;
  // Whether the bound over the whole node rules out every split, so that a
  // pruned search skips the traversal (SplitSearch::node_hopeless).
  bool node_hopeless = false;
  std::size_t tightness_patterns = 0;
  std::size_t inclusive_above_bound = 0;
  std::size_t proper_above_bound = 0;
};

// Maximizes the objective over (pattern, threshold) pairs offered by any
// PatternSource.  Knows nothing about command-line strings, JSON, or gSpan.
class SplitSearch final : public PatternConsumer {
 public:
  // `stats` and `objective` are borrowed and must outlive the search.
  SplitSearch(const SearchConfig& config, const SampleStats& stats,
              const SplitObjective& objective);

  Traversal accept(const PatternOccurrence& pattern) override;
  void repeat(std::size_t first) override;
  std::size_t trace_size() const override { return tightness_records_.size(); }
  // Whether the bound over the whole node already rules out every split that
  // could replace the initial best split, so the traversal can be skipped.
  // An exhaustive --bound-tightness search is never skipped; its report
  // records the decision.
  bool node_hopeless();

  const SplitCandidate& best() const { return best_; }
  const SearchCounters& counters() const { return counters_; }
  // After an exhaustive --bound-tightness search: the summary, and the
  // per-pattern dump if one was requested.
  BoundTightnessReport finish_bound_tightness() const;

 private:
  // Numerical slack for the pruning comparison.
  static double tolerance(double lhs, double rhs);

  bool prunable() const;
  // The bound over the current support; may end early once above `stop`.
  double upper_bound(double stop = std::numeric_limits<double>::infinity());
  // Hashes a memo key once per lookup instead of comparing it element by
  // element.
  struct KeyHash {
    template <class T>
    std::size_t operator()(const std::vector<T>& key) const {
      std::uint64_t h = 1469598103934665603ULL ^ key.size();
      for (T value : key) {
        h ^= static_cast<std::uint64_t>(value);
        h *= 1099511628211ULL;
      }
      return static_cast<std::size_t>(h ^ (h >> 29));
    }
  };
  // What a threshold sweep over one active count vector produced: its best
  // feasible gain and the first threshold reaching it.  The sweep depends on
  // nothing but that vector, so a later pattern with the same vector reaches
  // exactly these splits and differs only in the tie-break.
  struct SweepOutcome {
    bool exists = false;
    double gain = -std::numeric_limits<double>::infinity();
    std::uint64_t threshold = 0;
  };
  std::unordered_map<std::vector<std::uint64_t>, SweepOutcome, KeyHash>
      count_memo_;
  SweepOutcome sweep_;  // the sweep in progress
  void evaluate(const PatternOccurrence& pattern);
  void evaluate_thresholds(const PatternOccurrence& pattern);
  template <class Width>
  void evaluate_view(const PatternOccurrence& pattern,
                     const CountOrderView& view);
  // Sweeps the first `size` entries of threshold_order_/threshold_counts_.
  void sweep_compact(const PatternOccurrence& pattern, std::size_t size);
  void consider(const PatternOccurrence& pattern, std::uint64_t threshold,
                const StatSum& selected);
  // Offers a feasible split of the given gain as the new best split.
  void settle(const PatternOccurrence& pattern, std::uint64_t threshold,
              double gain);
  // The threshold sweep of evaluate_thresholds() once counts_ is filled.
  void sweep(const PatternOccurrence& pattern);
  // Every split selecting a subset of the current support violates a child
  // constraint, so the pattern and all its descendants can be skipped.
  bool support_infeasible() const;
  // The complement only shrinks as a threshold sweep adds samples, so once it
  // violates a child constraint every later threshold does as well.
  bool complement_exhausted(const StatSum& selected) const;

  Traversal record_tightness(const PatternOccurrence& pattern);

  struct TightnessRecord {
    std::size_t pattern_edges = 0;
    std::size_t parent = static_cast<std::size_t>(-1);
    std::size_t support = 0;
    double bound = 0.0;
    double own_best = -std::numeric_limits<double>::infinity();
    // For a pattern reached again (PatternConsumer::repeat), its first record.
    std::size_t first = static_cast<std::size_t>(-1);
  };
  void push_tightness(TightnessRecord record);

  double pattern_best_gain_ = -std::numeric_limits<double>::infinity();
  std::vector<TightnessRecord> tightness_records_;
  std::vector<std::size_t> tightness_ancestors_;
  const SearchConfig config_;
  const SampleStats& stats_;
  const SplitObjective& objective_;
  const std::unique_ptr<SubsetBound> bound_;

  SupportSet support_;
  std::vector<std::uint64_t> counts_;          // scratch: feature values
  std::vector<unsigned int> threshold_order_;  // scratch: ids by feature value
  std::vector<std::uint64_t> threshold_counts_;  // scratch: their values
  // Which entries of counts_ hold the current pattern's values: none after a
  // sweep over a CountOrderView, the whole support after
  // image_counts_into_zeroed().  All other entries are zero.
  enum class CountsFill { kNone, kSupport };
  CountsFill counts_fill_ = CountsFill::kNone;

  double bound_value_ = 0.0;
  bool node_hopeless_ = false;
  SplitCandidate best_;
  // The best split moved to the pattern being evaluated; its counts and
  // membership are copied once, when that pattern's sweep ends.
  bool best_pending_ = false;
  SearchCounters counters_;
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_SPLIT_SEARCH_H_
