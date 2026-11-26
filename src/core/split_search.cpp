#include "subgraphboost/split_search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace subgraphboost {
namespace {
double clock_s(bool enabled) {
  if (!enabled) return 0;
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

BoundSpec bound_spec(const SearchConfig& config) {
  BoundSpec spec;
  spec.kind = config.bound;
  spec.min_child_hessian = config.min_child_hessian;
  spec.min_child_size = config.min_child_size;
  return spec;
}
}  // namespace

SplitSearch::SplitSearch(const SearchConfig& config, const SampleStats& stats,
                         const SplitObjective& objective)
    : config_(config),
      stats_(stats),
      objective_(objective),
      bound_((config.pruning || config.bound_tightness)
                 ? objective.make_bound(stats, bound_spec(config))
                 : nullptr),
      support_(stats.corpus_size()),
      counts_(stats.corpus_size(), 0) {}

bool SplitSearch::node_hopeless() {
  if (!bound_ || !(config_.pruning || config_.bound_tightness)) return false;
  // Every pattern support is a subset of the node, so the bound over the node
  // dominates the bound of every pattern the traversal could reach.
  support_.clear();
  for (unsigned id : stats_.active_ids())
    support_.insert(id, stats_.gradient(id), stats_.hessian(id));
  bound_value_ = upper_bound(best_.gain);
  // An exhaustive search traverses the node anyway and only records whether a
  // pruned search would have skipped it.
  node_hopeless_ = bound_value_ == -std::numeric_limits<double>::infinity() ||
                   bound_value_ + tolerance(bound_value_, best_.gain) <= best_.gain;
  return config_.bound_tightness ? false : node_hopeless_;
}

double SplitSearch::tolerance(double lhs, double rhs) {
  return 1e-12 * (1.0 + std::max(std::fabs(lhs), std::fabs(rhs)));
}


bool SplitSearch::prunable() const {
  if (!config_.pruning) return false;
  if (bound_value_ == -std::numeric_limits<double>::infinity()) return true;
  const double target = best_.gain;
  return bound_value_ + tolerance(bound_value_, target) <= target;
}

Traversal SplitSearch::accept(const PatternOccurrence& pattern) {
  ++counters_.visited_patterns;

  support_.clear();
  if (const std::uint64_t* bits = pattern.support_bits()) {
    // Intersect the pattern's support bitset with the node's active samples a
    // word at a time; the set bits come out in ascending id order.
    const std::vector<std::uint64_t>& active = stats_.active_bits();
    for (std::size_t word = 0; word < active.size(); ++word) {
      std::uint64_t members = bits[word] & active[word];
      while (members) {
        const unsigned int id = static_cast<unsigned int>(
            word * 64 + static_cast<unsigned>(__builtin_ctzll(members)));
        members &= members - 1;
        support_.insert(id, stats_.gradient(id), stats_.hessian(id));
      }
    }
  } else {
    for (int graph_id : pattern.support()) {
      if (graph_id < 0 ||
          static_cast<std::size_t>(graph_id) >= stats_.corpus_size())
        continue;
      const unsigned int id = static_cast<unsigned int>(graph_id);
      if (stats_.active(id))
        support_.insert(id, stats_.gradient(id), stats_.hessian(id));
    }
  }
  if (support_.size() < config_.min_child_size) {
    ++counters_.pruned_support;
    return Traversal::kPrune;
  }

  if (config_.bound_tightness) return record_tightness(pattern);
  if (config_.pruning && support_infeasible()) {
    ++counters_.pruned_support;
    return Traversal::kPrune;
  }
  if (!bound_) {
    const double started = clock_s(config_.timing);
    evaluate(pattern);
    counters_.evaluate_seconds += clock_s(config_.timing) - started;
    return Traversal::kExpand;
  }
  const double bound_started = clock_s(config_.timing);
  // A bound above the target already decides that the subtree stays; see
  // upper_bound(stop).
  const double stop = best_.gain;
  bound_value_ = upper_bound(stop);
  const bool maybe_partial = bound_value_ > stop;
  counters_.bound_seconds += clock_s(config_.timing) - bound_started;
  ++counters_.bound_checks;
  // Cheap test first: if no descendant can beat the best split, the counts of
  // this pattern never have to be materialized.
  if (prunable()) {
    ++counters_.pruned_bound;
    return Traversal::kPrune;
  }

  const double evaluate_started = clock_s(config_.timing);
  evaluate(pattern);
  counters_.evaluate_seconds += clock_s(config_.timing) - evaluate_started;

  // The best split may have just improved, which can make the same bound
  // decisive.  An early-ended scan proved only that the bound exceeds the old
  // target, so if that no longer settles the test, finish the scan.
  if (maybe_partial && !(bound_value_ > best_.gain)) {
    const double started = clock_s(config_.timing);
    bound_value_ = upper_bound(best_.gain);
    counters_.bound_seconds += clock_s(config_.timing) - started;
  }
  if (prunable()) {
    ++counters_.pruned_bound;
    return Traversal::kPrune;
  }
  return Traversal::kExpand;
}

bool SplitSearch::support_infeasible() const {
  if (!(config_.min_child_hessian > 0)) return false;
  // Accumulated in ascending id order, as the sum recorded by the support.
  double hessian = 0;
  if (support_.has_sum())
    hessian = support_.sum().hessian;
  else
    for (unsigned int id : support_.ids()) hessian += stats_.hessian(id);
  // A sweep sums a subset of these Hessians in another order; the relative
  // margin keeps that rounding from turning a feasible split into a prune.
  return hessian * (1 + 1e-9) < config_.min_child_hessian;
}

bool SplitSearch::complement_exhausted(const StatSum& selected) const {
  const StatSum other = complement(stats_.total(), selected);
  return other.hessian < config_.min_child_hessian ||
         other.samples < config_.min_child_size;
}

double SplitSearch::upper_bound(double stop) {
  return bound_->upper_bound(support_, stop);
}

Traversal SplitSearch::record_tightness(const PatternOccurrence& pattern) {
  bound_value_ = bound_->upper_bound(support_);
  ++counters_.bound_checks;
  pattern_best_gain_ = -std::numeric_limits<double>::infinity();
  evaluate(pattern);

  TightnessRecord record;
  record.pattern_edges = pattern.edge_count();
  record.support = support_.size();
  record.bound = bound_value_;
  record.own_best = pattern_best_gain_;
  push_tightness(record);
  return Traversal::kExpand;
}

// The copy is recorded in its own place in the traversal, so that the
// extensions found below it get it as their parent, and the replay in
// experiments/bound_gap can repeat the decision of whichever copy the pruned
// search reaches first.
void SplitSearch::repeat(std::size_t first) {
  if (!config_.bound_tightness) return;
  TightnessRecord record = tightness_records_[first];
  record.parent = static_cast<std::size_t>(-1);
  record.first = first;
  push_tightness(record);
}

void SplitSearch::push_tightness(TightnessRecord record) {
  while (!tightness_ancestors_.empty() &&
         tightness_records_[tightness_ancestors_.back()].pattern_edges >=
             record.pattern_edges)
    tightness_ancestors_.pop_back();
  if (!tightness_ancestors_.empty())
    record.parent = tightness_ancestors_.back();
  tightness_records_.push_back(record);
  tightness_ancestors_.push_back(tightness_records_.size() - 1);
}

void SplitSearch::evaluate(const PatternOccurrence& pattern) {
  ++counters_.materialized;
  best_pending_ = false;

  // Presence has only one useful threshold.  The active support was already
  // assembled in accept(), so accumulate it directly and materialize the dense
  // corpus-wide vector only if this pattern actually becomes the best split.
  if (config_.feature == FeatureMode::kPresence) {
    StatSum selected;
    for (unsigned int id : support_.ids())
      selected.add(stats_.gradient(id), stats_.hessian(id));
    consider(pattern, 0, selected);
    if (best_pending_) {
      pattern.presence(best_.counts);
      best_.presence = true;
    }
    return;
  }

  evaluate_thresholds(pattern);
  // counts_ is still this pattern's vector, unless the sweep read the counts
  // from the source's count order.
  if (best_pending_) {
    if (counts_fill_ == CountsFill::kSupport)
      best_.counts = counts_;
    else
      pattern.image_counts(best_.counts);
    best_.presence = false;
  }
  if (counts_fill_ == CountsFill::kNone) return;
  // Counts are zero outside the support; restore the all-zero scratch vector
  // that image_counts_into_zeroed() expects.
  for (int graph_id : pattern.support())
    if (graph_id >= 0 &&
        static_cast<std::size_t>(graph_id) < counts_.size())
      counts_[static_cast<std::size_t>(graph_id)] = 0;
}

void SplitSearch::evaluate_thresholds(const PatternOccurrence& pattern) {
  const double count_started = clock_s(config_.timing);
  CountOrderView view;
  if (pattern.count_order_view(view)) {
    // The source's count order carries the counts: sweep it directly.  The
    // count memo is not consulted: building and hashing its key costs more
    // than the sweep of the order's active members that a hit would save.
    ++counters_.count_cache_hits;
    counts_fill_ = CountsFill::kNone;
    counters_.count_seconds += clock_s(config_.timing) - count_started;
    switch (view.width) {
      case 1: evaluate_view<std::uint8_t>(pattern, view); return;
      case 2: evaluate_view<std::uint16_t>(pattern, view); return;
      case 4: evaluate_view<std::uint32_t>(pattern, view); return;
      default: evaluate_view<std::uint64_t>(pattern, view); return;
    }
  }
  counts_fill_ = CountsFill::kSupport;
  if (pattern.image_counts_into_zeroed(counts_)) ++counters_.count_cache_hits;
  counters_.count_seconds += clock_s(config_.timing) - count_started;
  if (config_.memo) {
    // Active samples outside the support have count zero, so the support ids
    // with their counts identify the active count vector.
    std::vector<std::uint64_t> key;
    key.reserve(2 * support_.size());
    for (unsigned id : support_.ids()) {
      key.push_back(id);
      key.push_back(counts_[id]);
    }
    // One hash and lookup per pattern; key is moved only if inserted.
    const auto entry = count_memo_.try_emplace(std::move(key));
    if (!entry.second) {
      // The earlier sweep already raised the best gain to at least its best
      // gain, so this pattern can only win that gain's tie, and only at the
      // first threshold reaching it, exactly as a repeated sweep would.
      const SweepOutcome& seen = entry.first->second;
      if (seen.exists) settle(pattern, seen.threshold, seen.gain);
      return;
    }
    sweep_ = SweepOutcome();
    sweep(pattern);
    entry.first->second = sweep_;
    return;
  }
  sweep(pattern);
}

void SplitSearch::sweep(const PatternOccurrence& pattern) {
  // Both enumerators keep the count order of every pattern they have counted.
  const std::vector<int>* order = pattern.count_order();
  if (!order) throw std::logic_error("counted pattern without a count order");
  // Keep the active members of the count order and their values, without a
  // branch per member.
  threshold_order_.resize(order->size());
  threshold_counts_.resize(order->size());
  std::size_t size = 0;
  for (int graph_id : *order) {
    const unsigned int id = static_cast<unsigned int>(graph_id);
    threshold_order_[size] = id;
    threshold_counts_[size] = counts_[id];
    size += stats_.active(id) ? 1 : 0;
  }
  sweep_compact(pattern, size);
}

// sweep() over a count order that carries its counts.
template <class Width>
void SplitSearch::evaluate_view(const PatternOccurrence& pattern,
                                const CountOrderView& view) {
  threshold_order_.resize(view.size);
  threshold_counts_.resize(view.size);
  std::size_t size = 0;
  for (std::size_t i = 0; i < view.size; ++i) {
    const unsigned int id = static_cast<unsigned int>(view.ids[i]);
    Width count;
    std::memcpy(&count, view.counts + i * sizeof(Width), sizeof(Width));
    threshold_order_[size] = id;
    threshold_counts_[size] = count;
    size += stats_.active(id) ? 1 : 0;
  }
  sweep_compact(pattern, size);
}

// Sweeps the compact order: the next active value is simply the next entry,
// and every visited member is active.
void SplitSearch::sweep_compact(const PatternOccurrence& pattern,
                                std::size_t size) {
  StatSum selected;
  for (std::size_t i = 0; i < size;) {
    const std::uint64_t value = threshold_counts_[i];
    std::size_t block_end = i;
    while (block_end < size && threshold_counts_[block_end] == value) {
      const unsigned int id = threshold_order_[block_end];
      selected.add(stats_.gradient(id), stats_.hessian(id));
      ++block_end;
    }
    const std::uint64_t threshold =
        block_end == size ? 0U : threshold_counts_[block_end];
    consider(pattern, threshold, selected);
    i = block_end;
    if (complement_exhausted(selected)) break;
  }
}

void SplitSearch::consider(const PatternOccurrence& pattern,
                           std::uint64_t threshold, const StatSum& selected) {
  const StatSum& total = stats_.total();
  const StatSum other = complement(total, selected);
  if (!objective_.feasible(selected, total)) return;
  if (selected.hessian < config_.min_child_hessian ||
      other.hessian < config_.min_child_hessian)
    return;
  if (selected.samples < config_.min_child_size ||
      other.samples < config_.min_child_size)
    return;

  ++counters_.valid_splits;
  const double gain = objective_.gain(selected, total);
  if (!sweep_.exists || gain > sweep_.gain) {
    sweep_.exists = true;
    sweep_.gain = gain;
    sweep_.threshold = threshold;
  }
  settle(pattern, threshold, gain);
}

void SplitSearch::settle(const PatternOccurrence& pattern,
                         std::uint64_t threshold, double gain) {
  if (config_.bound_tightness && gain > pattern_best_gain_)
    pattern_best_gain_ = gain;
  // A larger gain replaces the best split, and so does an equal gain whose
  // pattern precedes the best one in the canonical gSpan order: among equally
  // good splits the result does not depend on the enumerator or on timing.
  if (!(gain > best_.gain) &&
      !(best_.exists && gain == best_.gain && pattern.precedes(best_.pattern)))
    return;

  best_.exists = true;
  best_.gain = gain;
  best_.threshold = threshold;
  best_.pattern = pattern.label();
  best_pending_ = true;
}

BoundTightnessReport SplitSearch::finish_bound_tightness() const {
  BoundTightnessReport report;
  report.enabled = config_.bound_tightness;
  if (!report.enabled) return report;
  report.node_hopeless = node_hopeless_;

  constexpr std::size_t none = static_cast<std::size_t>(-1);
  const std::size_t count = tightness_records_.size();
  std::vector<double> inclusive(count);
  std::vector<double> proper(count, -std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < count; ++i)
    inclusive[i] = tightness_records_[i].own_best;
  // A repeated copy follows its first record, so its extensions are folded
  // into the first record before that one is folded into its own parent.
  for (std::size_t i = count; i > 0; --i) {
    const std::size_t child = i - 1;
    const TightnessRecord& record = tightness_records_[child];
    if (record.first != none) {
      proper[record.first] = std::max(proper[record.first], proper[child]);
      inclusive[record.first] = std::max(inclusive[record.first], inclusive[child]);
    }
    if (record.parent == none) continue;
    proper[record.parent] = std::max(proper[record.parent], inclusive[child]);
    inclusive[record.parent] = std::max(inclusive[record.parent], inclusive[child]);
  }

  // Per-pattern dump for offline analysis (traversal order):
  // u32 pattern edges, u32 support, f64 bound, own_best, inclusive, proper,
  // u64 index of the pattern's first record (its own index unless repeated).
  if (!config_.bound_tightness_dump.empty()) {
    const char* dump_path = config_.bound_tightness_dump.c_str();
    std::FILE* out = std::fopen(dump_path, "wb");
    if (out == nullptr)
      throw std::runtime_error(std::string("cannot open ") + dump_path);
    for (std::size_t i = 0; i < count; ++i) {
      const TightnessRecord& record = tightness_records_[i];
      const std::uint32_t head[2] = {static_cast<std::uint32_t>(record.pattern_edges),
                                     static_cast<std::uint32_t>(record.support)};
      const double values[4] = {record.bound, record.own_best, inclusive[i],
                                proper[i]};
      const std::uint64_t first = record.first != none ? record.first : i;
      if (std::fwrite(head, sizeof head, 1, out) != 1 ||
          std::fwrite(values, sizeof values, 1, out) != 1 ||
          std::fwrite(&first, sizeof first, 1, out) != 1) {
        std::fclose(out);
        throw std::runtime_error(std::string("cannot write ") + dump_path);
      }
    }
    if (std::fclose(out) != 0)
      throw std::runtime_error(std::string("cannot write ") + dump_path);
  }

  const auto above = [](double bound, double attainable) {
    if (!std::isfinite(attainable)) return false;
    const double scale = 1.0 + std::max(std::fabs(bound), std::fabs(attainable));
    return bound - attainable < -1e-12 * scale;
  };
  for (std::size_t i = 0; i < count; ++i) {
    if (tightness_records_[i].first != none) continue;
    ++report.tightness_patterns;
    report.inclusive_above_bound += above(tightness_records_[i].bound, inclusive[i]);
    report.proper_above_bound += above(tightness_records_[i].bound, proper[i]);
  }
  return report;
}

}  // namespace subgraphboost
