#ifndef SUBGRAPHBOOST_SAMPLE_STATS_H_
#define SUBGRAPHBOOST_SAMPLE_STATS_H_

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

#include "subgraphboost/stat_sum.h"

namespace subgraphboost {


// The active samples of one tree node in which the pattern currently visited by
// the enumerator occurs.  `ids()` lists the members in ascending order so every
// accumulation over a support runs in a fixed, deterministic order.  A caller
// that inserts members together with their statistics also records their sum,
// accumulated in that same ascending order, so later passes need not repeat it.
class SupportSet {
 public:
  explicit SupportSet(std::size_t corpus_size) { ids_.reserve(corpus_size); }

  void clear() {
    ids_.clear();
    sum_ = StatSum();
    has_sum_ = true;
  }
  // Ids must be inserted in ascending order.  Inserting without statistics
  // leaves the sum unknown until the next clear().
  void insert(unsigned id) {
    ids_.push_back(id);
    has_sum_ = false;
  }
  void insert(unsigned id, double gradient, double hessian) {
    ids_.push_back(id);
    sum_.add(gradient, hessian);
  }
  const std::vector<unsigned>& ids() const { return ids_; }
  std::size_t size() const { return ids_.size(); }
  bool has_sum() const { return has_sum_; }
  const StatSum& sum() const { return sum_; }

 private:
  std::vector<unsigned> ids_;
  StatSum sum_;
  bool has_sum_ = true;
};

// Per-graph gradients and Hessians for one tree node.
//
// A graph of the corpus is *active* exactly when the stats file lists it; the
// outer boosting driver uses that to restrict a node to its own samples while
// the enumerator still traverses the whole corpus.
class SampleStats {
 public:
  // Reads `graph_id gradient hessian` rows.
  static SampleStats load(std::istream& input, std::size_t corpus_size);
  // The same rows given as arrays, as the native API receives them.
  static SampleStats from_arrays(std::size_t rows, const unsigned int* ids,
                                 const double* gradients,
                                 const double* hessians,
                                 std::size_t corpus_size);

  std::size_t corpus_size() const { return active_.size(); }
  bool active(unsigned id) const { return active_[id]; }
  double gradient(unsigned id) const { return gradient_[id]; }
  double hessian(unsigned id) const { return hessian_[id]; }

  // Activity as a bitset of ceil(corpus/64) words.
  const std::vector<std::uint64_t>& active_bits() const { return active_bits_; }
  // Ascending ids of the samples that reach this node.
  const std::vector<unsigned>& active_ids() const { return active_ids_; }
  // Active ids sorted by increasing gradient/Hessian ratio, ties broken by
  // gradient and then by id.
  // This is the order along which the pruning bound scans; see subset_bound.h.
  const std::vector<unsigned>& ratio_order() const { return ratio_order_; }
  const StatSum& total() const { return total_; }
  unsigned int ratio_rank(unsigned int id) const { return ratio_rank_[id]; }
  // Gradient and Hessian of the sample at each ratio rank, so a scan along the
  // ratio order reads both arrays sequentially instead of through the ids.
  const std::vector<double>& gradient_by_rank() const { return gradient_by_rank_; }
  const std::vector<double>& hessian_by_rank() const { return hessian_by_rank_; }

 private:
  explicit SampleStats(std::size_t corpus_size);
  void add_sample(unsigned int id, double gradient, double hessian);
  // Derives the active ids, totals and ratio order from the loaded rows.
  void finish();

  std::vector<char> active_;
  std::vector<std::uint64_t> active_bits_;
  std::vector<double> gradient_;
  std::vector<double> hessian_;
  std::vector<unsigned> active_ids_;
  std::vector<unsigned> ratio_order_;
  std::vector<unsigned int> ratio_rank_;
  std::vector<double> gradient_by_rank_;
  std::vector<double> hessian_by_rank_;
  StatSum total_;
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_SAMPLE_STATS_H_
