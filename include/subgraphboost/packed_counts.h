#ifndef SUBGRAPHBOOST_PACKED_COUNTS_H_
#define SUBGRAPHBOOST_PACKED_COUNTS_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace subgraphboost {

// The counts of one pattern in a given graph order, each stored in the
// smallest of 1, 2, 4 or 8 bytes that holds the largest of them exactly.
// Image counts are mostly small, so a retained pattern then keeps one or
// two bytes per support graph instead of eight.
class PackedCounts {
 public:
  // counts[k] = full[ids[k]].
  void assign(const std::vector<int>& ids, const std::vector<std::uint64_t>& full) {
    std::uint64_t largest = 0;
    for (int id : ids) largest = full[id] > largest ? full[id] : largest;
    width_ = largest <= 0xffU ? 1 : largest <= 0xffffU ? 2
           : largest <= 0xffffffffULL ? 4 : 8;
    size_ = ids.size();
    bytes_.assign(size_ * width_, 0);
    switch (width_) {
      case 1: store<std::uint8_t>(ids, full); break;
      case 2: store<std::uint16_t>(ids, full); break;
      case 4: store<std::uint32_t>(ids, full); break;
      default: store<std::uint64_t>(ids, full); break;
    }
  }
  // The entries of `source`, aligned with `source_ids`, whose id is marked in
  // `keep`, in the same order and at the same width; their ids go to `ids`.
  void assign_kept(const PackedCounts& source, const std::vector<int>& source_ids,
                   const std::vector<char>& keep, std::vector<int>& ids) {
    width_ = source.width_;
    ids.clear();
    bytes_.clear();
    for (std::size_t k = 0; k < source.size_; ++k) {
      if (!keep[source_ids[k]]) continue;
      ids.push_back(source_ids[k]);
      bytes_.insert(bytes_.end(), source.bytes_.begin() + k * width_,
                    source.bytes_.begin() + (k + 1) * width_);
    }
    size_ = ids.size();
  }
  bool empty() const { return size_ == 0; }
  std::size_t size() const { return size_; }
  unsigned char width() const { return width_; }
  const unsigned char* data() const { return bytes_.data(); }
  std::size_t capacity_bytes() const { return bytes_.capacity(); }
  // out[ids[k]] = counts[k] for the ids the counts were assigned with.
  void scatter(const std::vector<int>& ids, std::vector<std::uint64_t>& out) const {
    switch (width_) {
      case 1: load<std::uint8_t>(ids, out); break;
      case 2: load<std::uint16_t>(ids, out); break;
      case 4: load<std::uint32_t>(ids, out); break;
      default: load<std::uint64_t>(ids, out); break;
    }
  }

 private:
  template <class Width>
  void store(const std::vector<int>& ids, const std::vector<std::uint64_t>& full) {
    for (std::size_t k = 0; k < size_; ++k) {
      const Width value = static_cast<Width>(full[ids[k]]);
      std::memcpy(&bytes_[k * sizeof(Width)], &value, sizeof(Width));
    }
  }
  template <class Width>
  void load(const std::vector<int>& ids, std::vector<std::uint64_t>& out) const {
    for (std::size_t k = 0; k < size_; ++k) {
      Width value;
      std::memcpy(&value, &bytes_[k * sizeof(Width)], sizeof(Width));
      out[ids[k]] = value;
    }
  }

  std::vector<unsigned char> bytes_;
  std::size_t size_ = 0;
  unsigned char width_ = 8;
};

// The training set of the fold being boosted: the active graphs of the first
// query that the current set does not cover, normally the fold's root.  Every
// later node of that fold activates a subset of it, so a retained pattern may keep
// its count order restricted to the training graphs and sweep that shorter
// order instead of skipping the validation and test graphs on every query.
// `epoch` changes whenever the set does, which invalidates those orders.
struct TrainingSet {
  std::vector<char> member;
  std::uint32_t epoch = 0;
  // Restricting pays only if it leaves graphs out.
  bool restricts = false;

  template <class Stats>
  void update(const Stats& stats) {
    const auto& active = stats.active_ids();
    bool covered = epoch != 0;
    for (std::size_t i = 0; covered && i < active.size(); ++i)
      covered = member[active[i]] != 0;
    if (covered) return;
    member.assign(stats.corpus_size(), 0);
    for (unsigned id : active) member[id] = 1;
    ++epoch;
    restricts = active.size() < stats.corpus_size();
  }
};

// A retained pattern's count order restricted to a TrainingSet.
struct TrainingOrder {
  std::vector<int> ids;
  PackedCounts counts;
  std::uint32_t epoch = 0;

  // Rebuilds the order if `training` changed since; returns the growth in
  // retained bytes, so the owner can charge it to its budget.
  std::size_t refresh(const TrainingSet& training, const std::vector<int>& order,
                      const PackedCounts& full) {
    if (epoch == training.epoch) return 0;
    const std::size_t before = bytes();
    counts.assign_kept(full, order, training.member, ids);
    epoch = training.epoch;
    const std::size_t after = bytes();
    return after > before ? after - before : 0;
  }
  std::size_t bytes() const {
    return ids.capacity() * sizeof(int) + counts.capacity_bytes();
  }
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_PACKED_COUNTS_H_
