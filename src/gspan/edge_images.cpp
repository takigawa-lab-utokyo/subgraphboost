#include "subgraphboost/edge_images.h"

#include <algorithm>
#include <stdexcept>

namespace subgraphboost {

std::uint64_t EdgeImageCounter::count(const Tracers& tracers, std::size_t pattern_edges) {
  flat_edge_ids_.clear();
  order_.clear();
  flat_edge_ids_.reserve(tracers.size() * pattern_edges);
  order_.reserve(tracers.size());
  for (Tracers::const_iterator tracer = tracers.begin(); tracer != tracers.end(); ++tracer) {
    const std::size_t offset = flat_edge_ids_.size();
    for (const EdgeTracer* cursor = &*tracer; cursor != 0; cursor = cursor->predec)
      flat_edge_ids_.push_back(cursor->vpair.id / 2);
    if (flat_edge_ids_.size() - offset != pattern_edges)
      throw std::runtime_error("projected tracer length differs from pattern size");
    std::vector<int>::iterator begin = flat_edge_ids_.begin() + offset;
    std::vector<int>::iterator end = flat_edge_ids_.end();
    std::sort(begin, end);
    if (std::adjacent_find(begin, end) != end)
      throw std::runtime_error("projected image reuses an undirected edge");
    order_.push_back(offset);
  }

  const std::vector<int>& keys = flat_edge_ids_;
  std::sort(order_.begin(), order_.end(), [&keys, pattern_edges](std::size_t lhs,
                                                                std::size_t rhs) {
    return std::lexicographical_compare(keys.begin() + lhs, keys.begin() + lhs + pattern_edges,
                                        keys.begin() + rhs, keys.begin() + rhs + pattern_edges);
  });
  std::uint64_t distinct = 0;
  std::size_t previous = 0;
  for (std::size_t offset : order_) {
    if (distinct == 0 || !std::equal(keys.begin() + previous,
                                     keys.begin() + previous + pattern_edges,
                                     keys.begin() + offset)) {
      ++distinct;
      previous = offset;
    }
  }
  return distinct;
}

}  // namespace subgraphboost
