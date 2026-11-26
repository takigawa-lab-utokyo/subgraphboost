#ifndef SUBGRAPHBOOST_EDGE_IMAGES_H_
#define SUBGRAPHBOOST_EDGE_IMAGES_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gspan.h"

namespace subgraphboost {

// Counts the distinct edge images of one pattern inside one graph.
//
// This is the only place in the program that depends on the edge identifiers
// of the graph reader.  read_graphs() gives the two directed adjacency records
// of a single undirected input edge consecutive ids, so id/2 names the physical edge
// independently of the direction the traversal happened to take.  Each projected
// tracer chain is reduced to its set of physical edges, and equal sets - the
// images produced by an automorphism of the pattern - are counted once.
//
// The input is a labelled finite simple undirected graph. An image that
// reuses one physical edge twice, or whose chain is shorter than the pattern,
// would break that convention and is reported as an error.
class EdgeImageCounter {
 public:
  // Reusable scratch state; one counter serves the whole traversal.
  std::uint64_t count(const Tracers& tracers, std::size_t pattern_edges);

 private:
  // Every image has exactly `pattern_edges` sorted edge ids.  Keeping the keys
  // in one flat allocation avoids one tree node and one vector allocation per
  // projected tracer; `order_` is sorted by the corresponding fixed-size key.
  std::vector<int> flat_edge_ids_;
  std::vector<std::size_t> order_;
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_EDGE_IMAGES_H_
