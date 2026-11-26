#ifndef SUBGRAPHBOOST_GRAPH_READER_H_
#define SUBGRAPHBOOST_GRAPH_READER_H_

#include <iosfwd>
#include <vector>

#include "gspan.h"

namespace subgraphboost {

// Reads a gSpan-format corpus for both enumerators, keeping gSpan's graph and
// edge ids; each graph ends at a blank line.  Accepts only labelled simple
// graphs.
std::vector<Graph> read_graphs(std::istream& input);

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_GRAPH_READER_H_
