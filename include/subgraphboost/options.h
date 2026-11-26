#ifndef SUBGRAPHBOOST_OPTIONS_H_
#define SUBGRAPHBOOST_OPTIONS_H_

#include <cstddef>
#include <iosfwd>
#include <stdexcept>
#include <string>

#include "subgraphboost/feature_map.h"
#include "subgraphboost/split_objective.h"
#include "subgraphboost/split_search.h"

namespace subgraphboost {

// The parsed command line.  Parsing performs only syntactic and range checks;
// combinations that depend on the objective are validated by make_objective().
struct Options {
  unsigned int min_child_size = 1;
  unsigned int max_pattern_edges = 0;  // required
  double min_child_hessian = 0.0;
  FeatureMode feature = FeatureMode::kCount;
  ObjectiveSpec objective;
  bool pruning = true;
  std::string backend = "gaston";
  bool timing = false;
  bool bound_tightness = false;
  std::string bound_tightness_dump;
  BoundSpec::Kind bound = BoundSpec::Kind::kSupport;
  // Memory budget of the patterns retained across the searches of one session.
  std::size_t count_cache_bytes = 256U * 1024U * 1024U;
  std::string graph_file;
  std::string stats_file;

  SearchConfig search_config() const;
};

// Thrown by parse_command_line for --help.
struct HelpRequested : std::runtime_error {
  HelpRequested() : std::runtime_error("help requested") {}
};

// Throws std::runtime_error on any malformed or out-of-range argument.
// The command line takes a graph file and a stats file; the C library
// (with_stats_file = false) takes only the graph file.
Options parse_command_line(int argc, char** argv, bool with_stats_file = true);

void print_usage(std::ostream& out, const char* program);

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_OPTIONS_H_
