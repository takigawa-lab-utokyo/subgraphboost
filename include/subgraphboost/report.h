#ifndef SUBGRAPHBOOST_REPORT_H_
#define SUBGRAPHBOOST_REPORT_H_

#include <cstddef>
#include <iosfwd>
#include <string>

#include "subgraphboost/split_search.h"

namespace subgraphboost {

struct Options;
class SampleStats;
class SplitObjective;

// Output fields resolved to plain values.  Assembling it is the
// only place where run settings and search results meet.
struct SearchReport {
  std::string mode;
  std::string objective;
  bool timing = false;
  double search_wall_seconds = 0;
  double query_seconds = 0, prepare_seconds = 0, enumerate_seconds = 0;
  bool pruning = true;
  // Written only for the non-default bound.
  std::string bound = "support";
  unsigned int min_child_size = 1;
  std::size_t graphs = 0;
  std::size_t active_samples = 0;
  // Drops of the retained patterns during this query (see cache_drops()).
  unsigned long cache_drops = 0;
  BoundTightnessReport bound_tightness;
  SearchCounters counters;
  SplitCandidate best;
};

SearchReport make_report(const Options& options,
                         const SplitObjective& objective,
                         const SampleStats& stats, const SplitSearch& search,
                         std::size_t graph_count);

// Writes the report as a JSON object, with 17 significant digits so that a run
// can be reproduced exactly from its output.
void write_json(std::ostream& out, const SearchReport& report);

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_REPORT_H_
