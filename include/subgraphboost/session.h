#ifndef SUBGRAPHBOOST_SESSION_H_
#define SUBGRAPHBOOST_SESSION_H_

#include <iosfwd>
#include <memory>
#include <string>

#include "subgraphboost/options.h"
#include "subgraphboost/pattern_source.h"
#include "subgraphboost/sample_stats.h"

namespace subgraphboost {

std::unique_ptr<PatternSource> make_source(const Options&,
                                           std::istream& graph_input);

// One split search over `stats`; returns the JSON report.  `stats_seconds`, the
// time spent obtaining the statistics, is included in the reported query time.
std::string run_query(const Options&, const SplitObjective&, PatternSource&,
                      const SampleStats& stats, double stats_seconds);

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_SESSION_H_
