#include "subgraphboost/session.h"

#include <chrono>
#include <sstream>
#include <stdexcept>

#include "subgraphboost/gspan_enumerator.h"
#include "subgraphboost/report.h"
#ifdef SUBGRAPHBOOST_WITH_GASTON
#include "subgraphboost/gaston_enumerator.h"
#endif

namespace subgraphboost {

namespace {

class LimitedConsumer final : public PatternConsumer {
 public:
  LimitedConsumer(PatternConsumer& target, unsigned limit)
      : target_(target), limit_(limit) {}
  Traversal accept(const PatternOccurrence& pattern) override {
    if (pattern.edge_count() > limit_) return Traversal::kPrune;
    const auto result = target_.accept(pattern);
    return pattern.edge_count() == limit_ ? Traversal::kPrune : result;
  }
  void repeat(std::size_t first) override { target_.repeat(first); }
  std::size_t trace_size() const override { return target_.trace_size(); }

 private:
  PatternConsumer& target_;
  unsigned limit_;
};

double wall_now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

std::string run_query(const Options& options, const SplitObjective& objective,
                      PatternSource& enumerator, const SampleStats& stats,
                      double stats_seconds) {
  const auto now = wall_now;
  const double query_started = now() - stats_seconds;
  const SearchConfig config = options.search_config();
  const double prepare_started = now();
  const unsigned long drops_before = enumerator.cache_drops();
  enumerator.prepare(stats);
  const double prepared = now();
  SplitSearch search(config, stats, objective);
  const double enumerate_started = now();
  if (!search.node_hopeless()) {
    LimitedConsumer limited(search, options.max_pattern_edges);
    enumerator.enumerate(limited);
  }
  const double enumerated = now();
  std::ostringstream output;
  SearchReport report =
      make_report(options, objective, stats, search, enumerator.corpus_size());
  report.cache_drops = enumerator.cache_drops() - drops_before;
  report.search_wall_seconds = enumerated - prepare_started;
  report.prepare_seconds = prepared - prepare_started;
  report.enumerate_seconds = enumerated - enumerate_started -
                             search.counters().bound_seconds -
                             search.counters().evaluate_seconds;
  report.query_seconds = now() - query_started;
  write_json(output, report);
  return output.str();
}

std::unique_ptr<PatternSource> make_source(const Options& options,
                                           std::istream& graph_input) {
  std::unique_ptr<PatternSource> source;
  if (options.backend == "gaston") {
#ifdef SUBGRAPHBOOST_WITH_GASTON
    auto ga = std::make_unique<GastonEnumerator>(
        graph_input, options.max_pattern_edges);
    ga->configure(options.count_cache_bytes);
    source = std::move(ga);
#else
    throw std::runtime_error("GASTON backend not built; rebuild with WITH_GASTON=1");
#endif
  } else {
    auto gs = std::make_unique<GspanEnumerator>(
        graph_input, options.max_pattern_edges);
    gs->configure(options.count_cache_bytes);
    source = std::move(gs);
  }
  return source;
}

}  // namespace subgraphboost
