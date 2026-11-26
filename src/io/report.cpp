#include "subgraphboost/report.h"

#include <iomanip>
#include <ostream>

#include "subgraphboost/json_writer.h"
#include "subgraphboost/options.h"
#include "subgraphboost/sample_stats.h"
#include "subgraphboost/split_objective.h"

namespace subgraphboost {

SearchReport make_report(const Options& options,
                         const SplitObjective& objective,
                         const SampleStats& stats, const SplitSearch& search,
                         std::size_t graph_count) {
  SearchReport report;
  report.mode = feature_name(options.feature);
  report.timing = options.timing;
  report.objective = objective.name();
  report.pruning = options.pruning;
  report.bound =
      options.bound == BoundSpec::Kind::kHessianWeight ? "hessian-weight" : "support";
  report.min_child_size = options.min_child_size;
  report.graphs = graph_count;
  report.active_samples = stats.active_ids().size();
  report.counters = search.counters();
  report.bound_tightness = search.finish_bound_tightness();
  report.best = search.best();
  return report;
}

void write_json(std::ostream& out, const SearchReport& report) {
  const SearchCounters& counters = report.counters;
  const SplitCandidate& best = report.best;
  out << std::setprecision(17);
  out << "{\n";
  if (report.timing) {
    out << "  \"search_wall_seconds\": " << report.search_wall_seconds << ",\n";
    out << "  \"time_query\": " << report.query_seconds << ",\n"
        << "  \"time_prepare\": " << report.prepare_seconds << ",\n"
        << "  \"time_enumeration\": " << report.enumerate_seconds << ",\n";
    out << "  \"time_bound\": " << counters.bound_seconds << ",\n"
        << "  \"time_counts\": " << counters.count_seconds << ",\n"
        << "  \"time_evaluate\": "
        << counters.evaluate_seconds - counters.count_seconds << ",\n";
  }
  out << "  \"mode\": \"" << report.mode << "\",\n";
  out << "  \"objective\": \"" << report.objective << "\",\n";
  out << "  \"pruning\": " << (report.pruning ? "true" : "false") << ",\n";
  out << "  \"min_child_size\": " << report.min_child_size << ",\n";
  out << "  \"graphs\": " << report.graphs << ",\n";
  out << "  \"active_samples\": " << report.active_samples << ",\n";
  out << "  \"visited_patterns\": " << counters.visited_patterns << ",\n";
  out << "  \"pruned_support_subtrees\": " << counters.pruned_support << ",\n";
  out << "  \"pruned_bound_subtrees\": " << counters.pruned_bound << ",\n";
  out << "  \"count_vectors_materialized\": " << counters.materialized << ",\n";
  out << "  \"count_cache_hits\": " << counters.count_cache_hits << ",\n";
  out << "  \"cache_drops\": " << report.cache_drops << ",\n";
  out << "  \"valid_splits_evaluated\": " << counters.valid_splits << ",\n";
  out << "  \"bound_checks\": " << counters.bound_checks << ",\n";
  if (report.bound != "support")
    out << "  \"bound\": \"" << report.bound << "\",\n";
  out << "  \"best_exists\": " << (best.exists ? "true" : "false") << ",\n";
  out << "  \"best_gain\": " << best.gain << ",\n";
  out << "  \"best_threshold\": " << best.threshold << ",\n";
  out << "  \"best_pattern\": \"" << json::escape(best.pattern) << "\",\n";
  out << "  \"best_counts\": ";
  json::write_uint_array(out, best.counts);
  out << ",\n";
  out << "  \"bound_tightness\": ";
  if (!report.bound_tightness.enabled) {
    out << "null\n";
  } else {
    const BoundTightnessReport& tightness = report.bound_tightness;
    out << "{\"node_hopeless\": " << (tightness.node_hopeless ? "true" : "false")
        << ", \"tightness_patterns\": " << tightness.tightness_patterns
        << ", \"inclusive_above_bound\": " << tightness.inclusive_above_bound
        << ", \"proper_above_bound\": " << tightness.proper_above_bound << "}\n";
  }
  out << "}\n";
}

}  // namespace subgraphboost
