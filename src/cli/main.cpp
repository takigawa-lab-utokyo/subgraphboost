// subgraph_split: one split search from the command line.  Enumerates canonical
// subgraph patterns of the graph file, evaluates count thresholds of each under
// the Newton objective for the samples in the stats file, and prints the best
// split as JSON.

#include <chrono>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "subgraphboost/options.h"
#include "subgraphboost/sample_stats.h"
#include "subgraphboost/session.h"
#include "subgraphboost/split_objective.h"

int main(int argc, char** argv) {
  try {
    const subgraphboost::Options options = subgraphboost::parse_command_line(argc, argv);
    const auto objective = subgraphboost::make_objective(options.objective);

    std::ifstream graph_input(options.graph_file.c_str());
    if (!graph_input)
      throw std::runtime_error("cannot open graph file: " + options.graph_file);
    auto source = subgraphboost::make_source(options, graph_input);

    std::ifstream stats_input(options.stats_file.c_str());
    if (!stats_input)
      throw std::runtime_error("cannot open stats file: " + options.stats_file);
    const auto started = std::chrono::steady_clock::now();
    const subgraphboost::SampleStats stats =
        subgraphboost::SampleStats::load(stats_input, source->corpus_size());
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    std::cout << subgraphboost::run_query(options, *objective, *source, stats, seconds);
    return 0;
  } catch (const subgraphboost::HelpRequested&) {
    subgraphboost::print_usage(std::cout, argv[0]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    subgraphboost::print_usage(std::cerr, argv[0]);
    return 2;
  }
}
