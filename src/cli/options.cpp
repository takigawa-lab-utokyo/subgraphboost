#include "subgraphboost/options.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace subgraphboost {
namespace {

unsigned int parse_uint(const std::string& value, const char* name) {
  char* end = 0;
  const unsigned long parsed = std::strtoul(value.c_str(), &end, 10);
  if (!end || end == value.c_str() || *end != '\0' || value[0] == '-' ||
      parsed > std::numeric_limits<unsigned int>::max())
    throw std::runtime_error(std::string("invalid ") + name + ": " + value);
  return static_cast<unsigned int>(parsed);
}

double parse_double(const std::string& value, const char* name) {
  char* end = 0;
  const double parsed = std::strtod(value.c_str(), &end);
  if (!end || end == value.c_str() || *end != '\0' || !std::isfinite(parsed))
    throw std::runtime_error(std::string("invalid ") + name + ": " + value);
  return parsed;
}

bool takes_value(const std::string& option) {
  return option == "--min-child-size" ||
         option == "--max-pattern-edges" || option == "--lambda" ||
         option == "--gamma" || option == "--min-child-hessian" ||
         option == "--cache-mb" ||
         option == "--mode" || option == "--backend" || option == "--bound" ||
         option == "--bound-tightness-dump";
}

}  // namespace

SearchConfig Options::search_config() const {
  SearchConfig config;
  config.min_child_size = min_child_size;
  config.min_child_hessian = min_child_hessian;
  config.feature = feature;
  config.pruning = pruning;
  config.bound_tightness = bound_tightness;
  config.bound_tightness_dump = bound_tightness_dump;
  // An equal count vector reuses the earlier sweep, except in the exhaustive
  // search, which must evaluate every pattern itself.
  config.memo = !bound_tightness;
  config.timing = timing;
  config.bound = bound;
  return config;
}

void print_usage(std::ostream& out, const char* program) {
  out << "Usage: " << program << " [options] graph-file stats.tsv\n"
      << "Options:\n"
      << "  --max-pattern-edges K      maximum pattern edges (required)\n"
      << "  --min-child-size L         minimum child size: both children hold at "
         "least L\n"
      << "                             examples, so patterns in fewer are pruned "
         "(default: 1)\n"
      << "  --lambda X                 L2 leaf regularization (default: 1)\n"
      << "  --gamma X                  split penalty (default: 0)\n"
      << "  --min-child-hessian X      minimum Hessian sum in both children\n"
      << "  --mode count|presence      count thresholds or presence\n"
      << "  --no-prune                 exhaustive traversal\n"
      << "  --bound support|hessian-weight\n"
      << "                             pruning bound; hessian-weight also uses "
         "--min-child-hessian (default: support)\n"
      << "  --backend gaston|gspan     enumerator (default: gaston)\n"
      << "  --cache-mb N               memory budget of the patterns retained "
         "across searches (default: 256)\n"
      << "  --timing                   include per-phase wall times\n"
      << "  --bound-tightness-dump F   exhaustive search writing the bound and "
         "the\n"
      << "                             attainable gain of every pattern to F\n"
      << "stats.tsv rows: graph_id gradient hessian\n";
}

Options parse_command_line(int argc, char** argv, bool with_stats_file) {
  Options options;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (takes_value(arg) && i + 1 >= argc)
      throw std::runtime_error("missing value for " + arg);
    if (arg == "--help" || arg == "-h")
      throw HelpRequested();
    if (arg == "--backend")
      options.backend = argv[++i];
    else if (arg == "--bound") {
      const std::string bound(argv[++i]);
      if (bound == "support")
        options.bound = BoundSpec::Kind::kSupport;
      else if (bound == "hessian-weight")
        options.bound = BoundSpec::Kind::kHessianWeight;
      else
        throw std::runtime_error("bound must be support or hessian-weight");
    } else if (arg == "--bound-tightness-dump") {
      options.bound_tightness = true;
      options.bound_tightness_dump = argv[++i];
    }
    else if (arg == "--timing")
      options.timing = true;
    else if (arg == "--min-child-size")
      options.min_child_size = parse_uint(argv[++i], "min-child-size");
    else if (arg == "--max-pattern-edges")
      options.max_pattern_edges = parse_uint(argv[++i], "max-pattern-edges");
    else if (arg == "--lambda")
      options.objective.lambda = parse_double(argv[++i], "lambda");
    else if (arg == "--gamma")
      options.objective.gamma = parse_double(argv[++i], "gamma");
    else if (arg == "--min-child-hessian")
      options.min_child_hessian = parse_double(argv[++i], "min-child-hessian");
    else if (arg == "--mode") {
      const std::string mode(argv[++i]);
      if (mode == "count")
        options.feature = FeatureMode::kCount;
      else if (mode == "presence")
        options.feature = FeatureMode::kPresence;
      else
        throw std::runtime_error("mode must be count or presence");
    } else if (arg == "--no-prune")
      options.pruning = false;
    else if (arg == "--cache-mb") {
      const unsigned int megabytes = parse_uint(argv[++i], "cache-mb");
      if (megabytes == 0) throw std::runtime_error("cache-mb must be positive");
      options.count_cache_bytes =
          static_cast<std::size_t>(megabytes) * 1024U * 1024U;
    } else if (!arg.empty() && arg[0] == '-')
      throw std::runtime_error("unknown option: " + arg);
    else
      positional.push_back(arg);
  }
  if (positional.size() != (with_stats_file ? 2U : 1U))
    throw std::runtime_error(with_stats_file ? "graph-file and stats.tsv are required"
                                             : "graph-file is required");
  if (options.objective.gamma < 0.0)
    throw std::runtime_error("gamma must be nonnegative");
  if (options.min_child_hessian < 0.0)
    throw std::runtime_error("min-child-hessian must be nonnegative");
  if (options.min_child_size == 0)
    throw std::runtime_error("min-child-size must be positive");
  if (options.backend != "gspan" && options.backend != "gaston")
    throw std::runtime_error("backend must be gspan or gaston");
  if (!options.max_pattern_edges)
    throw std::runtime_error("--max-pattern-edges is required");
  if (options.bound_tightness && !with_stats_file)
    throw std::runtime_error("--bound-tightness-dump is a command-line search");
  if (options.bound_tightness) options.pruning = false;
  options.graph_file = positional[0];
  if (with_stats_file) options.stats_file = positional[1];
  return options;
}

}  // namespace subgraphboost
