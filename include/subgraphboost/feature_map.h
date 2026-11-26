#ifndef SUBGRAPHBOOST_FEATURE_MAP_H_
#define SUBGRAPHBOOST_FEATURE_MAP_H_

namespace subgraphboost {

// The feature a pattern defines on a graph: its image count, thresholded at
// every observed value, or its presence, thresholded at zero.
enum class FeatureMode { kPresence, kCount };

inline const char* feature_name(FeatureMode mode) {
  return mode == FeatureMode::kPresence ? "presence" : "count";
}

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_FEATURE_MAP_H_
