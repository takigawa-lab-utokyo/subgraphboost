#ifndef SUBGRAPHBOOST_PATTERN_SOURCE_H_
#define SUBGRAPHBOOST_PATTERN_SOURCE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace subgraphboost {

class SampleStats;

// A support listed in decreasing count order, ties by ascending id, with the
// counts alongside: counts[i] is the `width`-byte unsigned count of ids[i].
struct CountOrderView {
  const int* ids = nullptr;
  const unsigned char* counts = nullptr;
  unsigned char width = 0;
  std::size_t size = 0;
};

// One canonical pattern offered by an enumerator.
//
// The interface is deliberately narrow: the search learns where a pattern
// occurs and, only if it decides to pay for it, how often.  Nothing about
// gSpan, DFS codes or tracer chains crosses this boundary.
class PatternOccurrence {
 public:
  virtual ~PatternOccurrence() = default;

  // Corpus graph ids, ascending, in which the pattern occurs at least once.
  virtual const std::vector<int>& support() const = 0;

  // The same support as a corpus-wide bitset of ceil(corpus/64) words, if the
  // source keeps one; null otherwise.
  virtual const std::uint64_t* support_bits() const { return nullptr; }

  // Number of edges in the canonical pattern.
  virtual std::size_t edge_count() const = 0;

  // values[g] = 1 exactly on the support and zero elsewhere.  Unlike occurrence
  // counting this does not inspect tracer chains, so binary split search can
  // avoid paying for information it immediately discards.
  virtual void presence(std::vector<std::uint64_t>& values) const = 0;

  // counts[g] = number of distinct edge images of the pattern in graph g, zero
  // outside the support.  Resizes `counts` to the corpus size.  Materializing
  // the counts is the expensive step the pruning bound exists to avoid.
  // Returns true when the values came from the retained patterns.
  virtual bool image_counts(std::vector<std::uint64_t>& counts) const = 0;

  // Same values, for a caller that keeps `counts` at the corpus size and zero
  // everywhere: a source holding sparse counts then writes only the support
  // instead of clearing all corpus entries.  The caller must zero the support
  // entries again before the next call.
  virtual bool image_counts_into_zeroed(std::vector<std::uint64_t>& counts) const {
    return image_counts(counts);
  }

  // Support graph ids in decreasing count order with id as the tie-breaker.
  // Both enumerators keep one for every pattern they count, and SplitSearch
  // requires it; the default null is for sources that keep none.
  virtual const std::vector<int>* count_order() const { return nullptr; }

  // The count order together with the counts, for a source that keeps both;
  // a sweep can then run without materializing the corpus-wide count vector.
  virtual bool count_order_view(CountOrderView&) const { return false; }

  // Canonical textual form of the pattern (its minimum DFS code).
  virtual std::string label() const = 0;
  // Backends with another traversal order use the canonical gSpan tie rule.
  virtual bool precedes(const std::string&) const { return false; }
};

// What the enumerator should do after a pattern has been consumed.
enum class Traversal { kExpand, kPrune };

class PatternConsumer {
 public:
  virtual ~PatternConsumer() = default;
  virtual Traversal accept(const PatternOccurrence& pattern) = 0;
  // An enumerator that reaches a pattern a second time within one enumeration
  // (GASTON, for some cyclic patterns) does not offer the copy to accept(): the
  // copy takes the decision of the first one.  If accept() of the first copy
  // appended a record to the consumer's trace, record `first` (see
  // trace_size()), the copy is reported here, so that a trace can repeat the
  // decision in traversal order.  Only the bound-gap dump keeps a trace.
  virtual void repeat(std::size_t first) { (void)first; }
  virtual std::size_t trace_size() const { return 0; }
};

// An enumerator of canonical patterns over a fixed graph corpus.
class PatternSource {
 public:
  virtual ~PatternSource() = default;
  virtual std::size_t corpus_size() const = 0;
  virtual void enumerate(PatternConsumer& consumer) = 0;
  // Called with the statistics of each query before enumerate().
  virtual void prepare(const SampleStats&) {}
  // How many times the retained patterns have been dropped for exceeding the
  // cache budget; each drop makes later queries expand them again.
  virtual unsigned long cache_drops() const { return 0; }
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_PATTERN_SOURCE_H_
