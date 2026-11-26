#ifndef SUBGRAPHBOOST_JSON_WRITER_H_
#define SUBGRAPHBOOST_JSON_WRITER_H_

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace subgraphboost {
namespace json {

// Minimal emitters for the flat object the split search writes.  Nothing else in the
// program formats output, and nothing here knows what the fields mean.
std::string escape(const std::string& value);

void write_uint_array(std::ostream& out, const std::vector<std::uint64_t>& values);

}  // namespace json
}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_JSON_WRITER_H_
