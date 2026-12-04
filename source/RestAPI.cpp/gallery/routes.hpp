#pragma once
#include "gallery.hpp"
#include <string_view>
namespace ed::rest::gallery {
enum class Method { get, head, post, del, other };
enum class Operation { unhandled, denied, settings, list, original, thumbnail, erase, imported };
struct Route {
    Operation action;
    std::string id;
};
// Call with the HTTP server's canonical decoded path (not the raw request
// target). Fail closed for private route families before any legacy fallback.
Route resolve_route(Method, std::string_view canonical_path);
struct Response {
    int status;
    std::string cache_control = "private, no-store";
    Asset asset{};
    Listing listing{};
};
// Host binds this adapter to its native auth and response serialization.
Response dispatch(const Service&, const Principal&, Method, std::string_view canonical_path,
                  std::size_t page = 1, std::size_t page_size = 60);
} // namespace ed::rest::gallery
