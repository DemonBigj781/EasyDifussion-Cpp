#include "routes.hpp"

namespace ed::rest::gallery {
namespace {
bool in(std::string_view path, std::string_view family) {
    return path == family || (path.size() > family.size() &&
        path.substr(0, family.size()) == family && path[family.size()] == '/');
}
bool starts(std::string_view path, std::string_view prefix) {
    return path.substr(0, prefix.size()) == prefix;
}
}
Route resolve_route(Method method, std::string_view path) {
    const bool read = method == Method::get || method == Method::head;
    for (const auto family : {"/gallery", "/gallery-plugin"}) {
        if (!in(path, family)) continue;
        const auto tail = path.substr(std::string_view(family).size());
        if (tail == "/settings") return {read ? Operation::settings : Operation::denied, {}};
        if (tail == "/images" && read) return {Operation::list, {}};
        if (starts(tail, "/file/") && (read || method == Method::del))
            return {read ? Operation::original : Operation::erase, std::string(tail.substr(6))};
        if (starts(tail, "/thumb/") && read)
            return {Operation::thumbnail, std::string(tail.substr(7))};
        return {Operation::denied, {}};
    }
    constexpr std::string_view imports = "/civitai-api/civitai/imported";
    if (in(path, imports)) {
        if (read && path.size() > imports.size() + 1)
            return {Operation::imported, std::string(path.substr(imports.size() + 1))};
        return {Operation::denied, {}};
    }
    for (const auto family : {
        "/run-history", "/v1/runs", "/perchance/gallery", "/perchance/file",
        "/perchance/generated", "/perchance/image", "/perchance/images",
        "/perchance-plugin/file", "/perchance-plugin/image", "/perchance-plugin/images",
        "/perchance-plugin/generated", "/perchance-plugin/gallery"})
        if (in(path, family)) return {Operation::denied, {}};
    return {Operation::unhandled, {}};
}
Response dispatch(const Service& service, const Principal& principal, Method method,
                  std::string_view path, std::size_t page, std::size_t size) {
    const auto route = resolve_route(method, path);
    if (route.action == Operation::unhandled) return {0};
    if (route.action == Operation::denied || principal.session != Session::account ||
        !principal.account || principal.kiosk) return {403};
    try {
        Response reply{200};
        switch (route.action) {
        case Operation::settings: break; // No user-controlled root or absolute host path.
        case Operation::list: reply.listing = service.list(principal, page, size); break;
        case Operation::original: reply.asset = service.original(principal, route.id); break;
        case Operation::thumbnail: reply.asset = service.thumbnail(principal, route.id); break;
        case Operation::erase: service.erase(principal, route.id); break;
        case Operation::imported: reply.asset = service.imported(principal, route.id); break;
        default: return {403};
        }
        if (method == Method::head) {
            reply.asset.bytes.clear();
            reply.listing.images.clear();
        }
        return reply;
    } catch (const Error& e) { return {e.status}; }
}
} // namespace ed::rest::gallery
