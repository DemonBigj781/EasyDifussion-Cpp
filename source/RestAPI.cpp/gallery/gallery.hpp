#pragma once
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ed::rest::gallery {
enum class Role { user, developer, admin };
enum class Session { none, anonymous, demo, account };
using AccountId = std::uint64_t;
using Bytes = std::vector<unsigned char>;

// Only the server's verified auth/session layer may supply this context.
// In particular, account IDs and kiosk state are not request parameters.
struct Principal {
    Session session = Session::none;
    AccountId account = 0;
    Role role = Role::user;
    bool kiosk = false;
};
struct Error : std::runtime_error {
    int status;
    Error(int status, const char* message) : std::runtime_error(message), status(status) {}
};
struct Asset {
    Bytes bytes;
    std::string content_type;
    std::string cache_control = "private, no-store";
};
struct Entry {
    std::string id;
    std::uint64_t bytes;
    std::int64_t modified_ns;
};
struct Listing {
    std::vector<Entry> images;
    std::size_t total;
};
class Ticket {
    friend class Service;
    Ticket(AccountId owner, std::string session) : owner_(owner), session_(std::move(session)) {}
    AccountId owner_;
    std::string session_;
public:
    bool persistent() const noexcept { return owner_ != 0; }
    const std::string& session_id() const noexcept { return session_; }
};

class Service {
public:
    // The encoder receives bytes only after the original is authorized and
    // opened. Empty output is an error, not an unscoped fallback.
    using JpegEncoder = std::function<Bytes(const Bytes&)>;
    explicit Service(const std::string& operator_root, JpegEncoder encoder = {});
    ~Service();
    Service(const Service&) = delete;
    Service& operator=(const Service&) = delete;

    Listing list(const Principal&, std::size_t page = 1, std::size_t page_size = 60) const;
    Asset original(const Principal&, const std::string& relative_id) const;
    Asset thumbnail(const Principal&, const std::string& relative_id) const;
    void erase(const Principal&, const std::string& relative_id) const;
    Asset imported(const Principal&, const std::string& name) const;
    void publish_import(const Principal&, const std::string& name, const Bytes&) const;
    Ticket admit(const Principal&, bool temporary_requested) const;
    // The caller must supply freshly resolved policy before persistence.
    std::string publish(const Principal& current, const Ticket&, const std::string& name,
                        const Bytes&) const;
private:
    mutable std::mutex mutations_;
    int root_;
    JpegEncoder encode_;
};
} // namespace ed::rest::gallery
