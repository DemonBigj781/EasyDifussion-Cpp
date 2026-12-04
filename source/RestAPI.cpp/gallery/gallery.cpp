#include "gallery.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cctype>
#include <fcntl.h>
#include <dirent.h>
#include <memory>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ed::rest::gallery {
namespace {
constexpr std::size_t max_bytes = 64 * 1024 * 1024;
constexpr auto not_found = "Gallery object not found";
struct Fd {
    int n;
    explicit Fd(int n) : n(n) {}
    ~Fd() { if (n >= 0) close(n); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& f) noexcept : n(f.n) { f.n = -1; }
    Fd& operator=(Fd&& f) noexcept {
        if (this != &f) { if (n >= 0) close(n); n = f.n; f.n = -1; }
        return *this;
    }
};
bool persistent(const Principal& p) {
    return p.session == Session::account && p.account != 0 && !p.kiosk;
}
AccountId owner(const Principal& p) {
    if (!persistent(p)) throw Error(403, "Gallery account required");
    return p.account;
}
AccountId importer(const Principal& p) {
    const auto id = owner(p);
    if (p.role != Role::developer && p.role != Role::admin)
        throw Error(403, "Developer or admin access required");
    return id;
}
std::vector<std::string> components(const std::string& value) {
    if (value.empty() || value.size() > 2048) throw Error(404, not_found);
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos <= value.size()) {
        const auto slash = value.find('/', pos);
        auto s = value.substr(pos, slash == std::string::npos ? slash : slash - pos);
        if (s.empty() || s.size() > 255 || s.front() == '.' ||
                std::any_of(s.begin(), s.end(), [](unsigned char ch) {
                    return ch < 32 || ch == 127 || ch == 92 || ch == '%';
                })) throw Error(404, not_found);
        out.push_back(std::move(s));
        if (out.size() > 16) throw Error(404, not_found);
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return out;
}
std::string media(const std::string& name) {
    const auto dot = name.rfind('.');
    if (dot == std::string::npos) return {};
    auto ext = name.substr(dot);
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".gif") return "image/gif";
    if (ext == ".webp") return "image/webp";
    if (ext == ".bmp") return "image/bmp";
    return {};
}
std::string flat_image(const std::string& name) {
    auto path = components(name);
    if (path.size() != 1 || media(path.back()).empty()) throw Error(404, not_found);
    return path.back();
}
Fd directory(int parent, const std::string& name, bool create = false) {
    if (create && mkdirat(parent, name.c_str(), 0700) < 0 && errno != EEXIST)
        throw Error(500, "Could not create gallery directory");
    Fd result(openat(parent, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    struct stat st {};
    if (result.n < 0 || fstat(result.n, &st) != 0 || st.st_uid != geteuid() || (st.st_mode & 0022))
        throw Error(404, not_found);
    return result;
}
Fd account(int root, AccountId id, bool create = false) {
    return directory(root, "user_" + std::to_string(id), create);
}
struct Target { Fd parent; std::string name; };
Target target(int root, AccountId id, const std::string& relative) {
    auto path = components(relative);
    if (media(path.back()).empty()) throw Error(404, not_found);
    auto parent = account(root, id);
    for (std::size_t i = 0; i + 1 < path.size(); ++i) parent = directory(parent.n, path[i]);
    return {std::move(parent), std::move(path.back())};
}
bool regular(const struct stat& st) { return S_ISREG(st.st_mode) && st.st_nlink == 1; }
Fd open_image(const Target& t, struct stat& st) {
    Fd fd(openat(t.parent.n, t.name.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
    if (fd.n < 0 || fstat(fd.n, &st) != 0 || !regular(st)) throw Error(404, not_found);
    return fd;
}
Asset read_asset(const Target& t) {
    struct stat st {};
    auto fd = open_image(t, st);
    if (st.st_size == 0) throw Error(409, "Image is not ready");
    if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) > max_bytes)
        throw Error(413, "Image exceeds the read limit");
    Bytes bytes(static_cast<std::size_t>(st.st_size));
    std::size_t used = 0;
    while (used < bytes.size()) {
        const auto n = read(fd.n, bytes.data() + used, bytes.size() - used);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Error(409, "Image changed while reading");
        used += static_cast<std::size_t>(n);
    }
    struct stat end {};
    if (fstat(fd.n, &end) < 0 || !regular(end) || end.st_size != st.st_size ||
        end.st_mtim.tv_sec != st.st_mtim.tv_sec || end.st_mtim.tv_nsec != st.st_mtim.tv_nsec)
        throw Error(409, "Image changed while reading");
    return {std::move(bytes), media(t.name)};
}
std::string nonce() {
    std::array<unsigned char, 16> random{};
    std::size_t used = 0;
    while (used < random.size()) {
        const auto n = getrandom(random.data() + used, random.size() - used, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Error(503, "Could not allocate gallery identifier");
        used += static_cast<std::size_t>(n);
    }
    std::string s;
    for (const auto value : random) {
        const char* hex = "0123456789abcdef";
        s += hex[value >> 4]; s += hex[value & 15];
    }
    return s;
}
void atomic_write(int dir, const std::string& filename, const Bytes& bytes) {
    if (bytes.empty() || bytes.size() > max_bytes) throw Error(413, "Invalid image size");
    const auto temp = ".ed-" + nonce() + ".part";
    Fd fd(openat(dir, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
    if (fd.n < 0) throw Error(500, "Could not stage gallery image");
    try {
        std::size_t used = 0;
        while (used < bytes.size()) {
            const auto n = write(fd.n, bytes.data() + used, bytes.size() - used);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw Error(500, "Could not write gallery image");
            used += static_cast<std::size_t>(n);
        }
        if (fsync(fd.n) != 0) throw Error(500, "Could not flush gallery image");
        // No replacement, including if another worker already used this name.
        if (renameat2(dir, temp.c_str(), dir, filename.c_str(), RENAME_NOREPLACE) != 0)
            throw Error(errno == EEXIST ? 409 : 500, "Could not publish gallery image");
    } catch (...) { unlinkat(dir, temp.c_str(), 0); throw; }
}
void collect(int fd, const std::string& prefix, unsigned depth, std::vector<Entry>& out) {
    Fd scan(openat(fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (scan.n < 0) throw Error(500, "Could not list gallery directory");
    DIR* raw = fdopendir(scan.n);
    if (!raw) throw Error(500, "Could not list gallery directory");
    scan.n = -1;
    struct Closer { void operator()(DIR* d) const { closedir(d); } };
    std::unique_ptr<DIR, Closer> handle(raw);
    while (auto* entry = readdir(raw)) {
        std::string name(entry->d_name);
        try { components(name); } catch (const Error&) { continue; }
        struct stat st {};
        if (fstatat(fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) < 0) continue;
        if (S_ISDIR(st.st_mode) && depth < 15) {
            Fd child(openat(fd, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            struct stat opened {};
            if (child.n >= 0 && fstat(child.n, &opened) == 0 && opened.st_uid == geteuid() &&
                !(opened.st_mode & 0022)) collect(child.n, prefix + name + '/', depth + 1, out);
        } else if (regular(st) && st.st_size > 0 && !media(name).empty()) {
            out.push_back({prefix + name, static_cast<std::uint64_t>(st.st_size),
                static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec});
        }
    }
}
} // namespace

Service::Service(const std::string& path, JpegEncoder encoder) : root_(-1), encode_(std::move(encoder)) {
    if (path.empty() || path.front() != '/') throw Error(500, "Gallery root must be absolute");
    root_ = open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    struct stat st {};
    if (root_ < 0 || fstat(root_, &st) != 0 || st.st_uid != geteuid() || (st.st_mode & 0077)) {
        if (root_ >= 0) close(root_);
        throw Error(500, "Gallery root must be private and service-owned");
    }
}
Service::~Service() { close(root_); }
Listing Service::list(const Principal& p, std::size_t page, std::size_t limit) const {
    const auto id = owner(p);
    std::vector<Entry> all;
    struct stat st {};
    const auto name = "user_" + std::to_string(id);
    if (fstatat(root_, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) < 0 && errno == ENOENT)
        return {{}, 0};
    auto dir = account(root_, id);
    collect(dir.n, "", 0, all);
    std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
        return a.modified_ns == b.modified_ns ? a.id < b.id : a.modified_ns > b.modified_ns;
    });
    limit = std::clamp<std::size_t>(limit, 1, 120);
    const auto total = all.size();
    page = std::clamp<std::size_t>(page, 1, total ? 1 + (total - 1) / limit : 1);
    const auto start = (page - 1) * limit;
    return {{all.begin() + start, all.begin() + std::min(start + limit, total)}, total};
}
Asset Service::original(const Principal& p, const std::string& id) const {
    return read_asset(target(root_, owner(p), id));
}
Asset Service::thumbnail(const Principal& p, const std::string& id) const {
    auto asset = original(p, id);
    if (!encode_) throw Error(503, "Thumbnail encoder unavailable");
    auto jpeg = encode_(asset.bytes);
    if (jpeg.empty() || jpeg.size() > max_bytes) throw Error(500, "Could not encode thumbnail");
    return {std::move(jpeg), "image/jpeg"};
}
void Service::erase(const Principal& p, const std::string& id) const {
    const std::lock_guard<std::mutex> lock(mutations_);
    const auto t = target(root_, owner(p), id);
    struct stat checked {}, current {};
    auto fd = open_image(t, checked);
    if (fstatat(t.parent.n, t.name.c_str(), &current, AT_SYMLINK_NOFOLLOW) != 0 ||
        !regular(current) || current.st_dev != checked.st_dev || current.st_ino != checked.st_ino)
        throw Error(404, not_found);
    if (unlinkat(t.parent.n, t.name.c_str(), 0) != 0)
        throw Error(errno == ENOENT ? 404 : 500, "Could not delete gallery image");
    const auto stem = t.name.substr(0, t.name.rfind('.'));
    for (const auto* ext : {".json", ".txt"}) {
        const auto name = stem + ext;
        struct stat sidecar {};
        if (fstatat(t.parent.n, name.c_str(), &sidecar, AT_SYMLINK_NOFOLLOW) == 0 && regular(sidecar))
            unlinkat(t.parent.n, name.c_str(), 0);
    }
}
Asset Service::imported(const Principal& p, const std::string& name) const {
    const auto id = importer(p);
    return read_asset({account(root_, id), flat_image(name)});
}
void Service::publish_import(const Principal& p, const std::string& name, const Bytes& bytes) const {
    const auto id = importer(p);
    const auto checked = flat_image(name);
    const std::lock_guard<std::mutex> lock(mutations_);
    atomic_write(account(root_, id, true).n, checked, bytes);
}
Ticket Service::admit(const Principal& p, bool temporary) const {
    return Ticket(!temporary && persistent(p) ? p.account : 0, nonce());
}
std::string Service::publish(const Principal& p, const Ticket& ticket,
                             const std::string& name, const Bytes& bytes) const {
    if (!ticket.persistent() || !persistent(p) || p.account != ticket.owner_)
        throw Error(403, "Job has no active gallery write authority");
    const auto checked = flat_image(name);
    const std::lock_guard<std::mutex> lock(mutations_);
    auto partition = account(root_, ticket.owner_, true);
    atomic_write(directory(partition.n, ticket.session_, true).n, checked, bytes);
    return ticket.session_ + '/' + checked;
}
} // namespace ed::rest::gallery
