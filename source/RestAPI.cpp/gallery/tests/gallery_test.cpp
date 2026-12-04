#include "gallery.hpp"
#include "routes.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace ed::rest::gallery;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)
struct Temp {
    fs::path p;
    Temp() {
        char dir[] = "/tmp/ed-native-gallery-XXXXXX";
        if (mkdtemp(dir) == nullptr) throw std::runtime_error("mkdtemp");
        p = dir;
    }
    ~Temp() { std::error_code e; fs::remove_all(p, e); }
};
template<class F> void status(int expected, F action) {
    try { action(); } catch (const Error& e) { CHECK(e.status == expected); return; }
    throw std::runtime_error("Operation unexpectedly succeeded");
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    try {
        Temp t;
        Service service(t.p.string(), [](const Bytes& b) { CHECK(!b.empty()); return Bytes{255,216,255,217}; });
        Principal a{Session::account, 1, Role::developer}, b{Session::account, 2, Role::admin};
        const Bytes image{1,2,3,4};
        auto left = service.publish(a, service.admit(a, false), "left.png", image);
        auto right = service.publish(b, service.admit(b, false), "right.png", image);
        std::string test = argv[1];
        if (test == "accounts") {
            CHECK(argc == 3);
            std::string p = argv[2];
            auto own = dispatch(service, a, Method::get, p+"/images");
            CHECK(own.status == 200 && own.listing.total == 1 && own.listing.images.at(0).id == left);
            CHECK(dispatch(service,b,Method::get,p+"/images").listing.images.at(0).id == right);
            CHECK(dispatch(service,a,Method::get,p+"/file/"+left).asset.bytes == image);
            auto thumb = dispatch(service,a,Method::get,p+"/thumb/"+left);
            CHECK(thumb.status == 200 && thumb.asset.content_type == "image/jpeg");
            CHECK(thumb.cache_control == "private, no-store");
            CHECK(dispatch(service,a,Method::get,p+"/file/"+right).status == 404);
            CHECK(dispatch(service,a,Method::head,p+"/thumb/"+right).status == 404);
            CHECK(dispatch(service,a,Method::del,p+"/file/"+right).status == 404);
            CHECK(dispatch(service,a,Method::get,p+"/file/../user_2/"+right).status == 404);
            CHECK(dispatch(service,a,Method::get,p+"/file/%2e%2e/user_2/"+right).status == 404);
            CHECK(dispatch(service,a,Method::post,p+"/settings").status == 403);
            CHECK(dispatch(service,a,Method::del,p+"/file/"+left).status == 200);
            CHECK(dispatch(service,b,Method::get,p+"/file/"+right).status == 200);
        } else if (test == "anonymous") {
            CHECK(argc == 3);
            std::string p = argv[2];
            for (const auto kind : {Session::none, Session::anonymous, Session::demo}) {
                const Principal guest{kind, 1, Role::admin};
                for (const auto& path : {p+"/images",p+"/settings",p+"/file/"+left,p+"/thumb/"+left})
                    CHECK(dispatch(service,guest,Method::get,path).status == 403);
                CHECK(dispatch(service,guest,Method::del,p+"/file/"+left).status == 403);
            }
        } else if (test == "kiosk") {
            a.kiosk = true;
            CHECK(dispatch(service,a,Method::get,"/gallery/images").status == 403);
            CHECK(dispatch(service,a,Method::get,"/gallery-plugin/file/"+left).status == 403);
            CHECK(dispatch(service,a,Method::get,"/civitai-api/civitai/imported/test.png").status == 403);
        } else if (test == "links") {
            fs::create_directory_symlink(t.p/"user_2",t.p/"user_1"/"foreign");
            fs::create_hard_link(t.p/"user_2"/right,t.p/"user_1"/"linked.png");
            status(404,[&]{service.original(a,"foreign/"+right);});
            status(404,[&]{service.original(a,"linked.png");});
            status(404,[&]{service.erase(a,"linked.png");});
            CHECK(service.list(a).total == 1);
            fs::remove(t.p/"user_1"/"linked.png");
            CHECK(service.original(b,right).bytes == image);
            fs::create_directory_symlink(t.p/"user_2",t.p/"user_3");
            status(404,[&]{service.original({Session::account,3},right);});
        } else if (test == "session_policy") {
            CHECK(dispatch(service,a,Method::get,"/gallery/images").status == 200);
            for (const auto kind : {Session::demo, Session::anonymous}) {
                Principal p{kind, a.account, a.role};
                CHECK(dispatch(service,p,Method::get,"/gallery/images").status == 403);
                CHECK(!service.admit(p,false).persistent());
            }
        } else if (test == "autosave") {
            const auto ticket = service.admit(a,false);
            CHECK(ticket.session_id().size() == 32);
            CHECK(ticket.session_id() != service.admit(a,false).session_id());
            status(403,[&]{service.publish(b,ticket,"forged.png",image);});
            status(404,[&]{service.publish(a,ticket,"../forged.png",image);});
            status(403,[&]{service.publish(a,service.admit(a,true),"temp.png",image);});
            a.kiosk = true;
            status(403,[&]{service.publish(a,ticket,"kiosk.png",image);});
            CHECK(!fs::exists(t.p/"anonymous"));
        } else if (test == "imports") {
            service.publish_import(a,"fresh.png",image);
            const std::string path = "/civitai-api/civitai/imported/";
            auto asset = dispatch(service,a,Method::get,path+"fresh.png");
            CHECK(asset.status == 200 && asset.asset.bytes == image && asset.cache_control == "private, no-store");
            CHECK(dispatch(service,b,Method::get,path+"fresh.png").status == 404);
            CHECK(dispatch(service,b,Method::get,path+"../user_1/fresh.png").status == 404);
            CHECK(dispatch(service,{Session::account,1,Role::user},Method::get,path+"fresh.png").status == 403);
            status(409,[&]{service.publish_import(a,"fresh.png",{99});});
            CHECK(dispatch(service,a,Method::get,path+"fresh.png").asset.bytes == image);
        } else if (test == "route_policy") {
            for (const std::string path : {"/perchance/file/x", "/perchance-plugin/file/x",
                 "/perchance/generated/file/x","/perchance/images/recent","/perchance/gallery/cache/x",
                 "/perchance/image","/perchance-plugin/image","/run-history","/v1/runs/x","/gallery/unknown"})
                CHECK(dispatch(service,a,Method::get,path).status == 403);
            for (const std::string path : {"/perchance/text","/perchance/status"})
                CHECK(dispatch(service,a,Method::post,path).status == 0);
        } else if (test == "concurrent_publish") {
            const auto ticket = service.admit(a,false);
            auto write = [&](Bytes value) {
                try { service.publish(a,ticket,"same.png",value); return 200; }
                catch (const Error& e) { return e.status; }
            };
            auto one = std::async(std::launch::async, write, Bytes{9,1});
            const auto second = write({8,2});
            const auto first = one.get();
            CHECK((first == 200 && second == 409) || (first == 409 && second == 200));
            const Bytes expected = first == 200 ? Bytes{9,1} : Bytes{8,2};
            CHECK(service.original(a,ticket.session_id()+"/same.png").bytes == expected);
        } else return 2;
    } catch (const std::exception& e) { std::cerr << argv[1] << ": " << e.what() << '\n'; return 1; }
}
