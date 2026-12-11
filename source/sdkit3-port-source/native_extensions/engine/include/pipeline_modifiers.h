#pragma once
#include <string>
#include <vector>
#include <stdexcept>
#include <unordered_set>
namespace ed {
enum class Stage { conditioning, latent_before_sampling, attention, latent_after_sampling };
struct Modifier {
    std::string id, kind, model;
    Stage stage;
    std::vector<std::string> after;
};
inline std::vector<Modifier> plan_modifiers(const std::vector<Modifier>& requested) {
    std::unordered_set<std::string> ids, done;
    for (const auto& m: requested) {
        if(m.id.empty() || m.kind.empty() || !ids.insert(m.id).second)
            throw std::invalid_argument("Missing or duplicate modifier identity");
        if(static_cast<int>(m.stage)<0 || static_cast<int>(m.stage)>3)
            throw std::invalid_argument("Invalid stage");
    }
    for(const auto& m:requested) for(const auto& dep:m.after)
        if(!ids.count(dep)) throw std::invalid_argument("Unknown modifier dependency: "+dep);
    std::vector<Modifier> result;
    for(int stage=0;stage<4;++stage) {
        size_t remaining=0;
        for(const auto& m:requested) if(static_cast<int>(m.stage)==stage) ++remaining;
        while(remaining) {
            bool advanced=false;
            for(const auto& m:requested) {
                if(static_cast<int>(m.stage)!=stage || done.count(m.id)) continue;
                bool ready=true;
                for(const auto& dep:m.after) if(!done.count(dep)) ready=false;
                if(!ready) continue;
                result.push_back(m);done.insert(m.id);--remaining;advanced=true;
                break;
            }
            if(!advanced) throw std::invalid_argument("Cyclic or incompatible stage dependency");
        }
    }
    return result;
}
}
