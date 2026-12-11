#pragma once
#include "preparation_cache.h"
#include "latent_architecture.h"
#include <unordered_set>
namespace ed {
template<class Payload> struct TypedCheckpoint {
 std::string family;
 std::shared_ptr<const Payload> payload;
};
template<class Payload> class TypedPreparation {
 using State=TypedCheckpoint<Payload>;
 PreparationCache<State> cache_;
public:
 using Snapshot=std::shared_ptr<const State>;
 struct Step { ArchitectureStep architecture; std::string revision; };
 template<class Apply> Snapshot prepare(std::string root, Snapshot input,
 const std::vector<Step>& steps,const std::string& sampler,Apply apply) {
  if(!input || !input->payload || root.empty()) throw std::invalid_argument("Missing initial latent");
  std::vector<ArchitectureStep> chain;
  std::unordered_set<std::string> ids;
  for(const auto& s:steps) {
   if(s.architecture.id.empty() || !ids.insert(s.architecture.id).second) throw std::invalid_argument("Missing or duplicate modifier instance identity");
   chain.push_back(s.architecture);
  }
  auto families=validate_architecture_chain(input->family,chain,sampler);
  auto encode=[](const std::string& s){return std::to_string(s.size())+":"+s;};
  std::vector<typename PreparationCache<State>::Step> keys;
  for(const auto& s:steps){
   if(s.revision.empty()) throw std::invalid_argument("Missing modifier revision");
   const auto& a=s.architecture;
   keys.push_back({encode(a.id)+encode(a.input_family)+encode(a.output_family)+encode(s.revision)+(a.interposer?"1":"0")});
  }
  return cache_.prepare(encode(root)+encode(input->family),input,keys,[&](const auto& key,Snapshot previous){
   size_t i=0;while(i<keys.size()&&keys[i].identity!=key.identity)++i;
   auto result=apply(steps.at(i),previous);
   if(!result || !result->payload || result->family!=families.at(i))
    throw std::runtime_error("Modifier returned incompatible latent architecture");
   return result;
  });
 }
 void clear(){cache_.clear();}
};
}
