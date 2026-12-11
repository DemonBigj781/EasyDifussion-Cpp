#pragma once
#include "typed_preparation.h"
#include <optional>
namespace ed {
template<class Payload, class Resolve>
std::vector<typename TypedPreparation<Payload>::Step> resolve_sampler_boundary(
 const std::string& initial,
 std::vector<typename TypedPreparation<Payload>::Step> steps,
 const std::string& native_family, Resolve resolve) {
 std::string current=initial;
 std::vector<ArchitectureStep> chain;
 for(const auto& s:steps){
  if(s.architecture.id=="@sampler-compatibility") throw std::invalid_argument("Reserved modifier identity");
  chain.push_back(s.architecture);
  if(s.architecture.interposer)current=s.architecture.output_family;
 }
 validate_architecture_chain(initial,chain,current);
 if(native_family.empty())throw std::invalid_argument("Unknown native sampler format");
 if(current!=native_family){
  auto revision=resolve(current,native_family);
  if(!revision || revision->empty())throw std::invalid_argument("No compatible interposer: "+current+" -> "+native_family);
  steps.push_back({{"@sampler-compatibility",current,native_family,true},*revision});
 }
 return steps;
}
}
