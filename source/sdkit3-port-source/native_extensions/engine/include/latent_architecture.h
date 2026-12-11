#pragma once
#include <string>
#include <vector>
#include <stdexcept>
namespace ed {
struct ArchitectureStep {
 std::string id, input_family, output_family;
 bool interposer=false;
};
inline std::vector<std::string> validate_architecture_chain(
 const std::string& initial, const std::vector<ArchitectureStep>& steps,
 const std::string& sampler) {
 if(initial.empty() || sampler.empty()) throw std::invalid_argument("Unknown latent architecture");
 std::string current=initial;
 std::vector<std::string> outputs;
 for(const auto& s:steps) {
  if(s.input_family.empty() || s.input_family!=current)
   throw std::invalid_argument(s.id+": requires "+s.input_family+", received "+current);
  if(s.interposer) {
   if(s.output_family.empty()) throw std::invalid_argument(s.id+": missing output architecture");
   current=s.output_family;
  } else if(!s.output_family.empty() && s.output_family!=current)
   throw std::invalid_argument(s.id+": undeclared architecture transition");
  outputs.push_back(current);
 }
 if(current!=sampler) throw std::invalid_argument("Final latent architecture does not match sampler");
 return outputs;
}
}
