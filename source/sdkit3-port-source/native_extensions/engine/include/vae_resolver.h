#pragma once
#include <string>
#include <vector>
#include <optional>
#include <stdexcept>
namespace ed {
struct VaeDescriptor {std::string id, format, revision;};
struct InterposerDescriptor {std::string id, source, destination, revision;};
class VaeResolver {
 VaeDescriptor native_;
 std::vector<VaeDescriptor> vaes_;
 std::vector<InterposerDescriptor> converters_;
public:
 VaeResolver(VaeDescriptor native,std::vector<VaeDescriptor> vaes,std::vector<InterposerDescriptor> converters)
 :native_(std::move(native)),vaes_(std::move(vaes)),converters_(std::move(converters)){
  if(native_.format.empty()||native_.revision.empty())throw std::invalid_argument("Unknown native VAE format");
 }
 VaeDescriptor select(const std::string& id) const {
  if(id.empty())return native_;
  const VaeDescriptor* found=nullptr;
  for(const auto& v:vaes_)if(v.id==id){if(found)throw std::invalid_argument("Ambiguous VAE: "+id);found=&v;}
  if(!found||found->format.empty()||found->revision.empty())throw std::invalid_argument("Unknown VAE: "+id);
  return *found;
 }
 VaeDescriptor decode(const std::string& id,const VaeDescriptor& encode,bool match_encode)const{
  if(match_encode&&!id.empty())throw std::invalid_argument("Conflicting decoder selection");
  return match_encode?encode:select(id);
 }
 std::optional<InterposerDescriptor> conversion(const std::string& from,const std::string& to)const{
  if(from.empty()||to.empty())throw std::invalid_argument("Unknown latent format");
  if(from==to)return std::nullopt;
  const InterposerDescriptor* found=nullptr;
  for(const auto& c:converters_)if(c.source==from&&c.destination==to){
   if(c.id.empty()||c.revision.empty())continue;
   if(found)throw std::invalid_argument("Ambiguous interposer: "+from+" -> "+to);
   found=&c;
  }
  if(!found)throw std::invalid_argument("Missing interposer: "+from+" -> "+to);
  return *found;
 }
 const VaeDescriptor& native()const{return native_;}
};
}
