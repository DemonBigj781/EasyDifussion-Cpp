#pragma once
#include "vae_resolver.h"
#include <memory>
namespace ed {
template<class Resource> struct VaeResources {
 VaeDescriptor encode_descriptor, decode_descriptor, sampler_descriptor;
 std::shared_ptr<Resource> encoder, decoder;
 template<class Load>
 static VaeResources create(const VaeResolver& resolver,const std::string& encode_id,
 const std::string& decode_id,bool match_encode,Load load){
  auto enc=resolver.select(encode_id);
  auto dec=resolver.decode(decode_id,enc,match_encode);
  auto encoder=load(enc);
  if(!encoder)throw std::runtime_error("Failed to load Encode VAE: "+enc.id);
  auto decoder=(enc.id==dec.id&&enc.revision==dec.revision&&enc.format==dec.format)?encoder:load(dec);
  if(!decoder)throw std::runtime_error("Failed to load Decode VAE: "+dec.id);
  return {enc,dec,resolver.native(),encoder,decoder};
 }
};
}
