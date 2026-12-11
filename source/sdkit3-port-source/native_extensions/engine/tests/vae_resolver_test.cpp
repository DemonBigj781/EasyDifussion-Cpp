#include "vae_resolver.h"
#include "sampler_compatibility.h"
#include <cassert>
#include <iostream>
int main(){
 ed::VaeResolver r({"native","v1","n1"},{{"xl-vae","xl","x1"},{"v1-alt","v1","a1"}},{{"forward","v1","xl","f1"},{"reverse","xl","v1","r1"}});
 auto enc=r.select("xl-vae");
 assert(r.decode("",enc,false).id=="native");
 assert(r.decode("",enc,true).id=="xl-vae");
 assert(r.decode("v1-alt",enc,false).id=="v1-alt");
 assert(!r.conversion("v1","v1"));
 assert(r.conversion(enc.format,r.native().format)->id=="reverse");
 assert(r.conversion(r.native().format,enc.format)->id=="forward");
 using P=ed::TypedPreparation<int>;
 P::Step s{{"controlv","v1",enc.format,true},"f1"};
 auto plan=ed::resolve_sampler_boundary<int>("v1",{s},r.native().format,[&](auto a,auto b)->std::optional<std::string>{auto c=r.conversion(a,b);return c?std::optional<std::string>(c->id+":"+c->revision):std::nullopt;});
 assert(plan.size()==2&&plan.back().revision=="reverse:r1");
 try{r.conversion("xl","fx");assert(false);}catch(const std::invalid_argument&){}
 try{r.select("unknown");assert(false);}catch(const std::invalid_argument&){}
 try{r.decode("v1-alt",enc,true);assert(false);}catch(const std::invalid_argument&){}
 std::cout<<"VAE defaults, match encode, explicit decode, conversion and sampler correction passed\n";
}
