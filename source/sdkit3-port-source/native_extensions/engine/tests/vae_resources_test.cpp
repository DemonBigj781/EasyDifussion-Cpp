#include "vae_resources.h"
#include <cassert>
int main(){
 ed::VaeResolver r({"native","v1","n"},{{"xl","xl","x"}},{});
 int calls=0;
 auto load=[&](const ed::VaeDescriptor&){return std::make_shared<int>(++calls);};
 using R=ed::VaeResources<int>;
 auto a=R::create(r,"xl","",true,load);
 assert(calls==1&&a.encoder==a.decoder&&a.sampler_descriptor.format=="v1");
 auto b=R::create(r,"xl","",false,load);
 assert(calls==3&&b.encoder!=b.decoder&&b.decode_descriptor.id=="native");
 auto c=R::create(r,"","xl",false,load);
 assert(calls==5&&c.encode_descriptor.id=="native"&&c.decode_descriptor.format=="xl");
 std::weak_ptr<int> weak;
 try{R::create(r,"xl","",false,[&](const ed::VaeDescriptor& d)->std::shared_ptr<int>{
 if(d.id=="native")return {};auto p=std::make_shared<int>(1);weak=p;return p;
 });assert(false);}catch(const std::runtime_error&){}
 assert(weak.expired());
}
