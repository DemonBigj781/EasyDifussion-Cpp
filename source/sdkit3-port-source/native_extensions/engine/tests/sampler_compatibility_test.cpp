#include "sampler_compatibility.h"
#include <cassert>
#include <iostream>
int main(){
 using P=ed::TypedPreparation<int>;using S=ed::TypedCheckpoint<int>;
 P::Step a{{"swap","v1","xl",true},"forward"},b{{"control","xl","xl",false},"control-model"};
 auto resolve=[](const std::string& a,const std::string& b)->std::optional<std::string>{
  if(a=="xl"&&b=="v1")return "reverse-model-revision";return std::nullopt;
 };
 auto plan=ed::resolve_sampler_boundary<int>("v1",{a,b},"v1",resolve);
 assert(plan.size()==3&&plan.back().architecture.id=="@sampler-compatibility");
 assert(plan[0].architecture.id=="swap"&&plan[1].architecture.id=="control");
 assert(ed::resolve_sampler_boundary<int>("v1",{a,b},"xl",resolve).size()==2);
 assert(ed::resolve_sampler_boundary<int>("v1",{},"v1",resolve).empty());
 try{ed::resolve_sampler_boundary<int>("v1",{a,b},"fx",resolve);assert(false);}catch(const std::invalid_argument&){}
 try{ed::resolve_sampler_boundary<int>("v1",{b,a},"v1",resolve);assert(false);}catch(const std::invalid_argument&){}
 P p;auto root=std::make_shared<const S>(S{"v1",std::make_shared<const int>(0)});
 int calls=0;auto apply=[&](const P::Step& s,P::Snapshot prev){++calls;return std::make_shared<const S>(S{s.architecture.output_family,std::make_shared<const int>(*prev->payload+1)});};
 assert(p.prepare("image",root,plan,"v1",apply)->family=="v1"&&calls==3);
 p.prepare("image",root,plan,"v1",apply);assert(calls==3);
 plan.back().revision="new-reverse-model";p.prepare("image",root,plan,"v1",apply);assert(calls==4);
 std::cout<<"Automatic sampler conversion, exact order, missing converter rejection and cache reuse passed\n";
}
