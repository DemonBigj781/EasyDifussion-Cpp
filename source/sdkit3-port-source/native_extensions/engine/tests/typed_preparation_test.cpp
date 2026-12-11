#include "typed_preparation.h"
#include <cassert>
#include <iostream>
int main(){
 using P=ed::TypedPreparation<int>;using S=ed::TypedCheckpoint<int>;
 P p;auto root=std::make_shared<const S>(S{"v1",std::make_shared<const int>(0)});
 P::Step a{{"convert","v1","xl",true},"model-a"},b{{"control","xl","xl",false},"model-b"};
 int calls=0;
 auto apply=[&](const P::Step& s,P::Snapshot prev){++calls;return std::make_shared<const S>(S{s.architecture.output_family,std::make_shared<const int>(*prev->payload+1)});};
 assert(p.prepare("image",root,{a,b},"xl",apply)->family=="xl"&&calls==2);
 p.prepare("image",root,{a,b},"xl",apply);assert(calls==2);
 b.revision="changed";p.prepare("image",root,{a,b},"xl",apply);assert(calls==3);
 try{p.prepare("image",root,{b,a},"xl",apply);assert(false);}catch(const std::invalid_argument&){}
 assert(calls==3);
 a.revision="wrong-output";
 try{p.prepare("image",root,{a,b},"xl",[&](const auto&,auto){return root;});assert(false);}catch(const std::runtime_error&){}
 a.revision="model-a";p.prepare("image",root,{a,b},"xl",apply);assert(calls==3);
 try{p.prepare("image",root,{a,b,b},"xl",apply);assert(false);}catch(const std::invalid_argument&){}
 assert(calls==3);
 std::cout<<"Typed cache reuse, transition invalidation, incompatible reorder and output rejection passed\n";
}
