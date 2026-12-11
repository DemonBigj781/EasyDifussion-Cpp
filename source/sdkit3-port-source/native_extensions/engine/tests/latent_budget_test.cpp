#include "latent_budget.h"
#include "typed_preparation.h"
#include <cassert>
#include <iostream>
int main(){
 auto*c=ggml_init({1024*1024,nullptr,false});
 auto*t=ggml_new_tensor_1d(c,GGML_TYPE_F32,16);
 for(int i=0;i<16;i++)((float*)t->data)[i]=i;
 ed::LatentBudget budget(192);
 using P=ed::TypedPreparation<ed::LatentTensor>;using S=ed::TypedCheckpoint<ed::LatentTensor>;
 P p;auto root=std::make_shared<const S>(S{"v1",budget.capture(t)});
 P::Step a{{"a","v1","xl",true},"1"},b{{"b","xl","xl",false},"1"};
 auto apply=[&](const P::Step& s,P::Snapshot prev){prev->payload->restore(t);return std::make_shared<const S>(S{s.architecture.output_family,budget.capture(t)});};
 auto result=p.prepare("root",root,{a,b},"xl",apply);assert(budget.used()==192);
 p.prepare("root",root,{a,b},"xl",apply);assert(budget.used()==192);
 b.revision="2";try{p.prepare("root",root,{a,b},"xl",apply);assert(false);}catch(const std::length_error&){}
 assert(budget.used()==192);
 p.clear();assert(budget.used()==128);result.reset();assert(budget.used()==64);root.reset();assert(budget.used()==0);
 ggml_free(c);std::cout<<"Real tensor cache, cumulative limit, rollback and retained snapshot accounting passed\n";
}
