#include "pipeline_modifiers.h"
#include <cassert>
#include <iostream>
int main(){
 using namespace ed;
 using S=Stage;
 Modifier a{"ip1","ip_adapter","a",S::attention,{}},b{"ip2","ip_adapter","b",S::attention,{}},c{"latent1","latent_interposer","c",S::latent_before_sampling,{}},d{"latent2","latent_interposer","d",S::latent_before_sampling,{}};
 auto p=plan_modifiers({b,d,a,c});assert(p[0].id=="latent2"&&p[1].id=="latent1"&&p[2].id=="ip2"&&p[3].id=="ip1");
 b.after={"ip1"};p=plan_modifiers({b,a,c,d});assert(p[2].id=="ip1"&&p[3].id=="ip2");
 auto rejects=[](std::vector<Modifier> v){try{plan_modifiers(v);}catch(const std::invalid_argument&){return true;}return false;};
 assert(rejects({a,a}));assert(rejects({b}));a.after={"ip2"};assert(rejects({a,b}));a.after={};c.after={"ip1"};assert(rejects({a,c}));
 std::cout<<"Multiple instances, stable ordering, dependency ordering and invalid plans passed\n";
}
