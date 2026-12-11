#include "latent_architecture.h"
#include <cassert>
#include <iostream>
int main(){
 using namespace ed;
 ArchitectureStep a{"control1","v1","v1"},b{"interpose","v1","xl",true},c{"control2","xl","xl"},d{"return","xl","v1",true};
 auto x=validate_architecture_chain("v1",{a,b,c},"xl");assert((x==std::vector<std::string>{"v1","xl","xl"}));
 x=validate_architecture_chain("v1",{a,b,c,d,a},"v1");assert(x.back()=="v1");
 auto reject=[](std::vector<ArchitectureStep> s,std::string target){try{validate_architecture_chain("v1",s,target);}catch(const std::invalid_argument&){return true;}return false;};
 assert(reject({b,a},"xl"));assert(reject({c,b},"xl"));assert(reject({b,c},"v1"));assert(reject({{"bad","v1","xl",false}},"xl"));assert(reject({{"unknown","",""}}, "v1"));
 std::cout<<"Architecture propagation, chained transitions, reorder rejection and sampler compatibility passed\n";
}
