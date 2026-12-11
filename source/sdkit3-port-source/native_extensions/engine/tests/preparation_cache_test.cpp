#include "preparation_cache.h"
#include <cassert>
#include <iostream>
int main(){
 ed::PreparationCache<std::string> c;
 auto root=std::make_shared<const std::string>("root");
 int calls=0;
 auto apply=[&](const auto& s,auto p){++calls;return std::make_shared<const std::string>(*p+s.identity);};
 assert(*c.prepare("r",root,{{"A"},{"B"},{"C"}},apply)=="rootABC"&&calls==3);
 c.prepare("r",root,{{"A"},{"B"},{"C"}},apply);assert(calls==3);
 assert(*c.prepare("r",root,{{"A"},{"D"},{"C"}},apply)=="rootADC"&&calls==5);
 assert(*c.prepare("r",root,{{"A"},{"C"},{"D"}},apply)=="rootACD"&&calls==7);
 try{c.prepare("r",root,{{"A"},{"X"}},[](const auto&,auto)->decltype(root){throw std::runtime_error("failure");});assert(false);}catch(const std::runtime_error&){}
 c.prepare("r",root,{{"A"},{"C"},{"D"}},apply);assert(calls==7);
 c.prepare("new-root",root,{{"A"},{"C"},{"D"}},apply);assert(calls==10);
 c.clear();c.prepare("new-root",root,{{"A"}},apply);assert(calls==11);
 std::cout<<"Prefix reuse, edits, reorder, failure rollback, root invalidation and clear passed\n";
}
