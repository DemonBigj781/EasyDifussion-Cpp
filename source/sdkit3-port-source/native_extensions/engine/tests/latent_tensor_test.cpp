#include "latent_tensor.h"
#include <cassert>
#include <iostream>
int main(){
 auto *c=ggml_init({1024*1024,nullptr,false});
 auto *t=ggml_new_tensor_3d(c,GGML_TYPE_F32,8,8,4);
 for(int i=0;i<256;i++)((float*)t->data)[i]=i*.25f;
 auto s=ed::LatentTensor::capture(t,1024);
 assert(s.bytes.size()==1024);
 ggml_free(c);
 c=ggml_init({1024*1024,nullptr,false});
 t=ggml_new_tensor_3d(c,GGML_TYPE_F32,8,8,4);s.restore(t);
 for(int i=0;i<256;i++)assert(((float*)t->data)[i]==i*.25f);
 try{ed::LatentTensor::capture(t,1023);assert(false);}catch(const std::length_error&){}
 auto *bad=ggml_new_tensor_3d(c,GGML_TYPE_F32,16,4,4);
 try{s.restore(bad);assert(false);}catch(const std::invalid_argument&){}
 ggml_free(c);std::cout<<"Owned tensor snapshot, source destruction, restore, budget and shape rejection passed\n";
}
