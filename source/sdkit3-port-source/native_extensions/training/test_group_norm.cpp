#include "group_norm.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
int main() {
 for(int groups: {2,3,5}) {
  auto *ctx=ggml_init({16*1024*1024,nullptr,false});
  auto *x=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,3,2,5,2);
  auto *g=ggml_dup_tensor(ctx,x);
  auto *xp=(float*)x->data; auto *gp=(float*)g->data;
  for(int i=0;i<60;i++){xp[i]=std::sin(i*.31f);gp[i]=std::cos(i*.17f);}
  auto *dx=ed_group_norm_back(ctx,g,x,groups,1e-5f);
  auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,dx);
  if(ggml_graph_compute_with_ctx(ctx,graph,2)!=GGML_STATUS_SUCCESS)return 2;
  float err=0;int ch=(5+groups-1)/groups;
  for(int batch=0;batch<2;batch++)for(int start=0;start<5;start+=ch){
   int n=std::min(ch,5-start)*6,base=batch*30+start*6;
   double mx=0,mg=0,v=0,c=0;
   for(int j=0;j<n;j++){mx+=xp[base+j];mg+=gp[base+j];}mx/=n;mg/=n;
   for(int j=0;j<n;j++){double z=xp[base+j]-mx;v+=z*z;c+=z*gp[base+j];}
   v=v/n+1e-5;c/=n;
   for(int j=0;j<n;j++){double ref=(gp[base+j]-mg-(xp[base+j]-mx)*c/v)/std::sqrt(v);err=std::max(err,(float)std::abs(ref-((float*)dx->data)[base+j]));}
  }
  printf("groups=%d max error=%g\n",groups,err);ggml_free(ctx);if(err>1e-4)return 1;
 }
}
