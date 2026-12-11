#include "forward.h"
#include "gradients.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
int main(){
 auto *ctx=ggml_init({16*1024*1024,nullptr,false});
 auto *x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,32);
 auto *g=ggml_dup_tensor(ctx,x);
 for(int i=0;i<32;i++){((float*)x->data)[i]=(i-16)*.17f;((float*)g->data)[i]=1;}
 auto *y=ed_gelu_precise(ctx,x);auto *dx=ed_gelu_back(ctx,g,x,false);
 auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);ggml_build_forward_expand(graph,dx);
 if(ggml_graph_compute_with_ctx(ctx,graph,2)!=GGML_STATUS_SUCCESS)return 2;
 float expected[32];for(int i=0;i<32;i++)expected[i]=((float*)dx->data)[i];
 double error=0;
 for(int i=0;i<32;i++){
  float &v=((float*)x->data)[i];float orig=v;v=orig+.001f;ggml_graph_compute_with_ctx(ctx,graph,2);float a=((float*)y->data)[i];
  v=orig-.001f;ggml_graph_compute_with_ctx(ctx,graph,2);float b=((float*)y->data)[i];v=orig;
  error=std::max(error,std::abs(expected[i]-(a-b)/.002));
 }
 printf("External precise GELU finite-difference error: %g\n",error);ggml_free(ctx);return error<.001?0:1;
}
