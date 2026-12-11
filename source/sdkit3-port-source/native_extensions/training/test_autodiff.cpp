#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
int main(){
 for(int mode=0;mode<6;mode++){
 auto *ctx=ggml_init({64*1024*1024,nullptr,false});
 auto *x=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,4,2,4,1);
 ggml_set_param(x);
 auto *xp=(float*)x->data;
 for(int i=0;i<32;i++)xp[i]=std::sin(i*.31f);
 ggml_tensor *y=nullptr;
 switch(mode){
 case 0:y=ggml_norm(ctx,x,1e-5f);break;
 case 1:y=ggml_group_norm(ctx,x,2,1e-5f);break;
 case 2:y=ggml_gelu(ctx,x);break;
 case 3:y=ggml_gelu_quick(ctx,x);break;
 case 4:y=ggml_concat(ctx,x,x,0);break;
 case 5:y=ggml_upscale(ctx,x,2,GGML_SCALE_MODE_NEAREST);break;
 }
 auto *weights=ggml_dup_tensor(ctx,y);
 for(int i=0;i<ggml_nelements(weights);i++)((float*)weights->data)[i]=std::cos(i*.17f);
 auto *loss=ggml_sum(ctx,ggml_mul(ctx,y,weights));ggml_set_loss(loss);
 auto *gf=ggml_new_graph_custom(ctx,4096,true);ggml_build_forward_expand(gf,loss);
 auto *gb=ggml_graph_dup(ctx,gf,true);ggml_build_backward_expand(ctx,gb,nullptr);
 ggml_graph_reset(gb);
 if(ggml_graph_compute_with_ctx(ctx,gb,2)!=GGML_STATUS_SUCCESS)return 2;
 auto *dx=ggml_graph_get_grad(gb,x);if(!dx)return 3;
 float analytic[32];std::memcpy(analytic,dx->data,sizeof analytic);
 double err=0;
 for(int i=0;i<32;i++){
 float v=xp[i];xp[i]=v+.001f;ggml_graph_compute_with_ctx(ctx,gf,2);float plus=*(float*)loss->data;
 xp[i]=v-.001f;ggml_graph_compute_with_ctx(ctx,gf,2);float minus=*(float*)loss->data;xp[i]=v;
 err=std::max(err,std::abs((double)analytic[i]-(plus-minus)/.002));
 }
 printf("mode %d max error %g\n",mode,err);fflush(stdout);ggml_free(ctx);if(err>.01)return 1;
 }
}
