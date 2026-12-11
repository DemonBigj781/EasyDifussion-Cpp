#include "gradients.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
int main(){
 auto *ctx=ggml_init({32*1024*1024,nullptr,false});
 auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4,3);
 auto *g=ggml_dup_tensor(ctx,x);
 for(int i=0;i<12;i++){((float*)x->data)[i]=(i-6)*.23f;((float*)g->data)[i]=.3f+i*.07f;}
 auto run=[&](ggml_tensor *t){auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,t);return ggml_graph_compute_with_ctx(ctx,graph,2)==GGML_STATUS_SUCCESS;};
 auto check=[&](const char *name,ggml_tensor *t,auto ref){if(!run(t))return false;double err=0;for(int i=0;i<ggml_nelements(t);i++)err=std::max(err,std::abs((double)((float*)t->data)[i]-ref(i)));printf("%s max error=%g\n",name,err);return err<1e-4;};
 bool ok=true;
 for(bool quick:{false,true})ok &=check(quick?"GELU quick":"GELU",ed_gelu_back(ctx,g,x,quick),[&](int i){double z=((float*)x->data)[i],v=((float*)g->data)[i];auto f=[&](double a){return quick?a/(1+std::exp(-1.702*a)):.5*a*(1+std::tanh(.7978845608*a*(1+.044715*a*a)));};return v*(f(z+1e-5)-f(z-1e-5))/2e-5;});
 ok &=check("norm",ed_norm_back(ctx,g,x,1e-5f),[&](int i){int base=i/4*4;double mx=0,mg=0,v=0,c=0;for(int j=base;j<base+4;j++){mx+=((float*)x->data)[j]/4.;mg+=((float*)g->data)[j]/4.;}for(int j=base;j<base+4;j++){double z=((float*)x->data)[j]-mx;v+=z*z/4;c+=z*((float*)g->data)[j]/4;}v+=1e-5;return (((float*)g->data)[i]-mg-(((float*)x->data)[i]-mx)*c/v)/std::sqrt(v);});
 auto *small=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2,3);
 ok &=check("concat slice",ed_concat_back(ctx,g,small,0,2),[&](int i){return (double)((float*)g->data)[i/2*4+i%2+2];});
 ok &=check("upscale",ed_upscale_back(ctx,g,small,GGML_SCALE_MODE_NEAREST),[&](int i){int j=i/2*4+i%2*2;return (double)((float*)g->data)[j]+((float*)g->data)[j+1];});
 ggml_free(ctx);return ok?0:1;
}
