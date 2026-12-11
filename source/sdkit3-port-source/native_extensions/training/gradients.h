#pragma once
#include "group_norm.h"
static inline struct ggml_tensor * ed_norm_back(struct ggml_context * ctx, struct ggml_tensor * g, struct ggml_tensor * x, float eps) {
    struct ggml_tensor * rows = ggml_reshape_2d(ctx,ggml_cont(ctx,x),x->ne[0],ggml_nelements(x)/x->ne[0]);
    struct ggml_tensor * grads = ggml_reshape_2d(ctx,ggml_cont(ctx,g),x->ne[0],ggml_nelements(x)/x->ne[0]);
    return ggml_reshape(ctx,ed_norm_rows_back(ctx,grads,rows,eps),x);
}
static inline struct ggml_tensor * ed_gelu_back(struct ggml_context * ctx, struct ggml_tensor * g, struct ggml_tensor * x, bool quick) {
    struct ggml_tensor * d;
    if (quick) {
        struct ggml_tensor * kx=ggml_scale(ctx,x,1.702f);
        struct ggml_tensor * s=ggml_sigmoid(ctx,kx);
        d=ggml_add(ctx,s,ggml_mul(ctx,kx,ggml_mul(ctx,s,ggml_scale_bias(ctx,s,-1.f,1.f))));
    } else {
        struct ggml_tensor * x2=ggml_sqr(ctx,x);
        struct ggml_tensor * t=ggml_tanh(ctx,ggml_scale(ctx,ggml_mul(ctx,x,ggml_scale_bias(ctx,x2,0.044715f,1.f)),0.7978845608f));
        struct ggml_tensor * du=ggml_scale_bias(ctx,x2,0.7978845608f*3.f*0.044715f,0.7978845608f);
        d=ggml_scale(ctx,ggml_add(ctx,ggml_scale_bias(ctx,t,1.f,1.f),ggml_mul(ctx,x,ggml_mul(ctx,ggml_scale_bias(ctx,ggml_sqr(ctx,t),-1.f,1.f),du))),0.5f);
    }
    return ggml_mul(ctx,g,d);
}

static inline struct ggml_tensor * ed_concat_back(struct ggml_context * ctx, struct ggml_tensor * grad, struct ggml_tensor * input, int dim, int64_t offset) {
    GGML_ASSERT(dim >= 0 && dim < GGML_MAX_DIMS);
    grad=ggml_cont(ctx,grad);
    return ggml_cont(ctx,ggml_view_4d(ctx,grad,input->ne[0],input->ne[1],input->ne[2],input->ne[3],grad->nb[1],grad->nb[2],grad->nb[3],offset*grad->nb[dim]));
}
static inline struct ggml_tensor * ed_upscale_back(struct ggml_context * ctx, struct ggml_tensor * grad, struct ggml_tensor * input, int mode) {
    GGML_ASSERT(mode == GGML_SCALE_MODE_NEAREST);
    GGML_ASSERT(grad->ne[2]==input->ne[2] && grad->ne[3]==input->ne[3]);
    GGML_ASSERT(grad->ne[0]%input->ne[0]==0 && grad->ne[1]%input->ne[1]==0);
    int64_t sx=grad->ne[0]/input->ne[0],sy=grad->ne[1]/input->ne[1];
    GGML_ASSERT(sx>0 && sy>0 && sx<=INT32_MAX && sy<=INT32_MAX);
    return ggml_scale(ctx,ggml_pool_2d(ctx,ggml_cont(ctx,grad),GGML_OP_POOL_AVG,(int)sx,(int)sy,(int)sx,(int)sy,0,0),(float)sx*(float)sy);
}
