#pragma once
#include "ggml.h"
static inline struct ggml_tensor * ed_norm_rows_back(struct ggml_context * ctx, struct ggml_tensor * g, struct ggml_tensor * x, float eps) {
    struct ggml_tensor * centered=ggml_sub(ctx,x,ggml_repeat(ctx,ggml_mean(ctx,x),x));
    struct ggml_tensor * stddev=ggml_sqrt(ctx,ggml_scale_bias(ctx,ggml_mean(ctx,ggml_sqr(ctx,centered)),1.0f,eps));
    struct ggml_tensor * norm=ggml_div(ctx,centered,ggml_repeat(ctx,stddev,centered));
    struct ggml_tensor * dx=ggml_sub(ctx,ggml_sub(ctx,g,ggml_repeat(ctx,ggml_mean(ctx,g),g)),ggml_mul(ctx,norm,ggml_repeat(ctx,ggml_mean(ctx,ggml_mul(ctx,g,norm)),norm)));
    dx=ggml_div(ctx,dx,ggml_repeat(ctx,stddev,dx));
    return dx;
}
static inline struct ggml_tensor * ed_group_norm_back(struct ggml_context * ctx, struct ggml_tensor * grad, struct ggml_tensor * input, int groups, float eps) {
    GGML_ASSERT(ggml_are_same_shape(grad,input));
    GGML_ASSERT(groups > 0 && groups <= input->ne[2]);
    GGML_ASSERT(input->type == GGML_TYPE_F32 && grad->type == GGML_TYPE_F32);
    input = ggml_cont(ctx,input); grad = ggml_cont(ctx,grad);
    const int64_t channels = (input->ne[2]+groups-1)/groups;
    struct ggml_tensor * result = NULL;
    for (int64_t start=0; start<input->ne[2]; start+=channels) {
        const int64_t n = channels < input->ne[2]-start ? channels : input->ne[2]-start;
        const int64_t width = input->ne[0]*input->ne[1]*n;
        struct ggml_tensor * x = ggml_view_4d(ctx,input,input->ne[0],input->ne[1],n,input->ne[3],input->nb[1],input->nb[2],input->nb[3],start*input->nb[2]);
        struct ggml_tensor * g = ggml_view_4d(ctx,grad,grad->ne[0],grad->ne[1],n,grad->ne[3],grad->nb[1],grad->nb[2],grad->nb[3],start*grad->nb[2]);
        x=ggml_reshape_2d(ctx,ggml_cont(ctx,x),width,input->ne[3]);
        g=ggml_reshape_2d(ctx,ggml_cont(ctx,g),width,input->ne[3]);
        struct ggml_tensor * dx=ed_norm_rows_back(ctx,g,x,eps);
        dx=ggml_reshape_4d(ctx,dx,input->ne[0],input->ne[1],n,input->ne[3]);
        result=result ? ggml_concat(ctx,result,dx,2) : dx;
    }
    return result;
}
