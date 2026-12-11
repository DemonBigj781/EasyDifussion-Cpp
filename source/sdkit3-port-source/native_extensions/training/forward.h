#pragma once
#include "ggml.h"
// Smooth FP32 GELU expressed entirely through upstream public operations.
static inline struct ggml_tensor * ed_gelu_precise(struct ggml_context * ctx, struct ggml_tensor * x) {
    struct ggml_tensor * u=ggml_scale(ctx,ggml_mul(ctx,x,ggml_scale_bias(ctx,ggml_sqr(ctx,x),0.044715f,1.f)),0.7978845608f);
    return ggml_scale(ctx,ggml_mul(ctx,x,ggml_scale_bias(ctx,ggml_tanh(ctx,u),1.f,1.f)),0.5f);
}
