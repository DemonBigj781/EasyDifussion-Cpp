#include "ggml_fused_cpu_bridge.h"
#include "ggml-cpu.h"
#include <array>
#include <cstdio>
#include <memory>
using namespace ed::ggml_bridge;
static float scale_sum(const float* v, std::size_t n, const void* state) noexcept {
    return n == 2 ? (v[0] + v[1]) * *static_cast<const float*>(state) : -1.0f;
}
int main() {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
    if (!cpu) return 1;
    std::array<float,4> a{1,2,3,4}, b{2,4,6,8}, out{};
    const std::array<float,4> expected{6,12,18,24};
    float factor=2;
    const InputF32 args[]={{a.data(),a.size()},{b.data(),b.size()}};
    if (run_pointwise_f32(cpu.get(),4,args,2,scale_sum,&factor,out.data(),4)!=Status::ok ||
        out!=expected || a!=std::array<float,4>{1,2,3,4} || b!=std::array<float,4>{2,4,6,8}) return 2;
    factor=3;
    if (run_pointwise_f32(cpu.get(),4,args,2,scale_sum,&factor,a.data(),4)!=Status::ok ||
        a!=std::array<float,4>{9,18,27,36}) return 3;
    const InputF32 short_input[]={{a.data(),3},{b.data(),4}};
    if (run_pointwise_f32(cpu.get(),4,short_input,2,scale_sum,&factor,out.data(),4)!=Status::invalid_argument ||
        run_pointwise_f32(cpu.get(),4,args,2,scale_sum,&factor,out.data(),3)!=Status::invalid_argument ||
        run_pointwise_f32(cpu.get(),-1,args,2,scale_sum,&factor,out.data(),4)!=Status::invalid_argument ||
        run_pointwise_f32(cpu.get(),4,args,2,nullptr,&factor,out.data(),4)!=Status::invalid_argument ||
        out!=expected) return 4;
    std::puts("Fused CPU bridge: output parity, intact inputs, output aliasing, validation and repeat run passed.");
}
