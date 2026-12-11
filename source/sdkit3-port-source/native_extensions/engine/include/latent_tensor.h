#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <array>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cstring>
namespace ed {
// Owned host snapshot; never retains a borrowed backend tensor pointer.
struct LatentTensor {
 ggml_type type;
 std::array<int64_t, GGML_MAX_DIMS> shape;
 std::vector<uint8_t> bytes;
 static LatentTensor capture(const ggml_tensor* t,size_t limit) {
  if(!t || !ggml_is_contiguous(t)) throw std::invalid_argument("Expected contiguous latent tensor");
  const size_t n=ggml_nbytes(t);
  if(!n || n>limit) throw std::length_error("Latent exceeds snapshot budget");
  LatentTensor s; s.type=t->type;
  for(int i=0;i<GGML_MAX_DIMS;++i)s.shape[i]=t->ne[i];
  s.bytes.resize(n);
  if(t->buffer) ggml_backend_tensor_get(t,s.bytes.data(),0,n);
  else if(t->data) std::memcpy(s.bytes.data(),t->data,n);
  else throw std::invalid_argument("Unallocated latent");
  return s;
 }
 void restore(ggml_tensor* t) const {
  if(!t || t->type!=type || !ggml_is_contiguous(t) || ggml_nbytes(t)!=bytes.size()) throw std::invalid_argument("Latent layout mismatch");
  for(int i=0;i<GGML_MAX_DIMS;++i)if(t->ne[i]!=shape[i])throw std::invalid_argument("Latent shape mismatch");
  if(t->buffer)ggml_backend_tensor_set(t,bytes.data(),0,bytes.size());
  else if(t->data)std::memcpy(t->data,bytes.data(),bytes.size());
  else throw std::invalid_argument("Unallocated destination");
 }
};
}
