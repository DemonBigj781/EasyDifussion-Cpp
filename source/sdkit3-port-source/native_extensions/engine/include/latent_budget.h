#pragma once
#include "latent_tensor.h"
#include <memory>
#include <mutex>
namespace ed {
class LatentBudget {
 struct Account { std::mutex mutex; size_t used=0; size_t limit; explicit Account(size_t n):limit(n){} };
 std::shared_ptr<Account> account_;
public:
 explicit LatentBudget(size_t limit):account_(std::make_shared<Account>(limit)){}
 size_t used() const {std::lock_guard<std::mutex> lock(account_->mutex);return account_->used;}
 std::shared_ptr<const LatentTensor> capture(const ggml_tensor* t){
  if(!t)throw std::invalid_argument("Missing tensor");
  auto a=account_;size_t n=ggml_nbytes(t);
  {std::lock_guard<std::mutex> lock(a->mutex);if(n>a->limit-a->used)throw std::length_error("Cumulative latent budget exceeded");a->used+=n;}
  LatentTensor* snapshot;
  try {snapshot=new LatentTensor(LatentTensor::capture(t,n));}
  catch(...){std::lock_guard<std::mutex> lock(a->mutex);a->used-=n;throw;}
  return std::shared_ptr<const LatentTensor>(snapshot,[a,n](const LatentTensor* p){delete p;std::lock_guard<std::mutex> lock(a->mutex);a->used-=n;});
 }
};
}
