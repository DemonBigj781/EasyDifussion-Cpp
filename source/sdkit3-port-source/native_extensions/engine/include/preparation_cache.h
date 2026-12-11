#pragma once
#include <vector>
#include <string>
#include <memory>
#include <mutex>
#include <stdexcept>
namespace ed {
// Request-local immutable checkpoints. Keys must include all input/model/settings identities.
template<class State> class PreparationCache {
public:
 using Snapshot=std::shared_ptr<const State>;
 struct Step { std::string identity; };
 template<class Apply> Snapshot prepare(const std::string& input_key, Snapshot input,
 const std::vector<Step>& steps, Apply apply) {
  std::lock_guard<std::mutex> lock(mutex_);
  if(!input || input_key.empty()) throw std::invalid_argument("Missing input identity");
  for(const auto& s:steps) if(s.identity.empty()) throw std::invalid_argument("Missing modifier identity");
  size_t prefix=0;
  if(input_key==root_) while(prefix<steps.size() && prefix<entries_.size() &&
    steps[prefix].identity==entries_[prefix].identity) ++prefix;
  std::vector<Entry> next;
  next.insert(next.end(),entries_.begin(),entries_.begin()+prefix);
  Snapshot current=prefix?next.back().state:input;
  for(size_t i=prefix;i<steps.size();++i) {
   current=apply(steps[i],current);
   if(!current) throw std::runtime_error("Modifier returned no checkpoint");
   next.push_back({steps[i].identity,current});
  }
  root_=input_key;entries_.swap(next);return current;
 }
 void clear(){std::lock_guard<std::mutex> lock(mutex_);entries_.clear();root_.clear();}
private:
 struct Entry {std::string identity;Snapshot state;};
 std::mutex mutex_;std::string root_;std::vector<Entry> entries_;
};
}
