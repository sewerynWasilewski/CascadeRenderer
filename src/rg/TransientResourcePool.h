#pragma once
#include <unordered_map>
#include <vector>
#include <functional>
#include <cassert>
#include "core/types.h"
#include "rhi/types.h"
#include "rhi/IRHIBackend.h"

struct AcquiredHandle {
  void*    handle;
  RHIUsage last_usage;
};

// Freelist pool for transient GPU resources. Sits below the render graph — the graph
// acquires handles at compile() and returns them at reset(). Handles are reused across
// frames as long as their type, descriptor, and memory type all match.
class TransientResourcePool {
public:
  void setBackend(IRHIBackend* backend) {
    mBackend = backend;
    mPendingRelease.assign(backend->getMaxFramesInFlight(), {});
  }

  AcquiredHandle tryAcquire(RHIResourceKind kind, u64 descHash, u32 memType) {
    auto it = mFreeList.find({kind, descHash, memType});
    if (it == mFreeList.end() || it->second.empty()) return {nullptr, RHI_USAGE_NONE};
    AcquiredHandle result = {it->second.back().handle, it->second.back().last_usage};
    it->second.pop_back();
    return result;
  }

  // handle isn't reused until frameSlot comes around again - by then beginFrame() has
  // already waited on that slot's fence, so the GPU work that last touched it is done.
  void release(RHIResourceKind kind, u64 descHash, u32 memType, void* handle, RHIUsage last_usage, u32 frameSlot) {
    mPendingRelease[frameSlot][{kind, descHash, memType}].push_back({handle, last_usage});
  }

  // For releasing a handle no GPU work has touched yet this frame (e.g. compile() called
  // again before reset(), reassigning a resource that was only ever tryAcquire()'d earlier
  // in this same frame) - safe to make available again immediately, no slot delay needed.
  void releaseImmediate(RHIResourceKind kind, u64 descHash, u32 memType, void* handle, RHIUsage last_usage) {
    mFreeList[{kind, descHash, memType}].push_back({handle, last_usage});
  }

  void promote(u32 frameSlot) {
    auto& pending = mPendingRelease[frameSlot];
    for (auto it = pending.begin(); it != pending.end(); ) {
      auto& dst = mFreeList[it->first];
      dst.insert(dst.end(), it->second.begin(), it->second.end());
      it = pending.erase(it);
    }
  }

  // Destroys all free handles for one memory type (mFreeList and anything still pending
  // release in any slot). Must be called before rebinding memory — vkBindImageMemory/
  // vkBindBufferMemory can only be called once per Vulkan object, so a pooled handle from
  // a previous frame carries a stale memory binding and cannot be reused at a new offset.
  // Returns the destroyed handles: the backend may hand their addresses to new objects.
  std::vector<void*> flushMemoryType(u32 memType) {
    assert(mBackend);
    std::vector<void*> destroyed;
    destroyMatching(mFreeList, memType, destroyed);
    for (auto& pending : mPendingRelease) destroyMatching(pending, memType, destroyed);
    return destroyed;
  }

  // Destroys all free handles, including anything still pending release. Call on shutdown
  // or when memory pressure requires eviction.
  void flush() {
    assert(mBackend);
    destroyAll(mFreeList);
    for (auto& pending : mPendingRelease) destroyAll(pending);
  }

private:
  struct PoolKey {
    RHIResourceKind kind;
    u64 descHash;
    u32 memType;
    bool operator==(const PoolKey& o) const {
      return kind == o.kind && descHash == o.descHash && memType == o.memType;
    }
  };
  struct PoolKeyHash {
    size_t operator()(const PoolKey& k) const {
      return k.kind ^ (k.descHash * 11400714819323198485ull) ^ ((u64)k.memType * 2654435761ull);
    }
  };

  struct Entry {
    void*    handle;
    RHIUsage last_usage;
  };

  using FreeMap = std::unordered_map<PoolKey, std::vector<Entry>, PoolKeyHash>;

  void destroyEntries(RHIResourceKind kind, const std::vector<Entry>& entries) {
    switch (kind) {
      case RHIResourceKind::RHI_RESOURCE_TEXTURE:
        for (auto& e : entries) mBackend->destroyImage(e.handle);
        break;
      case RHIResourceKind::RHI_RESOURCE_BUFFER:
        for (auto& e : entries) mBackend->destroyBuffer(e.handle);
        break;
    }
  }

  void destroyMatching(FreeMap& map, u32 memType, std::vector<void*>& destroyed) {
    for (auto it = map.begin(); it != map.end(); ) {
      if (it->first.memType == memType) {
        destroyEntries(it->first.kind, it->second);
        for (const auto& e : it->second) destroyed.push_back(e.handle);
        it = map.erase(it);
      } else {
        ++it;
      }
    }
  }

  void destroyAll(FreeMap& map) {
    for (auto& [key, entries] : map) destroyEntries(key.kind, entries);
    map.clear();
  }

  FreeMap mFreeList;
  std::vector<FreeMap> mPendingRelease; // indexed by frame slot
  IRHIBackend* mBackend = nullptr;
};
