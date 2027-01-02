#pragma once
#include <vector>
#include <memory>
#include <cassert>
#include <functional>
#include <unordered_map>
#include <numeric>
#include <algorithm>
#include <cstdio>
#include <variant>

#include "RGTypes.h"
#include "RGData.h"
#include "RGPass.h"
#include "TransientResourcePool.h"
#include "rhi/IRHIBackend.h"

struct RGPassTiming {
  const char* name;
  float       gpuTimeMs;
};

// Live snapshot of one resource's placement, for runtime visualization (see dumpJSON()
// for the on-disk equivalent consumed by scripts/visualize_memory.py).
struct RGResourceSnapshot {
  const char*     name;
  RHIResourceKind kind;
  RGResourceType  type;
  RHIMemoryType   memory_type;
  u32             first_pass;
  u32             last_pass;
  u64             offset;    // physical_range.offset - 0 for external/persistent resources
  u64             size;      // physical_range.size   - 0 for external/persistent resources
  u64             byte_size; // what the backend actually allocated - set for any live GPU handle
};

class RenderGraph {
  friend class RGResources;
public:
  RenderGraph() = default;
  ~RenderGraph() { if (mBackend) destroy(); }
  RenderGraph(const RenderGraph&) = delete;
  RenderGraph(RenderGraph&&) noexcept = delete;

  void setBackend(IRHIBackend* backend) { mBackend = backend; mResourcePool.setBackend(backend); }

  RenderGraph& operator=(const RenderGraph&) = delete;
  RenderGraph& operator=(RenderGraph&&) noexcept = delete;

  class PassBuilder {
    friend class RenderGraph;
  public:
    PassBuilder() = delete;
    PassBuilder(const PassBuilder&) = delete;
    PassBuilder(PassBuilder&&) noexcept = delete;

    PassBuilder& operator=(const PassBuilder&) = delete;
    PassBuilder& operator=(PassBuilder&&) noexcept = delete;

    RGResourceHandle write(RGResourceHandle handle, RHIUsage usage);
    RGResourceHandle read(RGResourceHandle handle, RHIUsage usage);

    void setRenderArea(RHIRect rect);

  private:
    PassBuilder(RenderGraph& rg, u32 passId)
      : mRG(rg), mPassId(passId) {}

    RenderGraph& mRG;
    u32          mPassId;
  };

  RGResourceHandle createImage(const char* name, RHIMemoryType memoryType, RHITextureDesc desc)  { return createImpl(name, memoryType, desc); }
  RGResourceHandle createBuffer(const char* name, RHIMemoryType memoryType, RHIBufferDesc desc)   { return createImpl(name, memoryType, desc); }

  RGResourceHandle createPersistentImage(const char* name, RHIMemoryType memoryType, RHITextureDesc desc) { return createPersistentImpl(name, memoryType, desc); }
  RGResourceHandle createPersistentBuffer(const char* name, RHIMemoryType memoryType, RHIBufferDesc desc) { return createPersistentImpl(name, memoryType, desc); }

  RGResourceHandle importImage(const char* name, RHIMemoryType memoryType, RHITextureDesc desc, void* gpuHandle, RHIUsage initialUsage = RHI_USAGE_NONE) { return importImpl(name, memoryType, desc, gpuHandle, initialUsage); }
  RGResourceHandle importBuffer(const char* name, RHIMemoryType memoryType, RHIBufferDesc desc, void* gpuHandle, RHIUsage initialUsage = RHI_USAGE_NONE) { return importImpl(name, memoryType, desc, gpuHandle, initialUsage); }

  template<typename Setup, typename Execute>
  RGPassHandle addPass(const char* name, RGPassFlags flags, Setup&& setup, Execute&& exec); 
  
  bool isValid(RGResourceHandle handle) const; 

#ifdef RG_ENABLE_TESTS
  const std::vector<u32>& sortedPasses()   const { return mSortedPasses; }
  const std::vector<RGEdge>& edges()       const { return mEdges; }
  const std::vector<RGBarrier>& barriers() const { return mBarriers; }
  const std::vector<RGResourceData>& resources() const { return mResources; }
  const std::vector<void*>& gpuHandles()   const { return mGPUHandles; }
  const std::vector<RGPassData>& passes()  const { return mPasses; }
#endif

  void compile(); 

  // TO DO #5, #23: offline placement pass - runs after compile().
  // 1. Compute planHash over (resource_id, size, alignment, first_pass, last_pass) using mGPUHandles
  //    via mBackend->getMemoryRequirements() - early-return if hash matches cached value
  // 2. Group transient resources by RHIMemoryType
  // 3. Per group: simulate lifetimes with internal free list, assign offsets, compute totalBytes
  void plan();
  void allocate(); 
  void execute(void* cmdBuf);
  void dumpJSON(const char* path) const;
  bool empty() const { return mResources.empty() && mPasses.empty(); }
  void reset();
  void destroy();

  // GPU timestamp profiling (two queries per pass) - see RenderGraph::execute() for how
  // results get read back a frame late. passTimings() reflects the PREVIOUS frame's passes
  // until profiling has been running for at least one full frame.
  void setProfilingEnabled(bool enabled) { mProfilingEnabled = enabled; }
  bool profilingEnabled() const { return mProfilingEnabled; }
  const std::vector<RGPassTiming>& passTimings() const { return mPassTimings; }

  // Live counterpart to dumpJSON()'s "resources" array - for an in-app memory layout
  // visualization instead of the offline scripts/visualize_memory.py.
  std::vector<RGResourceSnapshot> resourceSnapshot() const;
  u64 memoryPoolSize(u32 memType) const { return mMemoryPools[memType].size; }

private:
  // Scratch types/buffers reused across plan() calls (per RHIMemoryType) instead of being
  // reallocated every call - plan() runs every frame on essentially the same working set size.
  struct RGFreeRange { u64 offset; u64 size; };
  std::vector<u32>         mPlanSorted;
  std::vector<u32>         mPlanActive;
  std::vector<u32>         mPlanToExpire;
  std::vector<RGFreeRange> mPlanFreeList;

  // Per-frame
  std::vector<RGPassData>                     mPasses;
  std::vector<u32>                            mSortedPasses;
  std::vector<RGResourceData>                 mResources;
  std::vector<RGResourceUsage>                mUsages;
  std::vector<RGEdge>                         mEdges;
  std::vector<RGBarrier>                      mBarriers;
  std::vector<RGPassExecute*>                 mExecutors;  // non-owning - owned by mPassArena
  std::vector<void*>                          mGPUHandles;  // parallel to mResources
  std::vector<RHIUsage>                       mLastUsages;  // last GPU state per handle
  std::vector<bool>                           mNeedsBind;   // true: compile() created a fresh handle this frame, not yet bound
  bool                                        mCompiled = false;
  u32                                         mEpoch    = 0; // detects cross-frame handle reuse

  // Persistent (survive reset, freed in destroy)
  std::array<RHIMemoryBlock, MAX_RHI_MEMORY_TYPE_INDEX + 1> mMemoryPools = {};

  // Pooled handles keep their binding across frames, so this outlives reset().
  struct BoundRange { u32 block_id; u64 offset; };
  std::unordered_map<void*, BoundRange> mBoundRanges;

  std::array<u64,  MAX_RHI_MEMORY_TYPE_INDEX + 1> mPlannedPoolSizes        = {};
  std::array<u64,  MAX_RHI_MEMORY_TYPE_INDEX + 1> mPlanHashes       = {};
  std::array<bool, MAX_RHI_MEMORY_TYPE_INDEX + 1> mShouldReallocate = {};

  IRHIBackend*          mBackend = nullptr;
  TransientResourcePool mResourcePool;
  RGPassArena           mPassArena; // owns the RGPassExecute instances mExecutors points to

  bool                      mProfilingEnabled  = false;
  void*                     mQueryPool         = nullptr;
  u32                       mQueryPoolCapacity = 0; // total queries across all slots
  u32                       mQueriesPerSlot    = 0; // 2x the pass count the pool was sized for
  std::vector<std::vector<const char*>> mLastQueryPassNamesPerSlot; // indexed by frame slot
  std::vector<RGPassTiming> mPassTimings;

  struct RGPersistentEntry {
    void*           handle;
    RHIResourceKind kind;
    RHIResourceDesc desc;
  };

  std::unordered_map<std::string, RGPersistentEntry> mPersistentResources;

  RGResourceHandle createImpl(const char* name, RHIMemoryType memoryType, RHIResourceDesc desc);
  RGResourceHandle createPersistentImpl(const char* name, RHIMemoryType memoryType, RHIResourceDesc desc);
  RGResourceHandle importImpl(const char* name, RHIMemoryType memoryType, RHIResourceDesc desc, void* gpuHandle, RHIUsage initialUsage);

  inline u32 registerResource(const char* name, RHIMemoryType memoryType, RGResourceType resType, RHIResourceDesc desc);

  inline void destroyRHIHandle(u32 resIndex); 
  inline void createRHIHandle(u32 resIndex);

  inline void destroyRHIHandle(RHIResourceKind kind, void* handle);
  inline void* createRHIHandle(RHIResourceKind kind, RHIResourceDesc desc);

  inline bool isTransientInMemType(u32 resIndex, u32 memType) const;
  bool verifyBindingsMatchPlan(u32 memType) const;
  void reassignPooledHandles(u32 memType, const std::vector<RHIUsage>& firstUsageOf, const std::vector<bool>& firstIsWriteOf);
  void syncEntryBarrier(u32 resIndex, RHIUsage firstUsage, bool firstIsWrite);

  u32  beginProfiling(void* cmdBuf, u32 passCount);
  void endProfiling(u32 passCount);
};

// Read-only resource accessor passed into execute callbacks. Passes retrieve their concrete
// resource objects through this without touching graph internals directly.
class RGResources {
  friend class RenderGraph;
public:
  RGResources() = delete;
  RGResources(const RGResources&) = delete;
  RGResources(RGResources&&) noexcept = delete;
  ~RGResources() = default;

  RGResources& operator=(const RGResources&) = delete;
  RGResources& operator=(RGResources&&) noexcept = delete;

  void* get(RGResourceHandle handle);
  IRHIBackend* getBackend();

private:
  explicit RGResources(RenderGraph& rg) : mRG(rg) {}
  RenderGraph& mRG;
};


#include "RenderGraph.tpp"