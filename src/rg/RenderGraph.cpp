#include "RenderGraph.h"
#include "core/algorithm.h"
#include <utility>

static constexpr float kMemorySlackMul = 1.5f;

// A cleared color/depth attachment discards its contents, so it starts from UNDEFINED.
static RHIUsage entryStateFor(RHIUsage handleLastUsage, RHIUsage firstUsage, bool firstIsWrite) {
  const bool isFreshClearedAttachment =
    firstIsWrite && (firstUsage & (RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_DEPTH_ATTACHMENT)) != 0;
  return isFreshClearedAttachment ? RHI_USAGE_NONE : handleLastUsage;
}

namespace {

// (resource_id, version) -> pass_id entry, used by RenderGraph::compile() step 1 to find
// write/read matches for an (resource_id, version) key via sort + binary search instead of
// a hash map.
struct KeyedPass { u64 key; u32 pass_id; };

// At most one writer exists per key (version only increments on write), so `writers` has
// unique keys; returns its index in `writers`, or -1 if this version was never written.
long findWriterIdx(const std::vector<KeyedPass>& writers, u64 key) {
  auto it = std::lower_bound(writers.begin(), writers.end(), key,
    [](const KeyedPass& e, u64 k) { return e.key < k; });
  return (it != writers.end() && it->key == key) ? static_cast<long>(it - writers.begin()) : -1;
}

// `readers` may hold several entries for the same key (multiple readers of one version).
std::pair<std::vector<KeyedPass>::const_iterator, std::vector<KeyedPass>::const_iterator>
readersOfKey(const std::vector<KeyedPass>& readers, u64 key) {
  auto lo = std::lower_bound(readers.begin(), readers.end(), key,
    [](const KeyedPass& e, u64 k) { return e.key < k; });
  auto hi = std::upper_bound(readers.begin(), readers.end(), key,
    [](u64 k, const KeyedPass& e) { return k < e.key; });
  return { lo, hi };
}

} // namespace

RGResourceHandle RenderGraph::PassBuilder::write(RGResourceHandle handle, RHIUsage usage) {
  assert(handle.valid());
  assert(handle.epoch == mRG.mEpoch        && "stale handle: used across reset()");
  assert(handle.id < mRG.mResources.size() && "stale handle: id out of range");
  // Feedback loops (read+write or write+write of the same resource in one pass) are unsupported.
  // Split into two passes with an intermediate transient resource instead.
  const u32 first = mRG.mPasses[mPassId].first_usage;
  const u32 end   = static_cast<u32>(mRG.mUsages.size());
  for (u32 i = first; i < end; i++)
    assert(mRG.mUsages[i].resource_id != handle.id && "feedback loop: resource used twice in one pass");
  RGResourceData& res = mRG.mResources[handle.id];
  res.queue_mask |= rhi_queue_bit(mRG.mPasses[mPassId].queue);
  res.version++;
  mRG.mUsages.push_back({ mPassId, handle.id, res.version, usage, true });
  return RGResourceHandle{ handle.id, res.version, handle.epoch };
}

RGResourceHandle RenderGraph::PassBuilder::read(RGResourceHandle handle, RHIUsage usage) {
  assert(handle.valid());
  assert(handle.epoch == mRG.mEpoch        && "stale handle: used across reset()");
  assert(handle.id < mRG.mResources.size() && "stale handle: id out of range");
  // Catch write-then-read feedback loop regardless of declaration order.
  const u32 first = mRG.mPasses[mPassId].first_usage;
  const u32 end   = static_cast<u32>(mRG.mUsages.size());
  for (u32 i = first; i < end; i++)
    assert(!(mRG.mUsages[i].resource_id == handle.id && mRG.mUsages[i].is_write)
            && "feedback loop: cannot read a resource already written in this pass");
  RGResourceData& res = mRG.mResources[handle.id];
  res.queue_mask |= rhi_queue_bit(mRG.mPasses[mPassId].queue);
  mRG.mUsages.push_back({ mPassId, handle.id, handle.version, usage, false });
  return handle;
}

void RenderGraph::PassBuilder::setRenderArea(RHIRect rect) {
  mRG.mPasses[mPassId].render_area     = rect;
  mRG.mPasses[mPassId].has_render_area = true;
}

RGResourceHandle RenderGraph::createImpl(const char* name, RHIMemoryType memoryType, RHIResourceDesc desc){
  const u32 id = registerResource(name, memoryType, RG_RESOURCE_TRANSIENT, desc);

  return RGResourceHandle{ id, 0, mEpoch };
}

RGResourceHandle RenderGraph::createPersistentImpl(const char* name, RHIMemoryType memoryType, RHIResourceDesc desc) {
  const RHIResourceKind kind = rhi_kind_of(desc);
  auto it = mPersistentResources.find(name);

  void* handle = (it != mPersistentResources.end()) ?
          it->second.handle : createRHIHandle(kind, desc);

  const u32 id = registerResource(name, memoryType, RG_RESOURCE_PERSISTENT, desc);
  mGPUHandles[id] = handle;
  if (it == mPersistentResources.end())
    mPersistentResources.emplace(name, RGPersistentEntry{handle, kind, desc});

  return RGResourceHandle{ id, 0, mEpoch };
}

RGResourceHandle RenderGraph::importImpl(const char* name, RHIMemoryType memoryType, RHIResourceDesc desc, void* gpuHandle, RHIUsage initialUsage) {
  assert(gpuHandle != nullptr && "import: gpuHandle must not be null");
  const u32 id = registerResource(name, memoryType, RG_RESOURCE_EXTERNAL, desc);
  mGPUHandles[id] = gpuHandle;
  mLastUsages[id] = initialUsage; // trust the caller - no entry barrier if the first pass declares this same usage
  return RGResourceHandle{ id, 0, mEpoch };
}

inline u32 RenderGraph::registerResource(const char* name, RHIMemoryType memoryType, RGResourceType resType, RHIResourceDesc desc) {
  const u32 id = static_cast<u32>(mResources.size());

  RGResourceData res{};
  res.name           = name;
  res.kind           = rhi_kind_of(desc);
  res.type           = resType;
  res.memory_type    = memoryType;
  res.desc           = desc;
  res.desc_hash      = std::visit([](auto&& d) { return fnv1a(&d, sizeof(d)); }, desc);
  res.version        = 0;
  res.first_pass     = RG_INVALID_ID;
  res.last_pass      = RG_INVALID_ID;
  res.queue_mask     = 0;
  res.physical_range = RGMemoryRange{};
  mResources.push_back(res);

  mGPUHandles.push_back(nullptr);
  mLastUsages.push_back(RHI_USAGE_NONE);
  mNeedsBind.push_back(false);

  return id; 
}

// TO DO: change to a RHIImageHandle RHIBufferHandle variant
void* RGResources::get(RGResourceHandle handle) {
  assert(handle.valid()                                             && "invalid handle");
  assert(handle.epoch == mRG.mEpoch                                && "stale handle: used across reset()");
  assert(handle.id < mRG.mResources.size()                         && "stale handle: id out of range");
  assert(mRG.mResources[handle.id].first_pass != RG_INVALID_ID     && "resource was culled this frame");
  return mRG.mGPUHandles[handle.id];
}

IRHIBackend* RGResources::getBackend() { 
  assert(mRG.mBackend && "Backend Is not set");
  return mRG.mBackend;
}

bool RenderGraph::isValid(RGResourceHandle handle) const {
  if (!handle.valid()) return false;
  assert(handle.epoch == mEpoch        && "stale handle: used across reset()");
  assert(handle.id < mResources.size() && "stale handle: id out of range");
  return mResources[handle.id].version == handle.version;
}

void RenderGraph::compile() {
  // Reset per-resource lifetime fields so repeated compile() calls produce correct results.
  for (auto& r : mResources) {
    r.first_pass = RG_INVALID_ID;
    r.last_pass  = RG_INVALID_ID;
  }
  mEdges.clear();
  mSortedPasses.clear();
  mBarriers.clear();

  // 1. Build mEdges from matching (resource_id, version) write -> read pairs.
  {
    mEdges.reserve(mUsages.size());

    // Flat (key, pass_id) entries per write/read usage, sorted by key = (resource_id, version) -
    // same sort + linear-scan/binary-search pattern step 6 already uses, instead of hash maps
    // rebuilt from scratch (heap buckets, hashing cost) every frame. At most one writer exists
    // per key since version only increments on write, so `writers` has unique keys.
    std::vector<KeyedPass> writers;
    std::vector<KeyedPass> readers;
    writers.reserve(mUsages.size());
    readers.reserve(mUsages.size());
    for (const auto& u : mUsages) {
      const u64 key = (u64)u.resource_id << 32 | u.version;
      if (u.is_write) writers.push_back({ key, u.pass_id });
      else            readers.push_back({ key, u.pass_id });
    }
    const auto byKey = [](const KeyedPass& a, const KeyedPass& b) { return a.key < b.key; };
    std::sort(writers.begin(), writers.end(), byKey);
    std::sort(readers.begin(), readers.end(), byKey);

    std::vector<bool> consumed(writers.size(), false); // writer has a WAW or RAW successor in-graph

    for (const auto& u : mUsages) {
      if (u.is_write) {
        if (u.version == 0) continue;

        const u64 prevKey = (u64)u.resource_id << 32 | (u.version - 1);

        // Write After Read Edge
        const auto [rlo, rhi] = readersOfKey(readers, prevKey);
        for (auto rit = rlo; rit != rhi; ++rit) {
          if (rit->pass_id != u.pass_id)
            mEdges.push_back({ rit->pass_id, u.pass_id, u.resource_id, u.version });
        }

        // Write After Write Edge
        const long wIdx = findWriterIdx(writers, prevKey);
        if (wIdx >= 0) {
          mEdges.push_back({ writers[wIdx].pass_id, u.pass_id, u.resource_id, u.version });
          consumed[wIdx] = true;
        }
      } else {
        // Read After Write Edge
        const u64 key = (u64)u.resource_id << 32 | u.version;
        const long wIdx = findWriterIdx(writers, key);
        if (wIdx >= 0) {
          mEdges.push_back({ writers[wIdx].pass_id, u.pass_id, u.resource_id, u.version });
          consumed[wIdx] = true;
        }
      }
    }

    // Terminal writes (no in-graph reader)
    for (size_t i = 0; i < writers.size(); i++) {
      if (!consumed[i])
        mEdges.push_back({ writers[i].pass_id, RG_INVALID_ID,
          static_cast<u32>(writers[i].key >> 32), static_cast<u32>(writers[i].key) });
    }
  }

  // 2. Topological sort - assign global_index to each pass, populate mSortedPasses
  // O(V*E) flat edge scan instead of O(V+E) adjacency list - at render graph scale
  // (~50 passes, ~200 edges) the difference is ~10k vs ~250 ops; not worth the allocations.
  {
    const u32 passCount = static_cast<u32>(mPasses.size());
    std::vector<u32> indegree(passCount, 0);

    for (const RGEdge& edge : mEdges) {
      if (edge.to_pass != RG_INVALID_ID)
        indegree[edge.to_pass]++;
    }

    std::vector<u32> queue;
    queue.reserve(passCount);
    mSortedPasses.reserve(passCount);

    for (u32 i = 0; i < passCount; i++) {
      if (indegree[i] == 0)
        queue.push_back(i);
    }

    for (size_t qi = 0; qi < queue.size(); qi++) {
      const u32 passId = queue[qi];
      mPasses[passId].global_index = static_cast<u32>(mSortedPasses.size());
      mSortedPasses.push_back(passId);

      for (const RGEdge& edge : mEdges) {
        if (edge.from_pass == passId && edge.to_pass != RG_INVALID_ID) {
          if (--indegree[edge.to_pass] == 0)
            queue.push_back(edge.to_pass);
        }
      }
    }
  }

  // 3. Dead-pass culling — must come before first_pass/last_pass so culled passes
  // don't pollute resource lifetimes and orphan GPU handles.
  // O(E + P)
  {
    for (const RGEdge& edge : mEdges) {
      if (edge.to_pass != RG_INVALID_ID || mResources[edge.resource_id].type == RG_RESOURCE_EXTERNAL)
        mPasses[edge.from_pass].ref_count++;
    }
    // Mark culled passes by resetting their global_index to RG_INVALID_ID.
    for (u32 passId : mSortedPasses) {
      if (mPasses[passId].ref_count == 0 && !(mPasses[passId].flags & RG_PASS_NEVER_CULL))
        mPasses[passId].global_index = RG_INVALID_ID;
    }
    mSortedPasses.erase(
      std::remove_if(mSortedPasses.begin(), mSortedPasses.end(),
        [&](u32 id) { return mPasses[id].global_index == RG_INVALID_ID; }),
      mSortedPasses.end()
    );
    // Re-assign global_index to reflect the post-culling order used by execute() and barriers.
    for (u32 i = 0; i < static_cast<u32>(mSortedPasses.size()); i++)
      mPasses[mSortedPasses[i]].global_index = i;
  }

  // 4. Fill first_pass / last_pass using post-culling global_index.
  // Culled passes have global_index == RG_INVALID_ID and are automatically skipped,
  // so resources used only by culled passes stay at RG_INVALID_ID and are skipped
  // by step 5 (no GPU handle created) and plan() (no placement computed).
  // O(U)
  for (size_t i = 0; i < mUsages.size(); i++) {
    const u32 gidx = mPasses[mUsages[i].pass_id].global_index;
    if (gidx == RG_INVALID_ID) continue;
    RGResourceData& res = mResources[mUsages[i].resource_id];
    if (res.first_pass == RG_INVALID_ID || gidx < res.first_pass) res.first_pass = gidx;
    if (res.last_pass  == RG_INVALID_ID || gidx > res.last_pass)  res.last_pass  = gidx;
  }

  // 5. Create unbound backend resources (no memory bound yet).
  // Skip resources never referenced by any live pass (first_pass == RG_INVALID_ID) —
  // allocating handles for them is wasteful and leaves physical_range in an undefined state.
  // Release any handle from a previous compile() call before acquiring a new one —
  // compile() may be called multiple times without reset() in between (e.g. late pass added).
  assert(mBackend);
  mResourcePool.promote(mBackend->getCurrentFrameIndex());
  for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++) {
    if (mResources[i].type       != RG_RESOURCE_TRANSIENT) continue;
    if (mResources[i].first_pass == RG_INVALID_ID)         continue;
    const u32 memType = static_cast<u32>(mResources[i].memory_type);
    if (mGPUHandles[i])
      mResourcePool.releaseImmediate(mResources[i].kind, mResources[i].desc_hash, memType, mGPUHandles[i], mLastUsages[i]);
    const AcquiredHandle acquired = mResourcePool.tryAcquire(mResources[i].kind, mResources[i].desc_hash, memType);
    if (acquired.handle) {
      mGPUHandles[i] = acquired.handle;
      mLastUsages[i] = acquired.last_usage;
      mNeedsBind[i] = false;
    } else {
      createRHIHandle(i);
      mLastUsages[i] = RHI_USAGE_NONE;
      mNeedsBind[i] = true;
    }
  }
  
  // 6. Generate mBarriers from usage transitions
  {
    // O(U): precompute the sort key once per usage so the O(U log U) sort below compares
    // flat same-struct reads instead of chasing through mUsages then mPasses on every comparison.
    struct SortKey { u32 resource_id; u32 global_index; u32 usage_idx; };
    std::vector<SortKey> keys;
    keys.reserve(mUsages.size());
    for (u32 i = 0; i < static_cast<u32>(mUsages.size()); i++) {
      const u32 gidx = mPasses[mUsages[i].pass_id].global_index;
      // exclude usages from culled passes
      if (gidx != RG_INVALID_ID)
        keys.push_back({ mUsages[i].resource_id, gidx, i });
    }
    // Sort by (resource_id, global_index). Feedback loops are blocked in PassBuilder::read/write,
    // so each resource appears at most once per pass — global_index values within one resource
    // group are always distinct and the sort is fully determined.
    std::sort(keys.begin(), keys.end(), [](const SortKey& a, const SortKey& b) {
      if (a.resource_id != b.resource_id) return a.resource_id < b.resource_id;
      return a.global_index < b.global_index;
    });

    std::vector<u32> order;
    order.reserve(keys.size());
    for (const SortKey& k : keys) order.push_back(k.usage_idx);

    // Emit barrier from UNDEFINED (RHI_USAGE_NONE) into the first recorded usage per resource. - Covers freshly created handles
    {
      u32 prevResourceId = RG_INVALID_ID;
      for (u32 idx : order) {
        const RGResourceUsage& u = mUsages[idx];
        if (u.resource_id == prevResourceId) continue;
        prevResourceId = u.resource_id;

        // beginPass() always clears every color/depth attachment on load (see VkRHIBackend::
        // beginPass), so whatever this resource held before this frame is about to be fully
        // discarded - treat the entry state as UNDEFINED rather than carrying over a stale
        // layout from last frame's final usage (e.g. still-SAMPLED_TEXTURE from being read by
        // the previous frame's last pass). A preserving transition into a cleared attachment
        // let stale GPU-side compression metadata survive the clear on tile-based hardware,
        // showing up as a flickering grid of corrupted blocks over geometry.
        const RHIUsage entryState = entryStateFor(mLastUsages[u.resource_id], u.usage, u.is_write);
        if (entryState == u.usage) continue;
        mBarriers.push_back({
          u.resource_id,
          static_cast<u32>(entryState),
          static_cast<u32>(u.usage),
          RG_INVALID_ID,
          mPasses[u.pass_id].global_index,
          RHI_BARRIER_TRANSITION
        });
      }
    }

    // O(U) linear walk over consecutive pairs
    for (size_t i = 0; i + 1 < order.size(); i++) {
      const RGResourceUsage& curr = mUsages[order[i]];
      const RGResourceUsage& next = mUsages[order[i + 1]];

      if (curr.resource_id != next.resource_id) continue;
      assert((curr.usage & RHI_USAGE_PRESENT_SRC) == 0 && "RHI_USAGE_PRESENT_SRC must be the last usage of a resource");
      if (!curr.is_write && !next.is_write && curr.usage == next.usage) continue;

      mBarriers.push_back({
        curr.resource_id,
        static_cast<u32>(curr.usage),
        static_cast<u32>(next.usage),
        mPasses[curr.pass_id].global_index,
        mPasses[next.pass_id].global_index,
        RHI_BARRIER_TRANSITION
      });
    }
  }
  mCompiled = true;
}

// TO DO #5, #23: offline placement pass - runs after compile().
// 1. Compute planHash over (resource_id, size, alignment, first_pass, last_pass) using mGPUHandles
//    via mBackend->getMemoryRequirements() - early-return if hash matches cached value
// 2. Group transient resources by RHIMemoryType
// 3. Per group: simulate lifetimes with internal free list, assign offsets, compute totalBytes
void RenderGraph::plan() {
  assert(mBackend);

  struct PlanKey { u32 resource_id, first_pass, last_pass; u64 size, alignment; };

  auto align_up = [](u64 value, u64 alignment) -> u64 {
    return (value + alignment - 1) & ~(alignment - 1);
  };

  std::vector<u64> planned_offsets(mResources.size(), 0);
  std::vector<u64> planned_sizes(mResources.size(), 0);

  // Run free-list simulation independently per RHIMemoryType
  for (u32 memType = 0; memType <= MAX_RHI_MEMORY_TYPE_INDEX; memType++) {
    mPlanSorted.clear();
    for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++) {
      if (!isTransientInMemType(i, memType)) continue;
      mPlanSorted.push_back(i);
    }

    std::sort(mPlanSorted.begin(), mPlanSorted.end(), [&](u32 a, u32 b) {
      if (mResources[a].first_pass != mResources[b].first_pass)
        return mResources[a].first_pass < mResources[b].first_pass;
      return mResources[a].last_pass < mResources[b].last_pass;
    });

    mPlanActive.clear();
    mPlanFreeList.clear();
    u64                    pool_size = 0;
    u64                    hash      = FNV1A_BASIS;  // chained via fnv1a()'s seed param below

    for (u32 index : mPlanSorted) {
      // Expire resources whose lifetime ended before this one starts
      mPlanToExpire.clear();
      for (u32 a : mPlanActive) {
        if (mResources[a].last_pass < mResources[index].first_pass)
          mPlanToExpire.push_back(a);
      }
      for (u32 expired : mPlanToExpire) {
        mPlanFreeList.push_back({ planned_offsets[expired], planned_sizes[expired] });
        mPlanActive.erase(std::remove(mPlanActive.begin(), mPlanActive.end(), expired), mPlanActive.end());
      }

      // Merge adjacent free ranges
      std::sort(mPlanFreeList.begin(), mPlanFreeList.end(), [](const RGFreeRange& a, const RGFreeRange& b) {
        return a.offset < b.offset;
      });
      for (size_t i = 0; i + 1 < mPlanFreeList.size(); ) {
        if (mPlanFreeList[i].offset + mPlanFreeList[i].size == mPlanFreeList[i + 1].offset) {
          mPlanFreeList[i].size += mPlanFreeList[i + 1].size;
          mPlanFreeList.erase(mPlanFreeList.begin() + i + 1);
        } else {
          i++;
        }
      }

      const RHIMemoryRequirements req = mBackend->getMemoryRequirements(mGPUHandles[index], mResources[index].kind);
      const u64 alignment = req.alignment;

      // Best-fit search - smallest range that fits after alignment padding
      RGFreeRange* best = nullptr;
      for (RGFreeRange& range : mPlanFreeList) {
        const u64 aligned_start = align_up(range.offset, alignment);
        const u64 padding       = aligned_start - range.offset;
        if (range.size >= req.size + padding) {
          if (!best || range.size < best->size)
            best = &range;
        }
      }

      u64 offset;
      if (best) {
        const u64 aligned_start = align_up(best->offset, alignment);
        const u64 padding       = aligned_start - best->offset;
        offset       = aligned_start;
        best->offset = aligned_start + req.size;
        best->size  -= padding + req.size;
        if (best->size == 0)
          mPlanFreeList.erase(std::remove_if(mPlanFreeList.begin(), mPlanFreeList.end(),
            [](const RGFreeRange& r) { return r.size == 0; }), mPlanFreeList.end());
      } else {
        offset    = align_up(pool_size, alignment);
        pool_size = offset + req.size;
      }

      planned_offsets[index] = offset;
      planned_sizes[index]   = req.size;
      mResources[index].physical_range = { static_cast<u32>(memType), offset, req.size };
      mPlanActive.push_back(index);

      const PlanKey key{ index, mResources[index].first_pass, mResources[index].last_pass, req.size, req.alignment };
      hash = fnv1a(&key, sizeof(key), hash);
    }

    mPlannedPoolSizes[memType] = pool_size;

    if (mPlanHashes[memType] != hash) {
      mShouldReallocate[memType] = true;
      mPlanHashes[memType] = hash;
    } else {
      mShouldReallocate[memType] = false;
    }
  }
}

void RenderGraph::allocate() {
  assert(mBackend);

  std::vector<RHIUsage> firstUsageOf(mResources.size(), RHI_USAGE_NONE);
  std::vector<bool>     firstIsWriteOf(mResources.size(), false);
  std::vector<RHIUsage> lastUsageOf(mResources.size(), RHI_USAGE_NONE);
  for (const auto& u : mUsages) {
    if (mPasses[u.pass_id].global_index == mResources[u.resource_id].first_pass) {
      firstUsageOf[u.resource_id]   = u.usage;
      firstIsWriteOf[u.resource_id] = u.is_write;
    }
    if (mPasses[u.pass_id].global_index == mResources[u.resource_id].last_pass)
      lastUsageOf[u.resource_id] = u.usage;
  }

  for (u32 memType = 0; memType <= MAX_RHI_MEMORY_TYPE_INDEX; memType++) {
    const u32 numResources = static_cast<u32>(mResources.size());

    // Aliasing hazards depend on the plan, not on whether the pool was reallocated. Emit
    // them every frame: steady-state frames were previously left without these barriers,
    // which shows up as flickering when a pass samples an aliased target.
    for (u32 a = 0; a < numResources; a++) {
      if (!isTransientInMemType(a, memType)) continue;

      for (u32 b = a + 1; b < numResources; b++) {
        if (!isTransientInMemType(b, memType)) continue;

        const auto& ra = mResources[a].physical_range;
        const auto& rb = mResources[b].physical_range;
        if (ra.offset + ra.size <= rb.offset || rb.offset + rb.size <= ra.offset) continue;

        if (mResources[a].last_pass < mResources[b].first_pass) {
          mBarriers.push_back({
            b,
            static_cast<u32>(lastUsageOf[a]),
            static_cast<u32>(firstUsageOf[b]),
            mResources[a].last_pass,
            mResources[b].first_pass,
            RHI_BARRIER_ALIASING
          });
        } else if (mResources[b].last_pass < mResources[a].first_pass) {
          mBarriers.push_back({
            a,
            static_cast<u32>(lastUsageOf[b]),
            static_cast<u32>(firstUsageOf[a]),
            mResources[b].last_pass,
            mResources[a].first_pass,
            RHI_BARRIER_ALIASING
          });
        } else {
          assert(false && "overlap - plan() bug");
        }
      }
    }

    if (!mShouldReallocate[memType]) {
      reassignPooledHandles(memType, firstUsageOf, firstIsWriteOf);

      // Pool itself doesn't need resizing, but tryAcquire() in compile() may still have
      // missed the pool (frame-in-flight generation delay) for an individual resource
      // whose shape didn't change - that one has a fresh, unbound handle from this frame.
      for (u32 i = 0; i < numResources; i++) {
        if (!isTransientInMemType(i, memType)) continue;
        if (!mNeedsBind[i]) continue;

        mBackend->bindMemory(mGPUHandles[i], mResources[i].kind, mMemoryPools[memType], mResources[i].physical_range.offset);
        mBoundRanges[mGPUHandles[i]] = { mMemoryPools[memType].id, mResources[i].physical_range.offset };
        mNeedsBind[i] = false;
      }
      assert(verifyBindingsMatchPlan(memType) && "transient handle is not bound where plan() placed its resource");
      continue;
    }

    // Rare (pool resize only) - safe to pay a full wait here, since destroying handles
    // below must not race any frame-in-flight slot that hasn't rotated back yet.
    mBackend->waitIdle();
    for (void* destroyed : mResourcePool.flushMemoryType(memType))
      mBoundRanges.erase(destroyed);

    if(mPlannedPoolSizes[memType] > mMemoryPools[memType].size){
      if (mMemoryPools[memType].size > 0)
        mBackend->freePool(mMemoryPools[memType]);
      mMemoryPools[memType] = mBackend->allocatePool(mPlannedPoolSizes[memType] * kMemorySlackMul, static_cast<RHIMemoryType>(memType));
    }

    for(u32 i = 0; i < numResources; i++){
      if (!isTransientInMemType(i, memType)) continue;

      mBoundRanges.erase(mGPUHandles[i]);
      destroyRHIHandle(i);
      createRHIHandle(i);
      mLastUsages[i] = RHI_USAGE_NONE;
      syncEntryBarrier(i, firstUsageOf[i], firstIsWriteOf[i]);
      mBackend->bindMemory(mGPUHandles[i], mResources[i].kind, mMemoryPools[memType], mResources[i].physical_range.offset);
      mBoundRanges[mGPUHandles[i]] = { mMemoryPools[memType].id, mResources[i].physical_range.offset };
      mNeedsBind[i] = false;
    }
    assert(verifyBindingsMatchPlan(memType) && "transient handle is not bound where plan() placed its resource");

  }

  // mBarriers now holds both compile()'s transition barriers and the aliasing barriers added
  // above. Bucket them by dst_pass once so execute() can slice directly (like first_usage/
  // usage_count already do for mUsages) instead of scanning the full array for every pass.
  std::stable_sort(mBarriers.begin(), mBarriers.end(), [](const RGBarrier& a, const RGBarrier& b) {
    return a.dst_pass < b.dst_pass;
  });
  {
    size_t i = 0;
    for (u32 gi = 0; gi < static_cast<u32>(mSortedPasses.size()); gi++) {
      RGPassData& pass = mPasses[mSortedPasses[gi]];
      pass.first_barrier = static_cast<u32>(i);
      while (i < mBarriers.size() && mBarriers[i].dst_pass == gi) i++;
      pass.barrier_count = static_cast<u32>(i) - pass.first_barrier;
    }
  }
}

u32 RenderGraph::beginProfiling(void* cmdBuf, u32 passCount) {
  if (!mProfilingEnabled || passCount == 0) return 0;

  const u32 frameSlot      = mBackend->getCurrentFrameIndex();
  const u32 slotCount      = mBackend->getMaxFramesInFlight();
  const u32 queriesPerSlot = passCount * 2;
  const u32 neededTotal    = queriesPerSlot * slotCount;

  if (neededTotal > mQueryPoolCapacity) {
    if (mQueryPool) mBackend->destroyQueryPool(mQueryPool);
    mQueryPool = mBackend->createTimestampQueryPool(neededTotal);
    mQueryPoolCapacity = neededTotal;
    mQueriesPerSlot = queriesPerSlot;
    mLastQueryPassNamesPerSlot.assign(slotCount, {});
  } else if (mLastQueryPassNamesPerSlot[frameSlot].size() == passCount) {
    const u32 base = frameSlot * mQueriesPerSlot;
    std::vector<u64> raw(queriesPerSlot);
    if (mBackend->getTimestampResults(mQueryPool, base, queriesPerSlot, raw.data())) {
      const double periodNs = mBackend->getTimestampPeriodNs();
      mPassTimings.clear();
      mPassTimings.reserve(passCount);
      for (u32 gi = 0; gi < passCount; gi++) {
        const u64 ticks = raw[gi * 2 + 1] - raw[gi * 2];
        mPassTimings.push_back({ mLastQueryPassNamesPerSlot[frameSlot][gi], static_cast<float>(ticks * periodNs / 1e6) });
      }
    }
  }

  const u32 queryBase = frameSlot * mQueriesPerSlot;
  mBackend->resetQueryPool(cmdBuf, mQueryPool, queryBase, queriesPerSlot);
  return queryBase;
}

void RenderGraph::endProfiling(u32 passCount) {
  if (!mProfilingEnabled || passCount == 0) return;

  const u32 frameSlot = mBackend->getCurrentFrameIndex();
  mLastQueryPassNamesPerSlot[frameSlot].clear();
  mLastQueryPassNamesPerSlot[frameSlot].reserve(passCount);
  for (u32 gi = 0; gi < passCount; gi++) mLastQueryPassNamesPerSlot[frameSlot].push_back(mPasses[mSortedPasses[gi]].name);
}

void RenderGraph::execute(void* cmdBuf) {
  assert(mBackend);
  assert(mCompiled && "call compile() before execute()");

  const u32 passCount = static_cast<u32>(mSortedPasses.size());
  const u32 queryBase  = beginProfiling(cmdBuf, passCount);

  // TO DO: Currently execute doesnt support cross-queue barrier (semaphores), later needs implemntation
  for (u32 gi = 0; gi < static_cast<u32>(mSortedPasses.size()); gi++) {
    const u32 passId       = mSortedPasses[gi];
    const RGPassData& pass = mPasses[passId];

    for (u32 bi = pass.first_barrier; bi < pass.first_barrier + pass.barrier_count; bi++) {
      const RGBarrier& b = mBarriers[bi];
      RHIBarrierInfo info{
        mGPUHandles[b.resource_id],
        b.resource_id,
        mResources[b.resource_id].kind,
        static_cast<RHIUsage>(b.before_usage),
        static_cast<RHIUsage>(b.after_usage),
        b.kind,
        RHI_QUEUE_IGNORED,
        RHI_QUEUE_IGNORED,
      };
      mBackend->emitBarrier(info, cmdBuf);
    }

    const RHIPassType rhiType = (pass.flags & RG_PASS_RASTER)  ? RHI_PASS_RASTER  :
                                (pass.flags & RG_PASS_COMPUTE) ? RHI_PASS_COMPUTE : RHI_PASS_COPY;

    void* colorAttachments[RHI_MAX_COLOR_ATTACHMENTS]{};
    u32 colorAttachmentCount = 0;
    void* depthAttachment = nullptr;

    for (u32 u = pass.first_usage; u < pass.first_usage + pass.usage_count; u++) {
      if (!mUsages[u].is_write) continue;
      void* handle = mGPUHandles[mUsages[u].resource_id];
      if (!handle) continue;

      if ((mUsages[u].usage & RHI_USAGE_COLOR_ATTACHMENT) != 0) {
        if (colorAttachmentCount < RHI_MAX_COLOR_ATTACHMENTS) {
          colorAttachments[colorAttachmentCount++] = handle;
        } else { 
          throw std::runtime_error("beginPass: colorAttachmentCount exceeds RHI_MAX_COLOR_ATTACHMENTS.");
        }
      } else if ((mUsages[u].usage & RHI_USAGE_DEPTH_ATTACHMENT) != 0) {
        if (depthAttachment == nullptr) {
          depthAttachment = handle;
        }
      }
    }

    if (mProfilingEnabled) mBackend->writeTimestamp(cmdBuf, mQueryPool, queryBase + gi * 2, true);
    mBackend->pushDebugLabel(cmdBuf, pass.name);
    mBackend->beginPass(cmdBuf, rhiType, colorAttachments, colorAttachmentCount, depthAttachment,
                         pass.has_render_area ? &pass.render_area : nullptr);
    RGResources res(*this);
    mExecutors[passId]->execute(res, cmdBuf);
    mBackend->endPass(cmdBuf);
    mBackend->popDebugLabel(cmdBuf);
    if (mProfilingEnabled) mBackend->writeTimestamp(cmdBuf, mQueryPool, queryBase + gi * 2 + 1, false);
  }

  endProfiling(passCount);
}

std::vector<RGResourceSnapshot> RenderGraph::resourceSnapshot() const {
  std::vector<RGResourceSnapshot> out;
  out.reserve(mResources.size());

  for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++) {
    const RGResourceData& r = mResources[i];
    if (r.first_pass == RG_INVALID_ID) continue; // culled this frame

    u64 byteSize = r.physical_range.size;
    if (byteSize == 0 && mGPUHandles[i] != nullptr)
      byteSize = mBackend->getMemoryRequirements(mGPUHandles[i], r.kind).size;

    out.push_back({ r.name, r.kind, r.type, r.memory_type, r.first_pass, r.last_pass,
                     r.physical_range.offset, r.physical_range.size, byteSize });
  }
  return out;
}

void RenderGraph::dumpJSON(const char* path) const {
  FILE* f = fopen(path, "w");
  assert(f && "dumpJSON: failed to open file");

  auto id_or_null = [&](u32 val) {
    if (val == RG_INVALID_ID) fprintf(f, "null");
    else fprintf(f, "%u", val);
  };

  fprintf(f, "{\n");

  fprintf(f, "  \"passes\": [\n");
  for (u32 i = 0; i < static_cast<u32>(mPasses.size()); i++) {
    const RGPassData& p = mPasses[i];
    const bool culled = p.ref_count == 0 && !(p.flags & RG_PASS_NEVER_CULL);
    fprintf(f, "    {\"id\":%u,\"name\":\"%s\",\"queue\":%u,\"ref_count\":%u,\"global_index\":", i, p.name, (u32)p.queue, p.ref_count);
    id_or_null(p.global_index);
    fprintf(f, ",\"culled\":%s}%s\n", culled ? "true" : "false", i + 1 < mPasses.size() ? "," : "");
  }
  fprintf(f, "  ],\n");

  fprintf(f, "  \"resources\": [\n");
  for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++) {
    const RGResourceData& r = mResources[i];
    fprintf(f, "    {\"id\":%u,\"name\":\"%s\",\"kind\":%u,\"type\":%u,\"memory_type\":%u,\"first_pass\":", i, r.name, (u32)r.kind, (u32)r.type, (u32)r.memory_type);
    id_or_null(r.first_pass);
    fprintf(f, ",\"last_pass\":");
    id_or_null(r.last_pass);

    // physical_range.size is only ever set for pooled (transient) resources - 0 for
    // external/persistent ones, since they're never placed in the pool. byte_size instead
    // reports what the backend actually allocated for ANY resource with a live GPU handle,
    // so external/persistent resources can still be drawn to scale (just not pool-packed).
    u64 byteSize = r.physical_range.size;
    if (byteSize == 0 && mGPUHandles[i] != nullptr) {
      byteSize = mBackend->getMemoryRequirements(mGPUHandles[i], r.kind).size;
    }
    fprintf(f, ",\"offset\":%llu,\"size\":%llu,\"byte_size\":%llu}%s\n",
      (unsigned long long)r.physical_range.offset, (unsigned long long)r.physical_range.size,
      (unsigned long long)byteSize, i + 1 < mResources.size() ? "," : "");
  }
  fprintf(f, "  ],\n");

  // Raw read/write declarations, one per b.read()/b.write() call - unlike "edges" below (which
  // only covers write->read pairs matched *inside* this graph), this also covers a pure read of
  // an externally-fed resource (e.g. an imported buffer a CPU upload writes outside the graph),
  // which has no in-graph writer and so never gets an edge.
  fprintf(f, "  \"usages\": [\n");
  for (u32 i = 0; i < static_cast<u32>(mUsages.size()); i++) {
    const RGResourceUsage& u = mUsages[i];
    fprintf(f, "    {\"pass_id\":%u,\"resource_id\":%u,\"version\":%u,\"is_write\":%s}%s\n",
      u.pass_id, u.resource_id, u.version, u.is_write ? "true" : "false",
      i + 1 < mUsages.size() ? "," : "");
  }
  fprintf(f, "  ],\n");

  fprintf(f, "  \"edges\": [\n");
  for (u32 i = 0; i < static_cast<u32>(mEdges.size()); i++) {
    const RGEdge& e = mEdges[i];
    fprintf(f, "    {\"from_pass\":%u,\"to_pass\":", e.from_pass);
    id_or_null(e.to_pass);
    fprintf(f, ",\"resource_id\":%u,\"version\":%u}%s\n", e.resource_id, e.version, i + 1 < mEdges.size() ? "," : "");
  }
  fprintf(f, "  ],\n");

  fprintf(f, "  \"barriers\": [\n");
  for (u32 i = 0; i < static_cast<u32>(mBarriers.size()); i++) {
    const RGBarrier& b = mBarriers[i];
    fprintf(f, "    {\"resource_id\":%u,\"src_pass\":%u,\"dst_pass\":%u,\"before_usage\":%u,\"after_usage\":%u,\"kind\":%u}%s\n",
      b.resource_id, b.src_pass, b.dst_pass, b.before_usage, b.after_usage, (u32)b.kind,
      i + 1 < mBarriers.size() ? "," : "");
  }
  fprintf(f, "  ]\n");

  fprintf(f, "}\n");
  fclose(f);
}

void RenderGraph::reset() {
  if (mBackend) {
    const u32 frameSlot = mBackend->getCurrentFrameIndex();
    for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++) {
      if (mResources[i].type != RG_RESOURCE_TRANSIENT) continue;
      if (!mGPUHandles[i]) continue;
      mResourcePool.release(mResources[i].kind, mResources[i].desc_hash, mResources[i].memory_type, mGPUHandles[i], mLastUsages[i], frameSlot);
    }
  }
  mPasses.clear();
  mSortedPasses.clear();
  mResources.clear();
  mUsages.clear();
  mEdges.clear();
  mBarriers.clear();
  mExecutors.clear();
  mPassArena.reset();
  mGPUHandles.clear();
  mLastUsages.clear();
  mNeedsBind.clear();
  mCompiled = false;
  mEpoch++;
}

// tryAcquire() matches by descriptor only, but a pooled handle stays bound where it was
// first bound. Gives each resource a handle bound at its planned offset, if one exists.
void RenderGraph::reassignPooledHandles(u32 memType, const std::vector<RHIUsage>& firstUsageOf,
                                        const std::vector<bool>& firstIsWriteOf) {
  std::vector<u32> group;
  for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++)
    if (isTransientInMemType(i, memType)) group.push_back(i);
  std::sort(group.begin(), group.end(), [&](u32 a, u32 b) {
    if (mResources[a].kind != mResources[b].kind) return mResources[a].kind < mResources[b].kind;
    return mResources[a].desc_hash < mResources[b].desc_hash;
  });

  struct Held { void* handle; RHIUsage last_usage; bool bound_here; u64 offset; bool taken; };
  const u32 blockId = mMemoryPools[memType].id;

  for (size_t begin = 0; begin < group.size(); ) {
    size_t end = begin + 1;
    while (end < group.size() && mResources[group[end]].kind == mResources[group[begin]].kind &&
           mResources[group[end]].desc_hash == mResources[group[begin]].desc_hash) end++;

    std::vector<Held> held;
    for (size_t k = begin; k < end; k++) {
      const u32 r = group[k];
      const auto it = mBoundRanges.find(mGPUHandles[r]);
      const bool boundHere = it != mBoundRanges.end() && it->second.block_id == blockId;
      held.push_back({ mGPUHandles[r], mLastUsages[r], boundHere, boundHere ? it->second.offset : 0, false });
    }

    std::vector<int> pick(end - begin, -1);
    for (size_t k = begin; k < end; k++)
      for (size_t h = 0; h < held.size(); h++)
        if (!held[h].taken && held[h].bound_here && held[h].offset == mResources[group[k]].physical_range.offset) {
          pick[k - begin] = static_cast<int>(h); held[h].taken = true; break;
        }
    for (size_t k = begin; k < end; k++) {
      if (pick[k - begin] >= 0) continue;
      for (size_t h = 0; h < held.size(); h++)
        if (!held[h].taken && !mBoundRanges.count(held[h].handle)) { pick[k - begin] = static_cast<int>(h); held[h].taken = true; break; }
    }
    for (size_t k = begin; k < end; k++) {
      if (pick[k - begin] >= 0) continue;
      for (size_t h = 0; h < held.size(); h++)
        if (!held[h].taken) { pick[k - begin] = static_cast<int>(h); held[h].taken = true; break; }
    }

    for (size_t k = begin; k < end; k++) {
      const u32 r = group[k];
      const Held& h = held[pick[k - begin]];
      const void* previous = mGPUHandles[r];
      const RHIUsage previousUsage = mLastUsages[r];
      mGPUHandles[r] = h.handle;
      mLastUsages[r] = h.last_usage;
      mNeedsBind[r]  = !mBoundRanges.count(h.handle);
      if (!mNeedsBind[r] && !(h.bound_here && h.offset == mResources[r].physical_range.offset)) {
        // A Vulkan image can't be rebound. Safe to destroy: its frame slot has retired.
        mBoundRanges.erase(h.handle);
        destroyRHIHandle(r);
        createRHIHandle(r);
        mLastUsages[r] = RHI_USAGE_NONE;
        mNeedsBind[r]  = true;
      }
      if (mGPUHandles[r] != previous || mLastUsages[r] != previousUsage)
        syncEntryBarrier(r, firstUsageOf[r], firstIsWriteOf[r]);
    }
    begin = end;
  }
}

// compile() derived the entry barrier from the previously acquired handle's state.
void RenderGraph::syncEntryBarrier(u32 resIndex, RHIUsage firstUsage, bool firstIsWrite) {
  const auto it = std::find_if(mBarriers.begin(), mBarriers.end(), [&](const RGBarrier& b) {
    return b.resource_id == resIndex && b.src_pass == RG_INVALID_ID;
  });
  const RHIUsage entryState = entryStateFor(mLastUsages[resIndex], firstUsage, firstIsWrite);
  if (entryState == firstUsage) {
    if (it != mBarriers.end()) mBarriers.erase(it);
    return;
  }
  if (it != mBarriers.end()) {
    it->before_usage = static_cast<u32>(entryState);
    return;
  }
  mBarriers.push_back({
    resIndex,
    static_cast<u32>(entryState),
    static_cast<u32>(firstUsage),
    RG_INVALID_ID,
    mResources[resIndex].first_pass,
    RHI_BARRIER_TRANSITION
  });
}

// Logs every offender before returning false.
bool RenderGraph::verifyBindingsMatchPlan(u32 memType) const {
  bool ok = true;
  for (u32 i = 0; i < static_cast<u32>(mResources.size()); i++) {
    if (!isTransientInMemType(i, memType)) continue;
    const RGMemoryRange& planned = mResources[i].physical_range;
    const auto it = mBoundRanges.find(mGPUHandles[i]);
    if (it != mBoundRanges.end() && it->second.block_id == mMemoryPools[memType].id && it->second.offset == planned.offset)
      continue;
    ok = false;
    if (it == mBoundRanges.end())
      std::fprintf(stderr, "RenderGraph::allocate(): '%s' (handle %p) is not bound, planned offset %llu\n",
        mResources[i].name, mGPUHandles[i], (unsigned long long)planned.offset);
    else
      std::fprintf(stderr, "RenderGraph::allocate(): '%s' (handle %p) is bound at block %u offset %llu, but plan() put it at block %u offset %llu\n",
        mResources[i].name, mGPUHandles[i], it->second.block_id, (unsigned long long)it->second.offset,
        mMemoryPools[memType].id, (unsigned long long)planned.offset);
  }
  return ok;
}

void RenderGraph::destroy() {
  reset();
  if (mBackend) {
    mBackend->waitIdle();
    mResourcePool.flush();
    for (auto& pool : mMemoryPools)
      if (pool.size > 0) mBackend->freePool(pool);
    if (mQueryPool) mBackend->destroyQueryPool(mQueryPool);
  }
  mBoundRanges.clear();
  mQueryPool = nullptr;
  mQueryPoolCapacity = 0;
  mQueriesPerSlot = 0;

  for(auto& [key, persistentEntry] : mPersistentResources)
    destroyRHIHandle(persistentEntry.kind, persistentEntry.handle);
  mPersistentResources.clear();
  mPassTimings.clear();
  mLastQueryPassNamesPerSlot.clear();

  mMemoryPools      = {};
  mPlannedPoolSizes = {};
  mPlanHashes       = {};
  mShouldReallocate = {};
  mBackend = nullptr;
}

inline bool RenderGraph::isTransientInMemType(u32 resIndex, u32 memType) const {
  return mResources[resIndex].type        == RG_RESOURCE_TRANSIENT
      && mResources[resIndex].first_pass  != RG_INVALID_ID
      && mResources[resIndex].memory_type == static_cast<RHIMemoryType>(memType);
}

inline void RenderGraph::destroyRHIHandle(u32 resIndex){
  destroyRHIHandle(mResources[resIndex].kind, mGPUHandles[resIndex]);
}

inline void RenderGraph::createRHIHandle(u32 resIndex){
  mGPUHandles[resIndex] = createRHIHandle(mResources[resIndex].kind, mResources[resIndex].desc); 
}

inline void RenderGraph::destroyRHIHandle(RHIResourceKind kind, void* handle){
  assert(mBackend); 
  switch (kind){
  case RHIResourceKind::RHI_RESOURCE_BUFFER:
    mBackend->destroyBuffer(handle); 
    break;
  case RHIResourceKind::RHI_RESOURCE_TEXTURE:
    mBackend->destroyImage(handle); 
    break;
  default:
    assert(false && "undeclared RHIResourceKind"); 
    break; 
  }
}

inline void* RenderGraph::createRHIHandle(RHIResourceKind kind, RHIResourceDesc desc){ 
  assert(mBackend);
  switch (kind){
  case RHIResourceKind::RHI_RESOURCE_BUFFER:
    return mBackend->createBuffer(std::get<RHIBufferDesc>(desc)); 
    break;
  case RHIResourceKind::RHI_RESOURCE_TEXTURE:
    return mBackend->createImage(std::get<RHITextureDesc>(desc)); 
    break;
  default:
    assert(false && "undeclared RHIResourceKind");
    return nullptr; 
    break; 
  }
}
