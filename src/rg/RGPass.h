#pragma once
#include <memory>
#include <vector>
#include "RGData.h"

class RGResources;

// Type-erased execute callback.
struct RGPassExecute {
  RGPassExecute() = default;
  RGPassExecute(const RGPassExecute&) = delete;
  RGPassExecute(RGPassExecute&&) noexcept = delete;
  virtual ~RGPassExecute() = default;

  RGPassExecute& operator=(const RGPassExecute&) = delete;
  RGPassExecute& operator=(RGPassExecute&&) noexcept = delete;

  virtual void execute(RGResources& resources, void* ctx) = 0;
};

// Wraps an execute lambda behind the RGPassExecute interface.
template<typename Execute>
struct RGPassCallback final : RGPassExecute {
  explicit RGPassCallback(Execute&& exec) : mExecFunc(std::forward<Execute>(exec)) {}

  void execute(RGResources& resources, void* ctx) override {
    mExecFunc(resources, ctx);
  }

  Execute mExecFunc{};
};

// Block-based bump allocator. create<T>() placement-constructs T and returns a pointer stable
// until reset(), which destructs every live object and rewinds the bump offset without freeing
// the underlying blocks.
class RGPassArena {
public:
  RGPassArena() = default;
  RGPassArena(const RGPassArena&) = delete;
  RGPassArena& operator=(const RGPassArena&) = delete;
  ~RGPassArena() { reset(); }

  template<typename T, typename... Args>
  T* create(Args&&... args) {
    void* mem = allocate(sizeof(T), alignof(T));
    T* obj = ::new (mem) T(std::forward<Args>(args)...);
    mLive.push_back({ obj, [](void* p) { static_cast<T*>(p)->~T(); } });
    return obj;
  }

  void reset() {
    for (auto it = mLive.rbegin(); it != mLive.rend(); ++it) it->destroy(it->obj);
    mLive.clear();
    mCurrentBlock = 0;
    mOffset = 0;
  }

private:
  static constexpr size_t kBlockSize = 4096;

  struct Block { std::unique_ptr<std::byte[]> data; size_t size; };
  struct Live  { void* obj; void (*destroy)(void*); };

  void* allocate(size_t size, size_t align) {
    for (;;) {
      if (mCurrentBlock < mBlocks.size()) {
        Block& block = mBlocks[mCurrentBlock];
        const size_t aligned = (mOffset + align - 1) & ~(align - 1);
        if (aligned + size <= block.size) {
          mOffset = aligned + size;
          return block.data.get() + aligned;
        }
        mCurrentBlock++;
        mOffset = 0;
        continue;
      }
      const size_t blockSize = std::max(kBlockSize, size + alignof(std::max_align_t));
      mBlocks.push_back({ std::make_unique<std::byte[]>(blockSize), blockSize });
      mOffset = 0;
    }
  }

  std::vector<Block> mBlocks;
  size_t             mCurrentBlock = 0;
  size_t             mOffset       = 0;
  std::vector<Live>  mLive;
};
