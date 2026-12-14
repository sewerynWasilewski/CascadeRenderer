#pragma once
#include <optional>

#include "core/types.h"

// Normalized [0,1] rectangular region within a texture.
struct AtlasRect {
  float u     = 0.0f;
  float v     = 0.0f;
  float uSize = 0.0f;
  float vSize = 0.0f;
};

// Divides a square texture into a fixed grid of equal tiles and hands them out on request.
// Knows nothing about what the texture holds or how it's created/destroyed - callers own the
// actual GPU resource and only use textureSize()/tileSize() to size it.
class TextureAtlas {
public:
  explicit TextureAtlas(u32 gridSize = 8, u32 tileSize = 512)
    : mGridSize(gridSize), mTileSize(tileSize) {}

  // Call once per frame before allocate()ing tiles for that frame's users.
  void reset() { mNextFreeTile = 0; }

  // Returns the next free tile this frame, or empty once the grid is exhausted.
  std::optional<AtlasRect> allocate();

  u32 textureSize() const { return mGridSize * mTileSize; }
  u32 tileSize() const { return mTileSize; }
  u32 gridSize() const { return mGridSize; }
  u32 capacity() const { return mGridSize * mGridSize; }

private:
  u32 mGridSize;
  u32 mTileSize;
  u32 mNextFreeTile = 0;
};
