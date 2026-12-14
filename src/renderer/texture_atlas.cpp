#include "texture_atlas.h"

std::optional<AtlasRect> TextureAtlas::allocate() {
  if (mNextFreeTile >= capacity()) return std::nullopt;

  const u32 tileX = mNextFreeTile % mGridSize;
  const u32 tileY = mNextFreeTile / mGridSize;
  ++mNextFreeTile;

  const float tileFraction = 1.0f / static_cast<float>(mGridSize);
  return AtlasRect{
    static_cast<float>(tileX) * tileFraction,
    static_cast<float>(tileY) * tileFraction,
    tileFraction,
    tileFraction,
  };
}
