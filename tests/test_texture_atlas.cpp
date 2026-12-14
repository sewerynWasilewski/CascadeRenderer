#include "doctest/doctest.h"
#include "renderer/texture_atlas.h"

TEST_CASE("TextureAtlas hands out non-overlapping tiles within [0,1]") {
  TextureAtlas atlas(4, 256); // 4x4 grid, capacity 16

  CHECK(atlas.textureSize() == 1024);
  CHECK(atlas.capacity() == 16);

  std::optional<AtlasRect> previous;
  for (u32 i = 0; i < atlas.capacity(); ++i) {
    const std::optional<AtlasRect> rect = atlas.allocate();
    REQUIRE(rect.has_value());

    CHECK(rect->u >= 0.0f);
    CHECK(rect->v >= 0.0f);
    CHECK(rect->u + rect->uSize <= 1.0f);
    CHECK(rect->v + rect->vSize <= 1.0f);

    if (previous.has_value()) {
      const bool differs = rect->u != previous->u || rect->v != previous->v;
      CHECK(differs);
    }
    previous = rect;
  }
}

TEST_CASE("TextureAtlas returns empty once the grid is exhausted") {
  TextureAtlas atlas(2, 128); // capacity 4

  for (u32 i = 0; i < atlas.capacity(); ++i) CHECK(atlas.allocate().has_value());
  CHECK_FALSE(atlas.allocate().has_value());
}

TEST_CASE("TextureAtlas::reset() frees all tiles again") {
  TextureAtlas atlas(2, 128); // capacity 4

  for (u32 i = 0; i < atlas.capacity(); ++i) atlas.allocate();
  CHECK_FALSE(atlas.allocate().has_value());

  atlas.reset();
  CHECK(atlas.allocate().has_value());
}
