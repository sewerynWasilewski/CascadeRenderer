#pragma once
#include <vector>

#include "scene.h"
#include "rhi/IRHIBackend.h"

// Owns every loaded ModelAsset's GPU buffers. add() uploads once; remove()/destroyAll() are
// the only places that ever destroy them - nothing else re-uploads or frees model geometry.
class ModelRegistry {
public:
  ModelHandle add(IRHIBackend* backend, const std::string& sourcePath, Scene geometry);
  ModelHandle reserveHandle();
  ModelHandle addWithHandle(IRHIBackend* backend, ModelHandle handle,
                            const std::string& sourcePath, Scene geometry);
  void        remove(IRHIBackend* backend, ModelHandle handle);
  void        destroyAll(IRHIBackend* backend);

  const ModelAsset* find(ModelHandle handle) const;
  const std::vector<ModelAsset>& assets() const { return mAssets; }

private:
  std::vector<ModelAsset> mAssets;
  u32                     mNextId = 1;
};
