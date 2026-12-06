#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AsPyFedSNNBnttDecayLifEvalTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, timeSteps);
  TILING_DATA_FIELD_DEF(uint32_t, batchSize);
  TILING_DATA_FIELD_DEF(uint32_t, features);
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);
  TILING_DATA_FIELD_DEF(uint32_t, tilesPerSample);
  TILING_DATA_FIELD_DEF(float, membraneDecay);
  TILING_DATA_FIELD_DEF(float, vThreshold);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    AsPyFedSNNBnttDecayLifEval,
    AsPyFedSNNBnttDecayLifEvalTilingData)
}  // namespace optiling
