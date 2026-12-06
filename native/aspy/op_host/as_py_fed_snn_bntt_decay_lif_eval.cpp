#include <algorithm>
#include <cmath>
#include <cstdint>

#include "as_py_fed_snn_bntt_decay_lif_eval_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  const auto& current = context->GetInputShape(0)->GetStorageShape();
  const auto& scale = context->GetInputShape(1)->GetStorageShape();
  const auto& shift = context->GetInputShape(2)->GetStorageShape();
  if (current.GetDimNum() != 3 || scale.GetDimNum() != 2 || shift.GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  const int64_t time = current.GetDim(0);
  const int64_t batch = current.GetDim(1);
  const int64_t features = current.GetDim(2);
  if (time <= 0 || time > UINT32_MAX || batch <= 0 || batch > UINT32_MAX ||
      features <= 0 || features > UINT32_MAX || features % 8 != 0 ||
      scale.GetDim(0) != time || scale.GetDim(1) != features ||
      shift.GetDim(0) != time || shift.GetDim(1) != features) {
    return ge::GRAPH_FAILED;
  }
  const float decay = *context->GetAttrs()->GetFloat(0);
  const float threshold = *context->GetAttrs()->GetFloat(1);
  if (!(decay >= 0.0f && decay <= 1.0f) || !std::isfinite(threshold)) {
    return ge::GRAPH_FAILED;
  }

  // Each tile follows one sample through time. DMA requires 8 FP32 values
  // per block, including the last tile. The vector core rounds its compare
  // length to 64 elements in local storage. Only the true elements are copied.
  constexpr uint32_t kTileLength = 4096;
  const uint32_t tiles_per_sample = (features + kTileLength - 1) / kTileLength;
  const uint64_t tiles = batch * static_cast<uint64_t>(tiles_per_sample);
  if (tiles > UINT32_MAX) {
    return ge::GRAPH_FAILED;
  }
  AsPyFedSNNBnttDecayLifEvalTilingData tiling;
  tiling.set_timeSteps(time);
  tiling.set_batchSize(batch);
  tiling.set_features(features);
  tiling.set_tileLength(kTileLength);
  tiling.set_tilesPerSample(tiles_per_sample);
  tiling.set_membraneDecay(decay);
  tiling.set_vThreshold(threshold);
  // Use at most the qualified 910B4 vector-core count and no global scratch.
  context->SetBlockDim(std::min<uint64_t>(tiles, 20));
  tiling.SaveToBuffer(
      context->GetRawTilingData()->GetData(),
      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  uint64_t* workspace = context->GetWorkspaceSizes(1);
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
  *context->GetOutputShape(0) = *context->GetInputShape(0);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AsPyFedSNNBnttDecayLifEval : public OpDef {
 public:
  explicit AsPyFedSNNBnttDecayLifEval(const char* name) : OpDef(name) {
    this->Input("currentSeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("shift").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("spikeSeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("membraneDecay").Float();
    this->Attr("vThreshold").Float();
    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend910b");
  }
};

OP_ADD(AsPyFedSNNBnttDecayLifEval);
}  // namespace ops
