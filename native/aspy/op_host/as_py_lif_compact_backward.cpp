#include <algorithm>
#include <cmath>
#include <cstdint>

#include "as_py_lif_compact_backward_tiling.h"
#include "register/op_def_registry.h"

namespace {
constexpr uint32_t kTileLength = 4096;

bool SameShape(const gert::Shape& lhs, const gert::Shape& rhs) {
  if (lhs.GetDimNum() != rhs.GetDimNum()) {
    return false;
  }
  for (size_t index = 0; index < lhs.GetDimNum(); ++index) {
    if (lhs.GetDim(index) != rhs.GetDim(index)) {
      return false;
    }
  }
  return true;
}

bool MatchesTrailingShape(
    const gert::Shape& sequence_shape,
    const gert::Shape& state_shape) {
  if (sequence_shape.GetDimNum() < 2 ||
      state_shape.GetDimNum() + 1 != sequence_shape.GetDimNum()) {
    return false;
  }
  for (size_t index = 1; index < sequence_shape.GetDimNum(); ++index) {
    if (sequence_shape.GetDim(index) != state_shape.GetDim(index - 1)) {
      return false;
    }
  }
  return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  const gert::StorageShape* h_storage_shape = context->GetInputShape(0);
  const gert::StorageShape* spike_storage_shape = context->GetInputShape(1);
  const gert::StorageShape* grad_spike_storage_shape = context->GetInputShape(2);
  const gert::StorageShape* grad_final_storage_shape = context->GetInputShape(3);
  if (h_storage_shape == nullptr || spike_storage_shape == nullptr ||
      grad_spike_storage_shape == nullptr || grad_final_storage_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape& shape = h_storage_shape->GetStorageShape();
  const gert::Shape& spike_shape = spike_storage_shape->GetStorageShape();
  const gert::Shape& grad_spike_shape =
      grad_spike_storage_shape->GetStorageShape();
  const gert::Shape& grad_final_shape =
      grad_final_storage_shape->GetStorageShape();
  if (!SameShape(shape, spike_shape) ||
      !SameShape(shape, grad_spike_shape) ||
      !MatchesTrailingShape(shape, grad_final_shape)) {
    return ge::GRAPH_FAILED;
  }

  uint64_t time_steps = static_cast<uint64_t>(shape.GetDim(0));
  uint64_t neuron_count = 1;
  for (size_t index = 1; index < shape.GetDimNum(); ++index) {
    neuron_count *= static_cast<uint64_t>(shape.GetDim(index));
  }
  if (time_steps == 0 || neuron_count == 0 ||
      time_steps > UINT32_MAX || neuron_count > UINT32_MAX ||
      (neuron_count & 7U) != 0U) {
    return ge::GRAPH_FAILED;
  }

  const float v_threshold = *context->GetAttrs()->GetFloat(0);
  const float v_reset = *context->GetAttrs()->GetFloat(1);
  const float surrogate_alpha = *context->GetAttrs()->GetFloat(4);
  const float tau = *context->GetAttrs()->GetFloat(5);
  if (!std::isfinite(v_threshold) || !std::isfinite(v_reset) ||
      !std::isfinite(surrogate_alpha) || surrogate_alpha <= 0.0f ||
      !std::isfinite(tau) || tau <= 1.0f) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t tile_count =
      static_cast<uint32_t>((neuron_count + kTileLength - 1) / kTileLength);
  AsPyLifCompactBackwardTilingData tiling;
  tiling.set_timeSteps(static_cast<uint32_t>(time_steps));
  tiling.set_neuronCount(static_cast<uint32_t>(neuron_count));
  tiling.set_tileLength(kTileLength);
  tiling.set_tileCount(tile_count);
  tiling.set_vThreshold(v_threshold);
  tiling.set_vReset(v_reset);
  tiling.set_hardReset(*context->GetAttrs()->GetBool(2) ? 1U : 0U);
  tiling.set_detachReset(*context->GetAttrs()->GetBool(3) ? 1U : 0U);
  tiling.set_surrogateAlpha(surrogate_alpha);
  tiling.set_reciprocalTau(1.0f / tau);
  tiling.set_decayInput(*context->GetAttrs()->GetBool(6) ? 1U : 0U);

  constexpr uint32_t kAscend910BAivCores = 20U;
  context->SetBlockDim(std::min(tile_count, kAscend910BAivCores));
  tiling.SaveToBuffer(
      context->GetRawTilingData()->GetData(),
      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
  *context->GetOutputShape(0) = *context->GetInputShape(0);
  *context->GetOutputShape(1) = *context->GetInputShape(3);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  const auto dtype = context->GetInputDataType(0);
  context->SetOutputDataType(0, dtype);
  context->SetOutputDataType(1, dtype);
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AsPyLifCompactBackward : public OpDef {
 public:
  explicit AsPyLifCompactBackward(const char* name) : OpDef(name) {
    this->Input("hSeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("spikeSeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("gradSpikeSeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("gradVFinal").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("gradXSeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("gradVInit").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("vThreshold").Float();
    this->Attr("vReset").Float();
    this->Attr("hardReset").Bool();
    this->Attr("detachReset").Bool();
    this->Attr("surrogateAlpha").Float();
    this->Attr("tau").Float();
    this->Attr("decayInput").Bool();
    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend910b");
  }
};

OP_ADD(AsPyLifCompactBackward);
}  // namespace ops
