#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kVectorRepeat = 64;

class KernelBnttDecayLifEval {
 public:
  __aicore__ inline void Init(
      GM_ADDR current, GM_ADDR scale, GM_ADDR shift, GM_ADDR spikes,
      const AsPyFedSNNBnttDecayLifEvalTilingData& tiling) {
    time_steps_ = tiling.timeSteps;
    batch_ = tiling.batchSize;
    features_ = tiling.features;
    tile_length_ = tiling.tileLength;
    tiles_per_sample_ = tiling.tilesPerSample;
    decay_ = tiling.membraneDecay;
    threshold_ = tiling.vThreshold;
    current_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(current));
    scale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    shift_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shift));
    spikes_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(spikes));

    const uint32_t bytes = tile_length_ * sizeof(float);
    const uint32_t mask_bytes =
        (tile_length_ + kVectorRepeat - 1U) / kVectorRepeat * (kVectorRepeat / 8U);
    pipe_.InitBuffer(input_queue_, 1, 3U * bytes);
    pipe_.InitBuffer(output_queue_, 1, bytes);
    pipe_.InitBuffer(state_, 2U * bytes + ((mask_bytes + 31U) / 32U) * 32U);
  }

  __aicore__ inline void Process() {
    const uint64_t tiles = static_cast<uint64_t>(batch_) * tiles_per_sample_;
    for (uint64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
      const uint32_t feature = (tile % tiles_per_sample_) * tile_length_;
      const uint32_t batch_index = tile / tiles_per_sample_;
      const uint32_t remaining = features_ - feature;
      const uint32_t count = remaining < tile_length_ ? remaining : tile_length_;
      ProcessTile(batch_index, feature, count);
    }
  }

 private:
  __aicore__ inline void ProcessTile(uint32_t batch_index, uint32_t feature, uint32_t count) {
    LocalTensor<float> state = state_.Get<float>();
    LocalTensor<float> membrane = state;
    LocalTensor<float> charged = state[tile_length_];
    LocalTensor<uint8_t> mask = state[2U * tile_length_].ReinterpretCast<uint8_t>();
    Duplicate(membrane, 0.0f, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    const uint32_t compare_count = (count + kVectorRepeat - 1U) / kVectorRepeat * kVectorRepeat;

    for (uint32_t time = 0; time < time_steps_; ++time) {
      const uint64_t coefficient_offset = static_cast<uint64_t>(time) * features_ + feature;
      const uint64_t offset =
          (static_cast<uint64_t>(time) * batch_ + batch_index) * features_ + feature;
      LocalTensor<float> input = input_queue_.AllocTensor<float>();
      DataCopy(input, current_[offset], count);
      DataCopy(input[tile_length_], scale_[coefficient_offset], count);
      DataCopy(input[2U * tile_length_], shift_[coefficient_offset], count);
      input_queue_.EnQue(input);
      input = input_queue_.DeQue<float>();

      Mul(input, input, input[tile_length_], static_cast<int32_t>(count));
      PipeBarrier<PIPE_V>();
      Add(input, input, input[2U * tile_length_], static_cast<int32_t>(count));
      Muls(charged, membrane, decay_, static_cast<int32_t>(count));
      PipeBarrier<PIPE_V>();
      Add(charged, charged, input, static_cast<int32_t>(count));
      PipeBarrier<PIPE_V>();
      input_queue_.FreeTensor(input);

      LocalTensor<float> spike = output_queue_.AllocTensor<float>();
      CompareScalar(mask, charged, threshold_, CMPMODE::GE, compare_count);
      Duplicate(spike, 1.0f, static_cast<int32_t>(count));
      PipeBarrier<PIPE_V>();
      Select(spike, mask, spike, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
      PipeBarrier<PIPE_V>();
      Muls(membrane, spike, threshold_, static_cast<int32_t>(count));
      PipeBarrier<PIPE_V>();
      Sub(membrane, charged, membrane, static_cast<int32_t>(count));
      PipeBarrier<PIPE_V>();
      output_queue_.EnQue(spike);
      spike = output_queue_.DeQue<float>();
      DataCopy(spikes_[offset], spike, count);
      output_queue_.FreeTensor(spike);
    }
  }

  TPipe pipe_;
  TQue<QuePosition::VECIN, 1> input_queue_;
  TQue<QuePosition::VECOUT, 1> output_queue_;
  TBuf<QuePosition::VECCALC> state_;
  GlobalTensor<float> current_;
  GlobalTensor<float> scale_;
  GlobalTensor<float> shift_;
  GlobalTensor<float> spikes_;
  uint32_t time_steps_;
  uint32_t batch_;
  uint32_t features_;
  uint32_t tile_length_;
  uint32_t tiles_per_sample_;
  float decay_;
  float threshold_;
};
}  // namespace

extern "C" __global__ __aicore__ void as_py_fed_snn_bntt_decay_lif_eval(
    GM_ADDR currentSeq, GM_ADDR scale, GM_ADDR shift, GM_ADDR spikeSeq,
    GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(tiling_data, tiling);
  KernelBnttDecayLifEval kernel;
  kernel.Init(currentSeq, scale, shift, spikeSeq, tiling_data);
  kernel.Process();
}
