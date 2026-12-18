#if defined(NAM_ENABLE_A2_FAST)

  // Ring-buffer strategy:
  //   0 = linear memmove-rewind (variable worst-case latency, sporadic spikes)
  //   1 = pow2 + tail mirror (constant per-block work, branchless reads)
  // Controlled externally with -DNAM_A2_RING_MODE=0 for head-to-head comparison.
  #ifndef NAM_A2_RING_MODE
    #define NAM_A2_RING_MODE 1
  #endif
  #ifndef NAM_A2_FRAME_TILE
    #if defined(_M_X64) || defined(__SSE2__)
      #define NAM_A2_FRAME_TILE 4
    #else
      #define NAM_A2_FRAME_TILE 0
    #endif
  #endif
  #if defined(_M_X64) || defined(__SSE2__)
    #include <emmintrin.h>
  #endif

  #include "a2_fast.h"
  #include "../standard/a2/model.h"
// NeuralAudio fast A2 direct kernel weight smoothing
  #include "a2_simd.h"
  #include "a2_planar.h"

  #include <algorithm>
  #include <array>
  #include <atomic>
  #include <cmath>
  #include <cstddef>
  #include <cstdlib>
  #include <limits>
  #if defined(_OPENMP)
    #include <omp.h>
  #endif
  #include <cstring>
  #include <iterator>
  #include <memory>
  #include <sstream>
  #include <stdexcept>
  #include <string>
  #include <thread>
  #include <utility>
  #include <vector>

  #include <Eigen/Dense>

  #include "../dsp.h"

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

namespace
{

#if defined(_OPENMP)
struct NAM_A2FrameOMPRuntimeConfig
{
  std::atomic<int> enabled {-1};
  std::atomic<int> threads {0};
  std::atomic<int> minFrames {1024};
  std::atomic<int> minChunk {128};
};

NAM_A2FrameOMPRuntimeConfig& NAM_A2FrameOMPRuntime()
{
  static NAM_A2FrameOMPRuntimeConfig config;
  return config;
}

int NAM_A2RuntimeClamp(const int value, const int minimum, const int maximum)
{
  return std::clamp(value, minimum, maximum);
}

int NAM_A2EnvInt(const char* name, int defaultValue, int minValue, int maxValue)
{
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0')
    return defaultValue;

  char* end = nullptr;
  const long parsed = std::strtol(v, &end, 10);
  if (end == v)
    return defaultValue;

  if (parsed < minValue)
    return minValue;
  if (parsed > maxValue)
    return maxValue;
  return static_cast<int>(parsed);
}

bool NAM_A2EnvFlag(const char* name, bool defaultValue)
{
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0')
    return defaultValue;

  return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

int NAM_A2FrameOMPThreads()
{
  auto& runtime = NAM_A2FrameOMPRuntime();
  const int runtimeThreads = runtime.threads.load();
  if (runtimeThreads > 0)
    return NAM_A2RuntimeClamp(runtimeThreads, 1, 64);

  const unsigned hardware = std::thread::hardware_concurrency();
  const int logical = hardware > 0 ? static_cast<int>(hardware) : 4;
  const int fallback = std::max(2, logical - 4);
  return NAM_A2EnvInt("NAM_A2_FRAME_OMP_THREADS", fallback, 1, 64);
}

int NAM_A2FrameOMPMinFrames()
{
  auto& runtime = NAM_A2FrameOMPRuntime();
  const int runtimeMinFrames = runtime.minFrames.load();
  if (runtimeMinFrames > 0)
    return NAM_A2RuntimeClamp(runtimeMinFrames, 1, 1048576);

  return NAM_A2EnvInt("NAM_A2_FRAME_OMP_MIN_FRAMES", 1024, 1, 1048576);
}

int NAM_A2FrameOMPMinChunk()
{
  auto& runtime = NAM_A2FrameOMPRuntime();
  const int runtimeMinChunk = runtime.minChunk.load();
  if (runtimeMinChunk > 0)
    return NAM_A2RuntimeClamp(runtimeMinChunk, 32, 1048576);

  return NAM_A2EnvInt("NAM_A2_FRAME_OMP_MIN_CHUNK", 256, 32, 1048576);
}

bool NAM_A2FrameOMPEnabled(const int num_frames)
{
  auto& runtime = NAM_A2FrameOMPRuntime();
  const int runtimeEnabled = runtime.enabled.load();

  const bool enabled =
    runtimeEnabled >= 0 ? (runtimeEnabled != 0) : NAM_A2EnvFlag("NAM_A2_FRAME_OMP", false);

  if (!enabled)
    return false;

  const int threads = NAM_A2FrameOMPThreads();
  if (threads <= 1 || num_frames < NAM_A2FrameOMPMinFrames())
    return false;

  // Keep this dynamic: the plugin UI can change OS Threads at runtime.
  // The actual processing loop also uses the current numThreads value, but
  // updating OpenMP here keeps runtime behavior consistent across hosts.
  omp_set_dynamic(0);
  omp_set_num_threads(threads);

  // We are parallelizing across frame chunks explicitly. Keep Eigen's own
  // thread pool disabled to avoid nested OpenMP oversubscription.
  Eigen::setNbThreads(1);

  return true;
}
#endif

// =============================================================================
// A2FastModel<Channels>
//
// Skeleton implementation: correct but not yet optimized.
//
// Architectural invariants (checked once by is_a2_shape before we get here):
//   - single layer array with 23 layers
//   - Bottleneck == Channels
//   - condition_size == input_size == out_channels == 1
//   - LeakyReLU(0.01) on every layer, no gating, no FiLM, no head1x1
//   - layer1x1 active (groups=1), head rechannel conv k=16 bias=true
//   - no post-stack head
//
// Weight storage: column-major per kernel tap. For a (out_ch × in_ch) matrix
// at tap k, element (row=i, col=j) lives at w[k][j * out_ch + i]. All 1×1
// and K×1 convolutions follow the same convention (with K = 1 for 1×1).
// =============================================================================
template <int Channels>
class A2FastModel : public DSP, public MutableWeights
{
public:
  static constexpr int kChannels = Channels;
  static constexpr int kBottleneck = Channels;
  static constexpr int kHeadIn = Channels;

  A2FastModel(std::vector<float> weights, double expected_sample_rate);
  A2FastModel(std::shared_ptr<const std::vector<float>> weights, double expected_sample_rate);
  std::unique_ptr<DSP> CloneForPhase() const override;
  void SetTimeScale(int scale) override;
  bool SupportsStridedProcess() const override { return true; }
  void process_strided(const NAM_SAMPLE* input, int inputStride, NAM_SAMPLE* output,
                       int outputStride, int num_frames) override;
  ~A2FastModel() override = default;

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, int num_frames) override;
  int GetPrewarmSamples() override { return _prewarm_samples; }
  void prewarm() override { prewarm(nullptr); }
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override;
  bool ConstantInputGivesConstantOutput() const override { return _use_planar && !_block_alphas; }
  void SetWeights(std::span<const float> weights) override
  {
    if (weights.size() != _weight_count)
      throw std::invalid_argument("A2FastModel: incorrect weight count");
    _load_weights(weights);
    _weights_modified = true;
    _block_alphas = nullptr;
  }
  void SetWeightRamp(std::span<const float> start, std::span<const float> target) override
  {
    if (start.size() != _weight_count || target.size() != _weight_count)
      throw std::invalid_argument("A2FastModel: incorrect weight-ramp size");
    _load_weights(start);
    _load_delta(target);
    _weights_modified = true;
    _block_alphas = nullptr;
  }
  void SetBlockAlphas(const float* alphas) noexcept override { _block_alphas = alphas; }

protected:
  void SetMaxBufferSize(int maxBufferSize) override;

private:
  struct Layer
  {
    int kernel_size = 0;
    int dilation = 0;
    int max_lookback = 0; // (kernel_size - 1) * dilation

    // Dilated conv (Channels -> Bottleneck), column-major per tap.
    // Flat size = kernel_size * Channels * Bottleneck.
    std::vector<float> conv_w, conv_delta;
    std::array<float, Channels> conv_b{}, conv_b_delta{};

    // Input mixin (cond_size=1 -> Bottleneck), no bias.
    std::array<float, Channels> mixin_w{}, mixin_delta{};

    // layer1x1 (Bottleneck -> Channels), with bias. Column-major (Channels × Bottleneck).
    std::array<float, Channels * Channels> l1x1_w{}, l1x1_delta{};
    std::array<float, Channels> l1x1_b{}, l1x1_b_delta{};
    // Set by _load_delta: whether the ramp changes the dilated conv / the 1x1 weights at all.
    // When it does not, the ramp runs them with the stationary GEMMs only.
    bool conv_ramps = false, l1x1_ramps = false;

    // Conv1D input history ring buffer, column-major (Channels rows).
    std::vector<float> history;
  #if NAM_A2_RING_MODE == 1
    // pow2 ring + tail mirror. Storage = (pow2_size + max_buffer_size) cols.
    // write_pos is kept in [0, pow2_size), reads use (pos & pow2_mask) and are
    // always contiguous because cols [pow2_size, pow2_size + max_buffer_size)
    // mirror cols [0, max_buffer_size).
    int pow2_size = 0;
    int pow2_mask = 0;
    int write_pos = 0;
  #else
    // Linear ring with sporadic memmove-rewind. history_cols = 2*max_lookback +
    // max_buffer_size; write_pos grows monotonically until rewind fires.
    int history_cols = 0;
    int write_pos = 0;
  #endif
  };

  std::array<Layer, kNumLayers> _layers;
  const bool _use_planar=NAM_A2_RING_MODE==1 && a2_planar::Enabled();
  const a2_planar::Backend<Channels> _planar_backend=a2_planar::GetBackend<Channels>(a2_planar::SelectedISA());
  std::array<a2_planar::Ring<Channels>,kNumLayers> _planar_layers;
  a2_planar::Ring<Channels> _planar_head;
  std::vector<float> _planar_alphas;
  void _process_planar(const NAM_SAMPLE*,int,NAM_SAMPLE*,int,int);

  // Rechannel (input_size=1 -> Channels), no bias.
  std::array<float, Channels> _rechannel_w{}, _rechannel_delta{};

  // Head rechannel (Bottleneck -> 1), kernel=16, bias. Column-major per tap.
  // At each tap, matrix is (1 × Channels) col-major -> Channels floats.
  std::array<std::array<float, Channels>, kHeadKernelSize> _head_w{};
  std::array<std::array<float, Channels>, kHeadKernelSize> _head_delta{};
  float _head_b = 0.0f, _head_b_delta = 0.0f;

  // Head scale is stored as the trailing float in the weights stream (the generic
  // WaveNet reads it the same way, overriding the JSON head_scale field).
  float _head_scale = 1.0f, _head_scale_delta = 0.0f;

  // Head ring buffer (Channels rows, col-major). Same ring layout as per-layer.
  std::vector<float> _head_history;
  #if NAM_A2_RING_MODE == 1
  int _head_pow2_size = 0;
  int _head_pow2_mask = 0;
  int _head_write_pos = 0;
  #else
  int _head_history_cols = 0;
  int _head_write_pos = 0;
  #endif

  // Working buffers (all Channels rows, max_buffer_size cols, col-major).
  std::vector<float> _layer_in; // current layer input / next layer input (in-place residual)
  std::vector<float> _head_sum; // accumulates activations across all layers
  std::vector<float> _z; // per-layer conv output accumulator (tap-major)
  std::vector<float> _zd; // ramp only: delta-weight products (W_target - W_start) * x, same shape as _z
  std::vector<float> _cond; // float32 copy of the double NAM_SAMPLE input, reused each block
  std::vector<float> _head_out; // float32 head output before writing to NAM_SAMPLE

  std::shared_ptr<const std::vector<float>> _initial_weights;
  bool _weights_modified = false;
  int _time_scale = 1;
  int _head_dilation = 1;
  int _prewarm_samples = 0;
  size_t _weight_count = 0;
  void UpdateDilations();
  const float* _block_alphas = nullptr; // only nonnull for ramped DSP blocks

  void _load_weights(std::span<const float> weights);
  void _load_delta(std::span<const float> target);
  void _layer_forward_smooth(Layer& layer, const float* cond, int frames);
  void _head_forward_smooth(float* output, int frames);
  void _ring_write(Layer& L, int num_frames);
  void _head_ring_write(int num_frames);
  void _layer_forward(int layer_idx, const float* cond, int num_frames);
  void _head_forward(float* output, int num_frames);

  // Compile-time-specialized per-layer kernel. KernelSize is lifted to a
  // template parameter so clang can fully unroll the tap loop and schedule
  // FMAs across taps. For the A2 shape we only need K=6 and K=15.
  template <int KernelSize>
  void _layer_forward_k(Layer& L, const float* cond, int num_frames);
};

// -----------------------------------------------------------------------------
// Construction
// -----------------------------------------------------------------------------
template <int Channels>
A2FastModel<Channels>::A2FastModel(std::vector<float> weights, double expected_sample_rate)
: A2FastModel(std::make_shared<const std::vector<float>>(std::move(weights)), expected_sample_rate)
{
}

template <int Channels>
A2FastModel<Channels>::A2FastModel(std::shared_ptr<const std::vector<float>> weights, double expected_sample_rate)
: DSP(/*in_channels=*/1, /*out_channels=*/1, expected_sample_rate), _initial_weights(std::move(weights))
{
  for (int i = 0; i < kNumLayers; i++)
  {
    _layers[i].kernel_size = kKernelSizes[i];
    _layers[i].dilation = kDilations[i];
    _layers[i].max_lookback = (kKernelSizes[i] - 1) * kDilations[i];
    _layers[i].conv_w.assign(static_cast<size_t>(kKernelSizes[i]) * Channels * Channels, 0.0f);
    _layers[i].conv_delta.assign(_layers[i].conv_w.size(), 0.0f);
  }

  _load_weights(*_initial_weights);
  _weight_count = _initial_weights->size();
  UpdateDilations();
}

template <int Channels>
std::unique_ptr<DSP> A2FastModel<Channels>::CloneForPhase() const
{
  if (_weights_modified)
    return nullptr;
  auto clone = std::make_unique<A2FastModel<Channels>>(_initial_weights, GetExpectedSampleRate());
  clone->SetTimeScale(_time_scale);
  clone->SetPrewarmOnReset(GetPrewarmOnReset());
  return clone;
}

template <int Channels>
void A2FastModel<Channels>::SetTimeScale(int scale)
{
  scale = std::max(1, scale);
  if (scale == _time_scale)
    return;
  _time_scale = scale;
  UpdateDilations();
  if (GetMaxBufferSize() > 0)
    SetMaxBufferSize(GetMaxBufferSize());
}

template <int Channels>
void A2FastModel<Channels>::UpdateDilations()
{
  _head_dilation = _time_scale;
  for (int i = 0; i < kNumLayers; ++i)
  {
    auto& layer = _layers[i];
    layer.dilation = kDilations[i] * _time_scale;
    layer.max_lookback = (layer.kernel_size - 1) * layer.dilation;
  }

  // Receptive field = 1 (the sample being produced) + sum of per-layer lookbacks +
  // (head kernel - 1). The leading 1 matches the generic WaveNet's prewarm count
  // (model.cpp: mPrewarmSamples starts at 1 when there's no condition DSP), so the
  // fast path warms up by exactly the same number of samples as the model it replaces.
  int prewarm = 1;
  for (int i = 0; i < kNumLayers; i++)
    prewarm += _layers[i].max_lookback;
  prewarm += (kHeadKernelSize - 1) * _head_dilation;
  _prewarm_samples = prewarm;
}

// -----------------------------------------------------------------------------
// Weight loader
//
// Reproduces the generic path's weight-reading order exactly:
//   - LayerArray::set_weights_:
//       _rechannel (Conv1x1 1 -> Channels, no bias)
//       for each layer:
//           _conv (Conv1D Channels -> Bottleneck, K × C × B + B bias)
//           _input_mixin (Conv1x1 1 -> Bottleneck, no bias)
//           _layer1x1 (Conv1x1 Bottleneck -> Channels, with bias)
//       _head_rechannel (Conv1D Bottleneck -> 1, K=16, bias)
//
// Generic Conv1D loader order: for i in out_ch: for j in in_ch: for k in taps.
// Generic Conv1x1 loader order: for i in out_ch: for j in in_ch.
// We permute into column-major per-tap storage while reading.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_load_weights(std::span<const float> weights)
{
  auto it = weights.begin();
  const auto end = weights.end();

  auto take = [&]() -> float {
    if (it == end)
      throw std::runtime_error("A2FastModel: weight stream exhausted");
    return *it++;
  };

  // Rechannel: 1 -> Channels, no bias. Read order: for i in Channels: for j in 1.
  for (int i = 0; i < Channels; i++)
    _rechannel_w[i] = take();

  for (int li = 0; li < kNumLayers; li++)
  {
    Layer& L = _layers[li];
    const int K = L.kernel_size;

    // Conv1D: Channels -> Bottleneck, kernel=K, bias.
    // Read order: for i in Bottleneck: for j in Channels: for k in K.
    // Store at conv_w[k * C * B + j * B + i] (col-major (B × C) per tap).
    for (int i = 0; i < Channels; i++) // row (out)
    {
      for (int j = 0; j < Channels; j++) // col (in)
      {
        for (int k = 0; k < K; k++)
        {
          L.conv_w[k * Channels * Channels + j * Channels + i] = take();
        }
      }
    }
    for (int i = 0; i < Channels; i++)
      L.conv_b[i] = take();

    // Input mixin: 1 -> Bottleneck, no bias. Read order: for i in Bottleneck: for j in 1.
    for (int i = 0; i < Channels; i++)
      L.mixin_w[i] = take();

    // layer1x1: Bottleneck -> Channels, with bias. Read order: for i in Channels: for j in Bottleneck.
    // Store at l1x1_w[j * Channels + i] (col-major Channels × Bottleneck).
    for (int i = 0; i < Channels; i++) // row (out = Channels)
    {
      for (int j = 0; j < Channels; j++) // col (in = Bottleneck)
      {
        L.l1x1_w[j * Channels + i] = take();
      }
    }
    for (int i = 0; i < Channels; i++)
      L.l1x1_b[i] = take();
  }

  // Head rechannel: Bottleneck -> 1, kernel=16, bias.
  // Read order: for i in 1: for j in Bottleneck: for k in 16.
  // Store at _head_w[k][j] (row=0 since out=1, column-major => just Channels floats per tap).
  for (int j = 0; j < Channels; j++)
  {
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      _head_w[k][j] = take();
    }
  }
  _head_b = take();

  // Matches WaveNet::set_weights_: the last value in the stream is head_scale.
  _head_scale = take();

  if (it != end)
  {
    std::stringstream ss;
    ss << "A2FastModel: weight stream has " << std::distance(it, end) << " trailing bytes";
    throw std::runtime_error(ss.str());
  }
}

// -----------------------------------------------------------------------------
// Delta-weight decoder: identical layout to _load_weights; no allocations.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_load_delta(std::span<const float> target)
{
  auto it = target.begin();
  auto take = [&]() -> float { return *it++; };
  for (int i = 0; i < Channels; ++i)
    _rechannel_delta[i] = take() - _rechannel_w[i];
  for (int li = 0; li < kNumLayers; ++li) {
    auto& L = _layers[li];
    const int K = L.kernel_size;
    for (int i = 0; i < Channels; ++i)
      for (int j = 0; j < Channels; ++j)
        for (int k = 0; k < K; ++k) {
          const auto index = static_cast<size_t>(k) * Channels * Channels + j * Channels + i;
          L.conv_delta[index] = take() - L.conv_w[index];
        }
    for (int i = 0; i < Channels; ++i) L.conv_b_delta[i] = take() - L.conv_b[i];
    for (int i = 0; i < Channels; ++i) L.mixin_delta[i] = take() - L.mixin_w[i];
    for (int i = 0; i < Channels; ++i)
      for (int j = 0; j < Channels; ++j) {
        const int index = j * Channels + i;
        L.l1x1_delta[index] = take() - L.l1x1_w[index];
      }
    for (int i = 0; i < Channels; ++i) L.l1x1_b_delta[i] = take() - L.l1x1_b[i];
    L.conv_ramps = std::any_of(L.conv_delta.begin(), L.conv_delta.end(), [](float d) { return d != 0.0f; });
    L.l1x1_ramps = std::any_of(L.l1x1_delta.begin(), L.l1x1_delta.end(), [](float d) { return d != 0.0f; });
  }
  for (int j = 0; j < Channels; ++j)
    for (int k = 0; k < kHeadKernelSize; ++k)
      _head_delta[k][j] = take() - _head_w[k][j];
  _head_b_delta = take() - _head_b;
  _head_scale_delta = take() - _head_scale;
}

// -----------------------------------------------------------------------------
// Buffer sizing
// -----------------------------------------------------------------------------
namespace
{
// Smallest power of 2 >= v (v > 0).
int next_pow2(int v)
{
  int p = 1;
  while (p < v)
    p <<= 1;
  return p;
}
} // namespace

template <int Channels>
void A2FastModel<Channels>::SetMaxBufferSize(int maxBufferSize)
{
  DSP::SetMaxBufferSize(maxBufferSize);
  if(_use_planar) {
    const int padded=maxBufferSize+a2_planar::Ring<Channels>::pad;
    _cond.assign(padded,0.f); _head_out.assign(padded,0.f); _planar_alphas.assign(padded,0.f);
    for(int i=0;i<kNumLayers;++i)_planar_layers[i].prepare(_layers[i].max_lookback,maxBufferSize);
    _planar_head.prepare((kHeadKernelSize-1)*_head_dilation,maxBufferSize);
    return;
  }

  _layer_in.assign(static_cast<size_t>(Channels) * maxBufferSize, 0.0f);
  _head_sum.assign(static_cast<size_t>(Channels) * maxBufferSize, 0.0f);
  _z.assign(static_cast<size_t>(Channels) * maxBufferSize, 0.0f);
  _zd.assign(static_cast<size_t>(Channels) * maxBufferSize, 0.0f);
  _cond.assign(static_cast<size_t>(maxBufferSize), 0.0f);
  _head_out.assign(static_cast<size_t>(maxBufferSize), 0.0f);

  for (auto& L : _layers)
  {
  #if NAM_A2_RING_MODE == 1
    L.pow2_size = next_pow2(L.max_lookback + maxBufferSize);
    L.pow2_mask = L.pow2_size - 1;
    L.history.assign(static_cast<size_t>(Channels) * (L.pow2_size + maxBufferSize), 0.0f);
    L.write_pos = L.max_lookback;
  #else
    L.history_cols = 2 * L.max_lookback + maxBufferSize;
    L.history.assign(static_cast<size_t>(Channels) * L.history_cols, 0.0f);
    L.write_pos = L.max_lookback;
  #endif
  }

  const int head_lookback = (kHeadKernelSize - 1) * _head_dilation;
  #if NAM_A2_RING_MODE == 1
  _head_pow2_size = next_pow2(head_lookback + maxBufferSize);
  _head_pow2_mask = _head_pow2_size - 1;
  _head_history.assign(static_cast<size_t>(Channels) * (_head_pow2_size + maxBufferSize), 0.0f);
  _head_write_pos = head_lookback;
  #else
  _head_history_cols = 2 * head_lookback + maxBufferSize;
  _head_history.assign(static_cast<size_t>(Channels) * _head_history_cols, 0.0f);
  _head_write_pos = head_lookback;
  #endif
}

// -----------------------------------------------------------------------------
// Ring-write helpers.
//   Mode 1: pow2 + tail mirror. Constant-time per block (one short memcpy
//   into the ring, one mirror refresh).
//   Mode 0: linear with periodic memmove rewind. When write_pos nears the
//   end of history, memmove the trailing max_lookback cols back to offset 0
//   and reset write_pos. That memmove is the jitter spike we're measuring.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_ring_write(Layer& L, int num_frames)
{
  #if NAM_A2_RING_MODE == 1
  const int mbs = GetMaxBufferSize();
  float* const hist = L.history.data();
  const float* const src = _layer_in.data();
  const int wp = L.write_pos;
  const int first = std::min(num_frames, L.pow2_size - wp);
  std::memcpy(hist + static_cast<size_t>(wp) * Channels, src, static_cast<size_t>(first) * Channels * sizeof(float));
  if (first < num_frames)
  {
    std::memcpy(hist, src + static_cast<size_t>(first) * Channels,
                static_cast<size_t>(num_frames - first) * Channels * sizeof(float));
  }
  std::memcpy(
    hist + static_cast<size_t>(L.pow2_size) * Channels, hist, static_cast<size_t>(mbs) * Channels * sizeof(float));
  L.write_pos = (wp + num_frames) & L.pow2_mask;
  #else
  if (L.write_pos + num_frames > L.history_cols)
  {
    const int keep = L.max_lookback;
    std::memmove(L.history.data(), L.history.data() + static_cast<size_t>(L.write_pos - keep) * Channels,
                 static_cast<size_t>(keep) * Channels * sizeof(float));
    L.write_pos = keep;
  }
  std::memcpy(L.history.data() + static_cast<size_t>(L.write_pos) * Channels, _layer_in.data(),
              static_cast<size_t>(num_frames) * Channels * sizeof(float));
  L.write_pos += num_frames;
  #endif
}

template <int Channels>
void A2FastModel<Channels>::_head_ring_write(int num_frames)
{
  #if NAM_A2_RING_MODE == 1
  const int mbs = GetMaxBufferSize();
  float* const hist = _head_history.data();
  const float* const src = _head_sum.data();
  const int wp = _head_write_pos;
  const int first = std::min(num_frames, _head_pow2_size - wp);
  std::memcpy(hist + static_cast<size_t>(wp) * Channels, src, static_cast<size_t>(first) * Channels * sizeof(float));
  if (first < num_frames)
  {
    std::memcpy(hist, src + static_cast<size_t>(first) * Channels,
                static_cast<size_t>(num_frames - first) * Channels * sizeof(float));
  }
  std::memcpy(
    hist + static_cast<size_t>(_head_pow2_size) * Channels, hist, static_cast<size_t>(mbs) * Channels * sizeof(float));
  _head_write_pos = (wp + num_frames) & _head_pow2_mask;
  #else
  const int keep = (kHeadKernelSize - 1) * _head_dilation;
  if (_head_write_pos + num_frames > _head_history_cols)
  {
    std::memmove(_head_history.data(), _head_history.data() + static_cast<size_t>(_head_write_pos - keep) * Channels,
                 static_cast<size_t>(keep) * Channels * sizeof(float));
    _head_write_pos = keep;
  }
  std::memcpy(_head_history.data() + static_cast<size_t>(_head_write_pos) * Channels, _head_sum.data(),
              static_cast<size_t>(num_frames) * Channels * sizeof(float));
  _head_write_pos += num_frames;
  #endif
}

// -----------------------------------------------------------------------------
// Per-layer forward pass. Reads current _layer_in, writes back into _layer_in
// after applying dilated conv + mixin + LeakyReLU + layer1x1 residual, and
// accumulates activations into _head_sum.
// -----------------------------------------------------------------------------
// Compile-time-specialized per-layer kernel. KernelSize is a template param
// so the K tap loop + per-tap weight offsets become compile-time constants;
// clang fully unrolls and can schedule FMAs across taps. Called from the
// runtime dispatcher below for each A2 kernel size (6 and 15).
template <int Channels>
template <int KernelSize>
void A2FastModel<Channels>::_layer_forward_k(Layer& L, const float* cond, int num_frames)
{
  constexpr int K = KernelSize;
  const int D = L.dilation;
  // Physical ring position of this block's first frame, offset by `taps_back *
  // D` samples into the past. In pow2 mode the position is wrapped by mask and
  // reads spanning the wrap land in the tail mirror; in linear mode write_pos
  // is monotonic and arithmetic is plain.
  #if NAM_A2_RING_MODE == 1
  const int mask = L.pow2_mask;
  auto tap_base_phys = [&](int taps_back) { return (L.write_pos - num_frames - taps_back * D) & mask; };
  #else
  const int base = L.write_pos - num_frames;
  auto tap_base_phys = [&](int taps_back) { return base - taps_back * D; };
  #endif

  // SIMD path keeps the exact same history and weight storage. No model rebuild.
  const float* windows[K];
  for (int k = 0; k < K; ++k)
    windows[k] = L.history.data() + static_cast<size_t>(tap_base_phys(K - 1 - k)) * Channels;
  const a2_simd::LayerView simdView{windows, L.conv_w.data(), L.conv_b.data(),
    L.mixin_w.data(), L.l1x1_w.data(), L.l1x1_b.data(), cond,
    _layer_in.data(), _head_sum.data(), K, num_frames};
#if defined(_OPENMP)
  if (!(Channels == 8 && NAM_A2FrameOMPEnabled(num_frames)) &&
      a2_simd::Process<Channels>(simdView)) return;
#else
  if (a2_simd::Process<Channels>(simdView)) return;
#endif

  // Two conv strategies, dispatched at compile time on Channels:
  //
  //   - Channels <= 4 (A2 nano): full-block tap-major. The z accumulator lives
  //     in the heap buffer across all taps, and for each tap the inner f-loop
  //     iterates over all num_frames. This gives clang frame-level
  //     parallelism — it vectorizes across 4 frames at a time, which matters
  //     more than weight-reload cost when the b-loop (3 wide) can't saturate
  //     NEON lanes on its own.
  //
  //   - Channels >= 8 (A2 standard): frame-tiled tap-major with T=4. ztile
  //     stays in NEON registers across all K taps, amortizing weight loads
  //     over 4 frames — equivalent to what a GEMM kernel does. Weight reuse
  //     matters here because the b-loop (8 wide) already saturates SIMD, so
  //     frame-level parallelism gives no extra headroom. The 1x1 residual is
  //     also tiled over the same T=4 frames so W1x1 loads are amortized.

  if constexpr (Channels == 3)
  {
    // Inner 3x3 GEMV fully unrolled: all 9 weights lifted into named consts
    // before the frame loop, the c-reduction kept in scalar temps a0/a1/a2 so
    // the compiler keeps them in FP registers across the frame loop. Mirrors
    // the nam2c --fused structure.
    float* z = _z.data();

    // Tap 0: seed z with conv_b (saves the memset-to-zero pass) and fold in
    // the first tap's FMAs.
    {
      const float* wk = &L.conv_w[0];
      const int tap_base = tap_base_phys(K - 1);
      const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
      const float w3 = wk[3], w4 = wk[4], w5 = wk[5];
      const float w6 = wk[6], w7 = wk[7], w8 = wk[8];
      const float cb0 = L.conv_b[0], cb1 = L.conv_b[1], cb2 = L.conv_b[2];
      for (int f = 0; f < num_frames; f++)
      {
        const float* src = &L.history[static_cast<size_t>(tap_base + f) * 3];
        float a0 = cb0 + w0 * src[0];
        float a1 = cb1 + w1 * src[0];
        float a2 = cb2 + w2 * src[0];
        a0 += w3 * src[1];
        a1 += w4 * src[1];
        a2 += w5 * src[1];
        a0 += w6 * src[2];
        a1 += w7 * src[2];
        a2 += w8 * src[2];
        float* zf = z + static_cast<size_t>(f) * 3;
        zf[0] = a0;
        zf[1] = a1;
        zf[2] = a2;
      }
    }

    // Taps 1..K-2: accumulate into z with the same unrolled inner kernel.
    for (int k = 1; k < K - 1; k++)
    {
      const float* wk = &L.conv_w[static_cast<size_t>(k) * 9];
      const int tap_base = tap_base_phys(K - 1 - k);
      const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
      const float w3 = wk[3], w4 = wk[4], w5 = wk[5];
      const float w6 = wk[6], w7 = wk[7], w8 = wk[8];
      for (int f = 0; f < num_frames; f++)
      {
        const float* src = &L.history[static_cast<size_t>(tap_base + f) * 3];
        float* zf = z + static_cast<size_t>(f) * 3;
        float a0 = zf[0] + w0 * src[0];
        float a1 = zf[1] + w1 * src[0];
        float a2 = zf[2] + w2 * src[0];
        a0 += w3 * src[1];
        a1 += w4 * src[1];
        a2 += w5 * src[1];
        a0 += w6 * src[2];
        a1 += w7 * src[2];
        a2 += w8 * src[2];
        zf[0] = a0;
        zf[1] = a1;
        zf[2] = a2;
      }
    }

    // Final tap (K-1, offset 0) fully inlined with the post-conv tail.
    // Everything runs on register-resident scalars:
    //   conv tap K-1 -> mixin -> LeakyReLU -> head_sum += -> layer1x1 residual.
    const float* wk_last = &L.conv_w[static_cast<size_t>(K - 1) * 9];
    const int tap_base_last = tap_base_phys(0);
    const float cw0 = wk_last[0], cw1 = wk_last[1], cw2 = wk_last[2];
    const float cw3 = wk_last[3], cw4 = wk_last[4], cw5 = wk_last[5];
    const float cw6 = wk_last[6], cw7 = wk_last[7], cw8 = wk_last[8];
    const float mw0 = L.mixin_w[0], mw1 = L.mixin_w[1], mw2 = L.mixin_w[2];
    // layer1x1 col-major: lw[b*3 + c] is weight from bottleneck b to output c.
    const float lw00 = L.l1x1_w[0], lw01 = L.l1x1_w[1], lw02 = L.l1x1_w[2];
    const float lw10 = L.l1x1_w[3], lw11 = L.l1x1_w[4], lw12 = L.l1x1_w[5];
    const float lw20 = L.l1x1_w[6], lw21 = L.l1x1_w[7], lw22 = L.l1x1_w[8];
    const float lb0 = L.l1x1_b[0], lb1 = L.l1x1_b[1], lb2 = L.l1x1_b[2];
    for (int f = 0; f < num_frames; f++)
    {
      const float* src = &L.history[static_cast<size_t>(tap_base_last + f) * 3];
      const float* zf_mem = z + static_cast<size_t>(f) * 3;
      // Final tap GEMV.
      float a0 = zf_mem[0] + cw0 * src[0];
      float a1 = zf_mem[1] + cw1 * src[0];
      float a2 = zf_mem[2] + cw2 * src[0];
      a0 += cw3 * src[1];
      a1 += cw4 * src[1];
      a2 += cw5 * src[1];
      a0 += cw6 * src[2];
      a1 += cw7 * src[2];
      a2 += cw8 * src[2];
      // Mixin + LeakyReLU.
      const float cf = cond[f];
      a0 += mw0 * cf;
      a1 += mw1 * cf;
      a2 += mw2 * cf;
      a0 = (a0 >= 0.0f) ? a0 : a0 * kLeakySlope;
      a1 = (a1 >= 0.0f) ? a1 : a1 * kLeakySlope;
      a2 = (a2 >= 0.0f) ? a2 : a2 * kLeakySlope;
      // Head sum accumulate.
      float* hsum = &_head_sum[static_cast<size_t>(f) * 3];
      hsum[0] += a0;
      hsum[1] += a1;
      hsum[2] += a2;
      // layer1x1 residual.
      float* lin = &_layer_in[static_cast<size_t>(f) * 3];
      lin[0] += lb0 + lw00 * a0 + lw10 * a1 + lw20 * a2;
      lin[1] += lb1 + lw01 * a0 + lw11 * a1 + lw21 * a2;
      lin[2] += lb2 + lw02 * a0 + lw12 * a1 + lw22 * a2;
    }
  }
  else
  {
    #if defined(_OPENMP)
    using MatCC = Eigen::Matrix<float, Channels, Channels>;
    using MatCDyn = Eigen::Matrix<float, Channels, Eigen::Dynamic>;
    using VecC = Eigen::Matrix<float, Channels, 1>;
    using RowDyn = Eigen::Matrix<float, 1, Eigen::Dynamic>;
    if (NAM_A2FrameOMPEnabled(num_frames))
    {
      const int maxThreads = NAM_A2FrameOMPThreads();
      const int minFramesPerThread = NAM_A2FrameOMPMinChunk();
      const int wantedChunks = std::max(1, (num_frames + minFramesPerThread - 1) / minFramesPerThread);
      const int chunks = std::max(1, std::min(maxThreads, wantedChunks));

      Eigen::Map<const VecC> conv_b_vec(L.conv_b.data());
      Eigen::Map<const VecC> mixin_vec(L.mixin_w.data());
      Eigen::Map<const MatCC> l1x1_mat(L.l1x1_w.data());
      Eigen::Map<const VecC> l1x1_b_vec(L.l1x1_b.data());

      #pragma omp parallel for schedule(static) num_threads(chunks)
      for (int chunk = 0; chunk < chunks; chunk++)
      {
        const int begin = (num_frames * chunk) / chunks;
        const int end = (num_frames * (chunk + 1)) / chunks;
        const int n = end - begin;
        if (n <= 0)
          continue;

        Eigen::Map<const RowDyn> cond_row(cond + begin, 1, n);
        Eigen::Map<MatCDyn> zblock(_z.data() + static_cast<size_t>(begin) * Channels, Channels, n);
        Eigen::Map<MatCDyn> hsum_block(_head_sum.data() + static_cast<size_t>(begin) * Channels, Channels, n);
        Eigen::Map<MatCDyn> lin_block(_layer_in.data() + static_cast<size_t>(begin) * Channels, Channels, n);

        zblock.setZero();

        for (int k = 0; k < K; k++)
        {
          const int tap_base = tap_base_phys(K - 1 - k) + begin;
          Eigen::Map<const MatCC> W(&L.conv_w[static_cast<size_t>(k) * Channels * Channels]);
          Eigen::Map<const MatCDyn> input_block(&L.history[static_cast<size_t>(tap_base) * Channels], Channels, n);
          zblock.noalias() += W * input_block;
        }

        zblock.colwise() += conv_b_vec;
        zblock.noalias() += mixin_vec * cond_row;
        zblock = (zblock.array() < 0.0f).select(zblock.array() * kLeakySlope, zblock.array());

        hsum_block += zblock;
        lin_block.noalias() += l1x1_mat * zblock;
        lin_block.colwise() += l1x1_b_vec;
      }

      return;
    }
    #endif
  #if NAM_A2_FRAME_TILE > 0
    if (num_frames <= 32)
    {
      // Multi-frame weight reuse adapted from mikeoliphant/NeuralAudio WaveNet.h
      // (MIT, Copyright (c) 2024 Mike Oliphant). Keep independent frame
      // accumulators in fixed aligned storage; no Eigen GEMM packing/allocation.
      constexpr int T = NAM_A2_FRAME_TILE;
      static_assert(T == 4 || T == 8, "Supported A2 frame tiles: 4 or 8");
      int f = 0;
      for (; f + T <= num_frames; f += T)
      {
        alignas(32) float a[T][Channels]{};
    #if defined(_M_X64) || defined(__SSE2__)
        if constexpr (T == 4)
        {
          __m128 a0 = _mm_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          __m128 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
          for (int k = 0; k < K; ++k)
          {
            const float* w = L.conv_w.data() + k * 64;
            const float* h = L.history.data() + (tap_base_phys(K - 1 - k) + f) * 8;
            for (int c = 0; c < 8; ++c)
            {
              const __m128 lo = _mm_loadu_ps(w + c * 8);
              const __m128 hi = _mm_loadu_ps(w + c * 8 + 4);
              const __m128 h0 = _mm_set1_ps(h[c]), h1 = _mm_set1_ps(h[8 + c]);
              const __m128 h2 = _mm_set1_ps(h[16 + c]), h3 = _mm_set1_ps(h[24 + c]);
              a0 = _mm_add_ps(a0, _mm_mul_ps(lo, h0));
              b0 = _mm_add_ps(b0, _mm_mul_ps(hi, h0));
              a1 = _mm_add_ps(a1, _mm_mul_ps(lo, h1));
              b1 = _mm_add_ps(b1, _mm_mul_ps(hi, h1));
              a2 = _mm_add_ps(a2, _mm_mul_ps(lo, h2));
              b2 = _mm_add_ps(b2, _mm_mul_ps(hi, h2));
              a3 = _mm_add_ps(a3, _mm_mul_ps(lo, h3));
              b3 = _mm_add_ps(b3, _mm_mul_ps(hi, h3));
            }
          }
          _mm_store_ps(a[0], a0);
          _mm_store_ps(a[0] + 4, b0);
          _mm_store_ps(a[1], a1);
          _mm_store_ps(a[1] + 4, b1);
          _mm_store_ps(a[2], a2);
          _mm_store_ps(a[2] + 4, b2);
          _mm_store_ps(a[3], a3);
          _mm_store_ps(a[3] + 4, b3);
        }
        else
    #endif
        {
          for (int k = 0; k < K; ++k)
          {
            const float* w = L.conv_w.data() + k * Channels * Channels;
            const float* h = L.history.data() + (tap_base_phys(K - 1 - k) + f) * Channels;
            for (int c = 0; c < Channels; ++c)
            {
              const float h0 = h[c], h1 = h[Channels + c];
              const float h2 = h[2 * Channels + c], h3 = h[3 * Channels + c];
              for (int o = 0; o < Channels; ++o)
              {
                const float wo = w[c * Channels + o];
                a[0][o] += wo * h0;
                a[1][o] += wo * h1;
                a[2][o] += wo * h2;
                a[3][o] += wo * h3;
                if constexpr (T == 8)
                {
                  a[4][o] += wo * h[4 * Channels + c];
                  a[5][o] += wo * h[5 * Channels + c];
                  a[6][o] += wo * h[6 * Channels + c];
                  a[7][o] += wo * h[7 * Channels + c];
                }
              }
            }
          }
        }
        for (int t = 0; t < T; ++t)
          std::copy_n(a[t], Channels, _z.data() + (f + t) * Channels);
      }
      // Odd and sub-tile blocks are processed immediately, without buffering latency.
      for (; f < num_frames; ++f)
      {
        float* z = _z.data() + f * Channels;
        std::fill_n(z, Channels, 0.0f);
        for (int k = 0; k < K; ++k)
        {
          const float* w = L.conv_w.data() + k * Channels * Channels;
          const float* h = L.history.data() + (tap_base_phys(K - 1 - k) + f) * Channels;
          for (int c = 0; c < Channels; ++c)
            for (int o = 0; o < Channels; ++o)
              z[o] += w[c * Channels + o] * h[c];
        }
      }
      for (int frame = 0; frame < num_frames; ++frame)
      {
        float* z = _z.data() + frame * Channels;
        float* sum = _head_sum.data() + frame * Channels;
        float* lin = _layer_in.data() + frame * Channels;
        for (int o = 0; o < Channels; ++o)
        {
          const float value = z[o] + L.conv_b[o] + L.mixin_w[o] * cond[frame];
          z[o] = value < 0 ? value * kLeakySlope : value;
          sum[o] += z[o];
          lin[o] += L.l1x1_b[o];
        }
        for (int c = 0; c < Channels; ++c)
          for (int o = 0; o < Channels; ++o)
            lin[o] += L.l1x1_w[c * Channels + o] * z[c];
      }
    }
    else
  #endif
    {
      // Use Eigen's tuned 8x8 × 8xN GEMM for the whole block at once. Unlike a
      // small-tile version, this hits Eigen's actual GEMM kernel (tuned for
      // inner dimensions of ~64) rather than its tiny-matrix fallback path.
      //
      // Compile-time improvements over the generic WaveNet path:
      //   - Channels and Bottleneck are template constants (no dynamic shape).
      //   - Per-layer buffers are pre-sized at SetMaxBufferSize; nothing resizes
      //     during process().
      //   - No FiLM / gating / head1x1 / grouped-conv branches.
      //   - No virtual dispatch / conditional on optional layer features.
      //   - All conv + post-conv ops operate on the full block — even the
      //     mixin, bias, activation, and 1x1 residual are Eigen block ops so
      //     they vectorize the same way the GEMMs do.
      using MatCC = Eigen::Matrix<float, Channels, Channels>;
      using MatCDyn = Eigen::Matrix<float, Channels, Eigen::Dynamic>;
      using VecC = Eigen::Matrix<float, Channels, 1>;
      using RowDyn = Eigen::Matrix<float, 1, Eigen::Dynamic>;

      Eigen::Map<const VecC> conv_b_vec(L.conv_b.data());
      Eigen::Map<const VecC> mixin_vec(L.mixin_w.data());
      Eigen::Map<const MatCC> l1x1_mat(L.l1x1_w.data());
      Eigen::Map<const VecC> l1x1_b_vec(L.l1x1_b.data());
      Eigen::Map<const RowDyn> cond_row(cond, 1, num_frames);

      Eigen::Map<MatCDyn> ztile(_z.data(), Channels, num_frames);
      Eigen::Map<MatCDyn> hsum_block(_head_sum.data(), Channels, num_frames);
      Eigen::Map<MatCDyn> lin_block(_layer_in.data(), Channels, num_frames);

      ztile.setZero();

      // Conv: one 8x8 × 8xN GEMM per tap.
      for (int k = 0; k < K; k++)
      {
        const int tap_base = tap_base_phys(K - 1 - k);
        Eigen::Map<const MatCC> W(&L.conv_w[static_cast<size_t>(k) * Channels * Channels]);
        Eigen::Map<const MatCDyn> input_block(
          &L.history[static_cast<size_t>(tap_base) * Channels], Channels, num_frames);
        ztile.noalias() += W * input_block;
      }

      // Post-conv: bias, mixin, LeakyReLU, head_sum, 1x1 residual — all block ops.
      ztile.colwise() += conv_b_vec;
      ztile.noalias() += mixin_vec * cond_row; // rank-1 outer product
      ztile = (ztile.array() < 0.0f).select(ztile.array() * kLeakySlope, ztile.array());
      hsum_block += ztile;
      lin_block.noalias() += l1x1_mat * ztile; // 8x8 × 8xN GEMM
      lin_block.colwise() += l1x1_b_vec;
    }
  }
}

template <int Channels>
void A2FastModel<Channels>::_layer_forward_smooth(Layer& L, const float* cond, int frames)
{
  // Interpolating each weight per sample, (W + a dW) x, equals W x + a (dW x): the products are
  // block GEMMs as in the stationary path (Eigen, no allocation for these fixed-row maps), and
  // only the per-frame alpha scaling is scalar. Deltas that are all zero (a hypernetwork that
  // leaves the dilated conv alone) cost nothing.
  _ring_write(L, frames);
  const int K = L.kernel_size;
  const int D = L.dilation;
#if NAM_A2_RING_MODE == 1
  const int mask = L.pow2_mask;
  auto tap_base = [&](int back) { return (L.write_pos - frames - back * D) & mask; };
#else
  const int base = L.write_pos - frames;
  auto tap_base = [&](int back) { return base - back * D; };
#endif
  std::array<const float*, 15> windows{};
  for (int k = 0; k < K; ++k)
    windows[k] = L.history.data() + static_cast<size_t>(tap_base(K - 1 - k)) * Channels;
  const a2_simd::LayerView baseView{windows.data(), L.conv_w.data(), L.conv_b.data(),
    L.mixin_w.data(), L.l1x1_w.data(), L.l1x1_b.data(), cond,
    _layer_in.data(), _head_sum.data(), K, frames};
  const a2_simd::RampView rampView{baseView, _block_alphas, L.conv_delta.data(),
    L.conv_b_delta.data(), L.mixin_delta.data(), L.l1x1_delta.data(),
    L.l1x1_b_delta.data(), L.conv_ramps, L.l1x1_ramps};
  if (a2_simd::ProcessRamp<Channels>(rampView)) return;

  using MatCC = Eigen::Matrix<float, Channels, Channels>;
  using MatCDyn = Eigen::Matrix<float, Channels, Eigen::Dynamic>;
  Eigen::Map<MatCDyn> z(_z.data(), Channels, frames);
  Eigen::Map<MatCDyn> zd(_zd.data(), Channels, frames);
  Eigen::Map<MatCDyn> lin(_layer_in.data(), Channels, frames);
  const float* alpha = _block_alphas;

  z.setZero();
  for (int k = 0; k < K; ++k)
  {
    Eigen::Map<const MatCDyn> x(&L.history[static_cast<size_t>(tap_base(K - 1 - k)) * Channels], Channels, frames);
    z.noalias() += Eigen::Map<const MatCC>(&L.conv_w[static_cast<size_t>(k) * Channels * Channels]) * x;
  }
  if (L.conv_ramps)
  {
    zd.setZero();
    for (int k = 0; k < K; ++k)
    {
      Eigen::Map<const MatCDyn> x(&L.history[static_cast<size_t>(tap_base(K - 1 - k)) * Channels], Channels, frames);
      zd.noalias() += Eigen::Map<const MatCC>(&L.conv_delta[static_cast<size_t>(k) * Channels * Channels]) * x;
    }
    for (int f = 0; f < frames; ++f)
      z.col(f) += alpha[f] * zd.col(f);
  }
  float* hsum = _head_sum.data();
  for (int f = 0; f < frames; ++f)
  {
    const float a = alpha[f];
    float* zf = _z.data() + static_cast<size_t>(f) * Channels;
    float* sf = hsum + static_cast<size_t>(f) * Channels;
    for (int o = 0; o < Channels; ++o)
    {
      const float v = zf[o] + L.conv_b[o] + a * L.conv_b_delta[o] + (L.mixin_w[o] + a * L.mixin_delta[o]) * cond[f];
      zf[o] = v < 0 ? v * kLeakySlope : v;
      sf[o] += zf[o];
    }
  }
  lin.noalias() += Eigen::Map<const MatCC>(L.l1x1_w.data()) * z;
  if (L.l1x1_ramps)
  {
    zd.noalias() = Eigen::Map<const MatCC>(L.l1x1_delta.data()) * z;
    for (int f = 0; f < frames; ++f)
      lin.col(f) += alpha[f] * zd.col(f);
  }
  for (int f = 0; f < frames; ++f)
  {
    const float a = alpha[f];
    float* lf = _layer_in.data() + static_cast<size_t>(f) * Channels;
    for (int o = 0; o < Channels; ++o)
      lf[o] += L.l1x1_b[o] + a * L.l1x1_b_delta[o];
  }
}

// Runtime dispatcher: selects the K-specialized kernel for this layer.
// For the A2 shape the detector only admits K in {6, 15}; any other value
// here means something passed the detector that shouldn't have.
template <int Channels>
void A2FastModel<Channels>::_layer_forward(int layer_idx, const float* cond, int num_frames)
{
  Layer& L = _layers[layer_idx];
  _ring_write(L, num_frames);
  switch (L.kernel_size)
  {
    case 6: _layer_forward_k<6>(L, cond, num_frames); break;
    case 15: _layer_forward_k<15>(L, cond, num_frames); break;
    default: throw std::runtime_error("A2FastModel: unexpected kernel_size " + std::to_string(L.kernel_size));
  }
}

// -----------------------------------------------------------------------------
// Head: K=16 dilation-1 conv from Channels to 1, plus bias + scale.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_head_forward(float* output, int num_frames)
{
  _head_ring_write(num_frames);
  #if NAM_A2_RING_MODE == 1
  const int mask = _head_pow2_mask;
  auto col_of = [&](int f, int k) { return (_head_write_pos - num_frames + f - (kHeadKernelSize - 1 - k) * _head_dilation) & mask; };
  #else
  const int base = _head_write_pos - num_frames;
  auto col_of = [&](int f, int k) { return base + f - (kHeadKernelSize - 1 - k) * _head_dilation; };
  #endif

  for (int f = 0; f < num_frames; f++)
  {
    float y = _head_b;
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      const int col = col_of(f, k);
      const float* src = &_head_history[static_cast<size_t>(col) * Channels];
      const float* wk = _head_w[k].data();
      for (int b = 0; b < Channels; b++)
        y += wk[b] * src[b];
    }
    output[f] = y * _head_scale;
  }
}

// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_head_forward_smooth(float* output, int frames)
{
  _head_ring_write(frames);
#if NAM_A2_RING_MODE == 1
  const int mask = _head_pow2_mask;
  auto col = [&](int f, int k) {
    return (_head_write_pos - frames + f - (kHeadKernelSize - 1 - k) * _head_dilation) & mask;
  };
#else
  const int base = _head_write_pos - frames;
  auto col = [&](int f, int k) { return base + f - (kHeadKernelSize - 1 - k) * _head_dilation; };
#endif
  for (int f = 0; f < frames; ++f) {
    const float a = _block_alphas[f];
    float y = _head_b + a * _head_b_delta;
    for (int k = 0; k < kHeadKernelSize; ++k) {
      const float* h = _head_history.data() + static_cast<size_t>(col(f, k)) * Channels;
      for (int c = 0; c < Channels; ++c)
        y += (_head_w[k][c] + a * _head_delta[k][c]) * h[c];
    }
    output[f] = y * (_head_scale + a * _head_scale_delta);
  }
}

// Planar history backend: all 23 layers and the head use time lanes.
template<int Channels>
void A2FastModel<Channels>::_process_planar(const NAM_SAMPLE* in,int inputStride,NAM_SAMPLE* out,int outputStride,int frames)
{
  const int padded=frames+a2_planar::Ring<Channels>::pad;
  for(int f=0;f<frames;++f)_cond[f]=static_cast<float>(in[static_cast<size_t>(f)*inputStride]);
  std::fill(_cond.begin()+frames,_cond.begin()+padded,0.f);
  const float* alpha=nullptr;
  if(_block_alphas) {
    std::copy_n(_block_alphas,frames,_planar_alphas.data());
    std::fill(_planar_alphas.begin()+frames,_planar_alphas.begin()+padded,0.f);
    alpha=_planar_alphas.data();
  }
  auto& first=_planar_layers.front();
  for(int c=0;c<Channels;++c) {
    float* p=first.write()+static_cast<size_t>(c)*first.stride;
    for(int f=0;f<frames;++f)p[f]=_cond[f]*(_rechannel_w[c]+(alpha?alpha[f]*_rechannel_delta[c]:0.f));
  }
  bool parallel=false;
#if defined(_OPENMP)
  if constexpr(Channels==8)parallel=!alpha&&NAM_A2FrameOMPEnabled(frames);
#endif
  for(int i=0;i<kNumLayers;++i) {
    auto& ring=_planar_layers[i]; auto& l=_layers[i];
    ring.sync(frames);
    std::array<int,15> offsets{};
    for(int k=0;k<l.kernel_size;++k)offsets[k]=ring.offset((l.kernel_size-1-k)*l.dilation);
    const bool last=i==kNumLayers-1;
    auto& next=_planar_layers[last?i:i+1];
    const a2_planar::LayerView view{
      ring.data.data(),ring.stride,offsets.data(),l.kernel_size,
      _cond.data(),alpha,l.conv_w.data(),l.conv_b.data(),l.mixin_w.data(),
      l.l1x1_w.data(),l.l1x1_b.data(),l.conv_delta.data(),l.conv_b_delta.data(),
      l.mixin_delta.data(),l.l1x1_delta.data(),l.l1x1_b_delta.data(),
      l.conv_ramps,l.l1x1_ramps,i==0,last,
      _planar_head.write(),last?nullptr:next.write(),_planar_head.stride,next.stride};
    _planar_backend.layer(view,frames,parallel); ring.advance(frames);
  }
  _planar_head.sync(frames);
  std::array<int,kHeadKernelSize> offsets{};
  for(int k=0;k<kHeadKernelSize;++k)offsets[k]=_planar_head.offset((kHeadKernelSize-1-k)*_head_dilation);
  const a2_planar::HeadView<Channels> head{
    _planar_head.data.data(),_planar_head.stride,offsets.data(),_head_w.data(),_head_delta.data(),
    _head_b,_head_b_delta,_head_scale,_head_scale_delta,alpha,_head_out.data()};
  _planar_backend.head(head,frames); _planar_head.advance(frames);
  for(int f=0;f<frames;++f)out[static_cast<size_t>(f)*outputStride]=static_cast<NAM_SAMPLE>(_head_out[f]);
}
template<int Channels>
void A2FastModel<Channels>::prewarm(const NAM_SAMPLE* constantInput,NAM_SAMPLE* constantOutput)
{
  if(!_use_planar||_block_alphas){DSP::prewarm(constantInput,constantOutput);return;}
  if(GetMaxBufferSize()==0)SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);
  const float x=constantInput?static_cast<float>(constantInput[0]):0.f;
  std::array<float,Channels> state{},sum{};
  for(int c=0;c<Channels;++c)state[c]=x*_rechannel_w[c];
  for(int i=0;i<kNumLayers;++i) {
    _planar_layers[i].fill(state);
    const auto& l=_layers[i]; std::array<float,Channels> a{},next{};
    for(int o=0;o<Channels;++o) {
      float z=l.conv_b[o];
      for(int k=0;k<l.kernel_size;++k)for(int c=0;c<Channels;++c)z+=state[c]*l.conv_w[(k*Channels+c)*Channels+o];
      z+=x*l.mixin_w[o]; a[o]=std::max(z,.01f*z);sum[o]+=a[o];
    }
    for(int o=0;o<Channels;++o) {
      float r=l.l1x1_b[o];for(int c=0;c<Channels;++c)r+=a[c]*l.l1x1_w[c*Channels+o];
      next[o]=state[o]+r;
    }
    state=next;
  }
  _planar_head.fill(sum);
  float y=_head_b;for(int k=0;k<kHeadKernelSize;++k)for(int c=0;c<Channels;++c)y+=sum[c]*_head_w[k][c];
  if(constantOutput)constantOutput[0]=static_cast<NAM_SAMPLE>(y*_head_scale);
}

// DSP::process override
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::process(NAM_SAMPLE** input, NAM_SAMPLE** output, int num_frames)
{
  process_strided(input[0], 1, output[0], 1, num_frames);
}

template <int Channels>
void A2FastModel<Channels>::process_strided(const NAM_SAMPLE* in0, int inputStride, NAM_SAMPLE* out0,
                                           int outputStride, int num_frames)
{
  if(num_frames<=0)return;
  if(num_frames>GetMaxBufferSize())SetMaxBufferSize(num_frames);
  if(_use_planar) {_process_planar(in0,inputStride,out0,outputStride,num_frames);return;}

  // Rechannel: layer_in[c, f] = _rechannel_w[c] * input[f] for c in Channels.
  // Also prepare float cond buffer (input copied to float for inner loops).
  float* cond = _cond.data();
  for (int f = 0; f < num_frames; f++)
  {
    const float x = static_cast<float>(in0[static_cast<size_t>(f) * inputStride]);
    cond[f] = x;
    float* lin = &_layer_in[static_cast<size_t>(f) * Channels];
    if (_block_alphas) {
      const float a = _block_alphas[f];
      for (int c = 0; c < Channels; c++)
        lin[c] = (_rechannel_w[c] + a * _rechannel_delta[c]) * x;
    } else {
      for (int c = 0; c < Channels; c++)
        lin[c] = _rechannel_w[c] * x;
    }
  }

  // Zero head accumulator.
  std::memset(_head_sum.data(), 0, static_cast<size_t>(num_frames) * Channels * sizeof(float));

  for (int li = 0; li < kNumLayers; li++) {
    if (_block_alphas)
      _layer_forward_smooth(_layers[li], cond, num_frames);
    else
      _layer_forward(li, cond, num_frames);
  }

  // Output.
  float* head_out = _head_out.data();
  if (_block_alphas)
    _head_forward_smooth(head_out, num_frames);
  else
    _head_forward(head_out, num_frames);
  for (int f = 0; f < num_frames; f++)
    out0[static_cast<size_t>(f) * outputStride] = static_cast<NAM_SAMPLE>(head_out[f]);
}

// -----------------------------------------------------------------------------
// A2FastConfig — wraps the constructed DSP behind the ModelConfig interface.
// -----------------------------------------------------------------------------
struct A2FastConfig : public ModelConfig
{
  int channels = 0;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override
  {
    if (channels == 3)
      return std::make_unique<A2FastModel<3>>(std::move(weights), sampleRate);
    if (channels == 8)
      return std::make_unique<A2FastModel<8>>(std::move(weights), sampleRate);
    throw std::runtime_error("A2FastConfig: unsupported channel count " + std::to_string(channels));
  }
};

// -----------------------------------------------------------------------------
// Detector helpers
// -----------------------------------------------------------------------------
bool close_to(float v, float target)
{
  return std::fabs(v - target) <= 1e-7f;
}

bool all_none_strings(const nlohmann::json& j)
{
  if (!j.is_array())
    return false;
  for (const auto& e : j)
  {
    if (!e.is_string() || e.get<std::string>() != "none")
      return false;
  }
  return true;
}

bool all_null(const nlohmann::json& j)
{
  if (!j.is_array())
    return false;
  for (const auto& e : j)
  {
    if (!e.is_null())
      return false;
  }
  return true;
}

bool film_inactive(const nlohmann::json& layer, const char* key)
{
  auto it = layer.find(key);
  if (it == layer.end() || it->is_null())
    return true;
  if (it->is_boolean())
    return !it->get<bool>();
  if (it->is_object())
    return !it->value("active", false);
  return false;
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------
void SetFrameOMPRuntimeConfig(const bool enabled, const int threads, const int minFrames, const int minChunk)
{
#if defined(_OPENMP)
  auto& runtime = NAM_A2FrameOMPRuntime();
  runtime.enabled.store(enabled ? 1 : 0);
  runtime.threads.store(NAM_A2RuntimeClamp(threads, 0, 64));
  runtime.minFrames.store(NAM_A2RuntimeClamp(minFrames, 1, 1048576));
  runtime.minChunk.store(NAM_A2RuntimeClamp(minChunk, 32, 1048576));
#else
  (void)enabled;
  (void)threads;
  (void)minFrames;
  (void)minChunk;
#endif
}

bool is_a2_fast_dsp(const nam::DSP* dsp)
{
  return dynamic_cast<const A2FastModel<3>*>(dsp) != nullptr
         || dynamic_cast<const A2FastModel<8>*>(dsp) != nullptr;
}

bool is_a2_shape(const nlohmann::json& config, int* channels)
{
  // Exactly one layer array
  auto layers_it = config.find("layers");
  if (layers_it == config.end() || !layers_it->is_array() || layers_it->size() != 1)
    return false;

  // No post-stack head
  auto head_it = config.find("head");
  if (head_it != config.end() && !head_it->is_null())
    return false;

  // No conditioning DSP. When given a non-null condition_dsp the generic WaveNet
  // builds a nested model and routes the conditioning signal through it before the
  // layer stack; the fast path has no such stage and feeds the raw input as the
  // condition. The condition DSP carries its own weights, so the parent weight
  // stream is identical with or without it and the loader cannot detect the
  // difference -- the detector must reject it here, or the fast path would silently
  // produce different audio than the model it replaces.
  auto cond_it = config.find("condition_dsp");
  if (cond_it != config.end() && !cond_it->is_null())
    return false;

  // head_scale is loaded from the trailing weight, but require the field to
  // stay schema-compatible with the generic WaveNet parser.
  auto hs_it = config.find("head_scale");
  if (hs_it == config.end() || !hs_it->is_number())
    return false;

  // in_channels defaults to 1, must be 1
  if (config.value("in_channels", 1) != 1)
    return false;

  const auto& la = (*layers_it)[0];

  if (la.value("input_size", 0) != 1)
    return false;
  if (la.value("condition_size", 0) != 1)
    return false;

  const int ch = la.value("channels", 0);
  const int bn = la.value("bottleneck", 0);
  if (ch != bn)
    return false;
  if (ch != 3 && ch != 8)
    return false;

  // kernel_sizes must match kKernelSizes exactly
  auto ks_it = la.find("kernel_sizes");
  if (ks_it == la.end() || !ks_it->is_array() || ks_it->size() != kNumLayers)
    return false;
  for (int i = 0; i < kNumLayers; i++)
  {
    if (!(*ks_it)[i].is_number_integer() || (*ks_it)[i].get<int>() != kKernelSizes[i])
      return false;
  }

  // dilations must match kDilations exactly
  auto dl_it = la.find("dilations");
  if (dl_it == la.end() || !dl_it->is_array() || dl_it->size() != kNumLayers)
    return false;
  for (int i = 0; i < kNumLayers; i++)
  {
    if (!(*dl_it)[i].is_number_integer() || (*dl_it)[i].get<int>() != kDilations[i])
      return false;
  }

  // activation: all LeakyReLU(0.01)
  auto act_it = la.find("activation");
  if (act_it == la.end() || !act_it->is_array() || act_it->size() != kNumLayers)
    return false;
  for (const auto& a : *act_it)
  {
    if (!a.is_object() || a.value("type", std::string()) != "LeakyReLU")
      return false;
    if (!close_to(a.value("negative_slope", 0.0f), kLeakySlope))
      return false;
  }

  // gating_mode: all "none" (or field absent)
  auto gm_it = la.find("gating_mode");
  if (gm_it != la.end() && !gm_it->is_null())
  {
    if (!all_none_strings(*gm_it) || gm_it->size() != kNumLayers)
      return false;
  }

  // Legacy boolean `gated` (the pre-gating_mode schema): the generic parser maps
  // gated==true to GATED layers, which the fast path does not implement. A genuinely
  // gated model has a larger weight stream and the loader would throw, but reject it
  // here so the boundary is enforced by the detector rather than a downstream error.
  auto gated_it = la.find("gated");
  if (gated_it != la.end() && gated_it->is_boolean() && gated_it->get<bool>())
    return false;

  // secondary_activation: all null (or field absent)
  auto sa_it = la.find("secondary_activation");
  if (sa_it != la.end() && !sa_it->is_null())
  {
    if (!all_null(*sa_it) || sa_it->size() != kNumLayers)
      return false;
  }

  // head1x1 inactive
  auto h1x1_it = la.find("head1x1");
  if (h1x1_it != la.end() && h1x1_it->is_object() && h1x1_it->value("active", false))
    return false;

  // layer1x1 active with groups=1
  auto l1x1_it = la.find("layer1x1");
  if (l1x1_it == la.end() || !l1x1_it->is_object())
    return false;
  if (!l1x1_it->value("active", false))
    return false;
  if (l1x1_it->value("groups", 1) != 1)
    return false;

  // Layer-array head rechannel: k=16, out_channels=1, bias=true
  auto lah_it = la.find("head");
  if (lah_it == la.end() || !lah_it->is_object())
    return false;
  if (lah_it->value("out_channels", 0) != 1)
    return false;
  if (lah_it->value("kernel_size", 0) != kHeadKernelSize)
    return false;
  if (lah_it->value("head_dilation", 1) != 1)
    return false;
  if (!lah_it->value("bias", false))
    return false;

  // No FiLM anywhere
  for (const char* key : {"conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
                          "activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film"})
  {
    if (!film_inactive(la, key))
      return false;
  }

  // No grouped convolutions
  if (la.value("groups_input", 1) != 1)
    return false;
  if (la.value("groups_input_mixin", 1) != 1)
    return false;

  // Not slimmable
  auto slim_it = la.find("slimmable");
  if (slim_it != la.end() && !slim_it->is_null())
    return false;

  if (channels)
    *channels = ch;
  return true;
}

std::unique_ptr<ModelConfig> create_a2_fast_config(const nlohmann::json& config, double sampleRate)
{
  (void)sampleRate;
  int ch = 0;
  if (!is_a2_shape(config, &ch))
    throw std::runtime_error("create_a2_fast_config: config does not match A2 shape");
  auto out = std::make_unique<A2FastConfig>();
  out->channels = ch;
  return out;
}

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

namespace nam::a2
{
namespace
{
std::atomic<Factory> factory{nullptr};

class FactoryConfig final : public ModelConfig
{
public:
  FactoryConfig(SlimmingMode mode, std::unique_ptr<ModelConfig> fallback)
  : _mode(mode), _fallback(std::move(fallback))
  {
  }

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override
  {
    if (const auto external = factory.load(); external != nullptr && sampleRate == kSampleRate)
      if (auto model = external(_mode, weights))
        return model;
    return _fallback->create(std::move(weights), sampleRate);
  }

private:
  SlimmingMode _mode;
  std::unique_ptr<ModelConfig> _fallback;
};
} // namespace

Factory set_factory(Factory external)
{
  return factory.exchange(external);
}

std::unique_ptr<ModelConfig> create_a2_fast_config(const nlohmann::json& config, double sampleRate)
{
  int channels = 0;
  if (!is_a2_shape(config, &channels))
    throw std::runtime_error("create_a2_fast_config: config does not match A2 shape");
  auto fallback = wavenet::a2_fast::create_a2_fast_config(config, sampleRate);
  return std::make_unique<FactoryConfig>(channels == 3 ? SlimmingMode::Lite : SlimmingMode::Full,
                                        std::move(fallback));
}
} // namespace nam::a2

#endif // NAM_ENABLE_A2_FAST
