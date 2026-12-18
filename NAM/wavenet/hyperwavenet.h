#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "../debug_param_api_guard.h"
#include "../hypernet.h"
#include "../model_config.h"
#include "../parametric_control.h"
#include "model.h"
#include "../kernel_weight_smoothing.h"

namespace nam
{
namespace wavenet
{

/// WaveNet whose weights are regenerated from the controls by a hypernetwork.
///
/// By default this model does not smooth: every changed control vector regenerates
/// and installs the complete weight set before the next process() call.
/// The optional plugin-side weight interpolation is explicitly enabled through
/// ConfigureWeightSmoothing(). Unlike older control-parameter ramps (which
/// recalculated the hypernetwork every block), it runs the hypernetwork only
/// once per destination and interpolates *weights*, with one DSP network.

class HyperWaveNet : public WaveNet, public IParametricControl, public kernel_weight_smoothing::WeightSmoothingControl
{
public:
  // `condition_dsp` remains in the constructor signature to mirror the WaveNet base
  // and keep the eventual nested-DSP extension localized to the config parser plus
  // weight-splitting path. The current loader rejects condition_dsp exports because
  // delta_map export_offset values are defined only against the top-level WaveNet
  // weight blob today.
  HyperWaveNet(int in_channels, const std::vector<LayerArrayParams>& layer_array_params, float head_scale,
               bool with_head, std::optional<HeadParams> head_params, std::unique_ptr<DSP> condition_dsp,
               std::vector<ParamSpec> param_specs, const nam::HypernetSpec& hypernet_spec,
               std::vector<float> base_weights, std::span<const float> hypernet_state, double sample_rate);

  void SetParams(std::span<const float> params) override;
  std::span<const float> GetParams() const override;
  int ParamDim() const override;
  const std::vector<ParamSpec>& GetParamSpecs() const override;

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, int num_frames) override;

  using WaveNet::prewarm;
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override
  {
    // Processing applies pending control values before filling the history.
    // The static WaveNet cache can otherwise reuse history for the previous weights.
    DSP::prewarm(constantInput, constantOutput);
  }

  // Opt-in, allocation-free single-network weight interpolation. The
  // hypernetwork runs once per SetParams; intermediate updates only load
  // interpolated weights into the *same* WaveNet. 0 disables smoothing.
  // Intended for model sample rate. The host must serialize this with process.
  void ConfigureWeightSmoothing(int transition_frames, int step_frames) noexcept;
  [[nodiscard]] bool HasActiveWeightSmoothing() const noexcept;
  void ConfigureKernelSmoothing(int transition_frames, int curve) noexcept;

protected:
  void SetMaxBufferSize(int maxBufferSize) override;

private:
  std::vector<ParamSpec> _param_specs;
  std::vector<float> _params;
  std::vector<float> _base_weights;
  std::vector<float> _conditioned;
  std::vector<float> _smoothed_weights;
  std::vector<float> _start_weights;
  std::vector<float> _kernel_alphas;
  int _kernel_curve = 0;
  nam::Hypernetwork _hypernet;
  std::vector<NAM_SAMPLE*> _smooth_input_ptrs;
  std::vector<NAM_SAMPLE*> _smooth_output_ptrs;
  bool _has_applied_weights = false;
  int _smooth_frames = 0;
  int _smooth_step_frames = 1;
  int _smooth_step_remaining = 0;
  int _smooth_position = 0;
  bool _dirty = true;
  int _param_dim = 0;
  mutable std::atomic_flag _debug_param_api_active = ATOMIC_FLAG_INIT;
};

struct HyperWaveNetConfig : public ModelConfig
{
  // This keeps the full parsed WaveNet config so adding nested condition_dsp support
  // later is a loader concern rather than a DSP redesign. For now
  // create_hyperwavenet_config() rejects condition_dsp explicitly.
  WaveNetConfig inner;
  std::vector<ParamSpec> params;
  nam::HypernetSpec hypernet;
  // Set only by the strict JSON shape detector; direct configs retain the generic backend.
  std::unique_ptr<ModelConfig> fast_audio_config;

  HyperWaveNetConfig() = default;
  HyperWaveNetConfig(HyperWaveNetConfig&&) = default;
  HyperWaveNetConfig& operator=(HyperWaveNetConfig&&) = default;
  HyperWaveNetConfig(const HyperWaveNetConfig&) = delete;
  HyperWaveNetConfig& operator=(const HyperWaveNetConfig&) = delete;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override;
};

std::unique_ptr<ModelConfig> create_hyperwavenet_config(const nlohmann::json& config, double sampleRate);

} // namespace wavenet
} // namespace nam
