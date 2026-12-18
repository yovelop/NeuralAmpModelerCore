#include "hyperwavenet.h"
#include "../kernel_weight_smoothing.h"
#include "a2_fast.h"
#include "film_a2.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "../registry.h"
#include "../parametric_version.h"

namespace
{

std::vector<float> nominal_from_specs(const std::vector<nam::ParamSpec>& specs)
{
  std::vector<float> nominal;
  nominal.reserve(specs.size());
  for (const auto& spec : specs)
    nominal.push_back(spec.defaultValue);
  return nominal;
}

#if defined(NAM_ENABLE_A2_FAST)
// Composition avoids allocating an unused generic WaveNet alongside the fast model.
// Controls and audio processing have the same externally serialized contract as HyperWaveNet.
class FastHyperWaveNet final : public nam::DSP, public nam::IParametricControl,
                               public nam::kernel_weight_smoothing::WeightSmoothingControl
{
public:
  FastHyperWaveNet(std::unique_ptr<nam::DSP> audio, std::vector<nam::ParamSpec> specs, const nam::HypernetSpec& spec,
                   std::vector<float> base, std::span<const float> state, double rate, int filmChannels=0)
  : DSP(1, 1, rate)
  , _audio(std::move(audio))
  , _specs(std::move(specs))
  , _params(nominal_from_specs(_specs))
  , _base(std::move(base))
  , _conditioned(_base)
  , _hypernet(spec, _specs, state)
  , _filmChannels(filmChannels)
  , _filmBase(static_cast<size_t>(2*nam::wavenet::a2_fast::kNumLayers*filmChannels),0.f)
  , _filmCoefficients(_filmBase)
  {
    _weights = dynamic_cast<nam::wavenet::a2_fast::MutableWeights*>(_audio.get());
    if (!_weights)
      throw std::logic_error("FastHyperWaveNet requires mutable audio weights");
    if (_specs.empty())
      throw std::invalid_argument("HyperWaveNet: no controls");
    _hypernet.ValidateParams(_params);
    _audio->SetPrewarmOnReset(false);
  }

  void SetParams(std::span<const float> values) override
  {
    nam::DebugParamApiGuard guard(_debug_param_api_active);
    _hypernet.ValidateParams(values);
    if (!std::equal(values.begin(), values.end(), _params.begin()))
    {
      std::copy(values.begin(), values.end(), _params.begin());
      _dirty = true;
    }
  }
  std::span<const float> GetParams() const override
  {
    nam::DebugParamApiGuard guard(_debug_param_api_active);
    return _params;
  }
  int ParamDim() const override { return static_cast<int>(_params.size()); }
  const std::vector<nam::ParamSpec>& GetParamSpecs() const override { return _specs; }
  int GetPrewarmSamples() override { return _audio->GetPrewarmSamples(); }
  void ConfigureKernelSmoothing(int frames, int curve) noexcept override
  {
    (void)curve; // NeuralAudio always uses linear time interpolation.
    if (HasActiveWeightSmoothing()) return;
    _smooth_frames = std::max(0, frames);
    _smooth_position = _smooth_frames;
  }
  bool HasActiveWeightSmoothing() const noexcept override
  {
    return _smooth_frames > 0 && _has_applied && _smooth_position < _smooth_frames;
  }
  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, int frames) override
  {
    nam::DebugParamApiGuard guard(_debug_param_api_active);
    if (frames <= 0) return;
    if (frames > GetMaxBufferSize()) SetMaxBufferSize(frames);
    if (_dirty)
    {
      if (HasActiveWeightSmoothing()) {
        const int last = std::max(0, _smooth_position - 1);
        const float a = static_cast<float>(last) / static_cast<float>(_smooth_frames);
        for (size_t i = 0; i < _current.size(); ++i)
          _current[i] = _start[i] + a * (_conditioned[i] - _start[i]);
      }
      if (_filmChannels) {
        _hypernet.ApplyConditioning(_filmBase, _params, _filmCoefficients);
        nam::wavenet::FoldFilmA2Weights(_base,_filmCoefficients,_filmChannels,_conditioned);
      } else {
        _hypernet.ApplyConditioning(_base, _params, _conditioned);
      }
      if (!_has_applied || _smooth_frames == 0) {
        _weights->SetWeights(_conditioned);
        _current = _conditioned;
        _has_applied = true;
        _smooth_position = _smooth_frames;
      } else if (_current == _conditioned) {
        _weights->SetWeights(_conditioned);
        _smooth_position = _smooth_frames;
      } else {
        _start = _current;
        _weights->SetWeightRamp(_start, _conditioned);
        _smooth_position = 0;
      }
      _dirty = false;
    }
    if (!HasActiveWeightSmoothing()) {
      _audio->process(input, output, frames);
      return;
    }
    for (int f = 0; f < frames; ++f) {
      const int position = std::min(_smooth_frames, _smooth_position + f);
      _kernel_alphas[static_cast<size_t>(f)] =
        static_cast<float>(position) / static_cast<float>(_smooth_frames);
    }
    _weights->SetBlockAlphas(_kernel_alphas.data());
    _audio->process(input, output, frames);
    _weights->SetBlockAlphas(nullptr);
    _smooth_position = std::min(_smooth_frames, _smooth_position + frames);
    if (_smooth_position == _smooth_frames) {
      _current = _conditioned;
      _weights->SetWeights(_conditioned);
    }
  }

protected:
  void SetMaxBufferSize(int size) override
  {
    DSP::SetMaxBufferSize(size);
    _audio->Reset(mExternalSampleRate, size);
    _kernel_alphas.resize(static_cast<size_t>(size));
    _has_applied = false;
    _dirty = true;
    _smooth_position = _smooth_frames;
  }

private:
  std::unique_ptr<nam::DSP> _audio;
  nam::wavenet::a2_fast::MutableWeights* _weights;
  std::vector<nam::ParamSpec> _specs;
  std::vector<float> _params, _base, _conditioned;
  std::vector<float> _current = _base, _start = _base;
  std::vector<float> _kernel_alphas;
  nam::Hypernetwork _hypernet;
  int _filmChannels=0;
  std::vector<float> _filmBase,_filmCoefficients;
  int _smooth_frames = 0, _smooth_position = 0;
  bool _has_applied = false;
  bool _dirty = true;
  mutable std::atomic_flag _debug_param_api_active = ATOMIC_FLAG_INIT;
};

struct FilmA2Config final : public nam::ModelConfig {
  nam::wavenet::FilmA2Spec film;
  std::unique_ptr<nam::ModelConfig> audioConfig;
  std::unique_ptr<nam::DSP> create(std::vector<float> weights,double sampleRate) override {
    nam::wavenet::ValidateFilmA2Weights(film,weights);
    std::vector<float> base(weights.begin(),weights.begin()+static_cast<std::ptrdiff_t>(film.baseCount));
    auto audio=audioConfig->create(base,sampleRate);
    return std::make_unique<FastHyperWaveNet>(std::move(audio),std::move(film.params),
      film.conditioner,std::move(base),std::span<const float>(weights).subspan(film.baseCount),
      sampleRate,film.channels);
  }
};

std::unique_ptr<nam::ModelConfig> create_film_a2_config(const nlohmann::json& config,double sampleRate) {
  auto model=std::make_unique<FilmA2Config>();
  model->film=nam::wavenet::ReadFilmA2Spec(config);
  model->audioConfig=nam::wavenet::a2_fast::create_a2_fast_config(config,sampleRate);
  return model;
}
#endif

void reject_packed_layers(const nlohmann::json& config)
{
  if (!config.contains("layers") || !config.at("layers").is_array())
    return;
  for (const auto& layer : config.at("layers"))
  {
    if (layer.contains("packing") && !layer.at("packing").is_null())
      throw std::runtime_error("HyperWaveNet does not support packed layer arrays");
  }
}

nam::HypernetSpec parse_hypernet(const nlohmann::json& config)
{
  if (!config.contains("hypernet") || !config.at("hypernet").is_object())
    throw std::runtime_error("HyperWaveNet config missing 'hypernet' object.");

  const auto& hypernet_json = config.at("hypernet");
  nam::HypernetSpec hypernet;

  if (hypernet_json.contains("hidden_sizes"))
    hypernet.hidden_sizes = hypernet_json.at("hidden_sizes").get<std::vector<int>>();

  if (hypernet_json.contains("activation"))
    hypernet.activation = nam::activations::ActivationConfig::from_json(hypernet_json.at("activation"));
  else
    hypernet.activation = nam::activations::ActivationConfig::from_json("ReLU");

  const auto mode = hypernet_json.value("mode", std::string("low_rank"));
  if (mode == "low_rank")
  {
    hypernet.low_rank_mode = true;
    if (!hypernet_json.contains("rank"))
      throw std::runtime_error("HyperWaveNet config: hypernet.rank is required when hypernet.mode is 'low_rank'.");
    hypernet.rank = hypernet_json.at("rank").get<int>();
  }
  else if (mode == "full")
  {
    hypernet.low_rank_mode = false;
    hypernet.rank = 0;
  }
  else
  {
    throw std::runtime_error("HyperWaveNet config: hypernet.mode must be 'full' or 'low_rank'.");
  }

  if (!hypernet_json.contains("delta_map"))
    throw std::runtime_error("HyperWaveNet config: hypernet.delta_map is required.");

  const auto& delta_map = hypernet_json.at("delta_map");
  if (!delta_map.is_array())
    throw std::runtime_error("HyperWaveNet config: hypernet.delta_map must be an array.");
  if (delta_map.empty())
    throw std::runtime_error("HyperWaveNet config: hypernet.delta_map must contain at least one target.");

  hypernet.targets.reserve(delta_map.size());
  for (size_t i = 0; i < delta_map.size(); ++i)
  {
    const auto& entry = delta_map.at(i);
    const auto where = "HyperWaveNet config: hypernet.delta_map[" + std::to_string(i) + "]";
    if (!entry.is_object())
      throw std::runtime_error(where + " must be an object.");
    if (!entry.contains("name") || !entry.contains("numel") || !entry.contains("export_offset"))
      throw std::runtime_error(where + " must define name/numel/export_offset.");

    const auto entry_mode = entry.value("mode", mode);
    nam::Hypernetwork::Target target{};
    target.name = entry.at("name").get<std::string>();
    target.low_rank = entry_mode == "low_rank";
    target.numel = entry.at("numel").get<int>();
    target.export_offset = entry.at("export_offset").get<int>();
    target.rank = 0;
    target.out_features = 0;
    target.rest_features = 0;
    target.output_width = 0;

    if (target.name.empty())
      throw std::runtime_error(where + " name must be non-empty.");
    if (target.numel <= 0)
      throw std::runtime_error(where + " numel must be > 0.");
    if (target.export_offset < 0)
      throw std::runtime_error(where + " export_offset must be >= 0.");

    if (entry_mode == "full")
    {
      target.output_width = target.numel;
      hypernet.targets.push_back(std::move(target));
      continue;
    }

    if (entry_mode != "low_rank")
      throw std::runtime_error(where + " mode must be 'full' or 'low_rank'.");
    if (!hypernet.low_rank_mode)
      throw std::runtime_error(where + " is low_rank but hypernet.mode is 'full'; low-rank targets require "
                                       "hypernet.mode 'low_rank'.");

    target.rank = entry.value("rank", hypernet.rank);
    if (!entry.contains("out_features") || !entry.contains("rest_features"))
      throw std::runtime_error(where + " low-rank targets must define out_features/rest_features.");

    target.out_features = entry.at("out_features").get<int>();
    target.rest_features = entry.at("rest_features").get<int>();
    if (target.rank <= 0)
      throw std::runtime_error(where + " low-rank targets require rank > 0.");
    if (target.out_features <= 0 || target.rest_features <= 0)
      throw std::runtime_error(where + " low-rank target dimensions must be positive.");
    if (target.out_features * target.rest_features != target.numel)
      throw std::runtime_error(where + " numel must equal out_features * rest_features.");

    target.output_width = target.rank * (target.out_features + target.rest_features);
    hypernet.targets.push_back(std::move(target));
  }

  return hypernet;
}

void validate_target_ranges(const std::vector<nam::Hypernetwork::Target>& targets, const size_t base_len)
{
  for (const auto& target : targets)
  {
    const auto end = static_cast<size_t>(target.export_offset) + static_cast<size_t>(target.numel);
    if (end > base_len)
    {
      throw std::runtime_error("HyperWaveNet: target '" + target.name + "' export range exceeds base weight length.");
    }
  }
}

} // namespace

namespace nam
{
namespace wavenet
{

HyperWaveNet::HyperWaveNet(int in_channels, const std::vector<LayerArrayParams>& layer_array_params, float head_scale,
                           bool with_head, std::optional<HeadParams> head_params, std::unique_ptr<DSP> condition_dsp,
                           std::vector<ParamSpec> param_specs, const nam::HypernetSpec& hypernet_spec,
                           std::vector<float> base_weights, const std::span<const float> hypernet_state,
                           const double sample_rate)
: WaveNet(in_channels, layer_array_params, head_scale, with_head, std::move(head_params),
          std::vector<float>(base_weights), std::move(condition_dsp), sample_rate)
, _param_specs(std::move(param_specs))
, _params(nominal_from_specs(_param_specs))
, _base_weights(std::move(base_weights))
, _conditioned(_base_weights)
, _smoothed_weights(_base_weights)
, _start_weights(_base_weights)
, _hypernet(hypernet_spec, _param_specs, hypernet_state)
, _smooth_input_ptrs(static_cast<size_t>(NumInputChannels()))
, _smooth_output_ptrs(static_cast<size_t>(NumOutputChannels()))
, _dirty(true)
, _param_dim(static_cast<int>(_param_specs.size()))
{
  if (_param_specs.empty())
    throw std::invalid_argument("HyperWaveNet: param_specs must contain at least one parameter");
  _hypernet.ValidateParams(_params);
}

void HyperWaveNet::SetParams(const std::span<const float> params)
{
  DebugParamApiGuard guard(_debug_param_api_active);

  _hypernet.ValidateParams(params);
  // Regenerating the whole weight set is this model's one expensive operation, so a commit
  // that does not move any control leaves the weights alone. A host that pushes the same
  // vector every block therefore does not re-run the hypernet forever.
  if (!std::equal(params.begin(), params.end(), _params.begin()))
  {
    std::copy(params.begin(), params.end(), _params.begin());
    _dirty = true;
  }
}

std::span<const float> HyperWaveNet::GetParams() const
{
  DebugParamApiGuard guard(_debug_param_api_active);

  return std::span<const float>(_params);
}

int HyperWaveNet::ParamDim() const
{
  return _param_dim;
}

const std::vector<ParamSpec>& HyperWaveNet::GetParamSpecs() const
{
  return _param_specs;
}

void HyperWaveNet::ConfigureWeightSmoothing(const int transition_frames, const int step_frames) noexcept
{
  const bool was_enabled = _smooth_frames > 0;
  _smooth_frames = std::max(0, transition_frames);
  _smooth_step_frames = std::max(0, step_frames); // 0 means per-sample kernel interpolation
  _smooth_step_remaining = 0;
  if (_smooth_frames == 0)
    _smooth_position = 0; // process() commits the pending target without interpolation.
  else if (!was_enabled)
    _smooth_position = _smooth_frames; // Merely enabling smoothing must not trigger a ramp.
}

bool HyperWaveNet::HasActiveWeightSmoothing() const noexcept
{
  return _smooth_frames > 0 && _has_applied_weights && _smooth_position < _smooth_frames;
}

void HyperWaveNet::ConfigureKernelSmoothing(const int transition_frames, const int curve) noexcept
{
  if (HasActiveWeightSmoothing()) return; // Preserve the current ramp.
  _kernel_curve = std::clamp(curve, 0, 3);
  ConfigureWeightSmoothing(transition_frames, 0);
  _smooth_position = _smooth_frames; // Avoid a phantom ramp on duration increase.
}

void HyperWaveNet::SetMaxBufferSize(const int frames)
{
  WaveNet::SetMaxBufferSize(frames);
  _kernel_alphas.resize(static_cast<size_t>(frames));
}

void HyperWaveNet::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  DebugParamApiGuard guard(_debug_param_api_active);
  if (num_frames <= 0) return;

  if (_dirty)
  {
    // Restart interrupted automation from the last audible coefficients.
    if (_smooth_step_frames == 0 && _has_applied_weights &&
        _smooth_position < _smooth_frames)
    {
      const int last = std::max(0, _smooth_position - 1);
      const float x = static_cast<float>(last) / static_cast<float>(_smooth_frames);
      const float a = kernel_weight_smoothing::EvaluateAlpha(x, _kernel_curve);
      for (size_t i = 0; i < _smoothed_weights.size(); ++i)
        _smoothed_weights[i] = _start_weights[i] + a * (_conditioned[i] - _start_weights[i]);
    }
    // Only ONE expensive hypernetwork evaluation for the new destination.
    _hypernet.ApplyConditioning(_base_weights, _params, _conditioned);
    if (!_has_applied_weights || _smooth_frames == 0)
    {
      // Initial model state, Reset/prewarm and Crossfade retain exact weights.
      std::copy(_conditioned.begin(), _conditioned.end(), _smoothed_weights.begin());
      WaveNet::set_weights_(_smoothed_weights);
      _has_applied_weights = true;
      _smooth_position = _smooth_frames;
    }
    else if (_smoothed_weights == _conditioned)
    {
      // Different control positions can generate identical weights. Avoid
      // needless segmentation and preserve sample-exact unchanged audio.
      _smooth_position = _smooth_frames;
    }
    else
    {
      // A second request during a ramp starts from the current *audible*
      // weight vector. No second audio network or allocation is required.
      std::copy(_smoothed_weights.begin(), _smoothed_weights.end(), _start_weights.begin());
      _smooth_position = 0;
      _smooth_step_remaining = 0;
      if (_smooth_step_frames == 0)
      {
        WaveNet::set_weights_(_start_weights);
        kernel_weight_smoothing::ScopedTargetCapture capture;
        WaveNet::set_weights_(_conditioned);
      }
    }
    _dirty = false;
  }

  if (_smooth_frames == 0)
  {
    // Switching from Eco to Crossfade commits any still-ramping target.
    if (_has_applied_weights && _smoothed_weights != _conditioned)
    {
      std::copy(_conditioned.begin(), _conditioned.end(), _smoothed_weights.begin());
      WaveNet::set_weights_(_smoothed_weights);
    }
    WaveNet::process(input, output, num_frames);
    return;
  }
  if (!HasActiveWeightSmoothing())
  {
    WaveNet::process(input, output, num_frames);
    return;
  }

  if (_smooth_step_frames == 0)
  {
    // One normal-size block; all kernel deltas receive an alpha per sample.
    for (int i = 0; i < num_frames; ++i)
    {
      const int pos = std::min(_smooth_frames, _smooth_position + i);
      const float x = static_cast<float>(pos) / static_cast<float>(_smooth_frames);
      _kernel_alphas[static_cast<size_t>(i)] = kernel_weight_smoothing::EvaluateAlpha(x, _kernel_curve);
    }
    {
      kernel_weight_smoothing::ScopedBlockAlphas scope(_kernel_alphas.data());
      WaveNet::process(input, output, num_frames);
    }
    _smooth_position = std::min(_smooth_frames, _smooth_position + num_frames);
    if (_smooth_position == _smooth_frames)
    {
      std::copy(_conditioned.begin(), _conditioned.end(), _smoothed_weights.begin());
      WaveNet::set_weights_(_smoothed_weights);
    }
    return;
  }

  int offset = 0;
  while (offset < num_frames && _smooth_position < _smooth_frames)
  {
    if (_smooth_step_remaining == 0)
    {
      // Keep a fixed 0.5 ms grid across host/resampler blocks, so short
      // buffers do not force an expensive coefficient reload every call.
      const float position = static_cast<float>(_smooth_position) / static_cast<float>(_smooth_frames);
      const float alpha = position * position * (3.0f - 2.0f * position);
      for (size_t i = 0; i < _smoothed_weights.size(); ++i)
        _smoothed_weights[i] = _start_weights[i] + alpha * (_conditioned[i] - _start_weights[i]);
      WaveNet::set_weights_(_smoothed_weights);
      _smooth_step_remaining = std::min(_smooth_step_frames, _smooth_frames - _smooth_position);
    }
    const int step = std::min(num_frames - offset, _smooth_step_remaining);
    for (size_t ch = 0; ch < _smooth_input_ptrs.size(); ++ch)
      _smooth_input_ptrs[ch] = input[ch] + offset;
    for (size_t ch = 0; ch < _smooth_output_ptrs.size(); ++ch)
      _smooth_output_ptrs[ch] = output[ch] + offset;
    WaveNet::process(_smooth_input_ptrs.data(), _smooth_output_ptrs.data(), step);
    offset += step;
    _smooth_position += step;
    _smooth_step_remaining -= step;
    if (_smooth_position == _smooth_frames)
    {
      std::copy(_conditioned.begin(), _conditioned.end(), _smoothed_weights.begin());
      WaveNet::set_weights_(_smoothed_weights);
    }
  }
  if (offset < num_frames)
  {
    for (size_t ch = 0; ch < _smooth_input_ptrs.size(); ++ch)
      _smooth_input_ptrs[ch] = input[ch] + offset;
    for (size_t ch = 0; ch < _smooth_output_ptrs.size(); ++ch)
      _smooth_output_ptrs[ch] = output[ch] + offset;
    WaveNet::process(_smooth_input_ptrs.data(), _smooth_output_ptrs.data(), num_frames - offset);
  }
}

std::unique_ptr<DSP> HyperWaveNetConfig::create(std::vector<float> weights, const double sampleRate)
{
  // Backstop for callers that build a HyperWaveNetConfig directly: the registered
  // get_dsp path already rejects condition_dsp in create_hyperwavenet_config() before
  // parse_config_json() can populate inner.condition_dsp, so this branch is unreachable
  // from a normal load. Kept so the invariant holds regardless of how the config was built.
  if (inner.condition_dsp != nullptr)
  {
    throw std::runtime_error(
      "HyperWaveNet does not yet support condition_dsp. Future support should extend the loader to own and "
      "condition nested WaveNet weights explicitly before applying delta_map export_offset ranges.");
  }

  const auto hypernet_state_count = nam::Hypernetwork::SerializedStateCount(hypernet, params);
  if (weights.size() <= hypernet_state_count)
  {
    throw std::runtime_error("HyperWaveNet: weight blob too short for base WaveNet plus hypernet state.");
  }

  const auto base_len = weights.size() - hypernet_state_count;
  validate_target_ranges(hypernet.targets, base_len);

  std::vector<float> base_weights(weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(base_len));
  std::vector<float> hypernet_state(weights.begin() + static_cast<std::ptrdiff_t>(base_len), weights.end());

#if defined(NAM_ENABLE_A2_FAST)
  if (fast_audio_config)
  {
    auto audio = fast_audio_config->create(base_weights, sampleRate);
    return std::make_unique<FastHyperWaveNet>(
      std::move(audio), std::move(params), hypernet, std::move(base_weights), hypernet_state, sampleRate);
  }
#endif

  return std::make_unique<HyperWaveNet>(inner.in_channels, inner.layer_array_params, inner.head_scale, inner.with_head,
                                        std::move(inner.head_params), std::move(inner.condition_dsp), std::move(params),
                                        std::move(hypernet), std::move(base_weights), hypernet_state, sampleRate);
}

std::unique_ptr<ModelConfig> create_hyperwavenet_config(const nlohmann::json& config, const double sampleRate)
{
  if (config.contains("condition_dsp") && !config.at("condition_dsp").is_null())
  {
    throw std::runtime_error(
      "HyperWaveNet does not yet support condition_dsp because delta_map export_offset values are currently "
      "defined only against the top-level WaveNet weight blob. The constructor shape is kept compatible so "
      "nested support can be added later in the loader without redesigning the DSP.");
  }

  reject_packed_layers(config);

  auto hyperwavenet_config = std::make_unique<HyperWaveNetConfig>();
  hyperwavenet_config->inner = parse_config_json(config, sampleRate);
  hyperwavenet_config->params = nam::parse_param_specs(config, "HyperWaveNet");
  hyperwavenet_config->hypernet = parse_hypernet(config);
#if defined(NAM_ENABLE_A2_FAST)
  int channels = 0;
  if (a2_fast::is_a2_shape(config, &channels))
    hyperwavenet_config->fast_audio_config = a2_fast::create_a2_fast_config(config, sampleRate);
#endif
  return hyperwavenet_config;
}

} // namespace wavenet
} // namespace nam

namespace
{
static nam::ConfigParserHelper _register_HyperWaveNet("HyperWaveNet", nam::wavenet::create_hyperwavenet_config);
static nam::ParametricArchitectureHelper _register_parametric_HyperWaveNet("HyperWaveNet");
#if defined(NAM_ENABLE_A2_FAST)
static nam::ConfigParserHelper _register_FiLMA2("FiLMA2", create_film_a2_config);
static nam::ParametricArchitectureHelper _register_parametric_FiLMA2("FiLMA2");
#endif
} // namespace
