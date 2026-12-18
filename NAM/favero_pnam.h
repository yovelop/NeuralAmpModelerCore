#pragma once

// Native reader for Faverooo's ParametricNAM-Training PNAM v1.
// Format and affine conditioning documented by Faverooo/ParametricNAM-Training
// (MIT); see nam_param/variants.py and export_pnam.py. The model's base
// weights are immutable: controls only update per-layer FiLM coefficients.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include "get_dsp.h"
#include "parametric_control.h"
#include "wavenet/model.h"

namespace nam
{
inline bool IsFaveroPNAM(const nlohmann::json& j)
{
  return j.is_object() && j.contains("format") && j["format"] == "pnam";
}

namespace favero
{
inline float Finite(const nlohmann::json& v)
{
  if (!v.is_number()) throw std::invalid_argument("PNAM v1: expected number");
  const float f = v.get<float>();
  if (!std::isfinite(f)) throw std::invalid_argument("PNAM v1: nonfinite number");
  return f;
}

struct Controls
{
  std::vector<ParamSpec> specs;
  std::vector<float> modelMin, modelMax;
};

inline Controls ReadControls(const nlohmann::json& j)
{
  const auto& entries = j.at("controls");
  if (!entries.is_array() || entries.empty() || entries.size() > 8)
    throw std::invalid_argument("PNAM v1: expected one to eight controls");
  Controls result;
  std::unordered_set<std::string> ids;
  for (const auto& c : entries)
  {
    const auto id = c.at("id").get<std::string>();
    const auto label = c.at("label").get<std::string>();
    const float lo = Finite(c.at("min")), hi = Finite(c.at("max"));
    const float initial = Finite(c.at("default"));
    const float modelLo = Finite(c.at("model_min")), modelHi = Finite(c.at("model_max"));
    if (id.empty() || label.empty() || !ids.insert(id).second || lo >= hi ||
        !std::isfinite(hi - lo) || initial < lo || initial > hi || modelLo >= modelHi || !std::isfinite(modelHi - modelLo) ||
        (c.contains("capture_step") && Finite(c.at("capture_step")) <= 0))
      throw std::invalid_argument("PNAM v1: invalid control descriptor");
    result.specs.push_back({label, lo, hi, initial, "continuous", {}});
    result.modelMin.push_back(modelLo);
    result.modelMax.push_back(modelHi);
  }
  return result;
}

inline const nlohmann::json& Base(const nlohmann::json& j)
{
  if (!IsFaveroPNAM(j) || !j.at("version").is_number_integer() || j.at("version") != 1)
    throw std::invalid_argument("Unsupported PNAM version");
  const auto& base = j.at("base_nam");
  if (base.at("architecture") != "WaveNet" || Finite(base.at("sample_rate")) <= 0)
    throw std::invalid_argument("PNAM v1: expected WaveNet and positive sample rate");
  verify_config_version(base.at("version").get<std::string>());
  if (j.at("amplifier").get<std::string>().empty())
    throw std::invalid_argument("PNAM v1: missing amplifier name");
  if (j.contains("output_trim_db"))
  {
    const float trim = Finite(j.at("output_trim_db"));
    if (trim < -24 || trim > 24) throw std::invalid_argument("PNAM v1: invalid output trim");
  }
  return base;
}

// A1 topology emitted by the reference trainer (also supports custom widths).
// Reject unsupported topologies rather than letting a malformed flat weight
// vector reach WaveNet's iterator-based weight reader.
inline size_t ValidateA1(const wavenet::WaveNetConfig& cfg, size_t weightCount)
{
  if (cfg.in_channels != 1 || cfg.condition_dsp || cfg.with_head ||
      cfg.layer_array_params.empty() || cfg.layer_array_params.back().head_size != 1)
    throw std::invalid_argument("PNAM v1: unsupported WaveNet topology");
  size_t total = 1, layers = 0; // final head_scale
  int priorChannels = 1;
  int priorHead = 0;
  auto add = [&](size_t n) {
    if (total > weightCount || n > weightCount - total)
      throw std::invalid_argument("PNAM v1: invalid WaveNet weight count");
    total += n;
  };
  for (const auto& p : cfg.layer_array_params)
  {
    if (p.channels <= 0 || p.channels > 4096 || p.head_size <= 0 || p.head_size > 4096 ||
        p.input_size != priorChannels || (priorHead && priorHead != p.channels) ||
        p.condition_size != 1 || p.bottleneck != p.channels || p.head_kernel_size != 1 ||
        p.groups_input != 1 || p.groups_input_mixin != 1 ||
        !p.layer1x1_params.active || p.layer1x1_params.groups != 1 || p.head1x1_params.active ||
        p.conv_pre_film_params.active || p.conv_post_film_params.active ||
        p.input_mixin_pre_film_params.active || p.input_mixin_post_film_params.active ||
        p.activation_pre_film_params.active || p.activation_post_film_params.active ||
        p._layer1x1_post_film_params.active || p.head1x1_post_film_params.active)
      throw std::invalid_argument("PNAM v1: unsupported A1 layer configuration");
    const size_t c = p.channels;
    add(c * static_cast<size_t>(p.input_size));
    for (size_t i = 0; i < p.kernel_sizes.size(); ++i)
    {
      const int k = p.kernel_sizes[i];
      if (k <= 0 || k > 1024 || p.dilations[i] <= 0 || p.dilations[i] > 65536 ||
          p.gating_modes[i] != wavenet::GatingMode::NONE)
        throw std::invalid_argument("PNAM v1: unsupported A1 convolution");
      add(c * c * static_cast<size_t>(k)); // dilated convolution
      add(c); // convolution bias
      add(c); // audio input mixer, no bias
      add(c * c); // residual 1x1
      add(c); // residual bias
      ++layers;
    }
    add(c * static_cast<size_t>(p.head_size));
    if (p.head_bias) add(static_cast<size_t>(p.head_size));
    priorChannels = p.channels;
    priorHead = p.head_size;
  }
  if (total != weightCount)
    throw std::invalid_argument("PNAM v1: invalid WaveNet weight count");
  return layers;
}

inline Eigen::MatrixXf ReadMatrix(const nlohmann::json& a, size_t rows, size_t cols)
{
  if (!a.is_array() || a.size() != rows)
    throw std::invalid_argument("PNAM v1: invalid FiLM row count");
  Eigen::MatrixXf m(rows, cols);
  for (size_t r = 0; r < rows; ++r)
  {
    if (!a[r].is_array() || a[r].size() != cols)
      throw std::invalid_argument("PNAM v1: invalid FiLM column count");
    for (size_t c = 0; c < cols; ++c) m(r,c) = Finite(a[r][c]);
  }
  return m;
}
} // namespace favero

// The host sees its usual positional knob metadata, while the actual original
// PNAM document is loaded directly by LoadFaveroPNAM. No weight conversion.
inline nlohmann::json FaveroPNAMHostView(const nlohmann::json& j)
{
  const auto& base = favero::Base(j);
  const auto controls = favero::ReadControls(j);
  nlohmann::json metadata = base.value("metadata", nlohmann::json::object());
  if (!metadata.is_object()) metadata = nlohmann::json::object();
  metadata["name"] = j.at("amplifier");
  if (j.contains("output_trim_db")) metadata["pnam_output_trim_db"] = j.at("output_trim_db");
  auto specs = nlohmann::json::array();
  for (const auto& s : controls.specs)
    specs.push_back({{"name",s.name},{"min",s.min},{"max",s.max},{"default",s.defaultValue},{"type","continuous"}});
  return {{"architecture","FaveroPNAM"},{"version",base.at("version")},
          {"sample_rate",base.at("sample_rate")},{"metadata",std::move(metadata)},
          {"config",{{"params",std::move(specs)}}}};
}

class FaveroPNAM final : public wavenet::WaveNet, public IParametricControl
{
public:
  FaveroPNAM(wavenet::WaveNetConfig&& cfg, std::vector<float> weights, double rate,
             favero::Controls controls, std::vector<wavenet::detail::KnobFilm> films)
  : WaveNet(cfg.in_channels, cfg.layer_array_params, cfg.head_scale, cfg.with_head,
            std::move(cfg.head_params), std::move(weights), std::move(cfg.condition_dsp), rate)
  , _controls(std::move(controls)), _values(_controls.specs.size()), _modelValues(_values.size())
  {
    for (size_t i = 0; i < _values.size(); ++i)
      _values[i] = _controls.specs[i].defaultValue;
    ConfigureKnobFilm(std::move(films), _modelValues.size());
    SetParams(_values);
  }

  void SetParams(std::span<const float> params) override
  {
    if (params.size() != _values.size())
      throw std::invalid_argument("PNAM v1: wrong control count");
    for (size_t i = 0; i < params.size(); ++i)
      if (!std::isfinite(params[i]) || params[i] < _controls.specs[i].min || params[i] > _controls.specs[i].max)
        throw std::invalid_argument("PNAM v1: control out of range");
    for (size_t i = 0; i < params.size(); ++i)
    {
      const auto& spec = _controls.specs[i];
      _modelValues(i) = std::lerp(_controls.modelMin[i], _controls.modelMax[i],
                                  (params[i] - spec.min) / (spec.max - spec.min));
    }
    SetKnobFilmValues(_modelValues);
    std::copy(params.begin(), params.end(), _values.begin());
  }
  std::span<const float> GetParams() const override { return _values; }
  int ParamDim() const override { return static_cast<int>(_values.size()); }
  const std::vector<ParamSpec>& GetParamSpecs() const override { return _controls.specs; }

private:
  favero::Controls _controls;
  std::vector<float> _values;
  Eigen::VectorXf _modelValues;
};

inline std::unique_ptr<DSP> LoadFaveroPNAM(const nlohmann::json& j)
{
  const auto& base = favero::Base(j);
  const auto& bc = base.at("config");
  // The reference exporter uses the generic A1 WaveNet, not slimmable/A2.
  for (const auto& a : bc.at("layers"))
    if (a.contains("slimmable") && !a["slimmable"].is_null())
      throw std::invalid_argument("PNAM v1: slimmable A1 not supported");
  auto controls = favero::ReadControls(j);
  const double rate = favero::Finite(base.at("sample_rate"));
  ScopedPrewarmOnResetDefault noPrewarm(false);
  auto cfg = wavenet::parse_config_json(bc, rate);
  const auto& raw = base.at("weights");
  if (!raw.is_array()) throw std::invalid_argument("PNAM v1: missing weights");
  const auto layerCount = favero::ValidateA1(cfg, raw.size());
  std::vector<float> weights;
  weights.reserve(raw.size());
  for (const auto& v : raw) weights.push_back(favero::Finite(v));
  const auto& entries = j.at("film_linear");
  if (!entries.is_array() || entries.size() != layerCount)
    throw std::invalid_argument("PNAM v1: FiLM layer count mismatch");
  std::vector<wavenet::detail::KnobFilm> films;
  films.reserve(layerCount);
  size_t index = 0;
  for (const auto& a : cfg.layer_array_params)
    for (size_t layer = 0; layer < a.kernel_sizes.size(); ++layer)
    {
      const auto& entry = entries[index++];
      const auto& b = entry.at("bias");
      const size_t rows = a.channels, cols = controls.specs.size();
      if (!b.is_array() || b.size() != rows)
        throw std::invalid_argument("PNAM v1: invalid FiLM bias count");
      Eigen::VectorXf bias(rows);
      for (size_t i = 0; i < rows; ++i) bias(i) = favero::Finite(b[i]);
      films.push_back({favero::ReadMatrix(entry.at("scale"),rows,cols),
                       favero::ReadMatrix(entry.at("shift"),rows,cols),std::move(bias),{},{}});
    }
  auto dsp = std::make_unique<FaveroPNAM>(std::move(cfg),std::move(weights),rate,
                                         std::move(controls),std::move(films));
  const auto metadata = base.value("metadata", nlohmann::json::object());
  if (metadata.is_object())
  {
    auto set = [&](const char* key, auto setter) {
      if (metadata.contains(key) && metadata[key].is_number())
      {
        const double v = metadata[key].get<double>();
        if (std::isfinite(v)) (dsp.get()->*setter)(v);
      }
    };
    set("loudness", &DSP::SetLoudness);
    set("input_level_dbu", &DSP::SetInputLevel);
    set("output_level_dbu", &DSP::SetOutputLevel);
  }
  dsp->SetPrewarmOnReset(noPrewarm.PreviousPrewarmOnReset());
  return dsp;
}
} // namespace nam
