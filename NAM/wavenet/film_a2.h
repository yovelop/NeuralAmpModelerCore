#pragma once

// FiLMA2 branch format exported by DLC86/ParaNAM-Trainer v0.9.0.
// The affine conditioner output is [layer][channel][gamma_delta,beta].
// Fold gamma and beta into the existing A2 convolution and audio input mixin
// coefficients only at control commits. The fold is affine in these two
// values, so the existing per-sample delta-weight ramp is exactly the same
// mathematical modulation as interpolating the FiLM coefficients.
#if defined(NAM_ENABLE_A2_FAST)
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "a2_fast.h"
#include "../get_dsp.h"
#include "../hypernet.h"

namespace nam::wavenet {
struct FilmA2Spec {
  std::vector<ParamSpec> params;
  HypernetSpec conditioner;
  int channels=0;
  size_t baseCount=0, stateCount=0, outputWidth=0;
};

inline FilmA2Spec ReadFilmA2Spec(const nlohmann::json& config) {
  FilmA2Spec s;
  if (!a2_fast::is_a2_shape(config,&s.channels))
    throw std::invalid_argument("FiLMA2: unsupported A2 topology");
  const auto conditioning=config.at("film").at("conditioning").get<std::string>();
  if (conditioning!="linear" && conditioning!="neural")
    throw std::invalid_argument("FiLMA2: invalid conditioning type");
  s.params=parse_param_specs(config,"FiLMA2");
  size_t encoded=0;
  for(const auto& p:s.params) {
    encoded+=p.num_inputs();
    if(encoded>1024 || !std::isfinite(p.max-p.min))
      throw std::invalid_argument("FiLMA2: unsupported control dimensions");
  }
  s.baseCount=s.channels==3?1871:12146;
  s.outputWidth=2*a2_fast::kNumLayers*s.channels;
  s.conditioner.low_rank_mode=false;
  s.conditioner.rank=0;
  s.conditioner.activation=activations::ActivationConfig::from_json("ReLU");
  if(conditioning=="neural")s.conditioner.hidden_sizes={16};
  const int width=static_cast<int>(s.outputWidth);
  s.conditioner.targets.push_back({"film",false,width,0,0,0,0,width});
  s.stateCount=Hypernetwork::SerializedStateCount(s.conditioner,s.params);
  return s;
}

inline void ValidateFilmA2Weights(const FilmA2Spec& spec,std::span<const float> weights) {
  if(weights.size()!=spec.baseCount+spec.stateCount)
    throw std::invalid_argument("FiLMA2: invalid serialized weight count");
  if(!std::all_of(weights.begin(),weights.end(),[](float f){return std::isfinite(f);}))
    throw std::invalid_argument("FiLMA2: nonfinite weights");
  if(!std::all_of(weights.end()-static_cast<std::ptrdiff_t>(spec.outputWidth),weights.end(),
      [](float f){return f==0.f;}))
    throw std::invalid_argument("FiLMA2: reserved anchor must be zero");
}

// The base stream is the unmodified stock A2 export order. Do not touch the
// input rechannel, residual weights, head weights or head scale.
inline void FoldFilmA2Weights(std::span<const float> base,std::span<const float> coefficients,
                              int channels,std::span<float> out) noexcept {
  std::copy(base.begin(),base.end(),out.begin());
  const size_t c=static_cast<size_t>(channels);
  size_t offset=c;
  for(int l=0;l<a2_fast::kNumLayers;++l) {
    const size_t k=a2_fast::kKernelSizes[l];
    const size_t bias=offset+c*c*k;
    const size_t mixin=bias+c;
    for(size_t o=0;o<c;++o) {
      const size_t index=2*(static_cast<size_t>(l)*c+o);
      const float gamma=1.f+coefficients[index], beta=coefficients[index+1];
      for(size_t i=0;i<c*k;++i) {
        const size_t j=offset+o*c*k+i;out[j]=base[j]*gamma;
      }
      out[bias+o]=base[bias+o]*gamma+beta;
      out[mixin+o]=base[mixin+o]*gamma;
    }
    offset=mixin+c+c*c+c;
  }
}

// Offline fixed-knob export only. Live playback never serializes a model.
inline nlohmann::json BakeFilmA2(const nlohmann::json& source,std::span<const float> values) {
  const auto spec=ReadFilmA2Spec(source.at("config"));
  const auto weights=source.at("weights").get<std::vector<float>>();
  ValidateFilmA2Weights(spec,weights);
  Hypernetwork net(spec.conditioner,spec.params,std::span<const float>(weights).subspan(spec.baseCount));
  net.ValidateParams(values);
  std::vector<float> base(spec.outputWidth,0.f),coeff=base;
  net.ApplyConditioning(base,values,coeff);
  std::vector<float> baked(spec.baseCount);
  FoldFilmA2Weights(std::span<const float>(weights).first(spec.baseCount),coeff,spec.channels,baked);
  if(!std::all_of(baked.begin(),baked.end(),[](float f){return std::isfinite(f);}))
    throw std::runtime_error("FiLMA2: generated nonfinite weights");
  auto result=source;
  result["architecture"]="WaveNet";
  result["version"]=LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION;
  result["config"].erase("film");
  result["config"].erase("params");
  result["weights"]=std::move(baked);
  return result;
}
} // namespace nam::wavenet
#endif
