#pragma once

#include <stdexcept>
#include "a2_fast.h"
#include "film_a2.h"
#include "../parametric_control.h"

namespace nam::wavenet
{
inline size_t ReadHyperA2Count(const nlohmann::json& entry, const char* key)
{
  const auto& value = entry.at(key);
  if (!value.is_number_integer() || value < 0)
  {
    throw std::runtime_error(std::string("HyperA2: invalid ") + key);
  }
  return value.get<size_t>();
}

// The trainer exports Lite then Full, each with the unchanged HyperWaveNet
// layout. Select before constructing the DSP so only one audio network runs.
inline nlohmann::json SelectHyperA2Branch(const nlohmann::json& model, bool lite)
{
  if (model.at("version") != "1.0.0")
  {
    throw std::runtime_error("HyperA2: unsupported model version (expected 1.0.0).");
  }
  const auto& config = model.at("config");
  const auto& weights = model.at("weights");
  const auto& branches = config.at("submodels");
  if (!weights.is_array() || !branches.is_array() || branches.size() != 2)
  {
    throw std::runtime_error("HyperA2: expected Lite and Full submodels and a flat weights array.");
  }
  nam::parse_param_specs(config, "HyperA2");
  const auto branchType=branches.at(0).at("architecture").get<std::string>();
  if(branchType!="HyperWaveNet" && branchType!="FiLMA2")
    throw std::runtime_error("Unsupported parametric A2 branch architecture");
  size_t cursor = 0;
  for (size_t index = 0; index < 2; ++index)
  {
    const auto& branch = branches[index];
    const auto& branchConfig = branch.at("config");
    int channels = 0;
    const size_t count = ReadHyperA2Count(branch, "weight_count");
    const size_t baseCount = ReadHyperA2Count(branch, "base_weight_count");
    if (branch.at("name") != (index == 0 ? "lite" : "full") || branch.at("architecture") != branchType
        || branch.at("max_value") != (index == 0 ? 0.5 : 1.0) || branchConfig.at("params") != config.at("params")
        || !nam::wavenet::a2_fast::is_a2_shape(branchConfig, &channels) || channels != (index == 0 ? 3 : 8)
        || baseCount != (index == 0 ? 1871u : 12146u) || count <= baseCount
        || ReadHyperA2Count(branch, "weight_offset") != cursor || cursor > weights.size()
        || count > weights.size() - cursor)
    {
      throw std::runtime_error("HyperA2: inconsistent submodel topology, controls or weight layout.");
    }
    if(branchType=="FiLMA2") {
      const auto spec=ReadFilmA2Spec(branchConfig);
      if(branchConfig.at("film").at("conditioning")!=config.at("conditioning") ||
          count!=spec.baseCount+spec.stateCount)
        throw std::runtime_error("FiLMA2: inconsistent conditioner layout");
    }
    cursor += count;
  }
  if (cursor != weights.size())
  {
    throw std::runtime_error("HyperA2: weights contain unowned trailing values.");
  }
  const auto& selected = branches[lite ? 0 : 1];
  const size_t offset = ReadHyperA2Count(selected, "weight_offset");
  const size_t count = ReadHyperA2Count(selected, "weight_count");
  nlohmann::json child = model;
  child["architecture"] = selected.at("architecture");
  child["config"] = selected.at("config");
  child["weights"] = nlohmann::json::array();
  for (size_t i = offset; i < offset + count; ++i)
  {
    child["weights"].push_back(weights[i]);
  }
  return child;
}

} // namespace nam::wavenet
