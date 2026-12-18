#include "NAM/get_dsp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
constexpr int kScale = 4;
constexpr int kFrames = 257;
constexpr int kTotalFrames = kScale * kFrames;

void CompareTimeScale(const nlohmann::json& model)
{
  const auto nativeRate = model.at("sample_rate").get<double>();
  auto scaled = nam::get_dsp(model);
  if (!scaled || !scaled->SupportsStridedProcess())
    throw std::runtime_error("A2 strided backend not available");

  std::array<std::unique_ptr<nam::DSP>, kScale> phases;
  for (auto& phase : phases)
  {
    phase = scaled->CloneForPhase();
    if (!phase || !phase->SupportsStridedProcess())
      throw std::runtime_error("A2 phase clone not available");
    phase->Reset(nativeRate, kFrames);
  }

  scaled->SetTimeScale(kScale);
  scaled->Reset(kScale * nativeRate, kTotalFrames);
  std::vector<NAM_SAMPLE> input(kTotalFrames), expanded(kTotalFrames), independentlyRendered(kTotalFrames);
  for (int block = 0; block < 8; ++block)
  {
    for (int i = 0; i < kTotalFrames; ++i)
    {
      const auto t = static_cast<double>(block * kTotalFrames + i);
      input[i] = static_cast<NAM_SAMPLE>(0.12 * std::sin(0.013 * t) + 0.02 * std::sin(0.071 * t));
    }

    auto* inputChannel = input.data();
    auto* resultChannel = expanded.data();
    scaled->process(&inputChannel, &resultChannel, kTotalFrames);
    for (int lane = 0; lane < kScale; ++lane)
      phases[lane]->process_strided(input.data() + lane, kScale,
                                    independentlyRendered.data() + lane, kScale, kFrames);
    for (int frame = 0; frame < kTotalFrames; ++frame)
    {
      if (!std::isfinite(expanded[frame])
          || !std::isfinite(independentlyRendered[frame])
          || std::abs(expanded[frame] - independentlyRendered[frame]) > 1e-4)
        throw std::runtime_error("Time-scaled A2 differs from its independently processed phases");
    }
  }
}
}

int main()
{
  try
  {
    std::ifstream input("example_models/A2.nam");
    nlohmann::json container;
    input >> container;
    for (const auto& submodel : container.at("config").at("submodels"))
      CompareTimeScale(submodel.at("model"));
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
