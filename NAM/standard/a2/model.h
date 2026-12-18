#pragma once

#if defined(NAM_ENABLE_A2_FAST)
  #include <vector>
  #include "../../dsp.h"
  #include "../../wavenet/a2_fast.h"

namespace nam::a2
{
using wavenet::a2_fast::is_a2_shape;
using wavenet::a2_fast::kDilations;
using wavenet::a2_fast::kHeadKernelSize;
using wavenet::a2_fast::kKernelSizes;
using wavenet::a2_fast::kLeakySlope;
using wavenet::a2_fast::kNumLayers;

enum class SlimmingMode { Lite, Full };
inline constexpr double kSampleRate = 48000.0;

// The factory applies to matched static 48 kHz A2 models. The parametrically
// conditioned engines continue using the mutable-weight implementation.
using Factory = std::unique_ptr<DSP> (*)(SlimmingMode, const std::vector<float>&);
Factory set_factory(Factory factory);
std::unique_ptr<ModelConfig> create_a2_fast_config(const nlohmann::json& config, double sampleRate);
} // namespace nam::a2
#endif
