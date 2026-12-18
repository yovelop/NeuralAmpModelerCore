#pragma once
namespace nam::kernel_weight_smoothing {
class WeightSmoothingControl {
public:
  virtual ~WeightSmoothingControl() = default;
  virtual void ConfigureKernelSmoothing(int transition_frames, int curve) noexcept = 0;
  [[nodiscard]] virtual bool HasActiveWeightSmoothing() const noexcept = 0;
};
inline thread_local bool capture_target = false;
inline thread_local const float* block_alphas = nullptr;
struct ScopedTargetCapture {
  bool old = capture_target;
  ScopedTargetCapture() noexcept { capture_target = true; }
  ~ScopedTargetCapture() noexcept { capture_target = old; }
};
// Polynomial curves: no trigonometric functions in the audio callback.
inline float EvaluateAlpha(const float t, const int curve) noexcept {
  switch (curve) {
    case 1: return t * t * t * (t * (t * 6.f - 15.f) + 10.f); // quintic C2
    case 2: return t;                                        // linear control
    case 3: {                                                // septic C3
      const float t2 = t * t;
      return t2 * t2 * (35.f + t * (-84.f + t * (70.f - 20.f * t)));
    }
    default: return t * t * (3.f - 2.f * t);                 // cubic C1
  }
}
struct ScopedBlockAlphas {
  const float* old = block_alphas;
  explicit ScopedBlockAlphas(const float* a) noexcept { block_alphas = a; }
  ~ScopedBlockAlphas() noexcept { block_alphas = old; }
};
}
