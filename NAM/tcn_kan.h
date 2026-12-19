#pragma once

// TCNKAN: Causal dilated TCN with KAN-style B-spline spline activations.
//
// Python counterpart: nam/models/tcn_kan.py + nam/models/kan.py in the
// NeuralAmpModeler (Trainer) repo. Exported .nam files carry
// "architecture": "TCNKAN" with the weight layout of spec Section 12.2.
//
// Scope of this implementation: KANSplineOversampled R=1 only (no internal
// upsampling FIRs). Models with oversampling > 1 are rejected at load time.
//
// Streaming equivalence: the Python model uses valid (right-aligned) causal
// convolutions and right-aligned residual accumulation over the whole padded
// sequence. Conv1D's ring buffers reproduce the same values per frame: a
// zero-filled ring buffer equals Python's zero padding, and Conv1D Process
// computes the right-aligned valid convolution for each frame.

#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "conv1d.h"
#include "dsp.h"

namespace nam
{
namespace tcnkan
{

/// \brief Number of lookup-table points for the spline evaluation
///
/// Matches TABLE_SIZE = 512 in Python KANSpline. The table spans the grid
/// range; runtime evaluation is table lookup + linear interpolation, with
/// linear extrapolation (base term only) outside the grid.
constexpr int kTableSize = 512;

/// \brief Clamp epsilon used when evaluating the spline (Python _EPS_CLAMP)
constexpr float kEpsClamp = 1e-6f;

/// \brief Denominator epsilon for the 0/0 = 0 Cox-de Boor convention
constexpr float kEpsDiv = 1e-9f;

/// \brief BatchNorm epsilon (PyTorch BatchNorm1d default; not exported)
constexpr float kBnEps = 1e-5f;

/// \brief Spline parameters (deterministic from config, shared per model)
struct SplineParams
{
  int grid_size = 5;        ///< g: number of grid intervals
  int spline_order = 3;     ///< k: B-spline degree
  float t_min = -1.5f;      ///< Grid left endpoint
  float t_max = 1.5f;       ///< Grid right endpoint
};

/// \brief Pointwise KAN spline nonlinearity (R=1: plain KANSpline)
///
/// f_c(x) = base_weight[c] * x + sum_i spline_weight[c, i] * B_i(x)
///
/// Evaluation replicates Python KANSpline.forward: precomputed table of
/// spline values at kTableSize points spanning [t_min, t_max], linear
/// interpolation inside the grid, and pure linear extrapolation
/// (base_weight * x) outside the grid.
class KANSpline
{
public:
  KANSpline() = default;

  /// \brief Construct spline tables (basis matrix is deterministic)
  /// \param channels Number of independent splines (one per channel)
  /// \param params Grid/order/range parameters
  KANSpline(const int channels, const SplineParams& params);

  /// \brief Set learnable weights (base_weight then spline_weight)
  /// \param weights Iterator into the weights vector; advanced as consumed
  void set_weights(std::vector<float>::iterator& weights);

  /// \brief (Re)build the spline value table from current weights
  ///
  /// spline_table[c, j] = base[c] * x_table[j] + sum_i spline[c, i] * basis[j, i]
  /// Call after set_weights() and whenever weights change.
  void build_table();

  /// \brief Apply the spline in place to the left columns of x
  /// \param x Matrix (channels x >= num_frames); processed in place
  /// \param num_frames Number of frames (columns) to process
  void apply(Eigen::MatrixXf& x, const int num_frames) const;

  /// \brief Range variant of apply(): process columns [begin, begin + num_frames)
  /// in place. Disjoint column ranges make concurrent calls race-free (the
  /// spline table is read-only).
  /// \param x Matrix (channels x >= begin + num_frames); processed in place
  /// \param begin First column to process
  /// \param num_frames Number of frames (columns) to process
  void applyRange(Eigen::MatrixXf& x, const int begin, const int num_frames) const;

  int get_channels() const { return mChannels; }
  int get_n_basis() const { return mNBasis; }

private:
  /// \brief Compute the full basis matrix at the table points
  ///
  /// Replicates Python KANSpline._compute_full_basis_matrix via the active-set
  /// Cox-de Boor evaluation (_bspline_basis_fast). Result: (kTableSize x n_basis).
  void compute_basis_matrix();

  int mChannels = 0;
  int mNBasis = 0; ///< k + g
  SplineParams mParams;

  std::vector<float> mKnots;        ///< Clamped knot vector (2k + g + 1)
  std::vector<float> mXTable;       ///< kTableSize linspace points
  Eigen::MatrixXf mBasisMatrix;     ///< (kTableSize x n_basis)
  Eigen::MatrixXf mSplineTable;     ///< (channels x kTableSize)
  Eigen::VectorXf mBaseWeight;      ///< (channels,)
  Eigen::MatrixXf mSplineWeight;    ///< (channels x n_basis)

  /// \brief Contiguous per-channel copy of mSplineTable for fast gathers.
  ///
  /// Layout: mTableFlat[c * kTableSize + lo] = mSplineTable(c, lo). Each
  /// channel's table row is contiguous, so the per-value table lookup in
  /// apply() reads sequentially within a channel row instead of striding by
  /// the channel count. Filled by build_table().
  std::vector<float> mTableFlat;
};

/// \brief One residual TCN block
///
/// y = stream + proj( spline( [ conv(stream) (+ mixer(cond)) ] ) )
///
/// Weight layout (spec Section 12.2):
///   conv.weight (C, C, K) + conv.bias (C,)
///   [input_mixer.weight (C, cond_C, 1)]   (if input_mixer; bias=False)
///   [norm.weight, norm.bias, norm.running_mean, norm.running_var]  (if use_norm)
///   spline base_weight (C) + spline_weight (C, n_basis)
///   proj.weight (C, C, 1) + proj.bias (C,)
class TCNKANBlock
{
public:
  /// \brief Import weights and configure the block
  /// \param channels Residual-stream width C
  /// \param kernel_size Convolution kernel size K
  /// \param dilation Convolution dilation d
  /// \param use_norm Whether batch normalization was used in training
  /// \param use_input_mixer Whether the per-layer 1x1 input mixer is present
  /// \param cond_channels Number of conditioning channels (1 for raw input)
  /// \param spline_params Spline configuration
  /// \param weights Iterator into the weights vector; advanced as consumed
  void set_weights(const int channels, const int kernel_size, const int dilation, const bool use_norm,
                   const bool use_input_mixer, const int cond_channels, const SplineParams& spline_params,
                   std::vector<float>::iterator& weights);

  /// \brief Resize buffers for maxBufferSize frames
  void SetMaxBufferSize(const int maxBufferSize);

  /// \brief Scale the conv dilation (plugin oversampling via SetTimeScale)
  void SetTimeScale(const int scale);

  /// \brief Receptive field contribution: (K - 1) * dilation
  int get_receptive_field() const;

  /// \brief Number of output channels of the block conv
  int channels_out() const;

  /// \brief Process one block, updating the residual stream in place
  /// \param stream Residual stream (channels x num_frames); updated in place
  /// \param cond Conditioning signal (cond_channels x num_frames); raw input
  /// \param num_frames Number of frames
  /// \param post_acc If non-null and head_accumulate: (channels x num_frames)
  ///        accumulator for the post-activation output (A2_LiteOnly head path)
  void Process(Eigen::MatrixXf& stream, const Eigen::MatrixXf& cond, const int num_frames,
               Eigen::MatrixXf* post_acc);

  /// \brief Chunked processing (OpenMP): phase 1, write the stream into the
  /// block conv's ring buffer for all frames. Must be called before the
  /// ProcessChunk calls and before AdvanceHistory.
  void WriteHistory(Eigen::MatrixXf& stream, const int num_frames);

  /// \brief Chunked processing (OpenMP): phase 2, process output columns
  /// [begin, begin + num_frames) only. Requires WriteHistory for all frames
  /// first; concurrent calls over disjoint ranges are race-free (the conv
  /// ring is read-only here). Updates the stream columns in place.
  void ProcessChunk(Eigen::MatrixXf& stream, const Eigen::MatrixXf& cond, const int begin, const int num_frames,
                    Eigen::MatrixXf* post_acc);

  /// \brief Chunked processing (OpenMP): phase 3, advance the block conv's
  /// ring write pointer after all ProcessChunk calls completed.
  void AdvanceHistory(const int num_frames);

  /// \brief Prewarm step: fill history with the steady-state column and
  /// advance one frame. Used by TCNKAN::prewarm.
  void PrewarmStep(Eigen::MatrixXf& stream, const Eigen::MatrixXf& cond, Eigen::MatrixXf* post_acc);

private:
  Conv1D conv;        ///< Causal dilated conv (C -> C, K taps, dilation d)
  std::optional<Conv1x1> input_mixer; ///< Optional 1x1 bias-free projection of cond (C <- cond_C)
  bool mUseNorm = false;
  Eigen::VectorXf mBnScale;
  Eigen::VectorXf mBnLoc;
  KANSpline spline;
  std::optional<Conv1x1> proj; ///< 1x1 mixing projection (C -> C, bias)

  Eigen::MatrixXf mScratch; ///< (channels x maxBufferSize) conv/mixer scratch
};

/// \brief TCNKAN model: input conv -> N residual blocks -> output conv * head_scale
///
/// head_accumulate variant: the output conv is applied to the right-aligned
/// sum of all blocks' post-activations instead of the final residual stream.
class TCNKAN : public Buffer
{
public:
  /// \brief Constructor
  /// \param channels Residual-stream width C
  /// \param kernel_sizes Per-layer kernel sizes
  /// \param dilations Per-layer dilations
  /// \param spline_params Spline configuration
  /// \param head_scale Output scaling
  /// \param head_kernel_size Output conv kernel size
  /// \param use_norm Whether blocks use batch normalization
  /// \param input_mixer Whether blocks include the input mixer
  /// \param head_accumulate Whether the head sums block post-activations
  /// \param input_conv_bias Whether the input conv has bias
  /// \param weights Model weights
  /// \param expected_sample_rate Training sample rate (-1.0 if unknown)
  TCNKAN(const int channels, const std::vector<int>& kernel_sizes, const std::vector<int>& dilations,
         const SplineParams& spline_params, const double head_scale, const int head_kernel_size,
         const bool use_norm, const bool input_mixer, const bool head_accumulate, const bool input_conv_bias,
         std::vector<float>& weights, const double expected_sample_rate);

  /// \brief Process audio frames
  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override;

  bool SupportsStridedProcess() const override { return true; }
  void process_strided(const NAM_SAMPLE* input, int inputStride, NAM_SAMPLE* output, int outputStride,
                       const int num_frames) override;

  /// \brief Resize buffers for maxBufferSize frames
  void SetMaxBufferSize(const int maxBufferSize) override;

  int GetPrewarmSamples() override { return mPrewarmSamples; };
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override;
  bool ConstantInputGivesConstantOutput() const override { return true; };

  /// \brief Scale all temporal convolutions (plugin oversampling)
  void SetTimeScale(const int scale) override;

protected:
  std::vector<TCNKANBlock> mBlocks;
  Conv1x1 mInputConv;   ///< 1 -> C, 1x1
  Conv1D mOutputConv;   ///< C -> 1, head_kernel_size taps, causal
  double mHeadScale = 0.01;
  int mHeadKernelSize = 1;
  bool mHeadAccumulate = false;

  Eigen::MatrixXf mStream;     ///< (C x maxBufferSize) residual stream scratch
  Eigen::MatrixXf mHeadAcc;    ///< (C x maxBufferSize) head accumulator scratch
  int mPrewarmSamples = 0;

  /// \brief Run the network on a conditioning matrix and write mono output
  void _run(const Eigen::MatrixXf& cond, const int num_frames, NAM_SAMPLE* output);
};

/// \brief Configuration for a TCNKAN model
struct TCNKANConfig : public ModelConfig
{
  int channels = 0;
  std::vector<int> kernel_sizes;
  std::vector<int> dilations;
  int kan_grid = 5;
  int kan_order = 3;
  int oversampling = 1;
  double head_scale = 0.01;
  int head_kernel_size = 1;
  float t_min = -1.5f;
  float t_max = 1.5f;
  bool use_norm = true;
  bool input_mixer = false;
  bool head_accumulate = false;
  bool input_conv_bias = true;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override;
};

/// \brief Parse a TCNKAN configuration from JSON
/// \throws std::runtime_error On invalid config or oversampling > 1
TCNKANConfig parse_config_json(const nlohmann::json& config);

/// \brief Config parser for ConfigParserRegistry
std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate);

} // namespace tcnkan
} // namespace nam