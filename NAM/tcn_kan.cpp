#include "tcn_kan.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "registry.h"

namespace nam
{
namespace tcnkan
{
namespace
{

/// \brief Build the clamped B-spline knot vector (Python _build_knot_vector)
///
/// Layout (length 2k + g + 1):
///   [t_min]*(k+1), interior_1..interior_{g-1}, [t_max]*(k+1)
/// with interior_i = t_min + (i/g)*(t_max - t_min).
std::vector<float> build_knot_vector(const float t_min, const float t_max, const int g, const int k)
{
  const int n_knots = 2 * k + g + 1;
  std::vector<float> knots(n_knots, 0.0f);
  for (int i = 0; i <= k; i++)
    knots[i] = t_min;
  for (int i = 1; i <= g - 1; i++)
    knots[k + i] = t_min + ((float)i / (float)g) * (t_max - t_min);
  for (int i = 0; i <= k; i++)
    knots[n_knots - 1 - i] = t_max;
  return knots;
}

/// \brief Evaluate the k+1 active B-spline basis functions at x
///
/// Scalar float32 replica of Python _bspline_basis_fast: clamp x into
/// [t_min, t_max - eps], locate the knot interval with an upper-bound
/// search (torch.searchsorted right=True), evaluate the degree-0 indicator,
/// then run the Cox-de Boor recursion with the 0/0 = 0 convention.
///
/// \param x Evaluation point
/// \param knots Clamped knot vector (length n_basis + k + 1)
/// \param k Spline degree
/// \param n_basis Total basis count (k + g)
/// \param active_base Out: index of the first active basis function (l - k)
/// \param basis Out: k+1 active basis values
void eval_basis(const float x, const std::vector<float>& knots, const int k, const int n_basis, int& active_base,
                std::vector<float>& basis)
{
  const float t_min = knots[k];
  const float t_max = knots[n_basis];

  // Clamp into [t_min, t_max - eps] for spline evaluation only.
  const float x_clamped = std::min(std::max(x, t_min), t_max - kEpsClamp);

  // searchsorted(knots, x_clamped, right=True): first index with knots[idx] > x_clamped.
  const auto it = std::upper_bound(knots.begin(), knots.end(), x_clamped);
  int idx = (int)std::distance(knots.begin(), it);
  int l = idx - 1;
  l = std::max(l, k);
  l = std::min(l, n_basis - 1);

  // Local knots T = [t_{l-k}, ..., t_{l+k+1}] (2k + 2 values).
  const int n_T = 2 * k + 2;
  std::vector<float> T(n_T);
  for (int i = 0; i < n_T; i++)
    T[i] = knots[l - k + i];

  // Degree-0 indicator: b[i] = 1 if T[i] <= x < T[i+1] (2k+1 values).
  std::vector<float> b(2 * k + 1, 0.0f);
  for (int i = 0; i <= 2 * k; i++)
    b[i] = (T[i] <= x_clamped && x_clamped < T[i + 1]) ? 1.0f : 0.0f;

  // Cox-de Boor recursion.
  for (int j = 1; j <= k; j++)
  {
    const int L_new = 2 * k + 1 - j;
    std::vector<float> nb(L_new, 0.0f);
    for (int i = 0; i < L_new; i++)
    {
      const float denom_left = T[i + j] - T[i];
      const float denom_right = T[i + j + 1] - T[i + 1];
      float left = 0.0f;
      float right = 0.0f;
      if (std::fabs(denom_left) > kEpsDiv)
        left = b[i] * (x_clamped - T[i]) / denom_left;
      if (std::fabs(denom_right) > kEpsDiv)
        right = b[i + 1] * (T[i + j + 1] - x_clamped) / denom_right;
      nb[i] = left + right;
    }
    b = std::move(nb);
  }

  active_base = l - k;
  basis.assign(b.begin(), b.end());
}

} // namespace

// KANSpline ==================================================================

nam::tcnkan::KANSpline::KANSpline(const int channels, const SplineParams& params)
: mChannels(channels)
, mNBasis(params.spline_order + params.grid_size)
, mParams(params)
, mKnots(build_knot_vector(params.t_min, params.t_max, params.grid_size, params.spline_order))
, mXTable(kTableSize, 0.0f)
, mBasisMatrix(kTableSize, mNBasis)
, mSplineTable(channels, kTableSize)
, mBaseWeight(Eigen::VectorXf::Zero(channels))
, mSplineWeight(Eigen::MatrixXf::Zero(channels, mNBasis))
{
  if (channels <= 0 || params.grid_size < 1 || params.spline_order < 0 || params.t_max <= params.t_min)
    throw std::runtime_error("TCNKAN: invalid spline parameters");
  // x_table: linspace(t_min, t_max, kTableSize) — matches torch.linspace.
  const float step = (params.t_max - params.t_min) / (float)(kTableSize - 1);
  for (int i = 0; i < kTableSize; i++)
    mXTable[i] = params.t_min + step * (float)i;
  mXTable[0] = params.t_min;
  mXTable[kTableSize - 1] = params.t_max;
  compute_basis_matrix();
}

void nam::tcnkan::KANSpline::compute_basis_matrix()
{
  mBasisMatrix.setZero();
  std::vector<float> basis;
  for (int pt = 0; pt < kTableSize; pt++)
  {
    int active_base = 0;
    eval_basis(mXTable[pt], mKnots, mParams.spline_order, mNBasis, active_base, basis);
    for (int j = 0; j <= mParams.spline_order; j++)
      mBasisMatrix(pt, active_base + j) = basis[j];
  }
}

void nam::tcnkan::KANSpline::set_weights(std::vector<float>::iterator& weights)
{
  for (int c = 0; c < mChannels; c++)
    mBaseWeight(c) = *(weights++);
  for (int c = 0; c < mChannels; c++)
    for (int i = 0; i < mNBasis; i++)
      mSplineWeight(c, i) = *(weights++);
}

void nam::tcnkan::KANSpline::build_table()
{
  // spline_table = base (x) x_table + spline_weight @ basis_matrix^T
  const Eigen::Map<Eigen::VectorXf> x_table_map(mXTable.data(), kTableSize);
  mSplineTable.noalias() = mBaseWeight * x_table_map.transpose();
  mSplineTable.noalias() += mSplineWeight * mBasisMatrix.transpose();

  // Mirror into the contiguous per-channel layout used by apply().
  mTableFlat.resize((size_t)mChannels * kTableSize);
  for (int c = 0; c < mChannels; c++)
  {
    float* row = mTableFlat.data() + (size_t)c * kTableSize;
    for (int lo = 0; lo < kTableSize; lo++)
      row[lo] = mSplineTable(c, lo);
  }
}

void nam::tcnkan::KANSpline::apply(Eigen::MatrixXf& x, const int num_frames) const
{
  const float t_min = mParams.t_min;
  const float t_max = mParams.t_max;
  const float t_clamp = t_max - kEpsClamp;
  const float inv_span = 1.0f / (t_max - t_min);
  const float scale_idx = (float)(kTableSize - 1);
  const float* NAM_RESTRICT table = mTableFlat.data();
  const float* NAM_RESTRICT base = mBaseWeight.data();

  // Frame-outer / channel-inner: x(c, f) for a fixed f is contiguous across
  // channels (column-major storage), so this ordering keeps the stream access
  // cache-friendly. The table row per channel is contiguous (mTableFlat), so
  // the gather reads sequentially within a row.
  //
  // Branchless: the in-grid lerp and the out-of-grid extrapolation are both
  // computed and selected arithmetically, removing the data-dependent branch
  // (and its mispredicts). Out-of-grid gathers stay in bounds because the
  // clamped index maps into [t_min, t_max - eps] -> lo in [0, kTableSize-1].
  for (int f = 0; f < num_frames; f++)
  {
    float* NAM_RESTRICT frame = x.data() + (size_t)f * mChannels;
    for (int c = 0; c < mChannels; c++)
    {
      const float v = frame[c];
      const float in_grid = (v >= t_min && v <= t_max) ? 1.0f : 0.0f;
      const float xc = std::min(std::max(v, t_min), t_clamp);
      const float idx_f = (xc - t_min) * inv_span * scale_idx;
      int lo = (int)idx_f;
      if (lo < 0)
        lo = 0;
      else if (lo > kTableSize - 1)
        lo = kTableSize - 1;
      const int hi = (lo < kTableSize - 1) ? lo + 1 : kTableSize - 1;
      const float frac = idx_f - (float)lo;
      const float* NAM_RESTRICT row = table + (size_t)c * kTableSize;
      const float lerp = (1.0f - frac) * row[lo] + frac * row[hi];
      const float extrap = base[c] * v;
      frame[c] = in_grid * lerp + (1.0f - in_grid) * extrap;
    }
  }
}

// TCNKANBlock =================================================================

void nam::tcnkan::TCNKANBlock::set_weights(const int channels, const int kernel_size, const int dilation,
                                           const bool use_norm, const bool use_input_mixer, const int cond_channels,
                                           const SplineParams& spline_params, std::vector<float>::iterator& weights)
{
  // Causal dilated conv (weight + bias)
  conv.set_size_and_weights_(channels, channels, kernel_size, dilation, true, 1, weights);

  // Optional input mixer (weight only; bias=False)
  if (use_input_mixer)
  {
    input_mixer.emplace(cond_channels, channels, false);
    input_mixer->set_weights_(weights);
  }

  // BatchNorm (weight, bias, running_mean, running_var) — eps is fixed.
  mUseNorm = use_norm;
  if (use_norm)
  {
    Eigen::VectorXf bn_weight(Eigen::VectorXf::Zero(channels));
    Eigen::VectorXf bn_bias(Eigen::VectorXf::Zero(channels));
    Eigen::VectorXf running_mean(Eigen::VectorXf::Zero(channels));
    Eigen::VectorXf running_var(Eigen::VectorXf::Zero(channels));
    for (int c = 0; c < channels; c++)
      bn_weight(c) = *(weights++);
    for (int c = 0; c < channels; c++)
      bn_bias(c) = *(weights++);
    for (int c = 0; c < channels; c++)
      running_mean(c) = *(weights++);
    for (int c = 0; c < channels; c++)
      running_var(c) = *(weights++);
    mBnScale.resize(channels);
    mBnLoc.resize(channels);
    for (int c = 0; c < channels; c++)
    {
      mBnScale(c) = bn_weight(c) / std::sqrt(kBnEps + running_var(c));
      mBnLoc(c) = bn_bias(c) - mBnScale(c) * running_mean(c);
    }
  }

  // KAN spline (base_weight + spline_weight)
  spline = KANSpline(channels, spline_params);
  spline.set_weights(weights);
  spline.build_table();

  // 1x1 proj (weight + bias)
  proj.emplace(channels, channels, true);
  proj->set_weights_(weights);
}

void nam::tcnkan::TCNKANBlock::SetMaxBufferSize(const int maxBufferSize)
{
  conv.SetMaxBufferSize(maxBufferSize);
  if (proj.has_value())
    proj->SetMaxBufferSize(maxBufferSize);
  if (input_mixer.has_value())
    input_mixer->SetMaxBufferSize(maxBufferSize);
  mScratch.resize(channels_out(), maxBufferSize);
}

void nam::tcnkan::TCNKANBlock::SetTimeScale(const int scale)
{
  conv.SetDilationScale(scale);
}

int nam::tcnkan::TCNKANBlock::get_receptive_field() const
{
  return (int)((conv.get_kernel_size() - 1) * conv.get_dilation());
}

int nam::tcnkan::TCNKANBlock::channels_out() const
{
  return (int)conv.get_out_channels();
}

void nam::tcnkan::TCNKANBlock::Process(Eigen::MatrixXf& stream, const Eigen::MatrixXf& cond, const int num_frames,
                                       Eigen::MatrixXf* post_acc)
{
  // Dilated causal conv into scratch.
  conv.Process(stream, num_frames);
  mScratch.leftCols(num_frames) = conv.GetOutput().leftCols(num_frames);

  // Optional right-aligned 1x1 mix of the conditioning signal.
  if (input_mixer.has_value())
  {
    input_mixer->process_(cond, num_frames);
    mScratch.leftCols(num_frames) += input_mixer->GetOutput().leftCols(num_frames);
  }

  // BatchNorm (frozen running stats: affine transform).
  if (mUseNorm)
  {
    for (int f = 0; f < num_frames; f++)
      mScratch.col(f) = mScratch.col(f).cwiseProduct(mBnScale) + mBnLoc;
  }

  // Spline activation.
  spline.apply(mScratch, num_frames);

  // Head accumulation: post-activation output feeds the accumulate head.
  if (post_acc != nullptr)
    post_acc->leftCols(num_frames).noalias() += mScratch.leftCols(num_frames);

  // 1x1 projection, then right-aligned residual add (same frame alignment).
  proj->process_(mScratch.leftCols(num_frames), num_frames);
  stream.leftCols(num_frames).noalias() += proj->GetOutput().leftCols(num_frames);
}

void nam::tcnkan::TCNKANBlock::PrewarmStep(Eigen::MatrixXf& stream, const Eigen::MatrixXf& cond,
                                           Eigen::MatrixXf* post_acc)
{
  // Fill the conv history with the current (steady-state) stream column.
  conv.FillHistory(stream.col(0));
  Process(stream, cond, 1, post_acc);
}

// TCNKAN =====================================================================

nam::tcnkan::TCNKAN::TCNKAN(const int channels, const std::vector<int>& kernel_sizes, const std::vector<int>& dilations,
                            const SplineParams& spline_params, const double head_scale, const int head_kernel_size,
                            const bool use_norm, const bool input_mixer, const bool head_accumulate,
                            const bool input_conv_bias, std::vector<float>& weights, const double expected_sample_rate)
: Buffer(1, 1, /*receptive_field=*/1 + (head_kernel_size - 1), expected_sample_rate)
, mInputConv(1, channels, input_conv_bias)
, mOutputConv()
, mHeadScale(head_scale)
, mHeadKernelSize(head_kernel_size)
, mHeadAccumulate(head_accumulate)
{
  if (kernel_sizes.size() != dilations.size() || kernel_sizes.empty())
    throw std::runtime_error("TCNKAN: kernel_size/dilation count mismatch");
  if (channels <= 0 || head_kernel_size < 1)
    throw std::runtime_error("TCNKAN: invalid channels or head kernel size");

  // Verify the weight count against the spec Section 12.2 layout.
  const int n_basis = spline_params.spline_order + spline_params.grid_size;
  size_t expected = (size_t)channels; // input_conv.weight (C, 1, 1)
  if (input_conv_bias)
    expected += (size_t)channels; // input_conv.bias (C,)
  for (size_t i = 0; i < kernel_sizes.size(); i++)
  {
    expected += (size_t)channels * channels * kernel_sizes[i]; // conv.weight (C, C, K)
    expected += (size_t)channels;                              // conv.bias (C,)
    if (input_mixer)
      expected += (size_t)channels; // input_mixer.weight (C, 1, 1), bias=False
    if (use_norm)
      expected += 4 * (size_t)channels; // norm weight/bias/mean/var
    expected += (size_t)channels;       // spline base_weight (C,)
    expected += (size_t)channels * n_basis; // spline spline_weight (C, n_basis)
    expected += (size_t)channels * channels; // proj.weight (C, C, 1)
    expected += (size_t)channels;            // proj.bias (C,)
  }
  expected += (size_t)channels * head_kernel_size; // output_conv.weight (1, C, headK)
  expected += 1;                                   // output_conv.bias (1,)

  if (weights.size() != expected)
    throw std::runtime_error("TCNKAN: weight count mismatch (expected " + std::to_string(expected) + ", got "
                             + std::to_string(weights.size()) + ")");

  // True receptive field: 1 + sum((K_i - 1) * d_i) + (head_kernel_size - 1).
  int receptive_field = 1 + (head_kernel_size - 1);
  for (size_t i = 0; i < kernel_sizes.size(); i++)
    receptive_field += (kernel_sizes[i] - 1) * dilations[i];
  _set_receptive_field(receptive_field);

  // Input conv (1 -> C, 1x1). The iterator advances as weights are consumed.
  std::vector<float>::iterator it = weights.begin();
  mInputConv.set_weights_(it);

  // Residual blocks (single iterator advancing through the weight vector).
  mBlocks.resize(kernel_sizes.size());
  for (size_t i = 0; i < kernel_sizes.size(); i++)
    mBlocks[i].set_weights(channels, kernel_sizes[i], dilations[i], use_norm, input_mixer, /*cond_channels=*/1,
                           spline_params, it);

  // Output conv (C -> 1, head_kernel_size taps, dilation 1, bias).
  mOutputConv.set_size_and_weights_(channels, 1, head_kernel_size, 1, true, 1, it);

  if (it != weights.end())
    throw std::runtime_error("TCNKAN: trailing weights after output conv");

  mPrewarmSamples = receptive_field;
}

void nam::tcnkan::TCNKAN::SetMaxBufferSize(const int maxBufferSize)
{
  DSP::SetMaxBufferSize(maxBufferSize);
  mInputConv.SetMaxBufferSize(maxBufferSize);
  mOutputConv.SetMaxBufferSize(maxBufferSize);
  for (auto& block : mBlocks)
    block.SetMaxBufferSize(maxBufferSize);
  mStream.resize(mBlocks.empty() ? 0 : (int)mBlocks[0].channels_out(), maxBufferSize);
  mHeadAcc.resize(mStream.rows(), maxBufferSize);
}

void nam::tcnkan::TCNKAN::_run(const Eigen::MatrixXf& cond, const int num_frames, NAM_SAMPLE* output)
{
  // Input conv: 1 -> C (pointwise).
  mInputConv.process_(cond, num_frames);
  mStream.leftCols(num_frames) = mInputConv.GetOutput().leftCols(num_frames);

  if (mHeadAccumulate)
    mHeadAcc.leftCols(num_frames).setZero();

  for (auto& block : mBlocks)
    block.Process(mStream, cond, num_frames, mHeadAccumulate ? &mHeadAcc : nullptr);

  // Head: accumulate variant sums post-activations; otherwise the final
  // residual stream feeds the output conv.
  const Eigen::MatrixXf& head_input = mHeadAccumulate ? mHeadAcc : mStream;
  mOutputConv.Process(head_input, num_frames);

  const float head_scale = (float)mHeadScale;
  for (int s = 0; s < num_frames; s++)
    output[s] = (NAM_SAMPLE)(head_scale * mOutputConv.GetOutput()(0, s));
}

void nam::tcnkan::TCNKAN::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  _update_buffers_(input, num_frames);
  const long i_start = _input_buffer_offset;
  Eigen::MatrixXf cond(1, num_frames);
  for (int i = 0; i < num_frames; i++)
    cond(0, i) = _input_buffers[0][i_start + i];
  _run(cond, num_frames, output[0]);
  nam::Buffer::_advance_input_buffer_(num_frames);
}

void nam::tcnkan::TCNKAN::process_strided(const NAM_SAMPLE* input, int inputStride, NAM_SAMPLE* output,
                                          int outputStride, const int num_frames)
{
  constexpr long kInputBufferSafetyFactor = 32;
  const long minimum_input_buffer_size = (long)_receptive_field + kInputBufferSafetyFactor * (long)num_frames;
  if ((long)_input_buffers[0].size() < minimum_input_buffer_size)
  {
    long new_buffer_size = 2;
    while (new_buffer_size < minimum_input_buffer_size)
      new_buffer_size *= 2;
    _input_buffers[0].resize((size_t)new_buffer_size);
    std::fill(_input_buffers[0].begin(), _input_buffers[0].end(), 0.0f);
  }

  if (_input_buffer_offset + num_frames > (long)_input_buffers[0].size())
    _rewind_buffers_();

  for (long i = _input_buffer_offset, j = 0; j < num_frames; i++, j++)
    _input_buffers[0][i] = (float)input[(size_t)j * (size_t)inputStride];

  Eigen::MatrixXf cond(1, num_frames);
  for (int i = 0; i < num_frames; i++)
    cond(0, i) = _input_buffers[0][_input_buffer_offset + i];
  _run(cond, num_frames, output);

  nam::Buffer::_advance_input_buffer_(num_frames);
}

void nam::tcnkan::TCNKAN::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  if (GetMaxBufferSize() == 0)
    SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);

  // Steady-state prewarm: fill each conv's history with the current stream
  // column and advance one frame per block (mirrors ConvNet::prewarm).
  Eigen::MatrixXf cond(1, 1);
  cond(0, 0) = constantInput == nullptr ? 0.0f : (float)constantInput[0];

  mInputConv.process_(cond, 1);
  mStream.leftCols(1) = mInputConv.GetOutput().leftCols(1);

  if (mHeadAccumulate)
    mHeadAcc.leftCols(1).setZero();

  for (auto& block : mBlocks)
    block.PrewarmStep(mStream, cond, mHeadAccumulate ? &mHeadAcc : nullptr);

  // Fill the output conv history with the head input's steady-state column
  // (the accumulator in head_accumulate mode, else the residual stream).
  const Eigen::MatrixXf& head_input = mHeadAccumulate ? mHeadAcc : mStream;
  mOutputConv.FillHistory(head_input.col(0));
  mOutputConv.Process(head_input, 1);

  if (constantOutput != nullptr)
    constantOutput[0] = (NAM_SAMPLE)((float)mHeadScale * mOutputConv.GetOutput()(0, 0));
}

void nam::tcnkan::TCNKAN::SetTimeScale(const int scale)
{
  for (auto& block : mBlocks)
    block.SetTimeScale(scale);
  mOutputConv.SetDilationScale(scale);

  mPrewarmSamples = 1 + (mHeadKernelSize - 1);
  for (const auto& block : mBlocks)
    mPrewarmSamples += block.get_receptive_field();
  _set_receptive_field(mPrewarmSamples);
}

// Config =====================================================================

nam::tcnkan::TCNKANConfig nam::tcnkan::parse_config_json(const nlohmann::json& config)
{
  TCNKANConfig c;
  c.channels = config.at("channels").get<int>();

  // kernel_size: single int (uniform) or per-layer sequence.
  c.dilations = config.at("dilations").get<std::vector<int>>();
  if (config.at("kernel_size").is_array())
  {
    c.kernel_sizes = config.at("kernel_size").get<std::vector<int>>();
    if (c.kernel_sizes.size() != c.dilations.size())
      throw std::runtime_error("TCNKAN: kernel_size sequence length must match dilations");
  }
  else
  {
    const int k = config.at("kernel_size").get<int>();
    c.kernel_sizes.assign(c.dilations.size(), k);
  }
  if (c.dilations.empty())
    throw std::runtime_error("TCNKAN: empty dilations");

  c.kan_grid = config.value("kan_grid", 5);
  c.kan_order = config.value("kan_order", 3);
  c.oversampling = config.value("oversampling", 1);
  if (c.oversampling != 1)
    throw std::runtime_error("TCNKAN: only oversampling R=1 is supported (got "
                             + std::to_string(c.oversampling) + ")");
  c.head_scale = config.value("head_scale", 0.01);
  c.head_kernel_size = config.value("head_kernel_size", 1);
  if (config.contains("kan_grid_range"))
  {
    const auto& range = config.at("kan_grid_range");
    c.t_min = range[0].get<float>();
    c.t_max = range[1].get<float>();
  }
  c.use_norm = config.value("use_norm", true);
  c.input_mixer = config.value("input_mixer", false);
  c.head_accumulate = config.value("head_accumulate", false);
  c.input_conv_bias = config.value("input_conv_bias", true);

  if (c.kan_grid < 1 || c.kan_order < 0 || c.t_max <= c.t_min)
    throw std::runtime_error("TCNKAN: invalid spline configuration");
  return c;
}

std::unique_ptr<nam::DSP> nam::tcnkan::TCNKANConfig::create(std::vector<float> weights, double sampleRate)
{
  SplineParams spline_params;
  spline_params.grid_size = kan_grid;
  spline_params.spline_order = kan_order;
  spline_params.t_min = t_min;
  spline_params.t_max = t_max;
  return std::make_unique<nam::tcnkan::TCNKAN>(channels, kernel_sizes, dilations, spline_params, head_scale,
                                               head_kernel_size, use_norm, input_mixer, head_accumulate,
                                               input_conv_bias, weights, sampleRate);
}

std::unique_ptr<nam::ModelConfig> nam::tcnkan::create_config(const nlohmann::json& config, double sampleRate)
{
  (void)sampleRate;
  auto c = std::make_unique<TCNKANConfig>();
  auto parsed = parse_config_json(config);
  *c = parsed;
  return c;
}

namespace
{
static nam::ConfigParserHelper _register_TCNKAN("TCNKAN", nam::tcnkan::create_config);
} // namespace

} // namespace tcnkan
} // namespace nam