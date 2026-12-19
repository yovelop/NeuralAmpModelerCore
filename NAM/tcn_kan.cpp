#include "tcn_kan.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "registry.h"

#if defined(_OPENMP)
namespace
{
/// \brief Minimum frames per chunk for TCNKAN OpenMP frame parallelism.
constexpr int kTCNKANMinChunk = 256;

/// \brief Minimum total frames before OpenMP frame parallelism kicks in.
///
/// Below ~1024 frames the fork/join overhead exceeds the parallel benefit
/// (measured: buffer 512 -> OMP ~93% of sequential, i.e. slower; the gain only
/// appears at large buffers, e.g. 4096 -> ~127%). Typical DAW buffers (64-512)
/// therefore run the sequential path, which is faster at those sizes.
constexpr int kTCNKANMinFrames = 1024;

int TCNKANEnvInt(const char* name, const int defaultValue)
{
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0')
    return defaultValue;
  char* end = nullptr;
  const long parsed = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || parsed <= 0)
    return defaultValue;
  return (int)parsed;
}

/// \brief Whether TCNKAN frame parallelism is enabled for this call.
///
/// Default ON (the KAN model benefits from multicore); set
/// NAM_TCNKAN_FRAME_OMP=0 to force the sequential path.
bool TCNKANFrameOMPEnabled(const int num_frames)
{
  const char* v = std::getenv("NAM_TCNKAN_FRAME_OMP");
  bool enabled = true;
  if (v != nullptr && v[0] != '\0')
    enabled = !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
  return enabled && num_frames >= kTCNKANMinFrames;
}

int TCNKANFrameOMPThreads()
{
  const int envThreads = TCNKANEnvInt("NAM_TCNKAN_FRAME_OMP_THREADS", 0);
  if (envThreads > 0)
    return std::min(envThreads, 64);
  const unsigned hw = std::thread::hardware_concurrency();
  return hw > 0 ? (int)hw : 4;
}
} // namespace
#endif

// AVX2 runtime dispatch for the planar conv / pointwise inner loops. MSVC
// emits _mm256 intrinsics on x64 without /arch:AVX2; the cpuid guard below
// keeps non-AVX2 CPUs on the scalar path (no SIGILL). Mirrors a2_simd's
// DetectAVX2. mul+add (not FMA) keeps the vector body bitwise-identical to the
// scalar tail and to the sequential path, so chunked OpenMP stays bitwise.
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
namespace
{
inline bool DetectAVX2() noexcept
{
#if defined(_MSC_VER)
  int r[4]{};
  __cpuid(r, 0);
  if (r[0] < 7)
    return false;
  __cpuidex(r, 1, 0);
  const unsigned ecx = static_cast<unsigned>(r[2]);
  if ((ecx & ((1u << 12) | (1u << 27) | (1u << 28))) != ((1u << 12) | (1u << 27) | (1u << 28)))
    return false;
  if ((_xgetbv(0) & 6) != 6)
    return false;
  __cpuidex(r, 7, 0);
  return (static_cast<unsigned>(r[1]) & (1u << 5)) != 0;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2");
#endif
}
const bool g_kan_avx2 = DetectAVX2();
} // namespace
#else
namespace
{
const bool g_kan_avx2 = false;
}
#endif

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
  applyRange(x, 0, num_frames);
}

void nam::tcnkan::KANSpline::applyRange(Eigen::MatrixXf& x, const int begin, const int num_frames) const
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
    float* NAM_RESTRICT frame = x.data() + (size_t)(begin + f) * mChannels;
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

void nam::tcnkan::KANSpline::applyPlanar(float* x, const int stride, const int begin, const int num_frames) const
{
  const float t_min = mParams.t_min;
  const float t_max = mParams.t_max;
  const float t_clamp = t_max - kEpsClamp;
  const float inv_span = 1.0f / (t_max - t_min);
  const float scale_idx = (float)(kTableSize - 1);
  const float* NAM_RESTRICT table = mTableFlat.data();
  const float* NAM_RESTRICT base = mBaseWeight.data();

  // Channel-outer / frame-inner: x is planar, so each channel's frames are
  // contiguous. Same per-value math as applyRange (branchless select), giving
  // bitwise-identical results; the contiguous layout keeps the row access
  // cache-friendly and the inner loop auto-vectorizable where possible.
  for (int c = 0; c < mChannels; c++)
  {
    float* NAM_RESTRICT row = x + (size_t)c * stride + begin;
    const float* NAM_RESTRICT trow = table + (size_t)c * kTableSize;
    const float bw = base[c];
#if defined(_M_X64) || defined(__x86_64__)
    if (g_kan_avx2)
    {
      // Vectorize the index math + lerp across 8 frames; the table gathers are
      // the only scalar-indexed access. lo <= kTableSize-2 always, so lo+1 is
      // in-bounds and both gathers stay in the (L1-resident) table row.
      const __m256 v_min = _mm256_set1_ps(t_min);
      const __m256 v_max = _mm256_set1_ps(t_max);
      const __m256 v_clamp = _mm256_set1_ps(t_clamp);
      const __m256 v_inv_span = _mm256_set1_ps(inv_span);
      const __m256 v_scale_idx = _mm256_set1_ps(scale_idx);
      const __m256 v_tmin = _mm256_set1_ps(t_min);
      const __m256 v_bw = _mm256_set1_ps(bw);
      const __m256i v_zero = _mm256_setzero_si256();
      const __m256i v_top = _mm256_set1_epi32(kTableSize - 1);
      int f = 0;
      for (; f + 8 <= num_frames; f += 8)
      {
        const __m256 v = _mm256_loadu_ps(row + f);
        // In-grid mask (all-ones where t_min <= v <= t_max); blendv selects the
        // lerp inside the grid and the linear extrapolation outside, in one op
        // (bitwise-identical to the scalar select: in_grid is exactly 0 or 1).
        const __m256 mask = _mm256_and_ps(_mm256_cmp_ps(v, v_min, _CMP_GE_OQ),
                                          _mm256_cmp_ps(v, v_max, _CMP_LE_OQ));
        const __m256 xc = _mm256_min_ps(_mm256_max_ps(v, v_min), v_clamp);
        // Two-mult order ((xc-t_min)*inv_span)*scale_idx matches the scalar tail
        // bitwise, so body and tail agree frame-for-frame (OMP bitwise safety).
        const __m256 idx_f =
            _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(xc, v_tmin), v_inv_span), v_scale_idx);
        __m256i lo_i = _mm256_cvttps_epi32(idx_f);
        lo_i = _mm256_max_epi32(lo_i, v_zero);
        lo_i = _mm256_min_epi32(lo_i, v_top);
        const __m256 frac = _mm256_sub_ps(idx_f, _mm256_cvtepi32_ps(lo_i));
        const __m256 a = _mm256_i32gather_ps(trow, lo_i, 4);
        const __m256 b = _mm256_i32gather_ps(trow, _mm256_add_epi32(lo_i, _mm256_set1_epi32(1)), 4);
        const __m256 lerp = _mm256_add_ps(a, _mm256_mul_ps(frac, _mm256_sub_ps(b, a)));
        const __m256 extrap = _mm256_mul_ps(v_bw, v);
        const __m256 res = _mm256_blendv_ps(extrap, lerp, mask);
        _mm256_storeu_ps(row + f, res);
      }
      for (; f < num_frames; f++)
      {
        const float v = row[f];
        const float in_grid = (v >= t_min && v <= t_max) ? 1.0f : 0.0f;
        const float xc = std::min(std::max(v, t_min), t_clamp);
        const float idx_f = (xc - t_min) * inv_span * scale_idx;
        int lo = (int)idx_f;
        if (lo < 0)
          lo = 0;
        else if (lo > kTableSize - 1)
          lo = kTableSize - 1;
        const float frac = idx_f - (float)lo;
        float ab[2];
        std::memcpy(ab, trow + lo, sizeof(ab));
        const float lerp = ab[0] + frac * (ab[1] - ab[0]);
        const float extrap = bw * v;
        row[f] = in_grid * lerp + (1.0f - in_grid) * extrap;
      }
    }
    else
#endif
    {
      for (int f = 0; f < num_frames; f++)
      {
        const float v = row[f];
        const float in_grid = (v >= t_min && v <= t_max) ? 1.0f : 0.0f;
        const float xc = std::min(std::max(v, t_min), t_clamp);
        const float idx_f = (xc - t_min) * inv_span * scale_idx;
        int lo = (int)idx_f;
        if (lo < 0)
          lo = 0;
        else if (lo > kTableSize - 1)
          lo = kTableSize - 1;
        const float frac = idx_f - (float)lo;
        float ab[2];
        std::memcpy(ab, trow + lo, sizeof(ab));
        const float lerp = ab[0] + frac * (ab[1] - ab[0]);
        const float extrap = bw * v;
        row[f] = in_grid * lerp + (1.0f - in_grid) * extrap;
      }
    }
  }
}

// PlanarPointwise =============================================================

nam::tcnkan::PlanarPointwise::PlanarPointwise(const int in_channels, const int out_channels, const bool do_bias)
: mInChannels(in_channels)
, mOutChannels(out_channels)
, mDoBias(do_bias)
, mWeight((size_t)in_channels * out_channels, 0.0f)
, mBias(do_bias ? (size_t)out_channels : 0, 0.0f)
{
}

void nam::tcnkan::PlanarPointwise::set_weights(std::vector<float>::iterator& weights)
{
  // Conv1x1 order: out-major, in-inner (w[o*in_ch + i]), then bias.
  for (int o = 0; o < mOutChannels; o++)
    for (int i = 0; i < mInChannels; i++)
      mWeight[(size_t)o * mInChannels + i] = *(weights++);
  if (mDoBias)
    for (int o = 0; o < mOutChannels; o++)
      mBias[o] = *(weights++);
}

void nam::tcnkan::PlanarPointwise::SetMaxBufferSize(const int maxBufferSize)
{
  mMaxBufferSize = maxBufferSize;
  mOutput.assign((size_t)mOutChannels * maxBufferSize, 0.0f);
}

void nam::tcnkan::PlanarPointwise::Process(const float* input, const int in_stride, const int begin,
                                           const int num_frames)
{
  // Mirror Conv1x1::process_impl: out[o, f] = ((w0*in0 + w1*in1) + ...) + bias,
  // accumulated left-associatively over i (first term assigns), bias last.
  const float* NAM_RESTRICT weight = mWeight.data();
  float* NAM_RESTRICT output = mOutput.data();
  for (int o = 0; o < mOutChannels; o++)
  {
    float* NAM_RESTRICT out_row = output + (size_t)o * mMaxBufferSize + begin;
    const float* NAM_RESTRICT wrow = weight + (size_t)o * mInChannels;
    // First input channel assigns (no leading +0), matching the specialized
    // Conv1x1 paths; remaining channels accumulate.
    const float* NAM_RESTRICT in_row0 = input + begin;
#if defined(_M_X64) || defined(__x86_64__)
    if (g_kan_avx2)
    {
      const __m256 vw0 = _mm256_set1_ps(wrow[0]);
      int f = 0;
      for (; f + 8 <= num_frames; f += 8)
        _mm256_storeu_ps(out_row + f, _mm256_mul_ps(vw0, _mm256_loadu_ps(in_row0 + f)));
      for (; f < num_frames; f++)
        out_row[f] = wrow[0] * in_row0[f];
      for (int i = 1; i < mInChannels; i++)
      {
        const float w = wrow[i];
        const float* NAM_RESTRICT in_row = input + (size_t)i * in_stride + begin;
        const __m256 vw = _mm256_set1_ps(w);
        f = 0;
        for (; f + 8 <= num_frames; f += 8)
          // FMA: fused multiply-add (one rounding) -- fewer uops than mul+add.
          _mm256_storeu_ps(out_row + f,
                           _mm256_fmadd_ps(vw, _mm256_loadu_ps(in_row + f),
                                           _mm256_loadu_ps(out_row + f)));
        // Scalar tail uses the same fused op (vfmaddss) for bitwise agreement.
        for (; f < num_frames; f++)
        {
          const __m128 t = _mm_fmadd_ps(_mm_set1_ps(w), _mm_set1_ps(in_row[f]),
                                        _mm_load_ss(out_row + f));
          _mm_store_ss(out_row + f, t);
        }
      }
    }
    else
#endif
    {
      for (int f = 0; f < num_frames; f++)
        out_row[f] = wrow[0] * in_row0[f];
      for (int i = 1; i < mInChannels; i++)
      {
        const float w = wrow[i];
        const float* NAM_RESTRICT in_row = input + (size_t)i * in_stride + begin;
        for (int f = 0; f < num_frames; f++)
          out_row[f] += w * in_row[f];
      }
    }
    if (mDoBias)
    {
      const float b = mBias[o];
      for (int f = 0; f < num_frames; f++)
        out_row[f] += b;
    }
  }
}

// PlanarRingConv ===============================================================

void nam::tcnkan::PlanarRingConv::set_size(const int in_channels, const int out_channels, const int kernel_size,
                                           const int dilation, const bool do_bias)
{
  mInChannels = in_channels;
  mOutChannels = out_channels;
  mKernelSize = kernel_size;
  mBaseDilation = dilation;
  mDilation = dilation;
  mDilationScale = 1;
  mDoBias = do_bias;
  mWeight.assign((size_t)kernel_size * out_channels * in_channels, 0.0f);
  mBias.assign(do_bias ? (size_t)out_channels : 0, 0.0f);
}

void nam::tcnkan::PlanarRingConv::set_weights(std::vector<float>::iterator& weights)
{
  // Conv1D order: out-major, in-middle, kernel-inner. Consume in that order and
  // remap into [k][o][i] so Compute can read a contiguous per-tap [o][i] block.
  for (int o = 0; o < mOutChannels; o++)
    for (int i = 0; i < mInChannels; i++)
      for (int k = 0; k < mKernelSize; k++)
        mWeight[((size_t)k * mOutChannels + o) * mInChannels + i] = *(weights++);
  if (mDoBias)
    for (int o = 0; o < mOutChannels; o++)
      mBias[o] = *(weights++);
}

void nam::tcnkan::PlanarRingConv::SetMaxBufferSize(const int maxBufferSize)
{
  mMaxBufferSize = maxBufferSize;
  mMaxLookback = mKernelSize > 0 ? (long)(mKernelSize - 1) * (long)mDilation : 0;
  mStorageCols = 2 * mMaxLookback + (long)maxBufferSize;
  mStorage.assign((size_t)mInChannels * (size_t)mStorageCols, 0.0f);
  mWritePos = mMaxLookback;
}

void nam::tcnkan::PlanarRingConv::SetDilationScale(const int scale)
{
  const int dilation_scale = std::max(1, scale);
  if (mDilationScale == dilation_scale)
    return;
  mDilationScale = dilation_scale;
  mDilation = mBaseDilation * mDilationScale;
  if (mMaxBufferSize > 0)
    SetMaxBufferSize(mMaxBufferSize);
}

void nam::tcnkan::PlanarRingConv::RewindIfNeeded(const int num_frames)
{
  if (mWritePos + (long)num_frames <= mStorageCols)
    return;
  if (mMaxLookback == 0)
  {
    mWritePos = 0;
    return;
  }
  // Copy the max_lookback history just written back to the start (no aliasing:
  // copy_start = write_pos - max_lookback >= max_lookback).
  const long copy_start = mWritePos - mMaxLookback;
  for (int c = 0; c < mInChannels; c++)
  {
    float* NAM_RESTRICT row = mStorage.data() + (size_t)c * mStorageCols;
    for (long j = 0; j < mMaxLookback; j++)
      row[j] = row[copy_start + j];
  }
  mWritePos = mMaxLookback;
}

void nam::tcnkan::PlanarRingConv::WriteInput(const float* input, const int in_stride, const int num_frames)
{
  RewindIfNeeded(num_frames);
  // Write input[c, f] into storage[c, write_pos + f] (contiguous per channel).
  float* NAM_RESTRICT storage = mStorage.data();
  for (int c = 0; c < mInChannels; c++)
  {
    const float* NAM_RESTRICT in_row = input + (size_t)c * in_stride;
    float* NAM_RESTRICT dst = storage + (size_t)c * mStorageCols + mWritePos;
    for (int f = 0; f < num_frames; f++)
      dst[f] = in_row[f];
  }
}

void nam::tcnkan::PlanarRingConv::ProcessRange(float* output, const int out_stride, const int begin,
                                               const int num_frames)
{
  // Mirror Conv1D::ProcessRange's general accumulation: for each tap k add
  // sum_i w[k,o,i] * in[i, f - lookback_k]; bias added last. The ring is
  // read-only here (WriteInput ran for all frames), so disjoint
  // [begin, begin + num_frames) output ranges are race-free.
  //
  // The first tap (k=0, i=0) ASSIGNS the output instead of zeroing then
  // read-modify-writing it: fma(w, in, 0) == w * in bitwise, and the (k, i)
  // accumulation order is unchanged, so results are bitwise-identical. This
  // drops the separate zeroing pass (a win that scales with small buffers,
  // where the zeroing is a larger fraction of the conv).
  const int C_out = mOutChannels;
  const int C_in = mInChannels;
  const int K = mKernelSize;
  const long dil = mDilation;
  const float* NAM_RESTRICT storage = mStorage.data();
  const float* NAM_RESTRICT weight = mWeight.data();

  if (K > 0 && C_in > 0)
  {
    // First tap k=0 has lookback dil*(K-1); i=0 column.
    const long lookback0 = dil * (long)(K - 1);
    const float* NAM_RESTRICT tap_base0 = storage + mWritePos + (long)begin - lookback0;
    for (int o = 0; o < C_out; o++)
    {
      float* NAM_RESTRICT out_row = output + (size_t)o * out_stride + begin;
      const float w = weight[(size_t)o * C_in]; // w[0, o, 0]
      const float* NAM_RESTRICT in_row = tap_base0;
#if defined(_M_X64) || defined(__x86_64__)
      if (g_kan_avx2)
      {
        const __m256 vw = _mm256_set1_ps(w);
        int f = 0;
        for (; f + 8 <= num_frames; f += 8)
          _mm256_storeu_ps(out_row + f, _mm256_mul_ps(vw, _mm256_loadu_ps(in_row + f)));
        for (; f < num_frames; f++)
          out_row[f] = w * in_row[f];
      }
      else
#endif
      {
        for (int f = 0; f < num_frames; f++)
          out_row[f] = w * in_row[f];
      }
    }
  }
  else
  {
    // Degenerate (no taps / no input channels): zero the output.
    for (int o = 0; o < C_out; o++)
    {
      float* NAM_RESTRICT out_row = output + (size_t)o * out_stride + begin;
      for (int f = 0; f < num_frames; f++)
        out_row[f] = 0.0f;
    }
  }

  for (int k = 0; k < K; k++)
  {
    const long lookback = dil * (long)(K - 1 - k);
    // Column of the ring holding frame `begin` for tap k.
    const float* NAM_RESTRICT tap_base = storage + mWritePos + (long)begin - lookback;
    for (int o = 0; o < C_out; o++)
    {
      float* NAM_RESTRICT out_row = output + (size_t)o * out_stride + begin;
      const float* NAM_RESTRICT wrow = weight + ((size_t)k * C_out + o) * C_in;
      // (k=0, i=0) was assigned by the first-tap peel above; skip it here.
      const int i_start = (k == 0) ? 1 : 0;
      for (int i = i_start; i < C_in; i++)
      {
        const float w = wrow[i];
        const float* NAM_RESTRICT in_row = tap_base + (size_t)i * mStorageCols;
#if defined(_M_X64) || defined(__x86_64__)
        if (g_kan_avx2)
        {
          const __m256 vw = _mm256_set1_ps(w);
          int f = 0;
          for (; f + 8 <= num_frames; f += 8)
          {
            const __m256 o = _mm256_loadu_ps(out_row + f);
            const __m256 v = _mm256_loadu_ps(in_row + f);
            // FMA: fused multiply-add (one rounding) -- fewer uops than mul+add.
            _mm256_storeu_ps(out_row + f, _mm256_fmadd_ps(vw, v, o));
          }
          // Scalar tail uses the same fused op (vfmaddss) so body and tail agree
          // bitwise at any buffer size.
          for (; f < num_frames; f++)
          {
            const __m128 t = _mm_fmadd_ps(_mm_set1_ps(w), _mm_set1_ps(in_row[f]),
                                          _mm_load_ss(out_row + f));
            _mm_store_ss(out_row + f, t);
          }
        }
        else
#endif
        {
          for (int f = 0; f < num_frames; f++)
            out_row[f] += w * in_row[f];
        }
      }
    }
  }

  if (mDoBias)
    for (int o = 0; o < C_out; o++)
    {
      float* NAM_RESTRICT out_row = output + (size_t)o * out_stride + begin;
      const float b = mBias[o];
      for (int f = 0; f < num_frames; f++)
        out_row[f] += b;
    }
}

void nam::tcnkan::PlanarRingConv::AdvanceHistory(const int num_frames)
{
  mWritePos += (long)num_frames;
}

void nam::tcnkan::PlanarRingConv::Process(const float* input, const int in_stride, float* output,
                                          const int out_stride, const int num_frames)
{
  WriteInput(input, in_stride, num_frames);
  ProcessRange(output, out_stride, 0, num_frames);
  AdvanceHistory(num_frames);
}

void nam::tcnkan::PlanarRingConv::FillHistory(const float* sample, const int sample_stride)
{
  // Fill every ring column with the steady-state sample (mirrors RingBuffer::
  // FillWithSample) and reset the write pointer to max_lookback.
  float* NAM_RESTRICT storage = mStorage.data();
  for (int c = 0; c < mInChannels; c++)
  {
    const float v = sample[(size_t)c * sample_stride];
    float* NAM_RESTRICT row = storage + (size_t)c * mStorageCols;
    for (long j = 0; j < mStorageCols; j++)
      row[j] = v;
  }
  mWritePos = mMaxLookback;
}

// TCNKANBlock =================================================================

void nam::tcnkan::TCNKANBlock::set_weights(const int channels, const int kernel_size, const int dilation,
                                           const bool use_norm, const bool use_input_mixer, const int cond_channels,
                                           const SplineParams& spline_params, std::vector<float>::iterator& weights)
{
  mChannels = channels;

  // Causal dilated conv (weight + bias)
  conv.set_size(channels, channels, kernel_size, dilation, true);
  conv.set_weights(weights);

  // Optional input mixer (weight only; bias=False)
  if (use_input_mixer)
  {
    input_mixer.emplace(cond_channels, channels, false);
    input_mixer->set_weights(weights);
  }

  // BatchNorm (weight, bias, running_mean, running_var) — eps is fixed.
  mUseNorm = use_norm;
  if (use_norm)
  {
    std::vector<float> bn_weight(channels, 0.0f);
    std::vector<float> bn_bias(channels, 0.0f);
    std::vector<float> running_mean(channels, 0.0f);
    std::vector<float> running_var(channels, 0.0f);
    for (int c = 0; c < channels; c++)
      bn_weight[c] = *(weights++);
    for (int c = 0; c < channels; c++)
      bn_bias[c] = *(weights++);
    for (int c = 0; c < channels; c++)
      running_mean[c] = *(weights++);
    for (int c = 0; c < channels; c++)
      running_var[c] = *(weights++);
    mBnScale.assign(channels, 0.0f);
    mBnLoc.assign(channels, 0.0f);
    for (int c = 0; c < channels; c++)
    {
      mBnScale[c] = bn_weight[c] / std::sqrt(kBnEps + running_var[c]);
      mBnLoc[c] = bn_bias[c] - mBnScale[c] * running_mean[c];
    }
  }

  // KAN spline (base_weight + spline_weight)
  spline = KANSpline(channels, spline_params);
  spline.set_weights(weights);
  spline.build_table();

  // 1x1 proj (weight + bias)
  proj.emplace(channels, channels, true);
  proj->set_weights(weights);
}

void nam::tcnkan::TCNKANBlock::SetMaxBufferSize(const int maxBufferSize)
{
  conv.SetMaxBufferSize(maxBufferSize);
  if (proj.has_value())
    proj->SetMaxBufferSize(maxBufferSize);
  if (input_mixer.has_value())
    input_mixer->SetMaxBufferSize(maxBufferSize);
  mScratchStride = maxBufferSize;
  mScratch.assign((size_t)mChannels * (size_t)maxBufferSize, 0.0f);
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

void nam::tcnkan::TCNKANBlock::Process(float* stream, const int stream_stride, const float* cond,
                                       const int cond_stride, const int num_frames, float* post_acc,
                                       const int post_stride)
{
  // Dilated causal conv: stream -> scratch (planar; write + compute + advance).
  conv.Process(stream, stream_stride, mScratch.data(), mScratchStride, num_frames);

  // Optional right-aligned 1x1 mix of the conditioning signal.
  if (input_mixer.has_value())
  {
    input_mixer->Process(cond, cond_stride, 0, num_frames);
    const float* NAM_RESTRICT mout = input_mixer->GetOutput();
    const int mos = input_mixer->GetOutputStride();
    float* NAM_RESTRICT scr = mScratch.data();
    for (int c = 0; c < mChannels; c++)
    {
      float* NAM_RESTRICT srow = scr + (size_t)c * mScratchStride;
      const float* NAM_RESTRICT mrow = mout + (size_t)c * mos;
      for (int f = 0; f < num_frames; f++)
        srow[f] += mrow[f];
    }
  }

  // BatchNorm (frozen running stats: affine transform).
  if (mUseNorm)
  {
    float* NAM_RESTRICT scr = mScratch.data();
    for (int c = 0; c < mChannels; c++)
    {
      const float s = mBnScale[c];
      const float l = mBnLoc[c];
      float* NAM_RESTRICT row = scr + (size_t)c * mScratchStride;
      for (int f = 0; f < num_frames; f++)
        row[f] = row[f] * s + l;
    }
  }

  // Spline activation.
  spline.applyPlanar(mScratch.data(), mScratchStride, 0, num_frames);

  // Head accumulation: post-activation output feeds the accumulate head.
  if (post_acc != nullptr)
  {
    float* NAM_RESTRICT scr = mScratch.data();
    for (int c = 0; c < mChannels; c++)
    {
      float* NAM_RESTRICT arow = post_acc + (size_t)c * post_stride;
      const float* NAM_RESTRICT srow = scr + (size_t)c * mScratchStride;
      for (int f = 0; f < num_frames; f++)
        arow[f] += srow[f];
    }
  }

  // 1x1 projection, then right-aligned residual add (same frame alignment).
  proj->Process(mScratch.data(), mScratchStride, 0, num_frames);
  const float* NAM_RESTRICT pout = proj->GetOutput();
  const int pos = proj->GetOutputStride();
  for (int c = 0; c < mChannels; c++)
  {
    float* NAM_RESTRICT srow = stream + (size_t)c * stream_stride;
    const float* NAM_RESTRICT prow = pout + (size_t)c * pos;
    for (int f = 0; f < num_frames; f++)
      srow[f] += prow[f];
  }
}

void nam::tcnkan::TCNKANBlock::WriteHistory(float* stream, const int stream_stride, const int num_frames)
{
  conv.WriteInput(stream, stream_stride, num_frames);
}

void nam::tcnkan::TCNKANBlock::AdvanceHistory(const int num_frames)
{
  conv.AdvanceHistory(num_frames);
}

void nam::tcnkan::TCNKANBlock::ProcessChunk(float* stream, const int stream_stride, const float* cond,
                                            const int cond_stride, const int begin, const int num_frames,
                                            float* post_acc, const int post_stride)
{
  // Same math as Process, restricted to columns [begin, begin + num_frames).
  // Contract: WriteHistory must have written all frames first, so the conv
  // ring is read-only here; every write below targets disjoint columns, which
  // makes concurrent calls over disjoint ranges race-free.
  conv.ProcessRange(mScratch.data(), mScratchStride, begin, num_frames);

  if (input_mixer.has_value())
  {
    input_mixer->Process(cond, cond_stride, begin, num_frames);
    const float* NAM_RESTRICT mout = input_mixer->GetOutput();
    const int mos = input_mixer->GetOutputStride();
    float* NAM_RESTRICT scr = mScratch.data();
    for (int c = 0; c < mChannels; c++)
    {
      float* NAM_RESTRICT srow = scr + (size_t)c * mScratchStride + begin;
      const float* NAM_RESTRICT mrow = mout + (size_t)c * mos + begin;
      for (int f = 0; f < num_frames; f++)
        srow[f] += mrow[f];
    }
  }

  if (mUseNorm)
  {
    float* NAM_RESTRICT scr = mScratch.data();
    for (int c = 0; c < mChannels; c++)
    {
      const float s = mBnScale[c];
      const float l = mBnLoc[c];
      float* NAM_RESTRICT row = scr + (size_t)c * mScratchStride + begin;
      for (int f = 0; f < num_frames; f++)
        row[f] = row[f] * s + l;
    }
  }

  spline.applyPlanar(mScratch.data(), mScratchStride, begin, num_frames);

  if (post_acc != nullptr)
  {
    float* NAM_RESTRICT scr = mScratch.data();
    for (int c = 0; c < mChannels; c++)
    {
      float* NAM_RESTRICT arow = post_acc + (size_t)c * post_stride + begin;
      const float* NAM_RESTRICT srow = scr + (size_t)c * mScratchStride + begin;
      for (int f = 0; f < num_frames; f++)
        arow[f] += srow[f];
    }
  }

  proj->Process(mScratch.data(), mScratchStride, begin, num_frames);
  const float* NAM_RESTRICT pout = proj->GetOutput();
  const int pos = proj->GetOutputStride();
  for (int c = 0; c < mChannels; c++)
  {
    float* NAM_RESTRICT srow = stream + (size_t)c * stream_stride + begin;
    const float* NAM_RESTRICT prow = pout + (size_t)c * pos + begin;
    for (int f = 0; f < num_frames; f++)
      srow[f] += prow[f];
  }
}

void nam::tcnkan::TCNKANBlock::PrewarmStep(float* stream, const int stream_stride, const float* cond,
                                           const int cond_stride, float* post_acc, const int post_stride)
{
  // Fill the conv history with the current (steady-state) stream column.
  conv.FillHistory(stream, stream_stride);
  Process(stream, stream_stride, cond, cond_stride, 1, post_acc, post_stride);
}

// TCNKAN =====================================================================

nam::tcnkan::TCNKAN::TCNKAN(const int channels, const std::vector<int>& kernel_sizes, const std::vector<int>& dilations,
                            const SplineParams& spline_params, const double head_scale, const int head_kernel_size,
                            const bool use_norm, const bool input_mixer, const bool head_accumulate,
                            const bool input_conv_bias, std::vector<float>& weights, const double expected_sample_rate)
: Buffer(1, 1, /*receptive_field=*/1 + (head_kernel_size - 1), expected_sample_rate)
, mHeadScale(head_scale)
, mHeadKernelSize(head_kernel_size)
, mHeadAccumulate(head_accumulate)
, mChannels(channels)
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

  // Input conv (1 -> C, 1x1, planar). The iterator advances as weights are consumed.
  std::vector<float>::iterator it = weights.begin();
  mInputConv = PlanarPointwise(1, channels, input_conv_bias);
  mInputConv.set_weights(it);

  // Residual blocks (single iterator advancing through the weight vector).
  mBlocks.resize(kernel_sizes.size());
  for (size_t i = 0; i < kernel_sizes.size(); i++)
    mBlocks[i].set_weights(channels, kernel_sizes[i], dilations[i], use_norm, input_mixer, /*cond_channels=*/1,
                           spline_params, it);

  // Output conv (C -> 1, head_kernel_size taps, dilation 1, bias, planar).
  mOutputConv.set_size(channels, 1, head_kernel_size, 1, true);
  mOutputConv.set_weights(it);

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
  mStride = maxBufferSize;
  mStream.assign((size_t)mChannels * (size_t)maxBufferSize, 0.0f);
  mHeadAcc.assign((size_t)mChannels * (size_t)maxBufferSize, 0.0f);
  mHeadOut.assign((size_t)maxBufferSize, 0.0f);
}

void nam::tcnkan::TCNKAN::_run(const float* cond, const int cond_stride, const int num_frames, NAM_SAMPLE* output)
{
  // Input conv: 1 -> C (pointwise, planar). cond -> mInputConv output; mStream = that.
  mInputConv.Process(cond, cond_stride, 0, num_frames);
  const float* NAM_RESTRICT in_out = mInputConv.GetOutput();
  const int ios = mInputConv.GetOutputStride();
  float* NAM_RESTRICT stream = mStream.data();
  for (int c = 0; c < mChannels; c++)
  {
    float* NAM_RESTRICT srow = stream + (size_t)c * mStride;
    const float* NAM_RESTRICT irow = in_out + (size_t)c * ios;
    for (int f = 0; f < num_frames; f++)
      srow[f] = irow[f];
  }

  float* post_acc = nullptr;
  if (mHeadAccumulate)
  {
    float* NAM_RESTRICT acc = mHeadAcc.data();
    for (int c = 0; c < mChannels; c++)
    {
      float* NAM_RESTRICT arow = acc + (size_t)c * mStride;
      for (int f = 0; f < num_frames; f++)
        arow[f] = 0.0f;
    }
    post_acc = mHeadAcc.data();
  }

#if defined(_OPENMP)
  // Frame-parallel path: the blocks are sequential (residual dependency), but
  // within a block the frames are independent given the ring history. Split
  // each block into three phases so chunks race-free:
  //   1. WriteHistory: write the whole stream into the block conv ring.
  //   2. ProcessChunk: parallel over disjoint frame ranges; the ring is
  //      read-only here and every output write targets disjoint columns.
  //   3. AdvanceHistory: move the ring write pointer.
  if (TCNKANFrameOMPEnabled(num_frames) && !mBlocks.empty())
  {
    const int maxThreads = TCNKANFrameOMPThreads();
    const int wantedChunks = std::max(1, (num_frames + kTCNKANMinChunk - 1) / kTCNKANMinChunk);
    const int chunks = std::max(1, std::min(maxThreads, wantedChunks));
    if (chunks >= 2)
    {
      omp_set_dynamic(0);
      omp_set_num_threads(chunks);
      // Explicit frame-chunk parallelism; keep Eigen's own pool at 1 thread
      // to avoid nested oversubscription (same policy as a2_fast).
      Eigen::setNbThreads(1);

      const int chunk_len = (num_frames + chunks - 1) / chunks;
      for (auto& block : mBlocks)
      {
        block.WriteHistory(stream, mStride, num_frames);
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < chunks; c++)
        {
          const int begin = c * chunk_len;
          const int len = std::min(chunk_len, num_frames - begin);
          if (len > 0)
            block.ProcessChunk(stream, mStride, cond, cond_stride, begin, len, post_acc, mStride);
        }
        block.AdvanceHistory(num_frames);
      }

      const float* NAM_RESTRICT head_input = mHeadAccumulate ? mHeadAcc.data() : stream;
      mOutputConv.Process(head_input, mStride, mHeadOut.data(), mStride, num_frames);

      const float head_scale = (float)mHeadScale;
      for (int s = 0; s < num_frames; s++)
        output[s] = (NAM_SAMPLE)(head_scale * mHeadOut[s]);
      return;
    }
  }
#endif

  for (auto& block : mBlocks)
    block.Process(stream, mStride, cond, cond_stride, num_frames, post_acc, mStride);

  // Head: accumulate variant sums post-activations; otherwise the final
  // residual stream feeds the output conv.
  const float* NAM_RESTRICT head_input = mHeadAccumulate ? mHeadAcc.data() : stream;
  mOutputConv.Process(head_input, mStride, mHeadOut.data(), mStride, num_frames);

  const float head_scale = (float)mHeadScale;
  for (int s = 0; s < num_frames; s++)
    output[s] = (NAM_SAMPLE)(head_scale * mHeadOut[s]);
}

void nam::tcnkan::TCNKAN::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  _update_buffers_(input, num_frames);
  const long i_start = _input_buffer_offset;
  std::vector<float> cond((size_t)num_frames);
  for (int i = 0; i < num_frames; i++)
    cond[i] = _input_buffers[0][i_start + i];
  _run(cond.data(), num_frames, num_frames, output[0]);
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

  std::vector<float> cond((size_t)num_frames);
  for (int i = 0; i < num_frames; i++)
    cond[i] = _input_buffers[0][_input_buffer_offset + i];
  _run(cond.data(), num_frames, num_frames, output);

  nam::Buffer::_advance_input_buffer_(num_frames);
}

void nam::tcnkan::TCNKAN::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  if (GetMaxBufferSize() == 0)
    SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);

  // Steady-state prewarm: fill each conv's history with the current stream
  // column and advance one frame per block (mirrors ConvNet::prewarm).
  float cond[1];
  cond[0] = constantInput == nullptr ? 0.0f : (float)constantInput[0];

  // Input conv (planar): cond -> mInputConv output; mStream col 0 = that.
  mInputConv.Process(cond, 1, 0, 1);
  const float* NAM_RESTRICT in_out = mInputConv.GetOutput();
  const int ios = mInputConv.GetOutputStride();
  float* NAM_RESTRICT stream = mStream.data();
  for (int c = 0; c < mChannels; c++)
    stream[(size_t)c * mStride] = in_out[(size_t)c * ios];

  float* post_acc = nullptr;
  if (mHeadAccumulate)
  {
    for (int c = 0; c < mChannels; c++)
      mHeadAcc[(size_t)c * mStride] = 0.0f;
    post_acc = mHeadAcc.data();
  }

  for (auto& block : mBlocks)
    block.PrewarmStep(stream, mStride, cond, 1, post_acc, mStride);

  // Fill the output conv history with the head input's steady-state column
  // (the accumulator in head_accumulate mode, else the residual stream).
  const float* NAM_RESTRICT head_input = mHeadAccumulate ? mHeadAcc.data() : stream;
  mOutputConv.FillHistory(head_input, mStride);
  mOutputConv.Process(head_input, mStride, mHeadOut.data(), mStride, 1);

  if (constantOutput != nullptr)
    constantOutput[0] = (NAM_SAMPLE)((float)mHeadScale * mHeadOut[0]);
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