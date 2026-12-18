# Mutable A2 audio backend for PNAM

With `NAM_ENABLE_A2_FAST`, the HyperWaveNet parser checks the same strict A2
signature used for static WaveNet models. A matching branch is composed with the
specialized 3-channel Lite or 8-channel Full audio backend, rather than inheriting
the generic WaveNet implementation. Other architectures retain the generic path.

`a2_fast::MutableWeights::SetWeights(std::span<const float>)` checks the exact
weight count before updating preallocated storage. It preserves convolution
history, buffer positions, and sample-rate state. The hypernetwork is evaluated
only after the committed controls change, then its conditioned weights are
installed without reconstructing the audio network. No extra processing latency,
normalization, control smoothing, or metadata transformation is introduced.

Full uses fixed-shape Eigen kernels for larger blocks. On x64, blocks of at most
32 frames use an SSE2 four-frame kernel adapted from NeuralAudio's multi-frame
weight-reuse approach; it does not require AVX2 or FMA. The generic frame-tiled
implementation can be selected with `NAM_A2_FRAME_TILE=4` or `8`, and
`NAM_A2_FRAME_TILE=0` keeps the Eigen kernel for all Full blocks. Non-x64 builds
default to Eigen until target-specific benchmarks justify another choice. Lite
uses the existing unrolled 3 × 3 kernel. See the retained MIT notice in
`THIRD_PARTY/NeuralAudio-LICENSE.txt`.

`wavenet/hyper_a2.h` exposes the shared validated Full/Lite branch selector for
the nested HyperA2 1.0.0 PNAM schema. It validates both branches, exact A2
topologies, common controls and complete non-overlapping weight ownership before
returning a child HyperWaveNet document. All parent metadata is preserved.

As with other parametric DSP models, serialize SetParams, process, Reset and
destruction externally. Prepare the maximum buffer size outside the audio thread.
The caller must not change quality by loading a new network in the callback.
