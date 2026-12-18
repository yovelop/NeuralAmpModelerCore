# Experimental planar A2 backend

The draft uses planar histories with power-of-two indexing and mirrored tails.
Time-lane tiling and explicit register unrolling are adapted from
[TONE3000 nam-a2-engine](https://github.com/tone-3000/nam-a2-engine)
at 69e58b70d9c1bbc76befe88be1ecf23bf3603db3 (MIT).

- AVX2+FMA, AVX, SSE2, AArch64 NEON and portable scalar dispatch.
- Direct residual writes, vectorized head, padded vector tails.
- Mutable weights, per-sample alpha ramp, zero matrix-delta skip.
- Existing time scaling, strided processing and phase clones; optional
  Full-model frame OpenMP.
- Constant-input prewarm calculates the steady state without running the
  full receptive field.

Set NAM_DISABLE_A2_PLANAR=1 before model construction to use the previous
interleaved engine. NAM_DISABLE_A2_TURBO=1 disables both SIMD experiments.
NAM_A2_PLANAR_ISA=scalar, sse2 or avx allows safe lower-ISA diagnostics.

## ARM schedules

- Cortex-A72 (Pi 4): dedicated lane-FMA convolution with one four-frame
  vector for Full, two for Lite; Lite ramps also use two vectors.
- Cortex-A76 (Pi 5): Full uses a two-vector, eight-frame assembly tap loop
  with alternating load banks; a one-vector loop handles short tails.
  The delta convolution uses the same kernel when convolution weights change.
  Lite uses generic NEON, which upstream measurements favor.
- Generic AArch64: unchanged NEON. On compilers without GNU AArch64 inline
  assembly, the A76 schedule uses lane-FMA intrinsics.
- Automatic selection uses homogeneous ARM implementer/part IDs from Linux
  /proc/cpuinfo at construction; unknown or mixed CPUs stay on generic NEON.
  Apple Silicon and Windows ARM64 retain generic NEON by default.

For A/B tests set NAM_A2_PLANAR_ISA=neon, a72 or a76 before model creation.
These overrides use only baseline ARMv8-A NEON instructions. Time scaling,
mirrored histories and per-sample alpha semantics are unchanged.
The A72 schedule is a tuning candidate, not an empirically established optimum.
No speedup is claimed until same-model benchmarks on actual boards have passed.

### Incremental ring mirror
Only the modified primary prefix is mirrored; wrapped real samples are copied back from the mirror. Blocks outside the mirrored prefix require no history copies. The per-model construction scope permits a diagnostic loader to select a backend without changing the environment or an already-running DSP.
