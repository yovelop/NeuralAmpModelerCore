// Time-lane tiling and explicit accumulator unrolling adapted from TONE3000
// nam-a2-engine (MIT), revision 69e58b70d9c1bbc76befe88be1ecf23bf3603db3.
// See THIRD_PARTY/TONE3000-nam-a2-engine-LICENSE.txt.
// Intentionally included once per vector ISA.
#define A2P_EACH(count, STATEMENT)                                                                                  \
    do {                                                                                                           \
        A2P_EACH_4(count, STATEMENT, 0)                                                                             \
        A2P_EACH_4(count, STATEMENT, 4)                                                                             \
        A2P_EACH_4(count, STATEMENT, 8)                                                                             \
        A2P_EACH_4(count, STATEMENT, 12)                                                                            \
    } while (0)
#define A2P_EACH_4(count, STATEMENT, n)                                                                             \
    if ((n) < (count)) {                                                                                           \
        STATEMENT((n));                                                                                            \
    }                                                                                                              \
    if ((n) + 1 < (count)) {                                                                                       \
        STATEMENT((n) + 1);                                                                                        \
    }                                                                                                              \
    if ((n) + 2 < (count)) {                                                                                       \
        STATEMENT((n) + 2);                                                                                        \
    }                                                                                                              \
    if ((n) + 3 < (count)) {                                                                                       \
        STATEMENT((n) + 3);                                                                                        \
    }


template<int C, int NV, bool Ramp>
A2P_ENTRY void A2P_NAME(tile)(const LayerView& v, int f) noexcept {
  A2P_VEC a[16], d[16];
#define SEED(n) a[n]=A2P_SPLAT(v.bias[(n)/NV])
  A2P_EACH(C*NV, SEED);
#undef SEED
  if constexpr(Ramp) {
#define SEED(n) d[n]=A2P_SPLAT(v.biasDelta[(n)/NV])
    A2P_EACH(C*NV, SEED);
#undef SEED
  }
#ifdef A2P_ARM_CONV
  if constexpr(C==8) {
    A2P_ARM_CONV<NV>(v,f,v.weights,v.bias,a);
    if constexpr(Ramp) {
      if(v.convRamps) A2P_ARM_CONV<NV>(v,f,v.weightsDelta,v.biasDelta,d);
    }
  } else
#endif
  for(int k=0;k<v.taps;++k) for(int j=0;j<C;++j) {
    const float* past=v.history+static_cast<size_t>(j)*v.stride+v.offsets[k]+f;
    const float* w=v.weights+(k*C+j)*C;
    A2P_VEC s[16], wi[16];
#define LOAD(n) s[n]=A2P_LOAD(past+(n)*A2P_WIDTH)
#define WEIGHT(n) wi[n]=A2P_SPLAT(w[n])
#define STEP(n) a[n]=A2P_MADD(a[n],s[(n)%NV],wi[(n)/NV])
    A2P_EACH(NV, LOAD); A2P_EACH(C, WEIGHT); A2P_EACH(C*NV, STEP);
#undef LOAD
#undef WEIGHT
#undef STEP
    if constexpr(Ramp) {
      if(v.convRamps) {
        const float* dw=v.weightsDelta+(k*C+j)*C;
#define STEP(n) d[n]=A2P_MADD(d[n],s[(n)%NV],A2P_SPLAT(dw[(n)/NV]))
        A2P_EACH(C*NV, STEP);
#undef STEP
      }
    }
  }
  A2P_VEC x[16], alpha[16];
#define LOAD(n) x[n]=A2P_LOAD(v.condition+f+(n)*A2P_WIDTH)
  A2P_EACH(NV, LOAD);
#undef LOAD
  if constexpr(Ramp) {
#define LOAD(n) alpha[n]=A2P_LOAD(v.alpha+f+(n)*A2P_WIDTH)
    A2P_EACH(NV, LOAD);
#undef LOAD
#define STEP(n) d[n]=A2P_MADD(d[n],x[(n)%NV],A2P_SPLAT(v.mixinDelta[(n)/NV]))
    A2P_EACH(C*NV, STEP);
#undef STEP
  }
#define STEP(n) a[n]=A2P_MADD(a[n],x[(n)%NV],A2P_SPLAT(v.mixin[(n)/NV]))
  A2P_EACH(C*NV, STEP);
#undef STEP
  if constexpr(Ramp) {
#define STEP(n) a[n]=A2P_MADD(a[n],alpha[(n)%NV],d[n])
    A2P_EACH(C*NV, STEP);
#undef STEP
  }
  const A2P_VEC slope=A2P_SPLAT(.01f);
#define ACT(n) a[n]=A2P_MAX(a[n],A2P_MUL(a[n],slope))
#define HEAD(n) {float* p=v.head+static_cast<size_t>((n)/NV)*v.headStride+f+((n)%NV)*A2P_WIDTH; A2P_STORE(p,v.first?a[n]:A2P_ADD(A2P_LOAD(p),a[n]));}
  A2P_EACH(C*NV, ACT); A2P_EACH(C*NV, HEAD);
#undef ACT
#undef HEAD
  if(v.last) return;
  for(int o=0;o<C;++o) {
    A2P_VEC r[16], rd[16];
    const float* own=v.history+static_cast<size_t>(o)*v.stride+v.offsets[v.taps-1]+f;
    float* next=v.next+static_cast<size_t>(o)*v.nextStride+f;
#define SEED(n) r[n]=A2P_SPLAT(v.residualBias[o])
#define STEP(n) r[(n)%NV]=A2P_MADD(r[(n)%NV],a[n],A2P_SPLAT(v.residual[((n)/NV)*C+o]))
    A2P_EACH(NV, SEED); A2P_EACH(C*NV, STEP);
#undef SEED
#undef STEP
    if constexpr(Ramp) {
#define SEED(n) rd[n]=A2P_SPLAT(v.residualBiasDelta[o])
      A2P_EACH(NV, SEED);
#undef SEED
      if(v.residualRamps) {
#define STEP(n) rd[(n)%NV]=A2P_MADD(rd[(n)%NV],a[n],A2P_SPLAT(v.residualDelta[((n)/NV)*C+o]))
        A2P_EACH(C*NV, STEP);
#undef STEP
      }
#define STEP(n) r[n]=A2P_MADD(r[n],alpha[n],rd[n])
      A2P_EACH(NV, STEP);
#undef STEP
    }
#define STORE(n) A2P_STORE(next+(n)*A2P_WIDTH,A2P_ADD(A2P_LOAD(own+(n)*A2P_WIDTH),r[n]))
    A2P_EACH(NV, STORE);
#undef STORE
  }
}
template<int C,bool Ramp>
A2P_ENTRY void A2P_NAME(layer_impl)(const LayerView& v,int n,bool parallel) noexcept {
#ifdef A2P_RAMP_LITE_TILE
  constexpr int NV=Ramp?(C==3?A2P_RAMP_LITE_TILE:A2P_RAMP_FULL_TILE):(C==3?A2P_LITE_TILE:A2P_FULL_TILE);
#else
  constexpr int NV=Ramp?1:(C==3?A2P_LITE_TILE:A2P_FULL_TILE);
#endif
  const int count=n/(NV*A2P_WIDTH);
#if defined(_OPENMP)
  if(parallel && count>1) {
#pragma omp parallel for schedule(static)
    for(int i=0;i<count;++i) A2P_NAME(tile)<C,NV,Ramp>(v,i*NV*A2P_WIDTH);
  } else
#endif
  {
    (void)parallel;
    for(int i=0;i<count;++i) A2P_NAME(tile)<C,NV,Ramp>(v,i*NV*A2P_WIDTH);
  }
  for(int f=count*NV*A2P_WIDTH;f<n;f+=A2P_WIDTH) A2P_NAME(tile)<C,1,Ramp>(v,f);
}
template<int C>
A2P_ENTRY void A2P_NAME(layer)(const LayerView& v,int n,bool parallel) noexcept {
  if(v.alpha) A2P_NAME(layer_impl)<C,true>(v,n,false);
  else A2P_NAME(layer_impl)<C,false>(v,n,parallel);
}
template<int C,bool Ramp>
A2P_ENTRY void A2P_NAME(head_impl)(const HeadView<C>& v,int n) noexcept {
  for(int f=0;f<n;f+=A2P_WIDTH) {
    A2P_VEC y=A2P_SPLAT(v.bias), d=A2P_SPLAT(v.biasDelta);
    for(int k=0;k<16;++k) for(int j=0;j<C;++j) {
      auto x=A2P_LOAD(v.history+static_cast<size_t>(j)*v.stride+v.offsets[k]+f);
      y=A2P_MADD(y,x,A2P_SPLAT(v.weights[k][j]));
      if constexpr(Ramp) d=A2P_MADD(d,x,A2P_SPLAT(v.weightsDelta[k][j]));
    }
    auto scale=A2P_SPLAT(v.scale);
    if constexpr(Ramp) {
      auto a=A2P_LOAD(v.alpha+f);
      y=A2P_MADD(y,a,d);
      scale=A2P_MADD(scale,a,A2P_SPLAT(v.scaleDelta));
    }
    A2P_STORE(v.output+f,A2P_MUL(y,scale));
  }
}
template<int C>
A2P_ENTRY void A2P_NAME(head)(const HeadView<C>& v,int n) noexcept {
  if(v.alpha) A2P_NAME(head_impl)<C,true>(v,n);
  else A2P_NAME(head_impl)<C,false>(v,n);
}
#undef A2P_EACH
#undef A2P_EACH_4
#undef A2P_NAME
#undef A2P_INLINE
#undef A2P_ENTRY
#undef A2P_VEC
#undef A2P_WIDTH
#undef A2P_LOAD
#undef A2P_STORE
#undef A2P_SPLAT
#undef A2P_ADD
#undef A2P_MUL
#undef A2P_MAX
#undef A2P_MADD
#undef A2P_LITE_TILE
#undef A2P_FULL_TILE

#undef A2P_ARM_CONV
#undef A2P_RAMP_LITE_TILE
#undef A2P_RAMP_FULL_TILE
