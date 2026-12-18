#pragma once

// A2 layer kernels: tile across frames for Full, across time for Lite.
// Inspired by Mihir Shrivastava's nam-runtime-x86-turbo (MIT):
// https://github.com/MihirShrivastav/nam-runtime-x86-turbo
// This implementation uses the existing NAM Core ring and packed weights;
// no additional persistent buffers, weight caches or audio-thread allocations.
#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define NAM_A2_TURBO_TARGET __declspec(noinline)
#else
#define NAM_A2_TURBO_TARGET __attribute__((target("avx2,fma"), noinline))
#endif
#define NAM_A2_TURBO_X86 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NAM_A2_TURBO_NEON 1
#endif

namespace nam::wavenet::a2_simd {
struct LayerView {
  const float* const* history; // one contiguous window per tap, input channels interleaved
  const float* weights;       // [tap][input][output]
  const float* bias;
  const float* mixin;
  const float* residual;
  const float* residualBias;
  const float* condition;
  float* state;
  float* head;
  int taps;
  int frames;
};

inline bool DetectAVX2() noexcept {
#if defined(NAM_A2_TURBO_X86)
#if defined(_MSC_VER)
  int r[4]{};
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 1, 0);
  const unsigned ecx = static_cast<unsigned>(r[2]);
  if ((ecx & ((1u<<12)|(1u<<27)|(1u<<28))) != ((1u<<12)|(1u<<27)|(1u<<28))) return false;
  if ((_xgetbv(0) & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (static_cast<unsigned>(r[1]) & (1u<<5)) != 0;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
  return false;
#endif
}

// Evaluate at module initialization, not on the audio thread.
// Escape hatch for parity/benchmarking and conservative deployments.
inline const bool enabled = [] {
  const char* off = std::getenv("NAM_DISABLE_A2_TURBO");
  return !(off && std::strcmp(off, "1") == 0);
}();
inline const bool avx2 = enabled && DetectAVX2();

#if defined(NAM_A2_TURBO_X86)
template<int T>
NAM_A2_TURBO_TARGET inline void FullTile(const LayerView& v, int f) noexcept {
  __m256 accum[T];
  const __m256 bias = _mm256_loadu_ps(v.bias), mix = _mm256_loadu_ps(v.mixin);
  for (int u=0; u<T; ++u)
    accum[u] = _mm256_fmadd_ps(mix, _mm256_set1_ps(v.condition[f+u]), bias);
  for (int k=0; k<v.taps; ++k) {
    const float* w = v.weights + k*64;
    const float* h = v.history[k] + f*8;
    __m256 part[T];
    const __m256 w0 = _mm256_loadu_ps(w);
    for (int u=0; u<T; ++u) part[u] = _mm256_mul_ps(w0, _mm256_set1_ps(h[u*8]));
    for (int c=1; c<8; ++c) {
      const __m256 wc = _mm256_loadu_ps(w+c*8);
      for (int u=0; u<T; ++u) part[u] = _mm256_fmadd_ps(wc,_mm256_set1_ps(h[u*8+c]),part[u]);
    }
    for (int u=0; u<T; ++u) accum[u] = _mm256_add_ps(accum[u],part[u]);
  }
  const __m256 zero = _mm256_setzero_ps(), slope = _mm256_set1_ps(.01f);
  for (int u=0; u<T; ++u) {
    const __m256 z = accum[u];
    const __m256 a = _mm256_blendv_ps(z,_mm256_mul_ps(z,slope),_mm256_cmp_ps(z,zero,_CMP_LT_OQ));
    float* h = v.head+(f+u)*8;
    _mm256_storeu_ps(h,_mm256_add_ps(_mm256_loadu_ps(h),a));
    alignas(32) float activation[8];
    _mm256_store_ps(activation,a);
    __m256 res = _mm256_loadu_ps(v.residualBias);
    for (int c=0; c<8; ++c)
      res = _mm256_fmadd_ps(_mm256_loadu_ps(v.residual+c*8),_mm256_set1_ps(activation[c]),res);
    float* s = v.state+(f+u)*8;
    _mm256_storeu_ps(s,_mm256_add_ps(_mm256_loadu_ps(s),res));
  }
}
NAM_A2_TURBO_TARGET inline void FullAVX(const LayerView& v) noexcept {
  int f=0;
  for (; f+6<=v.frames; f+=6) FullTile<6>(v,f);
  for (; f<v.frames; ++f) FullTile<1>(v,f);
}

NAM_A2_TURBO_TARGET inline void LiteAVX(const LayerView& v) noexcept {
  const __m256i index = _mm256_setr_epi32(0,3,6,9,12,15,18,21);
  const __m256 zero = _mm256_setzero_ps(), slope = _mm256_set1_ps(.01f);
  for (int f=0; f<v.frames; f+=8) {
    const int n=std::min(8,v.frames-f);
    alignas(32) float tail[8]{};
    const float* cond=v.condition+f;
    if (n<8) { std::memcpy(tail,cond,n*sizeof(float)); cond=tail; }
    const __m256 x=_mm256_loadu_ps(cond);
    __m256 a[3];
    for (int o=0;o<3;++o)
      a[o]=_mm256_fmadd_ps(_mm256_set1_ps(v.mixin[o]),x,_mm256_set1_ps(v.bias[o]));
    for (int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*3;
      const float* w=v.weights+k*9;
      for (int c=0;c<3;++c) {
        __m256 q;
        if (n==8) q=_mm256_i32gather_ps(h+c,index,4);
        else {
          alignas(32) float p[8]{};
          for (int u=0;u<n;++u) p[u]=h[u*3+c];
          q=_mm256_load_ps(p);
        }
        for (int o=0;o<3;++o)
          a[o]=_mm256_fmadd_ps(_mm256_set1_ps(w[c*3+o]),q,a[o]);
      }
    }
    alignas(32) float act[3][8], res[3][8];
    for (int o=0;o<3;++o) {
      a[o]=_mm256_blendv_ps(a[o],_mm256_mul_ps(a[o],slope),_mm256_cmp_ps(a[o],zero,_CMP_LT_OQ));
      _mm256_store_ps(act[o],a[o]);
    }
    for (int o=0;o<3;++o) {
      __m256 r=_mm256_set1_ps(v.residualBias[o]);
      for (int c=0;c<3;++c)
        r=_mm256_fmadd_ps(_mm256_set1_ps(v.residual[c*3+o]),a[c],r);
      _mm256_store_ps(res[o],r);
    }
    for (int u=0;u<n;++u) for (int o=0;o<3;++o) {
      const int i=(f+u)*3+o;
      v.head[i]+=act[o][u];
      v.state[i]+=res[o][u];
    }
  }
}
#endif

#if defined(NAM_A2_TURBO_NEON)
template<int T>
inline void FullNeonTile(const LayerView& v,int f) noexcept {
  float32x4_t a[T][2];
  for (int u=0;u<T;++u) for (int p=0;p<2;++p)
    a[u][p]=vfmaq_n_f32(vld1q_f32(v.bias+4*p),vld1q_f32(v.mixin+4*p),v.condition[f+u]);
  for (int k=0;k<v.taps;++k) {
    const float* w=v.weights+k*64;
    const float* h=v.history[k]+f*8;
    float32x4_t part[T][2];
    for(int u=0;u<T;++u) for(int p=0;p<2;++p)
      part[u][p]=vmulq_n_f32(vld1q_f32(w+p*4),h[u*8]);
    for(int c=1;c<8;++c) for(int p=0;p<2;++p) {
      const auto wc=vld1q_f32(w+c*8+p*4);
      for(int u=0;u<T;++u) part[u][p]=vfmaq_n_f32(part[u][p],wc,h[u*8+c]);
    }
    for(int u=0;u<T;++u) for(int p=0;p<2;++p) a[u][p]=vaddq_f32(a[u][p],part[u][p]);
  }
  for(int u=0;u<T;++u) {
    float activation[8];
    for(int p=0;p<2;++p) {
      const auto z=a[u][p];
      const auto act=vbslq_f32(vcltq_f32(z,vdupq_n_f32(0)),vmulq_n_f32(z,.01f),z);
      vst1q_f32(activation+p*4,act);
      float* h=v.head+(f+u)*8+p*4;
      vst1q_f32(h,vaddq_f32(vld1q_f32(h),act));
    }
    for(int p=0;p<2;++p) {
      auto r=vld1q_f32(v.residualBias+p*4);
      for(int c=0;c<8;++c) r=vfmaq_n_f32(r,vld1q_f32(v.residual+c*8+p*4),activation[c]);
      float* s=v.state+(f+u)*8+p*4;
      vst1q_f32(s,vaddq_f32(vld1q_f32(s),r));
    }
  }
}
inline void FullNeon(const LayerView& v) noexcept {
  int f=0;
  for(;f+4<=v.frames;f+=4) FullNeonTile<4>(v,f);
  for(;f<v.frames;++f) FullNeonTile<1>(v,f);
}
inline void LiteNeon(const LayerView& v) noexcept {
  for(int f=0;f<v.frames;f+=4) {
    const int n=std::min(4,v.frames-f);
    float pad[4]{};
    const float* cond=v.condition+f;
    if(n<4) {std::memcpy(pad,cond,n*sizeof(float));cond=pad;}
    const auto x=vld1q_f32(cond);
    float32x4_t a[3];
    for(int o=0;o<3;++o) a[o]=vfmaq_n_f32(vdupq_n_f32(v.bias[o]),x,v.mixin[o]);
    for(int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*3;
      float tail[12]{};
      if(n<4) {std::memcpy(tail,h,n*3*sizeof(float));h=tail;}
      const auto q=vld3q_f32(h);
      const float* w=v.weights+k*9;
      for(int c=0;c<3;++c) for(int o=0;o<3;++o) a[o]=vfmaq_n_f32(a[o],q.val[c],w[c*3+o]);
    }
    float32x4x3_t act{},res{};
    for(int o=0;o<3;++o)
      act.val[o]=vbslq_f32(vcltq_f32(a[o],vdupq_n_f32(0)),vmulq_n_f32(a[o],.01f),a[o]);
    for(int o=0;o<3;++o) {
      auto r=vdupq_n_f32(v.residualBias[o]);
      for(int c=0;c<3;++c) r=vfmaq_n_f32(r,act.val[c],v.residual[c*3+o]);
      res.val[o]=r;
    }
    if(n==4) {
      auto h=vld3q_f32(v.head+f*3),s=vld3q_f32(v.state+f*3);
      for(int o=0;o<3;++o) {h.val[o]=vaddq_f32(h.val[o],act.val[o]);s.val[o]=vaddq_f32(s.val[o],res.val[o]);}
      vst3q_f32(v.head+f*3,h);vst3q_f32(v.state+f*3,s);
    } else {
      float h[12],s[12];vst3q_f32(h,act);vst3q_f32(s,res);
      for(int i=0;i<n*3;++i) {v.head[f*3+i]+=h[i];v.state[f*3+i]+=s[i];}
    }
  }
}
#endif

template<int Channels>
inline bool Process(const LayerView& v) noexcept {
#if defined(NAM_A2_TURBO_X86)
  if (avx2) {
    if constexpr(Channels==8) {FullAVX(v);return true;}
    if constexpr(Channels==3) {LiteAVX(v);return true;}
  }
#elif defined(NAM_A2_TURBO_NEON)
  if (enabled) {
    if constexpr(Channels==8) {FullNeon(v);return true;}
    if constexpr(Channels==3) {LiteNeon(v);return true;}
  }
#endif
  return false;
}

// Ramped coefficient products. Only used while the owning parametric engine
// has a live sample-accurate transition. No second network/history is created.
struct RampView {
  LayerView base;
  const float* alpha;
  const float* weightsDelta;
  const float* biasDelta;
  const float* mixinDelta;
  const float* residualDelta;
  const float* residualBiasDelta;
  bool convRamps, residualRamps;
};

#if defined(NAM_A2_TURBO_X86)
NAM_A2_TURBO_TARGET inline void RampFullAVX(const RampView& r) noexcept {
  const auto& v=r.base;
  const auto zero=_mm256_setzero_ps(), slope=_mm256_set1_ps(.01f);
  for(int f=0;f<v.frames;++f) {
    auto x=_mm256_set1_ps(v.condition[f]), alpha=_mm256_set1_ps(r.alpha[f]);
    auto z=_mm256_fmadd_ps(_mm256_loadu_ps(v.mixin),x,_mm256_loadu_ps(v.bias));
    auto d=_mm256_fmadd_ps(_mm256_loadu_ps(r.mixinDelta),x,_mm256_loadu_ps(r.biasDelta));
    for(int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*8;
      const float* w=v.weights+k*64;
      const float* dw=r.weightsDelta+k*64;
      auto p=_mm256_mul_ps(_mm256_loadu_ps(w),_mm256_set1_ps(h[0]));
      auto pd=zero;
      if(r.convRamps) pd=_mm256_mul_ps(_mm256_loadu_ps(dw),_mm256_set1_ps(h[0]));
      for(int c=1;c<8;++c) {
        const auto q=_mm256_set1_ps(h[c]);
        p=_mm256_fmadd_ps(_mm256_loadu_ps(w+c*8),q,p);
        if(r.convRamps) pd=_mm256_fmadd_ps(_mm256_loadu_ps(dw+c*8),q,pd);
      }
      z=_mm256_add_ps(z,p);
      if(r.convRamps) d=_mm256_add_ps(d,pd);
    }
    z=_mm256_fmadd_ps(alpha,d,z);
    const auto a=_mm256_blendv_ps(z,_mm256_mul_ps(z,slope),_mm256_cmp_ps(z,zero,_CMP_LT_OQ));
    float* head=v.head+f*8;
    _mm256_storeu_ps(head,_mm256_add_ps(_mm256_loadu_ps(head),a));
    alignas(32) float act[8];_mm256_store_ps(act,a);
    auto b=_mm256_loadu_ps(v.residualBias), bd=_mm256_loadu_ps(r.residualBiasDelta);
    for(int c=0;c<8;++c) {
      auto q=_mm256_set1_ps(act[c]);
      b=_mm256_fmadd_ps(_mm256_loadu_ps(v.residual+c*8),q,b);
      if(r.residualRamps) bd=_mm256_fmadd_ps(_mm256_loadu_ps(r.residualDelta+c*8),q,bd);
    }
    float* s=v.state+f*8;
    _mm256_storeu_ps(s,_mm256_add_ps(_mm256_loadu_ps(s),_mm256_fmadd_ps(alpha,bd,b)));
  }
}

NAM_A2_TURBO_TARGET inline void RampLiteAVX(const RampView& r) noexcept {
  const auto& v=r.base;
  const auto zero=_mm256_setzero_ps(),slope=_mm256_set1_ps(.01f);
  const auto index=_mm256_setr_epi32(0,3,6,9,12,15,18,21);
  for(int f=0;f<v.frames;f+=8) {
    const int n=std::min(8,v.frames-f);
    alignas(32) float condPad[8]{},alphaPad[8]{};
    const float* cond=v.condition+f;const float* alpha=r.alpha+f;
    if(n<8) {
      std::memcpy(condPad,cond,n*sizeof(float));cond=condPad;
      std::memcpy(alphaPad,alpha,n*sizeof(float));alpha=alphaPad;
    }
    const auto x=_mm256_loadu_ps(cond), t=_mm256_loadu_ps(alpha);
    __m256 z[3],d[3];
    for(int o=0;o<3;++o) {
      z[o]=_mm256_fmadd_ps(_mm256_set1_ps(v.mixin[o]),x,_mm256_set1_ps(v.bias[o]));
      d[o]=_mm256_fmadd_ps(_mm256_set1_ps(r.mixinDelta[o]),x,_mm256_set1_ps(r.biasDelta[o]));
    }
    for(int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*3;
      for(int c=0;c<3;++c) {
        __m256 q;
        if(n==8) q=_mm256_i32gather_ps(h+c,index,4);
        else {alignas(32) float pad[8]{};for(int u=0;u<n;++u)pad[u]=h[u*3+c];q=_mm256_load_ps(pad);}
        for(int o=0;o<3;++o) {
          const int i=k*9+c*3+o;
          z[o]=_mm256_fmadd_ps(_mm256_set1_ps(v.weights[i]),q,z[o]);
          if(r.convRamps) d[o]=_mm256_fmadd_ps(_mm256_set1_ps(r.weightsDelta[i]),q,d[o]);
        }
      }
    }
    alignas(32) float act[3][8],res[3][8];
    for(int o=0;o<3;++o) {
      z[o]=_mm256_fmadd_ps(t,d[o],z[o]);
      z[o]=_mm256_blendv_ps(z[o],_mm256_mul_ps(z[o],slope),_mm256_cmp_ps(z[o],zero,_CMP_LT_OQ));
      _mm256_store_ps(act[o],z[o]);
    }
    for(int o=0;o<3;++o) {
      auto b=_mm256_set1_ps(v.residualBias[o]),bd=_mm256_set1_ps(r.residualBiasDelta[o]);
      for(int c=0;c<3;++c) {
        b=_mm256_fmadd_ps(_mm256_set1_ps(v.residual[c*3+o]),z[c],b);
        if(r.residualRamps)bd=_mm256_fmadd_ps(_mm256_set1_ps(r.residualDelta[c*3+o]),z[c],bd);
      }
      _mm256_store_ps(res[o],_mm256_fmadd_ps(t,bd,b));
    }
    for(int u=0;u<n;++u)for(int o=0;o<3;++o) {
      const int i=(f+u)*3+o;v.head[i]+=act[o][u];v.state[i]+=res[o][u];
    }
  }
}
#endif

#if defined(NAM_A2_TURBO_NEON)
inline void RampFullNeon(const RampView& r) noexcept {
  const auto& v=r.base;
  for(int f=0;f<v.frames;++f) {
    const float x=v.condition[f],t=r.alpha[f];
    float act[8];
    for(int p=0;p<2;++p) {
      auto z=vfmaq_n_f32(vld1q_f32(v.bias+p*4),vld1q_f32(v.mixin+p*4),x);
      auto d=vfmaq_n_f32(vld1q_f32(r.biasDelta+p*4),vld1q_f32(r.mixinDelta+p*4),x);
      for(int k=0;k<v.taps;++k) {
        const float* h=v.history[k]+f*8;
        const float* w=v.weights+k*64+p*4;const float* dw=r.weightsDelta+k*64+p*4;
        auto q=vmulq_n_f32(vld1q_f32(w),h[0]),qd=vdupq_n_f32(0);
        if(r.convRamps)qd=vmulq_n_f32(vld1q_f32(dw),h[0]);
        for(int c=1;c<8;++c) {
          q=vfmaq_n_f32(q,vld1q_f32(w+c*8),h[c]);
          if(r.convRamps)qd=vfmaq_n_f32(qd,vld1q_f32(dw+c*8),h[c]);
        }
        z=vaddq_f32(z,q);
        if(r.convRamps)d=vaddq_f32(d,qd);
      }
      z=vfmaq_n_f32(z,d,t);
      auto a=vbslq_f32(vcltq_f32(z,vdupq_n_f32(0)),vmulq_n_f32(z,.01f),z);
      vst1q_f32(act+p*4,a);
      float* head=v.head+f*8+p*4;
      vst1q_f32(head,vaddq_f32(vld1q_f32(head),a));
    }
    for(int p=0;p<2;++p) {
      auto b=vld1q_f32(v.residualBias+p*4),bd=vld1q_f32(r.residualBiasDelta+p*4);
      for(int c=0;c<8;++c) {
        b=vfmaq_n_f32(b,vld1q_f32(v.residual+c*8+p*4),act[c]);
        if(r.residualRamps)bd=vfmaq_n_f32(bd,vld1q_f32(r.residualDelta+c*8+p*4),act[c]);
      }
      float* s=v.state+f*8+p*4;
      vst1q_f32(s,vaddq_f32(vld1q_f32(s),vfmaq_n_f32(b,bd,t)));
    }
  }
}

inline void RampLiteNeon(const RampView& r) noexcept {
  const auto& v=r.base;
  for(int f=0;f<v.frames;f+=4) {
    const int n=std::min(4,v.frames-f);
    float cp[4]{},ap[4]{};
    const float* c=v.condition+f;const float* a=r.alpha+f;
    if(n<4) {std::memcpy(cp,c,n*sizeof(float));c=cp;std::memcpy(ap,a,n*sizeof(float));a=ap;}
    const auto x=vld1q_f32(c),t=vld1q_f32(a);
    float32x4_t z[3],d[3];
    for(int o=0;o<3;++o) {
      z[o]=vfmaq_n_f32(vdupq_n_f32(v.bias[o]),x,v.mixin[o]);
      d[o]=vfmaq_n_f32(vdupq_n_f32(r.biasDelta[o]),x,r.mixinDelta[o]);
    }
    for(int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*3;
      float pad[12]{};if(n<4){std::memcpy(pad,h,n*3*sizeof(float));h=pad;}
      auto q=vld3q_f32(h);
      for(int j=0;j<3;++j)for(int o=0;o<3;++o) {
        const int i=k*9+j*3+o;
        z[o]=vfmaq_n_f32(z[o],q.val[j],v.weights[i]);
        if(r.convRamps)d[o]=vfmaq_n_f32(d[o],q.val[j],r.weightsDelta[i]);
      }
    }
    float32x4x3_t act{},res{};
    for(int o=0;o<3;++o) {
      z[o]=vfmaq_f32(z[o],t,d[o]);
      act.val[o]=vbslq_f32(vcltq_f32(z[o],vdupq_n_f32(0)),vmulq_n_f32(z[o],.01f),z[o]);
    }
    for(int o=0;o<3;++o) {
      auto b=vdupq_n_f32(v.residualBias[o]),bd=vdupq_n_f32(r.residualBiasDelta[o]);
      for(int j=0;j<3;++j) {
        b=vfmaq_n_f32(b,act.val[j],v.residual[j*3+o]);
        if(r.residualRamps)bd=vfmaq_n_f32(bd,act.val[j],r.residualDelta[j*3+o]);
      }
      res.val[o]=vfmaq_f32(b,t,bd);
    }
    if(n==4) {
      auto h=vld3q_f32(v.head+f*3),s=vld3q_f32(v.state+f*3);
      for(int o=0;o<3;++o){h.val[o]=vaddq_f32(h.val[o],act.val[o]);s.val[o]=vaddq_f32(s.val[o],res.val[o]);}
      vst3q_f32(v.head+f*3,h);vst3q_f32(v.state+f*3,s);
    } else {
      float h[12],s[12];vst3q_f32(h,act);vst3q_f32(s,res);
      for(int i=0;i<n*3;++i){v.head[f*3+i]+=h[i];v.state[f*3+i]+=s[i];}
    }
  }
}
#endif
template<int Channels> inline bool ProcessRamp(const RampView& r) noexcept {
#if defined(NAM_A2_TURBO_X86)
  if(avx2) {
    if constexpr(Channels==8){RampFullAVX(r);return true;}
    if constexpr(Channels==3){RampLiteAVX(r);return true;}
  }
#elif defined(NAM_A2_TURBO_NEON)
  if(enabled) {
    if constexpr(Channels==8){RampFullNeon(r);return true;}
    if constexpr(Channels==3){RampLiteNeon(r);return true;}
  }
#endif
  return false;
}

} // namespace nam::wavenet::a2_simd

#undef NAM_A2_TURBO_TARGET
#undef NAM_A2_TURBO_X86
#undef NAM_A2_TURBO_NEON
