// Dependency-free layer, head and mirrored-history parity, including short tails.
#include "../../NAM/wavenet/a2_planar.h"
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <sstream>
using namespace nam::wavenet::a2_planar;
static void check(float x,float y) {
  if(!std::isfinite(x)||!std::isfinite(y)||std::abs(x-y)>6e-6f)
    throw std::runtime_error("Planar A2 numerical parity failed");
}
template<int C> void layer(ISA isa,int n,int taps,bool ramp,bool conv,bool residual,bool first,bool last) {
  std::mt19937 rng(481);
  std::uniform_real_distribution<float> d(-.2f,.2f);
  auto data=[&](size_t size){std::vector<float> r(size);for(auto& x:r)x=d(rng);return r;};
  const int stride=n+64;
  auto h=data(C*stride),w=data(taps*C*C),b=data(C),m=data(C),r=data(C*C),rb=data(C);
  auto dw=data(w.size()),db=data(C),dm=data(C),dr=data(r.size()),drb=data(C);
  auto x=data(n+7),alpha=data(n+7),out=data(C*stride),sum=data(C*stride);
  for(int i=0;i<n;++i)alpha[i]=float(i+1)/n;
  if(!conv)std::fill(dw.begin(),dw.end(),0.f);
  if(!residual)std::fill(dr.begin(),dr.end(),0.f);
  auto expected=out, es=sum;
  std::array<int,16> offsets{};
  for(int k=0;k<taps;++k)offsets[k]=2*k;
  LayerView v{h.data(),stride,offsets.data(),taps,x.data(),ramp?alpha.data():nullptr,
    w.data(),b.data(),m.data(),r.data(),rb.data(),dw.data(),db.data(),dm.data(),dr.data(),drb.data(),
    conv,residual,first,last,sum.data(),last?nullptr:out.data(),stride,stride};
  GetBackend<C>(isa).layer(v,n,false);
  for(int f=0;f<n;++f) {
    std::array<float,C> a{};
    const float t=ramp?alpha[f]:0.f;
    for(int o=0;o<C;++o) {
      float z=b[o]+t*db[o]+(m[o]+t*dm[o])*x[f];
      for(int k=0;k<taps;++k)for(int c=0;c<C;++c) {
        const int i=(k*C+c)*C+o;
        z+=(w[i]+t*dw[i])*h[c*stride+offsets[k]+f];
      }
      a[o]=std::max(z,.01f*z);
      es[o*stride+f]=(first?0.f:es[o*stride+f])+a[o];
      check(sum[o*stride+f],es[o*stride+f]);
    }
    if(!last)for(int o=0;o<C;++o) {
      float z=rb[o]+t*drb[o];for(int c=0;c<C;++c)z+=(r[c*C+o]+t*dr[c*C+o])*a[c];
      check(out[o*stride+f],h[o*stride+offsets[taps-1]+f]+z);
    }
  }
  std::array<std::array<float,C>,16> hw{},hd{};
  for(auto& row:hw)for(float& v0:row)v0=d(rng);
  for(auto& row:hd)for(float& v0:row)v0=d(rng);
  for(int k=0;k<16;++k)offsets[k]=2*k;
  std::vector<float> y(n+7);
  HeadView<C> hv{h.data(),stride,offsets.data(),hw.data(),hd.data(),.1f,.02f,.8f,-.2f,ramp?alpha.data():nullptr,y.data()};
  GetBackend<C>(isa).head(hv,n);
  for(int f=0;f<n;++f) {
    const float t=ramp?alpha[f]:0.f;
    float z=.1f+t*.02f;
    for(int k=0;k<16;++k)for(int c=0;c<C;++c)z+=(hw[k][c]+t*hd[k][c])*h[c*stride+offsets[k]+f];
    check(y[f],z*(.8f-t*.2f));
  }
}
template<int C> void ring(int lookback,int max,int limit) {
  Ring<C> r;r.prepare(lookback,max);
  int position=0;
  auto sample=[](int f,int c){return f<0?0.f:float(f*10+c);};
  for(int i=0;i<400;++i) {
    const int n=1+(i*17)%limit;
    for(int c=0;c<C;++c) {
      float* p=r.write()+c*r.stride;
      for(int f=0;f<n;++f)p[f]=sample(position+f,c);
      // Poison only padded lanes: they must never enter real causal history.
      for(int f=n;f<n+Ring<C>::pad;++f)p[f]=-100000.f;
    }
    r.sync(n);
    for(int c=0;c<C;++c)for(int back=0;back<=lookback;back+=(lookback>64?std::max(1,lookback/31):1))
      for(int f=0;f<n;++f)check(r.data[c*r.stride+r.offset(back)+f],sample(position-back+f,c));
    r.advance(n);position+=n;
  }
}
static void cpu_detection() {
  auto verify=[](const char* text,ISA expected) {
    std::istringstream input(text);
    if(DetectArmCPU(input)!=expected)throw std::runtime_error("ARM CPU detection failed");
  };
  verify("processor : 0\nCPU implementer : 0x41\nCPU part : 0xd08\nprocessor : 1\nCPU implementer : 0x41\nCPU part : 0xd08\n",ISA::CortexA72);
  verify("processor : 0\nCPU implementer : 0x41\nCPU part : 0xd0b\n",ISA::CortexA76);
  verify("processor : 0\nCPU implementer : 0x41\nCPU part : 0xd08\nprocessor : 1\nCPU implementer : 0x41\nCPU part : 0xd0b\n",ISA::NEON);
  verify("processor : 0\nCPU implementer : 0x41\nCPU part : 0xd0b\nprocessor : 1\n",ISA::NEON);
  verify("processor : 0\nCPU implementer : 0x51\nCPU part : 0xd0b\n",ISA::NEON);
  verify("",ISA::NEON);
}
int main() try {
  cpu_detection();
  std::vector<ISA> isas{ISA::Scalar,BestISA()};
  if(BestISA()==ISA::AVX||BestISA()==ISA::AVX2)isas.push_back(ISA::SSE2);
  if(BestISA()==ISA::AVX2)isas.push_back(ISA::AVX);
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(_M_ARM64)
  isas.push_back(ISA::NEON);
  isas.push_back(ISA::CortexA72);
  isas.push_back(ISA::CortexA76);
  if(GetBackend<8>(ISA::CortexA72).isa!=ISA::CortexA72||
     GetBackend<8>(ISA::CortexA76).isa!=ISA::CortexA76||
     GetBackend<3>(ISA::CortexA76).isa!=ISA::NEON)
    throw std::runtime_error("ARM schedule dispatch failed");
#endif
  for(int max:{64,67,512,2048})for(int lookback:{0,5,39,1195,2390}) {
    ring<3>(lookback,max,std::min(max,64));ring<8>(lookback,max,std::min(max,64));
  }
  { ScopedConstructionMode mode(ConstructionMode::Legacy);
    if(Enabled())throw std::runtime_error("construction override failed");
    { ScopedConstructionMode inner(ConstructionMode::Planar);
      if(!Enabled())throw std::runtime_error("nested override failed"); }
    if(Enabled())throw std::runtime_error("override restoration failed");
  }
  for(auto isa:isas)for(int n:{1,3,7,8,9,16,31,32,63,64,67,127,257})
    for(int k:{6,15})for(bool ramp:{false,true})for(bool c:{false,true})
      for(bool r:{false,true})for(bool first:{false,true})for(bool last:{false,true}) {
        layer<3>(isa,n,k,ramp,c,r,first,last);layer<8>(isa,n,k,ramp,c,r,first,last);
      }
  std::cout<<"A2 planar layer/head/ramp and ring parity passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
