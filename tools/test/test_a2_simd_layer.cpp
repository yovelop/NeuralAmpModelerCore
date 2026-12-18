// Standalone kernel parity test (compile with C++17 or newer, no Eigen required).
#include "../../NAM/wavenet/a2_simd.h"
#include <cmath>
#include <iostream>
#include <vector>
#include <random>
template<int C> bool Check(int n,int k) {
  std::mt19937 rng(481);
  std::uniform_real_distribution<float> dist(-.2f,.2f);
  auto data=[&](size_t size){std::vector<float> r(size);for(auto& x:r)x=dist(rng);return r;};
  auto w=data(k*C*C),b=data(C),m=data(C),r=data(C*C),rb=data(C),x=data(n),s=data(n*C),h=data(n*C);
  auto sr=s,hr=h;
  std::vector<std::vector<float>> hist;
  for(int t=0;t<k;++t)hist.push_back(data(n*C));
  std::vector<const float*> ptr;for(auto& p:hist)ptr.push_back(p.data());
  nam::wavenet::a2_simd::LayerView v{ptr.data(),w.data(),b.data(),m.data(),r.data(),rb.data(),x.data(),s.data(),h.data(),k,n};
  if(!nam::wavenet::a2_simd::Process<C>(v))return true;
  for(int f=0;f<n;++f) {
    float a[C]{};
    for(int o=0;o<C;++o) {
      float z=b[o]+m[o]*x[f];
      for(int t=0;t<k;++t)for(int c=0;c<C;++c)z+=w[t*C*C+c*C+o]*hist[t][f*C+c];
      a[o]=z<0?z*.01f:z;hr[f*C+o]+=a[o];
    }
    for(int o=0;o<C;++o) {
      float z=rb[o];for(int c=0;c<C;++c)z+=r[c*C+o]*a[c];sr[f*C+o]+=z;
    }
  }
  for(int i=0;i<n*C;++i)
    if(!std::isfinite(s[i])||!std::isfinite(h[i])||std::abs(s[i]-sr[i])>2e-6f||std::abs(h[i]-hr[i])>2e-6f)return false;
  return true;
}

template<int C> bool CheckRamp(int n,int k,bool convRamp,bool residualRamp) {
  std::mt19937 rng(482);
  std::uniform_real_distribution<float> dist(-.2f,.2f);
  auto data=[&](size_t size){std::vector<float> r(size);for(auto& x:r)x=dist(rng);return r;};
  auto w=data(k*C*C),b=data(C),m=data(C),r=data(C*C),rb=data(C),x=data(n),s=data(n*C),h=data(n*C);
  auto dw=data(k*C*C),db=data(C),dm=data(C),dr=data(C*C),drb=data(C),alpha=data(n);
  for(int i=0;i<n;++i)alpha[i]=n==1?.5f:float(i)/float(n-1);
  if(!convRamp)std::fill(dw.begin(),dw.end(),0);
  if(!residualRamp)std::fill(dr.begin(),dr.end(),0);
  auto sr=s,hr=h;
  std::vector<std::vector<float>> hist;
  for(int t=0;t<k;++t)hist.push_back(data(n*C));
  std::vector<const float*> ptr;for(auto& p:hist)ptr.push_back(p.data());
  nam::wavenet::a2_simd::LayerView v{ptr.data(),w.data(),b.data(),m.data(),r.data(),rb.data(),x.data(),s.data(),h.data(),k,n};
  nam::wavenet::a2_simd::RampView vRamp{v,alpha.data(),dw.data(),db.data(),dm.data(),dr.data(),drb.data(),convRamp,residualRamp};
  if(!nam::wavenet::a2_simd::ProcessRamp<C>(vRamp))return true;
  for(int f=0;f<n;++f) {
    float a[C]{};
    const float t=alpha[f];
    for(int o=0;o<C;++o) {
      float z=b[o]+t*db[o]+(m[o]+t*dm[o])*x[f];
      for(int k0=0;k0<k;++k0)for(int c=0;c<C;++c) {
        const int i=k0*C*C+c*C+o;z+=(w[i]+t*dw[i])*hist[k0][f*C+c];
      }
      a[o]=z<0?z*.01f:z;hr[f*C+o]+=a[o];
    }
    for(int o=0;o<C;++o) {
      float z=rb[o]+t*drb[o];for(int c=0;c<C;++c)z+=(r[c*C+o]+t*dr[c*C+o])*a[c];sr[f*C+o]+=z;
    }
  }
  for(int i=0;i<n*C;++i)
    if(!std::isfinite(s[i])||!std::isfinite(h[i])||std::abs(s[i]-sr[i])>3e-6f||std::abs(h[i]-hr[i])>3e-6f)return false;
  return true;
}

int main() {
  for(int n:{1,3,4,5,6,7,8,9,16,31,64,127,257,512}) for(int k:{6,15})
    if(!Check<3>(n,k)||!Check<8>(n,k)){std::cerr<<"SIMD parity failed\n";return 1;}
  for(int n:{1,3,4,5,6,7,8,9,16,31,64,127,257,512}) for(int k:{6,15}) for(bool c:{false,true}) for(bool r:{false,true})
    if(!CheckRamp<3>(n,k,c,r)||!CheckRamp<8>(n,k,c,r)){std::cerr<<"SIMD ramp parity failed\n";return 1;}
  std::cout<<"A2 SIMD layer/ramp parity passed (or unsupported backend skipped)\n";
}
