// Full end-to-end synthetic FiLMA2 parity: direct mathematical output,
// not a comparison of two calls to the same folding routine.
#include "NAM/wavenet/film_a2.h"
#include "NAM/kernel_weight_smoothing.h"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using nlohmann::json;
static void check(bool ok,const char* msg) { if(!ok)throw std::runtime_error(msg); }

static json fixture(int c,bool neural) {
  using namespace nam::wavenet;
  const auto params=json::array({
    {{"name","Gain"},{"min",0},{"max",10},{"default",5},{"type","continuous"}},
    {{"name","Mode"},{"min",0},{"max",1},{"default",0},{"type","switch"},{"enum_names",{"A","B"}}}
  });
  const json layer={
    {"input_size",1},{"condition_size",1},{"channels",c},{"bottleneck",c},
    {"kernel_sizes",a2_fast::kKernelSizes},{"dilations",a2_fast::kDilations},
    {"activation",std::vector<json>(23,{{"type","LeakyReLU"},{"negative_slope",.01}})},
    {"gating_mode",std::vector<std::string>(23,"none")},
    {"head",{{"out_channels",1},{"kernel_size",16},{"bias",true}}},
    {"layer1x1",{{"active",true},{"groups",1}}}
  };
  json config={{"head_scale",1},{"layers",json::array({layer})},{"params",params},
               {"film",{{"conditioning",neural?"neural":"linear"}}}};
  const auto spec=ReadFilmA2Spec(config);
  std::vector<float> weights(spec.baseCount+spec.stateCount,0.f);
  // Only one causal convolution, the matching mixer, and one head coefficient
  // are nonzero. The residual connection carries x unchanged.
  weights[0]=1.f;
  weights[c+5]=1.f;
  weights[c+c*c*6+c]=.25f;
  weights[spec.baseCount-(16*c+2)+15]=1.f;
  weights[spec.baseCount-1]=1.f;
  size_t offset=spec.baseCount;
  constexpr int encoded=3;
  int in=encoded;
  if(neural) {
    // hidden[0] = ReLU(signed gain + .5*one-hot B + .25)
    weights[offset]=1.f;
    weights[offset+2]=.5f;
    weights[offset+16*encoded]=.25f;
    offset+=16*encoded+16;
    in=16;
    weights[offset]=.4f;
    weights[offset+in]=.1f;
  } else {
    weights[offset]=.4f;
    weights[offset+2]=.2f;
    weights[offset+in]=.1f;
    weights[offset+in+2]=.05f;
  }
  weights[offset+spec.outputWidth*in]=.1f;
  weights[offset+spec.outputWidth*in+1]=-.05f;
  return {{"architecture","FiLMA2"},{"version","1.0.0"},{"sample_rate",48000},
          {"metadata",json::object()},{"config",config},{"weights",weights}};
}
static std::array<float,2> affine(float dial,float mode,bool neural) {
  const float g=-1+2*dial/10;
  if(neural) {
    const float h=std::max(0.f,g+.5f*mode+.25f);
    return {1.1f+.4f*h,-.05f+.1f*h};
  }
  return {1.1f+.4f*g+.2f*mode,-.05f+.1f*g+.05f*mode};
}
static float expected(float x,const std::array<float,2>& c) {
  const float z=c[0]*1.25f*x+c[1];
  return z<0?.01f*z:z;
}
static void run(int c,bool neural) {
  auto source=fixture(c,neural);
  auto model=nam::get_dsp(source);
  auto* ctrl=dynamic_cast<nam::IParametricControl*>(model.get());
  auto* smooth=dynamic_cast<nam::kernel_weight_smoothing::WeightSmoothingControl*>(model.get());
  check(ctrl&&smooth,"FiLMA2 loader did not create a mutable smoothed DSP");
  check(ctrl->GetParams().size()==2,"FiLMA2 parameter count");
  model->SetPrewarmOnReset(false);
  model->Reset(48000,64);
  smooth->ConfigureKernelSmoothing(8,2);
  std::vector<NAM_SAMPLE> x(64),y(64);
  for(size_t i=0;i<x.size();++i)x[i]=i%2?.2:-.1;
  auto process=[&](int n){auto* in=x.data();auto* out=y.data();model->process(&in,&out,n);};
  process(16);
  auto old=affine(5,0,neural);
  for(int i=0;i<16;++i)check(std::abs(y[i]-expected(x[i],old))<2e-6,"FiLMA2 default parity");
  const std::array<float,2> target{10,1};
  ctrl->SetParams(target);
  process(5); // split the ramp across callbacks
  auto dest=affine(10,1,neural);
  for(int i=0;i<5;++i){
    const float a=float(i)/8;
    std::array<float,2> v{std::lerp(old[0],dest[0],a),std::lerp(old[1],dest[1],a)};
    check(std::abs(y[i]-expected(x[i],v))<2e-6,"FiLMA2 ramp parity");
  }
  process(11);
  for(int i=0;i<11;++i){
    const float a=std::min(1.f,float(i+5)/8);
    std::array<float,2> v{std::lerp(old[0],dest[0],a),std::lerp(old[1],dest[1],a)};
    check(std::abs(y[i]-expected(x[i],v))<2e-6,"FiLMA2 ramp split parity");
  }
  // The actual fixed-knob baking API must produce the same static A2 output.
  auto baked=nam::wavenet::BakeFilmA2(source,target);
  auto staticModel=nam::get_dsp(baked);
  staticModel->SetPrewarmOnReset(false);staticModel->Reset(48000,64);
  auto* in=x.data();auto* out=y.data();staticModel->process(&in,&out,64);
  for(int i=0;i<64;++i)check(std::abs(y[i]-expected(x[i],dest))<2e-6,"FiLMA2 bake parity");
  auto invalid=source;invalid["weights"][invalid["weights"].size()-1]=1.f;
  bool rejected=false;try{auto bad=nam::get_dsp(invalid);}catch(...){rejected=true;}
  check(rejected,"FiLMA2 invalid reserved anchor accepted");
}
int main() {
  try {
    for(int c:{3,8})for(bool neural:{false,true})run(c,neural);
    std::cout<<"FiLMA2 Linear/Neural Full/Lite native inference and ramp parity passed\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
