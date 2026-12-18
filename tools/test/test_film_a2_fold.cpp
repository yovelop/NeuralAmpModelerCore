// FiLMA2 affine-fold indexing and weight preservation test, standalone with NAM Core.
#include "NAM/wavenet/film_a2.h"
#include <iostream>
#include <stdexcept>
int main() {
  using namespace nam::wavenet;
  for(int c:{3,8}) {
    const size_t count=c==3?1871:12146;
    std::vector<float> base(count,1.f),out(count),coeff(2*23*c,0.f);
    coeff[0]=.5f;coeff[1]=.25f;
    FoldFilmA2Weights(base,coeff,c,out);
    for(size_t i=0;i<out.size();++i) {
      float expected=1.f;
      if(i>=static_cast<size_t>(c)&&i<static_cast<size_t>(c+c*6))expected=1.5f;
      if(i==static_cast<size_t>(c+c*c*6))expected=1.75f;
      if(i==static_cast<size_t>(c+c*c*6+c))expected=1.5f;
      if(out[i]!=expected)throw std::runtime_error("FiLMA2 fold layout mismatch");
    }
  }
  std::cout<<"FiLMA2 affine fold layout passed\n";
}
