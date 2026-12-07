#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <memory>
#include <numeric>
#include <omp.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>

struct alignas(64) TeamBarrier {
  std::atomic<int> arrived{0}, generation{0};
  void wait(int participants) {
    const int seen=generation.load(std::memory_order_acquire);
    if(arrived.fetch_add(1,std::memory_order_acq_rel)==participants-1) {
      arrived.store(0,std::memory_order_relaxed);
      generation.store(seen+1,std::memory_order_release);
    } else {
      while(generation.load(std::memory_order_acquire)==seen) _mm_pause();
    }
  }
};
static double ms_now() {
  using clock=std::chrono::steady_clock;
  return std::chrono::duration<double,std::milli>(clock::now().time_since_epoch()).count();
}
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  std::vector<int> cpus;
  std::stringstream input(argv[1]);
  std::string part;
  while(std::getline(input,part,',')) cpus.push_back(std::stoi(part));
  const int P=int(cpus.size());
  if(P!=64) return 3;
  std::vector<int> actual(P,-1), domain(P,-1), order(P), team_of(P,-1);
  std::unique_ptr<TeamBarrier[]> barriers(new TeamBarrier[P/2]);
  std::vector<double> per17(P,0);
  std::atomic<int> bad{0};
  constexpr int WARM=2000, REPS=1000, PER=17;
#pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus[tid],&set);
    if(sched_setaffinity(0,sizeof(set),&set)!=0) bad.store(errno);
    actual[tid]=sched_getcpu();
    domain[tid]=actual[tid]/40;
#pragma omp barrier
#pragma omp single
    {
      std::iota(order.begin(),order.end(),0);
      std::sort(order.begin(),order.end(),[&](int a,int b) {
        if(domain[a]!=domain[b])return domain[a]<domain[b];
        return actual[a]<actual[b];
      });
      for(int i=0;i<P;++i) team_of[order[i]]=i/2;
    }
#pragma omp barrier
    const int team=team_of[tid];
    for(int i=0;i<WARM;++i) barriers[team].wait(2);
#pragma omp barrier
    const double started=ms_now();
    for(int i=0;i<REPS*PER;++i) barriers[team].wait(2);
    per17[tid]=(ms_now()-started)/REPS;
  }
  if(bad.load()!=0) {
    std::cerr<<"sched_setaffinity errno="<<bad.load()<<"\n";
    return 4;
  }
  auto sorted=per17;
  std::sort(sorted.begin(),sorted.end());
  std::cout<<"{\"per_17_barriers_ms_median\":"<<(sorted[31]+sorted[32])/2
           <<",\"per_17_barriers_ms_max\":"<<sorted.back()
           <<",\"per_barrier_us_median\":"<<1000*(sorted[31]+sorted[32])/2/PER
           <<",\"actual_cpus\":[";
  for(int i=0;i<P;++i)std::cout<<(i?",":"")<<actual[i];
  std::cout<<"]}"<<std::endl;
}
