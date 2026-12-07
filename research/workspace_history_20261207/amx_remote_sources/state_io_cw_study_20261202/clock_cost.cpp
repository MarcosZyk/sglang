#include <chrono>
#include <cstdio>
#include <array>
#include <algorithm>
inline double stamp() { return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }
int main() {
 std::array<double,7> samples{};
 for(int trial=0;trial<7;++trial) {
  std::array<double,9> sums{};double begin=stamp(),last=begin;
  for(int i=0;i<100000;++i)for(int p=0;p<9;++p) {
   double now=stamp();sums[p]+=now-last;last=now;
  }
  samples[trial]=(stamp()-begin)/900000.0;
  asm volatile("" : : "r"(sums.data()) : "memory");
 }
 std::sort(samples.begin(),samples.end());
 std::printf("{\"clock_tick_ns_median\":%.4f,\"range_ns\":[%.4f,%.4f],\"method\":\"single CPU8 steady_clock + mark bookkeeping; no subtraction from phase data\"}\n",samples[3],samples[0],samples[6]);
}
