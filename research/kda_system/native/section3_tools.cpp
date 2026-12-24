// Diagnostic wrappers around the canonical gate code; separate namespace/binary.
#define kda_paper_balanced_20261207 kda_section3_graph
#include "graph.cpp"
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <omp.h>
namespace kda_section3_tools {
std::tuple<at::Tensor,at::Tensor,double> gate(const at::Tensor& raw,
 const at::Tensor& beta,const at::Tensor& alog,const at::Tensor& bias,
 const at::Tensor& cu,double lower,bool prefix){
 auto t=std::chrono::steady_clock::now();
 auto result=kda_section3_graph::gate_stage(raw,beta,alog,bias,cu,raw.size(0),alog.numel(),lower,false,prefix);
 double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
 return {result.first,result.second,ms};
}
int64_t pmu_open(int64_t type,int64_t config,int64_t cpu){
 perf_event_attr a{};a.type=type;a.size=sizeof(a);a.config=config;a.disabled=0;
 a.read_format=PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
 long fd=syscall(SYS_perf_event_open,&a,-1,cpu,-1,PERF_FLAG_FD_CLOEXEC);
 TORCH_CHECK(fd>=0,"perf_event_open: ",std::strerror(errno)," (errno=",errno,")");return fd;
}
std::vector<int64_t> pmu_read(int64_t fd){
 uint64_t x[3];TORCH_CHECK(read(fd,x,sizeof(x))==sizeof(x),"PMU read");return {int64_t(x[0]),int64_t(x[1]),int64_t(x[2])};
}
std::vector<double> stream(const at::Tensor& a,const at::Tensor& b,const at::Tensor& c,int64_t rounds){
 TORCH_CHECK(a.scalar_type()==at::kDouble&&b.scalar_type()==at::kDouble&&c.scalar_type()==at::kDouble&&a.is_contiguous()&&b.sizes()==a.sizes()&&c.sizes()==a.sizes(),"stream fp64 arrays");
 auto ap=a.data_ptr<double>();auto bp=b.data_ptr<double>();auto cp=c.data_ptr<double>();const int64_t n=a.numel();
 std::vector<double> result;result.reserve(rounds);
 for(int64_t r=0;r<rounds;++r){
  auto t=std::chrono::steady_clock::now();
  #pragma omp parallel for schedule(static)
  for(int64_t i=0;i<n;++i)ap[i]=bp[i]+3.0*cp[i];
  result.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
 }
 return result;
}
}
TORCH_LIBRARY(kda_section3_tools,m){
 m.def("gate(Tensor raw, Tensor beta, Tensor alog, Tensor bias, Tensor cu, float lower, bool prefix) -> (Tensor, Tensor, float)",kda_section3_tools::gate);
 m.def("pmu_open(int type, int config, int cpu) -> int",kda_section3_tools::pmu_open);
 m.def("pmu_read(int fd) -> int[]",kda_section3_tools::pmu_read);
 m.def("stream(Tensor(a!) a, Tensor b, Tensor c, int rounds) -> float[]",kda_section3_tools::stream);
}
