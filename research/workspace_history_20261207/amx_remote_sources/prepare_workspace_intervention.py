"""Isolated, single-factor workspace/grain/value-partition intervention."""
from pathlib import Path
assert Path('/.dockerenv').exists()
S=Path('/workspace/research/kda_system');src=(S/'causal_thread_timing.cpp').read_text()
src=src.replace('causal_thread_timing','clean_workspace')
old='Scratch(int C):s(D*D),q(C*D),k(C*D),e(C*D),r(2*C*D),coeff(C*C),a(C*C),inter(2*C*D),delta(C*D),kend(D*C),pfx(C*D),rb(2*C*D),bp(D*D),ab(C*C),db(C*D),kb(D*C){}'
new='Scratch(int C,bool lean=false):s(lean?0:D*D),q(lean?D:C*D),k(lean?D:C*D),e(lean?D:C*D),r(lean?0:2*C*D),coeff(lean?0:C*C),a(lean?0:C*C),inter(lean?0:2*C*D),delta(lean?0:C*D),kend(lean?0:D*C),pfx(lean?0:C*D),rb(lean?0:2*C*D),bp(lean?0:D*D),ab(lean?0:C*C),db(lean?0:C*D),kb(lean?0:D*C){}'
assert src.count(old)==1;src=src.replace(old,new)
old='int64_t tune,bool profile)';assert src.count(old)==1;src=src.replace(old,'int64_t tune,int64_t workspace,int64_t grain,int64_t parts,bool profile)')
old='TORCH_CHECK(tune>=0 && tune<=7,"tune0..7");'
new=old+'\n TORCH_CHECK(workspace>=0 && workspace<=3 && grain>=0,"workspace0full/1lean/2cached-full/3cached-lean, grain>=0");TORCH_CHECK(parts==1 || parts==2 || parts==3 || parts==4 || parts==8,"parts1/2/3/4/8");if(parts>1){TORCH_CHECK(mode==7 || mode==2,"value partition only on recurrent path");for(int n=0;n<N;++n)TORCH_CHECK(cp[n+1]-cp[n]<=16,"value partition only for short sequences");}'
assert src.count(old)==1;src=src.replace(old,new)
src=src.replace('auto stats=at::zeros({N*H+1,32}','auto stats=at::zeros({N*H*parts+1,32}')
old='at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){\n  double *dr='
new='at::parallel_for(0,N*H*parts,grain,[&](int64_t lo,int64_t hi){\n  double *dr='
assert src.count(old)==1;src=src.replace(old,new)
old='ScopedFTZ denormal_scope; Scratch z(chunk);ph.next(3);'
new='''ScopedFTZ denormal_scope;
  bool lean=(workspace==1 || workspace==3) && (mode==7 || mode==2);
  if(lean)for(int64_t task=lo;task<hi;++task){int n=task/(H*parts);if(cp[n+1]-cp[n]>16){lean=false;break;}}
  std::unique_ptr<Scratch> owned;thread_local std::unique_ptr<Scratch> cached_full,cached_short;
  Scratch* work=nullptr;
  if(workspace<2){owned=std::make_unique<Scratch>(chunk,lean);work=owned.get();}
  else{auto& cache=lean?cached_short:cached_full;if(!cache || (!lean && cache->q.size()!=chunk*D))cache=std::make_unique<Scratch>(chunk,lean);work=cache.get();}
  Scratch& z=*work;ph.next(3);'''
assert src.count(old)==1;src=src.replace(old,new)
old='int n=task/H,h=task%H;if(ip[n]<0)continue;int selected='
new='int n=task/(H*parts),h=(task/parts)%H,value_begin=(task%parts)*D/parts,value_end=((task%parts)+1)*D/parts;if(ip[n]<0)continue;int selected='
assert src.count(old)==1;src=src.replace(old,new)
old='if(selected==2){ph.next(8);';offset=src.index(old);end=src.index('ph.next(3);continue;',offset)
prefix,body,suffix=src[:offset],src[offset:end],src[end:]
assert body.count('for(int value=0;value<D;++value)')==1;body=body.replace('for(int value=0;value<D;++value)','for(int value=value_begin;value<value_end;++value)');src=prefix+body+suffix
src=src.replace('int chunk, int mode, int tune, bool profile)', 'int chunk, int mode, int tune, int workspace, int grain, int parts, bool profile)')
src=src.replace('auto stats=at::zeros({N*H*parts+1,32},q.options().dtype(at::kDouble));','auto stats=profile?at::zeros({N*H*parts+1,32},q.options().dtype(at::kDouble)):at::empty({0,32},q.options().dtype(at::kDouble));').replace('double *dr=dp+(lo+1)*32;','double *dr=profile?dp+(lo+1)*32:nullptr;')
target=S/'clean_workspace.cpp';assert not target.exists();target.write_text(src)
print('WORKSPACE SOURCE PREPARED; no existing source/binary changed')
