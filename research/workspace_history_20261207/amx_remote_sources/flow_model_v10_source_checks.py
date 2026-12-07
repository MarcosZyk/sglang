"""CPU30 source and exact gate/materialization validation for the v8 draft."""
from pathlib import Path
import argparse,ast,hashlib,json,sys,types,subprocess
ap=argparse.ArgumentParser();ap.add_argument('--static-only',action='store_true');args=ap.parse_args()
R=Path('/workspace');C=R/'research/kda_system';assert Path('/.dockerenv').exists()
names=['flow_model_v10_runtime.py','flow_model_v10_hooks.py','flow_model_v10_campaign.py','flow_model_v10_analyze.py','flow_model_v10_prepare.py','flow_model_v10_ipc.py','flow_model_v10_source_checks.py','flow_model_v10_lock_guard.py','flow_model_v10_guard_tests.py','run_flow_model_v10.sh']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
trees={name:ast.parse((C/name).read_text(),filename=name) for name in names if name.endswith('.py')}
subprocess.run(['bash','-n',str(C/'run_flow_model_v10.sh')],check=True)
tree=trees['flow_model_v10_runtime.py'];f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_select_core_name')
ns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'routing','exec'),ns)
select=ns['_select_core_name'];base=dict(variant='flow',threads=64,heads=32,key_dim=128,lengths=[1],slots=[7])
cases=[('B1',{},'decode_caller8'),('B2',dict(lengths=[1,1],slots=[7,8]),'reference'),('B3',dict(lengths=[1]*3,slots=[7,8,9]),'reference'),('B4',dict(lengths=[1]*4,slots=[7,8,9,10]),'reference'),('P48',dict(threads=48),'reference'),('H16',dict(heads=16),'reference'),('D64',dict(key_dim=64),'reference'),('invalid',dict(slots=[-1]),'reference'),('ragged',dict(lengths=[326,624,1286,1860],slots=[7,8,1,3]),'balanced'),('single_prefill',dict(lengths=[1286]),'reference')]
for name,changes,expected in cases:
 assert select(**(base|changes))==expected
 assert select(**(base|changes|{'variant':'baseline'}))=='reference'
runtime=(C/'flow_model_v10_runtime.py').read_text();hooks=(C/'flow_model_v10_hooks.py').read_text();campaign=(C/'flow_model_v10_campaign.py').read_text()
assert 'decode_caller16' not in runtime and 'for workers in [8]:' in hooks and 'for workers in [8]:' in campaign
assert all(x in hooks for x in ["'fixed_A':('baseline','both_cm_adaptive','original')","'fixed_B':('baseline','both_cm_adaptive','original')","'materialization':('baseline','both_cm_adaptive','materialization')","'flow':('flow','both_cm_adaptive','materialization')"])
assert 'NUMERICAL_CHECK' in hooks and 'timing_claims' in hooks and 'output_tokens=2' in campaign
hashes={str((C/name).relative_to(R)):sha(C/name) for name in names}
result=dict(complete=False,static_complete=True,timing_claims=False,source_hashes=hashes,runtime_sha256=sha(C/'flow_model_v10_runtime.py'),hooks_sha256=sha(C/'flow_model_v10_hooks.py'),routing_checks=len(cases),all_python_AST_passed=True,wrapper_bash_syntax_passed=True,numerical_gate_checks=[],existing_library_checks=[])
assert sha(C/'flow_model_v10_hooks.py')==sha(C/'flow_model_v9_hooks.py')
if args.static_only:
 p=R/'reports/kda_system/flow_model_v10_20261110_SOURCE_STATIC.json';p.write_text(json.dumps(result,indent=2)+'\n');print('V10 STATIC COMPLETE; numerical checks deferred',flush=True);raise SystemExit(0)
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.manual_seed(812)
funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('_select_core_name','_prepare_gate','_execute_inner','_bitwise_equal')]
def reject(d):
 if d:raise ValueError(d)
ns={'torch':torch,'time':__import__('time'),'adapter':types.SimpleNamespace(_reject=reject),'check_serving_affinity':lambda:None,'VARIANT':'baseline','PREPARATION':'original'}
exec(compile(ast.Module(body=funcs,type_ignores=[]),'v8-runtime-functions','exec'),ns)
old=(C/'flow_model_v6_runtime.py').read_text();begin=old.index(' T,H=q.shape[1:3];gate=g.float()');end=old.index('\n b=beta.float()',begin)
stanza=old[begin:end].replace(' T,H=q.shape[1:3];gate=',' gate=',1)
original='def original(g,T,H,A_log=None,dt_bias=None,lower_bound=None):\n'+stanza+'\n return gate\n'
exec(compile(original,'literal-v6-gate','exec'),ns)
for T in (1,4,37):
 for dtype in (torch.bfloat16,torch.float32):
  for layout in ('contiguous','strided'):
   for lower in (-5,None):
    raw=torch.randn(T,32,128 if layout=='contiguous' else 256,dtype=dtype)
    if layout=='strided':raw=raw[...,::2]
    saved=raw.clone();a=torch.randn(32,dtype=dtype)-3;bias=torch.randn(4096,dtype=dtype)
    old_gate=ns['original'](raw,T,32,A_log=a,dt_bias=bias,lower_bound=lower)
    ref,_=ns['_prepare_gate'](raw,T,32,A_log=a,dt_bias=bias,lower_bound=lower,method='original')
    new,owned=ns['_prepare_gate'](raw,T,32,A_log=a,dt_bias=bias,lower_bound=lower,method='materialization')
    eq=ns['_bitwise_equal']
    assert eq(old_gate,ref) and eq(ref,new) and eq(raw,saved)
    assert owned and new.untyped_storage().data_ptr()!=raw.untyped_storage().data_ptr()
    result['numerical_gate_checks'].append(dict(T=T,dtype=str(dtype),layout=layout,lower_bound=lower,raw_shape=list(raw.shape),raw_strides=list(raw.stride()),literal_v6_bits_equal=True,materialization_bits_equal=True,caller_raw_unchanged=True,owned_storage=True))
for dtype in (torch.bfloat16,torch.float32):
 for lower in (-5,None):
  raw=torch.randn(1,32,128,dtype=dtype);raw.view(-1)[:3]=torch.tensor([float('nan'),float('inf'),-float('inf')],dtype=dtype)
  saved=raw.clone();a=torch.zeros(32);bias=torch.zeros(4096)
  old_gate=ns['original'](raw,1,32,A_log=a,dt_bias=bias,lower_bound=lower)
  new,owned=ns['_prepare_gate'](raw,1,32,A_log=a,dt_bias=bias,lower_bound=lower,method='materialization')
  assert ns['_bitwise_equal'](old_gate,new) and ns['_bitwise_equal'](raw,saved)
  result['numerical_gate_checks'].append(dict(T=1,dtype=str(dtype),lower_bound=lower,nonfinite=True,NaN_payload_bits_equal=True,input_bits_preserved=True,owned_storage=owned))
for library in ['kda_flow/kda_flow.so','kda_caller_probe_20261110/kda_caller_probe_20261110.so']:
 p=R/'.cache/torch_extensions'/library;torch.ops.load_library(str(p))
 result.setdefault('library_sha256',{})[str(p.relative_to(R))]=sha(p)
module=types.ModuleType('full_revalidation_runtime');module.NUMERICAL_CHECK=True;sys.modules['full_revalidation_runtime']=module
for lengths in ([1],[17],[17,37]):
 T=sum(lengths);H=32
 qkv=[torch.randn(1,T,H,128,dtype=torch.bfloat16) for _ in range(3)]
 g=torch.randn(T,H,128,dtype=torch.bfloat16);beta=torch.randn(T,H,dtype=torch.bfloat16)
 A=torch.randn(H)-3;bias=torch.randn(H*128)
 cu=torch.tensor([0]+[sum(lengths[:i+1]) for i in range(len(lengths))],dtype=torch.int32)
 idx=torch.arange(len(lengths),dtype=torch.int32);initial=torch.randn(len(lengths),H,128,128,dtype=torch.float32)*.01
 outputs=[];states=[]
 for method in ('original','materialization'):
  ns['PREPARATION']=method
  state=initial.clone();out,line=ns['_execute_inner'](*qkv,g,beta,states=state,indices=idx,cu=cu,A_log=A,dt_bias=bias,lower_bound=None,beta_is_raw=True)
  assert line['numerical_check']['complete'] and all(line['numerical_check'][k] for k in ['gate_bitwise','beta_bitwise','output_bitwise','full_state_pool_bitwise','caller_inputs_unchanged','reference_before_actual_state_write'])
  outputs.append(out.clone());states.append(state.clone())
 assert ns['_bitwise_equal'](outputs[0],outputs[1]) and ns['_bitwise_equal'](states[0],states[1])
 result['existing_library_checks'].append(dict(lengths=lengths,H=32,D=128,actual_branch='softplus',torch_threads=1,CPU=30,bitwise=True,scope='Existing reference math with both preparation methods and numerical-diagnostic path; no caller8 or model timing claim'))
result.update(complete=True,scope='CPU30 source/routing, literal v6 gate comparison, ownership/nonmutation and existing-reference library numerical checks; no model run, selected64 team, timing or new library build')
p=R/'reports/kda_system/flow_model_v10_20261110_SOURCE_CHECKS.json';p.write_text(json.dumps(result,indent=2)+'\n')
print('V10 SOURCE CHECKS COMPLETE:',len(result['numerical_gate_checks']),'gate cases,',len(result['existing_library_checks']),'existing-library cases',flush=True)
