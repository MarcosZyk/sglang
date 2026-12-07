"""Launch the complete, pinned trained 48B model after a verified download; Docker only."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kimi_linear_e2e';model=root/'models/Kimi-Linear-48B-A3B-Instruct'
a=argparse.ArgumentParser();a.add_argument('--wait',action='store_true');a.add_argument('--variant',choices=['optimized','baseline'],default='optimized');args=a.parse_args()
receiptpath=report/'model_receipt.json'
while not receiptpath.exists():
 if not args.wait:raise RuntimeError('Complete upstream-hash-verified checkpoint required')
 print('Waiting for complete verified 48B checkpoint',flush=True);time.sleep(30)
receipt=json.loads(receiptpath.read_text());assert receipt['complete'] and receipt['revision']=='e1df551a447157d4658b573f9a695d57658590e9'
for name,z in receipt['files'].items():assert (model/name).stat().st_size==z['size']
c=json.loads((model/'config.json').read_text());assert c['num_hidden_layers']==27 and c['num_experts']==256 and c['num_experts_per_token']==8
assert len(c['linear_attn_config']['kda_layers'])==20 and len(c['linear_attn_config']['full_attn_layers'])==7
for n in ['conv_validation.json','kda_runtime_validation.json','dummy_http_smoke.json']:
 assert json.loads((report/n).read_text())['complete']
env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONPATH='/workspace/research/kda_system/kimi_cpu_plugin',AMX_KIMI_CPU_PLUGIN='1',AMX_KIMI_KDA_VARIANT=args.variant,AMX_KIMI_PROFILE_PATH=str(report/f'core_profile_{args.variant}.jsonl'),AMX_KIMI_CAPTURE_PATH=str(report/'trained_text_layer0.pt'))
command=[sys.executable,'-m','sglang.launch_server','--model-path',str(model),'--served-model-name','kimi-linear-48b-a3b','--device','cpu','--attention-backend','intel_amx','--dtype','bfloat16','--tp','1','--disable-overlap-schedule','--cuda-graph-backend-decode','disabled','--cuda-graph-backend-prefill','disabled','--disable-radix-cache','--mamba-radix-cache-strategy','no_buffer','--context-length','262144','--chunked-prefill-size','4096','--max-prefill-tokens','4096','--max-total-tokens','266240','--max-running-requests','2','--mem-fraction-static','0.85','--watchdog-timeout','1800','--trust-remote-code','--host','0.0.0.0','--port','30000']
plugins={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'research/kda_system/kimi_cpu_plugin').glob('*.py')}
record=dict(complete=False,scope='Full trained 27-layer/256-expert 48B model, CPU-only',variant=args.variant,command=command,environment={k:env[k] for k in ['LD_PRELOAD','PYTHONPATH','AMX_KIMI_CPU_PLUGIN','AMX_KIMI_KDA_VARIANT','AMX_KIMI_PROFILE_PATH','AMX_KIMI_CAPTURE_PATH']},plugin_sha256=plugins,model_revision=receipt['revision'],weight_bytes=receipt['weight_bytes'])
(report/f'full_launch_{args.variant}.json').write_text(json.dumps(record,indent=2)+'\n')
print('Launching complete trained model; log:',str(report/f'full_server_{args.variant}.log'),flush=True)
with (report/f'full_server_{args.variant}.log').open('w') as log:
 process=subprocess.Popen(command,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 record['pid']=process.pid;(report/f'full_launch_{args.variant}.json').write_text(json.dumps(record,indent=2)+'\n')
 rc=process.wait()
print('Server exit',rc,flush=True);sys.exit(rc if rc>=0 else 128-rc)
