from pathlib import Path
import shutil,subprocess,json
root=Path("/Users/zhouyukun/Desktop/aone-workspace/amx-research")
repo=root/'sglang'
dest=repo/'research/workspace_history_20261207'
keep_ext={'.py','.cpp','.h','.hpp','.inc','.sh','.md','.json','.jsonl','.csv','.txt','.tex','.pdf','.yaml','.yml','.png','.ninja'}
sources=[p for p in root.iterdir() if p.name not in {'sglang','.cache','amx-server-cfg.txt'}]
sources += [p for p in (root/'.cache').iterdir() if p.is_file()]
records=[]
for base in sources:
 files=[base] if base.is_file() else [p for p in base.rglob('*') if p.is_file()]
 for p in files:
  if p.suffix.lower() not in keep_ext or '.git' in p.parts or '__pycache__' in p.parts:continue
  q=dest/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
  records.append(str(p.relative_to(root)))
ignored=subprocess.check_output(['git','ls-files','--others','--ignored','--exclude-standard','research'],cwd=repo).decode().splitlines()
for rel in ignored:
 p=repo/rel
 if p.is_file() and p.suffix.lower() in keep_ext and '__pycache__' not in p.parts:
  q=dest/'primary_ignored'/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
(dest/'SNAPSHOT.json').write_text(json.dumps({'scope':'Unique loose source/docs/results and ignored text records before workspace cleanup; generated binaries and Python caches excluded','files':records},indent=2)+'\n')
subprocess.run(['git','add','-f','research/workspace_history_20261207'],cwd=repo,check=True)
subprocess.run(['git','commit','-m','Archive loose AMX workspace records before consolidation'],cwd=repo,check=True)
print('Archived',len(records),'loose files')
