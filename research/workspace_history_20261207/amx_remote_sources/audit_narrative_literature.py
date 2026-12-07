"""Check the revised paper, literature inventory and preserved experiment receipts."""
from pathlib import Path
import datetime,hashlib,json,re,subprocess
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');PAPER=ROOT/'paper';OUT=ROOT/'reports/kda_system/narrative_literature_20261106'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pages(p): return [x for x in subprocess.check_output(['pdftotext','-layout',str(p),'-'],text=True).split('\f') if x.strip()]
def bibkeys(s): return re.findall(r'@\w+\s*\{\s*([^,\s]+)',s)
bib=(PAPER/'references.bib').read_text();keys=bibkeys(bib);oldkeys=bibkeys((OUT/'before/references.bib').read_text())
assert len(set(keys))==len(keys)
aux=(PAPER/'main.aux').read_text()
cited=set(k.strip() for group in re.findall(r'\\citation\{([^}]+)\}',aux) for k in group.split(','))
assert not (cited-set(keys)),cited-set(keys)
assert '2102.11101' not in bib
assert 'https://proceedings.mlr.press/v139/schlag21a.html' in bib
assert (PAPER/'main.tex').read_text()==(PAPER/'main.source.tex').read_text()
assert (PAPER/'generated/abstract.tex').read_text().strip()==(PAPER/'abstract.source.tex').read_text().strip()
log=(PAPER/'main.log').read_text()
assert not re.search(r'Citation .* undefined|There were undefined references|Undefined control sequence|Overfull',log)
pg=pages(PAPER/'main.pdf')
refpage=next(i+1 for i,p in enumerate(pg) if 'References' in p)
appendixpage=next(i+1 for i,p in enumerate(pg) if 'A. Operator Derivation' in p)
figpages={str(n):[i+1 for i,p in enumerate(pg) if f'Figure {n}.' in p] for n in range(1,7)}
assert all(v and max(v)<=8 for v in figpages.values()),figpages
assert '8. Conclusion' in pg[7] and refpage<=8

previous=json.loads((ROOT/'reports/kda_system/compact_evaluation_20261106/revision_manifest.json').read_text())
checks={}
for name,receipt in previous['live_kernel_and_plugin_checks'].items():
 checks[name]={'expected':receipt['actual'],'actual':sha(ROOT/name)}
 checks[name]['match']=checks[name]['expected']==checks[name]['actual']
 assert checks[name]['match'],name
unchanged=['paper/evaluation_results.source.tex','paper/servegen_evaluation.source.tex','research/kda_system/compact_evaluation_figures.py','research/kda_system/servegen_scope.py','research/kda_system/servegen_eval_run.py','research/kda_system/servegen_eval_report.py','research/kda_system/servegen_paper_build.py']
for name in unchanged: assert sha(ROOT/name)==previous['source_sha256'][name],name
assert sha(ROOT/'reports/kda_system/optimality/summary.json')==previous['primary_summary_sha256']
assert sha(ROOT/'reports/servegen_evaluation/plan.json')==previous['original_plan_sha256']
assert sha(ROOT/'reports/servegen_evaluation/compact_scope.json')==previous['compact_scope_sha256']
assert sha(PAPER/'servegen_protocol.pdf')==previous['protocol_sha256']
figreceipt=json.loads((ROOT/'reports/kda_system/compact_evaluation_20261106/figures.json').read_text())
assert figreceipt['policy_sha256']==previous['primary_policy_sha256']

sources={}
for p in sorted((OUT/'sources').glob('*')):
 if p.suffix in {'.pdf','.txt'}:
  sources[str(p.relative_to(ROOT))]={'bytes':p.stat().st_size,'sha256':sha(p),'excluded':p.stem in {'fastweights','fastweights_opening'}}
primary_map={
 'fastweights':('sources/fastweights_correct.txt','Opening and delta-rule mechanism sections; correct PMLR paper'),
 'flashattention4':('sources/flashattention4.txt','Pages1–4 architecture and design motivation'),
 'goto_gemm':('sources/goto_gemm_mechanisms.txt','Packing and cache-blocking mechanisms'),
 'nomad':('sources/nomad_mechanisms.txt','Opening and CPU algorithm/SIMD mechanisms'),
 'flashinfer':('sources/flashinfer_mechanisms.txt','Opening and GPU layout/scheduling mechanisms')}
for key in ['gla','gated_delta','delta_parallel','kimi_linear','flashattention2','flashattention3','cacpu','sme','sparamx','damp']:
 primary_map[key]=(f'sources/{key}_mechanisms.txt','Opening and targeted algorithm/architecture mechanisms')
for key in ['vllm','sglang_paper','sarathi','distserve','mooncake','mamba2']:
 primary_map[key]=(f'sources/{key}_opening.txt','Opening/background sections')
review_records=[]
for key,(path,depth) in primary_map.items():
 p=OUT/path;assert p.exists(),path
 review_records.append({'citation_key':key,'source':str(p.relative_to(ROOT)),'review_depth':depth,'sha256':sha(p)})
external={
 'servegen':('reports/vlm_production_traces/servegen_arxiv_text.txt','Previously retrieved arXiv HTML; workload and generation sections'),
 'chorus':('reports/kda_system/architecture_review/chorus.txt','Full paper; characterization, kernel customization and TP sections'),
 'intel_amx':('reports/kda_system/architecture_review/intel_isa_extensions.txt','Full reference; AMX §3.1'),
 'infamax':('reports/kda_system/architecture_review/infamax_semantic.json','Metadata/abstract only; IEEE full text HTTP418'),
 'fsa':('reports/kda_system/design_comparison/iclr2026.txt','Previously reviewed design/model/evaluation sections')}
for key,(path,depth) in external.items():
 p=ROOT/path;assert p.exists(),path
 review_records.append({'citation_key':key,'source':path,'review_depth':depth,'sha256':sha(p)})
status=json.loads((ROOT/'reports/servegen_evaluation/a3b/campaign_status.json').read_text())
source_names=['paper/main.source.tex','paper/introduction.source.tex','paper/background_motivation.source.tex','paper/mechanism_model.source.tex','paper/abstract.source.tex','paper/compact_appendix.source.tex','paper/references.bib','research/kda_system/LITERATURE.md']
manifest={'complete':True,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'position':'Practical architectural KDA kernel design for AMX','design_elements':['layout-native operand production','dependency-aware state partitioning','model-guided chunk/row selection'],'pdf_pages':len(pg),'body_and_figures_last_page':8,'references_first_page':refpage,'appendix_first_page':appendixpage,'appendix_pages':len(pg)-appendixpage+1,'figure_pages':figpages,'bib_entries_before':len(oldkeys),'bib_entries_after':len(keys),'added_citation_keys':sorted(set(keys)-set(oldkeys)),'cited_entries':len(cited),'missing_citation_keys':[],'layout':{'overfull_lines':[],'undefined':False},'pdf_sha256':sha(PAPER/'main.pdf'),'source_sha256':{name:sha(ROOT/name) for name in source_names},'evidence_sources':review_records,'source_files':sources,'preserved_live_code':checks,'preserved_experimental_sources':unchanged,'primary_summary_sha256':previous['primary_summary_sha256'],'primary_policy_sha256':previous['primary_policy_sha256'],'new_benchmark_measurements':False,'a3b_complete':status['complete'],'a3b_finished_configurations':len(status['configs']),'a3b_active':status.get('active'),'visual_review':'Pending final rendered-page inspection'}
(OUT/'citation_inventory.json').write_text(json.dumps({'utc':manifest['utc'],'bib_entries_before':len(oldkeys),'bib_entries_after':len(keys),'added_keys':manifest['added_citation_keys'],'cited_keys':sorted(cited),'primary_review_records':review_records,'retrieval_limits':['InfAMAX full text unavailable; verified abstract/metadata','Roofline fresh full-text endpoints failed; established model and metadata checked','ServeGen previous arXiv HTML reused after fresh PDF transfer did not finish','Guessed fastweights arXiv ID was unrelated and excluded']},indent=2)+'\n')
(OUT/'revision_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
for page in [1,2,3,4,5,8]:
 subprocess.run(['pdftoppm','-f',str(page),'-l',str(page),'-scale-to','1500','-singlefile','-png',str(PAPER/'main.pdf'),str(OUT/f'page_{page:02d}')],check=True)
print(json.dumps({k:manifest[k] for k in ['pdf_pages','body_and_figures_last_page','references_first_page','appendix_first_page','appendix_pages','bib_entries_before','bib_entries_after','cited_entries','layout','a3b_finished_configurations','a3b_active']},indent=2))
print('Citation, PDF and evidence checks passed. Runtime and experimental sources preserved.')
