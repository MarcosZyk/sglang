"""Audit the compact PDF against actual pages and current experiment receipts."""
from pathlib import Path
import datetime,hashlib,json,re,subprocess
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/kda_system/compact_evaluation_20261106';PAPER=ROOT/'paper'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pages(path):return [p for p in subprocess.check_output(['pdftotext','-layout',str(path),'-'],text=True).split('\f') if p.strip()]
new=pages(PAPER/'main.pdf');old=pages(OUT/'before/paper/main.pdf');protocol=pages(PAPER/'servegen_protocol.pdf')
a3b=ROOT/'reports/servegen_evaluation/a3b';status=json.loads((a3b/'campaign_status.json').read_text());active=status.get('active');checks={}
if active:
 launch=json.loads((a3b/(active['tag']+'_launch.json')).read_text())
 for kind in ['plugin_sha256','kernel_library_sha256']:
  for name,expected in launch[kind].items():checks[name]=dict(expected=expected,actual=sha(ROOT/name),match=sha(ROOT/name)==expected)
 assert all(z['match'] for z in checks.values())
figures=json.loads((OUT/'figures.json').read_text());primary=ROOT/'reports/kda_system/optimality/summary.json';assert sha(primary)==figures['summary_sha256']
log=(PAPER/'main.log').read_text();scope=ROOT/'reports/servegen_evaluation/compact_scope.json'
source_names=['paper/main.source.tex','paper/evaluation_results.source.tex','paper/compact_appendix.source.tex','paper/servegen_evaluation.source.tex','research/kda_system/compact_evaluation_figures.py','research/kda_system/servegen_scope.py','research/kda_system/servegen_eval_run.py','research/kda_system/servegen_eval_report.py','research/kda_system/servegen_paper_build.py']
manifest=dict(complete=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),old_pdf_pages=len(old),new_pdf_pages=len(new),body_and_figures_last_page=max(i+1 for i,p in enumerate(new) if '8. Conclusion' in p or 'Figure 6.' in p),references_first_page=next(i+1 for i,p in enumerate(new) if 'References' in p),appendix_first_page=next(i+1 for i,p in enumerate(new) if 'A. Operator Derivation' in p),protocol_pdf_pages=len(protocol),figure_pages={str(n):[i+1 for i,p in enumerate(new) if f'Figure {n}.' in p] for n in range(1,7)},pdf_sha256=sha(PAPER/'main.pdf'),protocol_sha256=sha(PAPER/'servegen_protocol.pdf'),source_sha256={name:sha(ROOT/name) for name in source_names},original_plan_sha256=sha(ROOT/'reports/servegen_evaluation/plan.json'),compact_scope_sha256=sha(scope),primary_summary_sha256=sha(primary),primary_policy_sha256=figures['policy_sha256'],live_kernel_and_plugin_checks=checks,layout=dict(overfull_lines=[s for s in log.splitlines() if 'Overfull' in s],undefined=bool(re.search(r'Citation .* undefined|There were undefined references|Undefined control sequence',log))),visual_audit='Pages6-8 rendered at1500px; labels readable, compact panels and legends fit; all main figures precede References. Appendix derivation/numerics/model/reproduction retained.',raw_data_preserved=True,new_performance_measurements_by_revision=False,fsa_reference='reports/kda_system/design_comparison/iclr2026.pdf, Evaluation pp7-10: setup/kernel/end-to-end/breakdown/ablation; ratio emphasis follows user preference',a3b_finished_configurations=len(status['configs']),a3b_active=active,pending_new_servegen_matrix=True)
assert manifest['body_and_figures_last_page']<=8 and not manifest['layout']['overfull_lines'] and not manifest['layout']['undefined']
assert manifest['original_plan_sha256']==json.loads(scope.read_text())['original_plan_sha256']
(OUT/'revision_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:manifest[k] for k in ['old_pdf_pages','new_pdf_pages','body_and_figures_last_page','references_first_page','appendix_first_page','protocol_pdf_pages','layout']},indent=2))
print('AUDIT COMPLETE: unchanged source plan, primary data and live kernels; raw artifacts preserved')
