"""Audit the writing/plot revision against raw measurements and compiled pages."""
from pathlib import Path
import hashlib, json, math, re, statistics, subprocess
assert Path('/.dockerenv').exists(), 'Run inside Docker'
root=Path('/workspace');r=root/'reports/kda_system';checks=[]
def check(name,condition):
    assert condition,name
    checks.append(name)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
s=json.loads((r/'balanced_summary.json').read_text())
e=json.loads((r/'system_evaluation.json').read_text())
check('completed summaries',s['complete'] and e['complete'])
check('primary plot generator consumes existing primary observations',e['new_benchmarks'] is False)
for path,digest in e['input_hashes'].items():
    check('original plot input '+path,sha(root/path)==digest)
bs=e['baseline_sets']
expected=set(['default:materialized'+str(c) for c in [16,32,64]]+
             ['default:fp32_'+str(c) for c in [16,32,64]]+['default:simd']+
             ['avx512:'+name+str(c) for name in ['direct','materialized'] for c in [16,32,64]])
check('exact outgoing CPU envelope',set(bs['outgoing_CPU_envelope'])==expected and len(bs['outgoing_CPU_envelope'])==13)
check('candidate excluded from outgoing control envelope',not any(v.startswith('default:direct') for v in bs['outgoing_CPU_envelope']))
check('explicit C32 core set',set(bs['core_controls_C32'])=={'default:core_materialized','default:core_simd','avx512:core_materialized','avx512:core_policy'})
check('explicit uncapped layer set',set(bs['layer_controls'])=={'default:materialized16','default:materialized32','default:materialized64','default:simd'})
original={(z['case'],z['cores'],z['heads']):z for z in s['head_shape_rows']}
check('all cells retained',len(e['rows'])==len(original)==160)
ratios=0
for row in e['rows']:
    old=original[row['case'],row['cores'],row['heads']]
    for new,reference in zip(row['replicates'],old['replicates']):
        for key in ['direct64_ms','same_amx_speedup','cpu_speedup','core_speedup']:
            check('raw-derived '+str((row['case'],row['cores'],row['heads'],new['rep'],key)),
                  math.isclose(new[key],reference[key],rel_tol=1e-12))
        ratios+=1
check('480 primary process ratios retained',ratios==480)
check('correct replicated counts',e['counts']=={'native_cells':140,'same_amx_robust':8,'cpu_robust':2})
for row in e['single_process_layer_phase_shares']:
    profile=json.loads((r/'complete_layer'/f'profile_c{row["cores"]}.json').read_text())
    windows=next(z['windows'] for z in profile['rows'] if z['case']=='large_observation')
    for key,value in row['fractions'].items():
        check('mean sequential wall share '+str(row['cores'])+key,
              math.isclose(value,statistics.mean(w[key]/w['whole_split_layer_ms'] for w in windows),rel_tol=1e-12))
    check('phase shares sum to one '+str(row['cores']),math.isclose(sum(row['fractions'].values()),1,abs_tol=1e-12))
check('durable manuscript rendering',(root/'paper/main.tex').read_bytes()==(root/'paper/main.source.tex').read_bytes())
source=(root/'paper/main.tex').read_text();main=source.split('\\appendix')[0]
# Resolve the canonical introduction fragment for the same figure/source checks.
if '\\input{introduction.source}' in main:
    main=main.replace('\\input{introduction.source}',(root/'paper/introduction.source.tex').read_text())
check('historical heatmap removed from main body','balanced_geometry.pdf' not in main)
check('abstract and evaluation fragments in canonical source',all(v in main for v in ['generated/abstract','generated/evaluation_results']))
check('five question-led subsections',len(re.findall(r'\\subsection\{Q[1-5]:',(root/'paper/generated/evaluation_results.tex').read_text()))==5)
for name in ['abstract','evaluation_results']:
    check('resolved numeric prose '+name,'@@' not in (root/'paper/generated'/f'{name}.tex').read_text())
for name in e['figures']:
    check('generated plot '+name,(root/'paper/generated'/f'{name}.pdf').stat().st_size>1000)
text=subprocess.check_output(['pdftotext','-layout',str(root/'paper/main.pdf'),'-'],text=True)
pages=[z for z in text.split('\f') if z.strip()]
page_map={}
figure_labels=['fig:hardware-background','fig:kernel-design','fig:kernel','fig:operand-ablation','fig:scaling']
aux=(root/'paper/main.aux').read_text()
main_figure_numbers=[]
figure_locations={}
for name in figure_labels:
    match=re.search(r'\\newlabel\{'+re.escape(name)+r'\}\{\{(\d+)\}\{(\d+)\}',aux)
    check('compiled figure label '+name,bool(match))
    number,page=map(int,match.groups())
    main_figure_numbers.append(number)
    figure_locations[name]={'number':number,'page':page}
    page_map[f'Figure {number}.']=page
    check('caption on declared page '+name,f'Figure {number}.' in re.sub(r'\s+',' ',pages[page-1]))
reading_text=subprocess.check_output(['pdftotext',str(root/'paper/main.pdf'),'-'],text=True)
reading_pages=[z for z in reading_text.split('\f') if z.strip()]
check('both PDF extraction modes agree on page count',len(reading_pages)==len(pages))
for label in ['8. Conclusion','Complete serving validation remains open.','References']:
    matches=[i+1 for i,page in enumerate(reading_pages) if label in re.sub(r'\s+',' ',page)]
    check('compiled location '+label,bool(matches))
    page_map[label]=matches[0]
check('all five main figure numbers unique',len(set(main_figure_numbers))==len(figure_labels)==5)
check('main figures within eight pages',all(page_map[f'Figure {i}.']<=8 for i in main_figure_numbers))
check('design figure included and referenced','kernel_design_figure.source' in main and 'fig:kernel-design' in (root/'paper/mechanism_model.source.tex').read_text())
design=json.loads((r/'design_comparison/kernel_design_figure.json').read_text())
check('design figure introduces no timing measurements',design['complete'] and design['new_benchmarks'] is False)
check('design generator and source pinned',sha(root/'research/kda_system/design_comparison_figure.py')==design['generator_sha256'] and sha(root/design['gpu_source'])==design['gpu_source_sha256'])
for path,digest in design['outputs'].items():check('design figure hash '+path,sha(root/path)==digest)
check('background figure included and referenced','background_architecture_figure.source' in main and 'fig:hardware-background' in main)
background=json.loads((r/'background_architecture/figure.json').read_text())
check('background figure introduces no timing measurements',background['complete'] and background['new_benchmarks'] is False)
check('background generator and Intel source pinned',sha(root/'research/kda_system/background_architecture_figure.py')==background['generator_sha256'] and sha(root/background['intel_source'])==background['intel_source_sha256'])
check('background hardware facts',background['hardware_facts']=={'AVX512_vector_bits':512,'AMX_palette1_registers':8,'AMX_palette1_bytes':8192,'AMX_max_rows_per_tile':16,'AMX_max_bytes_per_row':64})
background_sources_path=r/'background_architecture/sources.json'
background_sources=json.loads(background_sources_path.read_text())
check('background reference receipt complete and pinned',background_sources['complete'] and sha(background_sources_path)==background['reference_receipt_sha256'])
for path,digest in background_sources['sources'].items():check('background cached reference hash '+path,sha(root/path)==digest)
check('background hardware citations in figure source',all(v in (root/'paper/background_architecture_figure.source.tex').read_text() for v in ['intel_amx','cuda_guide']))
for path,digest in background['outputs'].items():check('background figure hash '+path,sha(root/path)==digest)
check('entire conclusion within eight pages',page_map['8. Conclusion']<=8 and page_map['Complete serving validation remains open.']<=8)
check('question and baseline terms compiled',all(v in text for v in ['CPU envelope','Core-controls','Layer-controls','Q1:','Q2:','Q3:','Q4:','Q5:']))
log=(root/'paper/main.log').read_text()
check('no overflow or unresolved references',not re.search(r'Overfull \\hbox|Overfull \\vbox|Citation .* undefined|There were undefined references|Undefined control sequence',log))
receipt={'complete':True,'new_primary_timing_measurements':False,'separate_posthoc_diagnostic_processes':30,'checks':checks,'check_count':len(checks),'verified_process_ratios':ratios,
         'compiled_pages':len(pages),'page_map':page_map,'main_figure_numbers':main_figure_numbers,'figure_locations':figure_locations,'pdf_sha256':sha(root/'paper/main.pdf'),
         'canonical_source_sha256':sha(root/'paper/main.source.tex'),'plot_manifest_sha256':sha(r/'system_evaluation.json'),
         'scope':'Question-oriented evaluation, exact control memberships, raw-derived ratios, additive sequential phase shares, durable prose and compiled main-body page budget. Visual page review is performed separately.'}
(r/'presentation_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('PRESENTATION AUDIT PASSED',len(checks),'checks; 480 process ratios; main text and figures within 8 pages')
