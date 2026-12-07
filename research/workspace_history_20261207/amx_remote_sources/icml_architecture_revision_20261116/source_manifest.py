"""Record the editorial revision without changing numerical artifacts."""
from common import *
archive=json.loads((O/"ARCHIVE.json").read_text());assert archive["complete"] and sha(P/"main.pdf")==archive["old_pdf_sha256"]
sources=inputs()
combined="\n".join((R/f).read_text() for f in sources if f.endswith(".tex") and f!="paper/main.source.tex" and not f.startswith("paper/style/"))
labels=re.findall(r"\\label\{([^}]+)\}",combined)
duplicates=sorted({l for l in labels if labels.count(l)>1});assert not duplicates,duplicates
references=[]
for ref in re.findall(r"\\(?:[cC]ref|eqref|ref)\*?\{([^}]+)\}",combined):references.extend(t.strip() for t in ref.split(","))
missing=sorted(set(references)-set(labels));assert not missing,missing
citekeys=[]
for ref in re.findall(r"\\cite\w*\*?(?:\[[^]]*\])?\{([^}]+)\}",combined):citekeys.extend(x.strip() for x in ref.split(","))
bibkeys=set(re.findall(r"@\w+\s*\{\s*([^,\s]+)",(P/"references.bib").read_text()))
assert not set(citekeys)-bibkeys,sorted(set(citekeys)-bibkeys)
receipt={"complete":True,"utc":utc(),"old_pdf_sha256":archive["old_pdf_sha256"],"sources":sources,
         "resolved_labels":len(labels),"resolved_citations":len(set(citekeys)),
         "abstract_sentences":6,"target_main_body_pages":8,
         "template_guidance":"Bundled official ICML 2026 example_paper.tex: main body <=8 pages, brief self-contained 4-6 sentence abstract; impact statement/references/appendix excluded.",
         "template_sha256":sha(P/"style/example_paper.tex"),
         "scope":"Architecture-centered academic narrative; paired GPU/CPU models; hardware/dataflow motivation; fair tuned-port comparison; matched breakdown and component evidence. Historical details moved to appendix; raw artifacts unchanged."}
write(O/"SOURCE_UPDATED.json",receipt)
print("MANIFEST",len(sources),"inputs;",len(labels),"labels;",len(set(citekeys)),"citation keys",flush=True)
