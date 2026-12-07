"""Numerical validation for the same-pointer stride experiment, outside timing."""
from common_layout import *
assert not (O/"VALIDATION_LAYOUT_PROBE.json").exists()
torch,trace,receipt,cpus=setup_layout(64)
rows=[]
for C in [32,64,128]:
 for nonzero in [False,True]:
  w=layout_case(torch,trace,C,nonzero)
  rows.append(dict(chunk=C,nonzero_incoming_projection=nonzero,pointers=w["pointers"],validation=validate_layout_case(torch,w)))
  print("LAYOUT VALIDATED",C,nonzero,rows[-1]["validation"]["independent_FP64_triangular_solve"],flush=True)
from balanced_affinity import verify
record=dict(complete=True,environment=receipt,final_affinity=verify(64,cpus),rows=rows,
 same_pointer_checks=sum(len(r["validation"]["checks"]) for r in rows),independent_FP64_checks=len(rows),
 scope="Identical trained operands and same aligned backing memory for all strides/panels; arithmetic-order equivalence plus independent FP64 triangular reference. Phase validation, not full operator or model validation.")
write(O/"VALIDATION_LAYOUT_PROBE.json",record);print("LAYOUT VALIDATION COMPLETE",record["same_pointer_checks"],record["independent_FP64_checks"],flush=True)
