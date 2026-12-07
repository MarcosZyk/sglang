"""Selected C32 cache tuning, with the original flow implementation preserved."""
from pathlib import Path
import hashlib, threading
import torch
ROOT=Path(__file__).resolve().parents[3]
BINARY=ROOT/".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
BINARY_SHA256="e2e8ee20ca64c0fc09f5bd1015ecaaf4ec628524fbf61529f513427e4cc31bee"
CHUNK=32;TUNING=447
_lock=threading.Lock();_loaded=False
def load():
 global _loaded
 if _loaded:return
 with _lock:
  if _loaded:return
  if not Path("/.dockerenv").exists():raise RuntimeError("Run the project inside Docker")
  if hashlib.sha256(BINARY.read_bytes()).hexdigest()!=BINARY_SHA256:raise RuntimeError("Selected numerical binary changed")
  torch.ops.load_library(str(BINARY));_loaded=True
def forward(q,k,v,g,beta,states,indices,cu,*,phase="prefill"):
 """Return (output, state) and commit live states in place.
 The Python scheduling/metadata work is outside the published numerical-core
 timing boundary. Fresh-state reset belongs to the caller, never this function.
 """
 if phase not in ("prefill","decode"):raise ValueError(phase)
 load()
 lengths=(cu[1:]-cu[:-1]).tolist();slots=indices.tolist()
 if phase=="decode" and any(L>1 for L in lengths):raise NotImplementedError("Decode appends at most one token/request")
 positive=[L for L,slot in zip(lengths,slots) if L>0 and slot>=0]
 balanced=bool(phase=="prefill" and positive and len(positive)*q.shape[1]>torch.get_num_threads()
               and max(positive)>=2*min(positive))
 op=torch.ops.kda_cache.balanced if balanced else torch.ops.kda_cache.reference
 # Mode7 uses the same existing SIMD recurrence for <=16 appended tokens;
 # long prefill uses the one global C32 configuration frozen before validation.
 return op(q,k,v,g,beta,states,indices,cu,CHUNK,7 if phase=="prefill" else 2,TUNING)
