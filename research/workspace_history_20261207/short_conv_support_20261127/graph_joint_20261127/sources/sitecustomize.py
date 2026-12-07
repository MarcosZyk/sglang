"""Opt-in, process-local CPU KDA bridge for full SGLang serving experiments."""
import os
if os.environ.get('AMX_KIMI_CPU_PLUGIN')=='1':
 from pathlib import Path
 import sys
 sys.path.insert(0,'/workspace/research/kda_system')
 sys.path.insert(0,str(Path(__file__).parent))
 import kda_runtime
 kda_runtime.install()
 import fp32_conv
 fp32_conv.install()
 import torch
 from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
 _original_norm=FusedRMSNormGated.forward
 def _cpu_sigmoid_norm(self,x,g,residual=None,prenorm=False,residual_in_fp32=False):
  if x.device.type!='cpu' or self.activation!='sigmoid':
   return _original_norm(self,x,g,residual,prenorm,residual_in_fp32)
  if residual is not None or prenorm or residual_in_fp32:
   raise NotImplementedError('Kimi CPU sigmoid norm supports ordinary inference only')
  normalized=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)
  if self.weight is not None:normalized=normalized*self.weight.float()
  if self.bias is not None:normalized=normalized+self.bias.float()
  return (normalized*g.float().sigmoid()).to(x.dtype)
 FusedRMSNormGated.forward=_cpu_sigmoid_norm
 print('AMX KIMI CPU bridge installed: canonical-state KDA, FP32 convolution, sigmoid RMS norm',flush=True)

 if os.environ.get('AMX_DIAG_CONTROL'):
  import full_revalidation_runtime
  full_revalidation_runtime.install()
