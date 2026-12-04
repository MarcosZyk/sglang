"""Separate native namespace for pinned value teams with shared preparation."""
from common import ROOT,HERE,env_for,exact,sha
import common,json
def setup(n):
 torch,workers,old,manifest=common.setup(n)
 build=ROOT/".cache/torch_extensions/kda_budget_team_20261204"
 receipt=json.loads((build/"receipt.json").read_text())
 assert sha(build/"kda_budget_team_20261204.so")==receipt["binary_sha256"]
 torch.ops.load_library(str(build/"kda_budget_team_20261204.so"))
 return torch,workers,receipt,manifest
def call(torch,vals,name,W=8,profile=False):
 if name=="team_shared":return torch.ops.kda_budget_team.forward(*vals,4,W,profile)
 return common.call(torch,vals,name,W,profile)
