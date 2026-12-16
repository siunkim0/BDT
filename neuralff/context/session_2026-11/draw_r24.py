"""ROOT pass (container) for the 2024 case-2 closure, every figure of the three folders in one process:
per-observable panels (--draw-cms --simulation: "CMS Simulation", "MC, Observed/Expected") and the Obs/Exp summaries.
Each folder keeps the arms it was drawn with; tt1L uses the 0.5-1.5 ratio range. Run after dump_idcase.py (r24_full,
r24_paper5, r24_sv1) and the venv --bars pass. -> plots/idcase/run2024_case2_full{,/paper5,_sv1}/
"""
import sys, os
BDT = os.environ.get("NEURALFR_BDT", "/data6/Users/snuintern2/BDT")
sys.path.insert(0, BDT); os.chdir(BDT)
from neuralff import closure_root as C


def run(*a):
    print("$ " + " ".join(a), flush=True); sys.argv = ["closure_root"] + list(a); C.main()


B, RR = "neuralff/plots/idcase", ["--ratio-range", "0.5,1.5"]
T = os.environ.get("R24TAG", "")   # "" = MakeTree_MatchWP_KS; e8 = MakeTree_MatchWP_KS_ElSIP8 (veto electron |SIP3D| < 8); mr, mra, e8mr, e8mra: see dump_idcase.py
# (npz, out, arms, summary extras, the observables of the second summary)
jobs = []
for reg in ("qcd1L", "tt1L", "DY1L"):
    jobs.append((f"{B}/run2024{T}_case2_full/{reg}/2024.npz", f"{B}/run2024{T}_case2_full/{reg}/2024", reg,
                 "flat,neural", [], "mu_pt,mu_conept,mu_eta"))
    jobs.append((f"{B}/run2024{T}_case2_full/paper5/{reg}/2024.npz", f"{B}/run2024{T}_case2_full/paper5/{reg}/2024", reg,
                 "flat,sv3,paper5", ["--legend-arms"], "mu_conept,mu_pt,mu_eta,ev_met,ev_njet40,ev_mt"))
jobs.append((f"{B}/_raw/r24{T}_sv1/tt1L/2024.npz", f"{B}/run2024{T}_case2_full_sv1/tt1L/2024", "tt1L",
             "flat,sv3,sv1", ["--legend-arms"], "mu_pt,mu_conept,mu_eta"))
for npz, out, reg, arms, extra, vars2 in jobs:
    rr = RR if reg == "tt1L" else []
    run("--draw-cms", "--simulation", "--prescaled", "--only-arms", arms, *rr, "--npz", npz, "--out", out)
    run("--summary", *extra, "--only-arms", arms, *rr, "--npz", npz, "--out", out)
    run("--summary", *extra, "--only-arms", arms, "--only-vars", vars2, *rr, "--npz", npz, "--out", out)
print("DRAW_DONE")
