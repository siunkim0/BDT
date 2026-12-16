# 2024 case-2 closure, every venv pass, after the three models exist (train_split.sh <gpu> qcd24wp:sv3 qcd24wp:paper5
# qcd24wp:sv1): npz dumps -> per-folder npz, closure bars and flavour split. The ROOT pass follows in the container:
# python neuralff/context/session_2026-11/draw_r24.py. PYTHON = the venv interpreter.
cd "${NEURALFR_BDT:-/data6/Users/snuintern2/BDT}"
V=${PYTHON:-.venv-fakeflavor/bin/python}; S=neuralff/context/session_2026-11
T=${R24TAG:-}   # "" = the MakeTree_MatchWP_KS production; e8 = MakeTree_MatchWP_KS_ElSIP8 (veto electron |SIP3D| < 8); mr, mra, e8mr, e8mra: see dump_idcase.py
$V $S/dump_idcase.py r24${T}_full r24${T}_paper5 r24${T}_sv1
$V $S/figs_idcase.py run2024${T}_case2_full run2024${T}_case2_full_sv1
OUT=neuralff/plots/idcase/run2024${T}_case2_full/paper5
for r in qcd1L tt1L DY1L; do
  mkdir -p $OUT/$r && cp neuralff/plots/idcase/_raw/r24${T}_paper5/$r/2024.npz $OUT/$r/2024.npz
  MPLCONFIGDIR=${TMPDIR:-/tmp}/neuralff-mpl $V -m neuralff.closure_root --bars --only-arms flat,sv3,paper5 \
      --npz $OUT/$r/2024.npz --out $OUT/$r/2024
done
echo CHAIN_R24_DONE
