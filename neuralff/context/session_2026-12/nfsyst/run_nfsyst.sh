# Prompt-normalization (NF) systematic of the 2024 data fake rate, the neural side: for k = 0.85, 1.00, 1.15 (the
# Z-peak normalization of the prompt MC times k, AN-25-154 L1466-1471) the three classifiers of arXiv:2511.06972 Fig. 3,
# then nfsyst_dump.py (sub gate, analytic check, f and delta per cell). Same seed and split for every k.
# usage (venv, BDT root): bash run_nfsyst.sh [gpu]    FR2D=<fakerate_data_pre.py FR2D_DATA.root> adds the U3 gate
cd "${NEURALFR_BDT:-/data6/Users/snuintern2/BDT}"
V=${PYTHON:-.venv-fakeflavor/bin/python}; export CUDA_VISIBLE_DEVICES=${1:-0}
CFG=neuralff/config/nff3_data24.yaml; NT=fakeflavor/data/ntuples_nff24data/data_sub.parquet; M=neuralff/data/models
H=neuralff/context/session_2026-12/nfsyst; mkdir -p $H/logs
set -e
for kk in 100 085 115; do
  k=$(echo "$kk" | sed 's/^\(.\)/\1./')
  for s in subT subL; do
    $V -m neuralff.train --config $CFG --ntuples $NT --target $s --prompt-scale $k --out $M/nff_d24_k${kk}_$s.pt \
      > $H/logs/train_k${kk}_$s.log 2>&1
  done
  $V -m neuralff.train --config $CFG --ntuples $NT --sub-models $M/nff_d24_k${kk}_subT.pt,$M/nff_d24_k${kk}_subL.pt \
    --batch-size 1024 --out $M/nff_d24_k${kk}_ratio.pt > $H/logs/train_k${kk}_ratio.log 2>&1
  grep -h "Test:" $H/logs/train_k${kk}_*.log
done
$V $H/nfsyst_dump.py ${FR2D:+--fr2d $FR2D} > $H/logs/dump.log 2>&1
grep -v INFO $H/logs/dump.log
echo NFSYST_DONE
