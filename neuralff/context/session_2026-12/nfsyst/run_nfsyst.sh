# Prompt-normalization (NF) systematic of the 2024 data fake rate, the neural side: for k = 0.85, 1.00, 1.15 (the
# Z-peak normalization of the prompt MC times k, AN-25-154 L1466-1471) the three classifiers of arXiv:2511.06972 Fig. 3,
# then nfsyst_dump.py (sub gate, analytic check, f and delta per cell). Same seed and split for every k.
# usage (venv, BDT root): bash run_nfsyst.sh [gpuT] [gpuL]    subT and subL train at once, on gpuT and gpuL (default 0
# and gpuT); the ratio classifier runs on gpuT. FR2D=<fakerate_data_pre.py FR2D_DATA.root> adds the U3 gate
cd "${NEURALFR_BDT:-/data6/Users/snuintern2/BDT}"
V=${PYTHON:-.venv-fakeflavor/bin/python}; GT=${1:-0}; GL=${2:-$GT}
CFG=neuralff/config/nff3_data24.yaml; NT=fakeflavor/data/ntuples_nff24data/data_sub.parquet; M=neuralff/data/models
H=neuralff/context/session_2026-12/nfsyst; mkdir -p $H/logs
set -e
for kk in 100 085 115; do
  k=$(echo "$kk" | sed 's/^\(.\)/\1./')
  pids=
  for s in subT subL; do
    g=$GT; [ $s = subL ] && g=$GL
    CUDA_VISIBLE_DEVICES=$g $V -m neuralff.train --config $CFG --ntuples $NT --target $s --prompt-scale $k \
      --out $M/nff_d24_k${kk}_$s.pt > $H/logs/train_k${kk}_$s.log 2>&1 &
    pids="$pids $!"
  done
  for p in $pids; do wait $p; done
  CUDA_VISIBLE_DEVICES=$GT $V -m neuralff.train --config $CFG --ntuples $NT --sub-models $M/nff_d24_k${kk}_subT.pt,$M/nff_d24_k${kk}_subL.pt \
    --batch-size 1024 --out $M/nff_d24_k${kk}_ratio.pt > $H/logs/train_k${kk}_ratio.log 2>&1
  grep -h "Test:" $H/logs/train_k${kk}_*.log
done
$V $H/nfsyst_dump.py ${FR2D:+--fr2d $FR2D} > $H/logs/dump.log 2>&1
grep -v INFO $H/logs/dump.log
echo NFSYST_DONE
