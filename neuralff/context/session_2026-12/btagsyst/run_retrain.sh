# The away-jet variations of the 2024 data fake rate with RETRAINED networks: per set the three classifiers of
# arXiv:2511.06972 Fig. 3 (subT, subL, ratio) at k = 1, as nfsyst/run_nfsyst.sh does per k, on the away20 parquet with
# the set's rows selected offline. Same config, seed and hash split as nff_d24_k100 (an event is in the same split in
# every model), so btag_dump.py compares any two networks on the same test rows.
#   nom     the nominal rows (away jet > 40 GeV): must reproduce nff_d24_k100 (the training-noise gate at fixed data)
#   away    the away jet b-tagged (UParT M)
#   pt20    an away jet above 20 GeV (every row of the parquet)
#   pt60    an away jet above 60 GeV
#   null16, null35   the nominal rows of a random 16 % / 35 % of the events (the data share of away / pt60): the
#           training noise at the variants' sample size
#   half0, half1     the nominal rows of two disjoint halves of the events: the training noise of a network on N
#           (their difference, free of the bias common to both), scaled to pt20, which contains N
# usage (venv, BDT root): bash run_retrain.sh [gpuT] [gpuL] [set ...]    (default: every set, pt20 last)
cd "${NEURALFR_BDT:-/data6/Users/snuintern2/BDT}"
V=${PYTHON:-.venv-fakeflavor/bin/python}; GT=${1:-0}; GL=${2:-$GT}; shift $(( $# < 2 ? $# : 2 ))
CFG=neuralff/config/nff3_data24.yaml; NT=fakeflavor/data/ntuples_nff24away20/data_sub.parquet; M=neuralff/data/models
H=neuralff/context/session_2026-12/btagsyst; mkdir -p $H/logs
declare -A ROWS=(
  [nom]="--select 'ev_hasAway40 == 1'"
  [away]="--select 'ev_hasAway40 == 1' --select 'ev_nawayjetb40 > 0'"
  [pt20]=""
  [pt60]="--select 'ev_hasAway60 == 1'"
  [null16]="--select 'ev_hasAway40 == 1' --subsample 0.16"
  [null35]="--select 'ev_hasAway40 == 1' --subsample 0.35"
  [half0]="--select 'ev_hasAway40 == 1' --subsample 0:0.5"
  [half1]="--select 'ev_hasAway40 == 1' --subsample 0.5:1"
)
set -e
for s in ${@:-nom away pt60 null16 null35 half0 half1 pt20}; do
  P=$M/nff_d24aw_$s
  pids=
  for t in subT subL; do
    g=$GT; [ $t = subL ] && g=$GL
    eval CUDA_VISIBLE_DEVICES=$g $V -m neuralff.train --config $CFG --ntuples $NT ${ROWS[$s]} --target $t --prompt-scale 1 \
      --out ${P}_$t.pt > $H/logs/train_aw_${s}_$t.log 2>&1 &
    pids="$pids $!"
  done
  for p in $pids; do wait $p; done
  eval CUDA_VISIBLE_DEVICES=$GT $V -m neuralff.train --config $CFG --ntuples $NT ${ROWS[$s]} \
    --sub-models ${P}_subT.pt,${P}_subL.pt --batch-size 1024 --out ${P}_ratio.pt > $H/logs/train_aw_${s}_ratio.log 2>&1
  echo "== $s"; grep -h "Test:" $H/logs/train_aw_${s}_*.log
done
echo RETRAIN_DONE "(then: $V $H/btag_dump.py)"
