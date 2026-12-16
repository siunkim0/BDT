# usage: bash train_split.sh <gpu> <src:arm> ...   src in qcdsip|qcdsippv|qcdiso|qcd|qcdpf|data|datasip|qcd3ns|qcd3wp|qcd3ni|qcd2ns|qcd2wp|qcd2ni|qcd{3,2}wp{b,c}|qcd24wp|qcd24e8|qcd24mr|qcd24e8mr|qcd24pm (MVA-based ID, MakeTree_PromptMVA)|qcd{3,2}wps{43..46} (seed study: train.seed, cfg_wp_seed<N>.yaml)
#   qcdsippv = Case 3 (SIP3D label, nff_sipwp.yaml) on the nffpv parquet (PV branches)
cd "${NEURALFR_BDT:-/data6/Users/snuintern2/BDT}"
V=${PYTHON:-.venv-fakeflavor/bin/python}
SP=$PWD/neuralff/context/session_2026-11
GPU=$1; shift
for job in "$@"; do
  src=${job%%:*}; arm=${job#*:}
  NT=   # reset per job: a qcdpf/qcdsippv job must not leak its parquet into the next one
  SMP="--sample QCD_MuEnriched"   # data: NO --sample, it is a row filter and would drop the prompt-MC rows
  case $src in data) cfg=neuralff/config/nff_data.yaml; NT=fakeflavor/data/ntuples_nffdata/data_sub.parquet; SMP=;; datasip) cfg=neuralff/config/nff_data_sip.yaml; NT=fakeflavor/data/ntuples_nffdata/data_sub.parquet; SMP=;; qcdsip) cfg=neuralff/config/nff_sipwp.yaml;; qcdsippv) cfg=neuralff/config/nff_sipwp.yaml; NT=fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet;; qcdiso) cfg=neuralff/config/nff_isowp.yaml;; qcd) cfg=neuralff/config/nff.yaml;; qcdpf) cfg=neuralff/config/nff_pfiso.yaml; NT=fakeflavor/data/ntuples_nffj/QCD_MuEnriched.parquet;; qcd3ns) cfg=neuralff/config/nff3_nosip.yaml; NT=fakeflavor/data/ntuples_nff3ns/QCD_MuEnriched.parquet;; qcd3wp) cfg=neuralff/config/nff3_wp.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd3ni) cfg=neuralff/config/nff3_sip.yaml; NT=fakeflavor/data/ntuples_nff3ni/QCD_MuEnriched.parquet;; qcd2ns) cfg=neuralff/config/nff3_nosip.yaml; NT=fakeflavor/data/ntuples_nff2ns/QCD_MuEnriched.parquet;; qcd2wp) cfg=neuralff/config/nff3_wp.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; qcd2ni) cfg=neuralff/config/nff3_sip.yaml; NT=fakeflavor/data/ntuples_nff2ni/QCD_MuEnriched.parquet;; qcd24wp) cfg=neuralff/config/nff3_wp.yaml; NT=fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet;; qcd24e8) cfg=neuralff/config/nff3_wp.yaml; NT=fakeflavor/data/ntuples_nff24e8/QCD_MuEnriched.parquet;; qcd24mr|qcd24e8mr|qcd24pm) cfg=neuralff/config/nff3_wp.yaml; NT=fakeflavor/data/ntuples_${src/qcd/nff}/QCD_MuEnriched.parquet;;qcd3wpb) cfg=neuralff/config/nff3_wp_b.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd3wpc) cfg=neuralff/config/nff3_wp_c.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd2wpb) cfg=neuralff/config/nff3_wp_b.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; qcd2wpc) cfg=neuralff/config/nff3_wp_c.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; qcd3wps43) cfg=$SP/cfg_wp_seed43.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd3wps44) cfg=$SP/cfg_wp_seed44.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd3wps45) cfg=$SP/cfg_wp_seed45.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd3wps46) cfg=$SP/cfg_wp_seed46.yaml; NT=fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet;; qcd2wps43) cfg=$SP/cfg_wp_seed43.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; qcd2wps44) cfg=$SP/cfg_wp_seed44.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; qcd2wps45) cfg=$SP/cfg_wp_seed45.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; qcd2wps46) cfg=$SP/cfg_wp_seed46.yaml; NT=fakeflavor/data/ntuples_nff2wp/QCD_MuEnriched.parquet;; esac
  out=neuralff/data/models/nff_${src}_${arm}.pt
  [ -f $out ] && { echo "[skip] $out"; continue; }
  echo "=== $(date +%H:%M) GPU$GPU $src $arm"
  CUDA_VISIBLE_DEVICES=$GPU $V -m neuralff.train --config $cfg $SMP --feature-set $arm \
      --reg-lambda 0 --ntuples ${NT:-fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet} --out $out \
      > $SP/logs/train_${src}_${arm}.log 2>&1
  echo "    exit=$? $(grep -o 'Test: .*' $SP/logs/train_${src}_${arm}.log | tail -1)"
done
echo QUEUE_DONE
