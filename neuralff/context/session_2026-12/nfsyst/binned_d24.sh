# The binned side of the prompt-normalization (NF) systematic of the 2024 data fake rate (U2 of the nfsyst plan):
# merge the histograms of the D24 production per group, then fake/Tools/fakerate_data_pre.py with the prompt
# normalization varied by +-15% (AN-25-154 L1466-1471). Output: $FAKE_ROOT/2024_data_nf/FR2D_DATA.root (FR,
# FR_PromptUp, FR_PromptDown, FR_AwayJetPt30/60), the NF per path in the log, the plots in .../2024_data_nf/plots.
# The merge copies histograms only: hadd (ROOT 6.34) would also merge the "mu" RNTuples, ~75 GB of MC.
# usage (from anywhere; runs in the el9 container):  bash binned_d24.sh
#   V15_FLAGS=MatchWP_KS_D24B ERA=2024_data_btag bash binned_d24.sh   the D24B production (adds FR_AwayJetPt20/B)
SRC=${SKNANO_OUTPUT:-/gv0/Users/snuintern2/SKNanoOutput}/fake/MakeTree_${V15_FLAGS:-MatchWP_KS_D24}/2024
DST=${FAKE_ROOT:-/data6/Users/snuintern2/fake}/${ERA:-2024_data_nf}
TOOLS=${FAKE_TOOLS:-/data6/Users/snuintern2/fake/Tools}
mkdir -p $DST/plots
singularity exec ${SIF:-/data6/Users/snuintern2/private-el9.sif} bash -c "unset PYTHONHOME PYTHONPATH; export MAMBA_ROOT_PREFIX=/opt/conda
eval \"\$(/opt/conda/bin/micromamba shell hook -s bash)\"; micromamba activate Nano
python - $SRC $DST <<'PY'
import glob, sys
import ROOT
src, dst = sys.argv[1], sys.argv[2]
GROUPS = {'Muon': ['Muon[01]_*.root'], 'DY': ['DYto2Mu_MLL*.root'], 'WJets': ['WtoMuNu_*J.root', 'WtoTauNu_*J.root'],   # FXFX 0J/1J/2J; the MLM WtoLNu_*J (no 0J) is not used
          'TT': ['TTLJ_powheg.root', 'TTLL_powheg.root'], 'ST': ['ST_*.root'],
          'VV': ['WWto2L2Nu.root', 'WZto3LNu.root', 'ZZto4L.root']}

def walk(d, path, acc):
    for k in d.GetListOfKeys():
        cl = ROOT.TClass.GetClass(k.GetClassName())   # the 'mu' RNTuple is no TObject: never ReadObj it
        if not cl or not (cl.InheritsFrom('TDirectory') or cl.InheritsFrom('TH1')):
            continue
        o, p = k.ReadObj(), (path + '/' if path else '') + k.GetName()
        if o.InheritsFrom('TDirectory'):
            walk(o, p, acc)
        else:
            if p in acc:
                acc[p].Add(o)
            else:
                o.SetDirectory(0); acc[p] = o

for g, pats in GROUPS.items():
    files = sorted(f for p in pats for f in glob.glob(f'{src}/{p}'))
    acc = {}
    for f in files:
        tf = ROOT.TFile.Open(f); walk(tf, '', acc); tf.Close()
    out = ROOT.TFile.Open(f'{dst}/{g}.root', 'RECREATE')
    for p, h in acc.items():
        d = out
        for part in (p.split('/')[:-1]):
            d = d.GetDirectory(part) or d.mkdir(part)
        d.cd()
        h.Write(p.rsplit('/', 1)[-1])
    out.Close()
    print(f'{g:6s} {len(files):2d} files -> {len(acc)} histograms', flush=True)
PY
cd $TOOLS && FAKE_ROOT=$(dirname $DST) ERA=$(basename $DST) DATA=Muon PROMPT_SAMPLES=DY,WJets,TT,ST,VV PROMPT_UNC=0.15 \
  PLOT_DIR=$DST/plots python fakerate_data_pre.py" 2>&1 | grep -v '^Info in' | tee $DST/fakerate_data_pre.log
