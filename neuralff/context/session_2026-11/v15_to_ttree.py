"""Convert the v15 fake analyzer's "mu" RNTuple (SKNano 2.0 output) to a TTree, so fakeflavor.skim (uproot,
which cannot read these RNTuples) can skim it unchanged. Layout matches the skim config: <OUT>/<era>_<tag>/<file>.
Only the "mu" dataset is converted (the skim reads nothing else). Every column is kept, types unchanged.
container (ROOT 6.34):  python v15_to_ttree.py <glob of v15 outputs> [<glob> ...]
Other productions: V15_FLAGS=LooseNoSIP V15_TAG=nff24ns python v15_to_ttree.py ...  (default MatchWP / nff24wp)
Trilepton closure (closnff's "clos" RNTuple, read by closure_root --trilepton):
  V15_ANALYZER=closnff V15_TREE=clos V15_FLAGS=MatchWP_OpenJet V15_TAG=closwp python v15_to_ttree.py TTLL_powheg.root
"""
import os, sys, glob, time
import ROOT

ANA, TREE = os.environ.get("V15_ANALYZER", "fake"), os.environ.get("V15_TREE", "mu")
SRC = (f"{os.environ.get('SKNANO_OUTPUT', '/gv0/Users/snuintern2/SKNanoOutput')}/{ANA}/"
       f"{'MakeTree_' if ANA == 'fake' else ''}{os.environ.get('V15_FLAGS', 'MatchWP')}/2024")
OUT = f"{os.environ.get('NEURALFR_BDT', '/data6/Users/snuintern2/BDT')}/fakeflavor/data/v15_ttree/2024_{os.environ.get('V15_TAG', 'nff24wp')}"
os.makedirs(OUT, exist_ok=True)
pats = sys.argv[1:] or ["QCD_Pt-*_MuEnriched.root"]
files = sorted(f for p in pats for f in glob.glob(f"{SRC}/{p}"))
assert files, ("no input", SRC, pats)
for f in files:
    out = f"{OUT}/{os.path.basename(f)}"
    t0 = time.time()
    df = ROOT.RDataFrame(TREE, f)
    cols = [str(c) for c in df.GetColumnNames() if not str(c).startswith(("_collection", "#"))]
    n_in = df.Count()
    opts = ROOT.RDF.RSnapshotOptions(); opts.fMode = "RECREATE"
    snap = df.Snapshot(TREE, out, cols, opts)
    n_out = int(snap.Count().GetValue())
    assert n_out == int(n_in.GetValue()), (f, n_out, n_in.GetValue())
    print(f"{os.path.basename(f):40s} rows {n_out:>10,}  cols {len(cols)}  {time.time() - t0:5.1f}s", flush=True)
print("CONVERT DONE", len(files), "files ->", OUT)
