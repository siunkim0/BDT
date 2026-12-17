"""U2 gate of the b-tag systematic: is the D24B production the D24 one plus the new variants? Per file of D24B:
  histograms  every D24 histogram is bin-identical in D24B (contents and errors), CutFlow_1Mu aside: its away-jet bin
              now counts an away jet above 20 GeV. Lists the new directories (AwayJetB, AwayJetPt20).
  tree        the rows with ev_hasAway30 are as many as the D24 rows; reports the share of away-40 rows with a
              UParT-tagged away jet. The byte-level row identity is checked after the skim (btag_dump.py --check-d24).
container (ROOT >= 6.34):  python neuralff/context/session_2026-12/btagsyst/check_d24b.py [glob]"""
import fnmatch
import os
import sys

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
BASE = os.environ.get("SKNANO_OUTPUT", "/gv0/Users/snuintern2/SKNanoOutput") + "/fake/MakeTree_MatchWP_KS_{}/2024"
pattern = sys.argv[1] if len(sys.argv) > 1 else "*.root"
OLD, NEW = BASE.format("D24"), BASE.format("D24B")


def hists(f):
    acc = {}

    def walk(d, path):
        for k in d.GetListOfKeys():
            cl = ROOT.TClass.GetClass(k.GetClassName())   # the "mu" RNTuple is no TObject: never ReadObj it
            if not cl or not (cl.InheritsFrom("TDirectory") or cl.InheritsFrom("TH1")):
                continue
            p = (path + "/" if path else "") + k.GetName()
            if cl.InheritsFrom("TDirectory"):
                walk(k.ReadObj(), p)
            else:
                h = k.ReadObj()
                acc[p] = np.array([[h.GetBinContent(i), h.GetBinError(i)] for i in range(h.GetNcells())])
    walk(f, "")
    return acc


bad = 0
for name in sorted(f for f in os.listdir(NEW) if fnmatch.fnmatch(f, pattern) and f.endswith(".root")):
    fo, fn = ROOT.TFile.Open(f"{OLD}/{name}"), ROOT.TFile.Open(f"{NEW}/{name}")
    ho, hn = hists(fo), hists(fn)
    fo.Close(); fn.Close()
    differ = [p for p in ho if p != "CutFlow_1Mu" and (p not in hn or ho[p].shape != hn[p].shape
                                                     or not np.array_equal(ho[p], hn[p]))]
    new_dirs = sorted({"/".join(p.split("/")[:3]) for p in set(hn) - set(ho)})
    n_old = ROOT.RDataFrame("mu", f"{OLD}/{name}").Count().GetValue()
    dn = ROOT.RDataFrame("mu", f"{NEW}/{name}")
    n30, n40 = dn.Filter("ev_hasAway30").Count(), dn.Filter("ev_hasAway40").Count()
    nb = dn.Filter("ev_hasAway40 && ev_nawayjetb40 > 0").Count()
    ok = not differ and n30.GetValue() == n_old and len(new_dirs) == 4
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name:32s} hists {len(ho):4d} same, differ {len(differ)} | rows D24 {n_old:10d} "
          f"D24B away30 {n30.GetValue():10d} | tagged away40 {nb.GetValue() / max(n40.GetValue(), 1):.3f} | new {new_dirs}",
          flush=True)
    for p in differ[:5]:
        print("     differs:", p)
print("CHECK_D24B", "PASS" if not bad else f"FAIL ({bad} files)")
sys.exit(1 if bad else 0)
