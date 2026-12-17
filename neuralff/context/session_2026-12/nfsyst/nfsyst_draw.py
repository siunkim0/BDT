"""Draw nfsyst_dump.py's npz (container, cmsstyle), one canvas per |eta| bin:
  nfsyst_delta_eta<i>  delta f / f [%] vs conePt for the prompt normalization at -15% and +15%, binned map (all rows)
                       and network projection (test split, the k = 1 networks carried to k analytically), in the
                       layout of AN-25-154 Fig. 52;
  nfsyst_f_eta<i>      f vs conePt at the nominal normalization: binned map with its statistical error and the
                       network projection with the spread of f inside the cell (arXiv:2511.06972 Fig. 10).
usage (from the BDT root):  python neuralff/context/session_2026-12/nfsyst/nfsyst_draw.py [npz] [outdir]"""
import sys
from pathlib import Path

import numpy as np
import ROOT
import cmsstyle as CMS

H = "neuralff/context/session_2026-12/nfsyst"
d = np.load(sys.argv[1] if len(sys.argv) > 1 else f"{H}/out/nfsyst.npz")
out = Path(sys.argv[2] if len(sys.argv) > 2 else f"{H}/out")
out.mkdir(parents=True, exist_ok=True)
ROOT.gROOT.SetBatch(True)
CMS.SetEnergy(13.6)
CMS.SetExtraText("")
CMS.SetCmsText("CMS #scale[0.76]{#font[52]{Preliminary}}")
CMS.SetCmsTextFont(62)
CMS.cmsstyle.cms_lumi = "2024, Prescaled"
ptb, etab = d["ptcorr"], d["abseta"]
xc, xw = np.sqrt(ptb[:-1] * ptb[1:]), np.diff(ptb) / 2.
blue, red, grey = ROOT.TColor.GetColor("#5790fc"), ROOT.TColor.GetColor("#e42536"), ROOT.kGray + 2
keep = []


def graph(x, y, ex=None, ey=None):
    ok = np.isfinite(y)
    if not ok.any():                    # a k whose models are missing
        return None
    z = np.zeros(int(ok.sum()))
    g = ROOT.TGraphAsymmErrors(int(ok.sum()), np.asarray(x[ok], "float64"), np.asarray(y[ok], "float64"),
                               z if ex is None else np.asarray(ex[0][ok], "float64"),
                               z if ex is None else np.asarray(ex[1][ok], "float64"),
                               z if ey is None else np.asarray(ey[ok], "float64"),
                               z if ey is None else np.asarray(ey[ok], "float64"))
    keep.append(g)
    return g


def axes(c):
    c.SetLogx()
    h = CMS.GetcmsCanvasHist(c)
    h.GetXaxis().SetMoreLogLabels(); h.GetXaxis().SetNoExponent(); h.GetXaxis().SetTitleOffset(1.15)
    h.GetYaxis().SetTitleOffset(1.45)


def get(key, iy):
    return d[key][:, iy] if key in d.files else np.full(len(xc), np.nan)


for iy in range(len(etab) - 1):
    eta = f"{etab[iy]:g} < |#eta| < {etab[iy + 1]:g}"
    dl = {(m, kk): 100. * get(f"k{kk}__delta_{x}", iy) for m, x in (("bin", "f_bin_all"), ("nn", "f_nn_analytic"))
          for kk in ("085", "115")}
    ymax = min(150., 1.3 * max([np.nanmax(np.abs(v)) for v in dl.values() if np.isfinite(v).any()] + [1.]))
    c = CMS.cmsCanvas(f"nfsyst_delta_eta{iy}", ptb[0], ptb[-1], -ymax, 1.6 * ymax, "p_{T}^{corr} [GeV]",
                      "#Deltaf / f [%]", square=True, iPos=11, extraSpace=0.06)
    axes(c)
    CMS.cmsDrawLine(ROOT.TLine(ptb[0], 0., ptb[-1], 0.), lcolor=grey, lstyle=ROOT.kDashed, lwidth=2)
    leg = CMS.cmsLeg(0.40, 0.66, 0.92, 0.86, textSize=0.034)
    for m, shift, mk, lab in (("bin", 0.96, 20, "Binned"), ("nn", 1.04, 25, "Network")):
        for kk, col, sgn in (("085", blue, "-"), ("115", red, "+")):
            g = graph(xc * shift, dl[(m, kk)], ex=(xc * shift - ptb[:-1], ptb[1:] - xc * shift))
            if g is None:
                continue
            CMS.cmsDraw(g, "PZ", marker=mk, msize=1.1, mcolor=col, lcolor=col)
            leg.AddEntry(g, f"{lab}, prompt norm. {sgn}15%", "P")
    lat = ROOT.TLatex(); lat.SetNDC(); lat.SetTextSize(0.036); lat.DrawLatex(0.48, 0.60, eta); keep.append(lat)
    c.RedrawAxis(); c.SaveAs(str(out / f"nfsyst_delta_eta{iy}.png")); c.SaveAs(str(out / f"nfsyst_delta_eta{iy}.pdf"))

    fb, eb = get("k100__f_bin_all", iy), get("k100__f_bin_all_err", iy)
    fn, sn = get("k100__f_nn", iy), get("k100__f_nn_spread", iy)
    c = CMS.cmsCanvas(f"nfsyst_f_eta{iy}", ptb[0], ptb[-1], 0., 1.5 * np.nanmax(np.r_[fb, fn, 0.1]),
                      "p_{T}^{corr} [GeV]", "Fake rate", square=True, iPos=11, extraSpace=0.06)
    axes(c)
    gn = graph(xc, fn, ex=(xc - ptb[:-1], ptb[1:] - xc), ey=sn)
    if gn is not None:
        CMS.cmsDraw(gn, "E2", fcolor=red, fstyle=3004, lcolor=red, msize=0.)
        gn.SetFillColor(red)
        CMS.cmsDraw(graph(xc, fn), "P", marker=25, msize=1.1, mcolor=red)
    gb = graph(xc, fb, ex=(xc - ptb[:-1], ptb[1:] - xc), ey=eb)
    CMS.cmsDraw(gb, "PZ", marker=20, msize=1.1, mcolor=ROOT.kBlack, lcolor=ROOT.kBlack)
    leg = CMS.cmsLeg(0.45, 0.72, 0.92, 0.86, textSize=0.036)
    leg.AddEntry(gb, "Binned (stat.)", "PE")
    if gn is not None:
        leg.AddEntry(gn, "Network (spread in the cell)", "F")
    lat = ROOT.TLatex(); lat.SetNDC(); lat.SetTextSize(0.036); lat.DrawLatex(0.48, 0.66, eta); keep.append(lat)
    c.RedrawAxis(); c.SaveAs(str(out / f"nfsyst_f_eta{iy}.png")); c.SaveAs(str(out / f"nfsyst_f_eta{iy}.pdf"))
print("DRAW DONE", out)
