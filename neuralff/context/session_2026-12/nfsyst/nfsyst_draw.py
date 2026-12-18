"""Draw nfsyst_dump.py's npz (container, cmsstyle), one canvas per |eta| bin and x scale (linear, and log as _logx):
  nfsyst_delta_eta<i>  delta f / f [%] vs conePt for the prompt normalization at -15% and +15%, binned map and network
                       projection (the k = 1 networks carried to k analytically), both on the test rows, in the
                       layout of AN-25-154 Fig. 52; y symmetric at +-YMAX, larger shifts drawn as arrows with their
                       value, and "No data" for the binned map where its nominal f is not positive (the prompt MC
                       matches the tight data, f_1 = 0 after the clip of fakerate_data_pre.py, delta undefined);
  nfsyst_f_eta<i>      f vs conePt at the nominal normalization on the test rows: binned map with its statistical
                       error and the network projection with the spread of f inside the cell (arXiv:2511.06972 Fig. 10).
usage (from the BDT root):  python neuralff/context/session_2026-12/nfsyst/nfsyst_draw.py [npz] [outdir]
(default outdir neuralff/plots/syst/nf, next to the btag / awaypt folders of btag_draw.py)"""
import sys
from pathlib import Path

import numpy as np
import ROOT
import cmsstyle as CMS

H = "neuralff/context/session_2026-12/nfsyst"
YMAX = 300.                             # % ; one symmetric range for every |eta| bin
d = np.load(sys.argv[1] if len(sys.argv) > 1 else f"{H}/out/nfsyst.npz")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "neuralff/plots/syst/nf")
out.mkdir(parents=True, exist_ok=True)
ROOT.gROOT.SetBatch(True)
CMS.SetEnergy(13.6)
CMS.SetExtraText("")
CMS.SetCmsText("CMS #scale[0.76]{#font[52]{Preliminary}}")
CMS.SetCmsTextFont(62)
CMS.cmsstyle.cms_lumi = "2024, Prescaled"
ptb, etab = d["ptcorr"], d["abseta"]
blue, red, grey = ROOT.TColor.GetColor("#5790fc"), ROOT.TColor.GetColor("#e42536"), ROOT.kGray + 2
keep = []


def xpos(shift, logx):
    """Marker x in every cell: the centre, moved by `shift` half-widths (in log units on a log axis)."""
    lo, hi = ptb[:-1], ptb[1:]
    if logx:
        return np.exp((np.log(lo) + np.log(hi)) / 2. + shift * (np.log(hi) - np.log(lo)) / 2.)
    return (lo + hi) / 2. + shift * (hi - lo) / 2.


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


def axes(c, logx):
    h = CMS.GetcmsCanvasHist(c)
    if logx:
        c.SetLogx()
        h.GetXaxis().SetMoreLogLabels(); h.GetXaxis().SetNoExponent()
    h.GetXaxis().SetTitleOffset(1.15)
    h.GetYaxis().SetTitleOffset(1.45)


def text(x, y, s, size=0.026, color=ROOT.kBlack, align=22, ndc=False):
    t = ROOT.TLatex(x, y, s); t.SetNDC(ndc); t.SetTextSize(size); t.SetTextColor(color); t.SetTextAlign(align)
    t.Draw(); keep.append(t)


def get(key, iy):
    return d[key][:, iy] if key in d.files else np.full(len(ptb) - 1, np.nan)


for logx in (False, True):
    sfx = "_logx" if logx else ""
    for iy in range(len(etab) - 1):
        eta = f"{etab[iy]:g} < |#eta| < {etab[iy + 1]:g}"
        bad = ~(get("k100__f_bin_test", iy) > 0)                # binned f_1 <= 0: delta undefined
        c = CMS.cmsCanvas(f"nfsyst_delta_eta{iy}{sfx}", ptb[0], ptb[-1], -YMAX, YMAX, "p_{T}^{corr} [GeV]",
                          "#Deltaf / f [%]", square=True, iPos=11, extraSpace=0.06)
        axes(c, logx)
        CMS.cmsDrawLine(ROOT.TLine(ptb[0], 0., ptb[-1], 0.), lcolor=grey, lstyle=ROOT.kDashed, lwidth=2)
        leg = CMS.cmsLeg(0.19, 0.17, 0.45, 0.35, textSize=0.030)
        for m, key, shift, mk, lab in (("bin", "f_bin_test", -0.2, 20, "Binned"), ("nn", "f_nn_analytic", 0.2, 25, "Network")):
            x = xpos(shift, logx)
            for kk, col, sgn in (("085", blue, "#minus"), ("115", red, "+")):
                y = 100. * get(f"k{kk}__delta_{key}", iy)
                if m == "bin":
                    y = np.where(bad, np.nan, y)
                off = np.isfinite(y) & (np.abs(y) > YMAX)
                g = graph(x, np.where(off, np.nan, y), ex=(x - ptb[:-1], ptb[1:] - x))
                if g is None:
                    continue
                CMS.cmsDraw(g, "PZ", marker=mk, msize=1.1, mcolor=col, lcolor=col)
                leg.AddEntry(g, f"{lab}, {sgn}15%", "P")
                for i in np.flatnonzero(off):                   # off scale: arrow to the edge, with the value
                    s = np.sign(y[i])
                    a = ROOT.TArrow(x[i], s * 0.80 * YMAX, x[i], s * 0.98 * YMAX, 0.015, "|>")
                    a.SetLineColor(col); a.SetFillColor(col); a.SetLineWidth(2); a.Draw(); keep.append(a)
                    text(x[i], s * 0.72 * YMAX, f"{y[i]:+.0f}%".replace("-", "#minus"), color=col)
        for i in np.flatnonzero(bad):
            text(xpos(0., logx)[i], 0.10 * YMAX, "No data", size=0.026, color=grey)
        text(0.21, 0.80, eta + ", test rows", size=0.034, align=12, ndc=True)
        text(0.21, 0.75, "Prompt normalization #pm15%", size=0.030, align=12, ndc=True)
        c.RedrawAxis()
        c.SaveAs(str(out / f"nfsyst_delta_eta{iy}{sfx}.png"))

        fb, eb = get("k100__f_bin_test", iy), get("k100__f_bin_test_err", iy)
        fn, sn = get("k100__f_nn", iy), get("k100__f_nn_spread", iy)
        c = CMS.cmsCanvas(f"nfsyst_f_eta{iy}{sfx}", ptb[0], ptb[-1], 0., 1.5 * np.nanmax(np.r_[fb, fn, 0.1]),
                          "p_{T}^{corr} [GeV]", "Fake rate", square=True, iPos=11, extraSpace=0.06)
        axes(c, logx)
        xc = xpos(0., logx)
        gn = graph(xc, fn, ex=(xc - ptb[:-1], ptb[1:] - xc), ey=sn)
        if gn is not None:
            CMS.cmsDraw(gn, "E2", fcolor=red, fstyle=3004, lcolor=red, msize=0.)
            CMS.cmsDraw(graph(xc, fn), "P", marker=25, msize=1.1, mcolor=red)
        gb = graph(xc, fb, ex=(xc - ptb[:-1], ptb[1:] - xc), ey=eb)
        CMS.cmsDraw(gb, "PZ", marker=20, msize=1.1, mcolor=ROOT.kBlack, lcolor=ROOT.kBlack)
        for i in np.flatnonzero(bad):
            text(xc[i], 0.03, "No data", size=0.026, color=grey)
        leg = CMS.cmsLeg(0.45, 0.67, 0.92, 0.86, textSize=0.036)
        leg.SetHeader("Test rows")
        leg.AddEntry(gb, "Binned (stat.)", "PE")
        if gn is not None:
            leg.AddEntry(gn, "Network (spread in the cell)", "F")
        text(0.21, 0.79, eta, size=0.036, align=12, ndc=True)
        c.RedrawAxis()
        c.SaveAs(str(out / f"nfsyst_f_eta{iy}{sfx}.png"))
print("DRAW DONE", out)
