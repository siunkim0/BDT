"""Draw btag_dump.py's npz (container, cmsstyle) per away-jet variant, one canvas per |eta| bin, one pooled over |eta|
(_pooled), and x scale (linear, and log as _logx); stat errors of the varied rows:
  <prefix>_delta_*  delta f / f [%] under the variation (AN-25-154 Fig. 52): the binned map and the nominal network
                    projected on the varied rows;
  <prefix>_miss_*   the shift each method misses on the varied rows [%]: the binned map misses all of delta_bin, the
                    network (1 + delta_bin) / (1 + delta_NN) - 1. A network at 0 where the map is off means its inputs
                    carry what the variation selects on.
Prefixes: btag (away jet b-tagged), btag_event, awaypt20, awaypt60 (away-jet pT threshold 20 / 60 GeV).
y is symmetric about 0, one range per figure type from the cells below 50 GeV; larger values are arrows with their
value, and a cell whose nominal or varied binned f is not positive is "No data".
usage (from the BDT root):  python neuralff/context/session_2026-12/btagsyst/btag_draw.py [npz] [outdir] [variant ...]
(default outdir neuralff/plots/syst, one folder per source in it: btag, awaypt, next to nf of nfsyst_draw.py;
default variants: away pt20 pt60)"""
import sys
from pathlib import Path

import numpy as np
import ROOT
import cmsstyle as CMS

H = "neuralff/context/session_2026-12/btagsyst"
d = np.load(sys.argv[1] if len(sys.argv) > 1 else f"{H}/out/awayjet.npz")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "neuralff/plots/syst")
TAGS = sys.argv[3:] or ["away", "pt20", "pt60"]
ROOT.gROOT.SetBatch(True)
CMS.SetEnergy(13.6)
CMS.SetExtraText("")
CMS.SetCmsText("CMS #scale[0.76]{#font[52]{Preliminary}}")
CMS.SetCmsTextFont(62)
CMS.cmsstyle.cms_lumi = "2024, Prescaled"
ptb, etab = d["ptcorr"], d["abseta"]
blue, red, grey = ROOT.TColor.GetColor("#5790fc"), ROOT.TColor.GetColor("#e42536"), ROOT.kGray + 2
# variant: (folder under out, file prefix, label, the rows the missed shift is measured on)
VARIANTS = {"away": ("btag", "btag", "Away jet b-tagged (UParT M)", "b-tagged rows"),
            "event": ("btag", "btag_event", "A jet above 40 GeV b-tagged (UParT M)", "b-tagged rows"),
            "pt20": ("awaypt", "awaypt20", "Away jet p_{T} > 20 GeV", "varied rows"),
            "pt60": ("awaypt", "awaypt60", "Away jet p_{T} > 60 GeV", "varied rows")}
keep = []


def xpos(shift, logx):
    lo, hi = ptb[:-1], ptb[1:]
    if logx:
        return np.exp((np.log(lo) + np.log(hi)) / 2. + shift * (np.log(hi) - np.log(lo)) / 2.)
    return (lo + hi) / 2. + shift * (hi - lo) / 2.


def graph(x, y, ex=None, ey=None):
    ok = np.isfinite(y)
    if not ok.any():
        return None
    z = np.zeros(int(ok.sum()))
    g = ROOT.TGraphAsymmErrors(int(ok.sum()), np.asarray(x[ok], "float64"), np.asarray(y[ok], "float64"),
                               z if ex is None else np.asarray(ex[0][ok], "float64"),
                               z if ex is None else np.asarray(ex[1][ok], "float64"),
                               z if ey is None else np.asarray(ey[ok], "float64"),
                               z if ey is None else np.asarray(ey[ok], "float64"))
    keep.append(g)
    return g


def text(x, y, s, size=0.026, color=ROOT.kBlack, align=22, ndc=False):
    t = ROOT.TLatex(x, y, s); t.SetNDC(ndc); t.SetTextSize(size); t.SetTextColor(color); t.SetTextAlign(align)
    t.Draw(); keep.append(t)


def yrange(vals):
    """Symmetric half-range: 1.4 x the largest finite |value|, rounded up to 10/25/50/100/..., capped at 300 %."""
    m = max([np.nanmax(np.abs(v)) for v in vals if np.isfinite(v).any()] + [5.])
    for r in (10., 25., 50., 100., 150., 200., 300.):
        if 1.4 * m <= r:
            return r
    return 300.


ny = len(etab) - 1
low = ptb[1:] <= 50.
for TAG in TAGS:
    folder, prefix, TAGTXT, rows = VARIANTS[TAG]
    (out / folder).mkdir(parents=True, exist_ok=True)
    # one column per |eta| bin, then the pooled one (pt_* arrays, cells with f_nom > 0 only)
    nodata = np.column_stack([~((d["f_bin_nom"] > 0) & (d[f"{TAG}__f_bin"] > 0)), np.zeros(len(ptb) - 1, dtype=bool)])
    pct = lambda k: np.where(nodata, np.nan, 100. * np.column_stack([d[f"{TAG}__{k}"], d[f"{TAG}__pt_{k}"]]))
    FIGS = {
        "delta": ("#Deltaf / f [%]",
                  [("Binned", pct("delta_bin"), pct("delta_bin_err"), 20, blue),
                   ("Network", pct("delta_nn"), None, 25, red)]),
        "miss": (f"Shift missed on {rows} [%]",
                 [("Binned map", pct("delta_bin"), pct("delta_bin_err"), 20, blue),
                  ("Network", pct("resid_rel"), pct("resid_rel_err"), 25, red)]),
    }
    for fig, (ytitle, series) in FIGS.items():
        Y = yrange([s[1][low][np.isfinite(s[1][low])] for s in series])
        for logx in (False, True):
            sfx = "_logx" if logx else ""
            for iy in range(ny + 1):
                name = f"{prefix}_{fig}_{'pooled' if iy == ny else f'eta{iy}'}{sfx}"
                c = CMS.cmsCanvas(name, ptb[0], ptb[-1], -Y, Y, "p_{T}^{corr} [GeV]", ytitle,
                                  square=True, iPos=0, extraSpace=0.06)   # CMS label above the frame: points reach the top
                h = CMS.GetcmsCanvasHist(c)
                if logx:
                    c.SetLogx(); h.GetXaxis().SetMoreLogLabels(); h.GetXaxis().SetNoExponent()
                h.GetXaxis().SetTitleOffset(1.15); h.GetYaxis().SetTitleOffset(1.45)
                CMS.cmsDrawLine(ROOT.TLine(ptb[0], 0., ptb[-1], 0.), lcolor=grey, lstyle=ROOT.kDashed, lwidth=2)
                # off-scale points below the range put their arrows and labels at the bottom: the legend and the
                # labels then go to the upper right, otherwise they sit at the bottom (the low-pT points crowd the top)
                down = any((np.isfinite(sr[1][:, iy]) & (sr[1][:, iy] < -Y)).any() for sr in series)
                leg = (CMS.cmsLeg(0.60, 0.66, 0.91, 0.76, textSize=0.030) if down
                       else CMS.cmsLeg(0.19, 0.17, 0.50, 0.27, textSize=0.030))
                for k, (lab, y, ey, mk, col) in enumerate(series):
                    x = xpos(-0.2 if k == 0 else 0.2, logx)
                    y, ey = y[:, iy], None if ey is None else ey[:, iy]
                    off = np.isfinite(y) & (np.abs(y) > Y)
                    g = graph(x, np.where(off, np.nan, y), ex=(x - ptb[:-1], ptb[1:] - x), ey=ey)
                    if g is None:
                        continue
                    CMS.cmsDraw(g, "PZ", marker=mk, msize=1.1, mcolor=col, lcolor=col)
                    leg.AddEntry(g, lab, "PE" if ey is not None else "P")
                    for i in np.flatnonzero(off):
                        s = np.sign(y[i])
                        a = ROOT.TArrow(x[i], s * 0.80 * Y, x[i], s * 0.98 * Y, 0.015, "|>")
                        a.SetLineColor(col); a.SetFillColor(col); a.SetLineWidth(2); a.Draw(); keep.append(a)
                        text(x[i], s * 0.72 * Y, f"{y[i]:+.0f}%".replace("-", "#minus"), color=col,
                             align=32 if k == 0 else 12)   # the two series' labels side by side, never on each other
                for i in np.flatnonzero(nodata[:, iy]):
                    text(xpos(0., logx)[i], 0.10 * Y, "No data", size=0.026, color=grey)
                eta = f"|#eta| < {etab[-1]:g}, pooled" if iy == ny else f"{etab[iy]:g} < |#eta| < {etab[iy + 1]:g}"
                ylab = (0.86, 0.81) if down else (0.25, 0.20)
                text(0.93, ylab[0], eta, size=0.034, align=32, ndc=True)
                text(0.93, ylab[1], TAGTXT, size=0.030, align=32, ndc=True)
                c.RedrawAxis()
                c.SaveAs(str(out / folder / f"{name}.png"))
print("DRAW DONE", out)
