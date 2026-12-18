"""Draw btag_dump.py's npz (container, cmsstyle) per away-jet variant, one canvas per |eta| bin, one pooled over |eta|
(_pooled), and x scale (linear, and log as _logx). Every number is on the test rows, which no network trained on:
  <prefix>_delta_*  delta f / f [%] under the variation (AN-25-154 Fig. 52): the binned map re-measured on the varied
                    rows (bootstrap stat error), the network retrained on them against the nominal network on the
                    nominal rows, and the same shift of a network retrained on a random subsample of N as large as V:
                    the training noise the retrained shift has to beat (for pT > 20, which contains N, two networks
                    on disjoint halves of N against each other, scaled to V's size).
Prefixes: btag (away jet b-tagged), awaypt20, awaypt60 (away-jet pT threshold 20 / 60 GeV).
y is symmetric about 0, from the cells below 50 GeV; larger values are arrows with their value, and a cell whose
nominal or varied binned f is not positive is "No data".
total_{binned,network}_eta*  the summary of the three sources (the style of AN-25-154 Fig. 52), per |eta| bin, log x
                    over the whole range, y from the cells below 50 GeV (a point beyond is an arrow with its value): each variation's delta f / f on the test rows without its stat error (AwayJetPt: pT 20 and
                    60 GeV; HasBJet; PromptNorm: k = 0.85 and 1.15, from nfsyst_dump.py's npz, the network's
                    analytic), and the total, hatched: the envelope of the points, from the lowest to the highest
                    shift of any variation (and 0).
usage (from the BDT root):  python neuralff/context/session_2026-12/btagsyst/btag_draw.py [npz] [outdir] [variant ...]
(default outdir neuralff/plots/syst, one folder per source in it: btag, awaypt, total, next to nf of nfsyst_draw.py;
default variants: away pt20 pt60 total)"""
import sys
from pathlib import Path

import numpy as np
import ROOT
import cmsstyle as CMS

H = "neuralff/context/session_2026-12/btagsyst"
d = np.load(sys.argv[1] if len(sys.argv) > 1 else f"{H}/out/awayjet.npz")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "neuralff/plots/syst")
TAGS = sys.argv[3:] or ["away", "pt20", "pt60", "total"]
ROOT.gROOT.SetBatch(True)
CMS.SetEnergy(13.6)
CMS.SetExtraText("")
CMS.SetCmsText("CMS #scale[0.76]{#font[52]{Preliminary}}")
CMS.SetCmsTextFont(62)
CMS.cmsstyle.cms_lumi = "2024, Prescaled"
ptb, etab = d["ptcorr"], d["abseta"]
blue, red, grey = ROOT.TColor.GetColor("#5790fc"), ROOT.TColor.GetColor("#e42536"), ROOT.kGray + 2
# variant: (folder under out, file prefix, label, the network trained for the noise reference)
VARIANTS = {"away": ("btag", "btag", "Away jet b-tagged (UParT M)", "16% subsample"),
            "pt20": ("awaypt", "awaypt20", "Away jet p_{T} > 20 GeV", "noise (halves)"),
            "pt60": ("awaypt", "awaypt60", "Away jet p_{T} > 60 GeV", "35% subsample")}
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


def width(s, size):
    """NDC width of a TLatex string, estimated: 0.45 x size per printed character (measured 0.41 on these labels)."""
    for a, b in (("#eta", "e"), ("#minus", "-"), ("_{T}", "T"), ("{", ""), ("}", "")):
        s = s.replace(a, b)
    return 0.45 * size * len(s)


def place(c, W, H, boxes):
    """A free spot for a W x H block (NDC) in the frame: the one with the least weight of drawn boxes (x0, x1, y0, y1,
    weight) under it, along the bottom, then the top, then inside, left first. Text on text never reads (the labels
    weigh 10, an arrow with its value 3), a marker under text barely (1), a thin error-bar line does (0.3)."""
    l, r, b, t = c.GetLeftMargin(), c.GetRightMargin(), c.GetBottomMargin(), c.GetTopMargin()
    ys = np.linspace(b + 0.02, 1. - t - 0.02 - H, 7)
    spots = [(x, y) for y in (ys[0], ys[-1], *ys[1:-1]) for x in np.linspace(l + 0.02, 1. - r - 0.02 - W, 13)]
    cost = lambda x, y: sum(wt for x0, x1, y0, y1, wt in boxes if x < x1 and x0 < x + W and y < y1 and y0 < y + H)
    x, y = min(spots, key=lambda p: cost(*p))
    return x, x + W, y, y + H


def ndc(c, logx, Y, x1=ptb[-1]):
    """Data to NDC, x and y, for the frame of c (x from ptb[0] to x1)."""
    l, r, b, t = c.GetLeftMargin(), c.GetRightMargin(), c.GetBottomMargin(), c.GetTopMargin()
    fx = ((lambda x: np.log(np.asarray(x, float) / ptb[0]) / np.log(x1 / ptb[0])) if logx
          else (lambda x: (np.asarray(x, float) - ptb[0]) / (x1 - ptb[0])))
    return (lambda x: l + (1. - l - r) * fx(x)), (lambda y: b + (1. - b - t) * (np.asarray(y, float) + Y) / (2. * Y))


def yrange(vals):
    """Symmetric half-range: 1.4 x the largest finite |value|, rounded up to 10/25/50/100/..., capped at 300 %."""
    m = max([np.nanmax(np.abs(v)) for v in vals if np.isfinite(v).any()] + [5.])
    for r in (10., 25., 50., 100., 150., 200., 300.):
        if 1.4 * m <= r:
            return r
    return 300.


ny = len(etab) - 1
low = ptb[1:] <= 50.
for TAG in [t for t in TAGS if t in VARIANTS]:
    folder, prefix, TAGTXT, noise = VARIANTS[TAG]
    (out / folder).mkdir(parents=True, exist_ok=True)
    # one column per |eta| bin, then the pooled one (pt_* arrays, test-row cells with f_nom > 0 only); f_V(test) > 0 is
    # delta_bin_test > -1
    nodata = np.column_stack([~((d["f_bin_nom_test"] > 0) & (d[f"{TAG}__delta_bin_test"] > -1.)),
                              np.zeros(len(ptb) - 1, dtype=bool)])
    pct = lambda k: np.where(nodata, np.nan, 100. * np.column_stack([d[f"{TAG}__{k}"], d[f"{TAG}__pt_{k}"]]))
    FIGS = {
        "delta": ("#Deltaf / f [%]",
                  [("Binned", pct("delta_bin_test"), pct("delta_bin_test_err"), 20, blue),
                   ("Network, retrained", pct("rt_delta_nn_N"), None, 25, red)]
                  + ([(f"Network, {noise}", pct("noise"), None, 24, grey)] if noise else [])),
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
                X, Yn = ndc(c, logx, Y)
                boxes, entries = [], []   # what is drawn, in NDC, for place()
                for k, (lab, y, ey, mk, col) in enumerate(series):
                    x = xpos((-0.25, 0., 0.25)[k], logx)
                    y, ey = y[:, iy], None if ey is None else ey[:, iy]
                    off = np.isfinite(y) & (np.abs(y) > Y)
                    g = graph(x, np.where(off, np.nan, y), ex=(x - ptb[:-1], ptb[1:] - x), ey=ey)
                    if g is None:
                        continue
                    CMS.cmsDraw(g, "PZ", marker=mk, msize=1.1, mcolor=col, lcolor=col)
                    entries.append((g, lab, "PE" if ey is not None else "P"))
                    e = np.zeros_like(y) if ey is None else np.nan_to_num(ey)
                    for i in np.flatnonzero(np.isfinite(y) & ~off):
                        xm, ym = X(x[i]), Yn(y[i])
                        boxes += [(xm - 0.02, xm + 0.02, ym - 0.02, ym + 0.02, 1.),                          # marker
                                  (X(ptb[i]), X(ptb[i + 1]), ym - 0.005, ym + 0.005, 0.3),                   # x bar
                                  (xm - 0.005, xm + 0.005, Yn(max(y[i] - e[i], -Y)), Yn(min(y[i] + e[i], Y)), 0.3)]
                    for i in np.flatnonzero(off):
                        s = np.sign(y[i])
                        a = ROOT.TArrow(x[i], s * 0.80 * Y, x[i], s * 0.98 * Y, 0.015, "|>")
                        a.SetLineColor(col); a.SetFillColor(col); a.SetLineWidth(2); a.Draw(); keep.append(a)
                        # the series' labels one above the other: the same bin, never on each other
                        text(x[i], s * (0.72, 0.63, 0.54)[k] * Y, f"{y[i]:+.0f}%".replace("-", "#minus"), color=col)
                        boxes.append((X(x[i]) - 0.035, X(x[i]) + 0.035, *sorted((Yn(s * 0.50 * Y), Yn(s * Y))), 3.))
                for i in np.flatnonzero(nodata[:, iy]):
                    xc = X(xpos(0., logx)[i])
                    text(xpos(0., logx)[i], 0.10 * Y, "No data", size=0.026, color=grey)
                    boxes.append((xc - 0.06, xc + 0.06, Yn(0.05 * Y), Yn(0.15 * Y), 3.))
                # the labels first, then the legend around what is drawn and the labels
                eta = (f"|#eta| < {etab[-1]:g}" if iy == ny else f"{etab[iy]:g} < |#eta| < {etab[iy + 1]:g}")
                x0, x1, y0, y1 = place(c, max(width(eta, 0.034), width(TAGTXT, 0.030)) + 0.02, 0.10, boxes)
                text(x0, y1 - 0.025, eta, size=0.034, align=12, ndc=True)
                text(x0, y1 - 0.075, TAGTXT, size=0.030, align=12, ndc=True)
                boxes.append((x0, x1, y0, y1, 10.))
                # TLegend keeps the left quarter of its box for the markers
                x0, x1, y0, y1 = place(c, max(width(lab, 0.030) for _, lab, _ in entries) / 0.75 + 0.02,
                                       0.045 * len(entries) + 0.01, boxes)
                leg = CMS.cmsLeg(x0, y0, x1, y1, textSize=0.030)
                for g, lab, opt in entries:
                    leg.AddEntry(g, lab, opt)
                c.RedrawAxis()
                c.SaveAs(str(out / folder / f"{name}.png"))

if "total" in TAGS:
    nf = np.load(f"{H}/../nfsyst/out/nfsyst.npz")
    assert np.allclose(nf["k100__f_bin_test"], d["f_bin_nom_test"], rtol=1e-9, equal_nan=True), "the dumps' nominal maps differ"
    v = {**{k: d[k] for k in d.files}, **{k: nf[k] for k in nf.files}}
    # source: (label, colour, binned shifts, network shifts), one shift per variation
    SOURCES = [("AwayJetPt", ROOT.kBlack, ("pt20__delta_bin_test", "pt60__delta_bin_test"),
                ("pt20__rt_delta_nn_N", "pt60__rt_delta_nn_N")),
               ("HasBJet", red, ("away__delta_bin_test",), ("away__rt_delta_nn_N",)),
               ("PromptNorm", ROOT.kGreen + 2, ("k085__delta_f_bin_test", "k115__delta_f_bin_test"),
                ("k085__delta_f_nn_analytic", "k115__delta_f_nn_analytic"))]
    lo, hi, xc = ptb[:-1], ptb[1:], xpos(0., True)
    tot = {}
    for m, im in (("binned", 2), ("network", 3)):
        sh = [[v[k] for k in s[im]] for s in SOURCES]
        tot[m] = (sh, *(np.clip(np.nanmax([sg * x for xs in sh for x in xs], axis=0), 0., None) for sg in (1., -1.)))
    Y = 0.5 if max(np.nanmax(u[low]) for _, *ud in tot.values() for u in ud) < 0.4 else 1.
    (out / "total").mkdir(parents=True, exist_ok=True)
    for m, (sh, up, dn) in tot.items():
        for iy in range(ny):
            name = f"total_{m}_eta{iy}"
            c = CMS.cmsCanvas(name, ptb[0], ptb[-1], -Y, Y, "p_{T}^{corr} [GeV]", "#DeltaFR / FR", square=False, iPos=0,
                              extraSpace=0.06, yTitOffset=1.2)   # the title left of the decimal labels
            h = CMS.GetcmsCanvasHist(c)
            c.SetLogx(); h.GetXaxis().SetMoreLogLabels(); h.GetXaxis().SetNoExponent(); h.GetXaxis().SetTitleOffset(1.1)
            X, Yn = ndc(c, True, Y)
            ok = np.isfinite(up[:, iy]) & np.isfinite(dn[:, iy])
            bu, bd = np.minimum(up[:, iy], Y), np.minimum(dn[:, iy], Y)   # the band stops at the frame
            band = ROOT.TGraphAsymmErrors(int(ok.sum()), xc[ok], np.zeros(int(ok.sum())), (xc - lo)[ok], (hi - xc)[ok],
                                          bd[ok], bu[ok])
            keep.append(band)
            CMS.cmsDraw(band, "2", fstyle=3004, fcolor=ROOT.kBlack, lcolor=ROOT.kBlack, lwidth=0)
            CMS.cmsDrawLine(ROOT.TLine(ptb[0], 0., ptb[-1], 0.), lcolor=ROOT.kBlack, lstyle=ROOT.kSolid, lwidth=1)
            boxes = [(X(lo[i]), X(hi[i]), Yn(-bd[i]), Yn(bu[i]), 1.) for i in np.flatnonzero(ok)]
            # one point set per variation, the sources side by side within a bin as in the delta figures
            pts = [(k, col, xpos((-0.25, 0., 0.25)[k], True), y[:, iy])
                   for k, (lab, col, *_) in enumerate(SOURCES) for y in sh[k]]
            taken = {}   # per bin, the heights already used: the points in range, then the arrow labels
            for k, col, x, y in pts:
                for i in np.flatnonzero(np.isfinite(y) & (np.abs(y) <= Y)):
                    taken.setdefault(i, []).append(y[i])
            gs = {}
            for k, col, x, y in pts:
                off = np.isfinite(y) & (np.abs(y) > Y)
                g = graph(x, np.where(off, np.nan, y))
                if g is not None:
                    CMS.cmsDraw(g, "P", marker=20, msize=1.3, mcolor=col, lcolor=col)
                    gs.setdefault(k, g)
                boxes += [(X(x[i]) - 0.02, X(x[i]) + 0.02, Yn(y[i]) - 0.03, Yn(y[i]) + 0.03, 1.)
                          for i in np.flatnonzero(np.isfinite(y) & ~off)]
                for i in np.flatnonzero(off):
                    sg = np.sign(y[i])
                    # the value under the arrow, at the first height clear of the bin's points and labels
                    yl = next((h for h in sg * Y * np.arange(0.72, -0.01, -0.09)
                               if all(abs(h - t) > 0.08 * Y for t in taken.get(i, []))), sg * 0.72 * Y)
                    taken.setdefault(i, []).append(yl)
                    a = ROOT.TArrow(x[i], sg * 0.80 * Y, x[i], sg * 0.98 * Y, 0.015, "|>")
                    a.SetLineColor(col); a.SetFillColor(col); a.SetLineWidth(2); a.Draw(); keep.append(a)
                    text(x[i], yl, f"{y[i]:+.2f}".replace("-", "#minus"), size=0.03, color=col)
                    boxes += [(X(x[i]) - 0.04, X(x[i]) + 0.04, Yn(yl) - 0.02, Yn(yl) + 0.02, 3.),
                              (X(x[i]) - 0.01, X(x[i]) + 0.01, *sorted((Yn(sg * 0.80 * Y), Yn(sg * Y))), 3.)]
            entries = [(band, "Total", "F")] + [(gs[k], lab, "P") for k, (lab, *_) in enumerate(SOURCES) if k in gs]
            eta = f"{etab[iy]:g} < |#eta| < {etab[iy + 1]:g}"
            meth = "Binned map" if m == "binned" else "Network"
            x0, x1, y0, y1 = place(c, max(width(eta, 0.045), width(meth, 0.038)) + 0.02, 0.12, boxes)
            text(x0, y1 - 0.03, eta, size=0.045, align=12, ndc=True)
            text(x0, y1 - 0.09, meth, size=0.038, align=12, ndc=True)
            boxes.append((x0, x1, y0, y1, 10.))
            x0, x1, y0, y1 = place(c, max(width(lab, 0.04) for _, lab, _ in entries) / 0.75 + 0.02,
                                   0.055 * len(entries) + 0.01, boxes)
            leg = CMS.cmsLeg(x0, y0, x1, y1, textSize=0.04)
            for g, lab, opt in entries:
                leg.AddEntry(g, lab, opt)
            c.RedrawAxis()
            c.SaveAs(str(out / "total" / f"{name}.png"))
print("DRAW DONE", out)
