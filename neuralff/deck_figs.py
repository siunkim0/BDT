"""Figures for the neural-fake-factor decks.

Everything the deck shows beyond `compare.py`'s own plots. Same discipline as
`fakeflavor/plots/flavor_v3/deck_figs.py`: one script builds every figure, the
numbers come from the model meta.json and the compare report at build time, and
nothing is typed into a slide by hand.

    python -m neuralff.deck_figs --sample QCD_MuEnriched --out neuralff/plots/deck/qcd
"""
from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import get_logger, load_yaml
from . import data as D
from .fakefactor import FakeFactor

log = get_logger("neuralff.deck_figs")

SERIF = "Times New Roman"
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = [SERIF, "Nimbus Roman", "Liberation Serif",
                                     "DejaVu Serif"]
matplotlib.rcParams["mathtext.fontset"] = "stix"

INK, GREY, ACC = "#111111", "#555555", "#1a5276"
SELECT_OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater,
              ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}

C_TIGHT, C_LOOSE = "#1a5276", "#a93226"
P_GOOD, P_BAD = "#1a9850", "#a93226"          # same pair the decks use
ARMS = ("paper5", "paper5_rawpt")
ARM_LABEL = {"paper5": "conePt arm", "paper5_rawpt": "raw-pT arm"}

# The jet-local study: five feature sets on each of two bases. `j` = ev_njet40
# is in the set. Order is load-bearing — every figure in --features mode plots
# the arms in this order, and sv0/sv0j are the controls that anchor the rest.
SV_ARMS = ("sv0", "sv1", "sv2", "sv3", "sv4", "sv5", "sv6", "sv7",
           "sv8", "sv9", "sv10")
SV_ARMS_J = tuple(f"{a}j" for a in SV_ARMS)
SV_ADDED = {
    "sv0": "(control)",
    "sv1": "sv_masssum",
    "sv2": "sv_masssum, sv_dr_jet, sv_pangle",
    "sv3": "sv_masssum, jet_nconst",
    "sv4": "sv_masssum, sv_dr_jet, sv_pangle, jet_nconst",
    # No sv_* feature at all despite the name — sv5 closes the 2x2 that
    # sv0/sv1/sv3 left open, see FACTORIAL below.
    "sv5": "jet_nconst",
    # sv3 + sv_dr_jet = sv4 - sv_pangle. The only arm that separates the two
    # SV-shape variables, which enter together everywhere else in the scan.
    "sv6": "sv_masssum, jet_nconst, sv_dr_jet",
    # sv6 without jet_nconst, closing the {sv_dr_jet} x {jet_nconst} 2x2 that
    # sv1 / sv3 / sv6 leave open at fixed sv_masssum.
    "sv7": "sv_masssum, sv_dr_jet",
    # sv3 with |eta| taken away — the only arm that drops a base variable.
    "sv8": "sv_masssum, jet_nconst, no |eta|",
    # The flavour BDT's 32, minus the three that are the tight WP itself.
    "sv9": "the flavour BDT's 32, minus the WP",
    # Picked off the FR scan: highest information per unit of transfer spread.
    "sv10": "sv_masssum, jet_nconst, jet_dr_mu, sv_ptratio",
}

# The four arms that form a 2x2 factorial in {sv_masssum} x {jet_nconst}, as
# (row, col) -> arm with row = has sv_masssum, col = has jet_nconst. Everything
# else in the study varies more than one thing at a time; only these four
# isolate the two variables.
FACTORIAL = {(False, False): "sv0", (False, True): "sv5",
             (True, False): "sv1", (True, True): "sv3"}
ARM_LABEL.update({a: SV_ADDED[a] for a in SV_ARMS})
ARM_LABEL.update({a: SV_ADDED[a[:-1]] for a in SV_ARMS_J})

# Axis labels, so no slide has to spell out a column name.
LABEL = {
    "mu_conept": r"$p_T^{corr}$ [GeV]", "mu_pt": r"$p_T^{\mu}$ [GeV]",
    "mu_abseta": r"$|\eta^{\mu}|$", "ev_met": r"$E_T^{miss}$ [GeV]",
    "ev_mt": r"$M_T$ [GeV]", "ev_njet40": r"$N_{jet}$ ($p_T > 40$ GeV)",
    "era": "era",
    # jet-local block
    "sv_masssum": r"$\Sigma\,m_{SV}$ [GeV]",
    "sv_dr_jet": r"$\Delta R(SV,\,jet)$",
    "sv_pangle": "SV pointing angle",
    "jet_nconst": r"$N_{const}$(jet)",
    # missing-value indicators appended by data.fit_encoding
    "sv_masssum__isnan": "no matched jet",
    "jet_nconst__isnan": "no matched jet",
    "sv_dr_jet__isnan": "no SV in jet",
    "sv_pangle__isnan": "no SV in jet",
}


# bkg.cc:138-140 clamps the looked-up fake rate before forming e = f/(1-f), and
# `fakeflavor.closure` names the bounds. Every path in this file that produces a
# DEPLOYED closure number goes through here so the figures cannot disagree with
# `closure_root`'s npz or with the analyzer.
#
# Deliberately NOT applied to `fakeflavor.closure.forms`'s `matrix`: that one is
# the study's leak detector and `sv9` exists to make it explode (21409, with
# paper/check_numbers.py asserting the value). Clamping is for the estimate;
# the raw sum stays as the diagnostic.
def clamped_fake_factor(f):
    """F = f/(1-f) with bkg.cc's ceiling. Returns (F, n_clipped)."""
    from fakeflavor.closure import FR_CLAMP_HI, FR_CLAMP_LO
    f = np.asarray(f, dtype=np.float64)
    n = int(((f < FR_CLAMP_LO) | (f > FR_CLAMP_HI)).sum())
    fc = np.clip(f, FR_CLAMP_LO, FR_CLAMP_HI)
    return fc / (1.0 - fc), n


def save(fig, path: Path, tight: bool = True):
    """`tight=False` for figures that set their own margins.

    tight_layout() discards a manual subplots_adjust, so a figure reserving
    space for a multi-line caption under the axes has to opt out or the caption
    lands on top of the x tick labels.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", path)


def meta(models: Path, stem: str) -> dict:
    return json.loads((models / f"{stem}.meta.json").read_text())


def report(plots: Path, arm: str, sample_tag: str) -> dict:
    return json.loads((plots / f"{sample_tag}_{arm}" / "report.json").read_text())


# --------------------------------------------------------------------- tables
def _table(ax, rows, header, widths, title=None, swatches=None):
    """`swatches`: one colour (or None) per body row, drawn as a chip in the
    first column. It exists so a table can be read against the figures beside
    it — the chip is the same ARM_COLORS entry that colours that arm's bars, so
    "the gold one" means the same thing in a bar chart and in a table."""
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12, color=INK, pad=14)
    # The chip is a real, narrow FIRST COLUMN rather than a patch positioned
    # over the table. A patch has to be placed in some coordinate system, and
    # save() runs tight_layout() afterwards, which moves the axes out from under
    # it; a column is part of the table and cannot come unstuck.
    if swatches:
        rows = [[""] + list(r) for r in rows]
        header = [""] + list(header)
        widths = [0.013] + list(widths)
    t = ax.table(cellText=rows, colLabels=header, colWidths=widths,
                 cellLoc="center", loc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.55)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor(ACC)
    if swatches:
        # Row 0 is the header, so body row i is table row i + 1.
        for i, col in enumerate(swatches):
            cell = t[i + 1, 0]
            cell.set_facecolor(col or "white")
            cell.set_edgecolor(INK if col else "#cccccc")
            cell.set_linewidth(0.6 if col else 0.5)


def fig_arms(models: Path, plots: Path, sample: str, tag: str, out: Path):
    """The two arms side by side: AUC, closure, and agreement with the map."""
    rows = []
    for arm in ARMS:
        M = meta(models, f"nff_{tag}_{arm}")
        R = report(plots, arm, tag)["eras"]["ALL"]
        cells = [c for c in R["cells"] if c["binned"] and c["ml"]]
        rel = np.array([100 * (c["ml"] - c["binned"]) / c["binned"] for c in cells])
        rows.append([ARM_LABEL[arm],
                     str(len(M["features"]["numerical"]) +
                         len(M["features"]["categorical"])),
                     f"{M['test_auc']:.4f}", f"{R['closure']:.4f}",
                     f"{np.median(np.abs(rel)):.2f}%",
                     f"{np.max(np.abs(rel)):.1f}%",
                     f"{int(np.sum(np.abs(rel) < 5))} / {len(rel)}"])
    fig, ax = plt.subplots(figsize=(11.4, 2.9))
    _table(ax, rows,
           ["arm", "inputs", "test AUC", "closure", "median |ML-binned|",
            "worst", "cells within 5%"],
           [0.17, 0.09, 0.12, 0.12, 0.20, 0.12, 0.18])
    save(fig, out / "A_arms.png")


def fig_training_table(models: Path, tag: str, out: Path):
    rows = []
    for arm in ARMS:
        M = meta(models, f"nff_{tag}_{arm}")
        t = M["train_config"]
        rows.append([ARM_LABEL[arm], f"{M['n_rows']:,}",
                     f"{M['n_parameters']:,}", str(M["best_epoch"]),
                     f"{M['val_loss']:.5f}", f"{M['test_loss']:.5f}",
                     f"{t['lr']:g} / {t['batch_size']}"])
    fig, ax = plt.subplots(figsize=(11.4, 2.9))
    _table(ax, rows,
           ["arm", "loose muons", "parameters", "best epoch", "val loss",
            "test loss", "lr / batch"],
           [0.17, 0.15, 0.14, 0.12, 0.13, 0.13, 0.16])
    save(fig, out / "T_training_table.png")


def fig_history(models: Path, tag: str, arm: str, out: Path):
    M = meta(models, f"nff_{tag}_{arm}")
    h = M["history"]
    ep = [r["epoch"] for r in h]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1]))
    a1.plot(ep, [r["train_loss"] for r in h], color=C_TIGHT, lw=1.4, label="train")
    a1.plot(ep, [r["val_loss"] for r in h], color=C_LOOSE, lw=1.4, label="validation")
    a1.axvline(M["best_epoch"], color=GREY, ls=":", lw=1.2,
               label=f"best epoch {M['best_epoch']}")
    a1.set_ylabel("weighted binary cross-entropy")
    a1.legend(frameon=False)
    a1.grid(alpha=0.3)
    a2.plot(ep, [r["lr"] for r in h], color=GREY, lw=1.4)
    a2.set_yscale("log")
    a2.set_ylabel("learning rate")
    a2.set_xlabel("epoch")
    a2.grid(alpha=0.3)
    save(fig, out / f"H_history_{arm}.png")


# ------------------------------------------------------------ model behaviour
def fig_roc_scores(ff: FakeFactor, cols: dict, idx: np.ndarray, arm: str,
                   out: Path):
    """ROC and the f(x) distribution split by tight / loose-not-tight."""
    from sklearn.metrics import roc_curve, roc_auc_score
    f = ff.fake_rate({k: v for k, v in cols.items()})[idx]
    y = np.asarray(cols["isTight"])[idx].astype(int)
    w = np.abs(np.asarray(cols["weight"], dtype=np.float64)[idx])

    fpr, tpr, _ = roc_curve(y, f, sample_weight=w)
    auc = roc_auc_score(y, f, sample_weight=w)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot(fpr, tpr, color=ACC, lw=1.6, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    ax.set_xlabel("loose-not-tight efficiency")
    ax.set_ylabel("tight efficiency")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3)
    save(fig, out / f"R_roc_{arm}.png")

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    b = np.linspace(0, 1, 60)
    for m, c, lab in [(y == 1, C_TIGHT, "tight"),
                      (y == 0, C_LOOSE, "loose, not tight")]:
        ax.hist(f[m], bins=b, weights=w[m] / w[m].sum(), histtype="step",
                color=c, lw=1.6, label=lab)
    ax.set_xlabel("predicted fake rate $f(x)$")
    ax.set_ylabel("fraction of weight / bin")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    save(fig, out / f"S_scores_{arm}.png")


def fig_calibration(ff: FakeFactor, cols: dict, idx: np.ndarray, arm: str,
                    out: Path, nbins: int = 12):
    """Measured tight fraction vs predicted f, in weighted quantile bins.

    This is the analogue of a confusion matrix for a model whose output is used
    as a rate rather than a decision: what matters is not whether the ranking is
    right but whether the number is right, everywhere on its range.
    """
    f = ff.fake_rate({k: v for k, v in cols.items()})[idx]
    y = np.asarray(cols["isTight"])[idx].astype(float)
    w = np.asarray(cols["weight"], dtype=np.float64)[idx]

    o = np.argsort(f)
    f, y, w = f[o], y[o], w[o]
    edges = np.searchsorted(np.cumsum(w), np.linspace(0, w.sum(), nbins + 1)[1:-1])
    pred, meas, err = [], [], []
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(f)]):
        if hi <= lo:
            continue
        ww = w[lo:hi]
        p = (ww * f[lo:hi]).sum() / ww.sum()
        m = (ww * y[lo:hi]).sum() / ww.sum()
        pred.append(p)
        meas.append(m)
        err.append(np.sqrt(max(m * (1 - m), 0) * (ww ** 2).sum()) / ww.sum())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 6.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1]))
    lim = [0, max(max(pred), max(meas)) * 1.08]
    a1.plot(lim, lim, color=GREY, ls="--", lw=1)
    a1.errorbar(pred, meas, yerr=err, fmt="o", color=ACC, ms=5, lw=1.2)
    a1.set_ylabel("measured tight fraction")
    a1.set_xlim(lim); a1.set_ylim(lim)
    a1.grid(alpha=0.3)
    a2.axhline(1, color=GREY, ls="--", lw=1)
    a2.errorbar(pred, np.array(meas) / np.array(pred),
                yerr=np.array(err) / np.array(pred), fmt="o", color=ACC, ms=4, lw=1)
    a2.set_ylim(0.8, 1.2)
    a2.set_ylabel("meas / pred")
    a2.set_xlabel("predicted fake rate $f(x)$  (weighted quantile bins)")
    a2.grid(alpha=0.3)
    save(fig, out / f"K_calibration_{arm}.png")


def fig_importance(ff: FakeFactor, cols: dict, idx: np.ndarray, arm: str,
                   out: Path, seed: int = 42):
    """Permutation importance — a network has no gain, so shuffle instead.

    Each input is shuffled in turn and the rise in the weighted cross-entropy is
    recorded. This is the honest analogue of the BDT decks' gain ranking: it
    says what the fitted model actually leans on.
    """
    rng = np.random.default_rng(seed)
    base_cols = {k: np.asarray(v)[idx] for k, v in cols.items()}
    y = base_cols["isTight"].astype(np.float64)
    w = np.abs(base_cols["weight"].astype(np.float64))

    def logloss(c):
        f = np.clip(ff.fake_rate(c), 1e-9, 1 - 1e-9)
        return float((-w * (y * np.log(f) + (1 - y) * np.log(1 - f))).sum() / w.sum())

    base = logloss(base_cols)
    # The `<feat>__isnan` indicators are derived inside encode() from the very
    # column they flag, so shuffling that column already shuffles its indicator
    # with it — the numerical feature's number here is the importance of the
    # value AND of its presence, which is the quantity that means something.
    # Listing the indicators separately would permute nothing (they are not in
    # `cols`) and raise.
    flags = set(ff.enc.nan_features and
                [f"{f_}__isnan" for f_ in ff.enc.nan_features])
    feats = [f_ for f_ in list(ff.enc.numerical) + list(ff.enc.categorical)
             if f_ not in flags]
    imp = []
    for f_ in feats:
        c = dict(base_cols)
        c[f_] = rng.permutation(c[f_])
        imp.append(logloss(c) - base)
    o = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.barh([LABEL.get(feats[i], feats[i]) for i in o], [imp[i] for i in o],
            color=ACC, height=0.6)
    ax.set_xlabel("rise in weighted cross-entropy when the input is shuffled")
    ax.grid(alpha=0.3, axis="x")
    for i, v in enumerate([imp[i] for i in o]):
        ax.text(v, i, f"  {v:+.4f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, max(imp) * 1.25)
    save(fig, out / f"I_importance_{arm}.png")


# ------------------------------------------------------------------- appendix
def fig_feature_table(ff: FakeFactor, out: Path):
    rows = []
    for f_ in ff.enc.numerical:
        rows.append([f_, "numerical", LABEL.get(f_, ""), "standardized, winsorized"])
    for f_ in ff.enc.categorical:
        n = len(ff.enc.cat_levels[f_])
        rows.append([f_, "categorical", LABEL.get(f_, ""),
                     f"embedded, {n} levels"])
    fig, ax = plt.subplots(figsize=(11.0, 3.0))
    _table(ax, rows, ["feature", "kind", "meaning", "preprocessing"],
           [0.22, 0.15, 0.28, 0.35])
    save(fig, out / "D_features.png")


def fig_inputs(ff: FakeFactor, cols: dict, idx: np.ndarray, out: Path):
    """One figure per input: tight vs loose-not-tight, weighted and normalized."""
    y = np.asarray(cols["isTight"])[idx].astype(bool)
    w = np.abs(np.asarray(cols["weight"], dtype=np.float64)[idx])
    made = []
    for f_ in list(ff.enc.numerical) + list(ff.enc.categorical):
        v = np.asarray(cols[f_])[idx]
        fig, ax = plt.subplots(figsize=(7.4, 5.0))
        if f_ in ff.enc.categorical and not np.issubdtype(v.dtype, np.number):
            levels = sorted(set(v.tolist()))
            x = np.arange(len(levels))
            for m, c, lab in [(y, C_TIGHT, "tight"), (~y, C_LOOSE, "loose, not tight")]:
                h = np.array([w[m & (v == l)].sum() for l in levels], dtype=float)
                ax.step(x, h / h.sum(), where="mid", color=c, lw=1.6, label=lab)
            ax.set_xticks(x); ax.set_xticklabels(levels)
        else:
            vv = v.astype(float)
            hi = np.quantile(vv, 0.995)
            lo = max(vv.min(), 0.0) if f_ != "mu_abseta" else 0.0
            b = np.linspace(lo, hi if hi > lo else lo + 1, 60)
            for m, c, lab in [(y, C_TIGHT, "tight"), (~y, C_LOOSE, "loose, not tight")]:
                ax.hist(np.clip(vv[m], b[0], b[-1]), bins=b,
                        weights=w[m] / w[m].sum(), histtype="step",
                        color=c, lw=1.6, label=lab)
        ax.set_xlabel(LABEL.get(f_, f_))
        ax.set_ylabel("fraction of weight / bin")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        save(fig, out / f"X_input_{f_}.png")
        made.append(f_)
    return made


# ---------------------------------------------------------------- transfer
# Binning for the closure distributions. Chosen so every bin has weight in both
# samples; the last bin of each is an overflow so the histograms integrate to the
# totals in the transfer table (verification item 4).
CLOSURE_BINS = {
    "mu_conept": np.array([10, 12, 14, 17, 20, 25, 30, 40, 50, 70, 100, 200.]),
    "mu_abseta": np.linspace(0, 2.4, 13),
    "ev_met": np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 130, 170, 400.]),
    "ev_mt": np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 130, 170, 400.]),
    "ev_njet40": np.arange(0.5, 7.5),
    "ev_awayjet_pt": np.array([40, 50, 60, 70, 85, 100, 120, 150, 200, 300, 600.]),
}
CLOSURE_LABEL = {
    "mu_conept": r"$p_T^{corr}(\mu^{fake})$ [GeV]",
    "mu_abseta": r"$|\eta(\mu^{fake})|$",
    "ev_met": r"$E_T^{miss}$ [GeV]", "ev_mt": r"$M_T$ [GeV]",
    "ev_njet40": r"$N_{jet}$ ($p_T > 40$ GeV)",
    "ev_awayjet_pt": r"$p_T$(away jet) [GeV]",
}


def _chi2(obs, exp, eobs, eexp):
    """chi2/ndf and p-value over the bins with any expectation."""
    from scipy.stats import chi2 as chi2dist
    m = (exp > 0) | (obs > 0)
    var = eobs[m] ** 2 + eexp[m] ** 2
    ok = var > 0
    ndf = int(ok.sum())
    if ndf == 0:
        return float("nan"), float("nan"), 0
    c2 = float((((obs[m] - exp[m]) ** 2)[ok] / var[ok]).sum())
    return c2 / ndf, float(chi2dist.sf(c2, ndf)), ndf


def closure_hists(x, w, F, is_tight, edges):
    """Observed = tight muons; Expected = matrix-method sum over fail-side muons.

    Identical definitions to `transfer.py`, binned — so summing either histogram
    reproduces the corresponding number in the transfer table exactly. Values are
    clipped into the end bins so nothing is silently dropped.
    """
    xc = np.clip(x, edges[0], edges[-1] - 1e-9)
    t, f_ = is_tight, ~is_tight
    obs, _ = np.histogram(xc[t], bins=edges, weights=w[t])
    eobs = np.sqrt(np.histogram(xc[t], bins=edges, weights=w[t] ** 2)[0])
    exp, _ = np.histogram(xc[f_], bins=edges, weights=w[f_] * F[f_])
    eexp = np.sqrt(np.histogram(xc[f_], bins=edges,
                                weights=(w[f_] * F[f_]) ** 2)[0])
    return obs, eobs, exp, eexp


def fig_closure(cols, w, F, is_tight, title, path,
                lumi="Run 2, 138 fb$^{-1}$ (13 TeV)", ratio_ylim=None):
    """AN-25-154 Fig. 50 anatomy: Expected filled, Observed points, Obs/Exp pad.

    One panel per observable in a 2x3 grid, each with rate and shape chi2/ndf.
    'Rate' keeps the normalization; 'Shape' rescales Expected to Observed first,
    which separates 'the total is wrong' from 'the distribution is wrong'.
    """
    from matplotlib.gridspec import GridSpec
    variables = list(CLOSURE_BINS)
    fig = plt.figure(figsize=(15.0, 9.0))
    # Row 2 is an empty spacer: without it the upper row's x-axis label collides
    # with the lower row's CMS header.
    gs = GridSpec(5, 3, figure=fig, height_ratios=[3, 1.1, 0.75, 3, 1.1],
                  hspace=0.06, wspace=0.26)
    for k, var in enumerate(variables):
        r, c = divmod(k, 3)
        row0 = 0 if r == 0 else 3
        a1 = fig.add_subplot(gs[row0, c])
        a2 = fig.add_subplot(gs[row0 + 1, c], sharex=a1)
        edges = CLOSURE_BINS[var]
        obs, eobs, exp, eexp = closure_hists(
            np.asarray(cols[var], dtype=np.float64), w, F, is_tight, edges)
        ctr = 0.5 * (edges[:-1] + edges[1:])
        wid = np.diff(edges)

        a1.bar(ctr, exp, width=wid, color="#5b8fd0", edgecolor="#2b5c9e",
               linewidth=0.6, label="Expected", zorder=1)
        a1.bar(ctr, 2 * eexp, width=wid, bottom=exp - eexp, color="none",
               hatch="///", edgecolor="#444444", linewidth=0.0,
               label="error, stat", zorder=2)
        a1.errorbar(ctr, obs, yerr=eobs, fmt="o", color="k", ms=3.6, lw=1.0,
                    label="Observed", zorder=3)
        a1.set_ylabel("Weighted muons / bin", fontsize=9)
        a1.tick_params(labelbottom=False, labelsize=8)
        a1.set_ylim(0, max(obs.max(), exp.max()) * 1.45)

        r_c2, r_p, _ = _chi2(obs, exp, eobs, eexp)
        s = obs.sum() / exp.sum() if exp.sum() > 0 else 1.0
        s_c2, s_p, _ = _chi2(obs, exp * s, eobs, eexp * s)
        a1.text(0.04, 0.94, f"Rate: $\\chi^2$/ndf = {r_c2:.2f} (p = {r_p:.2f})\n"
                            f"Shape: $\\chi^2$/ndf = {s_c2:.2f} (p = {s_p:.2f})",
                transform=a1.transAxes, va="top", fontsize=7.5, color=INK)
        if k == 0:
            a1.legend(fontsize=7.5, frameon=False, loc="upper right")
        a1.text(0.0, 1.02, "CMS", transform=a1.transAxes, fontsize=10,
                fontweight="bold", va="bottom")
        a1.text(1.0, 1.02, lumi, transform=a1.transAxes, fontsize=7,
                va="bottom", ha="right")

        ratio = np.divide(obs, exp, out=np.full_like(obs, np.nan), where=exp > 0)
        rerr = np.divide(eobs, exp, out=np.full_like(obs, np.nan), where=exp > 0)
        band = np.divide(eexp, exp, out=np.full_like(obs, np.nan), where=exp > 0)
        a2.axhline(1.0, color="#2b5c9e", lw=1.0)
        a2.bar(ctr, 2 * band, width=wid, bottom=1 - band, color="none",
               hatch="///", edgecolor="#444444", linewidth=0.0)
        a2.errorbar(ctr, ratio, yerr=rerr, fmt="o", color="k", ms=3.2, lw=0.9)
        # The AN uses [0, 2] because its errors are data-sized. Ours are MC-sized
        # and tiny, so that range would hide every deviation. `ratio_ylim` is
        # passed in and shared by both estimators — auto-scaling each one made
        # the two figures silently incomparable side by side.
        if ratio_ylim is not None:
            a2.set_ylim(*ratio_ylim)
        else:
            fin = ratio[np.isfinite(ratio)]
            half = max(0.12, 1.25 * np.max(np.abs(fin - 1.0))) if fin.size else 0.4
            a2.set_ylim(1 - half, 1 + half)
        a2.set_ylabel("Obs / Exp", fontsize=8)
        a2.set_xlabel(CLOSURE_LABEL[var], fontsize=9)
        a2.tick_params(labelsize=8)
        a2.grid(alpha=0.25)
    fig.suptitle(title, fontsize=12, y=0.985)
    fig.subplots_adjust(top=0.92)
    save(fig, path)


def fig_closure_overlay(cols, w, F_by_est, is_tight, title, path):
    """Both estimators' Obs/Exp on one axis per observable — the direct read."""
    variables = list(CLOSURE_BINS)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.0))
    colors = {"flat": "#a93226", "neural": "#1a5276"}
    for k, var in enumerate(variables):
        ax = axes.ravel()[k]
        edges = CLOSURE_BINS[var]
        ctr = 0.5 * (edges[:-1] + edges[1:])
        for name, F in F_by_est.items():
            obs, eobs, exp, eexp = closure_hists(
                np.asarray(cols[var], dtype=np.float64), w, F, is_tight, edges)
            ratio = np.divide(obs, exp, out=np.full_like(obs, np.nan), where=exp > 0)
            rerr = np.divide(eobs, exp, out=np.full_like(obs, np.nan), where=exp > 0)
            ax.errorbar(ctr, ratio, yerr=rerr, fmt="o-", ms=3.4, lw=1.0,
                        color=colors.get(name, "k"), label=name)
        ax.axhline(1.0, color="k", lw=0.9, ls="--")
        ax.set_xlabel(CLOSURE_LABEL[var], fontsize=9)
        ax.set_ylabel("Observed / Expected", fontsize=9)
        ax.set_ylim(0.4, 1.3)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
        if k == 0:
            ax.legend(fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    save(fig, path)


def fig_transfer_table(res: dict, out: Path):
    rows = []
    for name in ("flat", "neural"):
        d = res["estimators"][name]
        rows.append([{"flat": "flat map (original)",
                      "neural": "neural FR"}[name],
                     f"{d['rate']:.0f}", f"{d['rate_ratio']:.4f}",
                     f"{d['matrix']:.0f}", f"{d['matrix_ratio']:.4f}",
                     f"{d['n_clamp']:d}", f"{100*d['top1pct']:.1f}%"])
    fig, ax = plt.subplots(figsize=(11.6, 2.6))
    _table(ax, rows, ["estimator", "rate", "rate / truth", "matrix",
                      "matrix / truth", "n_clamp", "top 1%"],
           [0.22, 0.13, 0.14, 0.13, 0.15, 0.11, 0.12])
    save(fig, out / "A_transfer.png")


def fig_transfer_diff(res: dict, out: Path):
    """Closure ratio vs conePt / |eta| / era, both estimators, both forms."""
    keys = [("ptcorr", r"$p_T^{corr}$ bin"), ("abseta", r"$|\eta|$ bin"),
            ("era", "era")]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))
    for ax, (key, lab) in zip(axes, keys):
        rows_f = res["differential"]["flat"][key]
        rows_n = res["differential"]["neural"][key]
        x = np.arange(len(rows_f))
        tags = [r.get("era") or f"{r['edges'][0]:g}-{r['edges'][1]:g}"
                for r in rows_f]
        for rows, col, name in ((rows_f, "#a93226", "flat"),
                                (rows_n, "#1a5276", "neural")):
            ax.plot(x, [r["rate_ratio"] for r in rows], "o-", color=col, ms=5,
                    lw=1.2, label=f"{name}, rate")
            ax.plot(x, [r["matrix_ratio"] for r in rows], "s--", color=col,
                    ms=5, lw=1.2, mfc="none", label=f"{name}, matrix")
        ax.axhline(1.0, color="k", lw=1.0, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel(lab)
        ax.set_ylabel("predicted / truth")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    fig.suptitle("QCD-measured fake rate applied to ttbar, differentially",
                 fontsize=12)
    save(fig, out / "B_transfer_diff.png")


def fig_transfer_cells(cols, w, F_by_est, is_tight, cfg, out: Path):
    """Predicted/truth per (conePt, |eta|) cell, one panel per estimator.

    The 1D views can hide a cancellation between cells; this is the joint map.
    Matrix form, i.e. the quantity bkg.cc would actually compute.
    """
    ptb = np.asarray(cfg["binning"]["ptcorr"], dtype=np.float64)
    etab = np.asarray(cfg["binning"]["abseta"], dtype=np.float64)
    cp = np.minimum(np.asarray(cols["mu_conept"], dtype=np.float64), ptb[-1] - 0.1)
    ae = np.asarray(cols["mu_abseta"], dtype=np.float64)
    fail = ~is_tight

    fig, axes = plt.subplots(1, len(F_by_est), figsize=(6.4 * len(F_by_est), 3.9))
    for ax, (name, F) in zip(np.atleast_1d(axes), F_by_est.items()):
        arr = np.full((len(ptb) - 1, len(etab) - 1), np.nan)
        for ix in range(len(ptb) - 1):
            mx = (cp >= ptb[ix]) & (cp < ptb[ix + 1])
            for iy in range(len(etab) - 1):
                m = mx & (ae >= etab[iy]) & (ae < etab[iy + 1])
                truth = (w[m] * is_tight[m]).sum()
                if truth <= 0:
                    continue
                arr[ix, iy] = (w[m & fail] * F[m & fail]).sum() / truth
        im = ax.pcolormesh(ptb, etab, arr.T, shading="flat", cmap="RdBu_r",
                           vmin=0.6, vmax=1.4)
        ax.set_xscale("log")
        ax.set_xlabel(r"$p_T^{corr}$ [GeV]")
        ax.set_ylabel(r"$|\eta|$")
        ax.set_title(f"{name}: predicted / truth (matrix form)", fontsize=10)
        fig.colorbar(im, ax=ax)
        for ix in range(len(ptb) - 1):
            for iy in range(len(etab) - 1):
                if np.isfinite(arr[ix, iy]):
                    ax.text(np.sqrt(ptb[ix] * ptb[ix + 1]),
                            0.5 * (etab[iy] + etab[iy + 1]),
                            f"{arr[ix, iy]:.2f}", ha="center", va="center",
                            fontsize=8)
    save(fig, out / "C_transfer_cells.png")


def fig_matrix_calib(res: dict, out: Path):
    rows = res["matrix_calibration_neural"]
    fp = [r["F_pred"] for r in rows]
    fm = [r["F_meas"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    lim = [0, max(max(fp), max(fm)) * 1.1]
    ax.plot(lim, lim, color=GREY, ls="--", lw=1)
    ax.plot(fp, fm, "o", color=ACC, ms=6)
    ax.set_xlabel(r"predicted fake factor $F = e^{q}$ (weighted quantile bins)")
    ax.set_ylabel(r"measured $F = n/(d-n)$")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.grid(alpha=0.3)
    save(fig, out / "K_matrix_calib.png")


# ------------------------------------------------- why the transfer fails
C_QCD, C_TT, C_NN, C_FL = "#a93226", "#111111", "#1a5276", "#7f8c8d"
FLAV_NAME = {0: "b", 1: "c", 2: "uds", 3: "g", 4: "pileup", -1: "unmatched"}


def _wfr(w, t, m):
    """weighted fake rate in a mask, and its weighted stat error."""
    if w[m].sum() <= 0:
        return np.nan, np.nan
    p = (w[m] * t[m]).sum() / w[m].sum()
    e = np.sqrt(max(p * (1 - p), 0) * (w[m] ** 2).sum()) / w[m].sum()
    return p, e


def fig_trend(Q, T, out: Path, cone_min=50.0):
    """The headline diagnostic: FR vs N_jet and vs MET, QCD against ttbar.

    In QCD the fake rate rises with jet activity and MET — there high MET IS
    jet mismeasurement. In ttbar it does not, because MET is the W neutrino.
    The network, fitted on QCD, follows the QCD curve into a sample where the
    truth goes the other way.
    """
    # M_T first: it is the network's most load-bearing input by a factor six
    # (permutation importance +1.885 against +0.302 for conePt), and it is also
    # the input whose MEANING differs most between the two processes.
    # Same four columns and the same edges as fig_trend_both, so the two
    # figures can be read against each other panel for panel.
    panels = [("ev_mt", np.array([0, 30, 60, 90, 1000.]), r"$M_T$ [GeV]", None),
              ("ev_njet40", np.array([0.5, 1.5, 2.5, 3.5, 8.5]),
               r"$N_{jet}$ ($p_T > 40$ GeV)", None),
              ("ev_met", np.array([0, 40, 80, 1000.]), r"$E_T^{miss}$ [GeV]",
               None),
              ("jet_nconst", np.array([0.5, 12.5, 18.5, 24.5, 500.]),
               r"$N_{constituents}$ (PF-matched jet)",
               ["1-12", "13-18", "19-24", r"$\geq 25$"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.8))
    for ax, (var, edges, xlab, ticks) in zip(axes, panels):
        ctr = 0.5 * (edges[:-1] + np.minimum(edges[1:], edges[:-1] * 2 + 40))
        xs = np.arange(len(edges) - 1)
        for src, w, t, col, lab, mk in (
                (Q, Q["w"], Q["t"], C_QCD, "QCD truth", "o"),
                (T, T["w"], T["t"], C_TT, r"$t\bar{t}$ truth", "s")):
            v = src[var]
            m0 = src["cone"] >= cone_min
            y, e = zip(*[_wfr(w, t, m0 & (v >= lo) & (v < hi))
                         for lo, hi in zip(edges[:-1], edges[1:])])
            ax.errorbar(xs, y, yerr=e, fmt=mk + "-", color=col, ms=6, lw=1.6,
                        label=lab)
        # what each estimator predicts for the ttbar rows
        m0 = T["cone"] >= cone_min
        for pred, col, lab, mk in ((T["f_nn"], C_NN, "neural predicts", "^"),
                                   (T["f_flat"], C_FL, "map predicts", "v")):
            y = [np.average(pred[m0 & (T[var] >= lo) & (T[var] < hi)],
                            weights=T["w"][m0 & (T[var] >= lo) & (T[var] < hi)])
                 for lo, hi in zip(edges[:-1], edges[1:])]
            ax.plot(xs, y, mk + "--", color=col, ms=6, lw=1.4, label=lab)
        ax.set_xticks(xs)
        if ticks is not None:
            ax.set_xticklabels(ticks)
        elif var == "ev_njet40":    # integer counts, so label them as integers
            ax.set_xticklabels([f"{int(lo + 0.5)}" if hi < 8
                                else rf"$\geq {int(lo + 0.5)}$"
                                for lo, hi in zip(edges[:-1], edges[1:])])
        else:
            ax.set_xticklabels([f"{lo:g}-{hi:g}" if hi < 900 else f"> {lo:g}"
                                for lo, hi in zip(edges[:-1], edges[1:])])
        ax.set_xlabel(xlab)
        ax.set_ylabel("fake rate")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle(rf"Fake rate vs jet activity and MET, conePt > {cone_min:g} GeV"
                 "\n"
                 r"QCD rises, $t\bar{t}$ does not — and the network follows QCD",
                 fontsize=12)
    save(fig, out / "M_trend.png")


def fig_trend_both(Q, T, out: Path, cone_min=50.0):
    """truth / binned / neural, in BOTH samples, against M_T, N_jet and MET.

    Top row is QCD, where the map was measured and the network trained: all
    three curves should lie on top of each other, and they do. Bottom row is
    ttbar, where the same two estimators are applied unchanged. Everything that
    opens up in the bottom row is transfer error — the estimators themselves are
    demonstrably fine in the top row.
    """
    # (column, bin edges, x label, explicit tick labels or None)
    # jet_nconst is the jet-local counterpart of the three event-level columns:
    # the same question asked of the variable the sv3 arm actually leans on.
    # Its edges are the QCD weighted quartiles above conePt 50 (14 / 18 / 22),
    # rounded to bin boundaries that also split ttbar sensibly (15 / 19 / 24).
    panels = [("ev_mt", np.array([0, 30, 60, 90, 1000.]), r"$M_T$ [GeV]", None),
              ("ev_njet40", np.array([0.5, 1.5, 2.5, 3.5, 8.5]),
               r"$N_{jet}$ ($p_T > 40$ GeV)", None),
              ("ev_met", np.array([0, 40, 80, 1000.]), r"$E_T^{miss}$ [GeV]",
               None),
              ("jet_nconst", np.array([0.5, 12.5, 18.5, 24.5, 500.]),
               r"$N_{constituents}$ (PF-matched jet)",
               ["1-12", "13-18", "19-24", r"$\geq 25$"])]
    rows = [(Q, "QCD  (measured / trained here)"),
            (T, r"$t\bar{t}$  (the same estimators, applied)")]

    # No shared y: jet_nconst spans 0.03-0.18 while the three event-level
    # columns live inside 0.055-0.115, so one range per row squashed those
    # three flat. Each panel now scales itself; the trade is that panels can no
    # longer be compared by eye across a row, only within one.
    fig, axes = plt.subplots(2, len(panels), figsize=(5.5 * len(panels), 8.6))
    for r, (src, rowlab) in enumerate(rows):
        m0 = src["cone"] >= cone_min
        for c, (var, edges, xlab, ticks) in enumerate(panels):
            ax = axes[r, c]
            xs = np.arange(len(edges) - 1)
            masks = [m0 & (src[var] >= lo) & (src[var] < hi)
                     for lo, hi in zip(edges[:-1], edges[1:])]
            y, e = zip(*[_wfr(src["w"], src["t"], m) for m in masks])
            ax.errorbar(xs, y, yerr=e, fmt="o-", color=C_TT, ms=7, lw=2,
                        label="truth", zorder=3)
            for key, col, lab, mk in ((("f_flat"), C_FL, "binned map", "v"),
                                      (("f_nn"), C_NN, "neural", "^")):
                yy = [np.average(src[key][m], weights=src["w"][m])
                      if src["w"][m].sum() > 0 else np.nan for m in masks]
                ax.plot(xs, yy, mk + "--", color=col, ms=7, lw=1.8, label=lab)
            ax.set_xticks(xs)
            if ticks is not None:
                ax.set_xticklabels(ticks)
            elif var == "ev_njet40":
                ax.set_xticklabels([f"{int(lo + 0.5)}" if hi < 8
                                    else rf"$\geq {int(lo + 0.5)}$"
                                    for lo, hi in zip(edges[:-1], edges[1:])])
            else:
                ax.set_xticklabels([f"{lo:g}-{hi:g}" if hi < 900 else f"> {lo:g}"
                                    for lo, hi in zip(edges[:-1], edges[1:])])
            ax.set_xlabel(xlab)
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel(f"{rowlab}\n\nfake rate", fontsize=10)
    axes[0, 0].legend(fontsize=10, frameon=False)
    fig.suptitle(rf"conePt > {cone_min:g} GeV — the two estimators agree with "
                 r"truth in QCD and split in $t\bar{t}$", fontsize=13)
    save(fig, out / "M_trend_both.png")


def fig_population(Q, T, out: Path):
    """Where each sample lives. The network is fitted on the red distribution
    and asked about the black one."""
    panels = [("ev_mt", np.array([0, 10, 20, 30, 40, 60, 80, 100, 130, 170,
                                  400.]), r"$M_T$ [GeV]  (rank 1 input)", False),
              ("cone", np.array([10, 12, 14, 17, 20, 25, 30, 40, 50, 70, 100,
                                 200.]), r"$p_T^{corr}$ [GeV]", True),
              ("ev_met", np.array([0, 20, 40, 60, 80, 120, 200, 400.]),
               r"$E_T^{miss}$ [GeV]", True),
              ("ev_njet40", np.arange(0.5, 8.5), r"$N_{jet}$ ($p_T>40$)", False)]
    fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.4))
    for ax, (var, edges, xlab, logx) in zip(axes, panels):
        for src, col, lab in ((Q, C_QCD, "QCD"), (T, C_TT, r"$t\bar{t}$")):
            v = np.clip(src[var], edges[0], edges[-1] - 1e-9)
            h, _ = np.histogram(v, bins=edges, weights=src["w"])
            ax.step(edges, np.r_[h[0], h] / h.sum(), where="pre", color=col,
                    lw=1.8, label=lab)
        ax.set_xlabel(xlab)
        ax.set_ylabel("fraction of weight")
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=10, frameon=False)
    fig.suptitle("Population overlap — the network is fitted on QCD and applied "
                 r"to $t\bar{t}$", fontsize=12)
    save(fig, out / "M_population.png")


def fig_cone_regions(Q, T, out: Path):
    """predicted/truth by conePt region, with how much weight each sample puts
    there — the failure tracks the regions QCD barely covers."""
    regions = [(10, 20), (20, 50), (50, 100), (100, 1e9)]
    labs = ["10-20", "20-50", "50-100", "> 100"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    x = np.arange(len(regions))
    qf, tf, rf, rn = [], [], [], []
    for lo, hi in regions:
        mq = (Q["cone"] >= lo) & (Q["cone"] < hi)
        mt = (T["cone"] >= lo) & (T["cone"] < hi)
        qf.append(Q["w"][mq].sum() / Q["w"].sum())
        tf.append(T["w"][mt].sum() / T["w"].sum())
        truth = (T["w"][mt] * T["t"][mt]).sum() / T["w"][mt].sum()
        rf.append(np.average(T["f_flat"][mt], weights=T["w"][mt]) / truth)
        rn.append(np.average(T["f_nn"][mt], weights=T["w"][mt]) / truth)

    a1.bar(x - 0.2, qf, 0.4, color=C_QCD, label="QCD")
    a1.bar(x + 0.2, tf, 0.4, color=C_TT, label=r"$t\bar{t}$")
    a1.set_yscale("log")
    a1.set_ylabel("fraction of the sample's weight")
    a1.set_title("where each sample lives", fontsize=10)
    a1.legend(fontsize=9, frameon=False)
    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_xlabel(r"$p_T^{corr}$ [GeV]")
        ax.grid(alpha=0.3, axis="y")
    a2.axhline(1.0, color="k", ls="--", lw=1)
    a2.bar(x - 0.2, rf, 0.4, color=C_FL, label="map")
    a2.bar(x + 0.2, rn, 0.4, color=C_NN, label="neural")
    a2.set_ylabel("predicted / truth")
    a2.set_title(r"accuracy on $t\bar{t}$", fontsize=10)
    a2.legend(fontsize=9, frameon=False)
    for xi, v in zip(x, rn):
        a2.text(xi + 0.2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("The neural miss grows exactly where QCD has no statistics",
                 fontsize=12)
    save(fig, out / "M_cone_regions.png")


def fig_flavour(Q, T, out: Path, cone_min=50.0):
    """Composition differs a lot, per-flavour FR barely — so the map's own error
    is composition, and the extra variables are NOT acting as a flavour proxy."""
    codes = [0, 1, 2, 3]
    x = np.arange(len(codes))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    for src, off, col, lab in ((Q, -0.2, C_QCD, "QCD"),
                               (T, 0.2, C_TT, r"$t\bar{t}$")):
        m0 = src["cone"] >= cone_min
        fr = [src["w"][m0 & (src["flav"] == c)].sum() / src["w"][m0].sum()
              for c in codes]
        a1.bar(x + off, fr, 0.4, color=col, label=lab)
        vals, errs = zip(*[_wfr(src["w"], src["t"], m0 & (src["flav"] == c))
                           for c in codes])
        a2.bar(x + off, vals, 0.4, yerr=errs, color=col, label=lab)
    a1.set_ylabel("fraction of weight")
    a1.set_title("source-jet flavour composition", fontsize=10)
    a2.set_ylabel("fake rate")
    a2.set_title("fake rate per flavour", fontsize=10)
    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xticklabels([FLAV_NAME[c] for c in codes])
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=9, frameon=False)
    fig.suptitle(rf"conePt > {cone_min:g} GeV: composition differs, per-flavour "
                 "fake rate does not", fontsize=12)
    save(fig, out / "M_flavour.png")


def build_transfer(cfg, args, out: Path):
    from .transfer import flat_fake_rate, EXTRA_COLUMNS
    res = json.loads((Path(args.transfer_json)).read_text())
    ff = FakeFactor(Path(args.models) / f"nff_{args.source}_{args.arm}.pt")
    # jet_nconst is not in every arm's feature set (paper5 is muon/event only),
    # so the trend figure's jet panel needs it pulled in as an extra column.
    cols = D.load(Path(args.ntuples), cfg, ff.feature_set,
                  extra=EXTRA_COLUMNS + ["jet_nconst"])
    w = np.asarray(cols["weight"], dtype=np.float64)
    is_tight = np.asarray(cols["isTight"]).astype(bool)

    f_flat = flat_fake_rate(cols, cfg, args.source_sample)
    F_flat, _ = clamped_fake_factor(f_flat)
    q_nn = ff.logit({k: v for k, v in cols.items()}).astype(np.float64)
    F_nn, n_clip = clamped_fake_factor(1.0 / (1.0 + np.exp(-q_nn)))
    if n_clip:
        log.warning("transfer figures: %d rows clipped at bkg.cc's ceiling — "
                    "this arm's estimate leans on the clamp", n_clip)

    lumi = "Run 2, 138 fb$^{-1}$ (13 TeV)"
    # One range for both figures, from the worse of the two, so the two slides
    # can be read against each other.
    rlim = (0.40, 1.40)
    fig_closure(cols, w, F_flat, is_tight,
                "MC closure — ttbar observed vs matrix-method prediction using the "
                "QCD-measured binned map", out / "D_closure_flat.png", lumi, rlim)
    fig_closure(cols, w, F_nn, is_tight,
                "MC closure — ttbar observed vs matrix-method prediction using the "
                "QCD-trained neural fake rate", out / "D_closure_neural.png",
                lumi, rlim)
    fig_closure_overlay(cols, w, {"flat": F_flat, "neural": F_nn}, is_tight,
                        "Observed / Expected, both estimators",
                        out / "D_closure_ratio_overlay.png")
    fig_transfer_table(res, out)
    fig_transfer_diff(res, out)
    fig_transfer_cells(cols, w, {"flat": F_flat, "neural": F_nn}, is_tight,
                       cfg, out)
    fig_matrix_calib(res, out)

    # --- the "why" figures: they need the SOURCE sample too ------------------
    import awkward as ak
    f_nn = 1.0 / (1.0 + np.exp(-q_nn))
    T = {"w": w, "t": is_tight.astype(float),
         "cone": np.asarray(cols["mu_conept"], dtype=np.float64),
         "ev_njet40": np.asarray(cols["ev_njet40"], dtype=np.float64),
         "ev_met": np.asarray(cols["ev_met"], dtype=np.float64),
         "ev_mt": np.asarray(cols["ev_mt"], dtype=np.float64),
         "jet_nconst": np.asarray(cols["jet_nconst"], dtype=np.float64),
         "f_nn": f_nn, "f_flat": f_flat,
         "flav": ak.to_numpy(ak.from_parquet(args.ntuples,
                                             columns=["flavor"])["flavor"])}

    # The source sample, with the SAME two estimators evaluated on it. That is
    # what makes the comparison honest: in QCD all three curves should agree
    # (the map is measured there and the network trained there), so any split in
    # ttbar is transfer, not a broken estimator.
    qcols = D.load(Path(args.source_ntuples), cfg, ff.feature_set,
                   extra=["jet_nconst"])
    q_flat = flat_fake_rate(qcols, cfg, args.source_sample)
    Q = {"w": np.asarray(qcols["weight"], dtype=np.float64),
         "t": np.asarray(qcols["isTight"]).astype(float),
         "cone": np.asarray(qcols["mu_conept"], dtype=np.float64),
         "ev_njet40": np.asarray(qcols["ev_njet40"], dtype=np.float64),
         "ev_met": np.asarray(qcols["ev_met"], dtype=np.float64),
         "ev_mt": np.asarray(qcols["ev_mt"], dtype=np.float64),
         "jet_nconst": np.asarray(qcols["jet_nconst"], dtype=np.float64),
         "f_flat": q_flat,
         "f_nn": ff.fake_rate({k: v for k, v in qcols.items()}),
         "flav": ak.to_numpy(ak.from_parquet(args.source_ntuples,
                                             columns=["flavor"])["flavor"])}
    del qcols

    fig_trend(Q, T, out)
    fig_trend_both(Q, T, out)
    fig_population(Q, T, out)
    fig_cone_regions(Q, T, out)
    fig_flavour(Q, T, out)


# ------------------------------------------- jet-local feature-set comparison
#
# The question these figures answer: `paper5` transfers QCD -> ttbar worse than
# the binned map because its most load-bearing inputs (M_T, MET) mean different
# things in the two processes. Does replacing them with variables of the JET
# that made the fake — secondary vertex, constituent multiplicity — fix it?
#
# Every number is read from disk at build time: `transfer/<arm>/transfer.json`
# for the transfer ratios and `models/nff_qcd_<arm>.meta.json` for AUC and the
# self-closure. Nothing is typed into a slide.

def arm_rows(models: Path, transfer_dir: Path, arms,
             source: str = "qcd") -> list[dict]:
    """One record per arm: features, AUC, self-closure, transfer ratios.

    Arms whose files are missing are skipped with a warning rather than
    crashing, so a deck can be built while the tail of the queue is still
    training.
    """
    rows = []
    for arm in arms:
        mpath = models / f"nff_{source}_{arm}.meta.json"
        tpath = transfer_dir / arm / "transfer.json"
        if not (mpath.exists() and tpath.exists()):
            log.warning("skipping %s: missing %s", arm,
                        mpath if not mpath.exists() else tpath)
            continue
        m = json.loads(mpath.read_text())
        t = json.loads(tpath.read_text())
        rows.append({
            "arm": arm,
            "added": ARM_LABEL.get(arm, arm),
            "njet": arm.endswith("j"),
            "numerical": m["features"]["numerical"],
            "categorical": m["features"]["categorical"],
            "auc": m["test_auc"],
            "self_closure": m["test_closure"],
            "n_params": m["n_parameters"],
            "rate": t["estimators"]["neural"]["rate_ratio"],
            "matrix": t["estimators"]["neural"]["matrix_ratio"],
            "n_clamp": t["estimators"]["neural"]["n_clamp"],
            "top1": t["estimators"]["neural"]["top1pct"],
            "diff": t["differential"]["neural"],
        })
    return rows


def reference_row(transfer_json: Path) -> dict:
    """The flat binned map and the `paper5` arm, from the original transfer run.

    These are the two lines everything is measured against: `flat` is what
    bkg.cc deploys today, `paper5` is the paper's own feature set.
    """
    t = json.loads(Path(transfer_json).read_text())
    return {
        # The target sample this transfer test ran over, so the per-muon chart
        # can print its own size rather than carry it as typed-in text.
        "n_rows": t["n_rows"], "truth": t["truth"],
        "flat": {"rate": t["estimators"]["flat"]["rate_ratio"],
                 "matrix": t["estimators"]["flat"]["matrix_ratio"],
                 "n_clamp": t["estimators"]["flat"]["n_clamp"],
                 "top1": t["estimators"]["flat"]["top1pct"],
                 "diff": t["differential"]["flat"]},
        "paper5": {"rate": t["estimators"]["neural"]["rate_ratio"],
                   "matrix": t["estimators"]["neural"]["matrix_ratio"],
                   "n_clamp": t["estimators"]["neural"]["n_clamp"],
                   "top1": t["estimators"]["neural"]["top1pct"],
                   "diff": t["differential"]["neural"]},
        "truth": t["truth"],
    }


def fig_feature_transfer(rows, ref, out: Path):
    """The headline: every arm's QCD->ttbar ratio against the binned map.

    Both forms are shown because they answer different questions — `rate` is
    whether the fake rate transports, `matrix` is whether it is usable in
    bkg.cc, which is the harder bar. Perfect is 1.0; the binned map's value is
    drawn as a vertical line because beating IT, not reaching 1.0, is what
    would make any of this worth deploying.
    """
    order = [r for r in rows if not r["njet"]] + [r for r in rows if r["njet"]]
    labels = [f"{r['arm']}   {r['added']}" for r in order]
    y = np.arange(len(order))[::-1]

    fig, ax = plt.subplots(figsize=(13.0, 0.40 * len(order) + 1.9))
    handles = []
    for key, marker, col, lab in (("rate", "o", "#1a5276", "rate form"),
                                  ("matrix", "s", "#a93226", "matrix form (bkg.cc)")):
        h, = ax.plot([r[key] for r in order], y, marker, color=col, ms=8,
                     mfc="none" if key == "matrix" else col, label=lab, ls="none")
        handles.append(h)
        # The references belong in the legend, not as rotated text on the axes:
        # with four lines (two forms x two references) the in-plot labels
        # collided with the title and were unreadable.
        handles.append(ax.axvline(ref["flat"][key], color=col, ls="--", lw=1.2,
                                  alpha=0.85,
                                  label=f"binned map, {lab.split()[0]}"))
        handles.append(ax.axvline(ref["paper5"][key], color=col, ls=":", lw=1.4,
                                  alpha=0.85,
                                  label=f"paper5, {lab.split()[0]}"))

    ax.axvline(1.0, color="k", lw=1.4, label="truth")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("predicted / truth on ttbar   (1.0 = perfect)")
    ax.grid(alpha=0.3, axis="x")
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower right")
    ax.set_title("QCD-measured fake rate applied to ttbar", fontsize=12)
    save(fig, out / "F_transfer_arms.png")


def fig_arm_table(rows, ref, out: Path, refs=("flat", "paper5"), stem="",
                  labels=None):
    """Same numbers as a table, plus what each arm paid for them on QCD.

    Named `fig_arm_table`, not `fig_feature_table` — that name is already the
    appendix figure listing one model's inputs, used by the QCD/TTLJ decks.
    """
    # Every feature the arm actually uses, not just what it adds to the base.
    # Listing only the additions meant the reader had to remember the base from
    # a slide four back, which is exactly the wrong thing to ask of a table.
    # `era` is dropped because every arm carries it, and so are the derived
    # `<feat>__isnan` indicators, which are not choices — data.py adds one
    # automatically for each input that can be missing.
    SHORT = {"mu_conept": "conePt", "mu_pt": "mu_pt", "mu_abseta": "|eta|",
             "ev_met": "MET", "ev_mt": "M_T", "ev_njet40": "N_jet"}

    # A very long list overflows its cell and paints over the neighbouring rows
    # — matplotlib tables do not clip. `sv9` carries 27 features and did exactly
    # that. Past a budget the list is summarised instead, since a 27-name string
    # is unreadable at this size anyway; the full list stays in nff.yaml.
    FEAT_CHARS = 78

    def feats(r):
        cols = list(r["numerical"]) + [c for c in r["categorical"]
                                       if c != "era" and "__isnan" not in c]
        names = [SHORT.get(c, c) for c in cols]
        s = ", ".join(names)
        if len(s) <= FEAT_CHARS:
            return s
        kept, n = [], 0
        for x in names:
            if n + len(x) + 2 > FEAT_CHARS - 18:
                break
            kept.append(x); n += len(x) + 2
        return ", ".join(kept) + f", ... ({len(names)} total)"

    order = [r for r in rows if not r["njet"]] + [r for r in rows if r["njet"]]
    REF_ROW = {
        "flat": ["flat map (deployed)", "conePt, |eta|", "—", "—"],
        "paper5": ["paper5 (the paper's set)",
                   "conePt, |eta|, MET, M_T, N_jet", "0.7179", "1.009"],
    }
    labels = labels or {}
    for k, lab in labels.items():
        if k in REF_ROW:
            REF_ROW[k] = [lab] + REF_ROW[k][1:]
    body = [REF_ROW[k] + [f"{ref[k]['rate']:.3f}", f"{ref[k]['matrix']:.3f}",
                          f"{ref[k]['n_clamp']:d}",
                          f"{100*ref[k]['top1']:.1f}%"]
            for k in refs]
    for r in order:
        body.append([r["arm"], feats(r), f"{r['auc']:.4f}",
                     f"{r['self_closure']:.3f}", f"{r['rate']:.3f}",
                     f"{r['matrix']:.3f}", f"{r['n_clamp']:d}",
                     f"{100*r['top1']:.1f}%"])
    # One chip per row in the palette the bar charts use. `refs` carries the
    # real key (`flat`) while the row's first cell is a display label
    # ("flat map (deployed)"), so the colour is looked up on the key, not the
    # label; arms are looked up on both, since --rename may have relabelled them.
    chips = [arm_color(k) for k in refs] + \
            [arm_color(r["arm"], next((o for o, n in labels.items()
                                       if n == r["arm"]), r["arm"]))
             for r in order]
    fig, ax = plt.subplots(figsize=(15.2, 0.34 * len(body) + 1.6))
    _table(ax, body, ["arm", "features  (every arm also has era)", "QCD AUC",
                      "QCD closure", "rate / truth", "matrix / truth",
                      "n_clamp", "top 1%"],
           [0.13, 0.36, 0.09, 0.10, 0.10, 0.11, 0.08, 0.08],
           swatches=chips)
    save(fig, out / f"F_arm_table{stem}.png")


def fig_feature_auc(rows, ref, out: Path):
    """AUC on QCD against transfer error on ttbar — the whole tension in one plot.

    A model can only be judged on the sample it was fitted to by AUC, and that
    is exactly the number that does not predict whether it transports. If the
    points show no trend, that is the result.
    """
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for njet, marker, lab in ((False, "o", "no $N_{jet}$"),
                              (True, "^", "with $N_{jet}$")):
        sel = [r for r in rows if r["njet"] == njet]
        if not sel:
            continue
        ax.plot([r["auc"] for r in sel], [r["matrix"] for r in sel], marker,
                ms=9, mfc="none", color=ACC, label=lab, ls="none")
        for r in sel:
            ax.annotate(r["arm"], (r["auc"], r["matrix"]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points", color=INK)
    ax.axhline(ref["flat"]["matrix"], color="#a93226", ls="--", lw=1.2,
               label="binned map")
    ax.axhline(ref["paper5"]["matrix"], color="#555555", ls=":", lw=1.2,
               label="paper5")
    ax.axhline(1.0, color="k", lw=1.2)
    ax.set_xlabel("test AUC on QCD (where it was fitted)")
    ax.set_ylabel("matrix prediction / truth on ttbar")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, frameon=False)
    save(fig, out / "F_auc_vs_transfer.png")


def fig_feature_diff(rows, ref, out: Path, pick=None):
    """Transfer ratio vs conePt for the binned map, paper5 and selected arms.

    The inclusive number can hide compensating errors; conePt is where the
    previous failure was largest (QCD has 2.9% of its weight above 50 GeV,
    ttbar 18.7%), so it is the axis worth resolving.
    """
    pick = pick or [r["arm"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    for ax, key, lab in ((axes[0], "rate_ratio", "rate form"),
                         (axes[1], "matrix_ratio", "matrix form (bkg.cc)")):
        base = ref["flat"]["diff"]["ptcorr"]
        x = np.arange(len(base))
        tags = [f"{r['edges'][0]:g}-{r['edges'][1]:g}" for r in base]
        ax.plot(x, [r[key] for r in base], "o-", color="#a93226", lw=2,
                ms=6, label="binned map")
        ax.plot(x, [r[key] for r in ref["paper5"]["diff"]["ptcorr"]], "s--",
                color="#555555", lw=1.6, ms=6, mfc="none", label="paper5")
        for r in rows:
            if r["arm"] not in pick:
                continue
            ax.plot(x, [q[key] for q in r["diff"]["ptcorr"]], "-", lw=1.4,
                    marker=".", ms=8, label=r["arm"])
        ax.axhline(1.0, color="k", lw=1.0, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel(r"$p_T^{corr}$ bin [GeV]")
        ax.set_ylabel("predicted / truth")
        ax.set_title(lab, fontsize=11)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    save(fig, out / "F_diff_conept.png")


CLOSURE_LEGEND = ("Red = the binned map bkg.cc deploys today   ·   "
                  "grey = paper5   ·   blue = jet-local arms   ·   "
                  "pale blue = the same arm with $N_{jet}$ added")
# The POG-WP validation has no published map to deploy and no N_jet twins, so
# the legend would be describing colours that are not on the page.
CLOSURE_LEGEND_POG = ("Red = the binned map measured on QCD with this same WP"
                      "   ·   grey = paper5   ·   blue = jet-local arms")


def wp_note(cfg: dict) -> tuple[str, str]:
    """(subtitle clause, legend line) for whichever working point is in play.

    A config with a `label:` block is measuring a WP other than the analyzer's,
    and a chart that does not say so is the easiest possible thing to misread
    next to its twin from the other WP.
    """
    if not cfg.get("label"):
        return ("", CLOSURE_LEGEND)
    cuts = " and ".join(f"{c} {o} {v}" for c, o, v in cfg["label"]["all"])
    return (f"  ·  tight = {cuts}", CLOSURE_LEGEND_POG)


def _bar_ylim(vals, stem):
    """(lo, hi) for the bar chart.

    The full 21-arm charts keep the range they have always had, so the figures
    already in the deck do not move. A narrowed chart (a `stem` is set) would
    waste most of that range on empty space, so it gets one fitted to its own
    bars — still truncated below 1, which the footnote says.
    """
    if not stem:
        return (0.95, 1.34)
    keep = [v for v in vals if v < 100]          # a leaking arm is off-scale
    lo = min(keep + [1.0]) - 0.02
    hi = max(keep + [1.0]) + 0.03
    return (round(lo, 2), round(hi, 2))


def _closure_bars(names, vals, njet, ylim, title, subtitle, caption, path,
                  legend=CLOSURE_LEGEND, tight=False, kinds=None, errs=None, key=True):
    """One panel of the inclusive-closure comparison.

    Layout copied from `fakeflavor/plots/qcd_noml/A_auc_summary.png`: bars, the
    value printed on each, one clearly marked reference line, a truncated y-axis
    that says so. `njet` marks which bars are the N_jet twins so they read as a
    family without needing a legend.
    """
    # `kinds` keeps the colour keyed to what the bar IS, so a bar can be
    # relabelled ("flat" -> "binned") without turning blue.
    kinds = kinds or names
    # `n` is checked as well as `k` so that paper5 keeps its grey when it is a
    # trained ARM rather than a reference row — which is what it is in Run 3,
    # where it was trained instead of being carried over as a reference line.
    cols = [arm_color(k, n) or (C_LOOSE if k == "flat" else GREY
            if "paper5" in (k, n) else ("#7fb3d5" if j else ACC))
            for k, n, j in zip(kinds, names, njet)]
    # Every bar a known arm -> the caller's legend ("blue = jet-local arms")
    # describes a colour scheme that is no longer in use. Build the key from
    # ARM_COLORS itself so it can never disagree with the bars above it.
    if all(arm_color(k, n) for k, n in zip(kinds, names)):
        legend = "   ·   ".join(
            f"{n} = {ARM_COLOR_NAMES.get(arm_color(k, n), arm_color(k, n))}"
            for k, n in zip(kinds, names))

    x = np.arange(len(names))
    span = ylim[1] - ylim[0]

    fig, ax = plt.subplots(figsize=(11.4, 5.6))
    # Error bars only where they were passed. The per-muon chart has 10^6 muons
    # and its errors are invisible; the trilepton chart has ~10^2 events, and
    # there the top arms are within 1 sigma of each other — drawing the bars is
    # the difference between a ranking and a ranking the reader can trust.
    # An off-scale bar gets no error bar: it would be drawn from a value above
    # the frame and render as a full-height line through the panel.
    e_draw = None
    if errs is not None:
        e_draw = np.array(errs, dtype=float).copy()
        e_draw[np.asarray(vals, dtype=float) > ylim[1]] = np.nan
    ax.bar(x, vals, 0.68, color=cols, edgecolor=INK, linewidth=0.6,
           yerr=e_draw, ecolor=INK,
           error_kw=dict(elinewidth=1.3, capsize=3.5, capthick=1.3))
    for xi, v in zip(x, vals):
        if v < ylim[0]:
            # Off the BOTTOM. A negative ratio is what a diverging estimator
            # produces in the trilepton region, where the matrix weight carries
            # (-1)^(n_fail+1); without this the bar is silently clipped and
            # reads as "slightly below the others" instead of "nonsense".
            lab = f"{v:.2f}" if abs(v) < 100 else f"{v:.0e}".replace("e+0", "e")
            # NOT white, unlike the off-the-top case: a bar below the frame
            # occupies none of it, so there is nothing to write on and white
            # text is simply invisible on the background.
            ax.text(xi, ylim[0] + 0.04 * span, lab + "\n(off scale)",
                    ha="center", va="bottom", fontsize=9.5, color=P_BAD,
                    fontweight="bold")
        elif v > ylim[1]:
            # Off the top of the frame, so the value goes INSIDE the bar —
            # above the frame it would simply not be drawn.
            # A leaking arm can be O(1e4), and "21408.65" is wider than the
            # bar — it gets clipped and reads as a different, smaller number.
            lab = f"{v:.2f}" if v < 100 else f"{v:.0e}".replace("e+0", "e")
            ax.text(xi, ylim[1] - 0.05 * span, lab + "\n(off scale)",
                    ha="center", va="top", fontsize=9.5, color="white",
                    fontweight="bold")
        elif tight and abs(v - 1.0) < 0.045 * span:
            # A narrowed chart has a small span, so a bar sitting within a few
            # thousandths of truth puts its label straight through the dashed
            # line. Inside the bar it is still legible and the line stays clean.
            ax.text(xi, v - 0.02 * span, f"{v:.3f}", ha="center", va="top",
                    fontsize=10.5, color="white", fontweight="bold")
        else:
            # Clear the error bar's upper cap when there is one, or the label
            # sits on top of it and both become hard to read. Never past the
            # frame, though — fig.text does no clipping and the label would
            # simply vanish.
            top = v + (errs[xi] if errs is not None else 0.0)
            y = min(top + 0.012 * span, ylim[1] - 0.045 * span)
            ax.text(xi, y, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=10.5, color=INK,
                    fontweight="bold" if abs(v - 1) < 0.02 else "normal")
    ax.axhline(1.0, color=INK, lw=1.6, ls="--")
    # Left of the first bar: on the right it collided with the last value label.
    ax.text(-0.62, 1.0, "truth", va="bottom", ha="left", fontsize=9.5,
            color=INK, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=11)
    ax.set_xlim(-0.7, len(names) - 0.3)
    ax.set_ylim(*ylim)
    ax.set_ylabel("predicted / truth")
    ax.grid(alpha=0.3, axis="y")
    ax.set_axisbelow(True)
    # Bottom-right on the full chart, where no bar reaches; on a narrowed one
    # the last bar is wide enough to sit under it, so it goes to the top.
    ax.text(0.99, 0.98 if tight else 0.02, f"y-axis truncated at {ylim[0]:g}",
            transform=ax.transAxes, ha="right",
            va="top" if tight else "bottom", fontsize=8.5,
            style="italic", color=P_BAD)

    fig.suptitle(title, fontsize=14)
    # A one-line subtitle is centred and simply runs off both edges once it is
    # long enough — silently, since fig.text does no clipping. Wrap it, and give
    # the axes back the room a second line takes.
    sub = "\n".join(textwrap.wrap(subtitle, 132))
    n_sub = sub.count("\n") + 1
    fig.text(0.5, 0.905, sub, ha="center", va="top", fontsize=10.5, color=INK,
             linespacing=1.45)
    # caption="" draws none and gives its band back to the axes (plots/idcase run3_*)
    if caption:
        fig.text(0.5, 0.055, "\n".join(textwrap.wrap(caption, 155)), ha="center",
                 fontsize=9, style="italic", color=GREY)
    # key=False drops the "binned = red · ..." colour key line as well
    if key:
        fig.text(0.5, 0.012, legend, ha="center", fontsize=9,
                 style="italic", color=GREY)
    fig.subplots_adjust(bottom=0.28 if caption else (0.22 if key else 0.19),
                        top=0.845 - 0.035 * (n_sub - 1),
                        left=0.085, right=0.98)
    save(fig, path, tight=False)


def fig_factorial(rows, trilep_npz, out: Path):
    """The 2x2 in {sv_masssum} x {jet_nconst}, which is why sv5 exists.

    sv3 is the best arm in the study, but sv3 changes two things at once
    against the control. These four arms differ by exactly one variable along
    each axis, so the marginal effect of each is readable directly — and that
    is not something a twelve-bar chart can show.
    """
    by_arm = {r["arm"]: r for r in rows}
    tz = np.load(trilep_npz)
    obs = float(tz["truth_total"][0])

    def cell(arm):
        r = by_arm.get(arm)
        if r is None:
            return None
        ev = (float(tz[f"total_{arm}"][0]) / obs
              if f"total_{arm}" in tz.files else float("nan"))
        return arm, r["matrix"], ev

    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.axis("off")
    for (has_m, has_n), arm in FACTORIAL.items():
        c = cell(arm)
        x, y = (1 if has_n else 0), (0 if has_m else 1)   # row 0 = top
        if c is None:
            ax.add_patch(plt.Rectangle((x, y), 1, 1, fc="#f2f2f2",
                                       ec=INK, lw=1.2))
            ax.text(x + .5, y + .5, "not trained", ha="center", va="center",
                    fontsize=13, color=GREY, style="italic")
            continue
        name, mu, ev = c
        # Colour by distance from truth, so the best cell is obvious without
        # reading four numbers first.
        d = min(abs(mu - 1.0) / 0.12, 1.0)
        ax.add_patch(plt.Rectangle((x, y), 1, 1,
                                   fc=plt.cm.RdYlGn_r(0.12 + 0.75 * d),
                                   ec=INK, lw=1.2, alpha=0.85))
        ax.text(x + .5, y + .72, name, ha="center", va="center", fontsize=17,
                fontweight="bold", color=INK)
        ax.text(x + .5, y + .45, f"{mu:.3f}", ha="center", va="center",
                fontsize=20, color=INK)
        ax.text(x + .5, y + .28, "per muon", ha="center", va="center",
                fontsize=9, color=GREY)
        ax.text(x + .5, y + .14, f"{ev:.3f}   per event", ha="center",
                va="center", fontsize=11, color=INK)

    ax.text(0.5, 2.08, "no jet_nconst", ha="center", fontsize=13)
    ax.text(1.5, 2.08, "+ jet_nconst", ha="center", fontsize=13,
            fontweight="bold")
    ax.text(-0.06, 1.5, "no sv_masssum", ha="right", va="center", fontsize=13,
            rotation=90)
    ax.text(-0.06, 0.5, "+ sv_masssum", ha="right", va="center", fontsize=13,
            rotation=90, fontweight="bold")

    fig.suptitle("Which variable does the work?", fontsize=15)
    fig.text(0.5, 0.925,
             "matrix / truth, per muon (large) and per event (small).  All four "
             "arms also carry conePt, |$\\eta$| and era.",
             ha="center", fontsize=10.5, color=INK)
    fig.text(0.5, 0.055,
             "Across a row: the effect of jet_nconst at fixed sv_masssum.   "
             "Down a column: the effect of sv_masssum at fixed jet_nconst.",
             ha="center", fontsize=9.5, style="italic", color=GREY)
    fig.text(0.5, 0.015,
             "Every other comparison in this study moves more than one "
             "variable at a time.",
             ha="center", fontsize=9.5, style="italic", color=GREY)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.10)
    save(fig, out / "F_factorial.png", tight=False)


def fig_closure_bars(rows, ref, trilep_npz, out: Path, want=None,
                     wp=("", CLOSURE_LEGEND), refs=("flat", "paper5"),
                     stem="", labels=None, note=""):
    """The inclusive closure number, and nothing else — one figure per test.

    Everything else in this study is differential: ratios against conePt, six
    panels of histograms, chi2 per panel. These two answer only "which
    estimator is closest to truth overall", in each of the two closures. Kept as
    separate files rather than one two-panel figure so each gets a full slide.

    (a) is the fake-rate measurement region in the MATRIX form, because that is
    the sum bkg.cc actually computes. (b) is the AN's trilepton event closure,
    which shares no events and no observables with (a).

    `want` is build_features' figure filter; the two halves are independently
    selectable so adding an arm to one chart need not rewrite the other.
    """
    want = want or (lambda _name: True)
    order = [r for r in rows if not r["njet"]] + [r for r in rows if r["njet"]]
    refs = list(refs)
    labels = labels or {}
    names = [labels.get(k, k) for k in refs] + [r["arm"] for r in order]
    njet = [False] * len(refs) + [r["njet"] for r in order]
    # Colour key per bar, so both charts colour the same bar the same way even
    # though the event chart carries a subset of the names.
    kinds_by_name = dict(zip(names, refs + ["arm"] * len(order)))
    # The stock legend names colours; drop the clauses whose colour is not on
    # this particular page rather than describing bars that are not there.
    legend = wp[1]
    if legend is CLOSURE_LEGEND:
        parts = ["Red = the binned map bkg.cc deploys today"]
        # `names`, not `refs`: paper5 keeps its grey when it is a trained arm
        # rather than a reference line (Run 3), and a grey bar with no clause
        # explaining it is worse than no legend at all.
        if "paper5" in names:
            parts.append("grey = paper5")
        parts.append("blue = jet-local arms")
        if any(njet):
            parts.append("pale blue = the same arm with $N_{jet}$ added")
        legend = "   ·   ".join(parts)

    if want("closure_bars_muon"):
        _closure_bars(
            names,
            [ref[k]["matrix"] for k in refs]
            + [r["matrix"] for r in order],
            njet, _bar_ylim([ref[k]["matrix"] for k in refs]
                            + [r["matrix"] for r in order], stem),
            "Inclusive closure PER MUON — where the fake rate was measured",
            "1 loose $\\mu$ + away jet > 40 GeV, no MET/$M_T$ cut  ·  "
            f"{ref['n_rows'] / 1e6:.2f}M muons  ·  Observed = {ref['truth']:,.0f} "
            "tight $\\mu$  ·  matrix form, the sum bkg.cc computes"
            + wp[0] + note,
            "Huge statistics, so this separates arms 0.005 apart — but it sits in "
            "the same kind of event the fake rate was fitted in, so agreement here "
            "is necessary and not sufficient.",
            out / f"F_closure_bars_muon{stem}.png", legend, bool(stem),
            refs + ["arm"] * len(order))

    if not want("closure_bars_event") or trilep_npz is None:
        return
    tz = np.load(trilep_npz)
    obs = float(tz["truth_total"][0])
    have = [n for n in names if f"total_{n}" in tz.files]
    # Provenance comes off the npz, not out of this string. The aggregate has
    # already been re-dumped once with a different --closnff-glob, and a typed-in
    # yield goes stale silently while every ratio on the slide stays right. Older
    # npz predate the two provenance keys, so both fall back to what they said.
    n_era = len(tz["eras"]) if "eras" in tz.files else 4
    n_ev = (f"{int(tz['n_events'][0]):,} events  ·  "
            if "n_events" in tz.files else "")
    samp = ("+".join(str(x).replace("_powheg", "") for x in tz["samples"])
            if "samples" in tz.files else "TTLL + TTLJ")
    ev_njet = [njet[names.index(n)] for n in have]
    # Only the N_jet-twin sentence assumes there ARE twins on the chart. A
    # narrowed run (Run 3 carries no `j` arms) would otherwise ship a caption
    # describing bars that are not there.
    cap = "Shares no events and no observables with the per-muon test."
    if any(ev_njet):
        cap += (" The $N_{jet}$ twins are far worse here than there, because "
                "this selection demands $\\geq$2 jets while QCD is 89% one-jet "
                "— the extrapolation the per-muon test could not show.")
    else:
        cap += (" Only ~$10^2$ events survive it, so the error bars are the "
                "point: arms that overlap are not ordered by this test.")
    # Statistical error on Expected/Observed. Both terms are Poisson-like sums
    # of weights and are measured on different events (SR vs SB), so they add in
    # quadrature rather than partially cancelling.
    obs_err = (float(tz["truth_total_err"][0])
               if "truth_total_err" in tz.files else 0.0)
    errs = None
    if all(f"total_{n}_err" in tz.files for n in have):
        errs = []
        for n in have:
            r = float(tz[f"total_{n}"][0]) / obs
            e = float(tz[f"total_{n}_err"][0]) / obs
            errs.append(np.hypot(e, r * obs_err / obs) if obs_err else e)
    _closure_bars(
        have, [float(tz[f"total_{n}"][0]) / obs for n in have],
        ev_njet, (0.95, 1.25),
        "Inclusive closure PER EVENT — where the fake rate is applied",
        "3$\\mu$, $\\geq$2 jets, $\\geq$1 b-tag (AN-25-154 Fig. 50)  ·  "
        f"{n_ev}Observed = {obs:.1f} all-tight events  ·  {samp}, {n_era} eras"
        + note,
        cap, out / "F_closure_bars_event.png", legend,
        kinds=[kinds_by_name.get(n, n) for n in have], errs=errs)


# The three columns of fig_why_nconst: the input that transfers and the two
# that do not. Edges are chosen so every bin holds enough QCD weight to carry an
# error bar, and so the tt-only tails of M_T / MET are visible as separate bins
# rather than swallowed by an overflow.
WHY_VARS = (
    ("jet_nconst", np.array([0, 7, 10, 13, 16, 19, 22, 25, 30, 40.]),
     "transfers"),
    ("ev_mt", np.array([0, 15, 30, 45, 60, 75, 90, 120, 160, 250.]),
     "does not"),
    ("ev_met", np.array([0, 10, 20, 30, 40, 60, 80, 110, 150, 250.]),
     "does not"),
)
WHY_CONEPT_MIN = 20.0


def _profile(x, w, t, edges):
    """Weighted f = sum(w t)/sum(w) per bin, its error, and the normalized p(x).

    The error is the weighted binomial sqrt(sum w^2 (t - f)^2) / sum w, not
    sqrt(f(1-f)/N): the QCD weights span pT-hat bins many decades apart, so an
    unweighted count would understate the error in exactly the bins where a
    single high-weight event dominates.
    """
    f = np.full(len(edges) - 1, np.nan)
    e = np.zeros_like(f)
    pop = np.zeros_like(f)
    tot = w.sum()
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x < hi)
        W = w[m].sum()
        pop[i] = W / tot
        if W <= 0:
            continue
        f[i] = (w * t)[m].sum() / W
        e[i] = np.sqrt((w[m] ** 2 * (t[m] - f[i]) ** 2).sum()) / W
    return f, e, pop


def fig_why_nconst(qcd_parquet, ttlj_parquet, out: Path):
    """Why a feature that DIFFERS between the samples is the one that transfers.

    The flavour / origin BDTs rank features by how much p(x) differs between QCD
    and ttbar, and by that measure jet_nconst is the single most separating
    input (FR_1.pdf p.11). That reads as a reason to distrust it, and it is the
    obvious objection to sv3. It is the wrong measure.

    The matrix method is unbiased when f(x) is the SAME FUNCTION in the sample
    the rate was fitted in and the sample it is applied to. Whether p(x) differs
    is a separate question — and a large difference in p(x) is not a liability,
    it is the size of the bias the binned map is already making by averaging
    over x inside a (conePt, |eta|) cell.

    Top row is f(x), bottom row is p(x), so the two questions are stacked. Read
    down each column:

      jet_nconst  f falls by 4.4x in QCD and 4.5x in ttbar — same steep curve —
                  while ttbar carries twice QCD's high-nconst fraction. Same
                  function, different population: the map is wrong, and giving
                  the network x fixes it.
      M_T, MET    f is nearly flat in each sample, so there is little real f
                  information to carry, AND ttbar populates a tail where QCD had
                  almost no events. The network fits QCD's empty tail and
                  extrapolates it over a quarter of the target.
    """
    cols = ["mu_conept", "isTight", "weight"] + [v for v, _, _ in WHY_VARS]
    D_ = {}
    for tag, path in (("QCD", qcd_parquet), ("ttbar", ttlj_parquet)):
        arr = ak.from_parquet(path, columns=cols)
        d = {c: np.asarray(ak.to_numpy(arr[c])) for c in cols}
        # One conePt cut on both samples. Without it the columns below would
        # also be showing the two samples' different conePt spectra, which is
        # the effect the binned map already handles.
        keep = np.asarray(d["mu_conept"], dtype=np.float64) > WHY_CONEPT_MIN
        D_[tag] = {c: v[keep] for c, v in d.items()}

    C = {"QCD": C_LOOSE, "ttbar": C_TIGHT}
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.0), sharex="col")

    for j, (var, edges, verdict) in enumerate(WHY_VARS):
        ax_f, ax_p = axes[0, j], axes[1, j]
        mid = 0.5 * (edges[:-1] + edges[1:])
        wid = np.diff(edges)
        prof = {}
        for tag in ("QCD", "ttbar"):
            d = D_[tag]
            prof[tag] = _profile(np.asarray(d[var], dtype=np.float64),
                                 np.asarray(d["weight"], dtype=np.float64),
                                 np.asarray(d["isTight"]).astype(float), edges)
            f, e, pop = prof[tag]
            ax_f.errorbar(mid, f, yerr=e, xerr=wid / 2, fmt="o", ms=4, lw=1.2,
                          color=C[tag], label=tag, capsize=0)
            ax_p.step(np.r_[edges[0], edges], np.r_[0, pop, 0], where="post",
                      color=C[tag], lw=1.5, label=tag)

        # How much of ttbar sits where QCD had essentially no statistics. This
        # is the quantity that decides whether the network is interpolating or
        # inventing, and it is 0.8% -> 22% for M_T.
        thin = prof["QCD"][2] < 0.01
        leak = prof["ttbar"][2][thin].sum()
        ax_f.set_title(f"{LABEL.get(var, var)}   —   {verdict}",
                       fontsize=11.5, color=INK)
        # Headroom first, then the annotation into it: f spans 0.04-0.40 in the
        # nconst panel and 0.09-0.16 in the other two, so no fixed corner is
        # free in all three unless the axis makes one.
        top = np.nanmax([np.nanmax(prof[t][0] + prof[t][1])
                         for t in ("QCD", "ttbar")])
        ax_f.set_ylim(0, 1.30 * top)
        ax_f.text(0.97, 0.96,
                  f"ttbar where QCD is empty: {100 * leak:.0f}%",
                  transform=ax_f.transAxes, ha="right", va="top", fontsize=9,
                  style="italic", color=P_BAD if leak > 0.05 else P_GOOD)
        for a in (ax_f, ax_p):
            a.grid(alpha=0.3)
            a.set_axisbelow(True)
        ax_p.set_xlabel(LABEL.get(var, var))
        if j == 0:
            ax_f.set_ylabel("fake rate $f$  (truth)")
            ax_p.set_ylabel("fraction of loose muons")
            ax_f.legend(fontsize=9, frameon=False, loc="lower left")

    fig.suptitle("Why the most process-dependent input is the one that transfers",
                 fontsize=14.5)
    fig.text(0.5, 0.925,
             "Top: $f(x)$ measured in each sample.  Bottom: the population "
             f"$p(x)$.  Both after conePt > {WHY_CONEPT_MIN:g} GeV.",
             ha="center", fontsize=10.5, color=INK)
    fig.text(0.5, 0.055,
             "The matrix method is unbiased when $f(x)$ is the same FUNCTION in "
             "both samples. That $p(x)$ differs is a separate question — and the "
             "size of that difference is the size of the bias the binned map "
             "makes by averaging over $x$.",
             ha="center", fontsize=9, style="italic", color=GREY)
    fig.text(0.5, 0.015,
             "$N_{const}$: same steep curve, shifted population — the map is "
             "wrong and the network can fix it.   $M_T$ / MET: flat $f$, and a "
             "ttbar tail where QCD had no events to learn from.",
             ha="center", fontsize=9, style="italic", color=GREY)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.855, bottom=0.135,
                        hspace=0.18, wspace=0.24)
    save(fig, out / "F_why_nconst.png", tight=False)


# The two jet-local inputs sv3 adds, and the binning the data/MC figure uses.
# sv_masssum is 0 for a jet with no reconstructed vertex, which is a physical
# value and not a missing one, so the first bin is deliberately narrow.
# Binning for the data/MC comparison. `mu_conept` uses the reference map's own
# edges so the panel reads directly against the thing being validated;
# `mu_abseta` is finer than the map's three bins because a three-bin shape
# comparison cannot show a trend.
DATAMC_BINS = {
    "sv_masssum": np.array([0., 0.5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 12.]),
    "jet_nconst": np.arange(0.5, 40.5, 2.0),
    "jet_chmult": np.arange(-0.5, 30.5, 2.0),
    "jet_nemult": np.arange(-0.5, 20.5, 1.0),
    "mu_conept": np.array([10., 12., 14., 17., 20., 25., 30., 40., 50., 70., 100.]),
    "mu_abseta": np.linspace(0., 2.4, 13),
}
# The default pair is the two inputs `sv3` adds — the ones the MC-only study
# stands on. Kept as the default so the existing F_datamc figure is unchanged.
DATAMC_VARS = tuple((k, DATAMC_BINS[k]) for k in ("sv_masssum", "jet_nconst"))


def datamc_vars(names=None):
    """(name, edges) pairs for a requested subset, defaulting to DATAMC_VARS."""
    if not names:
        return DATAMC_VARS
    unknown = [n for n in names if n not in DATAMC_BINS]
    if unknown:
        raise SystemExit(f"no binning for {unknown}; "
                         f"have {sorted(DATAMC_BINS)}")
    return tuple((n, DATAMC_BINS[n]) for n in names)


def datamc_hists(data_parquet, qcd_parquet, select=None, variables=None) -> dict:
    """Load, era-match and histogram the data/MC comparison. ONE source of truth.

    Both renderings consume this — the matplotlib `fig_datamc` and the ROOT one
    in `closure_root.py --datamc` — so the two figures cannot quote different
    numbers for the same comparison.

    `data_parquet` is the prompt-subtracted measurement sample: data rows at
    w = +1 and prompt MC at -scale*w_MC, so every weighted sum below is already
    the subtraction. `select` applies the same MeasReg cut to the QCD MC, which
    carries no such cut of its own — without it the two would be compared over
    different regions and any difference would be that, not the modelling.

    Shapes are area-normalized: the absolute normalization is a cross section
    and a prescale, neither of which this comparison is about.
    """
    VARS = variables or DATAMC_VARS
    # sv_masssum is always read: the "no matched source jet" fraction quoted
    # under the figure is derived from it, whatever is being plotted.
    cols = [v for v, _ in VARS] + ["weight", "era", "path", "sv_masssum"]
    sel_cols = [str(c) for c, _, _ in (select or {}).get("all", [])]

    D = {}
    for tag, path in (("data", data_parquet), ("QCD MC", qcd_parquet)):
        arr = ak.from_parquet(path, columns=sorted(set(cols + sel_cols)))
        d = {}
        for c in set(cols + sel_cols):
            v = ak.to_numpy(arr[c])
            d[c] = (np.asarray(v).astype(str) if c == "era"
                    else np.asarray(v, dtype=np.float64))
        # The data parquet already carries the cut (applied in skim.py for
        # size); QCD MC does not, so it is applied here. Doing it twice is a
        # no-op, which is why it is unconditional.
        if sel_cols:
            m = np.ones(len(d["weight"]), dtype=bool)
            for c, op, val in select["all"]:
                m &= SELECT_OPS[op](d[str(c)], float(val))
            d = {k: v[m] for k, v in d.items()}
        D[tag] = d

    # Match the (era, trigger path) composition before comparing anything.
    #
    # Two separate normalisation mismatches make the raw sums incomparable, and
    # both cancel in the fake rate — which is measured per cell — but not in a
    # shape comparison:
    #
    #  * era. Data is weighted by each era's trigger PRESCALE, MC by
    #    lumi x cross section, so the four-era sums are different mixtures of
    #    the same eras. Measured on Run 2: the jet_nconst discrepancy is 20-23%
    #    in every single era but only 10.8% in the unmatched sum, and comparing
    #    2016 data against four-era MC gave 2.5%. Both smaller numbers are
    #    artefacts of the mixture, not agreement.
    #  * trigger path. `fake.cc` multiplies the MC's w_mu8 / w_mu17 by
    #    GetTriggerLumi(path) and leaves data at 1, so the Mu8 (conePt < 30) and
    #    Mu17 (conePt > 30) halves sit at completely different relative
    #    normalisations in the two samples. Measured: data/MC is flat at 0.43
    #    below the stitch and flat at 5.5 above it — a factor 13 step at exactly
    #    30 GeV. Left uncorrected this leaks into every variable correlated with
    #    conePt: jet_nconst reads 21.4% unmatched but 3.2 / 3.6% inside the two
    #    paths, and conePt itself reads 101% against 0.6 / 1.8%.
    #
    # So the match is on the PAIR, not on era alone.
    key = lambda d: np.char.add(np.char.add(d["era"], "/"),
                                d["path"].astype(int).astype(str))
    kd, kq = key(D["data"]), key(D["QCD MC"])
    groups = sorted(set(kd) & set(kq))
    wq = D["QCD MC"]["weight"]
    wd_tot, wq_tot = D["data"]["weight"].sum(), wq.sum()
    scale = np.zeros(len(wq))
    for g in groups:
        md, mq = kd == g, kq == g
        wq_g = wq[mq].sum()
        if wq_g:
            scale[mq] = (D["data"]["weight"][md].sum() / wd_tot) / (wq_g / wq_tot)
    D["QCD MC"] = dict(D["QCD MC"], weight=wq * scale)
    eras = sorted(set(D["data"]["era"]) & set(D["QCD MC"]["era"]))

    out = {"eras": eras, "vars": {}}
    for var, edges in VARS:
        h = {}
        for tag in ("data", "QCD MC"):
            x, w = D[tag][var], D[tag]["weight"]
            ok = np.isfinite(x)
            n, _ = np.histogram(x[ok], bins=edges, weights=w[ok])
            n2, _ = np.histogram(x[ok], bins=edges, weights=w[ok] ** 2)
            tot = n.sum()
            h[tag] = (n / tot, np.sqrt(n2) / abs(tot))
        r = h["data"][0] / h["QCD MC"][0]
        re_ = np.abs(r) * np.hypot(h["data"][1] / h["data"][0],
                                   h["QCD MC"][1] / h["QCD MC"][0])
        # The headline is POPULATION-WEIGHTED, not the worst bin. A shape
        # uncertainty is what the disagreement does to the estimate, and the
        # estimate is a sum over the population: sv_masssum's tail runs to
        # data/MC = 1.45 but carries ~1% of the muons, so a max would quote an
        # uncertainty an order of magnitude above anything it can cause. The
        # worst bin is still recorded, as the shape of the trend rather than
        # its size.
        ok = np.isfinite(r)
        pop = h["QCD MC"][0]
        wmean = float((pop[ok] * np.abs(r[ok] - 1)).sum() / pop[ok].sum())
        solid = ok & (pop > 0.01) & (h["data"][0] > 0.01)
        out["vars"][var] = {
            "edges": edges,
            "data": h["data"][0], "data_err": h["data"][1],
            "mc": h["QCD MC"][0], "mc_err": h["QCD MC"][1],
            "ratio": r, "ratio_err": re_,
            "weighted": wmean,
            "max": float(np.nanmax(np.abs(r[solid] - 1))) if solid.any() else np.nan,
        }
    out["missing"] = {t: 100 * float(np.isnan(D[t]["sv_masssum"]).mean())
                      for t in ("data", "QCD MC")}
    return out


def fig_datamc(data_parquet, qcd_parquet, out: Path, select=None):
    """Data vs QCD MC for the two inputs sv3 adds — the paper's Sec. 8 blocker.

    Everything in RESULTS 4c/4d/4f is simulation, and the objection that
    survives it is that `sv_masssum` and `jet_nconst` are exactly the kind of
    observable simulation gets wrong. A mismodelling of either biases the
    estimate in a way an MC-only study cannot see. This is the comparison that
    closes that, in the region the rate is measured in.

    All arithmetic lives in `datamc_hists`; this function only draws.
    """
    H = datamc_hists(data_parquet, qcd_parquet, select)
    C = {"data": INK, "QCD MC": C_TIGHT}
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.6), sharex="col",
                             gridspec_kw={"height_ratios": [2.6, 1]})
    worst = {}
    for j, (var, edges) in enumerate(DATAMC_VARS):
        v = H["vars"][var]
        ax, ax_r = axes[0, j], axes[1, j]
        mid = 0.5 * (edges[:-1] + edges[1:])
        for tag, key in (("data", "data"), ("QCD MC", "mc")):
            ax.errorbar(mid, v[key], yerr=v[key + "_err"], fmt="o", ms=4, lw=1.2,
                        color=C[tag], label=tag, capsize=0)
            ax.step(np.r_[edges[0], edges], np.r_[0, v[key], 0], where="post",
                    color=C[tag], lw=1.2, alpha=0.45)
        ax_r.errorbar(mid, v["ratio"], yerr=v["ratio_err"], fmt="o", ms=4,
                      lw=1.2, color=INK, capsize=0)
        ax_r.axhline(1.0, color=GREY, lw=1.0)
        worst[var] = {"weighted": v["weighted"], "max": v["max"]}
        ax_r.set_ylim(0.4, 1.6)
        ax_r.set_xlabel(LABEL.get(var, var))
        ax.set_title(f"{LABEL.get(var, var)}   —   population-weighted "
                     f"|data/MC - 1| = {100 * v['weighted']:.1f}%"
                     f"   (worst populated bin {100 * v['max']:.0f}%)",
                     fontsize=11)
        for a in (ax, ax_r):
            a.grid(alpha=0.3); a.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel("fraction of loose muons")
            ax_r.set_ylabel("data / MC")
            ax.legend(fontsize=9.5, frameon=False)

    miss = H["missing"]
    worst["_eras"] = H["eras"]
    fig.suptitle("Data vs simulation for the two inputs sv3 adds", fontsize=14)
    fig.text(0.5, 0.925,
             "Prompt-subtracted DoubleMuon against QCD_MuEnriched, both in the "
             "measurement region, MC reweighted onto the data's era "
             "composition. Area-normalized.",
             ha="center", fontsize=10.5, color=INK)
    fig.text(0.5, 0.022,
             f"No matched source jet: {miss['data']:.1f}% in data, "
             f"{miss['QCD MC']:.1f}% in MC — the 'is there a vertex' handle "
             f"itself. The population-weighted ratio is the shape "
             f"uncertainty this propagates into the non-prompt yield.",
             ha="center", fontsize=9, style="italic", color=GREY)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.855, bottom=0.115,
                        hspace=0.08, wspace=0.20)
    save(fig, out / "F_datamc.png", tight=False)
    return worst


def fig_missing(qcd_parquet, ttlj_parquet, out: Path):
    """How often each jet-local input does not exist, in each sample.

    This is a convention slide, not a result: the leading-SV variables are
    missing whenever the jet cone has no reconstructed vertex, and that rate
    differs between the samples for a physical reason (ttbar's fakes sit in
    b-jets more often). data.py imputes the value to the training mean and adds
    a binary indicator, so the network sees "no vertex" as its own state rather
    than as an average jet.
    """
    cols = ["sv_masssum", "sv_dr_jet", "sv_pangle", "jet_nconst"]
    frac = {}
    for tag, path in (("QCD", qcd_parquet), ("ttbar", ttlj_parquet)):
        arr = ak.from_parquet(path, columns=cols)
        frac[tag] = [float(np.isnan(np.asarray(ak.to_numpy(arr[c]),
                                               dtype=np.float64)).mean()) * 100
                     for c in cols]
    x = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(x - 0.18, frac["QCD"], 0.36, color=C_LOOSE, label="QCD")
    ax.bar(x + 0.18, frac["ttbar"], 0.36, color=C_TIGHT, label="ttbar")
    for i, (a, b) in enumerate(zip(frac["QCD"], frac["ttbar"])):
        ax.text(i - 0.18, a, f"{a:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.18, b, f"{b:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(c, c) for c in cols])
    ax.set_ylabel("rows where the variable does not exist [%]")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("Missing jet-local inputs, and what they mean\n"
                 r"$\Sigma m_{SV}$ / $N_{const}$: no matched source jet   |   "
                 r"$\Delta R$, pangle: jet has no secondary vertex", fontsize=10)
    save(fig, out / "F_missing.png")


# Every figure `--features` mode can build, in build order. `--figs` selects a
# subset; the names are what the reader sees in the output filenames.
FEATURE_FIGS = ("feature_transfer", "arm_table", "feature_auc",
                "closure_bars_muon", "closure_bars_event", "factorial",
                "feature_diff", "missing", "why_nconst", "datamc", "importance")


# ---------------------------------------------------------------- FR scan
# Every feature the flavour BDT was given, plus the N_jet the paper's arm uses.
# FEATURES_SLIM is that study's canonical 32 (fakeflavor/features.py) and is the
# same list the appendix table in the deck prints, so the two read side by side
# without a translation step.
def fr_scan_features(extra: list[str] | None = None):
    from fakeflavor.features import FEATURES_SLIM
    # ev_ht joins ev_njet40 as the second variable that is NOT in the flavour
    # BDT's 32 but has to be on this plane. It is the variable the Run 3
    # residual anatomy (RESULTS.md 4h) ended on: at fixed flavour AND fixed
    # conePt the ttbar fake rate sits below QCD's, and conditioning on HT is
    # what closes it. Rule 2 excludes it -- it is event-level, not jet-local --
    # so the honest thing is to show WHERE it sits rather than to leave the
    # rule's most interesting casualty off the figure.
    feats = list(FEATURES_SLIM) + ["ev_njet40", "ev_ht"]
    # `extra` widens the candidate list without touching FEATURES_SLIM, which is
    # the flavour BDT's set and is cited by name in RESULTS.md. Duplicates are
    # dropped rather than raising: asking for a variable already on the plane is
    # a reasonable thing for a caller to do.
    for f in (extra or []):
        if f not in feats:
            feats.append(f)
    return feats


# Variables that DEFINE the tight WP, so f(x) is a step function by
# construction and the ratio spread below means nothing. fake.cc's tight cut is
# SIP3D < 3 and MiniPFRelIso < 0.1 on top of the loose selection, so these two
# panels show the cut, not a fake rate — and they are exactly the inputs
# nff.yaml forbids. Flagged rather than dropped: seeing the step is the clearest
# statement of why the rule exists.
FR_WP_DEFINING = {"mu_miniiso": "defines the tight WP (< 0.1)",
                  "mu_sip3d": "defines the tight WP (< 3)"}

# The two halves of tight and the variables that belong to each. With a
# --fr-scan-label the plane is drawn for ONE half (e.g. tight := loose & SIP3D
# < 3, the analysis loose WP unchanged): the variable defining that half is the
# step function and leaves the plane, its family are the Rule 1 exclusions, and
# the OTHER half's family gets its own marker -- still forbidden as an input,
# since the analysis tight carries both halves, but where it lands says how
# much the two halves overlap.
FR_FAMILY = {"mu_sip3d": "ip", "mu_ip3d": "ip", "mu_dxy": "ip",
             "mu_miniiso": "iso", "mu_miniiso_neu": "iso", "mu_pfiso04": "iso",
             "mu_jetRelIso": "iso", "jet_muEF": "iso", "mu_pt": "iso",
             # the rest of the flavour BDT's 85 (--fr-scan-extra). The IP
             # errors enter SIP3D's own denominator; DeepJet reads the muon's
             # track IP (plots/condscan/sip/F_deepjet_light.png: in light-flavour
             # fakes its SIP-label dAUC equals |mu_dxy|'s, sv_dlensig's is 0).
             "mu_dxysig": "ip", "mu_dz": "ip", "mu_dzsig": "ip",
             "mu_dxyerr": "ip", "mu_dzerr": "ip",
             "jet_deepjet_b": "ip", "jet_deepjet_cvb": "ip",
             "jet_deepjet_cvl": "ip", "jet_deepjet_qg": "ip",
             "mu_miniiso_chg": "iso", "mu_pfiso03": "iso", "mu_pfiso03_chg": "iso",
             "mu_tkreliso": "iso", "jet_ptratio": "iso", "jet_muonSubtr": "iso",
             # lepton MVAs are trained on IP AND isolation: a proxy of either half
             "mu_mvaTTH": "both", "mu_mvaLowPt": "both", "mu_softMva": "both"}
FR_FAMILY_NAME = {"ip": "impact-parameter", "iso": "isolation"}


def fr_parse_triples(text, flag):
    """'<col> <op> <val>' triples, comma-separated, validated against SELECT_OPS."""
    out = [tuple(t.split()) for t in text.split(",") if t.strip()]
    bad = [t for t in out if len(t) != 3 or t[1] not in SELECT_OPS]
    if bad:
        raise SystemExit(f"{flag} wants '<col> <op> <val>' triples, "
                         f"got {bad}; ops are {sorted(SELECT_OPS)}")
    return out


def fr_label_info(label_text):
    """(defining {col: note}, half) for a --fr-scan-label string ('' = the WP)."""
    lab = fr_parse_triples(label_text, "--fr-scan-label") if label_text else []
    if not lab:
        return dict(FR_WP_DEFINING), None
    defining = {c: f"defines the label ({op} {v})" for c, op, v in lab}
    fams = {FR_FAMILY.get(c) for c in defining}
    return defining, (fams.pop() if len(fams) == 1 and None not in fams else None)

# The two run totals lead so a reader sees the summary before the breakdown.
FR_GROUPS = (
    ("Run2", "run2", None), ("Run3", "run3", None),
    ("2016preVFP", "run2", "2016preVFP"), ("2016postVFP", "run2", "2016postVFP"),
    ("2017", "run2", "2017"), ("2018", "run2", "2018"),
    ("2022", "run3", "2022"), ("2022EE", "run3", "2022EE"),
    ("2023", "run3", "2023"), ("2023BPix", "run3", "2023BPix"),
)


def _wq(x, w, qs):
    """Weighted quantiles.

    QCD weights span pT-hat bins many decades apart, so an unweighted quantile
    would place the bin edges where the *events* are rather than where the
    *rate* is measured.
    """
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return np.interp(np.asarray(qs) * c[-1], c, x)


def fr_edges(x, w, nbin=10):
    """Bin edges for one feature.

    One bin per value if the variable is effectively an integer, otherwise
    equal-WEIGHT bins between the 0.5% and 99.5% quantiles. Equal weight rather
    than equal width because most of these variables fall steeply; equal width
    would leave nine empty bins beside one holding everything, and the panel
    would say nothing.
    """
    fin = np.isfinite(x)
    v, ww = x[fin], w[fin]
    u = np.unique(v)
    # A --fr-scan-select can leave a variable entirely NaN or constant: inside
    # `sv_n == 0` every sv_* except sv_masssum is the sentinel, so there is
    # nothing to bin. Such a variable carries no information about f within the
    # selection BY CONSTRUCTION, so it is dropped by the caller rather than
    # crashing the scan on the empty quantile.
    if len(u) < 2:
        return None
    # Counting variables get one bin per count, out to the 99.5% quantile: an
    # equal-weight split of N_stations or N_jet would merge two integers into a
    # bin and leave the next one empty, which is not a binning anyone can read.
    # jet_nconst runs to 144 distinct values and is deliberately NOT caught
    # here — there the quantile split is the right thing.
    if len(u) <= 40 and np.all(v == np.round(v)):
        lo, hi = np.floor(u[0]), np.floor(_wq(v, ww, [0.995])[0])
        vals = np.arange(lo, max(hi, lo + 1) + 1)
        if len(vals) > 14:
            vals = vals[:: int(np.ceil(len(vals) / 12))]
        return np.r_[vals - 0.5, vals[-1] + 0.5]
    e = np.unique(_wq(v, ww, np.linspace(0.005, 0.995, nbin + 1)))
    return e if len(e) >= 3 else np.linspace(v.min(), v.max(), 4)


def fr_profile(x, w, t, edges):
    """(f, err, pop, nan_f, nan_err, nan_frac).

    `pop` is each bin's share of the sample weight; the last three describe the
    rows where the variable does not exist, which for the sv_* block is most of
    them and is itself a fake-rate handle rather than a nuisance.

    The population is stored, not just used and thrown away, because the
    selection metric of fr_information() is population-weighted: a bin with a
    spectacular f and 0.000% of the weight must not count, and without `pop`
    that can only be found by re-reading 34M rows.
    """
    fin = np.isfinite(x)
    f = np.full(len(edges) - 1, np.nan)
    e = np.zeros_like(f)
    pop = np.zeros_like(f)
    W_all = w.sum()
    xf = np.clip(x[fin], edges[0], edges[-1] - 1e-12)
    wf, tf = w[fin], t[fin]
    ib = np.searchsorted(edges, xf, side="right") - 1
    for i in range(len(f)):
        m = ib == i
        W = wf[m].sum()
        pop[i] = W / W_all if W_all > 0 else 0.0
        if W <= 0:
            continue
        f[i] = (wf * tf)[m].sum() / W
        e[i] = np.sqrt((wf[m] ** 2 * (tf[m] - f[i]) ** 2).sum()) / W
    nf = ne = np.nan
    frac = w[~fin].sum() / W_all if W_all > 0 else 0.0
    if (~fin).any() and w[~fin].sum() > 0:
        wn, tn = w[~fin], t[~fin]
        nf = (wn * tn).sum() / wn.sum()
        ne = np.sqrt((wn ** 2 * (tn - nf) ** 2).sum()) / wn.sum()
    return f, e, pop, nf, ne, frac


def fr_information(f, pop, nan_f, nan_frac, fbar):
    """Population-weighted RMS of f(x) about the inclusive f, over it.

    How much a variable actually moves the fake rate FOR EVENTS THAT EXIST,
    which is the quantity a fake-rate input has to be judged on. An f range is
    not: mu_nStations spans a factor 48 and is worthless, because the extreme
    bin holds 0.000% of the weight and across the populated values f only runs
    0.250 -> 0.289.

    The "variable does not exist" rows enter as one more bin. For the sv_* block
    that is 64% of the sample and its fake rate is the heavy-flavour handle
    itself, so dropping it would understate exactly the variables the study is
    about.
    """
    v = list(f) + ([nan_f] if np.isfinite(nan_f) else [])
    q = list(pop) + ([nan_frac] if np.isfinite(nan_f) else [])
    v, q = np.asarray(v), np.asarray(q)
    m = np.isfinite(v) & (q > 0)
    if m.sum() < 2 or fbar <= 0:
        return np.nan
    return float(np.sqrt((q[m] * (v[m] - fbar) ** 2).sum() / q[m].sum()) / fbar)


def fr_spread(fq, ft, popt=None, min_pop=0.0):
    """max/min of f(target)/f(QCD) over bins where both are measured.

    `min_pop` drops bins holding less than that fraction of the TARGET's
    population. It defaults to 0, i.e. off, so every number already published
    from a ttbar target is unchanged. It exists because the target need not be
    TTLJ: DY has 25.8k rows against QCD's 13.6M, and a quintile of a variable
    like `sv_ntracks` can then hold ~0 DY events, where f is 0.002 against 0.488
    in the neighbouring bin and the ratio reads 270. That is a statistics
    artefact being read as "this variable does not transfer". Turning the floor
    ON for a thin target is required; turning it on for TTLJ would move three
    published points (mu_jetNDauCharged 1.348 -> 1.228, mu_nStations, sv_ntracks),
    so it is opt-in rather than the default.

    This is the number the whole jet_nconst argument turns on. A feature whose
    ratio is FLAT carries the same function in both samples and can be handed to
    the network; one whose ratio swings cannot, however separating it looks. An
    overall normalization difference divides out, which is the point — the fake
    rate is lower in ttbar everywhere, and that alone breaks no transfer.
    """
    m = np.isfinite(fq) & np.isfinite(ft) & (fq > 0) & (ft > 0)
    if min_pop and popt is not None:
        m &= np.asarray(popt) >= min_pop
    if m.sum() < 2:
        return np.nan
    r = ft[m] / fq[m]
    return float(r.max() / r.min())


def fr_cell_match(dq, dt, mq, mt, ptb, etab):
    """ttbar weights rescaled so its (conePt, |eta|) cell mixture matches QCD's.

    Without this every panel is confounded. QCD and ttbar have very different
    conePt spectra, so ANY variable correlated with conePt shows a sloping
    f(tt)/f(QCD) that is really the conePt difference — jet_nconst comes out at
    1.56 raw and 1.05 once the cells are matched, which would invert the whole
    conclusion if it went unnoticed.

    Matching on exactly the binned map's own cells is the right control,
    because (conePt, |eta|) is precisely what the deployed map already handles.
    What survives is the information a new input adds ON TOP of the map — which
    is the only thing worth putting in the network.
    """
    def cells(d, m):
        cp = np.clip(d["mu_conept"][m], ptb[0], ptb[-1] - 1e-9)
        ae = np.clip(d["mu_abseta"][m], etab[0], etab[-1] - 1e-9)
        ix = np.searchsorted(ptb, cp, side="right") - 1
        iy = np.searchsorted(etab, ae, side="right") - 1
        return ix * (len(etab) - 1) + iy

    ncell = (len(ptb) - 1) * (len(etab) - 1)
    cq, ct = cells(dq, mq), cells(dt, mt)
    wq, wt = dq["w"][mq], dt["w"][mt]
    fq = np.bincount(cq, weights=wq, minlength=ncell)
    ft = np.bincount(ct, weights=wt, minlength=ncell)
    fq = fq / fq.sum() if fq.sum() > 0 else fq
    ft = ft / ft.sum() if ft.sum() > 0 else ft
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(ft > 0, fq / ft, 0.0)
    return wt * scale[ct]


def fr_scan_collect(run2_qcd, run2_tt, run3_qcd, run3_tt,
                    extra=None, select=None, label=None):
    """One pass over each parquet; returns (features, edges, {group: ...}).

    Edges are fitted ONCE on the pooled QCD of both runs and reused for every
    group, so an era-to-era or Run 2-to-Run 3 comparison is a comparison of the
    curves and never of the binning.
    """
    import pyarrow.parquet as pq
    feats = fr_scan_features(extra)
    # `select` restricts the scan to a SUBPOPULATION -- e.g. the c-flavour fakes
    # with no reconstructed secondary vertex, where sv_masssum is unavailable
    # and the arm therefore has no b/c handle at all. Applied immediately after
    # the load so that everything downstream is fitted on the subpopulation:
    # the bin edges, the inclusive fbar the information is measured against, and
    # the (conePt, |eta|) cell matching. Fitting any of those on the full sample
    # and profiling on a slice would silently compare two different things.
    select = list(select or [])
    # `label` REDEFINES tight as the AND of its triples on the loose rows as
    # written (the loose WP cannot move offline), e.g. [("mu_sip3d", "<", "3")]
    # for the SIP3D half of the analysis tight alone. Applied before `select`.
    label = list(label or [])
    cols = list(dict.fromkeys(feats + ["isTight", "weight", "era"]
                              + [c for c, _, _ in select]
                              + [c for c, _, _ in label]))
    runs = {}
    for run, (qp, tp) in (("run2", (run2_qcd, run2_tt)),
                          ("run3", (run3_qcd, run3_tt))):
        runs[run] = {}
        for tag, path in (("QCD", qp), ("ttbar", tp)):
            # A candidate that only one production carries (the ev_pv* branches
            # exist in Run 2's nffpv tag and in no Run 3 parquet) is read as NaN
            # where it is absent: its edges and its Run 2 profile then come from
            # the run that has it, and every other variable is read exactly as
            # before, so the rest of the plane does not move.
            have = set(pq.read_schema(path).names)
            miss = [c for c in feats if c not in have]
            if miss:
                log.info("fr-scan: %s %s lacks %s -> NaN", run, tag, ", ".join(miss))
            arr = ak.from_parquet(path, columns=[c for c in cols if c in have])
            d = {c: (np.asarray(ak.to_numpy(arr[c]), dtype=np.float64) if c in have
                     else np.full(len(arr), np.nan)) for c in feats}
            d["w"] = np.asarray(ak.to_numpy(arr["weight"]), dtype=np.float64)
            d["t"] = np.asarray(ak.to_numpy(arr["isTight"])).astype(float)
            d["era"] = np.asarray(ak.to_numpy(arr["era"])).astype(str)
            n_raw = len(d["w"])
            if label:
                old = d["t"] > 0
                m = np.ones(n_raw, dtype=bool)
                for c, op, val in label:
                    x = (d[c] if c in d else
                         np.asarray(ak.to_numpy(arr[c]), dtype=np.float64))
                    m &= SELECT_OPS[op](x, float(val))
                d["t"] = m.astype(float)
                # A label that is one half of tight keeps every tight row, so
                # the count below must be 0; anything else is a different label.
                log.info("fr-scan: %s %s label %s: tight fraction %.4f (was "
                         "%.4f), %d tight rows fail it", run, tag,
                         " & ".join(" ".join(t) for t in label), m.mean(),
                         old.mean(), int((old & ~m).sum()))
            if select:
                m = np.ones(n_raw, dtype=bool)
                for c, op, val in select:
                    x = (d[c] if c in d else
                         np.asarray(ak.to_numpy(arr[c]), dtype=np.float64))
                    m &= SELECT_OPS[op](x, float(val))
                d = {k: v[m] for k, v in d.items()}
                if not len(d["w"]):
                    raise SystemExit(f"--fr-scan-select left {run}/{tag} empty")
            runs[run][tag] = d
            log.info("fr-scan: %s %s %d rows%s", run, tag, len(d["w"]),
                     f"  (of {n_raw} before --fr-scan-select)" if select else "")

    edges, dead = {}, []
    for f in feats:
        x = np.concatenate([runs[r]["QCD"][f] for r in ("run2", "run3")])
        w = np.concatenate([runs[r]["QCD"]["w"] for r in ("run2", "run3")])
        e = fr_edges(x, w)
        if e is None:
            dead.append(f)
            continue
        edges[f] = e
    if dead:
        log.info("fr-scan: dropping %d variable(s) with no spread under the "
                 "selection: %s", len(dead), ", ".join(dead))
        feats = [f for f in feats if f not in dead]

    ptb = np.array([10., 12., 14., 17., 20., 30., 50., 100.])
    etab = np.array([0., 0.9, 1.6, 2.4])

    prof, fbar = {}, {}
    for gname, run, era in FR_GROUPS:
        prof[gname] = {}
        dq, dt = runs[run]["QCD"], runs[run]["ttbar"]
        mq = slice(None) if era is None else (dq["era"] == era)
        mt = slice(None) if era is None else (dt["era"] == era)
        wm = fr_cell_match(dq, dt, mq, mt, ptb, etab)
        for f in feats:
            prof[gname].setdefault(f, {})["QCD"] = fr_profile(
                dq[f][mq], dq["w"][mq], dq["t"][mq], edges[f])
            prof[gname][f]["ttbar"] = fr_profile(
                dt[f][mt], dt["w"][mt], dt["t"][mt], edges[f])
            prof[gname][f]["ttbar_matched"] = fr_profile(
                dt[f][mt], wm, dt["t"][mt], edges[f])
        # The inclusive fake rate this group's information is measured against.
        wq_, tq_ = dq["w"][mq], dq["t"][mq]
        fbar[gname] = float((wq_ * tq_).sum() / wq_.sum())
        log.info("fr-scan: profiled %s  (inclusive f = %.4f)", gname, fbar[gname])
    return feats, edges, prof, fbar


def fig_fr_scan(feats, edges, prof, gname, path, pdf=None, defining=None,
                label=""):
    """One page: the fake rate against every input, QCD vs ttbar.

    Panel titles are coloured by fr_spread — green means f(ttbar)/f(QCD) is flat
    across the variable, i.e. it carries the SAME function in both samples and
    is safe to train on. Red means it does not, and a network given it will
    export QCD's shape into ttbar.
    """
    ncol = 6
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.75 * ncol, 2.45 * nrow))
    axes = np.atleast_1d(axes).ravel()
    C = {"QCD": C_LOOSE, "ttbar": C_TIGHT}

    for k, feat in enumerate(feats):
        ax = axes[k]
        ed = edges[feat]
        mid = 0.5 * (ed[:-1] + ed[1:])
        span = ed[-1] - ed[0]
        # The "does not exist" rows get their own marker to the left of the
        # axis rather than being dropped: for the sv_* block that is 56-64% of
        # the sample, and its fake rate is the heavy-flavour handle itself.
        xnan = ed[0] - 0.10 * span
        got = {}
        for tag in ("QCD", "ttbar"):
            f, e, _pop, nf, ne, frac = prof[gname][feat][tag]
            got[tag] = f
            ax.errorbar(mid, f, yerr=e, fmt="o", ms=3, lw=1.0, color=C[tag],
                        label=tag, capsize=0)
            if np.isfinite(nf):
                ax.errorbar([xnan], [nf], yerr=[ne], fmt="s", ms=4.5, lw=1.0,
                            mfc="none", color=C[tag], capsize=0)
        fm = prof[gname][feat]["ttbar_matched"][0]
        got["ttbar_matched"] = fm
        ax.plot(mid, fm, "^", ms=3.5, mfc="none", color=C["ttbar"], lw=0,
                label=r"$t\bar{t}$, cell-matched")
        if np.isfinite(prof[gname][feat]["QCD"][3]):
            ax.axvline(ed[0] - 0.05 * span, color=GREY, lw=0.6, ls=":")
            ax.set_xlim(xnan - 0.05 * span, ed[-1])
        else:
            ax.set_xlim(ed[0], ed[-1])

        defn = FR_WP_DEFINING if defining is None else defining
        if feat in defn:
            ax.set_title(feat + "\n" + defn[feat], fontsize=8.5,
                         color=P_BAD, style="italic")
        else:
            sp = fr_spread(got["QCD"], got["ttbar_matched"])
            col = (GREY if not np.isfinite(sp) else
                   P_GOOD if sp < 1.25 else INK if sp < 1.6 else P_BAD)
            lab = f"{sp:.2f}" if np.isfinite(sp) else "n/a"
            ax.set_title(feat + "\n" + r"$f_{t\bar{t}}/f_{QCD}$ spread " + lab,
                         fontsize=8.5, color=col,
                         fontweight="bold" if np.isfinite(sp) and sp < 1.25
                         else None)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        if k == 0:
            ax.set_ylabel("fake rate $f$", fontsize=8)
            ax.legend(fontsize=7, frameon=False, loc="best")
    for ax in axes[len(feats):]:
        ax.axis("off")

    fig.suptitle("Fake rate against every input — " + gname
                 + (f"   [tight := loose & {label.replace(',', ' & ')}]"
                    if label else ""), fontsize=15, y=0.992)
    fig.text(0.5, 0.9635,
             "QCD (where the rate is measured) vs $t\\bar{t}$ (where it is "
             "applied).  Triangles: $t\\bar{t}$ reweighted to QCD's (conePt, "
             "$|\\eta|$) cells.  Open squares: rows where the variable does "
             "not exist.",
             ha="center", fontsize=9.5, color=INK)
    fig.text(0.5, 0.024,
             "Title colour = how flat $f_{t\\bar{t}}/f_{QCD}$ is across the "
             "variable, measured on the CELL-MATCHED $t\\bar{t}$ so the two "
             "samples' conePt spectra do not leak into it.",
             ha="center", fontsize=9, style="italic", color=GREY)
    fig.text(0.5, 0.008,
             "Green (< 1.25): the same function in both samples, so the network "
             "can be given it.  Red (> 1.6): it cannot.  An overall rate "
             "difference divides out and is not a transfer problem.  "
             "Italic red title: the variable defines the tight WP, so its panel "
             "shows the cut, not a fake rate.",
             ha="center", fontsize=9, style="italic", color=GREY)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.935, bottom=0.055,
                        hspace=0.70, wspace=0.30)
    save(fig, path, tight=False)
    if pdf is not None:
        pdf.savefig(fig)


# The six panels the paper carries in the body; the other 27 stay in the
# appendix scan. Two that transfer and carry information, two that transfer and
# do not, and the two the locality rule already removed.
FR_BODY = ("jet_nconst", "sv_masssum", "sv_dr_jet", "mu_abseta",
           "ev_mt", "ev_met")

# The exclusions of Rule 1, with the measured correlation that justifies each.
# `isTight` IS (|sip3d| < 3 AND miniiso < 0.1), so anything that reconstructs
# either half hands the network the label; f is driven to 0 or 1 and the matrix
# form F = f/(1-f) diverges. sv9 is the demonstration.
#
# Values are |correlation| against whichever of the two the variable tracks,
# measured on inclusive QCD Run 2. The float entries are the ORIGINAL Pearson
# numbers; `rho=` entries were added 2026-09-05 and are SPEARMAN, because
# Pearson understates every isolation variable badly -- miniiso has a tail long
# enough to hide a monotone relationship, and three of the entries below flip
# verdict between the two metrics. Do not compare a float against a rho.
# The threshold in both metrics is 0.37 (nff.yaml, sv9).
#
# The five `None`s were judgement calls with nothing measured behind them. Four
# survived measurement; `mu_jetPtRelv2` did not and was RETIRED from this dict
# on 2026-09-05 -- it reads Pearson 0.122 / Spearman 0.219 against miniiso and
# 0.004 / 0.012 against |sip3d|, i.e. cleaner than `jet_nconst` (0.350), which
# is already an sv3 input. It is the input of the `sv3p` / `sv3mp` arms; the
# reasoning and the physics are in nff.yaml's "the c arms" block.
FR_WP_PROXY = {
    "mu_miniiso_neu": 0.72,                 # Pearson; rho 0.720 agrees
    "mu_pfiso04": "rho=0.561",              # Pearson only 0.074 -- tail-hidden
    "mu_jetRelIso": "rho=0.466",            # Pearson only 0.080 -- tail-hidden
    "jet_muEF": "rho=0.368",                # borderline, and the whole
                                            # jet_muonSubtr / jet_ptratio family
                                            # sits with it at 0.37-0.43
    "mu_ip3d": 0.62,                        # vs |sip3d|, not miniiso
    "mu_dxy": 0.54,                         # vs |sip3d|, and only for |dxy| --
                                            # SIGNED mu_dxy reads 0.00
    "mu_pt": None,          # pairs with conePt to give miniiso exactly
}
# Rule 2: not properties of the muon + source jet, so their correlation with f
# is mediated by the production process.
FR_EVENT_VARS = ("ev_met", "ev_mt", "ev_njet40", "ev_ht")
# The two the rules select, and the two axes the deployed map already uses.
FR_SELECTED = ("sv_masssum", "jet_nconst")
FR_AXES = ("mu_conept", "mu_abseta")


def fr_read(npz, group="Run2", min_pop=0.0):
    """(features, {feat: (information, spread)}) from a saved fr_scan.npz."""
    z = np.load(npz)
    defining, _half = fr_label_info(
        str(z["__label__"][0]) if "__label__" in z.files else "")
    # Same intersection as build_fr_scan: a variable the selection made constant
    # was never profiled and is simply absent from the archive.
    #
    # The npz, not fr_scan_features(), is the authority on WHICH variables are
    # on the plane. Reading the list from fr_scan_features() with no `extra`
    # meant anything added by --fr-scan-extra was profiled, stored, drawn in the
    # FR_* panels -- and then silently missing from the selection plane, which
    # is the one figure the option exists to inform. Known variables keep their
    # canonical order; extras follow, sorted.
    known = [f for f in fr_scan_features() if f not in defining
             and f"{group}__{f}__QCD__f" in z.files]
    profiled = {k.split("__")[1] for k in z.files
                if k.startswith(f"{group}__") and k.endswith("__QCD__f")}
    feats = known + sorted(profiled - set(known) - set(defining))
    fbar = float(z["__fbar__" + group][0])
    out = {}
    for f in feats:
        g = lambda t, k: z[f"{group}__{f}__{t}__{k}"]
        # nan_f / nan_frac are stored as 0-d arrays, so index through atleast_1d
        # rather than [0], which raises on a scalar.
        info = fr_information(g("QCD", "f"), g("QCD", "pop"),
                              float(np.atleast_1d(g("QCD", "nan_f"))[0]),
                              float(np.atleast_1d(g("QCD", "nan_frac"))[0]),
                              fbar)
        out[f] = (info, fr_spread(g("QCD", "f"), g("ttbar_matched", "f"),
                                  g("ttbar", "pop"), min_pop))
    return feats, out, fbar


def _place_labels(ax, items, fontsize=7.5, obstacles=()):
    """Greedy non-overlapping labels for a crowded scatter.

    `items` = (x, y, text, colour, weight[, marker half-size in pt]), most
    important first. Each label
    tries offsets at a growing radius and keeps the first whose box stays inside
    the axes and overlaps no placed label and no marker; one pushed away from
    its point gets a thin leader line. Call it AFTER the axes position and
    limits are final -- it works in display coordinates.
    """
    from matplotlib.transforms import Bbox
    fig = ax.figure
    r = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(r)
    if not items:
        return
    pts = ax.transData.transform([(x, y) for x, y, *_ in items])
    hs = [(it[5] if len(it) > 5 else 4) * fig.dpi / 72.0 for it in items]
    marks = [Bbox.from_bounds(px - h, py - h, 2 * h, 2 * h)
             for (px, py), h in zip(pts, hs)]
    # unlabelled points (`obstacles`, data coordinates) must not be covered either
    h0 = 4 * fig.dpi / 72.0
    if len(obstacles):
        marks += [Bbox.from_bounds(px - h0, py - h0, 2 * h0, 2 * h0)
                  for px, py in ax.transData.transform(np.asarray(obstacles, float))]
    dirs = [(1, 0.25), (-1, 0.25), (1, -0.9), (-1, -0.9), (1, 0.9), (-1, 0.9),
            (0.2, 1.3), (0.2, -1.5)]
    placed = []
    for (x, y, txt, col, fw, *_), (px, py) in zip(items, pts):
        kw = dict(textcoords="offset points", fontsize=fontsize, color=col,
                  fontweight=fw, va="center")
        best = None
        for rad in (6, 12, 20, 30, 42, 56, 72, 90):
            for ux, uy in dirs:
                off = (ux * rad, uy * rad)
                t = ax.annotate(txt, (x, y), xytext=off,
                                ha="left" if ux >= 0 else "right", **kw)
                bb = t.get_window_extent(r)
                t.remove()
                if (axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0
                        and bb.y1 <= axbb.y1
                        and not any(bb.overlaps(o) for o in placed + marks)):
                    best = (off, ux, bb, rad)
                    break
            if best:
                break
        if best is None:                   # nowhere free: default spot
            off, ux = (6, 2), 1
            t = ax.annotate(txt, (x, y), xytext=off, ha="left", **kw)
            placed.append(t.get_window_extent(r))
            continue
        off, ux, bb, rad = best
        ax.annotate(txt, (x, y), xytext=off, ha="left" if ux >= 0 else "right",
                    arrowprops=(dict(arrowstyle="-", color=col, lw=0.5, alpha=0.7,
                                     shrinkA=1, shrinkB=3) if rad > 12 else None),
                    **kw)
        placed.append(bb)


def fig_selection_plane(npz, out: Path, group="Run2", target=r"t\bar{t}",
                        min_pop=0.0, poor_at=1.25, zoom=None):
    """The input-selection plane: information against transferability.

    Both axes are computed from the MC alone, before any fake-rate model is
    trained, so the selection is reproducible and can be checked without
    rerunning the study.

    x  transfer spread, max/min of f(target)/f(QCD) on the cell-matched target.
       The target is whatever --run{2,3}-ttlj points at -- TTLJ by default, but
       the DY application sample is a legitimate and more interesting choice,
       since that is where c actually lives. `target` only sets the axis label;
       the numbers come from the npz and follow the paths that built it.
       Small means f is the SAME FUNCTION in the region where the rate is
       measured and the region where it is applied, which is the condition the
       fake-factor method actually requires.
    y  information, the population-weighted RMS of f(x) about the inclusive f.
       Large means the variable moves the fake rate for events that exist.

    A useful input is high and to the left. The figure's point is that the two
    the rules select sit there, that the three event-level variables the
    locality rule removes sit at the very bottom — they are among the least
    informative variables in the whole set, and the reference five-observable
    arm is built on them — and that everything above the selected pair is a
    working-point proxy that the method forbids outright.
    """
    feats, m, fbar = fr_read(npz, group, min_pop)
    z = np.load(npz)
    label = str(z["__label__"][0]) if "__label__" in z.files else ""
    _defining, half = fr_label_info(label)
    other = {"ip": "iso", "iso": "ip"}.get(half)

    def cls(f):
        if half:
            if FR_FAMILY.get(f) == other:
                return "half"
            if FR_FAMILY.get(f) in (half, "both"):
                return "wp"
        if f in FR_WP_PROXY:
            return "wp"
        if f.startswith("ev_pv"):
            return "pv"
        if f in FR_EVENT_VARS or f.startswith("ev_"):
            return "event"
        if f in FR_SELECTED:
            return "sel"
        if f in FR_AXES:
            return "axis"
        return "other"

    style = {
        "wp":    dict(c="#bbbbbb", marker="x", s=44, label="excluded: WP proxy (Rule 1)"),
        "event": dict(c=P_BAD, marker="s", s=46, label="excluded: event-level (Rule 2)"),
        # primary-vertex quality (tag nffpv): event-level like the Rule 2 set, but
        # drawn apart because it enters the SIP3D error (sigma_IP holds the PV
        # error) -- the candidate this plane is being re-run for
        "pv":    dict(c="#ca6f1e", marker="^", s=62, label="primary-vertex quality (event-level, new)"),
        "other": dict(c=C_TIGHT, marker="o", s=34, label="jet-local candidate"),
        "axis":  dict(c=GREY, marker="D", s=40, label="the deployed map's axes"),
        "sel":   dict(c=P_GOOD, marker="*", s=300, label="selected"),
    }
    if half:
        style["wp"]["label"] = (f"excluded: {FR_FAMILY_NAME[half]} family "
                                "(proxy of this label)")
        style["half"] = dict(c="#b07aa1", marker="P", s=46,
                             label=f"excluded: {FR_FAMILY_NAME[other]} family "
                                   "(the other half of tight)")
        style["sel"]["label"] = "sv3's inputs (selected on the full tight)"

    # A label plane lists its floor (< 3 %) in a caption under the axes; with
    # the 85-variable scan that caption runs to ~7 lines, so the figure height
    # and bottom margin are sized from it. A zoom (x0, x1, y0, y1) instead moves
    # the legend under the axes and lists what falls outside the window.
    caption = None
    if half and not zoom:
        names = {"sel": "sv3 input", "axis": "map axes",
                 "wp": f"{FR_FAMILY_NAME[half]} family",
                 "half": f"{FR_FAMILY_NAME[other]} family",
                 "event": "event-level", "pv": "primary vertex", "other": "jet-local"}
        fl = {}
        for f in feats:
            if np.isfinite(m[f][0]) and 100 * m[f][0] < 3:
                fl.setdefault(cls(f), []).append(f)
        parts = [f"{names[k]}: {', '.join(fl[k])}"
                 for k in ("sel", "axis", "half", "wp", "event", "pv", "other") if fl.get(k)]
        if parts:
            caption = textwrap.fill("Information < 3 % on this label (drawn, not "
                                    "labelled) -- " + ";  ".join(parts), 150)
    ncap = caption.count("\n") + 1 if caption else 0
    height = 7.8 if zoom else (6.6 + 0.16 * ncap) if half else 6.4
    fig, ax = plt.subplots(figsize=(8.6, height))
    for k in ("wp", "half", "event", "other", "axis", "pv", "sel"):
        if k not in style:
            continue
        xs = [m[f][1] for f in feats if cls(f) == k and np.isfinite(m[f][0])]
        ys = [100 * m[f][0] for f in feats if cls(f) == k and np.isfinite(m[f][0])]
        kw = dict(zorder=3 if k == "sel" else 2, **style[k])
        if k == "sel":
            kw.update(edgecolor=INK, linewidth=0.8)
        ax.scatter(xs, ys, **kw)

    # A handful of labels land on top of each other in the crowded sv_* band;
    # nudged by hand rather than by a solver, since the set is fixed.
    NUDGE = {"sv_dlensig": (7, -11), "sv_pt": (7, 5), "sv_dxysig": (-52, -2),
             "sv_ntracks": (-46, -10), "sv_ptratio": (-4, 7),
             "ev_njet40": (7, -10), "ev_met": (7, 2), "sv_mass": (7, -3),
             "ev_ht": (7, 5),
             "mu_pt": (7, -10), "jet_abseta": (-52, 4)}
    # On a label plane most of the set lands in one heap at the floor (under
    # the SIP3D label ~20 variables sit below 3%), where per-point labels are
    # unreadable. There the floor is listed in a caption instead, and a
    # mid-plane cluster made only of sv_* variables gets one group label.
    floor, svgrp, mixed = {}, [], False
    off, items = [], []
    if zoom:
        # The zoom labels EVERY point in the window through _place_labels and
        # lists the ones outside it in the caption, so nothing is silently cut.
        x0, x1, y0, y1 = zoom
        fig.subplots_adjust(left=0.085, right=0.965, top=0.915, bottom=0.215)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        rank = {"sel": 0, "pv": 1, "axis": 2, "wp": 3, "half": 4, "event": 5, "other": 6}
        colour = {"sel": INK, "event": INK, "half": "#b07aa1", "pv": "#ca6f1e"}
        inside = []
        for f in feats:
            info, sp = m[f]
            if not np.isfinite(info):
                continue
            if x0 <= sp <= x1 and y0 <= 100 * info <= y1:
                inside.append(f)
            else:
                off.append(f)
        inside.sort(key=lambda f: (rank[cls(f)], -m[f][0]))
        _place_labels(ax, [(m[f][1], 100 * m[f][0], f,
                            colour.get(cls(f), GREY),
                            "bold" if cls(f) == "sel" else None,
                            10 if cls(f) == "sel" else 4) for f in inside])
    for f in ([] if zoom else feats):
        info, sp = m[f]
        if not np.isfinite(info):
            continue
        k = cls(f)
        if half and 100 * info < 3:
            floor.setdefault(k, []).append(f)
            continue
        if k == "other" and 100 * info < 21:
            svgrp.append((f, sp, 100 * info))
            mixed |= not f.startswith("sv_")
            continue                      # the crowded sv_* floor, left unlabelled
        if half:                          # placed below, once the layout is final
            items.append((sp, 100 * info, f,
                          INK if k in ("sel", "event") else
                          "#b07aa1" if k == "half" else
                          "#ca6f1e" if k == "pv" else GREY,
                          "bold" if k == "sel" else None, 10 if k == "sel" else 4))
            continue
        ax.annotate(f, (sp, 100 * info), textcoords="offset points",
                    xytext=NUDGE.get(f, (7, 4 if k != "sel" else 9)), fontsize=8,
                    color=(INK if k in ("sel", "event") else
                           "#b07aa1" if k == "half" else GREY),
                    fontweight="bold" if k == "sel" else None)

    # The 1.25 line is CALIBRATED ON A TTLJ TARGET, where the target has 3.69 M
    # rows. Against a thin target it means nothing -- DY has 25.8 k rows, 143x
    # fewer, so every spread on that plane is inflated by statistics and even a
    # map axis (mu_conept) reads 2.10. Drawing the line there would invite the
    # reader to call the whole feature set untransferable. `poor_at=0` omits it.
    if poor_at and (not zoom or zoom[0] <= poor_at <= zoom[1]):
        ax.axvline(poor_at, color=INK, ls=":", lw=1.0)
        ax.text(poor_at, ax.get_ylim()[1] * 0.985, " transfers poorly ",
                fontsize=8.5, style="italic", color=GREY, ha="left", va="top")
    ax.set_xlabel(r"transfer spread   max/min of $f_{" + target +
                  r"}(x)/f_{QCD}(x)$"
                  "     (1 = the same function; smaller is better)")
    ax.set_ylabel(r"information   RMS$_{p(x)}[\,f(x)\,]\,/\,\bar{f}$   [%]")
    if label:
        pretty = (label.replace("mu_sip3d", "SIP3D").replace("mu_miniiso", "miniIso")
                  .replace(",", " &").replace("<", "$<$"))
        ax.set_title(f"Input selection plane — tight := loose & {pretty} only\n"
                     "Run 2, QCD, analysis loose WP, inclusive "
                     f"$f$ = {fbar:.3f}", fontsize=12)
    else:
        ax.set_title("Input selection plane — both axes computed before any "
                     "training\n" + f"Run 2, QCD, inclusive $f$ = {fbar:.3f}",
                     fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    if zoom:
        cap = (textwrap.fill(
            "Off scale (transfer spread, information): " + ",  ".join(
                f"{f} ({m[f][1]:.2f}, {100 * m[f][0]:.1f} %)" for f in off),
            150) if off else "")
        # The layout above fits a ONE-line off-scale list. A long one (the
        # all-variable scan lists ~20) would grow up into the legend, so the
        # figure is made taller by one caption line per extra line and the
        # legend and bottom margin move up by the same amount in inches; the
        # axes keep their size. extra = 0 leaves every fraction as it was.
        nl = cap.count("\n") + 1 if cap else 0
        extra = 0.13 * max(nl - 1, 0)
        w_in, h0 = fig.get_size_inches()
        h = h0 + extra
        if extra:
            fig.set_size_inches(w_in, h)
            fig.subplots_adjust(top=1 - (1 - 0.915) * h0 / h,
                                bottom=(0.215 * h0 + extra) / h)
        hs, ls_ = ax.get_legend_handles_labels()
        fig.legend(hs, ls_, fontsize=8.5, frameon=False, loc="lower center",
                   ncol=2, bbox_to_anchor=(0.5, (0.045 * h0 + extra) / h))
        if cap:
            fig.text(0.5, 0.012 * h0 / h, cap, ha="center", va="bottom",
                     fontsize=7.5, style="italic", color=GREY)
        save(fig, out / "F_selection_plane_zoom.png", tight=False)
        return
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    if not half:
        save(fig, out / "F_selection_plane.png")
        return
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())
    fig.subplots_adjust(left=0.085, right=0.965, top=1 - 0.65 / height,
                        bottom=(0.75 + 0.16 * ncap) / height)
    if svgrp and not mixed:
        xs = [x for _, x, _ in svgrp]
        ys = [y for _, _, y in svgrp]
        ax.annotate(f"the other {len(svgrp)} sv_* variables\n"
                    f"({min(ys):.1f} - {max(ys):.1f} %)",
                    (float(np.mean(xs)), max(ys)), textcoords="offset points",
                    xytext=(45, 28), fontsize=8, color=GREY,
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
    items.sort(key=lambda it: (it[4] is None, -it[1]))
    _place_labels(ax, items, fontsize=8,
                  obstacles=[(m[f][1], 100 * m[f][0]) for f in feats
                             if np.isfinite(m[f][0]) and np.isfinite(m[f][1])])
    if caption:
        fig.text(0.5, 0.012, caption, ha="center", va="bottom",
                 fontsize=7.5, style="italic", color=GREY)
    save(fig, out / "F_selection_plane.png", tight=False)


def build_fr_scan(args, out: Path):
    from matplotlib.backends.backend_pdf import PdfPages
    # --fr-scan-replot redraws everything downstream of the npz without the
    # ten-minute pass over 34M rows. The npz is the interface between the two.
    zoom = ([float(v) for v in args.fr_scan_zoom.split(",")]
            if args.fr_scan_zoom else None)
    if zoom is not None and len(zoom) != 4:
        raise SystemExit("--fr-scan-zoom wants x0,x1,y0,y1")
    if args.fr_scan_replot:
        fig_selection_plane(out / "fr_scan.npz", out,
                            target=args.fr_scan_target_label,
                            min_pop=args.fr_scan_min_pop,
                            poor_at=args.fr_scan_poor_line)
        if zoom:
            fig_selection_plane(out / "fr_scan.npz", out,
                                target=args.fr_scan_target_label,
                                min_pop=args.fr_scan_min_pop,
                                poor_at=args.fr_scan_poor_line, zoom=zoom)
        return
    sel = fr_parse_triples(args.fr_scan_select, "--fr-scan-select")
    lab = fr_parse_triples(args.fr_scan_label, "--fr-scan-label")
    defining, _half = fr_label_info(args.fr_scan_label)
    feats, edges, prof, fbar = fr_scan_collect(
        args.run2_qcd, args.run2_ttlj, args.run3_qcd, args.run3_ttlj,
        extra=[f for f in args.fr_scan_extra.split(",") if f], select=sel,
        label=lab)
    out.mkdir(parents=True, exist_ok=True)
    # The numbers, so a later table or a re-plot never re-reads 34M rows.
    np.savez(out / "fr_scan.npz",
             **{f"{g}__{f}__{t}__{k}": np.asarray(v)
                for g in prof for f in feats
                for t in ("QCD", "ttbar", "ttbar_matched")
                for k, v in zip(("f", "err", "pop", "nan_f", "nan_err",
                                 "nan_frac"), prof[g][f][t])},
             **{"__edges__" + f: edges[f] for f in feats},
             **{"__fbar__" + g: np.array([fbar[g]]) for g in fbar},
             __label__=np.array([args.fr_scan_label]))
    with PdfPages(out / "fr_vs_features.pdf") as pdf:
        for gname, _, _ in FR_GROUPS:
            fig_fr_scan(feats, edges, prof, gname, out / f"FR_{gname}.png", pdf,
                        defining=defining, label=args.fr_scan_label)
    log.info("Wrote %s", out / "fr_vs_features.pdf")
    # The paper carries six of these panels in the body and the rest in an
    # appendix; same plotter, a subset of the same features, so the two can
    # never disagree.
    # A --fr-scan-select can drop one of the body panels' variables (inside
    # `sv_n == 0` sv_masssum is constant), so the fixed list is intersected with
    # what actually got profiled rather than indexed blindly.
    fig_fr_scan([f for f in FR_BODY if f in edges], edges, prof, "Run2",
                out / "FR_Run2_body.png", defining=defining,
                label=args.fr_scan_label)
    fig_selection_plane(out / "fr_scan.npz", out,
                        target=args.fr_scan_target_label,
                        min_pop=args.fr_scan_min_pop,
                        poor_at=args.fr_scan_poor_line)


# ------------------------------------------- the per-flavour closure split
#
# The figure the c-arm study is actually judged on. The inclusive bar chart
# cannot answer it: ttbar's fakes are 94-95% b, so one number is the b number
# and c can move by 50% without shifting it.
#
# Same layout as F_cancellation, but fed from the npz that `closure_root
# --dump --by-flavour` writes rather than recomputed from a parquet, so the
# split and the closure beside it are the same numbers by construction.

# Plotted categories, in order. `unlabelled` is deliberately absent: it is 0 or
# >1 non-prompt leptons, i.e. "no single fake to label", and it exists only so
# the per-category sums can be checked against the inclusive total. It still
# enters the inclusive ratio printed underneath -- it is part of the closure
# even though it is not a flavour.
FLAVSPLIT_PLOT = ["b", "c", "uds", "g", "pileup", "jetless"]
FLAVSPLIT_LABEL = {"jetless": "jet-less"}
# Categories dropped from the SPLIT FIGURE only. `flavour_split_rows` still
# returns them and the footer's mean|err| is still summed over them, so the
# numbers quoted in RESULTS §4n / §4o do not move -- this is a drawing choice.
# pile-up is 0.3-0.7% of the fakes everywhere and its ratio carries errors of
# 0.4 to 1.4; at that width it is a column of noise setting the eye's scale for
# five real categories.
FLAVSPLIT_HIDE = {"pileup"}
# flat is the deployed map, paper5 the published reference arm; everything else
# is a jet-local arm and cycles through blues so a six-estimator panel is
# readable. Matches _closure_bars' colour roles.
FLAVSPLIT_BLUES = ["#1a5276", "#2e86c1", "#5dade2", "#85c1e9", "#aed6f1"]

# One colour per ARM, shared by _closure_bars and fig_flavour_split so the same
# arm is the same colour in every figure of the ctag study. Before this, the two
# figures picked colours independently — the bar chart had only "reference" vs
# "jet-local", the split walked FLAVSPLIT_BLUES in whatever order the arms were
# listed — so `sv3p` could be dark blue in one panel and pale blue in the next.
# Keyed on the Run 2 name AND its Run 3 `m` twin, which are the same feature set
# plus the two jet multiplicities and must not read as different arms.
ARM_COLORS = {
    "flat":  "#a93226",   # red      -- the deployed binned map
    "sv3":   "#d4ac0d",   # gold     -- the incumbent
    "sv3m":  "#d4ac0d",
    "sv3p":  "#1e8449",   # green    -- + mu_jetPtRelv2
    "sv3mp": "#1e8449",
    "sv3c":  "#5dade2",   # sky blue -- + jet_deepjet_cvl
    "sv3mc": "#5dade2",
    "bc4":   "#1a5276",   # deep blue-- both taggers, no sv3
    # The `n` arms (2026-09-08). Given colours of their own rather than reusing
    # green/sky/deep-blue: those already mean sv3p/sv3c/bc4 in plots/ctag, and a
    # reader putting ctag and ctag_new side by side must not see the same colour
    # stand for two different feature sets.
    "sv3n":   "#6c3483",  # purple   -- + mu_jetNDauCharged
    "sv3mn":  "#6c3483",
    "sv3r":   "#ca6f1e",  # orange   -- + jet_ptrel
    "sv3mr":  "#ca6f1e",
    "sv3nr":  "#148f77",  # teal     -- + both
    "sv3mnr": "#148f77",
    # The `pr` arm (2026-09-13, plots/ctag_pr). Same rule as the `n` arms: a new
    # colour rather than a reused one, because green already means sv3p and
    # orange sv3r in the very figures this arm is compared against, and a reader
    # holding ctag, ctag_new and ctag_pr side by side must never see one colour
    # stand for two feature sets.
    "sv3pr":  "#c2185b",  # magenta  -- + mu_jetPtRelv2 AND jet_ptrel
    "sv3mpr": "#c2185b",
    # The `k` arms (2026-09-15, plots/calibration). SAME feature set as sv3pr --
    # what changes is the OBJECTIVE, a per-flavour closure penalty on b and c at
    # strength lambda. They are therefore deliberately NOT given hues of their
    # own: a hue in this palette means a feature set, and inventing a fourth one
    # for what is still sv3pr would say the inputs changed. A grey-to-black ramp
    # instead, so the lambda ordering reads as intensity and the family reads as
    # one arm under increasing constraint.
    #
    # The lambda values look small next to the BCE because they are compared on
    # the wrong axis. The penalty's VALUE starts at 0.033 against a BCE of 0.44,
    # but its GRADIENT carries an N_train/|batch| = 6627 amplification the value
    # does not, so lambda 1 is already ~12x the BCE gradient per row. Measured:
    # lambda 10 drove train loss 0.455 -> 0.65 and lambda 100 to 80.
    "sv3prk01":  "#bdbdbd",  "sv3mprk01":  "#bdbdbd",   # light grey, lambda 0.1
    "sv3prk03":  "#757575",  "sv3mprk03":  "#757575",   # grey,        lambda 0.3
    "sv3prk1":   "#212121",  "sv3mprk1":   "#212121",   # near-black,  lambda 1
    # The generic "binned vs neural" figures (plots/idcase/), where the arm is
    # renamed `neural`. Deep blue = FLAVSPLIT_BLUES[0], the colour the flavour
    # split already gave it, so the bar chart now matches it.
    "neural":    "#1a5276",
    # ... and `sv3p` renamed the same way, keeping sv3p's own green.
    "neural+pTrel": "#1e8449",
    # the mu_pt + jet_pt leak demonstrations at the analysis WP (mj6 / mj2)
    "mupt+jetpt(6)": "#6c3483",   # purple
    "mupt+jetpt(2)": "#ca6f1e",   # orange
    # sv3d renamed for the Case 5 (no-SIP3D) figure: sv3 + signed mu_dxy. Not
    # deep blue -- that is `neural` (= sv3) in the case5_nosip figure beside it.
    "neural (SV3+dxy)": "#148f77",   # teal
    # the primary-vertex arms on the SIP3D label (case3_pv, tag nffpv)
    "neural+PV score": "#ca6f1e",    # orange  -- sv3pv  (sv3 + log PV sum pT^2)
    "neural+PV all":   "#c2185b",    # magenta -- sv3pva (+ PV ndof, chi2, N good PV)
    # the DeepJet arms on the SIP3D label (case3_dj): taggers the rules exclude
    "neural+DJ b":      "#5dade2",   # sky blue -- sv3b
    "neural+DJ CvB":    "#148f77",   # teal     -- sv3cvb
    "neural+DJ b+CvB":  "#6c3483",   # purple   -- sv3bcvb
    "neural+sigma_IP":  "#7d3c98",   # violet   -- sv3sig (+ log IP3D/SIP3D)
    "neural+dR":        "#d35400",   # orange   -- sv3dr (sv3 + jet_dr_mu), the ttbar arm
    "neural SV+dR (no Nconst)": "#8e44ad",   # purple -- svdr (jet_nconst -> jet_dr_mu), the DY arm
    # one DeepJet output at a time on sv1 (case3_svdj). b and CvB keep the hues they
    # have in case3_dj; sv1 itself is not sv3, so not deep blue
    "neural SV":       "#2e86c1",    # blue     -- sv1 (conePt, |eta|, SV mass sum)
    "neural SV+CvB":   "#148f77",    # teal     -- sv1cvb
    "neural SV+CvL":   "#e67e22",    # light orange -- sv1cvl
    "neural SV+b":     "#5dade2",    # sky blue -- sv1b
    # sv1n = sv1 + mu_jetNDauCharged (2026-12-01, plots/idcase/run2024_case2_full_sv1n). Validated all-pairs against
    # binned red + neural deep blue + neural SV blue
    "neural SV+Nch":   "#ca6f1e",    # orange
    # the DATA-trained arms (2026-10-28, plots/data_val). sv3 keeps its gold; sv1
    # is the same blue it has as "neural SV" above; the phi twins get hues of
    # their own because a hue in this palette means a feature set
    "sv1":    "#2e86c1",   # blue        -- conePt, |eta|, SV mass sum
    "sv3phi": "#7e5109",   # brown       -- sv3 + mu_phi
    "sv1phi": "#5b2c6f",   # dark purple -- sv1 + mu_phi
    # sv3m renamed for the Run 3 ID-case figures (plots/idcase/run3_*, 2026-10-30):
    # sv3 + the source jet's charged / neutral multiplicity. Its own hue -- `neural`
    # (= sv3) is deep blue beside it
    "neural+mult": "#16a085",   # sea green
    # sv3pt renamed (2026-11-02, plots/idcase/run3_case*_mupt): sv3 with conePt -> raw muon pT
    "neural (pT)": "#f39c12",   # amber
    # sv3sdxy renamed (2026-11-02, plots/idcase/run3_case*_sdxy): sv3 + sigma(dxy)
    "neural+sigma_dxy": "#a569bd",   # light violet
    # the event-activity arms (2026-11-03, plots/idcase/run3_case*_evt)
    # validated with the dataviz palette checker against binned + neural: CVD / normal-vision
    # / contrast pass (the only fails are neural's fixed deep blue, kept for continuity)
    "neural+HT":      "#0e9f8e",     # sea teal     -- sv3h  (sv3 + HT)
    "neural+nJet":    "#b9770e",     # dark amber   -- sv3nj (sv3 + N jets pT > 25)
    "neural+HT+nJet": "#76448a",     # plum         -- sv3hnj
    # sv3p on the ID cases (2026-11-03, plots/idcase/run3_case*_ptrel). Not "neural+pTrel":
    # its green #1e8449 fails deutan against binned's red (all-pairs dE 5.1); this one passes
    # against binned + neural
    "neural+pTrel(μ)": "#17a589",    # green teal   -- sv3p  (sv3 + mu_jetPtRelv2)
    # case-2 DY arm (2026-11-03, plots/idcase/run3_case2_full_dyarm): the arm chosen by the DY
    # scan, beside binned + neural (sv3, the tt arm). Validated all-pairs against both
    "neural (DY arm)": "#8e44ad",    # violet
    # sv3pa = sv3 + SV pointing angle (2026-11-04, plots/idcase/run3_case2_full_svpa). Validated
    # all-pairs against binned red + neural deep blue
    "neural+SV angle": "#239b56",    # green
    # sv1cj = conePt, |eta|, N jets pT > 30, SV mass, DeepJet CvL (2026-11-07, plots/idcase/run3_case2_full_svcj).
    # Validated all-pairs against binned red + neural deep blue
    "neural (CvL+nJet)": "#ca6f1e",  # orange
    # sv1n30 = sv1cj without CvL (2026-11-07, plots/idcase/run3_case2_full_svnj). Validated all-pairs
    # against binned red + neural deep blue + the CvL+nJet orange it is drawn beside
    "neural (nJet)": "#af7ac5",      # light violet
    # sv1n25d = conePt, |eta|, N jets pT>25, SV mass, mu_dxysig (2026-11-07, plots/idcase/run3_case2_full_svdxy).
    # Validated all-pairs against binned red + neural deep blue
    "neural (nJet25+dxy sig.)": "#17a589",   # green teal
    # sv0c = conePt, |eta|, CvL and sv1c = + SV mass (2026-11-09, plots/idcase/run3_case2_full_cvl). The
    # same four hexes as run3_case2_full_svnj (red, deep blue, orange, light violet), validated there all-pairs
    "neural (CvL)": "#ca6f1e",       # orange
    "neural (CvL+SV)": "#af7ac5",    # light violet
}


# Human names for the palette, so a figure's colour key is generated from the
# same dict that colours the bars and cannot drift from it.
ARM_COLOR_NAMES = {"#a93226": "red", "#d4ac0d": "gold", "#1e8449": "green",
                   "#5dade2": "sky blue", "#1a5276": "deep blue",
                   "#6c3483": "purple", "#ca6f1e": "orange", "#148f77": "teal",
                   "#c2185b": "magenta", "#bdbdbd": "light grey",
                   "#757575": "grey", "#212121": "black",
                   "#d35400": "dark orange", "#8e44ad": "violet", "#7d3c98": "violet",
                   "#2e86c1": "blue", "#e67e22": "light orange",
                   "#7e5109": "brown", "#5b2c6f": "dark purple", "#16a085": "sea green",
                   "#f39c12": "amber", "#a569bd": "light violet",
                   "#0e9f8e": "sea teal", "#b9770e": "dark amber", "#76448a": "plum",
                   "#17a589": "green teal", "#239b56": "green",
                   "#af7ac5": "light violet"}


def arm_color(*keys):
    """The fixed colour for an arm, or None if it has none.

    Takes several candidates because the bar chart carries both what a bar IS
    (`kind`) and what it is LABELLED (`name`) -- "binned" is displayed for
    `flat` -- and either may be the one ARM_COLORS knows.
    """
    for k in keys:
        if k in ARM_COLORS:
            return ARM_COLORS[k]
    return None


def flavour_split_rows(npz: Path, ests=None) -> dict:
    """Per-category truth, share and predicted/truth from a --by-flavour npz."""
    d = np.load(npz, allow_pickle=True)
    if "flavsplit__cats" not in d.files:
        raise SystemExit(f"{npz} has no flavsplit__* keys — re-dump it with "
                         f"--by-flavour")
    cats = [str(c) for c in d["flavsplit__cats"]]
    have = [e for e in (ests or [str(x) for x in d["estimators"]])
            if f"flavsplit__{cats[0]}__exp_{e}" in d.files]
    if not have:
        raise SystemExit(f"{npz} holds none of the requested estimators")

    truth = {c: float(d[f"flavsplit__{c}__truth"][0]) for c in cats}
    total = sum(truth.values())
    if total <= 0:
        raise SystemExit(f"{npz}: total truth is {total}")
    out = {"ests": have, "labels": [], "truth": [], "share": [],
           "incl": {}, "no_jetless": {}}
    for e in have:
        out[e] = []
        out[e + "__err"] = []
    for c in FLAVSPLIT_PLOT:
        if c not in cats or truth[c] <= 0:
            continue
        out["labels"].append(FLAVSPLIT_LABEL.get(c, c))
        out["truth"].append(truth[c])
        out["share"].append(truth[c] / total)
        te = float(d[f"flavsplit__{c}__truth_err"][0])
        for e in have:
            x = float(d[f"flavsplit__{c}__exp_{e}"][0])
            xe = float(d[f"flavsplit__{c}__exp_{e}_err"][0])
            r = x / truth[c]
            out[e].append(r)
            # Observed and Expected are disjoint row sets, so independent.
            # The matrix method's alternating sign can drive a thin category's
            # Expected NEGATIVE, and the old `x > 0` guard then reported the
            # error as exactly 0.0 -- a wildly uncertain point drawn as if it
            # were exact. DYb_trilep Run2, category c, arm bc4: Expected is
            # -17.08 +- 62.47 against truth 81.07 +- 22.02, and that was
            # rendered as -0.211 +- 0.000. Take the relative error off |x|, and
            # the scale off |r|, so the bar keeps its magnitude and stays
            # positive; only a genuinely zero Expected has no relative error.
            out[e + "__err"].append(
                abs(r) * np.hypot(xe / x, te / truth[c]) if x != 0 else 0.0)
    for k in ("truth", "share"):
        out[k] = np.asarray(out[k], dtype=float)
    for e in have:
        out[e] = np.asarray(out[e], dtype=float)
        out[e + "__err"] = np.asarray(out[e + "__err"], dtype=float)
        # Inclusive over EVERY category including `unlabelled`, so this equals
        # the npz's own total_<est>/truth_total -- the closure number, not a
        # recomputation of it that could drift.
        allexp = sum(float(d[f"flavsplit__{c}__exp_{e}"][0]) for c in cats)
        out["incl"][e] = allexp / total
        nj = sum(float(d[f"flavsplit__{c}__exp_{e}"][0])
                 for c in cats if c != "jetless")
        njt = total - truth.get("jetless", 0.0)
        out["no_jetless"][e] = nj / njt if njt > 0 else float("nan")
    return out


def fig_flavour_split(panels, out: Path, fname="F_flavour_split.png",
                      suptitle="", subtitle="", clip=2.0, abs_sum=False, footer=True):
    """Top: predicted/truth per category. Bottom: signed contribution.

    abs_sum=True also prints, in each bottom panel, the SUM of the absolute
    contributions per estimator (% points of truth), i.e. 100 x the footer's
    mean|err|. It sums every category, a hidden pile-up included. Opt-in, so
    the existing callers' figures do not change.
    """
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(6.0 * n, 8.4), squeeze=False)
    leg_j = max(range(n), key=lambda i: (len(panels[i][1]["ests"]), -i))
    for j, (title, r) in enumerate(panels):
        ests = r["ests"]
        # Drawn categories only; every summary number below still uses the
        # full set (see FLAVSPLIT_HIDE).
        # A panel may un-hide a category through r["show"]. The DY 1L panel
        # does: there pile-up is ~40% of the truth, not the 0.3-0.7% the hide
        # rule assumes (muons and jets with no gen match at all).
        hide = FLAVSPLIT_HIDE - set(r.get("show", ()))
        keep = np.array([l not in hide for l in r["labels"]])
        labels = [l for l, k in zip(r["labels"], keep) if k]
        share = r["share"][keep]
        x = np.arange(len(labels))
        w = 0.8 / max(len(ests), 1)
        cols = {}
        bi = 0
        for e in ests:
            fixed = arm_color(e)
            if fixed:
                cols[e] = fixed
            elif e == "flat":
                cols[e] = C_LOOSE
            elif "paper5" in e:
                cols[e] = GREY
            else:
                cols[e] = FLAVSPLIT_BLUES[bi % len(FLAVSPLIT_BLUES)]
                bi += 1

        ax = axes[0][j]
        for i, e in enumerate(ests):
            off = (i - (len(ests) - 1) / 2) * w
            v = np.minimum(r[e][keep], clip)
            ax.bar(x + off, v, w * 0.92, color=cols[e], edgecolor=INK, lw=0.4,
                   label=("binned map" if e == "flat" else e),
                   yerr=np.where(r[e][keep] > clip, np.nan,
                                 r[e + "__err"][keep]),
                   ecolor=INK, error_kw=dict(elinewidth=0.9, capsize=2))
            for xi, (vv, raw) in enumerate(zip(v, r[e][keep])):
                if raw > clip:
                    # Off the top: the true value goes INSIDE the bar, or it is
                    # simply not drawn and the reader sees a bar at the ceiling.
                    ax.text(xi + off, clip * 0.97, f"{raw:.2f}", ha="center",
                            va="top", fontsize=7, color="white",
                            fontweight="bold", rotation=90)
                elif len(ests) <= 3:
                    # Above the error bar's cap, not above the bar: on these
                    # samples the errors are large and a label at the bar top
                    # lands inside the whisker.
                    ax.text(xi + off,
                            min(vv + r[e + "__err"][keep][xi] + 0.02,
                                clip - 0.06),
                            f"{raw:.2f}", ha="center", va="bottom",
                            fontsize=7.5)
        ax.axhline(1.0, color=INK, lw=1.5, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n{100*s:.1f}%" for l, s in
                            zip(labels, share)], fontsize=9)
        ax.set_ylim(0, clip)
        ax.set_ylabel("predicted / truth")
        ax.set_title(title, fontsize=12.5)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        # legend on the panel with the most arms (the first such): panel 0 for every
        # caller that puts the full arm set first, and still complete when it does not
        # (a Run 2 | Run 3 pair, where only Run 3 has sv3m)
        if j == leg_j:
            ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left")

        ax = axes[1][j]
        for i, e in enumerate(ests):
            off = (i - (len(ests) - 1) / 2) * w
            c = 100 * share * (r[e][keep] - 1.0)
            ax.bar(x + off, c, w * 0.92, color=cols[e], edgecolor=INK, lw=0.4)
        ax.axhline(0.0, color=INK, lw=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("contribution to the total error\n[% points of truth]")
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        if abs_sum:
            # headroom: the bars must end below the text block (n+1 lines)
            lo_, hi_ = ax.get_ylim()
            frac = 1 - 0.085 * (len(ests) + 1) - 0.04
            ax.set_ylim(lo_, lo_ + (hi_ - lo_) / frac)
            hidden = bool((~keep).any())
            ax.text(0.985, 0.975, r"$\Sigma$|contribution|" +
                    (" (incl. hidden pile-up)" if hidden else ""),
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    color=GREY, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
            for i, e in enumerate(ests):
                tot = 100 * float((r["share"] * np.abs(r[e] - 1)).sum())
                ax.text(0.985, 0.975 - 0.085 * (i + 1),
                        f"{'binned map' if e == 'flat' else e}  {tot:.1f} %",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=8.5, color=cols[e], fontweight="bold", zorder=5,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
        # The two summary numbers, which are the figure's actual claim: whether
        # the inclusive ratio is a cancellation, and what it becomes once the
        # jet-less class (the Run 3 pathology) is taken out.
        if not footer:          # footer=False: no summary lines under the panels
            continue
        lines = [f"{('binned map' if e == 'flat' else e):>10s}  "
                 f"incl {r['incl'][e]:.3f} -> w/o jet-less "
                 f"{r['no_jetless'][e]:.3f}   mean|err| "
                 f"{float((r['share'] * np.abs(r[e] - 1)).sum()):.3f}"
                 for e in ests]
        ax.text(0.5, -0.22, "\n".join(lines), transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, color=INK,
                family="monospace")

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    body = ""
    if subtitle:
        # Wrap to the figure's ACTUAL width, not a constant. 140 characters
        # suits the two-panel 12-inch figure and runs off both edges of a
        # one-panel 6-inch one, which is how the single-run DY splits came out
        # with their first and last words cut off. min() so every existing
        # two-or-more-panel figure wraps exactly as before.
        body = textwrap.fill(subtitle, width=min(140, 70 * n))
        fig.text(0.5, 0.945, body, ha="center", va="top", fontsize=9.5,
                 color=GREY, linespacing=1.45)
    # Margins in INCHES, converted -- a fraction that suits a four-panel
    # 24-inch figure clips the y-axis title off a one-panel 6-inch one.
    wide = 6.0 * n
    fig.subplots_adjust(top=0.90 - 0.015 * body.count("\n") - (0.03 if suptitle else 0),
                        bottom=(0.80 + (0.17 * len(panels[0][1]["ests"]) if footer else 0)) / 8.4,
                        hspace=0.30, left=1.05 / wide, right=1 - 0.12 / wide)
    save(fig, out / fname, tight=False)


# Per-CATEGORY colours, for the stacked absolute-error chart. Deliberately not
# ARM_COLORS: there the colour means "which feature set", here it means "which
# flavour", and the two must not be confusable on a page that carries both.
ABSERR_CATCOLORS = {
    "b": "#34495e", "c": "#e67e22", "uds": "#16a085",
    "g": "#8e44ad", "pileup": "#95a5a6", "jet-less": "#c0392b",
}


def abs_error_rows(r: dict) -> dict:
    """Per-arm absolute per-flavour error, and the cancellation it hides.

    For each estimator e:
        contrib[c] = share[c] * |ratio[c] - 1|      (percentage points of truth)
        total      = sum_c contrib[c]               == the split figure's mean|err|
        incl_err   = |incl[e] - 1|                  what the inclusive bar shows

    `total` is the figure of merit an inclusive ratio cannot give: a category
    that is 30% high and one that is 30% low add here instead of cancelling.
    `incl_err` is drawn beside it, and the GAP between them IS the cancellation.

    The error on `total` is the quadrature sum of the per-category errors. That
    is the right propagation everywhere except within ~1 sigma of ratio == 1,
    where |x| is not differentiable and the estimate is mildly conservative --
    an arm sitting exactly on truth in some category cannot have its |error|
    fluctuate downwards. Categories are never anticorrelated here, so no cross
    terms: Observed and Expected are disjoint row sets (flavour_split_rows).
    """
    out = {"ests": list(r["ests"]), "labels": list(r["labels"]),
           "contrib": {}, "total": {}, "total_err": {}, "incl_err": {}}
    share = np.asarray(r["share"], dtype=float)
    for e in r["ests"]:
        d = share * np.abs(np.asarray(r[e], dtype=float) - 1.0)
        se = share * np.asarray(r[e + "__err"], dtype=float)
        out["contrib"][e] = d
        out["total"][e] = float(d.sum())
        out["total_err"][e] = float(np.sqrt((se ** 2).sum()))
        out["incl_err"][e] = abs(float(r["incl"][e]) - 1.0)
    return out


def fig_abs_error_bars(panels, out: Path, fname="F_abserr.png",
                       suptitle="", subtitle="", pct=True):
    """Stacked |per-flavour error| per arm, with the inclusive error beside it.

    The companion to `fig_flavour_split`, and the answer to the one thing an
    inclusive closure bar cannot do: an arm that is high on c and low on b can
    report Exp/Obs = 1.00 and be wrong everywhere. Here those two add.

    Bar = sum_c share[c] * |ratio[c] - 1|. Black caret = |inclusive - 1|. When
    the caret sits far below the bar top, that arm's inclusive number is a
    cancellation and must not be quoted on its own. Lower is better, and
    unlike the inclusive ratio the ordering is a ranking.
    """
    n = len(panels)
    # The caption and the category legend both live UNDER the axes, so the
    # height and the bottom margin are computed from how many lines the caption
    # actually wraps to. A fixed fraction that suits the two-panel figure cuts
    # the caption off the one-panel one, which is how the per-cell version came
    # out with its first and last words missing.
    cap = ("Bar = $\\sum_{cat}$ share $\\times$ |predicted/truth $-$ 1| — the "
           "per-flavour errors ADDED rather than allowed to cancel, i.e. the "
           "`mean|err|` under the flavour split. Caret = |inclusive $-$ 1|, and "
           "the gap to the bar top is the cancellation — a caret ABOVE the bar "
           "means the inclusive number is worse than the per-flavour errors "
           "added, which the `unlabelled` category (counted in the inclusive "
           "ratio, absent from the stack) can do. Lower is better; pile-up is "
           "included here although the split panel hides it.")
    cap = textwrap.fill(cap, width=int(13.5 * 6.4 * n))
    ncap = cap.count("\n") + 1
    fig_h = 5.5 + 0.17 * ncap
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n, fig_h), squeeze=False)
    axes = axes[0]
    scale = 100.0 if pct else 1.0
    # The caret is NOT bounded by the bar. `share` excludes `unlabelled`, so
    # the inclusive ratio carries a term the stack does not and can sit above
    # the total (DY 3L Run 3, sv3m: inclusive 25.3 against a stacked 16.6).
    # Size the axis for both series or that caret is silently clipped.
    top = max(max(max(a["total"][e], a["incl_err"][e]) for e in a["ests"])
              for _t, a in panels) * scale
    for j, (title, a) in enumerate(panels):
        ax = axes[j]
        ests = a["ests"]
        x = np.arange(len(ests))
        bottom = np.zeros(len(ests))
        for i, lab in enumerate(a["labels"]):
            # `seg`, not `h`: the figure height is `fig_h` and a name collision
            # here silently turned every margin below into an array.
            seg = np.array([a["contrib"][e][i] for e in ests]) * scale
            ax.bar(x, seg, 0.62, bottom=bottom,
                   color=ABSERR_CATCOLORS.get(lab, GREY),
                   edgecolor=INK, linewidth=0.5, label=lab if j == 0 else None)
            # Label a segment only where it is tall enough to hold the text,
            # and left of centre so the caret has the right half to itself.
            for xi, hi, bi in zip(x, seg, bottom):
                if hi > 0.055 * top:
                    ax.text(xi - 0.13, bi + hi / 2, f"{hi:.1f}", ha="center",
                            va="center", fontsize=8, color="white")
            bottom += seg
        tot = np.array([a["total"][e] for e in ests]) * scale
        terr = np.array([a["total_err"][e] for e in ests]) * scale
        ax.errorbar(x, tot, yerr=terr, fmt="none", ecolor=INK,
                    elinewidth=1.3, capsize=4, capthick=1.3)
        best = int(np.argmin(tot))
        # Left of centre, where the segment labels are: the caret owns the
        # right half, and when it lands above the bar it sat on the number.
        for xi, v, ee in zip(x, tot, terr):
            ax.text(xi - 0.13, v + ee + 0.035 * top, f"{v:.1f}", ha="center",
                    fontsize=10.5, color=INK,
                    fontweight="bold" if xi == best else "normal")
        # The inclusive error, on the same axis. The whole point of the figure
        # is the distance between this marker and the top of the bar.
        inc = np.array([a["incl_err"][e] for e in ests]) * scale
        ax.scatter(x + 0.13, inc, marker="v", s=95, color="white",
                   edgecolors=INK, linewidths=1.4, zorder=5,
                   label="|inclusive $-$ 1|" if j == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([("binned" if e == "flat" else e) for e in ests],
                           fontsize=11, rotation=30, ha="right")
        ax.set_ylim(0, top * 1.22)
        ax.set_ylabel("absolute closure error, summed over flavours\n"
                      "[% points of truth]" if pct else "absolute closure error")
        ax.set_title(title, fontsize=12, color=INK)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    body = ""
    if subtitle:
        body = textwrap.fill(subtitle, width=int(14.5 * 6.4 * n))
        fig.text(0.5, 1 - 0.42 / fig_h, body, ha="center", va="top", fontsize=9.5,
                 color=GREY, linespacing=1.45)
    # Legend and caption both below the axes, never inside them: seven category
    # entries in a box large enough to read will cover the tallest bar in some
    # region or other, and which region that is changes with the arm set.
    cap_h = 0.16 * ncap / fig_h
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=9,
               ncol=7, loc="lower center", frameon=False,
               bbox_to_anchor=(0.5, cap_h + 0.035))
    fig.text(0.5, 0.012, cap, ha="center", va="bottom", fontsize=9,
             color=GREY, style="italic", linespacing=1.4)
    wide = 6.4 * n
    fig.subplots_adjust(
        top=1 - (0.50 + 0.16 * (body.count("\n") + (1 if body else 0))
                 + (0.16 if suptitle else 0)) / fig_h,
        bottom=cap_h + 0.035 + 0.95 / fig_h,
        left=1.10 / wide, right=1 - 0.12 / wide, wspace=0.26)
    save(fig, out / fname, tight=False)


def build_flavour_split(args, out: Path):
    ests = [e for e in args.flavsplit_ests.split(",") if e] or None
    panels = []
    for spec in args.flavsplit_panels.split(";"):
        if not spec.strip():
            continue
        title, npz = [s.strip() for s in spec.split("=", 1)]
        log.info("flavour-split: %s <- %s", title, npz)
        panels.append((title, flavour_split_rows(Path(npz), ests)))
    if not panels:
        raise SystemExit("--flavsplit-panels is empty")
    fig_flavour_split(panels, out, fname=args.flavsplit_name,
                      suptitle=args.flavsplit_title,
                      subtitle=args.flavsplit_subtitle)


# ------------------------------------------- the cancellation figure
#
# The single most misreadable number in this study is Run 2's inclusive 0.9954.
# It is not the estimator being right everywhere — it is a −4.9% error on b
# cancelling +42% on c and +25% on the jet-less muons. Run 3 has errors of the
# same size that happen not to cancel, so it reads as a failure by comparison.
#
# Both halves have to be on one page or the reader draws the wrong conclusion in
# whichever direction they looked first:
#   top    per-flavour ratios — the errors are comparable between the runs
#   bottom signed contribution to the total — where the cancellation is visible
# and the two summary metrics say it in numbers: with cancellation allowed
# (the inclusive ratio) and without it (truth-weighted mean |ratio − 1|).

CANCEL_FLAV = [(0, "b"), (1, "c"), (2, "uds"), (3, "g"), (4, "pileup"),
               (-1, "jet-less")]


def cancellation_rows(cfg, models: Path, source: str, arm: str, ntuples: str,
                      source_sample: str = "QCD_MuEnriched") -> dict:
    """Per-flavour truth, flat ratio and arm ratio for one run."""
    from .transfer import flat_fake_rate
    ff = FakeFactor(models / f"nff_{source}_{arm}.pt")
    cols = D.load(Path(ntuples), cfg, ff.feature_set, extra=["flavor"])
    w = np.asarray(cols["weight"], dtype=np.float64)
    tight = np.asarray(cols["isTight"]).astype(bool)
    fl = np.asarray(cols["flavor"], dtype=int)
    f_flat = flat_fake_rate(cols, cfg, source_sample)
    q_arm = ff.logit({k: v for k, v in cols.items()}).astype(np.float64)
    F = {"flat": clamped_fake_factor(f_flat)[0],
         "arm": clamped_fake_factor(1.0 / (1.0 + np.exp(-q_arm)))[0]}
    out = {"labels": [], "truth": [], "flat": [], "arm": []}
    for code, name in CANCEL_FLAV:
        m = fl == code
        tr = float((w[m] * tight[m]).sum())
        if tr <= 0:
            continue
        out["labels"].append(name)
        out["truth"].append(tr)
        for k in ("flat", "arm"):
            sel = m & ~tight
            out[k].append(float((w[sel] * F[k][sel]).sum()) / tr)
    for k in ("truth", "flat", "arm"):
        out[k] = np.asarray(out[k], dtype=np.float64)
    out["total"] = out["truth"].sum()
    return out


# The default headline, which describes the sv3 / sv3m pair the figure was
# built for. Both are overridable because the figure is also run on other arms
# (sv3h / sv3mh), where the cancellation is broken rather than present and a
# hardcoded caption would assert the opposite of what the bars show.
CANCEL_TITLE = ("Run 2's sub-1% closure is a cancellation, not a uniformly "
                "correct fake rate")
CANCEL_SUBTITLE = (
    "The neural arm's per-flavour errors are the same size in both runs "
    "(bottom row: b, c and jet-less all a few % points). In Run 2 they "
    "have opposite signs and sum to ~0; in Run 3 they do not. "
    "The arm beats the binned map either way — {gains} — once cancellation "
    "is not allowed to flatter it.")


def fig_cancellation(runs: list[tuple[str, dict]], out: Path,
                     suptitle: str = "", subtitle: str = "",
                     fname: str = "F_cancellation.png"):
    """Two runs side by side: per-flavour error, and how it does or does not sum."""
    fig, axes = plt.subplots(2, len(runs), figsize=(12.6, 8.0), squeeze=False)
    CLIP = 2.0
    gains = []
    for j, (title, r) in enumerate(runs):
        share = r["truth"] / r["total"]
        x = np.arange(len(r["labels"]))
        # --- top: the ratio itself -------------------------------------------
        ax = axes[0][j]
        for off, key, col, lab in ((-0.2, "flat", C_LOOSE, "binned map"),
                                   (0.2, "arm", ACC, "neural arm")):
            v = np.minimum(r[key], CLIP)
            ax.bar(x + off, v, 0.38, color=col, edgecolor=INK, lw=0.5, label=lab)
            for xi, (vv, raw) in enumerate(zip(v, r[key])):
                if raw > CLIP:      # off the top: value goes inside the bar
                    ax.text(xi + off, CLIP * 0.97, f"{raw:.2f}", ha="center",
                            va="top", fontsize=8.5, color="white",
                            fontweight="bold", rotation=90)
                else:
                    ax.text(xi + off, vv + 0.02, f"{raw:.2f}", ha="center",
                            va="bottom", fontsize=8)
        ax.axhline(1.0, color=INK, lw=1.5, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n{100*s:.0f}%" for l, s in
                            zip(r["labels"], share)], fontsize=9)
        ax.set_ylim(0, CLIP)
        ax.set_ylabel("predicted / truth")
        ax.set_title(title, fontsize=12.5)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        if j == 0:
            ax.legend(fontsize=9, frameon=False, loc="upper left")

        # --- bottom: signed contribution, where the cancellation lives --------
        ax = axes[1][j]
        for off, key, col in ((-0.2, "flat", C_LOOSE), (0.2, "arm", ACC)):
            c = 100 * share * (r[key] - 1.0)
            ax.bar(x + off, c, 0.38, color=col, edgecolor=INK, lw=0.5)
            for xi, cc in enumerate(c):
                ax.text(xi + off, cc + (0.4 if cc >= 0 else -0.4), f"{cc:+.1f}",
                        ha="center", va="bottom" if cc >= 0 else "top",
                        fontsize=8)
        ax.axhline(0.0, color=INK, lw=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(r["labels"], fontsize=9)
        ax.set_ylabel("contribution to the total error\n[% points of truth]")
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        incl = {k: float((r["truth"] * r[k]).sum() / r["total"]) for k in
                ("flat", "arm")}
        mae = {k: float((share * np.abs(r[k] - 1)).sum()) for k in
               ("flat", "arm")}
        gains.append((title.split()[0] + " " + title.split()[1],
                      mae["flat"] / mae["arm"]))
        ax.text(0.5, -0.30,
                f"sum, cancellation allowed:   map {incl['flat']:.3f}   "
                f"arm {incl['arm']:.3f}\n"
                f"mean |per-flavour error|:   map {mae['flat']:.3f}   "
                f"arm {mae['arm']:.3f}   →  arm better {mae['flat']/mae['arm']:.2f}x",
                transform=ax.transAxes, ha="center", va="top", fontsize=9.5,
                color=INK)

    # Read off the bars rather than transcribed, so the caption cannot state a
    # multiplier the figure below it contradicts.
    gain_s = ", ".join(f"{g:.1f}x in {t}" for t, g in gains)
    fig.suptitle(suptitle or CANCEL_TITLE, fontsize=14)
    # Wrapped here rather than by `wrap=True`, which measures against the
    # figure width and still let the single default line run off both edges.
    body = textwrap.fill((subtitle or CANCEL_SUBTITLE).format(gains=gain_s),
                         width=132)
    fig.text(0.5, 0.945, body, ha="center", va="top", fontsize=9.5,
             color=GREY, linespacing=1.45)
    fig.subplots_adjust(top=0.845 - 0.014 * body.count("\n"), bottom=0.155,
                        hspace=0.42, left=0.085, right=0.98)
    save(fig, out / fname, tight=False)


# ---- the fake rate by SOURCE-JET FLAVOUR, and what the map inherits from it --
#
# Why this figure exists. The deployed map is binned in (conePt, |eta|) and has
# no flavour axis, but it is MEASURED on QCD_MuEnriched, whose loose denominator
# is 62.1% b against 25.8% c. So the map is very nearly the b map. Applying it
# to a c-fake then carries the whole b/c difference as a bias, and that bias is
# the c over-prediction `F_cancellation` reports — derived here rather than
# fitted, from the fake rates themselves.
FR_FLAV = [(0, "b", "#a93226"), (1, "c", "#1a5276"), (2, "uds", "#1a9850"),
           (3, "g", "#b8860b"), (-1, "jet-less", "#7d3c98")]


def fr_flavor_rows(cfg: dict, ntuples: str, eras: list[str],
                   source_sample: str = "QCD_MuEnriched") -> dict:
    """f(conePt) per source-jet flavour, plus the bias the flavour-blind map carries.

    |eta| is integrated in the CURVES: f rises ~30% across the three eta bins
    with the same shape for every flavour, so splitting it triples the panels
    and says nothing new. The MAP is still looked up per row in its own
    (conePt, |eta|, era) cell by `flat_fake_rate` — the deployed object, not a
    remeasurement of it — so the bias panel compares against what the closure
    actually applies.
    """
    from .transfer import flat_fake_rate
    cols = D.load(Path(ntuples), cfg, "sv0", extra=["flavor"])
    keep = np.isin(np.asarray(cols["era"]).astype(str), eras)
    cols = {k: v[keep] for k, v in cols.items()}

    ptb = np.asarray(cfg["binning"]["ptcorr"], dtype=np.float64)
    nb = len(ptb) - 1
    # bkg.cc's clamp, matching flat_fake_rate: the map is being APPLIED here.
    cp = np.minimum(np.asarray(cols["mu_conept"], dtype=np.float64),
                    ptb[-1] - 1e-3)
    ix = np.clip(np.searchsorted(ptb, cp, side="right") - 1, 0, nb - 1)

    w = np.asarray(cols["weight"], dtype=np.float64)
    tight = np.asarray(cols["isTight"]).astype(bool)
    fl = np.asarray(cols["flavor"], dtype=int)
    f_map = flat_fake_rate(cols, cfg, source_sample)
    F_map, _ = clamped_fake_factor(f_map)

    def _sum(idx, val):
        o = np.zeros(nb)
        np.add.at(o, idx, val)
        return o

    # The deployed map as a curve: what it says, weight-averaged over every
    # loose muon in the bin. Not a remeasurement — the same numbers the closure
    # multiplies by, collapsed onto one axis.
    wsum_all = _sum(ix, w)
    out = {"edges": ptb, "map": _sum(ix, w * f_map) / np.maximum(wsum_all, 1e-30),
           "flav": {}}
    tot = w.sum()
    for code, name, col in FR_FLAV:
        m = fl == code
        if not m.any():
            continue
        sw, sw2 = _sum(ix[m], w[m]), _sum(ix[m], w[m] ** 2)
        mt = m & tight
        swt, swt2 = _sum(ix[mt], w[mt]), _sum(ix[mt], w[mt] ** 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = swt / sw
            # Weighted binomial: the tight and the fail sums are disjoint, so
            # their variances add under f = T/(T+L').
            err = np.sqrt(np.maximum((1 - f) ** 2 * swt2
                                     + f ** 2 * (sw2 - swt2), 0)) / sw
        # N_eff, not the row count: the QCD pt-slice weights span orders of
        # magnitude and a raw count overstates the statistics badly.
        neff = sw ** 2 / np.maximum(sw2, 1e-30)

        mf = m & ~tight
        wmap = _sum(ix[mf], w[mf] * F_map[mf])
        wfail = _sum(ix[mf], w[mf])
        Ff = f / (1.0 - f)
        with np.errstate(invalid="ignore", divide="ignore"):
            bias = (wmap / np.maximum(wfail, 1e-30)) / Ff
        ok = np.isfinite(Ff) & (Ff > 0) & (neff > 20)
        out["flav"][name] = {
            "color": col, "f": f, "err": err, "neff": neff,
            "bias": np.where(ok, bias, np.nan),
            "share": float(sw.sum() / tot),
            # Integrated over this flavour's own fail-region kinematics — the
            # single number that predicts its closure ratio.
            "bias_tot": (float(wmap[ok].sum()
                               / max((wfail * Ff)[ok].sum(), 1e-30))
                         if ok.any() else np.nan),
        }
    return out


FR_FLAV_TITLE = ("The binned map has no flavour axis, and it is measured "
                 "where the fakes are b")
FR_FLAV_SUBTITLE = (
    "Top: the true fake rate per source-jet flavour against the map that gets "
    "applied to all of them (black). QCD_MuEnriched's loose denominator is "
    "{bshare:.0f}% b, so the map tracks b and sits well above c over "
    "conePt 12-30 GeV, where the fakes are. Bottom: the bias that leaves "
    "behind, F_map / F_flavour, integrated over each flavour's own fail-region "
    "kinematics. c reads {ctot:.2f} in Run 2 — the same 1.47 the DY trilepton "
    "closure measures, and the reason ttbar never showed it: ttbar is 94% b, "
    "where the map reads {btot:.2f}.")


def fig_fr_flavor(runs: list[tuple[str, dict]], out: Path,
                  suptitle: str = "", subtitle: str = "",
                  fname: str = "F_fr_flavor.png"):
    """Per-flavour fake rate (top) and the flavour-blind map's bias (bottom)."""
    fig, axes = plt.subplots(2, len(runs), figsize=(6.6 * len(runs), 8.4),
                             squeeze=False, sharex=True)
    for j, (title, r) in enumerate(runs):
        e = r["edges"]
        # Geometric centres on a log axis: the bins run 10 -> 100 in seven
        # uneven steps, so a linear axis buries everything below 20 GeV.
        x = np.sqrt(e[:-1] * e[1:])
        xerr = np.vstack([x - e[:-1], e[1:] - x])

        ax = axes[0][j]
        for name, d in r["flav"].items():
            ok = d["neff"] > 20
            ax.errorbar(x[ok], d["f"][ok], yerr=d["err"][ok], xerr=xerr[:, ok],
                        color=d["color"], marker="o", ms=4, lw=1.4, ls="-",
                        capsize=0, label=f"{name}  ({100*d['share']:.1f}%)")
        ax.plot(x, r["map"], color=INK, lw=2.2, ls="--", marker="s", ms=4,
                zorder=5, label="deployed map (all flavours)")
        ax.set_yscale("log")
        # sharex propagates the bottom panel's log scale but NOT its limits, and
        # the xerr bars autoscale this panel in linear first — without both of
        # these the curves end up crushed against the right edge.
        ax.set_xscale("log")
        ax.set_xlim(e[0] * 0.93, e[-1] * 1.08)
        # Headroom below the lowest point, so the legend sits on empty axis
        # instead of on top of the jet-less curve.
        lo = min(np.nanmin(d["f"][d["neff"] > 20]) for d in r["flav"].values())
        ax.set_ylim(lo * 0.28, 1.15)
        ax.set_ylabel("fake rate  $f = N_{tight}\\,/\\,N_{loose}$")
        ax.set_title(title, fontsize=12.5)
        ax.grid(alpha=0.3, which="both")
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, frameon=False, ncol=2, loc="lower left")

        ax = axes[1][j]
        for name, d in r["flav"].items():
            ax.plot(x, d["bias"], color=d["color"], marker="o", ms=4, lw=1.4,
                    label=f"{name}: {d['bias_tot']:.2f}")
        ax.axhline(1.0, color=INK, lw=1.5, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(e[0] * 0.93, e[-1] * 1.08)
        ax.set_xticks(list(e))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(LABEL["mu_conept"])
        ax.set_ylabel("$F_{map}\\,/\\,F_{flavour}$\n(>1: map over-predicts)")
        ax.set_ylim(0, 2.6)
        ax.grid(alpha=0.3, which="both")
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, frameon=False, ncol=2, loc="upper left",
                  title="integrated over the fail region", title_fontsize=9)

    head = runs[0][1]["flav"]
    fig.suptitle(suptitle or FR_FLAV_TITLE, fontsize=14)
    body = textwrap.fill(
        (subtitle or FR_FLAV_SUBTITLE).format(
            bshare=100 * head["b"]["share"], ctot=head["c"]["bias_tot"],
            btot=head["b"]["bias_tot"]), width=132)
    fig.text(0.5, 0.945, body, ha="center", va="top", fontsize=9.5,
             color=GREY, linespacing=1.45)
    fig.subplots_adjust(top=0.855 - 0.016 * body.count("\n"), bottom=0.075,
                        hspace=0.13, left=0.085, right=0.98)
    save(fig, out / fname, tight=False)


def build_fr_flavor(cfg, args, out: Path):
    runs = []
    for spec in args.fr_flavor_runs.split(";"):
        title, eras, ntup = [s.strip() for s in spec.split(",")]
        log.info("fr_flavor: %s  (%s)", title, ntup)
        runs.append((title, fr_flavor_rows(cfg, ntup,
                                           [e for e in eras.split("+") if e])))
    fig_fr_flavor(runs, out, suptitle=args.fr_flavor_title,
                  subtitle=args.fr_flavor_subtitle, fname=args.fr_flavor_name)


def fig_residual_anatomy(runs, jetless, out: Path):
    """Where each run's residual lives, and what fixing one category would buy.

    `F_cancellation` shows the per-flavour ratios and their signed contributions.
    This adds the two things that figure cannot: the "if this one category were
    perfect" column, which is what makes the size of each lever legible, and the
    jet-less fake rates themselves, which are what makes Run 2 and Run 3
    different objects rather than the same problem twice.
    """
    n = len(runs)
    fig, axes = plt.subplots(2, n, figsize=(6.6 * n, 5.0), squeeze=False,
                             gridspec_kw={"height_ratios": [1.75, 1]})
    for j, (title, arm, total, rows) in enumerate(runs):
        body = [[r["name"], f"{r['share']:.1f}%", f"{r['ratio']:.3f}",
                 f"{r['contrib']:+.2f}", f"{total - r['contrib'] / 100:.3f}"]
                for r in rows]
        _table(axes[0][j], body,
               ["flavour", "truth", "pred/truth", "contribution\n[% points]",
                "total if this\none were perfect"],
               [0.19, 0.15, 0.19, 0.23, 0.24],
               title=f"{title}   ({arm})   —   total {total:.3f}")
    for j, (title, jl) in enumerate(jetless):
        body = [["QCD", f"{jl['qcd']:.4f}", f"{jl['share']:.1f}%",
                 f"{jl['ht_qcd']:.0f}"],
                ["ttbar", f"{jl['tt']:.4f}", "—", f"{jl['ht_tt']:.0f}"],
                ["ttbar / QCD", f"{jl['tt'] / jl['qcd']:.3f}", "", ""]]
        _table(axes[1][j], body,
               ["jet-less muons", "true fake rate",
                "of QCD loose wt", "<HT>"],
               [0.28, 0.26, 0.24, 0.16])
    fig.suptitle("Where the residual is, and what each category is worth",
                 fontsize=14)
    fig.text(0.5, 0.945,
        "Each row: that ONE category made perfect, the rest left alone. In Run 2 "
        "fixing b makes the total WORSE (0.995 -> 1.037) — the cancellation, as "
        "a number.",
        ha="center", va="top", fontsize=10, color=GREY)
    fig.text(0.5, 0.125, "\n".join(textwrap.wrap(
        "Bottom: 'jet-less' is not the same object in the two runs. Run 2: 3.8% "
        "of the measurement, fake rate 0.62, ttbar/QCD 0.90 — an ordinary "
        "category. Run 3: 20.8%, fake rate 0.09, ttbar/QCD 0.49 — PUPPI removes "
        "the soft jet, and what is left is a different population whose rate "
        "does not transfer.", 128)),
        ha="center", va="top", fontsize=9.5, style="italic", color=GREY,
        linespacing=1.4)
    fig.subplots_adjust(top=0.815, bottom=0.215, hspace=0.05, left=0.025,
                        right=0.975)
    save(fig, out / "F_residual_anatomy.png", tight=False)


# --- theory variations of the application sample (RESULTS.md 4l) -------------
#
# x-axis order is deliberate and not alphabetical: the two members of a pair sit
# either side of `nom`, so a monotone response reads as a slope rather than as
# scatter, and the two families are separated by a rule.
SCALE_ORDER = ["murdown", "mufdown", "nom", "mufup", "murup",
               "isrdown", "isrup", "fsrdown", "fsrup"]
# Which family each variation belongs to. The line is drawn per family, never
# across the boundary: LHE scales and parton shower are different physics and a
# continuous nine-point line would read as one scan.
SCALE_FAMILY = {"murdown": "lhe", "mufdown": "lhe", "nom": "lhe",
                "mufup": "lhe", "murup": "lhe",
                "isrdown": "ps", "isrup": "ps", "fsrdown": "ps", "fsrup": "ps"}
SCALE_LABEL = {"nom": "nominal",
               "mufup": r"$\mu_F\!\times\!2$", "mufdown": r"$\mu_F\!/2$",
               "murup": r"$\mu_R\!\times\!2$", "murdown": r"$\mu_R\!/2$",
               "isrup": r"ISR$\times$2", "isrdown": r"ISR/2",
               "fsrup": r"FSR$\times$2", "fsrdown": r"FSR/2"}
# sv3 and sv3m are the Run 2 / Run 3 pairing of the same arm, so they share a
# hue -- but they appear on the SAME Run 3 chart, so the shades must differ or
# the two lines are indistinguishable.
SCALE_COLOR = {"flat": "#a93226", "paper5": "#555555",
               "sv3": "#1a5276", "sv3m": "#5b8fd0", "sv0": "#7f8c8d"}


def scale_rows(npz_dir: Path, label: str, wvars=None) -> dict:
    """{var: {"obs": (v, e), est: (ratio, err), ...}} from plots/pdf/<var>/<label>.npz.

    Reads only the stored inclusive totals, exactly as closure_root.era_table
    does, so the figure and the markdown table cannot disagree.
    """
    wvars = wvars or SCALE_ORDER
    rows = {}
    for v in wvars:
        p = npz_dir / v / f"{label}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        obs, obs_e = float(d["truth_total"][0]), float(d["truth_total_err"][0])
        cell = {"obs": (obs, obs_e)}
        for est in (str(x) for x in d["estimators"]):
            t, te = float(d[f"total_{est}"][0]), float(d[f"total_{est}_err"][0])
            r = t / obs if obs else float("nan")
            # Observed and Expected come from disjoint row sets, so the
            # marginal error is the quadrature sum. It is NOT the error on the
            # shift between two variations -- those share every row.
            cell[est] = (r, abs(r) * np.hypot(te / t if t else 0.0,
                                              obs_e / obs if obs else 0.0))
        rows[v] = cell
    if not rows:
        raise SystemExit(f"no <var>/{label}.npz under {npz_dir}")
    return rows


def fig_scale_closure(rows, label, out: Path, ests=None, fname=None,
                      title=None, note="", order=None, family=None,
                      labels=None, band=None, sub=None):
    """Exp/Obs against the ttbar theory variation, one line per estimator.

    The question the figure answers is not "does it close" -- that is the
    nominal point, already in RESULTS 4c/4f -- but "how far does each estimator
    travel when ttbar's scales move". So the y range is set by the data and the
    spread of each estimator is quoted in the legend.

    `order` / `family` / `labels` default to the 4l weight variations and are
    overridden by 4u, whose points are separate retuned SAMPLES rather than
    reweightings of the same rows. `band` (an estimator name) additionally
    shades that estimator's nominal +-1 sigma across the chart: with independent
    samples the eye cannot judge a shift from the point errors alone, because
    the nominal error enters every comparison too.
    """
    order = order or SCALE_ORDER
    family = family if family is not None else SCALE_FAMILY
    labels = labels if labels is not None else SCALE_LABEL
    have = [v for v in order if v in rows]
    ests = ests or [e for e in ("flat", "paper5", "sv3", "sv3m")
                    if all(e in rows[v] for v in have)]
    x = np.arange(len(have))

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.axhline(1.0, color=INK, ls="--", lw=1.0, zorder=1)
    # One band per estimator, not one for the chart: with two lines a single
    # band silently becomes the reference for both, and a reader judging the
    # unbanded line has nothing to judge "has it moved" against.
    if band:
        for b in (ests if band is True else [band]):
            if "nom" in rows and b in rows["nom"]:
                c, ce = rows["nom"][b]
                ax.axhspan(c - ce, c + ce, color=SCALE_COLOR.get(b, ACC),
                           alpha=0.10, zorder=0, lw=0)
    # Contiguous runs of one family, so the line never crosses the boundary.
    seg, fams = [], [family.get(v) for v in have]
    for i, f in enumerate(fams):
        if i and f == fams[i - 1]:
            seg[-1].append(i)
        else:
            seg.append([i])
    for est in ests:
        y = np.array([rows[v][est][0] for v in have])
        e = np.array([rows[v][est][1] for v in have])
        spread = float(y.max() - y.min())
        for j, idx in enumerate(seg):
            ax.errorbar(x[idx], y[idx], yerr=e[idx], fmt="o-", lw=1.8, ms=6,
                        capsize=3, color=SCALE_COLOR.get(est, ACC), zorder=3,
                        label=f"{est}   [spread {spread:.3f}]" if not j else None)
    for idx in seg[1:]:
        ax.axvline(idx[0] - 0.5, color=GREY, lw=0.8, ls=":", zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(v, v) for v in have])
    ax.set_ylabel("Expected / Observed")
    ax.set_title(title or f"Per-muon closure under $t\\bar t$ theory "
                          f"variations — {label}", fontsize=12)
    sub = (sub or
           "the fake rate is measured on QCD_MuEnriched and never moves: "
           "QCD is pythia8 and carries no LHE scale weights, so only the "
           "sample it is applied to varies") + note
    ax.set_xlabel("\n".join(textwrap.wrap(sub, 96)), fontsize=8, color=GREY)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    path = out / (fname or f"F_scale_closure_{label}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log.info("Wrote %s", path)


def build_scale_mechanism(cfg, args, out: Path):
    """Why a variation moves the closure at all: does it change the TRUE tight
    fraction?

    Exp/Obs cancels any reweighting uncorrelated with the tight/fail split, so
    the closure moves only if f_true = sum_tight w s / sum_all w s moves. This
    writes that number, and the muon-local quantities that explain it, to
    mechanism.json so the deck and RESULTS 4l read it instead of quoting a
    number typed by hand. RESULTS 4l "Why the scales cancel and the shower does
    not".
    """
    import json
    # the single definition of which column carries which variation
    from .closure_root import SCALE_VARS
    cols = ["weight", "isTight", "jet_nconst", "sv_masssum", "mu_conept",
            "mu_miniiso"] + [c for c in SCALE_VARS.values() if c]
    a = ak.from_parquet(Path(args.ntuples), columns=cols)
    w0 = np.asarray(ak.to_numpy(a["weight"]), dtype=np.float64)
    tight = np.asarray(ak.to_numpy(a["isTight"])).astype(bool)
    obs = {k: np.asarray(ak.to_numpy(a[k]), dtype=np.float64)
           for k in ("jet_nconst", "sv_masssum", "mu_conept", "mu_miniiso")}

    def wmean(x, w):
        m = np.isfinite(x)
        return float((x[m] * w[m]).sum() / w[m].sum())

    res = {}
    for v, col in SCALE_VARS.items():
        s = (np.ones_like(w0) if col is None
             else np.asarray(ak.to_numpy(a[col]), dtype=np.float64))
        w = w0 * s
        res[v] = {"f_true": float(w[tight].sum() / w.sum()),
                  **{k: wmean(x, w) for k, x in obs.items()}}
    res["_n_rows"] = int(len(w0))
    dest = out / "mechanism.json"
    dest.write_text(json.dumps(res, indent=2))
    log.info("Wrote %s (f_true nominal %.6f, FSR/2 %+.3f%%)", dest,
             res["nom"]["f_true"],
             100 * (res["fsrdown"]["f_true"] / res["nom"]["f_true"] - 1))


# --- ttbar modelling variations of the application sample (RESULTS.md 4u) ----
#
# The 4l analogue, with one structural difference that changes how the chart is
# read: these are dedicated retuned SAMPLES, not reweightings of the same rows.
# Nominal and variation share no events, so the point errors do NOT cancel
# against each other and the nominal's own error enters every comparison. Hence
# `band="flat"` below: the shaded strip is the nominal +-1 sigma, and a point
# inside it has not moved.
#
# x order pairs down/up either side of `nom` where a pair exists, exactly as
# SCALE_ORDER does, and a rule separates the four families -- shower alphaS,
# colour reconnection, ME/PS matching, top mass -- because a continuous
# nine-point line across them would read as one scan.
TUNE_ORDER = ["cp5down", "nom", "cp5up",
              "cr1", "cr2",
              "hdampdown", "hdampup",
              "mtopdown", "mtopup"]
TUNE_FAMILY = {"cp5down": "cp5", "nom": "cp5", "cp5up": "cp5",
               "cr1": "cr", "cr2": "cr",
               "hdampdown": "hdamp", "hdampup": "hdamp",
               "mtopdown": "mtop", "mtopup": "mtop"}
TUNE_LABEL = {"nom": "nominal", "cp5up": "CP5 up", "cp5down": "CP5 down",
              "cr1": "CR1", "cr2": "CR2",
              "hdampup": r"$h_{damp}\!\times\!2$",
              "hdampdown": r"$h_{damp}\!/2$",
              "mtopdown": r"$m_t\!=\!171.5$", "mtopup": r"$m_t\!=\!173.5$"}


def build_tune(args, out: Path):
    npz_dir = Path(args.tune_dir)
    wvars = [v for v in args.tune_vars.split(",") if v] or TUNE_ORDER
    ests = [e for e in args.tune_ests.split(",") if e] or None
    for label in (l for l in args.tune_labels.split(",") if l):
        rows = scale_rows(npz_dir, label, wvars)
        log.info("%s: %d variations, Observed %.1f -> %.1f", label, len(rows),
                 min(r["obs"][0] for r in rows.values()),
                 max(r["obs"][0] for r in rows.values()))
        # The shift error, which is what a reader actually needs and which the
        # per-point bars do not show. Independent samples, so plain quadrature
        # is correct here -- unlike 4l, where the same rows made it an 8x
        # overstatement.
        for est in (ests or ["flat", "sv3"]):
            if "nom" not in rows or est not in rows["nom"]:
                continue
            c, ce = rows["nom"][est]
            worst = max(((abs(rows[v][est][0] - c), v) for v in rows
                         if v != "nom" and est in rows[v]), default=(0.0, "-"))
            shift_err = float(np.hypot(ce, max(
                (rows[v][est][1] for v in rows if v != "nom"), default=0.0)))
            log.info("  %-6s nominal %.4f +- %.4f ; largest shift %.4f (%s) ; "
                     "shift error ~%.4f", est, c, ce, worst[0], worst[1],
                     shift_err)
        fig_scale_closure(
            rows, label, out, ests=ests, order=TUNE_ORDER,
            family=TUNE_FAMILY, labels=TUNE_LABEL, band=True,
            fname=f"F_tune_closure_{label}.png",
            title=f"Trilepton closure under $t\\bar t$ modelling "
                  f"variations — {label}",
            sub="dedicated retuned samples, not reweightings: each point has "
                "independent statistics (36-43% of the nominal), so the shaded "
                "band is the nominal +-1 sigma and a point inside it has not "
                "moved. TTLL only -- no TTToSemiLeptonic variation exists",
            note=args.tune_note)


def build_scale(args, out: Path):
    npz_dir = Path(args.scale_dir)
    wvars = [v for v in args.scale_vars.split(",") if v] or None
    ests = [e for e in args.scale_ests.split(",") if e] or None
    for label in (l for l in args.scale_labels.split(",") if l):
        rows = scale_rows(npz_dir, label, wvars)
        log.info("%s: %d variations, Observed %.1f -> %.1f", label, len(rows),
                 min(r["obs"][0] for r in rows.values()),
                 max(r["obs"][0] for r in rows.values()))
        fig_scale_closure(rows, label, out, ests=ests, note=args.scale_note)


def build_cancellation(cfg, args, out: Path):
    models = Path(args.models)
    runs = []
    for spec in args.cancel_runs.split(";"):
        title, source, arm, ntup = [s.strip() for s in spec.split(",")]
        log.info("cancellation: %s  (%s / %s)", title, source, arm)
        runs.append((title, cancellation_rows(cfg, models, source, arm, ntup)))
    fig_cancellation(runs, out, suptitle=args.cancel_title,
                     subtitle=args.cancel_subtitle, fname=args.cancel_name)


def build_features(cfg, args, out: Path):
    models = Path(args.models)
    transfer_dir = Path(args.transfer_dir)
    arms = [a for a in args.arms.split(",") if a]

    # Default is everything, so an unqualified --features run is unchanged.
    # Adding one arm to one chart should not silently rewrite the other eight
    # figures (and `best_arm.txt`) with it — those are cited in RESULTS.md and
    # in the deck, and they are only comparable if they were all built together.
    picked = set(FEATURE_FIGS if args.figs is None
                 else [f for f in args.figs.split(",") if f])
    unknown = picked - set(FEATURE_FIGS)
    if unknown:
        raise SystemExit(f"unknown --figs {sorted(unknown)}; "
                         f"have {list(FEATURE_FIGS)}")
    want = picked.__contains__

    ref = reference_row(Path(args.transfer_json))
    # `--source` names the checkpoint stem: `qcd` for the analysis WP, `qcdpog`
    # for the POG-WP validation, `qcd3` for Run 3 — which --features could not
    # see at all while this was hardcoded.
    rows = arm_rows(models, transfer_dir, arms, args.source)
    # --rename relabels arms for presentation only (sv3=A,sv6=B). Applied after
    # loading, so the files on disk are still found by their real names.
    ren = dict(kv.split("=", 1) for kv in args.rename.split(",") if kv)
    for r in rows:
        r["arm"] = ren.get(r["arm"], r["arm"])
    # Whatever in --rename names a reference row rather than an arm is applied
    # as a display label there instead.
    refs = tuple(k for k in args.refs.split(",") if k)
    if not rows:
        raise SystemExit(f"no arm has both a meta.json and a transfer.json yet "
                         f"(looked for nff_{args.source}_<arm>.meta.json under "
                         f"{models} and <arm>/transfer.json under "
                         f"{transfer_dir}; arms {arms})")

    if want("feature_transfer"):
        fig_feature_transfer(rows, ref, out)
    if want("arm_table"):
        fig_arm_table(rows, ref, out, refs, args.fig_stem, ren)
    if want("feature_auc"):
        fig_feature_auc(rows, ref, out)
    # The two inclusive-closure bar charts. They need the trilepton npz, which
    # closure_root.py --dump --trilepton writes; skip rather than fail if that
    # has not been run yet, since the rest of the figures do not depend on it.
    # Only the EVENT chart and the factorial read the npz; the per-muon chart
    # is built from transfer.json alone. Gating both on the file meant a POG-WP
    # run — which has no trilepton dump and cannot have one, the closnff tree
    # carrying no POG branches — silently produced nothing.
    tz = out / "trilep_hists.npz"
    need_tz = want("closure_bars_event") or want("factorial")
    if need_tz and not tz.exists():
        log.warning("no %s — skipping the event closure chart", tz)
    if want("closure_bars_muon") or (need_tz and tz.exists()):
        fig_closure_bars(rows, ref, tz if tz.exists() else None, out, want,
                         wp_note(cfg), refs, args.fig_stem, ren, args.bar_note)
    if want("factorial") and tz.exists():
        fig_factorial(rows, tz, out)
    if want("feature_diff"):
        fig_feature_diff(rows, ref, out)
    if want("missing"):
        fig_missing(args.source_ntuples, args.ntuples, out)
    if want("why_nconst"):
        fig_why_nconst(args.source_ntuples, args.ntuples, out)
    # Data vs MC for the sv3 inputs. `--ntuples` is the prompt-subtracted data
    # parquet here and `--source-ntuples` the QCD MC, i.e. the same two-file
    # convention the figures above use, and the MeasReg cut is taken from the
    # config so it cannot drift from the one the model was trained under.
    if want("datamc"):
        fig_datamc(args.ntuples, args.source_ntuples, out, cfg.get("select"))

    # Permutation importance for the best-transferring arm — the one the deck
    # ends up recommending, so the reader can see what it leans on.
    if not want("importance"):
        return
    best = min(rows, key=lambda r: abs(r["matrix"] - 1.0))
    log.info("Best arm by |matrix/truth - 1|: %s (%.4f)", best["arm"],
             best["matrix"])
    ff = FakeFactor(models / f"nff_{args.source}_{best['arm']}.pt")
    cols = D.load(Path(args.source_ntuples), cfg, ff.feature_set)
    fig_importance(ff, cols, ff.splits["test"], best["arm"], out)
    fig_feature_table(ff, out)          # the appendix "what are the inputs" table
    del cols
    # make_decks.py reads this so the slide text names the same arm the figures
    # were built for, rather than repeating the selection rule and drifting.
    (out / "best_arm.txt").write_text(best["arm"])


def _cc_ratio(num, den, num_var, den_var, covariance=0.0):
    """Delta-method ratio, including shared-event covariance and signed weights."""
    if den <= 0 or not np.isfinite([num, den, num_var, den_var, covariance]).all():
        return {"value": None, "error": None}
    value = num / den
    variance = (num_var + value * value * den_var - 2 * value * covariance) / den**2
    return {"value": float(value), "error": float(np.sqrt(max(0., variance)))}


def _cc_moments(w, tight, f, cells, size):
    """Per-cell sums of [tight yield, fail yield, predicted tight yield]."""
    F, _ = clamped_fake_factor(f)
    values = np.column_stack((w * tight, w * ~tight, w * ~tight * F))
    sums = np.stack([np.bincount(cells, weights=v, minlength=size)
                     for v in values.T], axis=1)
    cov = np.empty((size, 3, 3))
    for i in range(3):
        for j in range(3):
            cov[:, i, j] = np.bincount(
                cells, weights=values[:, i] * values[:, j], minlength=size)
    return sums, cov


def _cc_native(w, tight, f):
    s, v = _cc_moments(w, tight, f, np.zeros(len(w), dtype=int), 1)
    t, l, m = s[0]
    fv = np.asarray(f, dtype=float)
    p = w * fv
    # rate prediction and observed overlap on tight rows; retain covariance.
    result = {"rows": len(w), "tight_rows": int(tight.sum()),
              "truth": float(t), "truth_error": float(np.sqrt(v[0, 0, 0])),
              "fail": float(l), "prediction": float(m),
              "tight_neff": float(t*t/v[0, 0, 0]) if v[0, 0, 0] else 0.,
              "fail_neff": float(l*l/v[0, 1, 1]) if v[0, 1, 1] else 0.,
              "matrix": _cc_ratio(m, t, v[0, 2, 2], v[0, 0, 0]),
              "rate": _cc_ratio(p.sum(), t, np.square(p).sum(), v[0, 0, 0],
                                (p[tight] * w[tight]).sum()),
              "true_F": _cc_ratio(t, l, v[0, 0, 0], v[0, 1, 1]),
              "clipped_fail_rows": int(((fv < .001) | (fv > .95))[~tight].sum())}
    return result


def _cc_cells(rows, f, eras, pt_edges, eta_edges, score_edges):
    dims = (len(eras), len(pt_edges)-1, len(eta_edges)-1, len(score_edges)-1)
    ei = np.array([eras.index(str(e)) for e in rows["era"]], dtype=int)
    indices = [ei]
    for x, edges in ((rows["mu_conept"], pt_edges),
                     (rows["mu_abseta"], eta_edges), (f, score_edges)):
        if not np.isfinite(x).all() or np.min(x) < edges[0]:
            raise ValueError("c calibration: nonfinite or below-domain cell coordinate")
        indices.append(np.clip(np.searchsorted(edges, x, side="right")-1,
                               0, len(edges)-2))
    return np.ravel_multi_index(indices, dims), dims


def _cc_transport(q, dy, fq, fd, eras, pt_edges, eta_edges, score_edges, min_neff):
    """Transport QCD true-c T/L to the DY fail population; no target-tight fit.

    U = sum L_DY * T_QCD/L_QCD; V = sum L_DY * M_QCD/L_QCD.
    (V/U) * (U/T_DY) * (M_DY/V) = M_DY/T_DY exactly on common support.
    These are coarse-cell diagnostics, not a new deployed estimator. Source
    ratios and target yields share events; the full delta covariance is kept.
    """
    cq, dims = _cc_cells(q, fq, eras, pt_edges, eta_edges, score_edges)
    cd, _ = _cc_cells(dy, fd, eras, pt_edges, eta_edges, score_edges)
    size = int(np.prod(dims))
    qs, qv = _cc_moments(q["weight"], q["isTight"], fq, cq, size)
    ds, dv = _cc_moments(dy["weight"], dy["isTight"], fd, cd, size)
    neff = np.divide(qs[:, :2]**2, np.diagonal(qv, axis1=1, axis2=2)[:, :2],
                     out=np.zeros_like(qs[:, :2]),
                     where=np.diagonal(qv, axis1=1, axis2=2)[:, :2] > 0)
    valid = (qs[:, :2] > 0).all(axis=1) & (neff >= min_neff).all(axis=1)
    if not valid.any():
        raise ValueError("No common-support cells for c calibration")
    tq, lq, mq = qs[valid].T
    td, ld, md = ds[valid].T
    u, v = ld*tq/lq, ld*mq/lq
    totals = np.array([u.sum(), v.sum(), md.sum(), td.sum()])
    jq = np.zeros((len(tq), 4, 3))
    jd = np.zeros_like(jq)
    jq[:, 0, 0], jq[:, 0, 1] = ld/lq, -ld*tq/lq**2
    jq[:, 1, 1], jq[:, 1, 2] = -ld*mq/lq**2, ld/lq
    jd[:, 0, 1], jd[:, 1, 1] = tq/lq, mq/lq
    jd[:, 2, 2], jd[:, 3, 0] = 1., 1.
    cov = (np.einsum("nai,nij,nbj->ab", jq, qv[valid], jq)
           + np.einsum("nai,nij,nbj->ab", jd, dv[valid], jd))
    ratio = lambda a, b: _cc_ratio(totals[a], totals[b], cov[a, a],
                                   cov[b, b], cov[a, b])
    result = {"qcd_bias_matched": ratio(1, 0), "true_transfer": ratio(0, 3),
              "within_cell": ratio(2, 1), "dy_matched": ratio(2, 3),
              "totals_U_V_M_T": totals.tolist(), "covariance": cov.tolist(),
              "supported_cells": int(valid.sum()), "all_cells": size}
    keep = valid[cd]
    w, t = dy["weight"], dy["isTight"]
    for label, mask in (("tight", t), ("fail", ~t)):
        result[label+"_coverage"] = float(w[keep & mask].sum()/w[mask].sum())
        result[label+"_abs_coverage"] = float(
            np.abs(w[keep & mask]).sum()/np.abs(w[mask]).sum())
    factors = [result[k]["value"] for k in
               ("qcd_bias_matched", "true_transfer", "within_cell")]
    if all(x is not None for x in factors):
        assert np.isclose(np.prod(factors), result["dy_matched"]["value"])
    return result, (qs, qv, ds, dv, valid, dims)


def _cc_read_dy(roots, eras, numerical):
    """One nonprompt c per 3Mu event, preserving prompt-fail rows for a bridge."""
    import uproot
    from .closure_root import CHANNEL_CODE
    FSENT, ISENT = -999.0, -99  # Same per-slot sentinels as dump_trilepton.
    rename = {"mu_conept": "conept", "mu_abseta": "abseta",
              "mu_pt": "pt", "mu_jetPtRelv2": "jetPtRelv2",
              "mu_jetNDauCharged": "jetNDauCharged", "ev_mt": "mt"}
    features = sorted(set(numerical) | {"mu_conept", "mu_abseta", "sv_n"})
    parts, paths = [], []
    for era in eras:
        for sample in ("DYJets", "DYJets10to50"):
            candidates = [r/f"{era}_closdy"/f"{sample}.root" for r in roots]
            existing = [p for p in candidates if p.exists()]
            if not existing:
                raise FileNotFoundError(f"No {era}/{sample} in {roots}")
            path = existing[-1]
            paths.append(path)
            names = {"channel", "region", "n_fail", "weight", "run", "lumi", "evt"}
            for i in range(1, 4):
                names.update(f"mu{i}_{f}" for f in ("isPrompt", "isTight", "flavor"))
                names.update(f if f.startswith("ev_") and f != "ev_mt"
                             else f"mu{i}_{rename.get(f, f)}" for f in features)
            # The installed fsspec async range reader stalls on this mount.
            # A binary stream selects uproot's synchronous ObjectSource; same
            # ROOT bytes and interpretation, without the async range queue.
            log.info("Reading DY c branches: %s", path)
            with path.open("rb") as stream, uproot.open(stream) as source:
                tree = source["clos"]
                missing = names - set(tree.keys())
                if missing:
                    raise ValueError(f"{path}: missing branches {sorted(missing)}")
                d = tree.arrays(sorted(names), library="np")
            prompt = np.stack([d[f"mu{i}_isPrompt"].astype(bool) for i in range(1, 4)])
            tight = np.stack([d[f"mu{i}_isTight"].astype(bool) for i in range(1, 4)])
            flavor = np.stack([d[f"mu{i}_flavor"] for i in range(1, 4)])
            one_c = ((d["channel"] == CHANNEL_CODE["3mu"])
                     & ((~prompt).sum(axis=0) == 1)
                     & ((flavor == 1) & ~prompt).any(axis=0))
            idx = np.flatnonzero(one_c)
            slot = np.argmax(~prompt[:, idx], axis=0)
            assert np.array_equal((~tight[:, idx]).sum(axis=0), d["n_fail"][idx])
            assert np.array_equal(tight[:, idx].all(axis=0), d["region"][idx] == 0)
            part = {"weight": d["weight"][idx].astype(float),
                    "era": np.full(len(idx), era), "slot": slot,
                    "prompt_tight": (tight[:, idx] | ~prompt[:, idx]).all(axis=0),
                    "isTight": tight[:, idx][slot, np.arange(len(idx))]}
            for i in range(1, 4):
                part[f"slot{i}_isTight"] = tight[i-1, idx]
                for f in features:
                    key = f if f.startswith("ev_") and f != "ev_mt" else f"mu{i}_{rename.get(f, f)}"
                    a = d[key][idx].astype(float)
                    sentinel = FSENT if d[key].dtype.kind == "f" else ISENT
                    a = np.where(a == sentinel, np.nan, a)
                    part[f"slot{i}_{f}"] = a
            for f in features:
                part[f] = np.stack([part[f"slot{i}_{f}"] for i in range(1, 4)])[
                    slot, np.arange(len(idx))]
            parts.append(part)
            log.info("c calibration DY: %s, %d one-c events, %d prompt-tight",
                     path, len(idx), part["prompt_tight"].sum())
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, paths


def _cc_collect(cfg, args, out):
    import torch
    import copy
    import hashlib
    from .transfer import flat_fake_rate
    torch.set_num_threads(args.cc_threads)
    arms = [a for a in args.arms.split(",") if a]
    paths = [Path(args.models)/f"nff_{args.source}_{a}.pt" for a in arms]
    metadata = [json.loads(p.with_suffix(".meta.json").read_text()) for p in paths]
    numerical = sorted({D.base_column(f) for m in metadata
                        for f in m["features"]["numerical"]})
    f0 = FakeFactor(paths[0], device="cpu")
    eras = [str(e) for e in f0.enc.cat_levels["era"]]
    idx = f0.splits["test"]
    union = copy.deepcopy(f0.cfg)
    union["feature_sets"]["_c_calibration_union"] = {
        "numerical": numerical, "categorical": ["era"]}
    cols = D.load(Path(args.ntuples), union, "_c_calibration_union", extra=["flavor", "sv_n"])
    n = len(cols["weight"])
    if any(m["n_rows"] != n for m in metadata):
        raise ValueError("QCD row count no longer agrees with model split metadata")
    partition = np.concatenate(list(f0.splits.values()))
    if not np.array_equal(np.sort(partition), np.arange(n)):
        raise ValueError("Stored QCD splits do not partition the input")
    del partition
    # Apply the stored test index BEFORE the flavour selection.
    take = idx[np.asarray(cols["flavor"])[idx] == 1]
    q = {k: v[take] for k, v in cols.items()}
    del cols
    log.info("QCD held-out c: %d of %d test rows", len(take), len(idx))
    # Save the source diagnosis before touching the remote DY trees. Inference
    # can then be reused if remote I/O is interrupted.
    signature = json.dumps([(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                            for p in [Path(args.ntuples)] + paths])
    qpath = out/f"qcd_predictions_{args.cc_label}.npz"
    qpred = {}
    if qpath.exists():
        with np.load(qpath, allow_pickle=False) as z:
            if str(z["signature"]) == signature and np.array_equal(z["test_index"], take):
                qpred = {a: z[f"f_{a}"] for a in ["flat"]+arms}
                log.info("Reusing verified QCD prediction cache: %s", qpath)
    if not qpred:
        for arm, path in zip(arms, paths):
            ff = FakeFactor(path, device="cpu")
            if float(ff.cfg["train"]["reg_lambda"]) != 0 or not np.array_equal(ff.splits["test"], idx):
                raise ValueError(f"{arm}: inconsistent regularization or held-out split")
            log.info("QCD true-c inference: %s", arm)
            qpred[arm] = ff.fake_rate(q)
            del ff
        qpred["flat"] = flat_fake_rate(q, cfg, "QCD_MuEnriched")
        np.savez_compressed(qpath, signature=np.array(signature), test_index=take,
            **{k: q[k] for k in ("weight", "isTight", "era", "mu_conept", "mu_abseta", "sv_n")},
            **{f"f_{a}": f for a, f in qpred.items()})
    qreport = {a: _cc_native(q["weight"], q["isTight"], qpred[a]) for a in ["flat"]+arms}
    (out/f"qcd_test_{args.cc_label}.json").write_text(json.dumps(qreport, indent=2, allow_nan=False))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in zip(axes, ("rate", "matrix"),
            ("Probability sum: sum(w f) / tight", "Deployed fake factor: sum(fail w F) / tight")):
        names = ["flat"]+arms
        points = [qreport[a][metric] for a in names]
        ax.errorbar(np.arange(len(names)), [p["value"] for p in points],
                    yerr=[p["error"] for p in points], fmt="o", capsize=3)
        ax.axhline(1, color="black", lw=1, ls="--")
        ax.set(xticks=np.arange(len(names)), xticklabels=names, title=title,
               ylabel="Predicted / observed tight yield")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"{args.cc_label}: QCD true-c, held-out test split ({len(take):,} muons)")
    fig.text(.5, .015, "Weighted MC statistical errors only, model fixed. The rate sum includes its covariance with truth.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .93))
    for ext in ("png", "pdf"):
        fig.savefig(out/f"qcd_test_{args.cc_label}.{ext}", dpi=300)
    plt.close(fig)
    log.info("QCD-only results and figures saved for %s", args.cc_label)
    roots = [Path(r) for r in args.cc_closnff.split(",")]
    dy, dy_paths = _cc_read_dy(roots, eras, numerical)
    result = {}
    for label, rows in (("qcd", q), ("dy", dy)):
        for field in ("weight", "isTight", "era", "mu_conept", "mu_abseta", "sv_n"):
            result[f"{label}__{field}"] = rows[field]
    result["qcd__test_index"] = take
    result["dy__prompt_tight"] = dy["prompt_tight"]
    mtight = np.stack([dy[f"slot{i}_isTight"] for i in range(1, 4)])
    nfail = (~mtight).sum(axis=0)
    result["dy__event_tight"] = nfail == 0
    audit = []
    for arm, path, meta in zip(arms, paths, metadata):
        ff = FakeFactor(path, device="cpu")
        if float(ff.cfg["train"]["reg_lambda"]) != 0:
            raise ValueError(f"{arm}: reg_lambda is not zero")
        if not np.array_equal(ff.splits["test"], idx):
            raise ValueError(f"{arm}: different test split; compare on common held-out events")
        if ff.cfg.get("select") != f0.cfg.get("select") or ff.cfg.get("label") != f0.cfg.get("label"):
            raise ValueError(f"{arm}: different training population or label")
        if set(ff.enc.cat_levels["era"]) != set(eras):
            raise ValueError(f"{arm}: incompatible eras")
        log.info("c calibration inference: %s", arm)
        result[f"qcd__f_{arm}"] = qpred[arm]
        fs = []
        for i in range(1, 4):
            c = {k.removeprefix(f"slot{i}_"): v for k, v in dy.items()
                 if k.startswith(f"slot{i}_")}
            c["era"] = dy["era"]
            for feature in ff.enc.numerical:
                if not np.isfinite(D.column(c, feature)).any():
                    raise ValueError(f"{arm}: all-NaN DY {feature}")
            fs.append(ff.fake_rate(c))
        fs = np.stack(fs)
        result[f"dy__f_{arm}"] = fs[dy["slot"], np.arange(len(dy["slot"]))]
        result[f"dy__event_prediction_{arm}"] = np.where(
            nfail > 0, (-1.)**(nfail+1)*np.prod(
                np.where(mtight, 1., clamped_fake_factor(fs)[0]), axis=0), 0.)
        audit.append({"arm": arm, "path": str(path),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "train_config": meta["train_config"], "test_rows": len(idx),
                      "stored_test_inclusive_rate_closure": meta["test_closure"]})
        del ff
    # Keep the deployed binned map as a baseline, with the same clamp.
    result["qcd__f_flat"] = qpred["flat"]
    fs = []
    for i in range(1, 4):
        c = {k.removeprefix(f"slot{i}_"): v for k, v in dy.items()
             if k.startswith(f"slot{i}_")}
        c["era"] = dy["era"]
        fs.append(flat_fake_rate(c, cfg, "QCD_MuEnriched"))
    fs = np.stack(fs)
    result["dy__f_flat"] = fs[dy["slot"], np.arange(len(dy["slot"]))]
    result["dy__event_prediction_flat"] = np.where(
        nfail > 0, (-1.)**(nfail+1)*np.prod(
            np.where(mtight, 1., clamped_fake_factor(fs)[0]), axis=0), 0.)
    for key, val in result.items():
        if "__f_" in key and not np.isfinite(val).all():
            raise ValueError(f"Nonfinite predictions in {key}")
    result["arms"] = np.array(["flat"]+arms)
    result["eras"] = np.array(eras)
    provenance = {"models": audit, "inputs": [
        {"path": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in [Path(args.ntuples)] + dy_paths],
        "selection": "QCD stored test split, flavor=1; DY 3Mu exactly one nonprompt c. "
                     "Direct diagnostic additionally requires both prompt muons tight.",
        "split_caveat": "Original bundles store row indices, not row fingerprints; "
                         "row counts, partition and cross-model test indices verified.",
        "command": __import__("sys").argv}
    result["provenance_json"] = np.array(json.dumps(provenance))
    dest = out/f"rows_{args.cc_label}.npz"
    np.savez_compressed(dest, **result)
    log.info("Saved %s", dest)
    return result


def _cc_draw_profiles(rows, arm, label, out, pt_edges, score_edges):
    import csv
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    records = []
    for col, (field, edges, xlabel) in enumerate((
            ("score", score_edges, "Predicted fake-rate interval"),
            ("mu_conept", pt_edges, r"$p_T^{corr}$ interval [GeV]"))):
        ticklabels = [f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}"
                      for a, b in zip(edges[:-1], edges[1:])]
        for name, color, shift in (("qcd", "#1769aa", -.08), ("dy", "#c44e52", .08)):
            r = rows[name]
            f = r[f"f_{arm}"]
            x = f if field == "score" else r[field]
            bins = np.clip(np.searchsorted(edges, x, side="right")-1, 0, len(edges)-2)
            s, v = _cc_moments(r["weight"], r["isTight"], f, bins, len(edges)-1)
            for row, (ni, di) in enumerate(((0, 1), (2, 0))):
                rr = [_cc_ratio(ss[ni], ss[di], vv[ni, ni], vv[di, di], vv[ni, di])
                      for ss, vv in zip(s, v)]
                good = [(ss[di] > 0 and ss[di]**2 >= 4*vv[di,di])
                        for ss,vv in zip(s,v)]
                vals = [np.nan if z["value"] is None or not ok else z["value"]
                        for z,ok in zip(rr,good)]
                errs = [np.nan if z["error"] is None or not ok else z["error"]
                        for z,ok in zip(rr,good)]
                for b, (z, ok) in enumerate(zip(rr, good)):
                    records.append({"sample": name, "axis": field,
                        "bin_low": edges[b], "bin_high": edges[b+1],
                        "metric": "true_F" if row == 0 else "matrix_closure",
                        "value": z["value"], "error": z["error"],
                        "drawn": ok and z["value"] is not None,
                        "tight": s[b,0], "fail": s[b,1], "prediction": s[b,2],
                        "tight_sumw2": v[b,0,0], "fail_sumw2": v[b,1,1],
                        "prediction_sumw2": v[b,2,2]})
                    if name == "dy" and not ok:
                        axes[row,col].axvspan(b-.35,b+.35,color="#aaaaaa",alpha=.13)
                        axes[row,col].text(b,.03,"DY low stat",rotation=90,
                            transform=axes[row,col].get_xaxis_transform(),
                            ha="center",va="bottom",fontsize=8,color="#777777")
                axes[row, col].errorbar(np.arange(len(vals))+shift, vals, yerr=errs,
                    fmt="o-", ms=4, capsize=3, color=color,
                    label="QCD held-out c" if name == "qcd" else "DY c, prompt pair tight")
            axes[1, col].set_xticks(np.arange(len(ticklabels)), ticklabels)
            axes[1, col].set_xlabel(xlabel)
            axes[0, col].set_xticks(np.arange(len(ticklabels)), ticklabels)
        axes[0, col].set_ylabel("Measured fake factor T / fail")
        axes[1, col].set_ylabel("Predicted / observed tight yield")
        axes[1, col].axhline(1, color="black", lw=1, ls="--")
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f"{label}: true-c calibration / {arm}", fontsize=17)
    fig.text(.5, .02, "Native populations; era/kinematic mixtures differ. See decomposition for matched comparison.\n"
             "Statistical errors only; f clamp [0.001, 0.95]. Ratios with denominator < 2 stat. errors omitted (saved in CSV).",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .075, 1, .95))
    for ext in ("png", "pdf"):
        fig.savefig(out/f"calibration_{label}_{arm}.{ext}", dpi=300)
    plt.close(fig)
    with (out/f"profiles_{label}_{arm}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def build_c_calibration(cfg, args, out):
    """Diagnose source c calibration separately from QCD -> DY transport."""
    import csv
    out.mkdir(parents=True, exist_ok=True)
    if args.cc_draw_only:
        with np.load(out/f"rows_{args.cc_label}.npz", allow_pickle=False) as z:
            cache = {k: z[k] for k in z.files}
    else:
        cache = _cc_collect(cfg, args, out)
    arms = [str(a) for a in cache["arms"]]
    eras = [str(e) for e in cache["eras"]]
    rows = {s: {k.removeprefix(s+"__"): v for k, v in cache.items()
                if k.startswith(s+"__")} for s in ("qcd", "dy")}
    dy_full = rows["dy"]
    clean = dy_full["prompt_tight"].astype(bool)
    rows["dy"] = {k: v[clean] for k, v in dy_full.items()}
    pt = np.array([10., 15., 20., 30., 50., np.inf])
    eta = np.array(cfg["binning"]["abseta"], dtype=float)
    score = np.array([0., .15, .30, .50, 1.])
    label = args.cc_label
    report = {"provenance": json.loads(str(cache["provenance_json"])),
              "label": label, "matching": {"pt_edges": [10,15,20,30,50,"inf"],
                  "eta_edges": eta.tolist(), "score_edges": score.tolist(),
                  "eras": eras, "source_min_tight_and_fail_neff": args.cc_min_neff},
              "arms": {}}
    table, cell_table = [], []
    reference = np.load(args.cc_closure_ref) if args.cc_closure_ref else None
    for arm in arms:
        a = {}
        for s, r in rows.items():
            a[s] = _cc_native(r["weight"], r["isTight"], r[f"f_{arm}"])
        # Same single-c category and full event estimator as closure_root.
        w = dy_full["weight"]
        t = dy_full["event_tight"].astype(bool)
        pred = w * dy_full[f"event_prediction_{arm}"]
        truth = w[t].sum()
        a["dy_full_event"] = _cc_ratio(pred.sum(), truth, np.square(pred).sum(),
                                       np.square(w[t]).sum())
        a["prompt_fail_prediction"] = float(pred[~clean].sum())
        assert np.isclose(a["dy"]["truth"], truth)
        assert np.isclose(pred[clean].sum(), a["dy"]["prediction"])
        if reference is not None and f"flavsplit__c__exp_{arm}" in reference:
            expected = float(reference[f"flavsplit__c__exp_{arm}"][0])
            reftruth = float(reference["flavsplit__c__truth"][0])
            if not (np.isclose(pred.sum(), expected, rtol=2e-5)
                    and np.isclose(truth, reftruth, rtol=2e-5)):
                raise ValueError(f"{arm}: DY full-event bridge disagrees with reference: "
                                 f"{pred.sum()}/{truth} vs {expected}/{reftruth}")
            a["closure_reference_verified"] = True
        q, d = rows["qcd"], rows["dy"]
        a["matched"], cells = _cc_transport(q, d, q[f"f_{arm}"], d[f"f_{arm}"],
                                             eras, pt, eta, score, args.cc_min_neff)
        # Coarser score cells reveal dependence on the conditioning resolution.
        a["matched_coarse_score"], _ = _cc_transport(q, d, q[f"f_{arm}"], d[f"f_{arm}"],
            eras, pt, eta, np.array([0., .3, 1.]), args.cc_min_neff)
        a["by_era"] = {}
        for era in eras:
            a["by_era"][era] = {}
            era_rows = {}
            for s, r in rows.items():
                m = r["era"] == era
                era_rows[s] = {k: v[m] for k, v in r.items()}
                a["by_era"][era][s] = _cc_native(r["weight"][m], r["isTight"][m],
                                                  r[f"f_{arm}"][m])
            eq, ed = era_rows["qcd"], era_rows["dy"]
            a["by_era"][era]["matched"], _ = _cc_transport(
                eq, ed, eq[f"f_{arm}"], ed[f"f_{arm}"], [era],
                pt, eta, score, args.cc_min_neff)
        for s, r in rows.items():
            a[s+"_sv"] = {}
            for tag, mask in (("none", r["sv_n"] == 0), ("has", r["sv_n"] > 0)):
                a[s+"_sv"][tag] = _cc_native(r["weight"][mask], r["isTight"][mask],
                                               r[f"f_{arm}"][mask])
        report["arms"][arm] = a
        line = {"arm": arm}
        for tag, metric in (("qcd", a["qcd"]["matrix"]), ("dy", a["dy"]["matrix"]),
                            ("dy_full_event", a["dy_full_event"]),
                            *[(k, a["matched"][k]) for k in
                              ("qcd_bias_matched", "true_transfer", "within_cell", "dy_matched")]):
            line[tag] = metric["value"]
            line[tag+"_error"] = metric["error"]
        line.update({k: a["matched"][k] for k in
                     ("tight_coverage", "fail_coverage", "tight_abs_coverage", "fail_abs_coverage")})
        table.append(line)
        qs, qv, ds, dv, valid, dims = cells
        for j in range(len(valid)):
            ei, pi, ai, si = np.unravel_index(j, dims)
            c = {"arm": arm, "era": eras[ei], "pt_low": pt[pi], "pt_high": pt[pi+1],
                 "eta_low": eta[ai], "eta_high": eta[ai+1], "score_low": score[si],
                 "score_high": score[si+1], "source_supported": bool(valid[j])}
            for source, sums, cov in (("qcd", qs, qv), ("dy", ds, dv)):
                for k, name in enumerate(("tight", "fail", "prediction")):
                    c[f"{source}_{name}"] = sums[j,k]
                    c[f"{source}_{name}_sumw2"] = cov[j,k,k]
            cell_table.append(c)
        _cc_draw_profiles(rows, arm, label, out, pt, score)
        log.info("%s: QCD c %.4f; DY c %.4f; matched source bias %.4f, transfer %.4f, within-cell %.4f",
                 arm, line["qcd"], line["dy"], line["qcd_bias_matched"],
                 line["true_transfer"], line["within_cell"])
    if reference is not None:
        reference.close()
    for name, records in (("summary", table), ("cells", cell_table)):
        with (out/f"{name}_{label}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out/f"report_{label}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for offset, key, title, color in ((-.22,"qcd","QCD held-out c","#1769aa"),
            (0.,"dy","DY c: prompt pair tight","#c44e52"),
            (.22,"dy_full_event","DY c: full event estimator","#777777")):
        ax.errorbar(x+offset, [r[key] for r in table], yerr=[r[key+"_error"] for r in table],
                    fmt="o", ms=5, capsize=3, label=title, color=color)
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set(xticks=x, xticklabels=arms, ylabel="Predicted / observed tight yield",
           title=f"{label}: does the c bias already exist in QCD?")
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=10)
    fig.text(.5,.015,"Native populations; no era / kinematic reweighting. MC statistical errors only; models fixed.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0,.04,1,1))
    for ext in ("png","pdf"):
        fig.savefig(out/f"closure_{label}.{ext}", dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(16,5.5))
    for ax, key, title in zip(axes, ("qcd_bias_matched","true_transfer","within_cell"),
            ("A: QCD model bias at DY composition", "B: true-c QCD / DY transfer", "C: within-cell model-shape difference")):
        ax.errorbar(x, [r[key] for r in table], yerr=[r[key+"_error"] for r in table],
                    fmt="o", color="#1769aa", capsize=3)
        coarse = [report["arms"][a]["matched_coarse_score"][key]["value"] for a in arms]
        ax.scatter(x+.15, coarse, marker="x", color="#c44e52", label="Coarser score bins")
        ax.axhline(1,color="black",ls="--",lw=1)
        ax.set(xticks=x,xticklabels=arms,title=title,ylabel="Factor (unity = no effect)")
        ax.tick_params(axis="x",rotation=35)
        ax.grid(axis="y",alpha=.25)
    axes[0].legend(fontsize=9)
    coverage = min(r["fail_abs_coverage"] for r in table)*100
    fig.suptitle(f"{label}: A x B x C = DY predicted / observed, on common support",fontsize=16)
    fig.text(.5,.025,f"Matched in era, conePt, |eta| and predicted f; DY fail |weight| coverage >= {coverage:.1f}%.\n"
             "Correlated MC statistical errors propagated; coarse cells leave residual conditioning differences. Not a deployed correction.",
             ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.93))
    for ext in ("png","pdf"):
        fig.savefig(out/f"decomposition_{label}.{ext}",dpi=300)
    plt.close(fig)
    # An aggregate transfer factor near one can conceal opposing era shifts.
    # Show the incumbent explicitly; all arms' per-era results are in JSON.
    baseline = next(a for a in arms if a != "flat")
    eralist = sorted(eras, key=lambda e: (e[:4], "postVFP" in e, e))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ex = np.arange(len(eralist))
    per = report["arms"][baseline]["by_era"]
    for offset, source, color, title in ((-.08, "qcd", "#1769aa", "QCD held-out c"),
            (.08, "dy", "#c44e52", "DY c, prompt pair tight")):
        points = [per[e][source]["matrix"] for e in eralist]
        axes[0].errorbar(ex+offset, [p["value"] for p in points],
                        yerr=[p["error"] for p in points], fmt="o", capsize=3,
                        color=color, label=title)
    points = [per[e]["matched"]["true_transfer"] for e in eralist]
    axes[1].errorbar(ex, [p["value"] for p in points],
                    yerr=[p["error"] for p in points], fmt="o", capsize=3, color="#1769aa")
    axes[0].set_ylabel("Predicted / observed tight yield")
    axes[1].set_ylabel("B: matched true-c QCD / DY transfer")
    axes[1].set_xticks(ex, eralist)
    axes[0].legend()
    for ax in axes:
        ax.axhline(1, color="black", ls="--", lw=1)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"{label} / {baseline}: check the eras before interpreting the aggregate")
    fig.text(.5, .015, "B uses era-specific common support. Statistical errors only; DY per-era c is limited.\n"
             "QCD and DY also differ in selection and trigger; B is not a process-only causal effect.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .95))
    for ext in ("png", "pdf"):
        fig.savefig(out/f"by_era_{label}.{ext}", dpi=300)
    plt.close(fig)
    log.info("c calibration done: %s", out)


def _si_cells(cal, test, ff, bins, score_only=False):
    """Validation-defined bins of exactly the information available to the net.

    Keep zero and missing values separate. Numerical coordinates use the
    checkpoint's clipping bounds; no truth-flavour label defines a bin edge.
    """
    codes = [[], []]
    dimensions, edges_record = [], {}
    for name in ff.enc.categorical:
        if name.endswith("__isnan"):
            continue  # Missing numerical values have their own bin below.
        levels = ff.enc.cat_levels[name]
        for j, rows in enumerate((cal, test)):
            lookup = {str(v): i for i, v in enumerate(levels)}
            codes[j].append(np.array([lookup[str(v)] for v in rows[name]]))
        dimensions.append(len(levels))
    names = ["prediction"] if score_only else ff.enc.numerical
    for name in names:
        a, b = np.asarray(cal[name], float), np.asarray(test[name], float)
        if not score_only:
            pos = ff.enc.numerical.index(name)
            a, b = (np.clip(x, ff.enc.lo[pos], ff.enc.hi[pos]) for x in (a, b))
        finite_nonzero = np.isfinite(a) & (a != 0)
        x, w = a[finite_nonzero], cal["weight"][finite_nonzero]
        order = np.argsort(x)
        x, w = x[order], w[order]
        cumulative = np.cumsum(w)
        cuts = np.unique(np.interp(np.arange(1, bins)/bins*cumulative[-1],
                                   cumulative, x)) if len(x) else np.array([])
        for j, values in enumerate((a, b)):
            index = np.searchsorted(cuts, values, side="right") + 2
            index[values == 0] = 0
            index[~np.isfinite(values)] = 1
            codes[j].append(index)
        dimensions.append(len(cuts)+3)
        edges_record[name] = cuts.tolist()
    return (np.ravel_multi_index(codes[0], dimensions),
            np.ravel_multi_index(codes[1], dimensions),
            int(np.prod(dimensions)), edges_record)


def _si_counts(rows, cells, size, mask=None):
    """Validation cell sums T,L,M and their independent tight/fail variances."""
    w, t, F = rows["weight"], rows["isTight"], rows["F"]
    mask = np.ones(len(w), bool) if mask is None else mask
    yes, no = mask & t, mask & ~t
    sums = [np.bincount(cells[m], weights=v[m], minlength=size)
            for m, v in ((yes, w), (no, w), (no, w*F),
                         (yes, w*w), (no, w*w), (no, (w*F)**2))]
    return np.stack(sums, axis=1)


def _si_estimates(rows, cells, counts, keep, category):
    """Fixed-bin delta errors include validation-ratio and test statistics.

    The three c/b bias terms add exactly. Pool and truth-specific ratios share
    validation rows, so their covariance is retained in the mixture term.
    Uncertainties condition on bin edges, support selection and the frozen net.
    """
    w, t, F, idx = (rows[k][keep] for k in ("weight", "isTight", "F", "cell"))
    size = len(counts["all"])
    truth, vt = w[t].sum(), np.square(w[t]).sum()
    L = np.bincount(idx[~t], weights=w[~t], minlength=size)
    vL = np.bincount(idx[~t], weights=w[~t]**2, minlength=size)
    M = np.bincount(idx[~t], weights=w[~t]*F[~t], minlength=size)
    vM = np.bincount(idx[~t], weights=(w[~t]*F[~t])**2, minlength=size)
    covML = np.bincount(idx[~t], weights=w[~t]**2*F[~t], minlength=size)
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b>0)

    def rates(tab):
        T, l, m, vT, vl, vm = tab.T
        ratio = div(T, l)
        return ratio, div(vT+ratio**2*vl, l**2)

    pool, vp = rates(counts["all"])
    T, l, m, vT, vl, vm = counts["all"].T
    scale = div(T, m)
    vs = div(vT+scale**2*vm, m**2)
    result = {"rows": int(keep.sum()), "truth": float(truth),
              "tight_neff": float(truth**2/vt) if vt else 0.,
              "net": _cc_ratio(M.sum(), truth, vM.sum(), vt),
              "pooled": _cc_ratio(np.sum(L*pool), truth,
                                   np.sum(vL*pool**2+L**2*vp), vt),
              "recalibrated": _cc_ratio(np.sum(M*scale), truth,
                                         np.sum(vM*scale**2+M**2*vs), vt)}
    # Paired change: the test numerator is the sum of per-row differences.
    result["net_minus_pooled"] = _cc_ratio(
        np.sum(M-L*pool), truth,
        np.sum(vM+pool**2*vL-2*pool*covML+L**2*vp), vt)
    if category != "all":
        oracle, vo = rates(counts[category])
        Tc, lc, mc, vTc, vlc, vmc = counts[category].T
        cov = div(vTc+pool*oracle*vlc, l*lc)
        result["oracle"] = _cc_ratio(np.sum(L*oracle), truth,
                                     np.sum(vL*oracle**2+L**2*vo), vt)
        result["pooled_minus_oracle"] = _cc_ratio(
            np.sum(L*(pool-oracle)), truth,
            np.sum(vL*(pool-oracle)**2+L**2*np.maximum(0, vp+vo-2*cov)), vt)
        result["oracle_minus_truth"] = dict(result["oracle"])
        result["oracle_minus_truth"]["value"] -= 1
        terms = [result[k]["value"] for k in
                 ("net_minus_pooled", "pooled_minus_oracle", "oracle_minus_truth")]
        assert np.isclose(sum(terms), result["net"]["value"]-1)
    return result


def build_sv3_information(args, out):
    """Same-input histogram diagnostic; no network is trained or modified.

    Original validation rows measure the conditional ratios and b/c posterior;
    original test rows evaluate them. Truth-specific tables are diagnostic
    oracles, never a candidate data estimator. Finite bins cannot establish an
    information-theoretic lower bound or rule out another learner.
    """
    import csv
    import hashlib
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(args.cc_threads)
    out.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.models)/f"nff_{args.source}_{args.arm}.pt"
    ff = FakeFactor(model_path, device="cpu")
    cols = D.load(Path(args.ntuples), ff.cfg, ff.feature_set,
                  extra=["flavor", "sv_n"])
    n = len(cols["weight"])
    meta = json.loads(model_path.with_suffix(".meta.json").read_text())
    if meta["n_rows"] != n:
        raise ValueError("Parquet row count differs from the original checkpoint")
    partition = np.concatenate(list(ff.splits.values()))
    if not np.array_equal(np.sort(partition), np.arange(n)):
        raise ValueError("Original model splits do not partition the parquet")
    del partition
    if not np.isfinite(cols["weight"]).all() or np.any(cols["weight"] < 0):
        raise ValueError("This probability/overlap diagnostic requires nonnegative QCD weights")
    fields = set(ff.enc.numerical) | {c for c in ff.enc.categorical if not c.endswith("__isnan")}
    fields |= {"weight", "isTight", "flavor", "sv_n"}
    samples = []
    for split in ("val", "test"):
        idx = ff.splits[split]
        rows = {k: cols[k][idx] for k in fields}
        rows["weight"] = rows["weight"].astype(float)
        rows["isTight"] = rows["isTight"].astype(bool)
        log.info("SV3 information: infer frozen %s on %s (%d rows)", args.arm, split, len(idx))
        rows["prediction"] = ff.fake_rate(rows)
        rows["F"], _ = clamped_fake_factor(rows["prediction"])
        samples.append(rows)
    del cols
    cal, test = samples
    grids = [int(x) for x in args.si_bins.split(",")]
    schemes, cell_archive = {}, {}
    for name, bins, score in [("score20", 20, True)]+[(f"inputs{b}", b, False) for b in grids]:
        ci, ti, size, edges = _si_cells(cal, test, ff, bins, score)
        counts = {label: _si_counts(cal, ci, size, None if label == "all" else cal["flavor"] == code)
                  for label, code in (("all", None), ("b", 0), ("c", 1))}
        valid = np.ones(size, bool)
        for tab in counts.values():
            neff = np.divide(tab[:, :2]**2, tab[:, 3:5], out=np.zeros((size, 2)), where=tab[:, 3:5]>0)
            valid &= (neff >= args.cc_min_neff).all(axis=1)
        schemes[name] = {"cells": ti, "counts": counts, "valid": valid,
                         "edges": edges, "size": size}
        for label, tab in counts.items():
            cell_archive[f"{name}_{label}"] = tab
        cell_archive[f"{name}_valid"] = valid
        log.info("%s: %d/%d supported cells", name, valid.sum(), size)
    common_names = ["score20"] + [f"inputs{b}" for b in args.si_common_bins.split(",")]
    if not set(common_names).issubset(schemes):
        raise ValueError("--si-common-bins must be a subset of --si-bins")
    common = np.logical_and.reduce([schemes[name]["valid"][schemes[name]["cells"]]
                                   for name in common_names])
    native = {}
    for region, region_mask in (("all", np.ones(len(test["weight"]), bool)),
                                ("noSV", test["sv_n"] == 0), ("hasSV", test["sv_n"] > 0)):
        native[region] = {}
        for cat, code in (("all", None), ("b", 0), ("c", 1)):
            mask = region_mask & (True if code is None else test["flavor"] == code)
            native[region][cat] = _cc_native(test["weight"][mask], test["isTight"][mask],
                                           test["prediction"][mask])
    records, info = [], []
    for name, scheme in schemes.items():
        cells, counts = scheme["cells"], scheme["counts"]
        test["cell"] = cells
        supports = [("own", scheme["valid"][cells])]
        if name in common_names:
            supports.append(("common", common))
        for support, support_mask in supports:
            for region, region_mask in (("all", np.ones(len(common), bool)),
                                        ("noSV", test["sv_n"] == 0), ("hasSV", test["sv_n"] > 0)):
                bc = support_mask & region_mask & np.isin(test["flavor"], [0, 1])
                nb = counts["b"][:, :2].sum(axis=1)
                nc = counts["c"][:, :2].sum(axis=1)
                posterior = np.divide(nc, nb+nc, out=np.zeros_like(nc), where=(nb+nc)>0)
                if len(np.unique(test["flavor"][bc])) == 2:
                    auc = roc_auc_score(test["flavor"][bc] == 1, posterior[cells[bc]],
                                        sample_weight=test["weight"][bc])
                    info.append({"scheme": name, "support": support, "region": region,
                                 "bc_auc": float(auc), "rows": int(bc.sum())})
                for cat, code in (("all", None), ("b", 0), ("c", 1)):
                    population = region_mask & (True if code is None else test["flavor"] == code)
                    keep = population & support_mask
                    if not (keep & test["isTight"]).any():
                        continue
                    result = _si_estimates(test, cells, counts, keep, cat)
                    result.update(scheme=name, support=support, region=region, category=cat)
                    for state, state_mask in (("loose", np.ones(len(common), bool)),
                                               ("tight", test["isTight"]), ("fail", ~test["isTight"])):
                        den = test["weight"][population & state_mask].sum()
                        result[state+"_coverage"] = float(test["weight"][keep & state_mask].sum()/den)
                    records.append(result)
        log.info("%s comparison complete", name)
    report = {"model": str(model_path), "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "parquet": str(Path(args.ntuples).resolve()), "parquet_rows": n,
              "features": ff.enc.to_json(), "calibration_rows": len(cal["weight"]),
              "test_rows": len(test["weight"]), "min_neff": args.cc_min_neff,
              "native": native, "comparisons": records, "bc_information": info,
              "common_schemes": common_names,
              "bin_edges": {name: s["edges"] for name, s in schemes.items()},
              "limits": ["Validation split also served original early stopping; test labels fit no table.",
                         "Source row ordering is assumed unchanged; bundles lack original row fingerprints.",
                         "All comparisons within a row use identical support, chosen only on validation statistics.",
                         "Common support intersects only common_schemes; finer low-coverage grids remain own-support sensitivity checks.",
                         "Errors include validation ratios and test sumw2, with pooled/oracle covariance.",
                         "Errors condition on edges/support and fixed net; no training/systematic uncertainty.",
                         "Net F uses deployed clamp; histogram and multiplicative correction are diagnostic ratios without a second clamp.",
                         "Finite-bin b/c overlap is not proof of irreducible information loss."]}
    stem = f"sv3_information_{args.cc_label}_{args.arm}"
    (out/f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(out/f"{stem}_cells.npz", **cell_archive)
    flattened = []
    for row in records:
        item = {}
        for key, value in row.items():
            if isinstance(value, dict):
                item[key], item[key+"_error"] = value["value"], value["error"]
            else:
                item[key] = value
        flattened.append(item)
    fields = list(dict.fromkeys(k for row in flattened for k in row))
    with (out/f"{stem}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(flattened)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    labels = common_names
    x = np.arange(len(labels))
    for ax, (region, cat) in zip(axes.flat, (("noSV", "b"), ("noSV", "c"))):
        selected = [next(r for r in records if (r["scheme"], r["support"], r["region"], r["category"])
                         == (name, "common", region, cat)) for name in labels]
        for offset, metric, title, color in ((-.24, "net", args.arm, "#333333"),
                (-.08, "pooled", "Pooled T/fail table", "#1769aa"),
                (.08, "recalibrated", "Net + pooled cell correction", "#e08020"),
                (.24, "oracle", "Truth-flavour table (diagnostic)", "#2b8c4c")):
            ax.errorbar(x+offset, [r[metric]["value"] for r in selected],
                        yerr=[r[metric]["error"] for r in selected], fmt="o", ms=4,
                        capsize=2, label=title, color=color)
        ax.axhline(1, color="black", ls="--", lw=.8)
        ax.set(xticks=x, xticklabels=labels, ylabel="Predicted / observed tight yield",
               title=f"{cat}, {region}: {100*selected[0]['tight_coverage']:.1f}% tight weight covered")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=9)
    fig.suptitle(f"{args.cc_label}: same-input estimates on QCD test muons without an SV", fontsize=16)
    fig.text(.5, .015, "Tables measured on validation; evaluated on test. Common support across the displayed schemes.\n"
             "Statistical errors include table and test yields. Finite bins cannot prove an information limit.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .95))
    for ext in ("png", "pdf"):
        fig.savefig(out/f"{stem}.{ext}", dpi=250)
    plt.close(fig)
    log.info("SV3 information diagnosis saved: %s", out/stem)


def _cf_supported(counts, minimum):
    valid = np.ones(len(counts["all"]), bool)
    for tab in counts.values():
        neff = np.divide(tab[:, :2]**2, tab[:, 3:5],
                         out=np.zeros_like(tab[:, :2]), where=tab[:, 3:5] > 0)
        valid &= (neff >= minimum).all(axis=1)
    return valid


def _cf_paired(rows, parent, child, base, fine, valid, keep, width):
    """Nested pooled tables on identical test rows, with base-table fallback.

    Propagate the shared validation events analytically: a parent ratio and
    its child ratio are correlated. Bin edges/support and the net are fixed.
    """
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
    rb, rf = div(base[:, 0], base[:, 1]), div(fine[:, 0], fine[:, 1])
    parents = np.arange(len(fine)) // width
    used = valid[child]
    factor = np.where(used, rf[child], rb[parent])
    w, t = rows["weight"], rows["isTight"]
    fail, tight = keep & ~t, keep & t
    den, vd = w[tight].sum(), np.square(w[tight]).sum()
    child_l = np.bincount(child[fail & used], weights=w[fail & used], minlength=len(fine))
    base_l = np.bincount(parent[fail & ~used], weights=w[fail & ~used], minlength=len(base))
    total_l = np.bincount(parent[fail], weights=w[fail], minlength=len(base))
    # Derivatives wrt each validation event's tight/fail weight.
    dt = div(base_l, base[:, 1])[parents] + div(child_l, fine[:, 1])
    dl = -div(base_l*rb, base[:, 1])[parents] - div(child_l*rf, fine[:, 1])
    dbt, dbl = div(total_l, base[:, 1])[parents], -div(total_l*rb, base[:, 1])[parents]
    cv = np.sum(dt**2*fine[:, 3] + dl**2*fine[:, 4])
    bv = np.sum(dbt**2*fine[:, 3] + dbl**2*fine[:, 4])
    dv = np.sum((dt-dbt)**2*fine[:, 3] + (dl-dbl)**2*fine[:, 4])
    pred, original = w[fail]*factor[fail], w[fail]*rb[parent[fail]]
    return {"base": _cc_ratio(original.sum(), den, np.square(original).sum()+bv, vd),
            "augmented": _cc_ratio(pred.sum(), den, np.square(pred).sum()+cv, vd),
            "shift": _cc_ratio((pred-original).sum(), den,
                               np.square(pred-original).sum()+dv, vd),
            "refined_tight_fraction": float(w[tight & used].sum()/den),
            "refined_fail_fraction": float(w[fail & used].sum()/w[fail].sum())}


def _cf_extra_cells(cal, test, names, bins):
    """Preserve small integer counts exactly; quantiles can merge 1 and >=2."""
    from types import SimpleNamespace
    codes, dims, edges = [[], []], [], {}
    for name in names:
        values = np.unique(cal[name][np.isfinite(cal[name])])
        if len(values) <= 32 and np.equal(values, np.floor(values)).all():
            for j, rows in enumerate((cal, test)):
                a = rows[name]
                code = np.searchsorted(values, a)
                known = np.isfinite(a) & (code < len(values))
                if len(values):
                    known &= values[np.minimum(code, len(values)-1)] == a
                codes[j].append(np.where(known, code+1, 0))
            dims.append(len(values)+1)
            edges[name] = {"kind": "exact_integer", "levels": values.tolist(), "missing_or_unseen": 0}
        else:
            enc = SimpleNamespace(categorical=[], numerical=[name], lo=[-np.inf], hi=[np.inf])
            ca, ta, width, cuts = _si_cells(cal, test, SimpleNamespace(enc=enc), bins)
            codes[0].append(ca)
            codes[1].append(ta)
            dims.append(width)
            edges[name] = {"kind": "weighted_quantile", "cuts": cuts[name]}
    return (np.ravel_multi_index(codes[0], dims), np.ravel_multi_index(codes[1], dims),
            int(np.prod(dims)), edges)


def build_conditional_features(args, out):
    """Step 1: extra observable information at fixed SV3 inputs, QCD SV=0.

    This is an exploratory validation-to-test ratio-table scan, not training
    a new network. Unsupported refinements fall back to the same parent table
    so every candidate uses the identical test population within a base grid.
    """
    import csv
    import hashlib
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(args.cc_threads)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"conditional_features_{args.cc_label}_{args.arm}"
    if args.cf_draw_only:
        report = json.loads((out/f"{stem}.json").read_text())
        args.cf_extra_bins = report["extra_bins"]
        _draw_conditional_features(report["comparisons"], args, out, stem)
        return
    candidates = [s.strip() for s in args.cf_features.split(",") if s.strip()]
    extras = sorted({s for group in candidates for s in group.split("+")})
    model_path = Path(args.models)/f"nff_{args.source}_{args.arm}.pt"
    ff = FakeFactor(model_path, device="cpu")
    cols = D.load(Path(args.ntuples), ff.cfg, ff.feature_set, extra=["flavor", "sv_n"]+extras)
    n = len(cols["weight"])
    if n != json.loads(model_path.with_suffix(".meta.json").read_text())["n_rows"]:
        raise ValueError("Parquet row count differs from checkpoint")
    if not np.array_equal(np.sort(np.concatenate(list(ff.splits.values()))), np.arange(n)):
        raise ValueError("Checkpoint splits do not partition this parquet")
    if not np.isfinite(cols["weight"]).all() or np.any(cols["weight"] < 0):
        raise ValueError("Conditional scan requires finite nonnegative QCD weights")
    fields = set(ff.enc.numerical) | {c for c in ff.enc.categorical if not c.endswith("__isnan")}
    fields |= {"weight", "isTight", "flavor", "sv_n"} | set(extras)
    samples = []
    for split in ("val", "test"):
        idx = ff.splits[split]
        idx = idx[cols["sv_n"][idx] == 0]
        rows = {k: cols[k][idx] for k in fields}
        rows["weight"] = rows["weight"].astype(float)
        rows["isTight"] = rows["isTight"].astype(bool)
        log.info("Conditional scan: frozen %s, %s SV=0 (%d rows)", args.arm, split, len(idx))
        rows["prediction"] = ff.fake_rate(rows)
        rows["F"], _ = clamped_fake_factor(rows["prediction"])
        samples.append(rows)
    del cols
    cal, test = samples
    records, edges, availability = [], {}, {}
    labels = (("all", None), ("b", 0), ("c", 1))
    for name in extras:
        a = cal[name]
        availability[name] = {"finite_rows": int(np.isfinite(a).sum()),
                              "unique_finite_values": int(len(np.unique(a[np.isfinite(a)])))}
    for bins in [int(x) for x in args.cf_base_bins.split(",")]:
        ci, ti, size, edge = _si_cells(cal, test, ff, bins)
        # Compact only integer cell IDs; all bin edges still come from validation.
        levels = np.unique(np.concatenate((ci, ti)))
        ci, ti, size = np.searchsorted(levels, ci), np.searchsorted(levels, ti), len(levels)
        base = {cat: _si_counts(cal, ci, size, None if code is None else cal["flavor"] == code)
                for cat, code in labels}
        support = _cf_supported(base, args.cc_min_neff)[ti]
        edges[f"base{bins}"] = edge
        for group in candidates:
            names = group.split("+")
            ca, ta, width, cuts = _cf_extra_cells(cal, test, names, args.cf_extra_bins)
            cc, tc = ci*width+ca, ti*width+ta
            fine = {cat: _si_counts(cal, cc, size*width,
                                   None if code is None else cal["flavor"] == code)
                    for cat, code in labels}
            valid = _cf_supported(fine, args.cc_min_neff)
            edges[group] = cuts
            bc = support & np.isin(test["flavor"], [0, 1])
            def posterior(counts):
                b, c = counts["b"][:, :2].sum(axis=1), counts["c"][:, :2].sum(axis=1)
                return np.divide(c, b+c, out=np.zeros_like(c), where=b+c > 0)
            bp, fp = posterior(base), posterior(fine)
            scores = np.where(valid[tc], fp[tc], bp[ti])
            auc_base = roc_auc_score(test["flavor"][bc] == 1, bp[ti[bc]], sample_weight=test["weight"][bc])
            auc_extra = roc_auc_score(test["flavor"][bc] == 1, scores[bc], sample_weight=test["weight"][bc])
            for cat, code in labels:
                population = np.ones(len(ti), bool) if code is None else test["flavor"] == code
                keep = support & population
                result = _cf_paired(test, ti, tc, base["all"], fine["all"], valid, keep, width)
                result.update(candidate=group, base_bins=bins, category=cat,
                              bc_auc_base=float(auc_base), bc_auc_augmented=float(auc_extra))
                for state, state_mask in (("tight", test["isTight"]), ("fail", ~test["isTight"])):
                    result[state+"_coverage"] = float(test["weight"][keep & state_mask].sum()/
                                                       test["weight"][population & state_mask].sum())
                test["cell"] = ti
                result["base_detail"] = _si_estimates(test, ti, base, keep, cat)
                if (keep & valid[tc] & test["isTight"]).any():
                    test["cell"] = tc
                    result["refined_only_detail"] = _si_estimates(test, tc, fine, keep & valid[tc], cat)
                records.append(result)
            c = records[-1]
            log.info("base%d + %-30s c %.4f -> %.4f (shift %+.4f +- %.4f); refinement T/L %.1f/%.1f%%",
                     bins, group, c["base"]["value"], c["augmented"]["value"],
                     c["shift"]["value"], c["shift"]["error"],
                     100*c["refined_tight_fraction"], 100*c["refined_fail_fraction"])
    stem = f"conditional_features_{args.cc_label}_{args.arm}"
    report = {"model": str(model_path.resolve()), "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "parquet": str(Path(args.ntuples).resolve()), "parquet_rows": n,
              "calibration_rows_noSV": len(cal["weight"]), "test_rows_noSV": len(test["weight"]),
              "min_neff": args.cc_min_neff, "extra_bins": args.cf_extra_bins,
              "discrete_binning": "Integer candidates with <=32 validation values retain exact levels.",
              "engineered_definitions": {k: {"columns": D.ENGINEERED_FEATURES[k][0],
                                             "definition": D.ENGINEERED_FEATURES[k][1]}
                                         for k in extras if k in D.ENGINEERED_FEATURES},
              "bin_edges": edges, "availability": availability, "comparisons": records,
              "limits": ["Exploratory scan, not an untouched final publication test or a trained model.",
                         "Original validation defines bins, support and ratios; no test labels fit tables.",
                         "Validation was also used for the original net's early stopping.",
                         "Row ordering is assumed unchanged; the original bundle lacks row fingerprints.",
                         "SV=0 only. Baseline support requires T/L Neff >= threshold for pooled, b and c.",
                         "All candidates share identical test rows within each base grid; unsupported refinements use the base pooled ratio.",
                         "Truth flavour defines diagnostic support/oracles only; no flavour-specific factor is deployed.",
                         "Errors include correlated validation ratios and test sumw2, conditional on bins/support.",
                         "Muon-row statistics do not account for possible multiple muons per event.",
                         "Marginal histogram AUC is not optimal b/c separability; finite tables cannot prove information insufficiency.",
                         "These QCD checks establish neither WP-proxy safety nor transfer to another process."]}
    (out/f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    flat = []
    for r in records:
        row = {k: v for k, v in r.items() if not isinstance(v, dict)}
        for name in ("base", "augmented", "shift"):
            row[name] = r[name]["value"]
            row[name+"_error"] = r[name]["error"]
        row["net"] = r["base_detail"]["net"]["value"]
        flat.append(row)
    with (out/f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    _draw_conditional_features(records, args, out, stem)


def _draw_conditional_features(records, args, out, stem):
    feature_label = {"sv3": "SV3", "sv3p": "SV3+pTrel"}.get(args.arm, args.arm)
    primary = args.cf_primary_bins
    if primary not in {r["base_bins"] for r in records}:
        raise ValueError("--cf-primary-bins must be included in --cf-base-bins")
    order = sorted([r for r in records if r["base_bins"] == primary and r["category"] == "c"],
                   key=lambda r: abs(r["augmented"]["value"]-1))
    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, .34*len(order)+1.8)), sharey=True)
    for ax, cat in zip(axes, ("b", "c")):
        subset = {r["candidate"]: r for r in records if r["base_bins"] == primary and r["category"] == cat}
        rows = [subset[r["candidate"]] for r in order]
        y = np.arange(len(rows))
        ax.errorbar([r["augmented"]["value"] for r in rows], y,
                    xerr=[r["augmented"]["error"] for r in rows], fmt="o", capsize=3, label="+ observable (fallback included)")
        ax.axvline(rows[0]["base"]["value"], color="#c44e52", ls="--", label=f"{feature_label}-input pooled table")
        ax.axvline(rows[0]["base_detail"]["net"]["value"], color="#777777", ls=":", label=f"Frozen {feature_label}")
        ax.axvline(1, color="black", lw=1)
        ax.set(xlabel="Predicted / observed tight yield", title=f"QCD SV=0: true {cat}")
        ax.set_yticks(y, [r["candidate"] for r in rows])
        ax.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=9)
    fig.suptitle(f"{args.cc_label}: extra information at fixed {feature_label} inputs (base {primary}, extra {args.cf_extra_bins} bins)")
    fig.text(.5, .015, "Same test muons for every candidate; validation T/L tables. Sparse refinements fall back to baseline.\n"
             "Exploratory QCD scan; correlated MC statistics only. Coverage and coarse-grid sensitivity are in CSV/JSON.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .96))
    for ext in ("png", "pdf"):
        fig.savefig(out/f"{stem}.{ext}", dpi=180)
    plt.close(fig)


def build_wp_mechanism(args, out):
    """Describe which tight-WP outcomes differ at matched SV3+p inputs.

    WP variables are diagnostic outcomes, never predictor inputs. Validation
    measures four mutually exclusive probabilities; independent test c loose
    rows define one common X distribution for pooled, b and c comparisons.
    This is a selection accounting identity, not a causal decomposition.
    """
    import csv
    import hashlib
    ffpath = Path(args.models)/f"nff_{args.source}_{args.arm}.pt"
    ff = FakeFactor(ffpath, device="cpu")
    cols = D.load(Path(args.ntuples), ff.cfg, ff.feature_set,
                  extra=["flavor", "sv_n", "mu_miniiso", "mu_sip3d"])
    n = len(cols["weight"])
    if n != json.loads(ffpath.with_suffix(".meta.json").read_text())["n_rows"]:
        raise ValueError("Parquet row count differs from reference")
    if not np.array_equal(np.sort(np.concatenate(list(ff.splits.values()))), np.arange(n)):
        raise ValueError("Reference splits do not partition the parquet")
    iso, ip = cols["mu_miniiso"] < .1, np.abs(cols["mu_sip3d"]) < 3
    mismatch = int(np.count_nonzero((iso & ip) != cols["isTight"].astype(bool)))
    if mismatch or not np.isfinite(cols["mu_miniiso"]).all() or not np.isfinite(cols["mu_sip3d"]).all():
        raise ValueError(f"Two-cut reconstruction is invalid: {mismatch} mismatches or nonfinite WP values")
    if np.any(cols["weight"] < 0) or not np.isfinite(cols["weight"]).all():
        raise ValueError("Mechanism probability accounting requires positive QCD weights")
    # 0 both pass; 1 iso fails only; 2 SIP fails only; 3 both fail.
    cols["outcome"] = (~iso).astype(int) + 2*(~ip).astype(int)
    fields = set(ff.enc.numerical) | {c for c in ff.enc.categorical if not c.endswith("__isnan")}
    fields |= {"weight", "isTight", "flavor", "outcome"}
    samples = []
    for split in ("val", "test"):
        idx = ff.splits[split]
        idx = idx[cols["sv_n"][idx] == 0]
        r = {k: cols[k][idx] for k in fields}
        r["weight"] = r["weight"].astype(float)
        r["isTight"] = r["isTight"].astype(bool)
        r["F"] = np.ones(len(idx))  # only T/fail counts are used for support
        samples.append(r)
    del cols, iso, ip
    cal, test = samples
    names = ["tight", "iso_fail_only", "sip_fail_only", "both_fail"]
    labels = (("all", None), ("b", 0), ("c", 1))
    comparisons, csvrows = [], []
    for bins in [int(s) for s in args.cf_base_bins.split(",")]:
        ci, ti, size, edges = _si_cells(cal, test, ff, bins)
        counts, sums, variances = {}, {}, {}
        for label, code in labels:
            mask = np.ones(len(ci), bool) if code is None else cal["flavor"] == code
            counts[label] = _si_counts(cal, ci, size, mask)
            sums[label] = np.bincount(ci[mask]*4+cal["outcome"][mask],
                                     weights=cal["weight"][mask], minlength=size*4).reshape(size, 4)
            variances[label] = np.bincount(ci[mask]*4+cal["outcome"][mask],
                                          weights=cal["weight"][mask]**2, minlength=size*4).reshape(size, 4)
        valid = _cf_supported(counts, args.cc_min_neff)
        keep = valid[ti] & (test["flavor"] == 1)
        w = test["weight"][keep]
        ref = np.bincount(ti[keep], weights=w, minlength=size)
        refvar = np.bincount(ti[keep], weights=w*w, minlength=size)
        total = ref.sum()
        if total <= 0:
            raise ValueError("No supported test-c population")
        alpha = ref/total
        probs, jac, cov = {}, {}, {}
        for label, _ in labels:
            den = sums[label].sum(axis=1)
            probs[label] = np.divide(sums[label], den[:, None], out=np.zeros_like(sums[label]), where=den[:, None] > 0)
            jac[label] = np.divide(np.eye(4)[None, :, :]-probs[label][:, :, None], den[:, None, None],
                                   out=np.zeros((size, 4, 4)), where=den[:, None, None] > 0)
            cov[label] = np.einsum("nij,nj,nkj->nik", jac[label], variances[label], jac[label])
        def matched(p, covariance):
            mean = alpha @ p
            centered = p-mean
            variance = np.einsum("n,nij->ij", alpha**2, covariance)
            variance += (centered.T*(refvar/total**2)) @ centered
            return {"values": mean.tolist(), "errors": np.sqrt(np.maximum(0, np.diag(variance))).tolist(),
                    "covariance": variance.tolist()}
        result = {"base_bins": bins, "edges": edges, "test_c_rows": int(keep.sum()),
                  "c_loose_coverage": float(total/test["weight"][test["flavor"] == 1].sum()),
                  "probabilities": {label: matched(probs[label], cov[label]) for label, _ in labels},
                  "differences": {}}
        for other in ("all", "b"):
            shared = variances["c"] if other == "all" else np.zeros_like(variances["c"])
            cross = np.einsum("nij,nj,nkj->nik", jac["c"], shared, jac[other])
            vc = cov["c"]+cov[other]-cross-np.swapaxes(cross, 1, 2)
            delta = matched(probs["c"]-probs[other], vc)
            assert np.isclose(sum(delta["values"]), 0, atol=1e-10)
            result["differences"][f"c_minus_{other}"] = delta
        for group, metrics in (("probabilities", result["probabilities"]), ("differences", result["differences"])):
            for label, metric in metrics.items():
                for j, outcome in enumerate(names):
                    csvrows.append(dict(base_bins=bins, group=group, category=label, outcome=outcome,
                                        value=metric["values"][j], error=metric["errors"][j],
                                        c_loose_coverage=result["c_loose_coverage"]))
        comparisons.append(result)
        log.info("WP accounting grid%d: c loose coverage %.2f%%; c-minus-pool [T, iso-only, SIP-only, both] = %s",
                 bins, 100*result["c_loose_coverage"], result["differences"]["c_minus_all"]["values"])
    out.mkdir(parents=True, exist_ok=True)
    stem = f"wp_mechanism_{args.cc_label}_{args.arm}"
    report = {"model": str(ffpath.resolve()), "sha256": hashlib.sha256(ffpath.read_bytes()).hexdigest(),
              "parquet": str(Path(args.ntuples).resolve()), "parquet_rows": n, "label_mismatches": mismatch,
              "outcomes": names, "comparisons": comparisons,
              "limits": ["WP variables are outcomes only, not candidate features or trained predictor inputs.",
                         "Validation probabilities matched to supported test-c loose X distribution; same weights for pooled/b/c.",
                         "Fixed validation-defined bins/support. Errors include validation weighted multinomial covariance and test reference weights.",
                         "Pooled/c covariance retained; muon-row MC errors omit within-event and model/systematic correlations.",
                         "Exclusive failure categories give an exact descriptive identity, not causal attribution.",
                         "Coarse matching leaves within-cell X differences. This measures FR probability gaps, not directly the model's FF closure excess."]}
    (out/f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out/f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csvrows[0])); writer.writeheader(); writer.writerows(csvrows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    x = np.arange(3)
    for ax, other, title in zip(axes, ("all", "b"), ("Pooled minus c tight-probability gap", "b minus c tight-probability gap")):
        for j, r in enumerate(comparisons):
            delta = r["differences"][f"c_minus_{other}"]
            ax.errorbar(x+(j-(len(comparisons)-1)/2)*.14, np.asarray(delta["values"])[1:]*100,
                        yerr=np.asarray(delta["errors"])[1:]*100, fmt="o", capsize=4, label=f"Base grid {r['base_bins']}")
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(x, ["Isolation fail only", "SIP fail only", "Both fail"])
        ax.set(title=title, ylabel="Contribution to FR gap [percentage points]")
        ax.grid(axis="y", alpha=.25); ax.legend()
    fig.suptitle(f"{args.cc_label} QCD SV=0: which tight-WP outcomes differ at matched {args.arm} inputs?")
    fig.text(.5, .02, "All three contributions sum to the tight-probability gap. Same test-c loose X distribution for every flavour.\n"
             "Diagnostic outcomes, never network inputs. Finite-bin, descriptive accounting; not a causal decomposition.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, .93))
    for ext in ("png", "pdf"): fig.savefig(out/f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def build_nano_relational_pilot(args, out):
    """Raw-Nano observable coverage, deliberately separate from FR closure."""
    import awkward as ak
    import uproot
    paths = [Path(p) for p in args.nano_pilot_metadata.split(",") if p]
    if not paths or args.nano_pilot_max_events <= 0:
        raise ValueError("Supply sample metadata JSONs and a positive event cap")
    mu = ["pt", "eta", "phi", "charge", "jetIdx", "mediumId", "dz", "tkRelIso",
          "sip3d", "miniPFRelIso_all", "genPartFlav", "isTracker", "isGlobal"]
    el = ["pt", "eta", "phi", "charge", "jetIdx"]
    je = ["eta", "phi", "hadronFlavour", "genJetIdx"]
    sv = ["eta", "phi", "mass", "dlenSig"]
    branches = ["run", "luminosityBlock", "event"]
    branches += [prefix+name for prefix, names in
                 (("Muon_", mu), ("Electron_", el), ("Jet_", je), ("SV_", sv)) for name in names]
    records, blocks = [], []
    def dr(eta, phi, eta0, phi0):
        dphi = np.arctan2(np.sin(phi-phi0), np.cos(phi-phi0))
        return np.sqrt((eta-eta0)**2+dphi**2)
    def array(value):
        return ak.to_numpy(ak.fill_none(value, np.nan))
    for ib, metadata in enumerate(paths):
        meta = json.loads(metadata.read_text())
        path = meta["path"][0]
        log.info("Nano pilot: %s, first file, at most %d events", meta["name"], args.nano_pilot_max_events)
        # The default asynchronous source stalled on local GlusterFS baskets;
        # MemmapSource was checked on the same file and reads them correctly.
        with uproot.open(path, handler=uproot.source.file.MemmapSource) as root:
            tr = root["Events"]
            stop = min(args.nano_pilot_max_events, tr.num_entries)
            a = tr.arrays(branches, entry_stop=stop)
            schema = {"all_pf_or_track_branches": [k for k in tr.keys()
                       if k.startswith(("PFCand_", "PFCands_", "Track_"))],
                      "sv_branches": [k for k in tr.keys() if k.startswith("SV_")]}
        loose = ((a.Muon_pt >= 10) & (abs(a.Muon_eta) <= 2.4) & a.Muon_mediumId
                 & (abs(a.Muon_dz) < .1) & (a.Muon_tkRelIso < .4)
                 & (abs(a.Muon_sip3d) < 5) & (a.Muon_miniPFRelIso_all < .6))
        one = ak.sum(loose, axis=1) == 1
        a, loose = a[one], loose[one]
        target = {s: ak.firsts(a["Muon_"+s][loose]) for s in mu}
        ti = ak.firsts(ak.local_index(a.Muon_pt)[loose])
        j = target["jetIdx"]
        valid = ((j >= 0) & (j < ak.num(a.Jet_eta))
                 & ~((target["genPartFlav"] == 1) | (target["genPartFlav"] == 15)))
        a, ti, j = a[valid], ti[valid], j[valid]
        target = {s: v[valid] for s, v in target.items()}
        jets = {s: ak.firsts(a["Jet_"+s][ak.singletons(j)]) for s in je}
        valid = jets["genJetIdx"] >= 0
        a, ti, j = a[valid], ti[valid], j[valid]
        target = {s: v[valid] for s, v in target.items()}
        jets = {s: v[valid] for s, v in jets.items()}
        drj = dr(a.SV_eta, a.SV_phi, jets["eta"], jets["phi"])
        drm = dr(a.SV_eta, a.SV_phi, target["eta"], target["phi"])
        jm, mm = drj < .4, drm < .4
        om = ((a.Muon_jetIdx == j) & (ak.local_index(a.Muon_pt) != ti)
              & (a.Muon_pt >= 3) & (abs(a.Muon_eta) < 2.4) & (a.Muon_isTracker | a.Muon_isGlobal))
        oe = (a.Electron_jetIdx == j) & (a.Electron_pt >= 3) & (abs(a.Electron_eta) < 2.5)
        odr = ak.concatenate([dr(a.Muon_eta, a.Muon_phi, target["eta"], target["phi"])[om],
                              dr(a.Electron_eta, a.Electron_phi, target["eta"], target["phi"])[oe]], axis=1)
        oq = ak.concatenate([a.Muon_charge[om], a.Electron_charge[oe]], axis=1)
        closest = ak.argmin(odr, axis=1, keepdims=True)
        row = {"file_index": np.full(len(a), ib), "run": array(a.run),
               "lumi": array(a.luminosityBlock), "evt": array(a.event),
               "mu_eta": array(target["eta"]), "mu_phi": array(target["phi"]),
               "mu_pt_nano": array(target["pt"]), "jet_hadron_flavor": array(jets["hadronFlavour"]),
               "isTight_diagnostic": array((target["miniPFRelIso_all"] < .1) & (abs(target["sip3d"]) < 3)),
               "sv_n_jet": array(ak.sum(jm, axis=1)), "sv_n_mu": array(ak.sum(mm, axis=1)),
               "sv_n_mu_outside_jet": array(ak.sum(mm & ~jm, axis=1)),
               "sv_masssum_jet": array(ak.sum(a.SV_mass[jm], axis=1)),
               "sv_massmax_jet": array(ak.max(a.SV_mass[jm], axis=1)),
               "sv_massmax_mu": array(ak.max(a.SV_mass[mm], axis=1)),
               "sv_min_dr_mu": array(ak.min(drm, axis=1)),
               "other_muons": array(ak.sum(om, axis=1)), "other_electrons": array(ak.sum(oe, axis=1)),
               "other_leptons": array(ak.num(odr)), "other_lepton_min_dr": array(ak.min(odr, axis=1)),
               "other_lepton_charge_product": array(target["charge"]*ak.firsts(oq[closest]))}
        assert np.all(row["sv_n_mu_outside_jet"] <= row["sv_n_mu"])
        assert np.all((row["other_leptons"] > 0) == np.isfinite(row["other_lepton_min_dr"]))
        assert np.all((row["sv_n_jet"] > 0) == np.isfinite(row["sv_massmax_jet"]))
        rec = {"sample": meta["name"], "metadata": str(metadata.resolve()), "path": path,
               "events_read": stop, "selected_rows": len(a), "schema": schema, "groups": {}}
        for name, code in (("b", 5), ("c", 4)):
            for region, regmask in (("all", np.ones(len(a), bool)), ("noSV", row["sv_n_jet"] == 0)):
                keep = (row["jet_hadron_flavor"] == code) & regmask
                counts = {"rows": int(keep.sum())}
                for label, field in (("mu_centered_sv", "sv_n_mu"), ("additional_sv", "sv_n_mu_outside_jet"),
                                     ("other_lepton", "other_leptons"), ("other_muon", "other_muons"),
                                     ("other_electron", "other_electrons")):
                    counts[label+"_rows"] = int(np.sum(keep & (row[field] > 0)))
                rec["groups"][name+"_"+region] = counts
        records.append(rec)
        blocks.append(row)
        log.info("Nano pilot %s: %s", meta["name"], rec["groups"])
    out.mkdir(parents=True, exist_ok=True)
    stem = f"nano_relational_pilot_{args.cc_label}"
    np.savez_compressed(out/f"{stem}_rows.npz", **{k: np.concatenate([r[k] for r in blocks]) for k in blocks[0]})
    report = {"purpose": "Raw-Nano feasibility/coverage pilot, not FR closure or stitched QCD estimate.",
              "files": records,
              "selection": ["First file per metadata JSON, capped events. Exactly one raw-Nano loose muon.",
                "pt>=10, abs eta<=2.4, mediumId, abs dz<0.1, tkRelIso<0.4, abs sip3d<5, miniiso<0.6 (Run 2).",
                "Muon_genPartFlav excludes 1 and 15; valid source jet with genJetIdx>=0. Not the full analyzer leptonType definition.",
                "No Rochester/JEC recalculation, event filters/veto map, electron veto, trigger stitching, away-jet selection or SFs.",
                "Other muons: same jetIdx, not target, pt>=3, abs eta<2.4, tracker or global. Other electrons: same jetIdx, pt>=3, abs eta<2.5.",
                "Other-object selection uses no isolation/SIP/truth labels. Counts are unweighted, separately by sample."],
              "definitions": ["SV associations use DeltaR<0.4 with original NanoAOD jet/muon directions.",
                "Closest extra lepton defines separation and charge product. Missing objects give NaN and a zero count.",
                "SV maxima use all vertices in the chosen cone; no vertex gives NaN, while the mass sum is zero."],
              "limits": ["Geometric association does not establish a common decay origin.",
                "Pilot rows are not joined to training data; no model fitted or evaluated with these relational features.",
                "Raw muon pt and tight label in the archive are bookkeeping/diagnostics, not an authorized joint input with conePt.",
                "Useful conditional fake-rate information and cross-process transport remain untested."]}
    (out/f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def build_probe_summary(args, out):
    """Read completed independent fits; compare fixed test populations."""
    import csv
    from glob import glob
    paths = sorted(glob(args.probe_reports))
    if not paths:
        raise ValueError("No completed independent-probe reports matched")
    reports = [json.loads(Path(p).read_text()) for p in paths]
    if any(r["status"] != "trained" for r in reports):
        raise ValueError("Summary requires completed fits")
    if len({r["reference_sha256"] for r in reports}) != 1:
        raise ValueError("Probes do not share the same reference network")
    for target in ("tight", "bc"):
        selected = [r for r in reports if r["target"] == target]
        for split in ("train", "val", "test"):
            if len({r["splits"][split]["index_sha256"] for r in selected}) > 1:
                raise ValueError(f"{target}/{split}: unequal row splits")
    neural_c = {}
    if args.probe_neural_cache:
        cache = np.load(args.probe_neural_cache)
        for name, size, mtime in json.loads(str(cache["signature"])):
            stat = Path(name).stat()
            if stat.st_size != size or stat.st_mtime_ns != mtime:
                raise ValueError(f"Stale neural prediction cache: {name}")
        tight_path = next(p for p, r in zip(paths, reports) if r["target"] == "tight")
        prediction_path = Path(tight_path.replace(".probe.json", ".predictions.npz"))
        with np.load(prediction_path) as pred:
            c = pred["test_flavor"] == 1
            if not np.array_equal(cache["test_index"], pred["test_index"][c]):
                raise ValueError("Cached neural c rows differ from the probe test rows")
            np.testing.assert_allclose(cache["weight"], pred["test_weight"][c])
            np.testing.assert_array_equal(cache["isTight"], pred["test_isTight"][c])
        for arm in ("sv3", "sv3p"):
            neural_c[arm] = {}
            for region, mask in (("all", np.ones(len(cache["weight"]), bool)),
                                 ("noSV", cache["sv_n"] == 0), ("hasSV", cache["sv_n"] > 0)):
                neural_c[arm][region] = _cc_native(cache["weight"][mask],
                    cache["isTight"][mask].astype(bool), cache[f"f_{arm}"][mask])
        cache.close()
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for path, r in zip(paths, reports):
        extra = "+".join(r["extra_encoding"]) or "none"
        for region, value in r["evaluation"]["test"]["regions"].items():
            for cat in (("all", "b", "c") if r["target"] == "tight" else ("bc",)):
                row = dict(report=path, target=r["target"], extra=extra,
                           depth=r["parameters"]["max_depth"], region=region, category=cat,
                           best_iteration=r["best_iteration"],
                           rounds_run=len(r["history"]["val"]["logloss"]),
                           reached_round_limit=len(r["history"]["val"]["logloss"]) >= r["rounds"],
                           val_logloss=r["evaluation"]["val"]["logloss"],
                           test_logloss=r["evaluation"]["test"]["logloss"],
                           test_auc=r["evaluation"]["test"]["auc"])
                if cat == "bc":
                    row.update(bc_auc=value["auc"], bc_logloss=value["logloss"])
                else:
                    for label in ("probe", "reference"):
                        m = value[cat][label]["matrix"]
                        row[label] = m["value"]
                        row[label+"_error"] = m["error"]
                    row.update(paired_shift=value[cat]["paired_closure_shift"]["value"],
                               paired_shift_error=value[cat]["paired_closure_shift"]["error"],
                               clipped_fail_rows=value[cat]["probe"]["clipped_fail_rows"])
                records.append(row)
    stem = args.probe_summary_stem
    columns = list(dict.fromkeys(k for row in records for k in row))
    with (out/f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    (out/f"{stem}.json").write_text(json.dumps({"reports": paths, "comparisons": records,
        "neural_c_cache": args.probe_neural_cache, "neural_c_controls": neural_c,
        "limits": ["Test rows shared within each target. Training and early stopping use original train/validation only.",
                   "reached_round_limit means the fit exhausted its round budget, not that early stopping converged.",
                   "Closure errors condition on trained models; muon-row MC statistics only.",
                   "b/c AUC uses a separate truth-label diagnostic model, not a fake-rate model.",
                   "Finite independent-learner comparisons cannot prove an information-theoretic limit."]},
        indent=2, allow_nan=False))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    selected = sorted([r for r in records if r["region"] == "noSV" and r["category"] == "c"],
                      key=lambda r: (r["extra"] != "none", r["depth"]))
    reference_arm = Path(reports[0]["reference"]).stem.split("_")[-1].upper()
    def input_label(row):
        extra = row["extra"].split("+")
        if row["extra"] == "none":
            name = f"{reference_arm} inputs"
        elif extra == ["mu_jetPtRelv2"]:
            name = f"{reference_arm} + pTrel"
        elif extra == ["eng_ptrel_over_conept"]:
            name = "Ratio control"
        elif "_composition_" in Path(row["report"]).name:
            name = f"Composition ({len(extra)})"
        elif "_geometry_" in Path(row["report"]).name:
            name = f"Geometry ({len(extra)})"
        elif "_structure_" in Path(row["report"]).name:
            name = f"Combined ({len(extra)})"
        else:
            name = f"{reference_arm}\n+ {len(extra)} inputs"
        return name+(" *" if row["reached_round_limit"] else "")+f"\ndepth {row['depth']}"
    labels = [input_label(r) for r in selected]
    x = np.arange(len(selected))
    for ax, cat in zip(axes[:2], ("b", "c")):
        rr = [next(r for r in records if r["report"] == s["report"] and r["region"] == "noSV"
                   and r["category"] == cat) for s in selected]
        ax.errorbar(x, [r["probe"] for r in rr], yerr=[r["probe_error"] for r in rr],
                    fmt="o", capsize=4, color="#1769aa", label="Independent BDT")
        reference, error = rr[0]["reference"], rr[0]["reference_error"]
        ax.axhline(reference, ls="--", color="#c44e52", label=f"Frozen {reference_arm} network")
        ax.axhspan(reference-error, reference+error, color="#c44e52", alpha=.12)
        ax.axhline(1, color="black", lw=1)
        ax.set(title=f"QCD SV=0: true {cat}", ylabel="Predicted / observed tight yield")
        ax.set_xticks(x, labels, fontsize=9 if len(selected) > 4 else 11)
        ax.grid(axis="y", alpha=.25)
    if neural_c:
        axes[1].axhline(neural_c["sv3p"]["noSV"]["matrix"]["value"], color="#8856a7",
                        ls=":", label="Existing SV3+p network")
        axes[1].legend(fontsize=9)
    rr = []
    for s in selected:
        match = [r for r in records if r["target"] == "bc" and r["region"] == "noSV"
                 and r["extra"] == s["extra"] and r["depth"] == s["depth"]]
        rr.append(match[0]["bc_auc"] if match else np.nan)
    has_bc = any(np.isfinite(rr))
    if has_bc:
        axes[2].plot(x, rr, "o", color="#228833")
        for xx, yy in zip(x, rr):
            if np.isfinite(yy):
                axes[2].annotate(f"{yy:.3f}", (xx, yy), xytext=(0, 8), textcoords="offset points", ha="center")
        axes[2].axhline(.5, color="black", ls=":")
        axes[2].set(title="QCD SV=0: separate b/c probe", ylabel="Weighted test b/c AUC", ylim=(.48, .85))
    else:
        axes[2].plot(x, [r["val_logloss"] for r in selected], "o", label="Validation")
        axes[2].plot(x, [r["test_logloss"] for r in selected], "s", label="Test")
        axes[2].set(title="All QCD: tight/fail prediction", ylabel="Weighted log loss (lower is better)")
        axes[2].legend(fontsize=9)
    axes[2].set_xticks(x, labels, fontsize=9 if len(selected) > 4 else 11)
    axes[2].grid(axis="y", alpha=.25)
    axes[0].legend(fontsize=9)
    fig.suptitle("Run 2 QCD: independent learner, fixed reference inputs and splits", fontsize=16)
    note = ("Tight/fail and b/c are separate training targets. " if has_bc else "Exploratory feature comparison. ")
    if any(r["reached_round_limit"] for r in selected):
        note += "* Reached round limit. "
    fig.text(.5, .015, note+"Early stopping uses validation log loss.\n"
             "Closure errors: fixed-model MC statistics only. All / has-SV metrics and paired shifts are in CSV/JSON.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .94))
    for ext in ("png", "pdf"):
        fig.savefig(out/f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def _nf_event_groups(rows):
    """Cluster muons by the same event identity used by the training splitter."""
    import pandas as pd
    keys = pd.DataFrame({k: rows[k] for k in ("sample", "era", "run", "lumi", "evt")})
    hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy()
    levels, groups = np.unique(hashed, return_inverse=True)
    return levels, groups


def _nf_yield(rows, F, mask):
    """Fixed-model ratio with event-cluster covariance of tight/fail muons."""
    w, t, g = rows["weight"][mask].astype(float), rows["isTight"][mask].astype(bool), rows["group"][mask]
    pred, truth = w*~t*F[mask], w*t
    _, local = np.unique(g, return_inverse=True)
    pe = np.bincount(local, weights=pred)
    te = np.bincount(local, weights=truth)
    T, M = float(truth.sum()), float(pred.sum())
    ratio = _cc_ratio(M, T, float(pe@pe), float(te@te), float(pe@te))
    return dict(rows=int(mask.sum()), events=len(pe), truth=T, prediction=M,
                ratio=ratio["value"], error=ratio["error"],
                tight_neff=T*T/float(te@te) if te@te > 0 else 0.,
                predicted_neff=M*M/float(pe@pe) if pe@pe > 0 else 0.)


def _nf_metrics(rows, f):
    F, _ = clamped_fake_factor(f)
    groups = {}
    for region, rmask in (("all", np.ones(len(f), bool)), ("noSV", rows["sv_n"] == 0),
                          ("hasSV", rows["sv_n"] > 0)):
        for code, category in [(None, "all")]+CANCEL_FLAV:
            mask = rmask & (True if code is None else rows["flavor"] == code)
            groups[f"{region}/{category}"] = _nf_yield(rows, F, mask)
    inclusive = groups["all/all"]
    components = [groups[f"all/{name}"] for _, name in CANCEL_FLAV]
    total = inclusive["truth"]
    partition = sum(x["truth"] for x in components)
    if not np.isclose(partition, total):
        raise ValueError("Flavour categories do not partition the sample")
    stable = [x for x in components if x["tight_neff"] >= 25 and x["ratio"] is not None]
    w, t = rows["weight"].astype(float), rows["isTight"].astype(bool)
    fail_abs = np.abs(w[~t]).sum()
    result = dict(groups=groups,
        flavour_absolute_bias=sum(abs(x["prediction"]-x["truth"]) for x in components)/total if total>0 else None,
        macro_absolute_bias=float(np.mean([abs(x["ratio"]-1) for x in stable])) if stable else None,
        worst_flavour_bias=max([abs(x["ratio"]-1) for x in stable], default=None),
        low_clamp_fail_abs_fraction=float(np.abs(w[(~t)&(f<.001)]).sum()/fail_abs),
        high_clamp_fail_abs_fraction=float(np.abs(w[(~t)&(f>.95)]).sum()/fail_abs))
    if np.all(w >= 0):
        safe = np.clip(f, 1e-12, 1-1e-12)
        result["logloss"] = float(np.average(-(t*np.log(safe)+(~t)*np.log1p(-safe)), weights=w))
    return result


def _nf_code(rows, spec):
    codes, dims = [], []
    for name, cuts in spec.items():
        if name == "era":
            lookup = {v:i for i,v in enumerate(cuts)}
            codes.append(np.array([lookup[str(v)] for v in rows[name]]))
            dims.append(len(cuts))
        else:
            a = rows[name]
            code = np.searchsorted(cuts, a, side="right")+1
            code[~np.isfinite(a)] = 0
            codes.append(code)
            dims.append(len(cuts)+2)
    return np.ravel_multi_index(codes, dims), int(np.prod(dims))


def _nf_calibration(cal, f, spec, min_neff):
    """QCD-validation-only pooled correction and MC flavour envelope.

    Envelope is a stress-test template, not a confidence interval. Flavour is
    used to measure its size in MC, never to choose the applied row factor.
    """
    cell, size = _nf_code(cal, spec)
    F, _ = clamped_fake_factor(f)
    cal = dict(cal, F=F)
    alltab = _si_counts(cal, cell, size)
    def ratios(tab):
        T,L,M,vT,vL,vM = np.asarray(tab,dtype=float).T
        neT = np.divide(T*T,vT,out=np.zeros_like(T),where=vT>0)
        neL = np.divide(L*L,vL,out=np.zeros_like(L),where=vL>0)
        good = (neT>=min_neff)&(neL>=min_neff)&(M>0)
        a = np.divide(T,M,out=np.ones_like(T),where=M>0)
        err = np.sqrt(np.divide(vT+a*a*vM,M*M,out=np.zeros_like(T),where=M>0))
        return a,err,good
    alpha, alphaerr, supported = ratios(alltab)
    alpha = np.where(supported,alpha,1.)
    delta = np.zeros(size)
    global_delta = 0.
    supported_flavours = np.zeros(size,int)
    flavour_tables = {}
    for code,name in CANCEL_FLAV:
        tab = _si_counts(cal,cell,size,cal["flavor"]==code)
        a,err,good = ratios(tab)
        # Point departure plus a one-row-statistical-error padding. This is
        # deliberately labelled as a diagnostic envelope, not 68% coverage.
        delta = np.maximum(delta,np.where(good,abs(a-alpha)+err,0.))
        supported_flavours += good
        ga,ge,gg = ratios(tab.sum(axis=0,keepdims=True))
        if gg[0]:
            global_delta = max(global_delta,abs(ga[0]-1)+ge[0])
        flavour_tables[name] = dict(ratio=a.tolist(),error=err.tolist(),supported=good.tolist())
    fallback = ~supported | (supported_flavours<2)
    delta[fallback] = np.maximum(delta[fallback],global_delta)
    return dict(spec=spec,alpha=alpha,delta=delta,supported=supported,fallback=fallback,
                alpha_error=alphaerr,cal_cell=cell,cal_F=F,cal_M=alltab[:,2],
                supported_flavours=supported_flavours,flavour_tables=flavour_tables)


def _nf_apply(cal, rows, f, table, mask):
    cell,_ = _nf_code(rows,table["spec"])
    F,_ = clamped_fake_factor(f)
    alpha,delta = table["alpha"][cell],table["delta"][cell]
    result = _nf_yield(rows,F*alpha,mask)
    if result["ratio"] is None:
        return result
    w,t = rows["weight"].astype(float),rows["isTight"].astype(bool)
    fail = mask & ~t
    scale = result["truth"]
    result["template_down"] = float(np.sum(w[fail]*F[fail]*np.maximum(0.,alpha[fail]-delta[fail]))/scale)
    result["template_up"] = float(np.sum(w[fail]*F[fail]*(alpha[fail]+delta[fail]))/scale)
    bounds = sorted((result["template_down"],result["template_up"]))
    result["truth_in_envelope"] = bounds[0]<=1<=bounds[1]
    absw = np.abs(w[fail]); denom = absw.sum()
    result["supported_fail_abs_fraction"] = float(absw[table["supported"][cell[fail]]].sum()/denom) if denom>0 else None
    result["envelope_fallback_fail_abs_fraction"] = float(absw[table["fallback"][cell[fail]]].sum()/denom) if denom>0 else None
    # Propagate calibration statistics through the shared cell correction.
    # Sum the influence over each calibration event, retaining covariance when
    # different muons from one event populate different correction cells.
    target_M = np.bincount(cell[fail],weights=w[fail]*F[fail],minlength=len(table["alpha"]))
    coeff = np.divide(target_M,table["cal_M"],out=np.zeros_like(target_M),where=table["supported"])
    cc = table["cal_cell"]
    influence = coeff[cc]*cal["weight"]*(cal["isTight"]-table["alpha"][cc]*(~cal["isTight"])*table["cal_F"])
    by_event = np.bincount(cal["group"],weights=influence)
    result["calibration_stat_error"] = float(np.sqrt(by_event@by_event)/scale)
    result["combined_stat_error"] = float(np.hypot(result["error"],result["calibration_stat_error"]))
    return result


def _nf_residual_map(cal, rows, fcal, ftest, model):
    """Describe no-SV b/c residuals on a fixed, jointly conditioned grid."""
    spec=dict(era=sorted(set(cal["era"])),mu_conept=[20.,35.,60.],mu_abseta=[1.2],
              jet_nconst=[15.,30.],mu_jetPtRelv2=[.5,1.5])
    ci,size=_nf_code(cal,spec);ti,_=_nf_code(rows,spec)
    ca=dict(cal,F=clamped_fake_factor(fcal)[0]);te=dict(rows,F=clamped_fake_factor(ftest)[0])
    tables={}
    for sample,r,cells in (("validation",ca,ci),("test",te,ti)):
        for code,name in ((0,"b"),(1,"c")):
            tables[(sample,name)]=_si_counts(r,cells,size,(r["flavor"]==code)&(r["sv_n"]==0)).astype(float)
    def result(tab):
        T,L,M,vT,vL,vM=tab.T
        ratio=np.divide(M,T,out=np.full_like(T,np.nan),where=T>0)
        err=np.sqrt(np.divide(vM+ratio*ratio*vT,T*T,out=np.full_like(T,np.nan),where=T>0))
        neT=np.divide(T*T,vT,out=np.zeros_like(T),where=vT>0)
        neL=np.divide(L*L,vL,out=np.zeros_like(L),where=vL>0)
        return ratio,err,(neT>=25)&(neL>=25)
    cr,ce,cs=result(tables[("validation","c")]);_,_,bs=result(tables[("validation","b")])
    supported=cs&bs
    excess_region=supported&(cr-2*ce>1.1)
    T,L,M,*_=tables[("test","c")].T
    total_T=float(T.sum());net=float((M-T).sum())
    summary=dict(model=model,spec=spec,c_test_truth=total_T,c_test_net_excess=net,
        common_support_tight_fraction=float(T[supported].sum()/total_T),
        validation_excess_region_definition="b/c T,L Neff>=25 and validation c closure minus 2 row-stat errors >1.10",
        validation_excess_region_test_tight_fraction=float(T[excess_region].sum()/total_T),
        validation_excess_region_test_excess_fraction=float((M-T)[excess_region].sum()/net) if net!=0 else None,
        limits="Finite jointly conditioned bins, row-stat support/flags; not proof of irreducible flavour dependence.")
    records=[]
    for i in np.flatnonzero((T+L)>0):
        item=dict(model=model,cell=int(i),common_support=bool(supported[i]),validation_excess_region=bool(excess_region[i]))
        for (sample,flavour),tab in tables.items():
            rr,ee,_=result(tab[i:i+1]);prefix=f"{sample}_{flavour}"
            item.update({prefix+"_truth":float(tab[i,0]),prefix+"_fail":float(tab[i,1]),prefix+"_prediction":float(tab[i,2]),
                         prefix+"_ratio":float(rr[0]) if np.isfinite(rr[0]) else None,
                         prefix+"_error":float(ee[0]) if np.isfinite(ee[0]) else None})
        records.append(item)
    return summary,records


def build_nano_frontier(cfg, args, out):
    """Finite NanoAOD candidate comparison, residual maps and QCD-only bands."""
    import copy,csv,glob,hashlib,torch
    import xgboost as xgb
    from .transfer import flat_fake_rate
    torch.set_num_threads(args.cc_threads)
    out.mkdir(parents=True,exist_ok=True)
    arms = [a for a in args.arms.split(",") if a]
    ref = FakeFactor(Path(args.models)/f"nff_{args.source}_{args.arm}.pt",device="cpu")
    candidates = {}
    for arm in arms:
        path = Path(args.models)/f"nff_{args.source}_{arm}.pt"
        ff = FakeFactor(path,device="cpu")
        if any(not np.array_equal(ff.splits[k],ref.splits[k]) for k in ref.splits):
            raise ValueError(f"{arm}: unequal splits")
        if float(ff.cfg["train"]["reg_lambda"])!=0 or ff.cfg.get("select")!=ref.cfg.get("select") or ff.cfg.get("label")!=ref.cfg.get("label"):
            raise ValueError(f"{arm}: inconsistent model population/label/regularization")
        candidates[arm] = dict(path=str(path),kind="neural",features=ff.enc.numerical,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    reports = sorted({p for pattern in args.nf_probe_reports.split(",") if pattern for p in glob.glob(pattern)})
    for path in reports:
        p=Path(path); r=json.loads(p.read_text())
        if r["status"]!="trained" or r["target"]!="tight":
            continue
        for k in ("val","test"):
            if r["splits"][k]["index_sha256"]!=hashlib.sha256(ref.splits[k].tobytes()).hexdigest():
                raise ValueError(f"{path}: unequal probe split")
        name=p.name.removesuffix(".probe.json").replace("engineered_qcd_sv3p_","eng_").replace("nano_qcd_sv3p_","new_").replace("_tight_d6","")
        booster=p.with_suffix("").with_suffix(".ubj")
        candidates[name]=dict(path=str(booster),kind="bdt",report=path,
            features=r["reference_encoding"]["numerical"]+list(r["extra_encoding"]),
            sha256=hashlib.sha256(booster.read_bytes()).hexdigest(),
            reached_round_limit=len(r["history"]["val"]["logloss"])>=r["rounds"])
    requested=sorted({f for c in candidates.values() for f in c["features"]}|
                     {"jet_deepjet_cvl","jet_deepjet_cvb","jet_nconst","mu_jetPtRelv2","sv_masssum"})
    forbidden={"mu_pt","mu_sip3d","mu_miniiso","mu_jetRelIso","mu_ip3d","mu_dxy","mu_pfiso04","mu_miniiso_neu","ev_met","ev_mt","flavor"}
    raw={f for name in requested for f in D.required_columns(name)}
    if forbidden & raw:
        raise ValueError(f"Excluded WP/proxy/process inputs: {forbidden & raw}")
    union=copy.deepcopy(ref.cfg)
    union["feature_sets"]["_nano_frontier"]={"numerical":requested,"categorical":["era"]}
    sources={"QCD":Path(args.ntuples)}
    for item in args.nf_targets.split(";"):
        if item:
            label,path=item.split("=",1); sources[label]=Path(path)
    all_results={}; selected=None; cal=None; cal_predictions=None; calibrations={}; profiles=[]; band_results=[]
    residual_maps=[]; residual_cells=[]
    model_info={"flat":dict(features=["mu_conept","mu_abseta"],kind="official_binned_map"),**candidates}
    tags={str(k):str(v) for k,v in cfg["compare"]["era_tag"].items()}
    map_paths={Path(cfg["compare"]["official_json"].format(tag=tags[str(e)])) for e in ref.enc.cat_levels["era"]}
    map_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(map_paths)}
    signature_base=dict(candidates=candidates,source=args.source,official_map_sha256=map_hashes,
                        reference=str(Path(args.models)/f"nff_{args.source}_{args.arm}.pt"))
    for source,path in sources.items():
        cols=D.load(path,union,"_nano_frontier",extra=["flavor","sv_n"])
        if source=="QCD":
            meta=json.loads((Path(args.models)/f"nff_{args.source}_{args.arm}.meta.json").read_text())
            if len(cols["weight"])!=meta["n_rows"]:
                raise ValueError("Reference row count changed")
            if not np.isfinite(cols["weight"]).all() or np.any(cols["weight"]<0):
                raise ValueError("QCD calibration requires nonnegative finite weights")
            subsets={"QCD_val":ref.splits["val"],"QCD_test":ref.splits["test"]}
        else:
            subsets={source:np.arange(len(cols["weight"]))}
        for label,index in subsets.items():
            rows={k:v[index] for k,v in cols.items()}
            levels,rows["group"]=_nf_event_groups(rows)
            if label=="QCD_val":
                cal_events=levels
            elif label=="QCD_test" and np.intersect1d(levels,cal_events).size:
                raise ValueError("QCD calibration and test share event identities")
            signature=json.dumps(dict(signature_base,parquet=str(path.resolve()),size=path.stat().st_size,
                mtime=path.stat().st_mtime_ns,index_sha256=hashlib.sha256(index.tobytes()).hexdigest()),sort_keys=True)
            cache=out/f"nano_frontier_{args.cc_label}_{label}_predictions.npz"
            predictions={}
            if cache.exists():
                with np.load(cache,allow_pickle=False) as z:
                    if str(z["signature"])==signature:
                        predictions={k.removeprefix("f_"):z[k] for k in z.files if k.startswith("f_")}
            if not predictions:
                predictions["flat"]=flat_fake_rate(rows,cfg,args.source_sample)
                for name,c in candidates.items():
                    log.info("Nano frontier %s: inference %s (%d rows)",label,name,len(index))
                    if c["kind"]=="neural":
                        predictions[name]=FakeFactor(c["path"],device=args.nf_device).fake_rate(rows)
                    else:
                        r=json.loads(Path(c["report"]).read_text())
                        enc=D.Encoding.from_json(r["reference_encoding"])
                        xn,xc=D.encode(rows,enc); blocks=[xn]
                        for j,size in enumerate(enc.cat_sizes):
                            blocks.append(np.eye(size,dtype=np.float32)[xc[:,j]])
                        for key,limits in r["extra_encoding"].items():
                            blocks.append(np.clip(D.column(rows,key),limits["lo"],limits["hi"]).astype(np.float32)[:,None])
                        X=np.column_stack(blocks).astype(np.float32)
                        booster=xgb.Booster();booster.load_model(c["path"])
                        booster.set_param({"device":"cpu","nthread":args.cc_threads})
                        predictions[name]=booster.predict(xgb.DMatrix(X,feature_names=r["features"],nthread=args.cc_threads)).astype(float)
                        del X,blocks,xn,xc,booster
                np.savez_compressed(cache,signature=np.array(signature),index=index,
                    **{f"f_{k}":v for k,v in predictions.items()})
            for name,f in predictions.items():
                if len(f)!=len(index) or not np.isfinite(f).all() or np.any((f<0)|(f>1)):
                    raise ValueError(f"Invalid predictions {label}/{name}")
            metrics={name:_nf_metrics(rows,f) for name,f in predictions.items()}
            all_results[label]=metrics
            if label=="QCD_val":
                # Explicit finite-scan criterion, fixed before looking at targets.
                # No high-clamp cap is hidden in selection: report overlap metrics.
                ranked=sorted(metrics,key=lambda a:(metrics[a]["flavour_absolute_bias"],len(model_info[a]["features"])))
                selected=ranked[0]
                log.info("QCD-validation selected %s by sum_g|M_g-T_g|/sum_g T_g; ranking %s",selected,ranked)
                cal=rows;cal_predictions=predictions
                (out/f"nano_frontier_{args.cc_label}_selection.json").write_text(json.dumps(dict(
                    selected=selected,ranking=ranked,criterion="QCD validation flavour_absolute_bias, then input count",
                    exploratory=True,metrics=metrics,candidates=model_info),indent=2,allow_nan=False))
                eras=sorted(set(rows["era"]))
                # Modest fixed grids make support loss visible and avoid a
                # high-dimensional histogram whose coverage vanishes.
                base=dict(era=eras,mu_conept=[20.,35.,60.],sv_n=[.5],jet_nconst=[15.,30.])
                tagged=dict(era=eras,mu_conept=[20.,35.,60.],sv_n=[.5],
                            jet_deepjet_cvl=[.2,.6],jet_deepjet_cvb=[.2,.6])
                for name in dict.fromkeys([args.arm,selected]):
                    for mode,spec in (("pooled",base),("tag_regions",tagged)):
                        calibrations[(name,mode)]=_nf_calibration(cal,predictions[name],spec,args.cc_min_neff)
                continue
            # Residual profiles are descriptive; edges are fixed, no test optimization.
            for name in dict.fromkeys(["flat",args.arm,selected]):
                F,_=clamped_fake_factor(predictions[name])
                if label=="QCD_test":
                    summary,cells=_nf_residual_map(cal,rows,cal_predictions[name],predictions[name],name)
                    residual_maps.append(summary);residual_cells.extend(cells)
                for variable,cuts in dict(mu_conept=[20.,35.,60.],jet_nconst=[10.,20.,30.,45.],
                     mu_jetPtRelv2=[.25,.5,1.,2.,4.],sv_n=[.5],jet_deepjet_cvl=[.2,.6],jet_deepjet_cvb=[.2,.6]).items():
                    cell,size=_nf_code(rows,{variable:cuts})
                    for code,cat in [(0,"b"),(1,"c")]:
                        for i in range(size):
                            mask=(rows["flavor"]==code)&(cell==i)
                            r=_nf_yield(rows,F,mask)
                            r.update(dataset=label,model=name,variable=variable,bin=i,cuts=cuts,category=cat)
                            profiles.append(r)
            for (name,mode),table in calibrations.items():
                for code,cat in [(None,"all")]+CANCEL_FLAV:
                    mask=np.ones(len(index),bool) if code is None else rows["flavor"]==code
                    r=_nf_apply(cal,rows,predictions[name],table,mask)
                    r.update(dataset=label,model=name,mode=mode,category=cat)
                    band_results.append(r)
            # Save each finished target before moving on to another parquet.
            result=dict(selected=selected,candidates=model_info,datasets=all_results,profiles=profiles,
                        corrections=band_results,residual_maps=residual_maps,residual_cells=residual_cells,
                        official_map_sha256=map_hashes,
                        criterion="QCD validation sum_g|M_g-T_g|/sum_g T_g",
                        limits=["Finite exploratory scan, not proof of a globally optimal NanoAOD feature set.",
                            "Original validation also selected training epochs; old test and target samples were explored previously.",
                            "Per-muon MC application, not full trilepton matrix-method event closure or collision-data validation.",
                            "Event-cluster evaluation and calibration errors condition on fixed model, bins and support.",
                            "Envelope uses QCD-validation flavour residuals plus one row-statistical error; not a confidence interval or complete systematic uncertainty.",
                            "Envelope fallback and unsupported flavour/cell coverage are explicitly reported; within-cell transfer is not guaranteed.",
                            "Observable tag-region correction is MC-derived; a data CR needs prompt subtraction and independent validation.",
                            "Official map uses external QCD measurement; its source statistics and overlap are not propagated.",
                            "No target tight labels are fitted into any correction or uncertainty template."])
            (out/f"nano_frontier_{args.cc_label}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        del cols
    tables={f"{name}/{mode}":{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in tab.items()
                if not k.startswith("cal_")} for (name,mode),tab in calibrations.items()}
    (out/f"nano_frontier_{args.cc_label}_correction_tables.json").write_text(json.dumps(tables,indent=2,allow_nan=False))
    flat=[]
    for dataset,models in all_results.items():
        for name,metrics in models.items():
            for group,vals in metrics["groups"].items():
                flat.append(dict(dataset=dataset,model=name,group=group,**vals,
                    flavour_absolute_bias=metrics["flavour_absolute_bias"],macro_absolute_bias=metrics["macro_absolute_bias"],
                    low_clamp_fail_abs_fraction=metrics["low_clamp_fail_abs_fraction"],high_clamp_fail_abs_fraction=metrics["high_clamp_fail_abs_fraction"]))
    with (out/f"nano_frontier_{args.cc_label}.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    names=sorted(all_results["QCD_val"],key=lambda a:all_results["QCD_val"][a]["flavour_absolute_bias"])
    datasets=list(all_results)
    fig,axes=plt.subplots(1,2,figsize=(15,max(5,.32*len(names)+1.8)))
    bias=np.array([[all_results[d][a]["flavour_absolute_bias"] for d in datasets] for a in names])
    im=axes[0].imshow(100*bias,aspect="auto",cmap="YlOrRd",vmin=0,vmax=max(20,float(np.nanpercentile(100*bias,85))))
    axes[0].set(xticks=range(len(datasets)),xticklabels=datasets,yticks=range(len(names)),yticklabels=names,title="Flavour absolute bias [% of total truth]")
    for i in range(len(names)):
        for j in range(len(datasets)):
            axes[0].text(j,i,f"{100*bias[i,j]:.1f}",ha="center",va="center",fontsize=9)
    fig.colorbar(im,ax=axes[0],shrink=.7)
    colors=plt.cm.tab10(np.linspace(0,1,len(datasets)))
    for j,(dataset,color) in enumerate(zip(datasets,colors)):
        values=[all_results[dataset][a]["groups"]["all/c"] for a in names]
        axes[1].errorbar([v["ratio"] for v in values],np.arange(len(names))+.1*(j-(len(datasets)-1)/2),
                         xerr=[v["error"] for v in values],fmt="o",ms=3,color=color,label=dataset)
    axes[1].axvline(1,color="black",ls="--");axes[1].set(yticks=range(len(names)),yticklabels=names,xlabel="Predicted / truth",title="True-c closure, fixed-model event statistics")
    axes[1].invert_yaxis();axes[1].legend(fontsize=8);axes[1].grid(axis="x",alpha=.2)
    fig.suptitle(f"{args.cc_label}: finite NanoAOD scan; QCD-validation selection = {selected}")
    fig.text(.5,.015,"Per-muon MC checks. Targets do not choose the winner; all samples remain exploratory. A smaller loss is not the selection criterion.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.95))
    for ext in ("png","pdf"):fig.savefig(out/f"nano_frontier_{args.cc_label}.{ext}",dpi=200)
    plt.close(fig)
    show=list(dict.fromkeys([args.arm,selected]))
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for row,cat in enumerate(("b","c")):
        for col,var in enumerate(("mu_conept","jet_nconst","mu_jetPtRelv2")):
            ax=axes[row,col]
            for name in show:
                points=[r for r in profiles if r["dataset"]=="QCD_test" and r["model"]==name and
                        r["category"]==cat and r["variable"]==var and r["bin"]>0 and r["ratio"] is not None]
                ax.errorbar([r["bin"] for r in points],[r["ratio"] for r in points],
                            yerr=[r["error"] for r in points],fmt="o-",capsize=2,label=name)
            cuts=points[0]["cuts"] if points else []
            labels=[f"<{cuts[0]:g}"]+[f"{a:g}-{b:g}" for a,b in zip(cuts[:-1],cuts[1:])]+[f">={cuts[-1]:g}"] if cuts else []
            ax.set(xticks=range(1,len(labels)+1),xticklabels=labels,title=f"{cat}: {var}",ylabel="Predicted / truth")
            ax.axhline(1,color="black",ls="--");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f"{args.cc_label} QCD test: location of residual flavour bias")
    fig.text(.5,.015,"One-dimensional profiles; joint no-SV conditioning and missing bins are retained in JSON. Event-cluster statistical errors.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.95))
    for ext in ("png","pdf"):fig.savefig(out/f"nano_residuals_{args.cc_label}.{ext}",dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,len(show),figsize=(7*len(show),5),squeeze=False)
    targets=[d for d in datasets if d!="QCD_val"]
    for ax,name in zip(axes[0],show):
        raw=[all_results[d][name]["groups"]["all/c"] for d in targets]
        ax.errorbar(np.arange(len(targets))-.2,[r["ratio"] for r in raw],yerr=[r["error"] for r in raw],fmt="ko",label="Raw model")
        for offset,mode,color in ((0.,"pooled","#1769aa"),(.2,"tag_regions","#bc5b24")):
            points=[next(r for r in band_results if r["dataset"]==d and r["model"]==name and r["mode"]==mode and r["category"]=="c") for d in targets]
            x=np.arange(len(targets))+offset
            ax.vlines(x,[min(r["template_down"],r["template_up"]) for r in points],
                      [max(r["template_down"],r["template_up"]) for r in points],color=color,alpha=.4,lw=8,label=mode+" MC envelope")
            ax.errorbar(x,[r["ratio"] for r in points],yerr=[r["combined_stat_error"] for r in points],fmt="o",color=color,capsize=3)
        ax.axhline(1,color="black",ls="--");ax.set(xticks=range(len(targets)),xticklabels=targets,title=name,ylabel="True-c predicted / truth")
        ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.suptitle(f"{args.cc_label}: QCD-validation correction and flavour-residual stress test")
    fig.text(.5,.015,"Broad lines: MC envelope, not a confidence interval or a complete systematic band. Targets never fit the factors.\nThin errors: fixed-model evaluation + calibration event statistics. Per-muon selection only.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.08,1,.94))
    for ext in ("png","pdf"):fig.savefig(out/f"nano_uncertainty_{args.cc_label}.{ext}",dpi=200)
    plt.close(fig)
    log.info("Nano frontier completed: %s",out)


def build_nano_data_cr(args,out):
    """Cross-fit observable corrections in prompt-subtracted Run-2 data.

    This tests within-measurement-region calibration, not transport to a signal
    region and not the true-c rate. No truth-flavour selection is performed.
    """
    import hashlib,torch
    torch.set_num_threads(args.cc_threads)
    out.mkdir(parents=True,exist_ok=True)
    path=Path(args.models)/f"nff_{args.source}_{args.arm}.pt"
    ff=FakeFactor(path,device=args.nf_device)
    data_cfg=load_yaml(args.nf_data_config)
    source=Path(args.ntuples)
    rows=D.load(source,data_cfg,args.arm if args.arm in data_cfg["feature_sets"] else "sv3",
                extra=ff.enc.numerical+["jet_deepjet_cvl","jet_deepjet_cvb","isData"])
    rows["isTight"]=rows["isTight"].astype(bool)
    rows["weight"]=rows["weight"].astype(float)
    event_hash,rows["group"]=_nf_event_groups(rows)
    folds=(event_hash[rows["group"]]%2).astype(int)
    signature=json.dumps(dict(path=str(source.resolve()),size=source.stat().st_size,mtime=source.stat().st_mtime_ns,
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),select=data_cfg.get("select")),sort_keys=True)
    cache=out/f"nano_data_cr_{args.cc_label}_{args.arm}_predictions.npz"
    f=None
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if str(z["signature"])==signature:f=z["prediction"]
    if f is None:
        f=ff.fake_rate(rows)
        np.savez_compressed(cache,signature=np.array(signature),prediction=f,fold=folds)
    F,_=clamped_fake_factor(f)
    eras=sorted(set(rows["era"]))
    specs=dict(era_only=dict(era=eras),kinematics=dict(era=eras,mu_conept=[20.,35.,60.],mu_abseta=[1.2]),
               tag_regions=dict(era=eras,mu_conept=[20.,35.,60.],jet_deepjet_cvl=[.2,.6],jet_deepjet_cvb=[.2,.6]))
    tag,tag_size=_nf_code(rows,dict(jet_deepjet_cvl=[.2,.6],jet_deepjet_cvb=[.2,.6]))
    results=[];counts=[]
    for fit_fold in (0,1):
        fit=folds==fit_fold;test=~fit
        for variation,factor in (("nominal",1.),("prompt_up",1.3),("prompt_down",.7)):
            shifted=dict(rows,weight=rows["weight"]*np.where(rows["isData"],1.,factor))
            ca={k:v[fit] for k,v in shifted.items()};te={k:v[test] for k,v in shifted.items()}
            ca["F"]=F[fit]
            for mode,spec in specs.items():
                ci,size=_nf_code(ca,spec)
                tab=_si_counts(ca,ci,size).astype(float)
                T,L,M,vT,vL,vM=tab.T
                neT=np.divide(T*T,vT,out=np.zeros_like(T),where=vT>0)
                neL=np.divide(L*L,vL,out=np.zeros_like(L),where=vL>0)
                valid=(T>0)&(L>0)&(M>0)&(neT>=args.cc_min_neff)&(neL>=args.cc_min_neff)
                alpha=np.divide(T,M,out=np.ones_like(T),where=valid)
                table=dict(spec=spec,alpha=alpha,delta=np.zeros(size),supported=valid,fallback=~valid,
                           cal_cell=ci,cal_F=F[fit],cal_M=M)
                for region in [None]+list(range(tag_size)):
                    mask=np.ones(test.sum(),bool) if region is None else tag[test]==region
                    raw=_nf_yield(te,F[test],mask)
                    corrected=_nf_apply(ca,te,f[test],table,mask)
                    results.append(dict(fit_fold=fit_fold,variation=variation,mode=mode,
                                        region="all" if region is None else str(region),raw=raw,corrected=corrected))
                if variation=="nominal":
                    counts.append(dict(fit_fold=fit_fold,mode=mode,spec=spec,alpha=alpha.tolist(),supported=valid.tolist(),
                                       truth=T.tolist(),fail=L.tolist(),prediction=M.tolist(),tight_neff=neT.tolist()))
    report=dict(model=str(path),model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parquet=str(source.resolve()),
        rows=len(f),data_rows=int(rows["isData"].sum()),prompt_mc_rows=int((~rows["isData"].astype(bool)).sum()),
        selection=data_cfg.get("select"),eras=eras,fold_rows=[int((folds==i).sum()) for i in (0,1)],
        results=results,tables=counts,
        limits=["Prompt-subtracted data; true flavour is unavailable and not used.",
            "Hash split by sample,era,run,lumi,event; both cross-fit directions reported.",
            "Corrections are fitted on one fold and evaluated on the other; frozen QCD model was never trained on this data.",
            "This is calibration within the same measurement selection, not signal-region transfer validation.",
            "Prompt normalization +/-30% is a diagnostic correlated variation, not a complete prompt-subtraction uncertainty model.",
            "Signed subtracted T/L must be positive and have Neff>=25; otherwise retain original factor and report support.",
            "Statistical errors cluster by event and propagate fitted correction statistics; model-training and other systematics omitted."])
    (out/f"nano_data_cr_{args.cc_label}_{args.arm}.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,fold in zip(axes,(0,1)):
        points=[r for r in results if r["fit_fold"]==fold and r["variation"]=="nominal" and r["region"]=="all"]
        names=[r["mode"] for r in points]
        ax.errorbar(np.arange(len(points))-.08,[r["raw"]["ratio"] for r in points],
                    yerr=[r["raw"]["error"] for r in points],fmt="ko",label="Frozen QCD SV3+pTrel")
        ax.errorbar(np.arange(len(points))+.08,[r["corrected"]["ratio"] for r in points],
                    yerr=[r["corrected"]["combined_stat_error"] for r in points],fmt="o",color="#1769aa",label="Other-fold data correction")
        ax.set(xticks=range(len(names)),xticklabels=names,title=f"Fit fold {fold} -> test fold {1-fold}",ylabel="Predicted / prompt-subtracted tight data")
        ax.axhline(1,color="black",ls="--");ax.grid(axis="y",alpha=.2);ax.legend(fontsize=9)
    fig.suptitle(f"{args.cc_label}: observable data-CR calibration feasibility")
    fig.text(.5,.015,"MeasReg only; no true-c claim or signal-region transfer claim. Errors include calibration statistics.\nTag-region details, support and correlated prompt +/-30% variations are in JSON.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.94))
    for ext in ("png","pdf"):fig.savefig(out/f"nano_data_cr_{args.cc_label}_{args.arm}.{ext}",dpi=200)
    plt.close(fig)
    log.info("Nano data CR completed: %d rows, %d data rows",len(f),report["data_rows"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="neuralff/config/nff.yaml")
    p.add_argument("--sample", required=False)
    p.add_argument("--tag", required=False, help="qcd | ttlj — model/plot stem")
    p.add_argument("--ntuples", default=None,
                   help="required by every mode except --scale, which "
                        "reads npz written by closure_root --dump and "
                        "never touches a parquet")
    p.add_argument("--models", default="neuralff/data/models")
    p.add_argument("--plots", default="neuralff/plots")
    p.add_argument("--out", required=True)
    p.add_argument("--sv3-information", action="store_true",
                   help="validation-to-test same-input pooled vs truth-flavour histogram diagnostic")
    p.add_argument("--conditional-features", action="store_true",
                   help="QCD SV=0: paired extra-feature ratio tables with baseline fallback")
    p.add_argument("--probe-summary", action="store_true", help="summarize completed independent BDT probes")
    p.add_argument("--nano-frontier", action="store_true", help="NanoAOD candidate ranking, residual profiles and validation-derived MC envelope")
    p.add_argument("--nf-probe-reports", default="", help="comma-separated completed tight-probe report globs")
    p.add_argument("--nf-targets", default="", help="semicolon-separated label=parquet transfer samples")
    p.add_argument("--nf-device", default="cpu", choices=("cpu","cuda"), help="neural inference device for the finite feature scan")
    p.add_argument("--nano-data-cr", action="store_true", help="event-cross-fit observable calibration on prompt-subtracted data")
    p.add_argument("--nf-data-config", default="neuralff/config/nff_data.yaml")
    p.add_argument("--nano-relational-pilot", action="store_true", help="raw-Nano SV/extra-lepton observable coverage, not closure")
    p.add_argument("--nano-pilot-metadata", default="", help="comma-separated sample JSONs; inspect first file from each")
    p.add_argument("--nano-pilot-max-events", type=int, default=100000)
    p.add_argument("--wp-mechanism", action="store_true", help="matched-input four-outcome tight-WP diagnostic in QCD SV=0")
    p.add_argument("--probe-reports", default="neuralff/data/models/probe_qcd_*.probe.json")
    p.add_argument("--probe-summary-stem", default="independent_probes_Run2",
                   help="output basename; choose a new name for a new reference/feature study")
    p.add_argument("--probe-neural-cache", default=None,
                   help="optional existing QCD c predictions; verify provenance and compare SV3+p too")
    p.add_argument("--cf-base-bins", default="3,5")
    p.add_argument("--cf-draw-only", action="store_true", help="redraw a saved conditional-feature report without inference")
    p.add_argument("--cf-primary-bins", type=int, default=3,
                   help="base grid shown in the plot; finer grids can lose most refinement support")
    p.add_argument("--cf-extra-bins", type=int, default=5)
    p.add_argument("--cf-features", default="mu_jetPtRelv2,jet_ptrel,mu_jetNDauCharged,jet_dr_mu,jet_abseta,"
                   "jet_nmuons,jet_nelectrons,mu_segmentComp,mu_nStations,mu_nTrkLayers,"
                   "jet_deepjet_b,jet_deepjet_cvl,jet_deepjet_cvb,jet_qgl",
                   help="comma-separated candidates; '+' combines coordinates; avoid direct tight-WP inputs")
    p.add_argument("--si-bins", default="3,5,8",
                   help="weighted quantile bins per numerical input; zero/missing stay separate")
    p.add_argument("--si-common-bins", default="3,5",
                   help="grids to intersect for the main comparison; sparse finer grids stay in the report")
    p.add_argument("--c-calibration", action="store_true",
                   help="held-out true-c calibration on QCD and matched DY 3Mu transport")
    p.add_argument("--cc-label", default="Run2")
    _sko = os.environ.get("SKNANO_OUTPUT", "/gv0/Users/snuintern2/SKNanoOutput")
    p.add_argument("--cc-closnff", default=f"{_sko}/closnff/OpenJet,{_sko}/closnff/OpenJet_Skip2Mu")
    p.add_argument("--cc-closure-ref", default=None,
                   help="existing DY trilepton npz: verify the full single-c event closure")
    p.add_argument("--cc-min-neff", type=float, default=25.)
    p.add_argument("--cc-threads", type=int, default=4)
    p.add_argument("--cc-draw-only", action="store_true",
                   help="reuse rows_<label>.npz without rereading trees or running inference")
    p.add_argument("--transfer", action="store_true",
                   help="build the QCD->TTLJ transfer figures instead")
    p.add_argument("--transfer-json", default="neuralff/plots/transfer/transfer.json")
    p.add_argument("--source", default="qcd")
    p.add_argument("--source-sample", default="QCD_MuEnriched")
    p.add_argument("--source-ntuples",
                   default="fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet",
                   help="the sample the fake rate was measured on — needed by "
                        "the diagnostic figures, which compare the two")
    p.add_argument("--arm", default="paper5")
    p.add_argument("--features", action="store_true",
                   help="build the jet-local feature-set comparison figures")
    p.add_argument("--fr-scan", action="store_true",
                   help="fake rate against every input, QCD vs ttbar, one page "
                        "per era plus the two run totals")
    p.add_argument("--run2-qcd",
                   default="fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet")
    p.add_argument("--run2-ttlj",
                   default="fakeflavor/data/ntuples_nff/TTLJ.parquet")
    p.add_argument("--run3-qcd",
                   default="fakeflavor/data/ntuples_nff3/QCD_MuEnriched.parquet")
    p.add_argument("--run3-ttlj",
                   default="fakeflavor/data/ntuples_nff3/TTLJ.parquet")
    p.add_argument("--fr-scan-select", default="",
                   help="--fr-scan only: restrict the scan to a subpopulation, "
                        "as comma-separated '<col> <op> <val>' triples, e.g. "
                        "'flavor == 1,sv_n == 0'. Edges, the inclusive f and "
                        "the cell matching are all refitted on the selection.")
    p.add_argument("--fr-scan-label", default="",
                   help="--fr-scan only: REDEFINE tight as the AND of these "
                        "'<col> <op> <val>' triples on the loose rows as "
                        "written, e.g. 'mu_sip3d < 3' (the SIP3D half of the "
                        "analysis tight) or 'mu_miniiso < 0.1' (the isolation "
                        "half). The loose WP cannot move offline. Default: the "
                        "tree's isTight.")
    p.add_argument("--fr-scan-zoom", default="",
                   help="--fr-scan only: also write F_selection_plane_zoom.png "
                        "over x0,x1,y0,y1 (information in %%), every point in "
                        "the window labelled and the rest listed as off scale")
    p.add_argument("--fr-scan-extra", default="",
                   help="--fr-scan only: comma list of extra candidate columns "
                        "beyond the flavour BDT's 32 + ev_njet40 + ev_ht.")
    p.add_argument("--fr-scan-target-label", default=r"t\bar{t}",
                   help="--fr-scan only: LaTeX name of the transfer target for "
                        "the selection plane's x axis. The target itself is "
                        "--run{2,3}-ttlj; this only keeps the label honest when "
                        "that is pointed at something other than TTLJ.")
    p.add_argument("--fr-scan-min-pop", type=float, default=0.0,
                   help="--fr-scan only: drop bins holding less than this "
                        "fraction of the TARGET population before taking the "
                        "transfer spread. 0 (default) reproduces every "
                        "published ttbar number; use ~0.01 for a thin target "
                        "such as DY, where empty bins otherwise read as a "
                        "transfer failure. See fr_spread's docstring.")
    p.add_argument("--fr-scan-poor-line", type=float, default=1.25,
                   help="--fr-scan only: x of the 'transfers poorly' marker. "
                        "It is calibrated on a TTLJ target; pass 0 to omit it "
                        "for a target whose statistics inflate every spread.")
    p.add_argument("--fr-scan-replot", action="store_true",
                   help="--fr-scan only: redraw the selection plane from an "
                        "existing fr_scan.npz instead of re-reading the parquets")
    p.add_argument("--arms", default=",".join(SV_ARMS + SV_ARMS_J),
                   help="--features only: which arms to compare")
    p.add_argument("--transfer-dir", default="neuralff/plots/transfer",
                   help="--features only: holds <arm>/transfer.json per arm")
    p.add_argument("--rename", default="",
                   help="--features only: relabel arms for presentation, e.g. "
                        "'sv3=A,sv6=B'. Display only — checkpoints and "
                        "transfer.json are still read under the real names.")
    p.add_argument("--refs", default="flat,paper5",
                   help="--features only: which reference rows the arm table "
                        "and the closure bars carry. 'flat' alone drops the "
                        "paper5 comparison from a narrowed chart.")
    p.add_argument("--fig-stem", default="",
                   help="--features only: suffix for F_arm_table / "
                        "F_closure_bars_muon, so a narrowed version lands "
                        "beside the full one instead of overwriting it. Also "
                        "switches the bar chart to a fitted y range.")
    p.add_argument("--figs", default=None,
                   help="--features only: comma list of figures to build "
                        f"({', '.join(FEATURE_FIGS)}). Default is all of them; "
                        "narrow it to rebuild one chart without disturbing the "
                        "rest of the set.")
    p.add_argument("--cancellation", action="store_true",
                   help="build F_cancellation.png: per-flavour error and how it "
                        "does or does not sum, for two runs side by side")
    p.add_argument("--cancel-runs",
                   default="Run 2  (sv3),qcd,sv3,"
                           "fakeflavor/data/ntuples_nff/TTLJ.parquet;"
                           "Run 3  (sv3m),qcd3,sv3m,"
                           "fakeflavor/data/ntuples_nff3/TTLJ.parquet",
                   help="--cancellation only: 'title,source,arm,ntuples' per "
                        "run, runs separated by ';'")
    p.add_argument("--cancel-title", default="",
                   help="--cancellation only: replace the headline. The default "
                        "describes the sv3/sv3m pair and is wrong for arms "
                        "where the cancellation is broken rather than present")
    p.add_argument("--cancel-subtitle", default="",
                   help="--cancellation only: replace the explanatory line. "
                        "`{gains}` is filled in with the measured "
                        "map/arm ratios")
    p.add_argument("--cancel-name", default="F_cancellation.png",
                   help="--cancellation only: output filename, so a second arm "
                        "pair does not overwrite the first")
    p.add_argument("--bar-note", default="",
                   help="--features only: extra clause appended to BOTH closure "
                        "bar subtitles. The Run 3 charts need it: their red bar "
                        "is our own map, not the published one, because the "
                        "official Run 3 map is built on corrupted jet "
                        "multiplicities (RESULTS.md 4g). A chart that does not "
                        "say so is the easiest possible thing to misread next "
                        "to its Run 2 twin.")
    p.add_argument("--flavour-split", action="store_true",
                   help="per-flavour closure split from npz written by "
                        "`closure_root --dump --by-flavour`: predicted/truth "
                        "per category with its population share, and the "
                        "signed contribution to the inclusive error. The "
                        "figure the c-arm study is judged on -- the inclusive "
                        "bar chart is 94%% b in ttbar and cannot show c.")
    p.add_argument("--flavsplit-panels", default="",
                   help="--flavour-split only: 'title=path.npz' per panel, "
                        "panels separated by ';'")
    p.add_argument("--flavsplit-ests", default="",
                   help="--flavour-split only: comma list of estimators; "
                        "default is every one the npz carries. Six estimators "
                        "x six categories is 36 labelled bars, so narrow it.")
    p.add_argument("--flavsplit-title", default="")
    p.add_argument("--flavsplit-subtitle", default="")
    p.add_argument("--flavsplit-name", default="F_flavour_split.png")
    p.add_argument("--fr-flavor", action="store_true",
                   help="build F_fr_flavor.png: the true fake rate per "
                        "source-jet flavour against the flavour-blind map, and "
                        "the per-flavour bias that leaves behind. This is where "
                        "F_cancellation's c over-prediction comes from.")
    p.add_argument("--fr-flavor-runs",
                   default="Run 2  (QCD_MuEnriched),"
                           "2016preVFP+2016postVFP+2017+2018,"
                           "fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet;"
                           "Run 3  (QCD_MuEnriched),"
                           "2022+2022EE+2023+2023BPix,"
                           "fakeflavor/data/ntuples_nff3/QCD_MuEnriched.parquet",
                   help="--fr-flavor only: 'title,era+era+...,ntuples' per run, "
                        "runs separated by ';'")
    p.add_argument("--fr-flavor-title", default="")
    p.add_argument("--fr-flavor-subtitle", default="",
                   help="--fr-flavor only: replace the explanatory line. "
                        "`{bshare}`, `{ctot}` and `{btot}` are filled in from "
                        "the FIRST run, so a caption cannot state a number the "
                        "panels below it contradict.")
    p.add_argument("--fr-flavor-name", default="F_fr_flavor.png")
    p.add_argument("--scale", action="store_true",
                   help="Exp/Obs against the ttbar theory variation, one line "
                        "per estimator, from plots/scale/<label>_<var>.npz "
                        "(RESULTS.md 4l). Reads only the stored totals, the "
                        "same two keys closure_root --era-table reads.")
    p.add_argument("--scale-dir", default="neuralff/plots/pdf")
    p.add_argument("--scale-labels", default="Run2,Run3",
                   help="--scale only: comma list of npz stems to draw, one "
                        "figure each")
    p.add_argument("--scale-vars", default=",".join(SCALE_ORDER),
                   help="--scale only: which variations appear, in "
                        "SCALE_ORDER's order regardless of how they are listed")
    p.add_argument("--scale-ests", default="",
                   help="--scale only: estimators to draw; default is every "
                        "one present in all of the npz")
    p.add_argument("--scale-note", default="",
                   help="--scale only: clause appended to the caption")
    p.add_argument("--tune", action="store_true",
                   help="Exp/Obs against the ttbar MODELLING variation "
                        "(CP5 up/down, CR1/CR2, hdamp, mtop), from "
                        "plots/pdf/tune/<var>/<label>.npz (RESULTS.md 4u). "
                        "Same reader as --scale; the difference is that these "
                        "are separate retuned samples, so the chart carries the "
                        "nominal +-1 sigma as a band and the log prints the "
                        "shift error.")
    p.add_argument("--tune-dir", default="neuralff/plots/pdf/tune")
    p.add_argument("--tune-labels", default="Run2",
                   help="--tune only: comma list of npz stems to draw, one "
                        "figure each. Per-era is decorative here -- a single "
                        "era's closure error is ~3%%.")
    p.add_argument("--tune-vars", default=",".join(TUNE_ORDER),
                   help="--tune only: which variations appear, in TUNE_ORDER's "
                        "order regardless of how they are listed")
    p.add_argument("--tune-ests", default="flat,sv3",
                   help="--tune only: estimators to draw")
    p.add_argument("--tune-note", default="",
                   help="--tune only: clause appended to the caption")
    p.add_argument("--scale-mechanism", action="store_true",
                   help="write mechanism.json: the TRUE tight fraction and the "
                        "muon-local means under each variation, which is what "
                        "decides whether a variation cancels out of Exp/Obs "
                        "(RESULTS 4l). Needs --ntuples.")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    out = Path(args.out)
    models, plots = Path(args.models), Path(args.plots)

    if args.nano_data_cr:
        if args.ntuples is None:
            raise SystemExit("--nano-data-cr requires prompt-subtracted --ntuples")
        build_nano_data_cr(args,out)
        return

    if args.nano_frontier:
        if args.ntuples is None:
            raise SystemExit("--nano-frontier requires the original QCD --ntuples")
        build_nano_frontier(cfg,args,out)
        return

    if args.nano_relational_pilot:
        build_nano_relational_pilot(args, out)
        return

    if args.wp_mechanism:
        if args.ntuples is None:
            raise SystemExit("--wp-mechanism requires the original QCD --ntuples")
        build_wp_mechanism(args, out)
        return

    if args.probe_summary:
        build_probe_summary(args, out)
        return

    if args.conditional_features:
        if args.ntuples is None and not args.cf_draw_only:
            raise SystemExit("--conditional-features requires the original QCD --ntuples")
        build_conditional_features(args, out)
        return

    if args.sv3_information:
        if args.ntuples is None:
            raise SystemExit("--sv3-information requires the original QCD --ntuples")
        build_sv3_information(args, out)
        return

    if args.c_calibration:
        if not args.cc_draw_only and args.ntuples is None:
            raise SystemExit("--c-calibration needs --ntuples pointing at the original QCD parquet")
        build_c_calibration(cfg, args, out)
        return

    if args.scale_mechanism:
        if args.ntuples is None:
            raise SystemExit("--scale-mechanism needs --ntuples")
        build_scale_mechanism(cfg, args, out)
        return

    if args.scale:
        build_scale(args, out)
        return

    if args.tune:
        build_tune(args, out)
        return

    if args.fr_flavor:
        build_fr_flavor(cfg, args, out)
        return

    if args.flavour_split:
        build_flavour_split(args, out)
        return

    # --fr-scan names its own parquets through --run2-qcd / --run2-ttlj / the
    # Run 3 pair and never reads args.ntuples, so it belongs on this side of the
    # check with --scale rather than demanding a path it ignores.
    if args.fr_scan:
        build_fr_scan(args, out)
        return
    # Every other mode used to get this from `required=True`; keep that exact
    # contract now that --scale has made the flag optional.
    if args.ntuples is None:
        raise SystemExit("--ntuples is required for every mode except --scale")

    if args.transfer:
        build_transfer(cfg, args, out)
        return

    if args.features:
        build_features(cfg, args, out)
        return

    if args.cancellation:
        build_cancellation(cfg, args, out)
        return

    fig_arms(models, plots, args.sample, args.tag, out)
    fig_training_table(models, args.tag, out)
    for arm in ARMS:
        fig_history(models, args.tag, arm, out)

    for arm in ARMS:
        ff = FakeFactor(models / f"nff_{args.tag}_{arm}.pt")
        cols = D.load(Path(args.ntuples), cfg, ff.feature_set)
        idx = ff.splits["test"]
        fig_roc_scores(ff, cols, idx, arm, out)
        fig_calibration(ff, cols, idx, arm, out)
        fig_importance(ff, cols, idx, arm, out)
        if arm == "paper5":
            fig_feature_table(ff, out)
            fig_inputs(ff, cols, idx, out)
        del cols


if __name__ == "__main__":
    main()
