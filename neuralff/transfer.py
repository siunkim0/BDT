"""QCD -> TTLJ closure test: neural fake rate against the original binned map.

The main comparison (`compare.py`) asks whether the network reproduces the map on
the sample the map was measured on. That is a consistency check. This asks the
question that decides whether any of it is useful:

    measure the fake rate on QCD, apply it to ttbar, and see which estimator
    predicts ttbar's observed number of tight muons.

Two estimators, both measured on QCD, evaluated on the same TTLJ rows:

    flat    fakerate_muon_QCD_MuEnriched(conePt, |eta|) from fr/*.json, era-matched
            -- literally the deployed object, not a proxy: Gate 1 showed our rows
            reproduce it to four decimals
    neural  sigmoid(q(x)) from nff_qcd_paper5.pt

and two forms of every prediction, both from `fakeflavor.closure.forms`:

    rate    sum_{all loose}           w f
    matrix  sum_{loose and NOT tight}  w F,   F = exp(q)

Both are unbiased when f is the true conditional, so `matrix` is not a second
physics test — it is the *conditioning* test, and it is what bkg.cc computes.
The previous direct-FR attempt scored 1.0007 in rate and 0.9384 in matrix; quoting
rate alone would have hidden that.

    python -m neuralff.transfer --source qcd --target TTLJ
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils import get_logger, load_yaml
from fakeflavor.closure import (FR_CLAMP_HI, FR_CLAMP_LO, forms, logit,
                                matrix_calibration)
from . import data as D
from .compare import cell_conept, official_fr
from .fakefactor import FakeFactor
# SCALE_VARS lives in closure_root because that module is the one that has to
# stay importable under ROOT (stdlib + numpy only, no torch), and both halves of
# the study must decode LHEScaleWeight the same way. closure_root imports THIS
# module from inside dump(), never at module scope, so there is no cycle.
from .closure_root import SCALE_VARS

log = get_logger("neuralff.transfer")

# Observables the closure plots bin in. `ev_awayjet_pt` is not a model input, so
# it rides along via data.load(extra=...). The two axis columns are prepended
# per config (muon vs electron naming) by plot_vars().
PLOT_VARS = ["mu_conept", "mu_abseta", "ev_met", "ev_mt", "ev_njet40",
             "ev_awayjet_pt"]
EXTRA_COLUMNS = ["ev_awayjet_pt"]


def plot_vars(cfg: dict) -> list[str]:
    """PLOT_VARS with this config's axis columns in place of the muon ones."""
    return list(D.axis_cols(cfg)) + [v for v in PLOT_VARS
                                     if v not in D.DEFAULT_AXES]


def flat_fake_rate(cols: dict, cfg: dict, source_sample: str,
                   src: dict | None = None) -> np.ndarray:
    """Look up the source sample's official binned map for every target row.

    Era-matched: each row is evaluated with its own era's map, exactly as the
    binned FR would be applied in an analysis.

    conePt above the last edge has no bin, because the reference map drops the
    overflow (established in the main study). bkg.cc clamps into the last bin, so
    that is what is done here; the caller is told how much weight that touches.
    """
    ptb = np.asarray(cfg["binning"]["ptcorr"], dtype=np.float64)
    etab = np.asarray(cfg["binning"]["abseta"], dtype=np.float64)
    axes = D.axis_cols(cfg)
    n = len(cols["isTight"])
    f = np.full(n, np.nan)

    # Clip, i.e. bkg.cc's convention, NOT compare.py's `drop`: here the map is
    # being *applied*, not compared against.
    cp = cell_conept(cols, np.arange(n), ptb, "clip", axes)
    ae = np.asarray(cols[axes[1]], dtype=np.float64)
    era = np.asarray(cols["era"]).astype(str)

    ix = np.clip(np.searchsorted(ptb, cp, side="right") - 1, 0, len(ptb) - 2)
    iy = np.clip(np.searchsorted(etab, ae, side="right") - 1, 0, len(etab) - 2)

    # A NaN axis has no cell, and searchsorted would silently file it in the
    # LAST bin. It only happens for a map binned in something a row can lack --
    # nff_jet.yaml's jet_pt, NaN for a muon with no source jet -- and there the
    # config says what the binned method predicts for such a row:
    # `missing_axis: zero` = nothing (f = 0, F = 0). Every other config is
    # left exactly as it was: its axis (conePt) is never NaN.
    missing = ~np.isfinite(cp)
    zero_missing = cfg["binning"].get("missing_axis") == "zero"
    if missing.any():
        log.info("flat map: %d of %d rows have no %s (%s)", int(missing.sum()),
                 n, axes[0], "f = 0" if zero_missing else "not handled")

    # `official_json: null` means there is no published map for this working
    # point — nff_pog.yaml measures POG Tight ID + PFIsoTight, which nobody has
    # ever published a fake-rate map for. Then the `flat` reference has to be
    # MEASURED from the source sample with the same label, era by era, exactly
    # as the published map was measured for the analysis WP. Comparing against
    # fr/*.json instead would be comparing two different working points and
    # would say nothing about the method.
    if cfg["compare"].get("official_json") is None:
        if src is None:
            raise SystemExit("compare.official_json is null, so the flat map "
                             "must be measured from the source sample — pass "
                             "--source-ntuples")
        tables = measured_maps(src, cfg, ptb, etab)
        for e in np.unique(era):
            m = era == e
            f[m] = tables[e][ix[m], iy[m]]
    else:
        for e in np.unique(era):
            m = era == e
            table, opt, oeta = official_fr(cfg, source_sample, e)
            if not (np.allclose(opt, ptb) and np.allclose(oeta, etab)):
                raise ValueError(
                    f"official binning for {e} differs from the config")
            f[m] = table[ix[m], iy[m]]
    if zero_missing:
        f[missing] = 0.0
    if not np.isfinite(f).all():
        raise ValueError("flat map lookup left NaNs")
    return f


def measured_maps(src: dict, cfg: dict, ptb, etab) -> dict:
    """{era: fr[ipt, ieta]} measured on the source sample, per era.

    `clip`, not the config's `drop`: this map is being APPLIED to a target here,
    the same as bkg.cc applies the published one, so every target row needs a
    cell. `drop` is for reproducing a published map, which is a different job.
    """
    from .compare import binned_fr
    era = np.asarray(src["era"]).astype(str)
    axes = D.axis_cols(cfg)
    out = {}
    for e in np.unique(era):
        idx = np.flatnonzero(era == e)
        fr, _ = binned_fr(src, idx, ptb, etab, "clip", axes)
        if not np.isfinite(fr).all():
            raise ValueError(f"measured map for {e} has empty cells")
        log.info("Measured flat map for %s from the source sample: "
                 "f in [%.4f, %.4f]", e, fr.min(), fr.max())
        out[e] = fr
    return out


def summarize(w, f, is_tight, q=None, truth=None) -> dict:
    d = forms(w, f, is_tight, q=q)
    if truth:
        d["rate_ratio"] = d["rate"] / truth
        d["matrix_ratio"] = d["matrix"] / truth
        d["matrix_clamped_ratio"] = d["matrix_clamped"] / truth
    return d


def differential(w, f, is_tight, q, truth_mask, cols, cfg):
    """The same ratios split by conePt bin, |eta| bin and era.

    One inclusive number can hide compensating errors; this is where a transfer
    failure actually shows up.
    """
    ptb = np.asarray(cfg["binning"]["ptcorr"], dtype=np.float64)
    etab = np.asarray(cfg["binning"]["abseta"], dtype=np.float64)
    pt_col, eta_col = D.axis_cols(cfg)
    cp = np.asarray(cols[pt_col], dtype=np.float64)
    ae = np.asarray(cols[eta_col], dtype=np.float64)
    era = np.asarray(cols["era"]).astype(str)

    out = {"ptcorr": [], "abseta": [], "era": []}
    for key, edges, v in (("ptcorr", ptb, np.minimum(cp, ptb[-1] - 0.1)),
                          ("abseta", etab, ae)):
        for i in range(len(edges) - 1):
            m = (v >= edges[i]) & (v < edges[i + 1])
            if not m.any():
                continue
            t = float((w[m] * truth_mask[m]).sum())
            if t <= 0:
                continue
            d = summarize(w[m], f[m], is_tight[m], q=q[m], truth=t)
            d["edges"] = [float(edges[i]), float(edges[i + 1])]
            d["truth"] = t
            out[key].append(d)
    for e in sorted(set(era.tolist())):
        m = era == e
        t = float((w[m] * truth_mask[m]).sum())
        if t <= 0:
            continue
        d = summarize(w[m], f[m], is_tight[m], q=q[m], truth=t)
        d["era"] = e
        d["truth"] = t
        out["era"].append(d)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="neuralff/config/nff.yaml")
    p.add_argument("--source", default="qcd",
                   help="where the fake rate was measured (model/map stem)")
    p.add_argument("--source-sample", default="QCD_MuEnriched",
                   help="key into compare.official_name for the binned map")
    p.add_argument("--target", default="TTLJ",
                   help="sample the fake rate is applied to")
    p.add_argument("--ntuples", default=None,
                   help="defaults to fakeflavor/data/ntuples_nff/<target>.parquet")
    p.add_argument("--arm", default="paper5")
    p.add_argument("--models", default="neuralff/data/models")
    p.add_argument("--source-ntuples",
                   default="fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet",
                   help="only needed when compare.official_json is null, i.e. "
                        "when the flat map has to be measured rather than read")
    p.add_argument("--out", default="neuralff/plots/transfer")
    p.add_argument("--weight-vars", default=None,
                   help="comma list of theory variations of the TARGET sample, "
                        f"from {sorted(SCALE_VARS)}. One transfer_<var>.json "
                        "and one report per variation; the estimators are "
                        "measured on the source and never move. Needs the "
                        "`nffs` tag's parquet.")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ntuples = Path(args.ntuples or
                   f"fakeflavor/data/ntuples_nff/{args.target}.parquet")

    wvars = ["nom"]
    if args.weight_vars:
        wvars = [v for v in args.weight_vars.split(",") if v]
        unknown = [v for v in wvars if v not in SCALE_VARS]
        if unknown:
            raise SystemExit(f"--weight-vars: unknown {unknown}; known are "
                             f"{sorted(SCALE_VARS)}")
    wcols = [SCALE_VARS[v] for v in wvars if SCALE_VARS[v]]

    model = Path(args.models) / f"nff_{args.source}_{args.arm}.pt"
    ff = FakeFactor(model)
    cols = D.load(ntuples, cfg, ff.feature_set,
                  extra=EXTRA_COLUMNS + wcols)

    w_nom = np.asarray(cols["weight"], dtype=np.float64)
    is_tight = np.asarray(cols["isTight"]).astype(bool)

    # How much of the target sits above the map's last edge.
    ptb = np.asarray(cfg["binning"]["ptcorr"], dtype=np.float64)
    over = np.asarray(cols[D.axis_cols(cfg)[0]], dtype=np.float64) >= ptb[-1]
    log.info("conePt >= %g: %d rows (%.3f%% of weight) — clamped into the last "
             "bin for `flat`, handled natively by `neural`",
             ptb[-1], int(over.sum()), 100 * w_nom[over].sum() / w_nom.sum())

    # ---- the two fake rates, computed once ----------------------------------
    # Neither depends on the event weight, so a theory variation of the target
    # only rescales the sums below. flat: the original binned map, measured on
    # the source sample.
    src = None
    if cfg["compare"].get("official_json") is None:
        src = D.load(Path(args.source_ntuples), cfg, ff.feature_set)
    f_flat = flat_fake_rate(cols, cfg, args.source_sample, src)
    del src
    q_flat = logit(f_flat)
    # neural: the same question, unbinned. The exact logit, not f: errors in q
    # are multiplicative in F, which is what the matrix sum is linear in.
    q_nn = ff.logit({k: v for k, v in cols.items()}).astype(np.float64)
    f_nn = 1.0 / (1.0 + np.exp(-q_nn))

    for wvar in wvars:
        wcol = SCALE_VARS[wvar]
        if wcol is None:
            w = w_nom
        else:
            s = np.asarray(cols[wcol], dtype=np.float64)
            log.info("%s: weight x %s  mean %.4f  range [%.3f, %.3f]",
                     wvar, wcol, s.mean(), s.min(), s.max())
            w = w_nom * s

        truth = float((w * is_tight).sum())
        log.info("Target %s [%s]: %d rows, truth N(tight) = %.1f (sum w)",
                 args.target, wvar, len(w), truth)

        results = {"source": args.source, "target": args.target,
                   "arm": args.arm, "weight_var": wvar,
                   "weight_col": wcol, "model": str(model),
                   "ntuples": str(ntuples), "n_rows": int(len(w)),
                   "truth": truth,
                   "overflow_weight_frac": float(w[over].sum() / w.sum()),
                   "estimators": {}, "differential": {}}

        results["estimators"]["flat"] = summarize(w, f_flat, is_tight, q=q_flat,
                                                  truth=truth)
        results["differential"]["flat"] = differential(
            w, f_flat, is_tight, q_flat, is_tight, cols, cfg)
        results["estimators"]["neural"] = summarize(w, f_nn, is_tight, q=q_nn,
                                                    truth=truth)
        results["differential"]["neural"] = differential(
            w, f_nn, is_tight, q_nn, is_tight, cols, cfg)

        results["matrix_calibration_neural"] = [
            dict(zip(["q_lo", "q_hi", "sumw", "f_meas", "f_pred",
                      "F_meas", "F_pred"], map(float, r)))
            for r in matrix_calibration(w, q_nn, is_tight)]

        # ---- report ---------------------------------------------------------
        print(f"\n=== {args.source} -> {args.target} [{wvar}]   "
              f"truth N(tight) = {truth:.1f} ===")
        print(f"{'estimator':>10} {'rate':>12} {'rate/truth':>11} "
              f"{'matrix':>12} {'matrix/truth':>13} {'clamped/truth':>14} "
              f"{'n_clamp':>8} {'top1%':>7}")
        for name in ("flat", "neural"):
            d = results["estimators"][name]
            print(f"{name:>10} {d['rate']:12.1f} {d['rate_ratio']:11.4f} "
                  f"{d['matrix']:12.1f} {d['matrix_ratio']:13.4f} "
                  f"{d['matrix_clamped_ratio']:14.4f} {d['n_clamp']:8d} "
                  f"{100*d['top1pct']:6.2f}%")

        for key, lab in (("ptcorr", "conePt"), ("abseta", "|eta|"),
                         ("era", "era")):
            print(f"\n-- differential rate/truth and matrix/truth by {lab} --")
            rows = results["differential"]["flat"][key]
            print(f"{'bin':>16} {'flat rate':>10} {'nn rate':>9} "
                  f"{'flat matrix':>12} {'nn matrix':>10}")
            for i, rf in enumerate(rows):
                rn = results["differential"]["neural"][key][i]
                tag = rf.get("era") or f"[{rf['edges'][0]:g},{rf['edges'][1]:g}]"
                print(f"{tag:>16} {rf['rate_ratio']:10.4f} "
                      f"{rn['rate_ratio']:9.4f} {rf['matrix_ratio']:12.4f} "
                      f"{rn['matrix_ratio']:10.4f}")

        # transfer.json keeps its name for the nominal run, so every existing
        # reader and every path quoted in RESULTS.md still resolves.
        name = "transfer.json" if wvar == "nom" else f"transfer_{wvar}.json"
        (out / name).write_text(json.dumps(results, indent=2))
        log.info("Wrote %s", out / name)


if __name__ == "__main__":
    main()
