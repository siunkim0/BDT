"""Away-jet b-tag systematic of the 2024 data fake rate (AN-25-154 RequireHeavyTag): binned map vs the nominal neural
fake factor, per (conePt, |eta|) cell.
venv, from the BDT root:
  python neuralff/context/session_2026-12/btagsyst/btag_dump.py [--ntuples P] [--model M] [--fr2d F] [--check-d24 P] [--out D]
Rows: the D24B parquet (MeasReg, an away jet above 40 GeV), data at w = +1, prompt MC at w = -s w_MC. Two tags:
  away   an away jet (pT > 40, dR(mu) > 0.7) passes UParT medium (ev_nawayjetb40 > 0), the quoted variation
  event  any cleaned jet above 40 GeV passes it (ev_jet40_btagmax > WP), the event-level tag of AN-25-154's code
Per cell, all rows unless named (stat errors binomial, sqrt(f (1 - f) sum w^2) / |denominator|, as binned_fr):
  f_bin     sum_T w / sum_L w, nominal and tagged (the map and its variation, AN Fig. 52)
  P         the nominal network (the k = 1 data-arm ratio model) projected on the subtracted population,
            sum w sigma(q) / sum w with the signed weights. It uses no label, so it runs on every row. No subtraction
            classifier: subT/subL learned the prompt mix of the whole region, not of the tagged rows.
  delta     f_tag / f_nom - 1 (binned; also the nominal map's miss on the tagged rows) and P_tag / P_nom - 1 (network)
  resid_rel (1 + delta_bin) / (1 + delta_NN) - 1: the b tag's shift the network misses (the map misses delta_bin).
            0 means its inputs carry what the b tag selects on.
  resid     sum_T w / sum_L w sigma - 1 on the tagged rows, which also holds the network's nominal non-closure
            f_nom / P_nom - 1 (resid_rel divides it out). _test on the test rows only (out of sample), _train on the
            training rows: a fit that memorized the tagged rows shows train near 0 and test away from it.
            resid_bin_test is the map's miss on the test rows.
  pt_*      the same summed over |eta| per conePt bin, cells with f_nom > 0
  pt_sv_*, pt_nosv_*  within one class of the source jet (an SV, sv_n > 0, or none): tagged / untagged - 1 of f and
            of P, the shift the b tag makes at a fixed SV class; sv_share is the data share with an SV
  chi2      sum (miss / error)^2 over the cells below 50 GeV, map and network
  --fr2d       fakerate_data_pre.py's FR / FR_AwayJetB against the binned f (all rows), unclipped cells (the U4 gate)
  --check-d24  the D24 parquet: same rows (sorted by sample, run, lumi, evt), every D24 column but ev_nawayjetb40
               byte-identical (the U3 gate: the k = 1 models and their hash split apply unchanged)
Writes <out>/btag.json and <out>/btag.npz."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

BDT = os.environ.get("NEURALFR_BDT", "/data6/Users/snuintern2/BDT")
sys.path.insert(0, BDT); os.chdir(BDT)
from src.utils import load_yaml
from neuralff import data as D
from neuralff.compare import binned_fr, cell_conept
from neuralff.fakefactor import FakeFactor

WP = 0.1272   # UParTAK4 medium, 2024 (BTV btagging.json.gz; fake.cc prints the value it uses)

p = argparse.ArgumentParser()
p.add_argument("--config", default="neuralff/config/nff3_data24.yaml")
p.add_argument("--ntuples", default="fakeflavor/data/ntuples_nff24btag/data_sub.parquet")
p.add_argument("--model", default="neuralff/data/models/nff_d24_k100_ratio.pt")
p.add_argument("--nfsyst", default="neuralff/context/session_2026-12/nfsyst/out/nfsyst.npz")
p.add_argument("--fr2d", default=None)
p.add_argument("--check-d24", default=None)
p.add_argument("--out", default="neuralff/context/session_2026-12/btagsyst/out")
a = p.parse_args()


def check_d24(old, new, rtol=1e-6):
    """Rows matched on (sample, run, lumi, evt); every old column but ev_nawayjetb40 must agree: byte-identical, or for
    floats within rtol (D24B: weight differs by <= 4.4e-16 in MC rows, the Z-peak scale's last bit; jet_ptrel by one
    float32 ulp in one row)."""
    import pyarrow.parquet as pq
    fo, fn = pq.ParquetFile(old), pq.ParquetFile(new)
    key = ["sample", "run", "lumi", "evt"]

    def order(f):
        t = f.read(columns=key)
        return np.lexsort([t.column(k).to_numpy(zero_copy_only=False) for k in reversed(key)])
    oo, on = order(fo), order(fn)
    if len(oo) != len(on):
        return {"ok": False, "rows": [len(oo), len(on)]}
    bad, rounding = [], {}
    for c in fo.schema_arrow.names:
        if c == "ev_nawayjetb40":
            continue
        x = fo.read(columns=[c]).column(c).to_numpy(zero_copy_only=False)[oo]
        y = fn.read(columns=[c]).column(c).to_numpy(zero_copy_only=False)[on]
        if x.dtype == y.dtype and x.tobytes() == y.tobytes():
            continue
        if x.dtype == object and np.array_equal(x, y):
            continue
        if x.dtype == y.dtype and x.dtype.kind == "f":
            d = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            rel = np.abs(y[d].astype(np.float64) / x[d] - 1.)
            if np.all(np.isfinite(rel)) and rel.max() <= rtol:
                rounding[c] = {"rows": int(d.sum()), "max_rel": float(rel.max())}
                continue
        bad.append(c)
    return {"ok": not bad, "rows": len(oo), "columns_checked": len(fo.schema_arrow.names) - 1, "differ": bad,
            "rounding": rounding}


cfg = load_yaml(a.config)
ptb, etab = (np.asarray(cfg["binning"][k], dtype=float) for k in ("ptcorr", "abseta"))
ovf = cfg["binning"].get("overflow", "drop")
nx, ny = len(ptb) - 1, len(etab) - 1
out = {"edges": {"ptcorr": ptb.tolist(), "abseta": etab.tolist()}, "wp": WP}
if a.check_d24:
    out["check_d24"] = check_d24(a.check_d24, a.ntuples)
    print("check_d24:", out["check_d24"], flush=True)

cols = D.load(Path(a.ntuples), cfg, cfg["default_set"],
              extra=["isData", "ev_nawayjetb40", "ev_awayjet_btagmax", "ev_jet40_btagmax", "sv_n"])
n = len(cols["isTight"])
data, tight = np.asarray(cols["isData"]).astype(bool), np.asarray(cols["isTight"]).astype(bool)
w = np.asarray(cols["weight"], dtype=np.float64)
test = D.event_uniform(cols, int(cfg["train"]["seed"])) < float(cfg["train"]["test_size"])
tags = {"away": np.asarray(cols["ev_nawayjetb40"]) > 0,
        "event": np.asarray(cols["ev_jet40_btagmax"], dtype=np.float64) > WP}
# the WP constant and the branch must agree on the away tag
assert np.array_equal(tags["away"], np.asarray(cols["ev_awayjet_btagmax"], dtype=np.float64) > WP), "WP mismatch"
cp = cell_conept(cols, np.arange(n), ptb, ovf)
ix, iy = np.searchsorted(ptb, cp, side="right") - 1, np.searchsorted(etab, cols["mu_abseta"], side="right") - 1
cell = np.where((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny), ix * ny + iy, -1)


def csum(x, m):
    m = m & (cell >= 0)
    return np.bincount(cell[m], weights=np.broadcast_to(x, (n,))[m], minlength=nx * ny).reshape(nx, ny)


# sigma on every row: a projection uses no label, so P and delta_NN run on the rows of the binned delta. Only the
# residual uses labels; the training rows' residual against the test rows' shows what the fit memorized.
sig = 1. / (1. + np.exp(-FakeFactor(Path(a.model)).logit(cols).astype(np.float64)))


def sums(m):
    """Per-cell sums over the rows m: T = sum s y, L = sum s, S = sum s sigma, Q = sum s^2."""
    return {"T": csum(w * tight, m), "L": csum(w, m), "S": csum(w * sig, m), "Q": csum(w * w, m)}


def ratio(num, den, D):
    """num / den - 1 +- the binomial stat error of the rows' labels, sqrt(f (1 - f) Q) / |den| (binned_fr's)."""
    f = np.clip(np.nan_to_num(D["T"] / D["L"]), 0., 1.)
    return num / den - 1., np.sqrt(f * (1. - f) * D["Q"]) / np.abs(den)


arr = {"ptcorr": ptb, "abseta": etab}
arr["f_bin_nom"], arr["f_bin_nom_err"] = binned_fr(cols, np.arange(n), ptb, etab, ovf)
N = sums(np.ones(n, dtype=bool))
assert np.allclose(N["T"] / N["L"], arr["f_bin_nom"], rtol=1e-9, equal_nan=True), "cells differ from binned_fr"
arr["P_nom"] = N["S"] / N["L"]
if Path(a.nfsyst).exists():   # the signed projection against source 1's w_f projection (test rows), same model
    Nt = sums(test)
    arr["P_nom_vs_nfsyst"] = Nt["S"] / Nt["L"] / np.load(a.nfsyst)["k100__f_nn"] - 1.
ok = arr["f_bin_nom"] > 0                   # the cells the nominal map predicts; the rest are "No data"
below50 = ok & (ptb[1:, None] <= 50.)
hassv = np.nan_to_num(np.asarray(cols["sv_n"], dtype=np.float64)) > 0
z = lambda x: np.where(ok, x, 0.).sum(axis=1)


def pool(num, den, D):
    """ratio() summed over |eta| per conePt bin, over the ok cells."""
    f = np.clip(np.nan_to_num(D["T"] / D["L"]), 0., 1.)
    return z(num) / z(den) - 1., np.sqrt(z(f * (1. - f) * D["Q"])) / np.abs(z(den))


for v, t in tags.items():
    A = {}
    R, Rt, Rr = sums(t), sums(t & test), sums(t & ~test)
    A["frac_data"] = csum(1., data & t) / csum(1., data)
    A["prompt_frac_tight"] = -csum(w, ~data & t & tight) / csum(1., data & t & tight)
    A["f_bin"] = R["T"] / R["L"]
    A["f_bin_err"] = ratio(R["T"], R["L"], R)[1]
    A["P"] = R["S"] / R["L"]
    # the binned shift is also the nominal map's miss on the tagged rows; resid is the network's
    A["delta_bin"], A["delta_bin_err"] = ratio(R["T"], R["L"] * arr["f_bin_nom"], R)
    A["delta_nn"] = A["P"] / arr["P_nom"] - 1.
    A["resid"], A["resid_err"] = ratio(R["T"], R["S"], R)
    A["resid_test"], A["resid_test_err"] = ratio(Rt["T"], Rt["S"], Rt)
    A["resid_train"], A["resid_train_err"] = ratio(Rr["T"], Rr["S"], Rr)
    A["resid_bin_test"], A["resid_bin_test_err"] = ratio(Rt["T"], Rt["L"] * arr["f_bin_nom"], Rt)
    A["pt_delta_bin"], A["pt_delta_bin_err"] = pool(R["T"], R["L"] * arr["f_bin_nom"], R)
    A["pt_delta_nn"] = pool(R["S"], R["L"] * arr["P_nom"], R)[0]
    A["pt_resid"], A["pt_resid_err"] = pool(R["T"], R["S"], R)
    A["pt_resid_test"], A["pt_resid_test_err"] = pool(Rt["T"], Rt["S"], Rt)
    A["pt_resid_train"], A["pt_resid_train_err"] = pool(Rr["T"], Rr["S"], Rr)
    for p in ("", "pt_"):
        A[p + "resid_rel"] = (1. + A[p + "delta_bin"]) / (1. + A[p + "delta_nn"]) - 1.
        A[p + "resid_rel_err"] = A[p + "delta_bin_err"] / (1. + A[p + "delta_nn"])
    A["pt_sv_share_tag"] = z(csum(1., data & t & hassv)) / z(csum(1., data & t))
    A["pt_sv_share_untag"] = z(csum(1., data & ~t & hassv)) / z(csum(1., data & ~t))
    for c, cm in (("sv", hassv), ("nosv", ~hassv)):
        Ct, Cu = sums(t & cm), sums(~t & cm)
        ft, et = pool(Ct["T"], Ct["L"], Ct)
        fu, eu = pool(Cu["T"], Cu["L"], Cu)
        ft, fu = ft + 1., fu + 1.
        A[f"pt_{c}_delta_bin"], A[f"pt_{c}_delta_bin_err"] = ft / fu - 1., np.hypot(et / fu, ft * eu / fu ** 2)
        A[f"pt_{c}_delta_nn"] = (pool(Ct["S"], Ct["L"], Ct)[0] + 1.) / (pool(Cu["S"], Cu["L"], Cu)[0] + 1.) - 1.
    arr.update({f"{v}__{k}": x for k, x in A.items()})
    chi2 = lambda k: float(np.sum((A[k][below50] / A[k + "_err"][below50]) ** 2))
    out[v] = {"tagged_data_rows": int((data & t).sum()), "tagged_frac_data": float((data & t).sum() / data.sum()),
              "tagged_data_rows_test": int((data & t & test).sum()),
              f"chi2_below50 ({int(below50.sum())} cells)": {"map_miss": chi2("delta_bin"),
                                                            "net_miss": chi2("resid_rel"),
                                                            "net_miss_abs_test": chi2("resid_test"),
                                                            "net_miss_abs_train": chi2("resid_train")}}
if a.fr2d:
    import uproot
    with uproot.open(a.fr2d) as f:
        for key, name in (("f_bin_nom", "FR"), ("away__f_bin", "FR_AwayJetB")):
            if name not in f:
                continue
            h = f[name].values()[:nx, :ny]
            ok = (h > 0) & np.isfinite(arr[key])
            out.setdefault("fr2d_gate", {})[name] = {"cells": int(ok.sum()),
                                                     "max_rel_diff": float(np.max(np.abs(arr[key][ok] / h[ok] - 1.)))}

Path(a.out).mkdir(parents=True, exist_ok=True)
np.savez(Path(a.out) / "btag.npz", **arr)
Path(a.out, "btag.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "edges"}, indent=1))
for v in tags:
    print(f"\n=== tag: {v}   (all rows; the map misses delta_bin, the network resid_rel)")
    for j in range(ny):
        print(f"|eta| {etab[j]:g}-{etab[j + 1]:g}  conePt  tagged  prompt(T)  f_nom   f_tag +- stat     delta_bin (%)   "
              f"P_nom   P_tag   delta_NN (%)   resid_rel (%)")
        for i in range(nx):
            g = lambda k: arr[k][i, j]
            pm = lambda k: f"{100 * g(f'{v}__{k}'):+7.1f} +- {100 * g(f'{v}__{k}_err'):5.1f}"
            print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g} {100 * g(f'{v}__frac_data'):5.1f}%  {100 * g(f'{v}__prompt_frac_tight'):6.1f}%  "
                  f"{g('f_bin_nom'):.4f}  {g(f'{v}__f_bin'):.4f} +- {g(f'{v}__f_bin_err'):.4f}  {pm('delta_bin')}  "
                  f"{g('P_nom'):.4f}  {g(f'{v}__P'):.4f}  {100 * g(f'{v}__delta_nn'):+7.1f}      {pm('resid_rel')}")
    pt = lambda k, i: f"{100 * arr[f'{v}__pt_{k}'][i]:+7.1f}"
    pm = lambda k, i: f"{pt(k, i)} +- {100 * arr[f'{v}__pt_{k}_err'][i]:5.1f}"
    print(f"|eta| < {etab[-1]:g} pooled  conePt  delta_bin (%)    delta_NN (%)  resid_rel (%)     "
          f"| absolute resid (%): test              train")
    for i in range(nx):
        print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g}        {pm('delta_bin', i)}  {pt('delta_nn', i)}     {pm('resid_rel', i)}  "
              f"|                     {pm('resid_test', i)}  {pm('resid_train', i)}")
    print("within one SV class, pooled: tagged / untagged - 1 (%), data and network")
    print("  conePt      SV share tag untag   SV: data          network   no SV: data       network")
    for i in range(nx):
        print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g} {arr[f'{v}__pt_sv_share_tag'][i]:9.3f} {arr[f'{v}__pt_sv_share_untag'][i]:6.3f}"
              f"   {pm('sv_delta_bin', i)}  {pt('sv_delta_nn', i)}   {pm('nosv_delta_bin', i)}  {pt('nosv_delta_nn', i)}")
if "P_nom_vs_nfsyst" in arr:
    print("\nP_nom (signed projection) / source-1 w_f projection - 1 (%), below 50 GeV:")
    print(np.array2string(100 * arr["P_nom_vs_nfsyst"][:6], precision=2, suppress_small=True))
print(f"\nwrote {a.out}/btag.json, btag.npz")
