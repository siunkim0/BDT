"""Away-jet variations of the 2024 data fake rate (AN-25-154 L1472-1481): binned map vs the nominal neural fake factor,
per (conePt, |eta|) cell. Source type: the away jet b-tagged (RequireHeavyTag). Source energy scale: the away-jet pT
threshold moved from 40 to 20 and 60 GeV (+-20 GeV for muons).
venv, from the BDT root:
  python neuralff/context/session_2026-12/btagsyst/btag_dump.py [--ntuples P] [--model M] [--retrained PREFIX] [--boot B]
      [--fr2d F] [--check-d24 P] [--out D]
Rows: the D24B parquet skimmed with an away jet above 20 GeV (MeasReg), data at w = +1, prompt MC at w = -s w_MC.
The nominal N is the rows with an away jet above 40 GeV (ev_hasAway40, the training rows of the network). Variants V:
  away   N and an away jet above 40 GeV passes UParT medium (ev_nawayjetb40 > 0), the quoted b-tag variation
  event  N and any cleaned jet above 40 GeV passes it (ev_jet40_btagmax > WP), the event-level tag of AN-25-154's code
  pt20   an away jet above 20 GeV (every row): N plus rows the network never saw
  pt60   an away jet above 60 GeV (ev_hasAway60), inside N
Per cell, over V unless named (stat errors binomial, sqrt(f (1 - f) sum w^2) / |denominator|, as binned_fr):
  f_bin     sum_T w / sum_L w, nominal and varied (the map and its variation, AN Fig. 52)
  P         the nominal network (the k = 1 data-arm ratio model) projected on the subtracted population,
            sum w sigma(q) / sum w with the signed weights. It uses no label, so it runs on every row. No subtraction
            classifier: subT/subL learned the prompt mix of N, not of V.
  delta     f_V / f_N - 1 (binned; also the nominal map's miss on V) and P_V / P_N - 1 (network)
  resid_rel (1 + delta_bin) / (1 + delta_NN) - 1: the variation's shift the network misses (the map misses delta_bin).
            0 means its inputs carry what the variation selects on.
  resid     sum_T w / sum_L w sigma - 1 on V, which also holds the network's nominal non-closure f_N / P_N - 1
            (resid_rel divides it out). _test on the test rows only, _train on the training rows: a fit that
            memorized the rows shows train near 0 and test away from it. resid_bin_test is the map's miss on test rows.
  pt_*      the same summed over |eta| per conePt bin, cells with f_N > 0
  pt_sv_*, pt_nosv_*  within one class of the source jet (an SV, sv_n > 0, or none): moved / rest - 1 of f and of P,
            where moved is V and rest N \ V for a variant inside N (tagged vs untagged), moved V \ N and rest N for
            one that contains N (the 20-40 GeV rows vs the nominal); sv_share_{moved,rest} is the data share with an SV
  chi2      sum (miss / error)^2 over the cells below 50 GeV, map and network
Test rows only (the comparison quoted since 2026-12-18; no network trained on them), per cell and pooled (pt_):
  delta_bin_test   f_V / f_N - 1, bootstrap error (N and V share rows)
  rt_delta_nn_N/V  P_v / P_N - 1 on the test rows of N / of V: the network retrained on V (run_retrain.sh) against
                   the nominal one, same rows and weights, so only the network differs. _N is the network systematic.
  rt_closure       f_V / P_v - 1 on V's test rows: the retrained network closes where it was trained
  noise            the training noise at V's size: rt_delta_nn_N of a network retrained on a random subsample of N as
                   large as V (null16 for away, null35 for pt60); for pt20, which contains N, the shift between
                   networks on two disjoint halves of N, half1 / half0 - 1, times sqrt(1 - n_N / n_V) / 2 (noise
                   variance falling as 1 / rows; noise_sigma_N_below50 checks that null by null). The nominal
                   retrained on the same rows (nom) is the retraining gate (the training is deterministic: 0)
  --fr2d       fakerate_data_pre.py's FR, FR_AwayJetB, FR_AwayJetPt20, FR_AwayJetPt60 against the binned f, unclipped
               cells
  --check-d24  a reference parquet (D24, or the D24B one with away jet > 40): its rows are the ev_hasAway40 rows here
               (sorted by sample, run, lumi, evt), every column but ev_nawayjetb40 byte-identical or within rtol for
               floats (the k = 1 models and their hash split apply unchanged)
Writes <out>/awayjet.json and <out>/awayjet.npz."""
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
p.add_argument("--ntuples", default="fakeflavor/data/ntuples_nff24away20/data_sub.parquet")
p.add_argument("--model", default="neuralff/data/models/nff_d24_k100_ratio.pt")
p.add_argument("--retrained", default="neuralff/data/models/nff_d24aw",
               help="prefix of run_retrain.sh's models, <prefix>_<set>_ratio.pt; the sets found are used")
p.add_argument("--boot", type=int, default=200, help="bootstrap replicas of the test-row binned shift")
p.add_argument("--nfsyst", default="neuralff/context/session_2026-12/nfsyst/out/nfsyst.npz")
p.add_argument("--fr2d", default=None)
p.add_argument("--check-d24", default=None)
p.add_argument("--out", default="neuralff/context/session_2026-12/btagsyst/out")
a = p.parse_args()


def check_d24(old, new, rtol=1e-6):
    """Rows matched on (sample, run, lumi, evt), the new parquet's ev_hasAway40 rows only; every old column but
    ev_nawayjetb40 must agree: byte-identical, or for floats within rtol (D24 vs D24B: weight differs by <= 4.4e-16 in
    MC rows, the Z-peak scale's last bit; jet_ptrel by one float32 ulp in one row)."""
    import pyarrow.parquet as pq
    fo, fn = pq.ParquetFile(old), pq.ParquetFile(new)
    key = ["sample", "run", "lumi", "evt"]

    def order(f, keep=None):
        t = f.read(columns=key)
        idx = np.arange(t.num_rows) if keep is None else np.flatnonzero(keep)
        return idx[np.lexsort([t.column(k).to_numpy(zero_copy_only=False)[idx] for k in reversed(key)])]
    oo = order(fo)
    on = order(fn, fn.read(columns=["ev_hasAway40"]).column(0).to_numpy(zero_copy_only=False).astype(bool))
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
              extra=["isData", "ev_nawayjetb40", "ev_awayjet_btagmax", "ev_jet40_btagmax", "sv_n",
                     "ev_hasAway20", "ev_hasAway40", "ev_hasAway60"])
n = len(cols["isTight"])
data, tight = np.asarray(cols["isData"]).astype(bool), np.asarray(cols["isTight"]).astype(bool)
w = np.asarray(cols["weight"], dtype=np.float64)
test = D.event_uniform(cols, int(cfg["train"]["seed"])) < float(cfg["train"]["test_size"])
has = {k: np.asarray(cols[f"ev_hasAway{k}"]).astype(bool) for k in (20, 40, 60)}
assert has[20].all(), "the skim keeps rows with an away jet above 20 GeV only"
nom = has[40]
tags = {"away": nom & (np.asarray(cols["ev_nawayjetb40"]) > 0),
        "event": nom & (np.asarray(cols["ev_jet40_btagmax"], dtype=np.float64) > WP),
        "pt20": has[20],
        "pt60": has[60]}
# the WP constant and the branch must agree on the away tag
assert np.array_equal(tags["away"], nom & (np.asarray(cols["ev_awayjet_btagmax"], dtype=np.float64) > WP)), "WP mismatch"
cp = cell_conept(cols, np.arange(n), ptb, ovf)
ix, iy = np.searchsorted(ptb, cp, side="right") - 1, np.searchsorted(etab, cols["mu_abseta"], side="right") - 1
cell = np.where((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny), ix * ny + iy, -1)


def csum(x, m):
    m = m & (cell >= 0)
    return np.bincount(cell[m], weights=np.broadcast_to(x, (n,))[m], minlength=nx * ny).reshape(nx, ny)


# sigma on every row: a projection uses no label, so P and delta_NN run on the rows of the binned delta. Only the
# residual uses labels; the training rows' residual against the test rows' shows what the fit memorized.
def sigma(path):
    return 1. / (1. + np.exp(-FakeFactor(Path(path)).logit(cols).astype(np.float64)))


sig = sigma(a.model)
# the retrained networks (run_retrain.sh); NOISE names the training noise at a variant's size. b tag and pt60 lie
# inside N: a network on a random subsample of N as large as V, against the nominal one. pt20 contains N, which no
# subsample of N mirrors: two networks on disjoint halves of N against each other, variance 4 s_N^2 (s_N the noise of a
# network on N, if the variance falls as 1 / rows) and free of the small-sample bias both halves share, scaled to
# s_N^2 (1 - n_N / n_V), a network on V against one on N inside it. The training is deterministic, so the nominal
# retrained on the same rows (nom) reproduces nff_d24_k100 and measures no noise; it is the retraining gate instead.
rt = {s: sigma(f"{a.retrained}_{s}_ratio.pt") for s in ("nom", "away", "pt20", "pt60", "null16", "null35", "half0",
                                                         "half1") if Path(f"{a.retrained}_{s}_ratio.pt").exists()}
NOISE = {"away": "null16", "pt60": "null35", "pt20": "halves"}
FRAC = {"null16": .16, "null35": .35, "half0": .5, "half1": .5}   # each null's share of the events (--subsample)


def sums(m, s=None):
    """Per-cell sums over the rows m: T = sum s y, L = sum s, S = sum s sigma, Q = sum s^2 (sigma of the nominal
    network unless given)."""
    return {"T": csum(w * tight, m), "L": csum(w, m), "S": csum(w * (sig if s is None else s), m), "Q": csum(w * w, m)}


def ratio(num, den, D):
    """num / den - 1 +- the binomial stat error of the rows' labels, sqrt(f (1 - f) Q) / |den| (binned_fr's)."""
    f = np.clip(np.nan_to_num(D["T"] / D["L"]), 0., 1.)
    return num / den - 1., np.sqrt(f * (1. - f) * D["Q"]) / np.abs(den)


arr = {"ptcorr": ptb, "abseta": etab}
arr["f_bin_nom"], arr["f_bin_nom_err"] = binned_fr(cols, np.flatnonzero(nom), ptb, etab, ovf)
N = sums(nom)
assert np.allclose(N["T"] / N["L"], arr["f_bin_nom"], rtol=1e-9, equal_nan=True), "cells differ from binned_fr"
arr["P_nom"] = N["S"] / N["L"]
if Path(a.nfsyst).exists():   # the signed projection against source 1's w_f projection (test rows), same model
    Nt = sums(test & nom)
    arr["P_nom_vs_nfsyst"] = Nt["S"] / Nt["L"] / np.load(a.nfsyst)["k100__f_nn"] - 1.
ok = arr["f_bin_nom"] > 0                   # the cells the nominal map predicts; the rest are "No data"
below50 = ok & (ptb[1:, None] <= 50.)
hassv = np.nan_to_num(np.asarray(cols["sv_n"], dtype=np.float64)) > 0
z = lambda x: np.where(ok, x, 0.).sum(axis=1)


def pool(num, den, D):
    """ratio() summed over |eta| per conePt bin, over the ok cells."""
    f = np.clip(np.nan_to_num(D["T"] / D["L"]), 0., 1.)
    return z(num) / z(den) - 1., np.sqrt(z(f * (1. - f) * D["Q"])) / np.abs(z(den))


# Test rows only (the user's choice, 2026-12-18): the binned shift and the networks on the same events, none of which
# any network trained on. f_V and f_N share rows, so the binned shift's error is a bootstrap of the test rows (Poisson
# weights per row, the same for N and V), which keeps that correlation; ratio()'s error ignores it.
NT = sums(nom & test)
arr["f_bin_nom_test"], arr["f_bin_nom_test_err"] = NT["T"] / NT["L"], ratio(NT["T"], NT["L"], NT)[1]
ok_t = np.nan_to_num(arr["f_bin_nom_test"]) > 0
below50_t = ok_t & (ptb[1:, None] <= 50.)
zt = lambda x: np.where(ok_t, x, 0.).sum(axis=1)
it = np.flatnonzero(test & (cell >= 0))
wt, yt, ct = w[it], tight[it].astype(np.float64), cell[it]
mt = {"nom": nom[it], **{v: t[it] for v, t in tags.items()}}
tsum = lambda x, m: np.bincount(ct[m], weights=x[m], minlength=nx * ny).reshape(nx, ny)
rng, boot = np.random.default_rng(20261218), {v: ([], []) for v in tags}
for b in range(a.boot):
    wb = wt * rng.poisson(1., len(it))
    S = {k: (tsum(wb * yt, m), tsum(wb, m)) for k, m in mt.items()}
    fN = S["nom"][0] / S["nom"][1]
    for v in tags:
        T, L = S[v]
        boot[v][0].append(T / (L * fN) - 1.)
        boot[v][1].append(zt(T) / zt(L * fN) - 1.)
bstd = lambda x: np.nanstd(np.where(np.isfinite(x), x, np.nan), axis=0)


def rt_shift(s, m, ref=None):
    """P_s / P_ref - 1 (ref: the nominal network) per cell and pooled on the rows m: the same signed weights, so only
    the network differs."""
    num, den = csum(w * s, m), csum(w * (sig if ref is None else ref), m)
    return num / den - 1., zt(num) / zt(den) - 1.


for s in ("nom", *FRAC):
    if s in rt:
        arr[f"ref_{s}__rt_delta_nn_N"], arr[f"ref_{s}__pt_rt_delta_nn_N"] = rt_shift(rt[s], nom & test)
if {"half0", "half1"} <= rt.keys():
    arr["ref_halves__rt_delta_nn_N"], arr["ref_halves__pt_rt_delta_nn_N"] = rt_shift(rt["half1"], nom & test,
                                                                                     rt["half0"])
rms = lambda x: float(np.sqrt(np.nanmean(x[below50_t] ** 2)))
# s_N from each null, if the noise variance falls as 1 / rows: a subsample at share f against N has s_N^2 (1 / f - 1),
# the halves against each other 4 s_N^2. The nested nulls also hold their small-sample bias, the halves' shift does not.
sN = {s: rms(arr[f"ref_{s}__rt_delta_nn_N"]) / np.sqrt(1. / f - 1.) for s, f in FRAC.items() if s in rt}
if "ref_halves__rt_delta_nn_N" in arr:
    sN["halves"] = rms(arr["ref_halves__rt_delta_nn_N"]) / 2.
out["noise_sigma_N_below50"] = sN
if "nom" in rt:   # the nominal retrained from the away20 parquet against nff_d24_k100: 0 if the training is deterministic
    out["retrain_gate"] = {"nom_vs_k100_max_abs_shift_test": float(np.nanmax(np.abs(arr["ref_nom__rt_delta_nn_N"]))),
                           "nom_vs_k100_max_abs_sigma": float(np.max(np.abs(rt["nom"] - sig)))}


for v, t in tags.items():
    A = {}
    inside = not (t & ~nom).any()             # b tag, pt60: V inside N; pt20: V contains N
    assert inside or not (nom & ~t).any(), f"{v}: neither inside nor containing the nominal"
    moved, rest = (t, nom & ~t) if inside else (t & ~nom, nom)
    R, Rt, Rr = sums(t), sums(t & test), sums(t & ~test)
    A["frac_data"] = csum(1., data & t) / csum(1., data & nom)
    A["prompt_frac_tight"] = -csum(w, ~data & t & tight) / csum(1., data & t & tight)
    A["f_bin"] = R["T"] / R["L"]
    A["f_bin_err"] = ratio(R["T"], R["L"], R)[1]
    A["P"] = R["S"] / R["L"]
    # the binned shift is also the nominal map's miss on V; resid is the network's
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
    # test rows: the binned shift (bootstrap error) and the retrained network V against the nominal one
    A["delta_bin_test"] = Rt["T"] / (Rt["L"] * arr["f_bin_nom_test"]) - 1.
    A["pt_delta_bin_test"] = zt(Rt["T"]) / zt(Rt["L"] * arr["f_bin_nom_test"]) - 1.
    A["delta_bin_test_err"], A["pt_delta_bin_test_err"] = bstd(np.array(boot[v][0])), bstd(np.array(boot[v][1]))
    test_rows = {"chi2_bin_shift": float(np.sum((A["delta_bin_test"][below50_t] / A["delta_bin_test_err"][below50_t]) ** 2)),
                 "rms_bin_shift": rms(A["delta_bin_test"])}
    if v in rt:
        A["rt_delta_nn_N"], A["pt_rt_delta_nn_N"] = rt_shift(rt[v], nom & test)    # the network systematic
        A["rt_delta_nn_V"], A["pt_rt_delta_nn_V"] = rt_shift(rt[v], t & test)
        Rv = sums(t & test, rt[v])                                                  # V's network closes on V's test rows
        A["rt_closure"], A["rt_closure_err"] = ratio(Rv["T"], Rv["S"], Rv)
        A["pt_rt_closure"], A["pt_rt_closure_err"] = pool(Rv["T"], Rv["S"], Rv)
        test_rows.update({"rms_net_shift_N": rms(A["rt_delta_nn_N"]), "rms_net_shift_V": rms(A["rt_delta_nn_V"]),
                          "chi2_rt_closure": float(np.sum((A["rt_closure"][below50_t] / A["rt_closure_err"][below50_t]) ** 2))})
        r = (data & nom).sum() / (data & t).sum()   # n_N / n_V; the noise variance at V's size is s_N^2 |r - 1|
        if f"ref_{NOISE.get(v)}__rt_delta_nn_N" in arr:
            sc = np.sqrt(abs(r - 1.)) / 2. if NOISE[v] == "halves" else 1.
            A["noise"], A["pt_noise"] = (sc * arr[f"ref_{NOISE[v]}__rt_delta_nn_N"],
                                         sc * arr[f"ref_{NOISE[v]}__pt_rt_delta_nn_N"])
            test_rows.update({"noise_set": NOISE[v], "noise_scale": float(sc), "rms_noise": rms(A["noise"])})
        if "halves" in sN:
            test_rows["rms_noise_from_halves"] = float(sN["halves"] * np.sqrt(abs(r - 1.)))
    A["pt_sv_share_moved"] = z(csum(1., data & moved & hassv)) / z(csum(1., data & moved))
    A["pt_sv_share_rest"] = z(csum(1., data & rest & hassv)) / z(csum(1., data & rest))
    for c, cm in (("sv", hassv), ("nosv", ~hassv)):
        Ct, Cu = sums(moved & cm), sums(rest & cm)
        ft, et = pool(Ct["T"], Ct["L"], Ct)
        fu, eu = pool(Cu["T"], Cu["L"], Cu)
        ft, fu = ft + 1., fu + 1.
        A[f"pt_{c}_delta_bin"], A[f"pt_{c}_delta_bin_err"] = ft / fu - 1., np.hypot(et / fu, ft * eu / fu ** 2)
        A[f"pt_{c}_delta_nn"] = (pool(Ct["S"], Ct["L"], Ct)[0] + 1.) / (pool(Cu["S"], Cu["L"], Cu)[0] + 1.) - 1.
    arr.update({f"{v}__{k}": x for k, x in A.items()})
    chi2 = lambda k: float(np.sum((A[k][below50] / A[k + "_err"][below50]) ** 2))
    out[v] = {"data_rows": int((data & t).sum()), "data_rows_over_nominal": float((data & t).sum() / (data & nom).sum()),
              "data_rows_test": int((data & t & test).sum()),
              f"chi2_below50 ({int(below50.sum())} cells)": {"map_miss": chi2("delta_bin"),
                                                            "net_miss": chi2("resid_rel"),
                                                            "net_miss_abs_test": chi2("resid_test"),
                                                            "net_miss_abs_train": chi2("resid_train")},
              f"test_rows_below50 ({int(below50_t.sum())} cells)": test_rows}
if a.fr2d:
    import uproot
    with uproot.open(a.fr2d) as f:
        for key, name in (("f_bin_nom", "FR"), ("away__f_bin", "FR_AwayJetB"), ("pt20__f_bin", "FR_AwayJetPt20"),
                          ("pt60__f_bin", "FR_AwayJetPt60")):
            if name not in f:
                continue
            h = f[name].values()[:nx, :ny]
            good = (h > 0) & np.isfinite(arr[key])
            rel = np.where(good, np.abs(arr[key] / np.where(good, h, 1.) - 1.), 0.)
            i, j = np.unravel_index(np.argmax(rel), rel.shape)
            # the worst cell is named: where the prompt MC cancels the data (f ~ 1e-4) float sums differ at 1e-4
            out.setdefault("fr2d_gate", {})[name] = {"cells": int(good.sum()), "max_rel_diff": float(rel[i, j]),
                                                     "worst_cell": [float(ptb[i]), float(etab[j])],
                                                     "worst_f": float(h[i, j])}

Path(a.out).mkdir(parents=True, exist_ok=True)
np.savez(Path(a.out) / "awayjet.npz", **arr)
Path(a.out, "awayjet.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "edges"}, indent=1))
for v in tags:
    print(f"\n=== variant: {v}   (the map misses delta_bin, the network resid_rel)")
    for j in range(ny):
        print(f"|eta| {etab[j]:g}-{etab[j + 1]:g}  conePt  V/N data  prompt(T)  f_nom   f_V +- stat       delta_bin (%)   "
              f"P_nom   P_tag   delta_NN (%)   resid_rel (%)")
        for i in range(nx):
            g = lambda k: arr[k][i, j]
            pm = lambda k: f"{100 * g(f'{v}__{k}'):+7.1f} +- {100 * g(f'{v}__{k}_err'):5.1f}"
            print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g} {100 * g(f'{v}__frac_data'):6.1f}%   {100 * g(f'{v}__prompt_frac_tight'):6.1f}%  "
                  f"{g('f_bin_nom'):.4f}  {g(f'{v}__f_bin'):.4f} +- {g(f'{v}__f_bin_err'):.4f}  {pm('delta_bin')}  "
                  f"{g('P_nom'):.4f}  {g(f'{v}__P'):.4f}  {100 * g(f'{v}__delta_nn'):+7.1f}      {pm('resid_rel')}")
    pt = lambda k, i: f"{100 * arr[f'{v}__pt_{k}'][i]:+7.1f}"
    pm = lambda k, i: f"{pt(k, i)} +- {100 * arr[f'{v}__pt_{k}_err'][i]:5.1f}"
    print(f"|eta| < {etab[-1]:g} pooled  conePt  delta_bin (%)    delta_NN (%)  resid_rel (%)     "
          f"| absolute resid (%): test              train")
    for i in range(nx):
        print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g}        {pm('delta_bin', i)}  {pt('delta_nn', i)}     {pm('resid_rel', i)}  "
              f"|                     {pm('resid_test', i)}  {pm('resid_train', i)}")
    if f"{v}__pt_rt_delta_nn_N" in arr:
        print(f"|eta| < {etab[-1]:g} pooled, TEST rows  conePt  delta_bin (%)   | retrained network shift (%): on N  on V  "
              f"noise ({NOISE.get(v, '-')}) | nominal network on V | V's network closure on V (%)")
        for i in range(nx):
            print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g}        {pm('delta_bin_test', i)}  |  {pt('rt_delta_nn_N', i)} "
                  f"{pt('rt_delta_nn_V', i)}  {pt('noise', i) if f'{v}__pt_noise' in arr else '      -'}  |  "
                  f"{pt('delta_nn', i)}  |  {pm('rt_closure', i)}")
    print(f"within one SV class, pooled: moved / rest - 1 (%), data and network; moved = "
          f"{'V, rest = N - V' if (tags[v] & ~nom).sum() == 0 else 'V - N, rest = N'}")
    print("  conePt      SV share moved rest  SV: data          network   no SV: data       network")
    for i in range(nx):
        print(f"  {ptb[i]:5g}-{ptb[i + 1]:<5g} {arr[f'{v}__pt_sv_share_moved'][i]:9.3f} {arr[f'{v}__pt_sv_share_rest'][i]:6.3f}"
              f"   {pm('sv_delta_bin', i)}  {pt('sv_delta_nn', i)}   {pm('nosv_delta_bin', i)}  {pt('nosv_delta_nn', i)}")
if "P_nom_vs_nfsyst" in arr:
    print("\nP_nom (signed projection) / source-1 w_f projection - 1 (%), below 50 GeV:")
    print(np.array2string(100 * arr["P_nom_vs_nfsyst"][:6], precision=2, suppress_small=True))
print(f"\nwrote {a.out}/awayjet.json, awayjet.npz")
