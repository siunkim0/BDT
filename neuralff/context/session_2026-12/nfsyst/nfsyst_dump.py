"""Prompt-normalization (NF) systematic of the data fake rate: binned map vs neural fake factor, per (conePt, |eta|) cell.
venv, from the BDT root:
  python neuralff/context/session_2026-12/nfsyst/nfsyst_dump.py [--ntuples P] [--models DIR] [--tag d24] [--fr2d F] [--out D]
The models are those of run_nfsyst.sh: <models>/nff_<tag>_k<kk>_{subT,subL,ratio}.pt, k = 0.85, 1.00, 1.15 scaling the
Z-peak normalization s of the prompt MC (AN-25-154 L1466-1471). Every number is on the test split (data.event_uniform,
the split all three classifiers share) unless it says "all". Per k and cell:
  sub gate  ML subtraction sum_data (1 - 1/r) against the binned N_data - k s N_MC, tight and LNT (arXiv:2511.06972 4.1)
  analytic  retrained sum_data (1 - 1/r_k) against sum_data max(0, 1 - k / r_1) of the k = 1 subtraction models
  f         binned f_k = sum_T w / sum_L w (data +1, MC -k s w_MC), all rows and test rows; the network projection
            f_NN,k = sum w_f sigma(q) / sum w_f over the data rows (compare.ml_projection), w_f = 1 - 1/r, from the
            models retrained at k (f_nn) and from the k = 1 models carried to k analytically (f_nn_analytic, the
            quoted network systematic: the retrained one differs from it by retraining noise only)
  delta     f_k / f_1 - 1, binned and network
  --fr2d    the histogram map of fake/Tools/fakerate_data_pre.py (FR, FR_PromptUp, FR_PromptDown) against binned f_k (all):
            the U3 gate, in the cells where that script did not clip a negative subtracted yield to 0.
Writes <out>/nfsyst.json and <out>/nfsyst.npz."""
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
from neuralff.compare import binned_fr, cell_conept, ml_projection
from neuralff.fakefactor import FakeFactor

KS = {"085": 0.85, "100": 1.00, "115": 1.15}
FR2D_NAME = {"085": "FR_PromptDown", "100": "FR", "115": "FR_PromptUp"}

p = argparse.ArgumentParser()
p.add_argument("--config", default="neuralff/config/nff3_data24.yaml")
p.add_argument("--ntuples", default="fakeflavor/data/ntuples_nff24data/data_sub.parquet")
p.add_argument("--models", default="neuralff/data/models")
p.add_argument("--tag", default="d24")
p.add_argument("--fr2d", default=None)
p.add_argument("--out", default="neuralff/context/session_2026-12/nfsyst/out")
a = p.parse_args()

cfg = load_yaml(a.config)
ptb, etab = (np.asarray(cfg["binning"][k], dtype=float) for k in ("ptcorr", "abseta"))
ovf = cfg["binning"].get("overflow", "drop")
nx, ny = len(ptb) - 1, len(etab) - 1
cols = D.load(Path(a.ntuples), cfg, cfg["default_set"], extra=["isData"])
n = len(cols["isTight"])
test = D.event_uniform(cols, int(cfg["train"]["seed"])) < float(cfg["train"]["test_size"])
data, tight = np.asarray(cols["isData"]).astype(bool), np.asarray(cols["isTight"]).astype(bool)
w_raw = np.asarray(cols["weight"], dtype=np.float64)          # data +1, prompt MC -s w_MC
cp = cell_conept(cols, np.arange(n), ptb, ovf)
ix, iy = np.searchsorted(ptb, cp, side="right") - 1, np.searchsorted(etab, cols["mu_abseta"], side="right") - 1
cell = np.where((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny), ix * ny + iy, -1)
dcols = {k: v[data] for k, v in cols.items()}
d_test = np.flatnonzero(test[data])


def csum(x, m):
    m = m & (cell >= 0)
    return np.bincount(cell[m], weights=np.broadcast_to(x, (n,))[m], minlength=nx * ny).reshape(nx, ny)


def logit(kk, which):
    path = Path(a.models) / f"nff_{a.tag}_k{kk}_{which}.pt"
    return FakeFactor(path).logit(dcols).astype(np.float64) if path.exists() else None


out, arr = {"edges": {"ptcorr": ptb.tolist(), "abseta": etab.tolist()}, "k": {}}, {"ptcorr": ptb, "abseta": etab}
q1 = {s: logit("100", s) for s in ("subT", "subL", "ratio")}
have1 = all(v is not None for v in q1.values())
for kk, k in KS.items():
    w_bin = np.where(data, w_raw, k * w_raw)                    # the binned subtraction at this k
    f_all, e_all = binned_fr(dict(cols, weight=w_bin), np.arange(n), ptb, etab, ovf)
    f_te, e_te = binned_fr(dict(cols, weight=w_bin), np.flatnonzero(test), ptb, etab, ovf)
    rec, A = {}, {"f_bin_all": f_all, "f_bin_all_err": e_all, "f_bin_test": f_te, "f_bin_test_err": e_te}
    if have1:
        # The k = 1 networks carried to scale k: T_k = data_T (1 - k / r_T) and L_k likewise, so w_f,k = max(0,
        # 1 - k / r_1) and F_k = F_1 (1 - k/r_T)(1 - 1/r_L) / ((1 - 1/r_T)(1 - k/r_L)). Exact at the optimum and free
        # of retraining noise; unstable where r_T ~ 1 (k < 1 sends f_k to 1), the prompt-dominated cells above 50 GeV.
        aT, aL = (np.maximum(0., 1. - k * np.exp(-q1[s])) for s in ("subT", "subL"))
        num, den = np.exp(q1["ratio"]) * aT * -np.expm1(-q1["subL"]), -np.expm1(-q1["subT"]) * aL
        f_ana = np.divide(num, num + den, out=np.zeros(len(num)), where=num + den > 0)
        ana = np.zeros(n)
        ana[data] = np.where(tight[data], aT, aL)
        A["f_nn_analytic"], _ = ml_projection(f_ana[d_test], dict(dcols, weight=ana[data]), d_test, ptb, etab, ovf)
    qs = {s: logit(kk, s) for s in ("subT", "subL", "ratio")}
    if qs["subT"] is not None and qs["subL"] is not None:
        wf = np.zeros(n)
        wf[data] = np.where(tight[data], -np.expm1(-qs["subT"]), -np.expm1(-qs["subL"]))
        for s, side in (("subT", tight), ("subL", ~tight)):
            mt = side & test
            binned, var = csum(1., data & mt) + csum(k * w_raw, ~data & mt), csum(1., data & mt) + csum((k * w_raw) ** 2, ~data & mt)
            ml = csum(wf, data & mt)
            A[f"{s}_binned"], A[f"{s}_binned_err"], A[f"{s}_ml"] = binned, np.sqrt(var), ml
            rec[s] = {"total_ml": float(ml.sum()), "total_binned": float(binned.sum()),
                      "total_ratio": float(ml.sum() / binned.sum()),
                      "max_abs_pull": float(np.nanmax(np.abs((ml - binned) / np.where(var > 0, np.sqrt(var), np.nan)))),
                      "frac_floor": float(np.mean(wf[data & mt] < 0.01))}
            if have1 and kk != "100":
                A[f"{s}_analytic"] = csum(ana, data & mt)
                rec[s]["total_analytic"] = float(A[f"{s}_analytic"].sum())
        if qs["ratio"] is not None:
            f_nn = 1. / (1. + np.exp(-qs["ratio"]))
            A["f_nn"], A["f_nn_spread"] = ml_projection(f_nn[d_test], dict(dcols, weight=wf[data]), d_test, ptb, etab, ovf)
    out["k"][kk] = rec
    arr.update({f"k{kk}__{x}": v for x, v in A.items()})
if a.fr2d:
    import uproot
    with uproot.open(a.fr2d) as f:
        for kk in KS:
            h = f[FR2D_NAME[kk]].values()
            arr[f"k{kk}__fr2d"] = h[:nx, :ny]
            ok = (h[:nx, :ny] > 0) & np.isfinite(arr[f"k{kk}__f_bin_all"])
            r = arr[f"k{kk}__f_bin_all"][ok] / h[:nx, :ny][ok]
            out["k"][kk]["fr2d_gate"] = {"cells": int(ok.sum()), "max_rel_diff": float(np.max(np.abs(r - 1.)))}
for kk in ("085", "115"):
    for x in ("f_bin_all", "f_bin_test", "f_nn", "f_nn_analytic"):
        if f"k{kk}__{x}" in arr and f"k100__{x}" in arr:
            arr[f"k{kk}__delta_{x}"] = arr[f"k{kk}__{x}"] / arr[f"k100__{x}"] - 1.

Path(a.out).mkdir(parents=True, exist_ok=True)
np.savez(Path(a.out) / "nfsyst.npz", **arr)
Path(a.out, "nfsyst.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["k"], indent=1))
for iy_ in range(ny):
    print(f"\n|eta| {etab[iy_]:g}-{etab[iy_ + 1]:g}   conePt   f_bin(all)  delta NF-15% NF+15% (%) | f_bin(test)  "
          f"delta (%)        | f_NN(test)  delta analytic  | delta retrained")
    for ix_ in range(nx):
        g = lambda key: arr.get(key, np.full((nx, ny), np.nan))[ix_, iy_]
        print(f"  {ptb[ix_]:5g}-{ptb[ix_ + 1]:<5g}   {g('k100__f_bin_all'):.4f}   "
              f"{100 * g('k085__delta_f_bin_all'):+8.2f} {100 * g('k115__delta_f_bin_all'):+8.2f}   | "
              f"{g('k100__f_bin_test'):.4f}   {100 * g('k085__delta_f_bin_test'):+8.2f} "
              f"{100 * g('k115__delta_f_bin_test'):+8.2f} | "
              f"{g('k100__f_nn'):.4f}   {100 * g('k085__delta_f_nn_analytic'):+7.2f} "
              f"{100 * g('k115__delta_f_nn_analytic'):+7.2f} | {100 * g('k085__delta_f_nn'):+7.2f} "
              f"{100 * g('k115__delta_f_nn'):+7.2f}")
print(f"\nwrote {a.out}/nfsyst.json, nfsyst.npz")
