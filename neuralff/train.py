"""Train the ratio classifier — the fake factor itself.

    python -m neuralff.train --sample QCD_MuEnriched \
        --ntuples fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet \
        --out neuralff/data/models/nff_qcd.pt

The classifier separates tight (y=1) from loose-not-tight (y=0) muons. By the
likelihood-ratio trick the logit is

    q(x) = log [ p(x|T) N_T / p(x|L) N_L ] = log F(x),

so the fake factor is F = exp(q) and the fake rate is f = F/(1+F) = sigmoid(q).
That identity is why nothing here rebalances the classes: the class proportions
*are* the answer. It also means this is the same fit as `P(tight | loose, x)`,
read in the other variable — see fakeflavor/config/direct.yaml.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.utils import get_logger, load_yaml
from . import data as D
from . import model as M

log = get_logger("neuralff.train")


def weighted_auc(y: np.ndarray, score: np.ndarray, w: np.ndarray) -> float:
    """Weighted ROC AUC = P(score(tight) > score(loose)), ties counted as 1/2.

    Uses |w|: TTLJ_powheg is NLO and 0.30% of its rows carry a negative weight,
    which makes the ROC's false-positive rate non-monotonic and sklearn raises
    "x is neither increasing nor decreasing". AUC is a diagnostic, not part of
    the estimate, so the sign is dropped here and only here — the loss and every
    fake-rate number keep the signed weights, as the paper requires.
    """
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score, sample_weight=np.abs(w)))


def loss_fn(q: torch.Tensor, y: torch.Tensor, w: torch.Tensor,
            reg_lambda: float, q_clamp: float = 0.) -> torch.Tensor:
    """Eq. 12: weighted binary cross-entropy plus a squared-logit penalty.

    The paper writes the regularization term with a minus sign, which under
    minimization would reward exploding logits; it is applied as a penalty here.

    `q_clamp` bounds the logit inside the BCE, and is needed only when the
    weights are SIGNED — the data arm, where prompt MC enters at -scale*w_MC.
    With mixed signs the objective is no longer convex: wherever a neighbourhood
    of feature space has a negative net weight for one class, the minimizer is
    q -> -/+ inf and the loss is unbounded below. Measured on the 2016 data arm,
    `sv3` reached train loss -3.3e7 by epoch 17 while the validation loss ran to
    +3.6e7; early stopping kept an unconverged epoch-3 model closing at 0.766.

    Clamping does not move the optimum. The stationary point of the weighted BCE
    is sigma(q) = sum(w y)/sum(w), the prompt-subtracted fake rate, and at
    f ~ 0.15 that is q ~ -1.7 — far inside any sane bound. What it removes is the
    escape route: outside +-q_clamp the gradient is zero, so a region that wants
    to run away simply stops there instead of dragging the whole fit with it.

    0 (the default) disables it, so every MC arm trains exactly as before.
    """
    if q_clamp:
        q = q.clamp(-q_clamp, q_clamp)
    bce = F.binary_cross_entropy_with_logits(q, y, weight=w, reduction="sum")
    denom = w.sum()
    out = bce / denom
    if reg_lambda:
        out = out + reg_lambda * (w * q.pow(2)).sum() / denom
    return out


@torch.no_grad()
def evaluate(net, xn, xc, y, w, reg_lambda, batch=65536, q_clamp=0.):
    net.eval()
    qs = []
    for i in range(0, len(y), batch):
        qs.append(net(xn[i:i + batch], xc[i:i + batch]))
    q = torch.cat(qs)
    return loss_fn(q, y, w, reg_lambda, q_clamp).item(), q


# ---- the per-flavour closure penalty ---------------------------------------
#
# The weighted BCE's stationary point is sum(w f) = sum(w isTight) over ALL
# rows, so the INCLUSIVE closure is ~1 by construction. Split by the fake's true
# jet flavour it is not: `sv3pr` on held-out QCD gives b 1.002 / c 1.227 /
# uds 0.697 / g 0.626 / jet-less 1.013 behind an inclusive 1.014. Flavour is not
# an input, so f(x) = P(tight|x) is a mixture-average over flavours and CANNOT
# close per flavour by itself. The two goals are genuinely incompatible while
# flavour is latent, and this penalty buys per-flavour closure by GIVING UP
# pointwise optimality. That trade is the point: a fake rate that closes per
# flavour closes for any sample differing from QCD only in flavour MIX, which is
# what a sample-bias-free fake rate has to be.
#
# Restricted to b and c in practice, for two independent measured reasons:
#   1. only b and c have a SAMPLE-INDEPENDENT residual bias -- QCD -> ttbar
#      pulls 0.6 and 0.3 sigma against uds 7.1, g 20.1, jet-less 16.9
#      (context/xfer_flavour.py). A constraint that does not transfer is worse
#      than no constraint.
#   2. only b and c have the statistics. Fail-side N_eff per 1024-row batch:
#      b 91, c 42, uds 4.0, g 4.2, jet-less 2.1.
#
# TWO FORMS, and they are NOT interchangeable -- measured on sv3pr's test split,
# c is 1.131 in the rate form and 1.227 in the matrix form:
#
#   rate    sum_g(w f) / sum_g(w isTight)
#           The per-flavour generalization of what the BCE already enforces
#           globally. Bounded in [0,1], no exp, no clamp, low variance. The
#           phase the fit is STEERED with.
#   matrix  sum_{g,fail}(w F) / sum_{g,tight}(w),  F = f/(1-f) clamped as
#           bkg.cc clamps it. Exactly closure_root.by_flavour_sums, i.e. the
#           number the flavour-split figures report. F is convex in f, so this
#           sum is dominated by the high-f tail and carries shape information
#           the rate form averages away. The phase the fit FINISHES in, so the
#           model ends tuned on the quantity it will be judged by.
#
# Known failure mode, and the reason `all` is an allowed category. If x carried
# NO b/c information the only lever would be a global rescale of F, and
# minimizing (1.002s-1)^2 + (1.227s-1)^2 gives s = 0.888 -- b 0.890, c 1.090,
# which the objective scores as an improvement while wrecking the category that
# was already right. The BCE resists it (a global rescale moves the inclusive
# closure to 0.90) but at large lambda it would lose. Adding `all` to the
# penalised set pins the inclusive explicitly, so the penalty degrades
# gracefully instead of trading b for c. b, c AND the inclusive are logged every
# epoch for exactly this reason; read b before reading c.
FLAVOUR_FORMS = ("rate", "matrix")


def flavour_cats(spec: str) -> list[str]:
    """Validate a "b,c" / "all,b,c" category list against closure_root's table.

    The codes come from closure_root.BYFLAV_CATS rather than being re-spelled
    here, so the training penalty and the closure figures can never disagree
    about what "c" means. closure_root is ROOT-free at import time (it imports
    ROOT inside the drawing functions), so this costs nothing in the venv.
    `all` is a pseudo-category: every row, no flavour mask.
    """
    known = {n for c, n in __flav_cats__() if c != -9} | {"all"}
    out = []
    for n in [s.strip() for s in spec.split(",") if s.strip()]:
        if n not in known:
            raise SystemExit(f"--flavour-closure: unknown category {n!r}; "
                             f"known: {', '.join(sorted(known))}")
        if n in out:
            raise SystemExit(f"--flavour-closure: {n!r} given twice")
        out.append(n)
    if not out:
        raise SystemExit("--flavour-closure was given no categories")
    return out


def __flav_cats__():
    """closure_root's (code, name) table — the one definition of the codes."""
    from .closure_root import BYFLAV_CATS
    return BYFLAV_CATS


def flavour_code(name: str) -> int:
    return {n: c for c, n in __flav_cats__()}[name]


def flavour_ratios(q, w, y, flav, cats) -> dict:
    """EXACT per-category closure in both forms, over the rows given.

    No EMA and no minibatch approximation: computed the way
    closure_root.by_flavour_sums computes it. This is what the epoch log, the
    validation objective, the EMA re-seed and the .meta.json all quote; the
    training-time estimator below is an approximation of THIS and is checked
    against it every epoch.
    """
    from fakeflavor.closure import FR_CLAMP_HI, FR_CLAMP_LO
    q = np.asarray(q, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    f = 1.0 / (1.0 + np.exp(-q))
    fc = np.clip(f, FR_CLAMP_LO, FR_CLAMP_HI)
    bigf = fc / (1.0 - fc)
    tight = np.asarray(y) > 0.5
    flav = np.asarray(flav)
    out = {}
    for name in cats:
        m = np.ones(len(w), bool) if name == "all" else flav == flavour_code(name)
        t = w[m & tight].sum()
        if t <= 0:
            continue
        out[name] = {"truth": float(t),
                     "rate": float((w[m] * f[m]).sum() / t),
                     "matrix": float((w[m & ~tight] * bigf[m & ~tight]).sum() / t)}
    return out


class FlavourClosure:
    """Minibatch estimator for a constraint on sums over the WHOLE train split.

    A 1024-row batch holds ~42 effective c fail rows against QCD weights that
    span nine decades, so one batch estimates R_c to ~19% -- the same size as
    the 22.7% bias being removed. Optimizing a squared function of that estimate
    directly is not merely noisy, it is BIASED: E[grad (S/T-1)^2] carries a
    Cov(S, grad S) term that rewards shrinking F on whichever few rows happen to
    carry the batch's largest weights. So the value and the gradient are taken
    from different places:

        R_hat = stop_grad(A - S) + S      value A, gradient grad S

    A   an exact full-train-split sum, recomputed at every epoch boundary and
        then tracked within the epoch by an EMA of unbiased batch estimates.
        Only the VALUE sets the fixed point, so only the value has to be
        unbiased.
    S   Horvitz-Thompson: batch sum x (N_train / |batch|). `perm` is a
        without-replacement shuffle of the train indices, so a batch is a simple
        random sample and E[batch sum] = (|batch|/N_train) x full sum EXACTLY.
        The scale is one scalar for every category -- deliberately NOT the
        self-normalizing sum(w_batch,g) ratio, which is a Hajek estimator
        carrying an O(1/N_eff) ~ 4% bias on c and would move the fixed point by
        more than the effect being measured.

    Everything stays on the GPU and the hot path adds no `.item()`: the
    categories are one `index_add_` scatter, and an empty category in a batch is
    handled with torch.where rather than a Python branch.
    """

    def __init__(self, flav, y, w, train_idx, cats, device, ema_steps=1000):
        self.has_all = "all" in cats
        self.flav_names = [n for n in cats if n != "all"]
        self.nflav = len(self.flav_names)
        # CANONICAL ORDER, and it is load-bearing: the scatter fills the flavour
        # slots in `flav_names` order and `all` is appended after, so `truth`,
        # `ema` and the per-category weight vector must all be built in exactly
        # this order and not in the order the user typed --flavour-closure.
        self.names = self.flav_names + (["all"] if self.has_all else [])
        if ema_steps < 1:
            raise SystemExit("--flavour-ema-steps must be >= 1")
        self.decay = 1.0 - 1.0 / float(ema_steps)
        self.n_train = int(len(train_idx))
        self.device = device

        flav = np.asarray(flav)
        w64 = np.asarray(w, dtype=np.float64)
        tight = np.asarray(y) > 0.5
        # grp[i] = slot of row i among the flavour categories, else the dump
        # slot `nflav`, which index_add_ writes to and nothing reads.
        grp = np.full(len(flav), self.nflav, dtype=np.int64)
        truth, self.const = [], {}
        for k, name in enumerate(self.flav_names):
            m = flav == flavour_code(name)
            grp[m] = k
            sel = train_idx[m[train_idx]]
            truth.append(self._const(name, sel, w64, tight))
        if self.has_all:
            truth.append(self._const("all", train_idx, w64, tight))
        self.grp = torch.from_numpy(grp).to(device)
        self.truth = torch.tensor(truth, dtype=torch.float64, device=device)
        self.ema = None

    def _const(self, name, sel, w64, tight) -> float:
        if len(sel) == 0:
            raise SystemExit(f"--flavour-closure: no TRAINING rows in category "
                             f"{name!r}")
        t = float(w64[sel][tight[sel]].sum())
        if t <= 0:
            raise SystemExit(f"--flavour-closure: category {name!r} has no tight "
                             f"weight in the training split (truth = {t})")
        self.const[name] = {"n_train": int(len(sel)), "truth": t,
                            "w_all": float(w64[sel].sum()),
                            "w_fail": float(w64[sel][~tight[sel]].sum())}
        return t

    def reset(self) -> None:
        """Forget the EMA, so the next `seed` reports no drift.

        Called at every objective change. The two forms estimate DIFFERENT
        quantities, so an EMA carried across that boundary would be a precise
        value of the wrong one, and the drift printed against it would be a
        meaningless number that looks like a diagnostic.
        """
        self.ema = None

    def seed(self, ratios: dict, form: str) -> dict:
        """Re-anchor the EMA on exact full-train-split values.

        Called at every epoch boundary and at every form switch. Returns the
        drift the EMA had accumulated since the last anchor, {name: ema/exact-1},
        which is the estimator's own health check: if it is not small, either
        the EMA window is mis-sized or a scale factor is wrong, and nothing
        downstream of the penalty means anything.
        """
        drift = {}
        if self.ema is not None:
            prev = (self.ema / self.truth).tolist()
            for k, n in enumerate(self.names):
                if n in ratios and ratios[n][form] != 0:
                    drift[n] = prev[k] / ratios[n][form] - 1.0
        self.ema = torch.tensor(
            [ratios[n][form] * self.const[n]["truth"] for n in self.names],
            dtype=torch.float64, device=self.device)
        return drift

    def penalty(self, q, y, w, j, form, weights):
        """sum_cat c_cat (R_hat/truth - 1)^2 for one minibatch, as a tensor."""
        from fakeflavor.closure import FR_CLAMP_HI, FR_CLAMP_LO
        contributes = (y < 0.5) if form == "matrix" else torch.ones_like(y,
                                                                        dtype=torch.bool)
        if form == "matrix":
            f = torch.sigmoid(q).clamp(FR_CLAMP_LO, FR_CLAMP_HI)
            row = w * (f / (1.0 - f)) * contributes
        else:
            row = w * torch.sigmoid(q)
        g = self.grp[j]
        z = torch.zeros(self.nflav + 1, dtype=row.dtype, device=row.device)
        v = z.clone().index_add_(0, g, row)[:self.nflav]
        # Row COUNT per category, so a category absent from this batch keeps its
        # last good EMA instead of being pulled toward zero. Impossible for b/c
        # at batch 1024 (62% and 27% of rows), mandatory for a thin one such as
        # pileup (0.35% -> absent in ~3% of batches).
        cnt = z.clone().index_add_(
            0, g, contributes.to(row.dtype))[:self.nflav]
        if self.has_all:
            v = torch.cat([v, row.sum().reshape(1)])
            cnt = torch.cat([cnt, contributes.sum().to(row.dtype).reshape(1)])
        s = v.double() * (self.n_train / len(j))        # Horvitz-Thompson
        # Value from the anchored EMA, gradient from this batch. A dead category
        # has s == 0 with zero gradient, so `r` correctly falls back to the EMA.
        r = (self.ema + (s - s.detach())) / self.truth
        live = cnt.double() > 0
        self.ema = torch.where(
            live, self.decay * self.ema + (1.0 - self.decay) * s.detach(),
            self.ema)
        return (weights * (r - 1.0) ** 2).sum()


def independent_probe(args):
    """Controlled XGBoost comparison, launched only on the training machine.

    The saved network fixes row splits, clipping, imputation and categorical
    information. No class balancing: the tight fraction is the target. The
    optional b/c classifier is an MC information probe, not a fake factor.
    --probe-prepare-only validates the full design without fitting anything.
    """
    import hashlib
    import xgboost as xgb
    from sklearn.metrics import log_loss
    from .fakefactor import FakeFactor
    from .deck_figs import _cc_native, _cc_ratio, clamped_fake_factor

    if args.sample or args.feature_set or args.reg_lambda is not None or args.epochs is not None:
        raise ValueError("Probe uses the reference bundle; omit neural training overrides")
    torch.set_num_threads(args.probe_threads)
    refpath = Path(args.probe_reference)
    ff = FakeFactor(refpath, device="cpu")
    extras = [s.strip() for s in args.probe_extra.split(",") if s.strip()]
    if len(extras) != len(set(extras)) or set(extras) & set(ff.enc.numerical + ff.enc.categorical):
        raise ValueError("Extra features must be unique and absent from the reference inputs")
    if set(extras) & {"flavor", "flavor_fine", "genflavor", "isTight", "isPrompt", "weight", "era"}:
        raise ValueError("Labels, weights and existing categories cannot be extra observables")
    cols = D.load(Path(args.ntuples), ff.cfg, ff.feature_set, extra=["flavor", "sv_n"]+extras)
    n = len(cols["weight"])
    if n != json.loads(refpath.with_suffix(".meta.json").read_text())["n_rows"]:
        raise ValueError("Parquet row count differs from reference bundle")
    if not np.array_equal(np.sort(np.concatenate(list(ff.splits.values()))), np.arange(n)):
        raise ValueError("Reference splits do not partition the parquet")
    w = np.asarray(cols["weight"], float)
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("This independent probability probe supports nonnegative QCD weights only")
    splits = {k: np.array(v, copy=True) for k, v in ff.splits.items()}
    if args.probe_target == "bc":
        splits = {k: v[np.isin(cols["flavor"][v], [0, 1])] for k, v in splits.items()}
        y = (cols["flavor"] == 1).astype(np.float32)
    else:
        y = cols["isTight"].astype(np.float32)
    xn, xc = D.encode(cols, ff.enc)
    blocks, names = [xn], list(ff.enc.numerical)
    # One-hot rather than ordered era integers; exactly the same information.
    for j, (name, size) in enumerate(zip(ff.enc.categorical, ff.enc.cat_sizes)):
        blocks.append(np.eye(size, dtype=np.float32)[xc[:, j]])
        names.extend(f"{name}__level{i}" for i in range(size))
    extra_encoding = {}
    for name in extras:
        a = np.asarray(D.column(cols, name), float)
        finite = np.isfinite(a[splits["train"]])
        if not finite.any():
            raise ValueError(f"{name} has no finite training values")
        lo, hi = np.quantile(a[splits["train"]][finite], [.0001, .9999])
        a = np.clip(a, lo, hi)
        blocks.append(a.astype(np.float32)[:, None])  # native missing branch; no label involved
        names.append(name)
        extra_encoding[name] = dict(lo=float(lo), hi=float(hi), missing="native NaN branch")
    X = np.column_stack(blocks).astype(np.float32)
    del blocks, xn, xc
    mean_weight = float(w[splits["train"]].mean())
    if mean_weight <= 0:
        raise ValueError("Training sample has zero total weight")
    scaled = (w/mean_weight).astype(np.float32)
    params = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                  device=args.probe_device, nthread=args.probe_threads, max_depth=args.probe_depth,
                  eta=.05, min_child_weight=100, reg_lambda=1., reg_alpha=0.,
                  subsample=1., colsample_bytree=1., seed=42,
                  base_score=float(np.average(y[splits["train"]], weights=w[splits["train"]])))
    out = Path(args.out)
    if out.suffix != ".ubj":
        raise ValueError("Independent probe --out must end in .ubj (not a neural .pt bundle)")
    report_path = out.with_suffix(".probe.json")
    if not args.probe_prepare_only and (out.exists() or report_path.exists()):
        raise FileExistsError(f"Probe output already exists: {out}; choose a new output name")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "prepared_not_trained", "reference": str(refpath.resolve()),
              "reference_sha256": hashlib.sha256(refpath.read_bytes()).hexdigest(),
              "parquet": str(Path(args.ntuples).resolve()), "parquet_rows": n,
              "target": args.probe_target, "reference_encoding": ff.enc.to_json(),
              "extra_encoding": extra_encoding, "features": names, "xgboost_version": xgb.__version__,
              "engineered_definitions": {k: {"columns": D.ENGINEERED_FEATURES[k][0],
                                             "definition": D.ENGINEERED_FEATURES[k][1]}
                                         for k in extras if k in D.ENGINEERED_FEATURES},
              "parameters": params, "rounds": args.probe_rounds, "early_stopping_rounds": 100,
              "weight_scale": mean_weight,
              "splits": {k: {"rows": len(v), "index_sha256": hashlib.sha256(v.tobytes()).hexdigest(),
                              "sumw": float(w[v].sum()), "positive_fraction": float(np.average(y[v], weights=w[v]))}
                         for k, v in splits.items()},
              "limits": ["Reference row ordering is assumed unchanged; original row fingerprints are unavailable.",
                         "Early stopping uses weighted validation logloss only; no test-label model selection.",
                         "Flavour is a diagnostic target/subgroup, never a tight-predictor input.",
                         "Base encoding/splits match the net; learner capacity and regularization differ.",
                         "No class balancing. Native flavour proportions retained.",
                         "Closure errors condition on the fitted models; MC muon-row statistics only.",
                         "Extra-feature results alone do not establish WP safety or cross-process transport."]}
    if args.probe_prepare_only:
        # Also validate feature names and the installed XGBoost matrix API.
        check = xgb.DMatrix(X[splits["train"][:100]], feature_names=names, nthread=args.probe_threads)
        assert check.num_col() == len(names)
        out.with_suffix(".prepared.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        log.info("Prepared %s (%s, %d inputs), no training started", out, args.probe_target, len(names))
        return
    mats = {k: xgb.DMatrix(X[v], label=y[v], weight=scaled[v], feature_names=names,
                           nthread=args.probe_threads) for k, v in splits.items() if k != "test"}
    history = {}
    booster = xgb.train(params, mats["train"], num_boost_round=args.probe_rounds,
                        evals=[(mats["train"], "train"), (mats["val"], "val")],
                        early_stopping_rounds=100, evals_result=history, verbose_eval=25)
    end = booster.best_iteration+1
    booster = booster[:end]  # saved model and every prediction use the validation-best iteration
    booster.save_model(out)
    report.update(status="trained", best_iteration=end-1, history=history, evaluation={})
    archive = {}
    for split in ("val", "test"):
        idx = splits[split]
        matrix = mats[split] if split in mats else xgb.DMatrix(X[idx], feature_names=names,
                                                               nthread=args.probe_threads)
        f = booster.predict(matrix)
        metric = {"logloss": float(log_loss(y[idx], f, sample_weight=w[idx], labels=[0, 1])),
                  "auc": weighted_auc(y[idx], f, w[idx]), "regions": {}}
        for key, values in (("index", idx), ("prediction", f), ("weight", w[idx]),
                            ("isTight", cols["isTight"][idx]), ("flavor", cols["flavor"][idx]),
                            ("sv_n", cols["sv_n"][idx])):
            archive[f"{split}_{key}"] = values
        reference = ff.fake_rate({k: v[idx] for k, v in cols.items()}) if args.probe_target == "tight" else None
        if reference is not None:
            archive[f"{split}_reference"] = reference
            metric["reference_logloss"] = float(log_loss(y[idx], reference, sample_weight=w[idx], labels=[0, 1]))
        for region, mask in (("all", np.ones(len(idx), bool)), ("noSV", cols["sv_n"][idx] == 0),
                             ("hasSV", cols["sv_n"][idx] > 0)):
            if args.probe_target == "bc":
                metric["regions"][region] = {"auc": weighted_auc(y[idx][mask], f[mask], w[idx][mask]),
                    "logloss": float(log_loss(y[idx][mask], f[mask], sample_weight=w[idx][mask], labels=[0, 1]))}
                continue
            metric["regions"][region] = {}
            for cat, code in (("all", None), ("b", 0), ("c", 1)):
                keep = mask & (True if code is None else cols["flavor"][idx] == code)
                ww, tt = w[idx][keep], cols["isTight"][idx][keep].astype(bool)
                Fnew, _ = clamped_fake_factor(f[keep])
                Fref, _ = clamped_fake_factor(reference[keep])
                diff = ww[~tt]*(Fnew[~tt]-Fref[~tt])
                metric["regions"][region][cat] = {"probe": _cc_native(ww, tt, f[keep]),
                    "reference": _cc_native(ww, tt, reference[keep]),
                    "paired_closure_shift": _cc_ratio(diff.sum(), ww[tt].sum(),
                                                       np.square(diff).sum(), np.square(ww[tt]).sum())}
        report["evaluation"][split] = metric
    np.savez_compressed(out.with_suffix(".predictions.npz"), **archive)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    log.info("Independent probe complete: %s", report_path)


def data_arm(cfg: dict, args) -> dict:
    """Rows, label and head of one classifier of the data arm (arXiv:2511.06972 Fig. 3, Eqs. 15-18).

    The parquet is a data_sub one: data rows at w = +1, prompt-MC rows at w = -s*w_MC (fakeflavor/skim.py).
    - subT / subL: the tight / LNT rows, relabelled data (y=1) vs prompt MC (y=0). The soft-abs head keeps q >= 0,
      so r = exp(q) >= 1 and the data weight 1 - 1/r is never negative.
    - ratio with --sub-models: the data rows only, tight vs LNT, weighted in `data_arm_weights`.
    The split must be the event-key hash, so an event is held out for all three classifiers alike.
    """
    if cfg["train"].get("split") != "hash":
        raise SystemExit("the data arm needs train.split: hash (data.event_uniform)")
    if cfg.get("label"):
        raise SystemExit("the data arm sets the label itself; the config must have no label: block")
    sel = [list(c) for c in (cfg.get("select") or {}).get("all", [])]
    cfg = dict(cfg)
    if args.target in ("subT", "subL"):
        if args.sub_models or args.prompt_scale is None:
            raise SystemExit(f"--target {args.target} takes --prompt-scale and no --sub-models")
        sel.append(["isTight", "==", 1 if args.target == "subT" else 0])
        cfg["label"] = {"all": [["isData", "==", 1]]}
        cfg["model"] = dict(cfg["model"], head="softabs")
        cfg["train"] = dict(cfg["train"], target=args.target, prompt_scale=float(args.prompt_scale))
    else:
        if not args.sub_models or args.prompt_scale is not None:
            raise SystemExit("the ratio classifier on data takes --sub-models and no --prompt-scale "
                             "(the scale is in the subtraction models)")
        sel.append(["isData", "==", 1])
        cfg["train"] = dict(cfg["train"], target="ratio", sub_models=args.sub_models.split(","))
    cfg["select"] = {"all": sel}
    return cfg


def data_arm_weights(cols: dict, w: np.ndarray, cfg: dict, args) -> np.ndarray:
    """Training weights of the data arm; any other arm gets `w` back unchanged.

    subT / subL: prompt-MC rows at -k * weight = k * s * w_MC. ratio: data rows at 1 - 1/r = 1 - exp(-q) of the
    subT (tight rows) or subL (LNT rows) bundle, Eq. 16.
    """
    target = cfg["train"].get("target")
    if target in ("subT", "subL"):
        k = float(cfg["train"]["prompt_scale"])
        data = np.asarray(cols["isData"]).astype(bool)
        if not np.all(w[data] == 1.):
            raise SystemExit("data rows must carry weight 1 (fake.cc does not weight data)")
        w = np.where(data, w, -k * w)
        log.info("%s, k = %g: data %d rows sum(w) %.6g | prompt MC %d rows sum(k s w) %.6g (%.2f%% of rows "
                 "negative) | data / MC = %.4f", target, k, data.sum(), w[data].sum(), (~data).sum(),
                 w[~data].sum(), 100. * np.mean(w[~data] < 0), w[data].sum() / w[~data].sum())
        return w
    if target == "ratio":
        from .fakefactor import FakeFactor
        paths = cfg["train"]["sub_models"]
        if len(paths) != 2:
            raise SystemExit("--sub-models takes 'T.pt,L.pt'")
        b_t, b_l = FakeFactor(paths[0]), FakeFactor(paths[1])
        for b, want, path in ((b_t, "subT", paths[0]), (b_l, "subL", paths[1])):
            bt = b.cfg["train"]
            if bt.get("target") != want:
                raise SystemExit(f"{path} is a {bt.get('target')} bundle, not {want}")
            if any(bt.get(x) != cfg["train"].get(x) for x in ("split", "seed", "test_size", "val_size")):
                raise SystemExit(f"{path} was split differently from this config: its held-out events "
                                 "would not be this classifier's")
        if b_t.cfg["train"]["prompt_scale"] != b_l.cfg["train"]["prompt_scale"]:
            raise SystemExit("the two subtraction bundles have different --prompt-scale")
        cfg["train"]["prompt_scale"] = b_t.cfg["train"]["prompt_scale"]
        tight = np.asarray(cols["isTight"]).astype(bool)
        q = np.where(tight, b_t.logit(cols), b_l.logit(cols)).astype(np.float64)
        wf = -np.expm1(-q)
        log.info("ratio on data, k = %g: mean 1 - 1/r  tight %.4f  LNT %.4f | rows with 1 - 1/r < 0.01: tight "
                 "%.2f%%  LNT %.2f%%", cfg["train"]["prompt_scale"], wf[tight].mean(), wf[~tight].mean(),
                 100. * np.mean(wf[tight] < 0.01), 100. * np.mean(wf[~tight] < 0.01))
        return w * wf
    return w


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="neuralff/config/nff.yaml")
    p.add_argument("--ntuples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe-reference", default=None,
                   help="independent XGBoost diagnostic with this neural bundle's exact inputs/splits")
    p.add_argument("--probe-target", choices=("tight", "bc"), default="tight")
    p.add_argument("--probe-extra", default="", help="comma-separated additional observables; empty = exact base information")
    p.add_argument("--probe-depth", type=int, default=6)
    p.add_argument("--probe-rounds", type=int, default=2000)
    p.add_argument("--probe-threads", type=int, default=4)
    p.add_argument("--probe-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--probe-prepare-only", action="store_true",
                   help="load/validate probe inputs and write its manifest WITHOUT fitting")
    p.add_argument("--sample", default=None,
                   help="keep only this `sample` value (the parquets are already "
                        "per-sample, so this is a guard, not a selection)")
    p.add_argument("--feature-set", default=None,
                   help="named set from config.feature_sets (default: "
                        "config.default_set). 'paper5' uses conePt, the axis the "
                        "reference map is binned in; 'paper5_rawpt' uses raw "
                        "mu_pt and is the WP-free control.")
    p.add_argument("--select", action="append", default=[], metavar="'COL OP VAL'",
                   help="an extra row of the config's select: block (repeatable), e.g. 'ev_hasAway60 == 1': an offline "
                        "cut on the parquet, such as an away-jet variation of the measurement region")
    p.add_argument("--subsample", type=lambda s: tuple(float(x) for x in s.split(":")) if ":" in s else (0., float(s)),
                   default=None, metavar="FRAC|LO:HI",
                   help="keep the events whose event-key hash, independent of the split's (data.event_uniform at "
                        "seed + 1), is below FRAC or in [LO, HI): a random share of the events, disjoint for disjoint "
                        "ranges, the same events in every classifier of the data arm")
    p.add_argument("--epochs", type=int, default=None, help="override config")
    p.add_argument("--batch-size", type=int, default=None, help="override train.batch_size")
    # ---- the data arm (arXiv:2511.06972 Fig. 3) on a data_sub parquet: data at w = +1, prompt MC at -s*w_MC
    p.add_argument("--target", choices=("ratio", "subT", "subL"), default="ratio",
                   help="ratio: tight vs LNT (the fake factor). subT / subL: data (y=1) vs prompt MC (y=0) on the "
                        "tight / LNT rows, soft-abs head, so r = exp(q) >= 1 is the data / MC ratio")
    p.add_argument("--prompt-scale", type=float, default=None,
                   help="subT / subL: prompt-MC rows enter at weight -k * weight = k * s * w_MC, so k scales the "
                        "Z-peak normalization s (1 = nominal; 0.85 / 1.15 = the AN-25-154 prompt-norm variation)")
    p.add_argument("--sub-models", default=None,
                   help="ratio on data: 'T.pt,L.pt', the subT and subL bundles. Keeps the data rows and weights "
                        "each by 1 - 1/r_T (tight) or 1 - 1/r_L (LNT), Eq. 16")
    p.add_argument("--reg-lambda", type=float, default=None,
                   help="override train.reg_lambda. The paper's 0.01 shrinks |q| "
                        "toward 0, i.e. f toward 0.5, which biases a fake rate "
                        "that sits at ~0.26 upward; 0 is the unbiased setting.")
    # ---- per-flavour closure penalty. CLI ONLY, and deliberately not in
    # nff.yaml: the `reg_lambda: 0.01` default is already a standing lesson in
    # what a YAML default nobody passes costs (every arm in the study was in
    # fact trained at 0). The CATEGORY LIST is the on/off switch, not lambda,
    # so `--flavour-closure b,c --flavour-lambda 0` is a valid "machinery on,
    # zero effect" reproducibility gate.
    p.add_argument("--flavour-closure", default="",
                   help="comma list from all,b,c,uds,g,pileup,jetless. Empty "
                        "(default) disables the feature entirely and every "
                        "existing arm trains bit-for-bit as before.")
    p.add_argument("--flavour-lambda", type=float, default=1.0,
                   help="penalty coefficient. BCE is ~0.44 and the penalty "
                        "starts at 0.0332 (matrix) / 0.0156 (rate) on sv3pr, so "
                        "1 is a few-percent nudge and 10 is comparable to the BCE.")
    p.add_argument("--flavour-weights", default="",
                   help="per-category weights, e.g. 'all=10,b=1,c=1'. Default 1 "
                        "each. This is where b is protected: see the global-"
                        "rescale failure mode in the module comment.")
    p.add_argument("--flavour-warmup", type=int, default=10,
                   help="epochs at lambda=0 before the penalty engages. The EMA "
                        "still tracks, so it is anchored when lambda arrives. "
                        "10 because the model moves fastest in the first few "
                        "epochs (train loss 0.489 -> 0.468 over epoch 0 alone) "
                        "and a constraint applied there steers the basin, not "
                        "the solution; sv3pr's best epoch was 61, so it is cheap.")
    p.add_argument("--flavour-switch", type=float, default=0.6,
                   help="fraction of --epochs after which the penalty changes "
                        "from the RATE form to the MATRIX form. 1.0 = rate only, "
                        "0.0 = matrix only.")
    p.add_argument("--flavour-ema-steps", type=int, default=500,
                   help="EMA window in optimizer steps, re-anchored exactly at "
                        "every epoch boundary. The window trades NOISE against "
                        "LAG and lag is the dangerous one: it is a bias on the "
                        "penalty's value, which is what sets the fixed point. "
                        "Measured on a frozen model, 2000 steps gives 0.2%% "
                        "noise; measured on a MOVING one it lagged the exact "
                        "value by 17%% across the fastest epoch of training. "
                        "500 steps (7.5%% of an epoch) costs ~0.5%% noise, which "
                        "averages out, and cuts the lag ~4x, which does not.")
    args = p.parse_args()

    if args.probe_reference:
        independent_probe(args)
        return
    if args.probe_prepare_only or args.probe_extra or args.probe_target != "tight":
        raise SystemExit("Probe options require --probe-reference")

    cfg = load_yaml(args.config)
    if args.select:
        rows = [(c, o, float(v)) for c, o, v in (s.split() for s in args.select)]
        cfg["select"] = {"all": [list(r) for r in (cfg.get("select") or {}).get("all", [])] + [list(r) for r in rows]}
    if args.target != "ratio" or args.sub_models or args.prompt_scale is not None:
        cfg = data_arm(cfg, args)
    tcfg = cfg["train"]
    seed = int(tcfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    fcats = flavour_cats(args.flavour_closure) if args.flavour_closure else []
    fset, _ = D.feature_spec(cfg, args.feature_set)
    log.info("Feature set: %s", fset)
    # `extra` is passed ONLY when the penalty is on, and even then it cannot
    # perturb anything: fit_encoding reads fcfg["numerical"]/["categorical"],
    # encode reads enc, make_splits reads meta_columns. It just adds a key to
    # the returned dict -- the mechanism independent_probe already relies on.
    cols = D.load(Path(args.ntuples), cfg, fset,
                  extra=["flavor"] if fcats else None)
    if args.sample:
        keep = cols["sample"] == args.sample
        if not keep.all():
            log.info("Keeping %d/%d rows with sample == %s",
                     keep.sum(), len(keep), args.sample)
            cols = {k: v[keep] for k, v in cols.items()}
    if args.subsample is not None:
        u = D.event_uniform(cols, seed + 1)
        keep = (u >= args.subsample[0]) & (u < args.subsample[1])
        log.info("Keeping %d/%d rows: the events with hash in [%.3g, %.3g) (event hash at seed %d)",
                 keep.sum(), len(keep), *args.subsample, seed + 1)
        cols = {k: v[keep] for k, v in cols.items()}

    splits = D.make_splits(cols, cfg)
    train_mask = np.zeros(len(cols["isTight"]), dtype=bool)
    train_mask[splits["train"]] = True

    enc = D.fit_encoding(cols, cfg, train_mask, fset)
    Xn, Xc = D.encode(cols, enc)
    y = np.asarray(cols["isTight"]).astype(np.float32)
    w = data_arm_weights(cols, np.asarray(cols["weight"], dtype=np.float64), cfg, args)

    # Global rescale only. It cancels in the ratio (and in the BCE optimum) but
    # keeps the loss and its gradients at O(1) so the paper's learning rate means
    # the same thing here as there. QCD pT-bin weights span many decades.
    w_scale = w[splits["train"]].mean()
    w = (w / w_scale).astype(np.float32)
    log.info("Weights rescaled by 1/%.6g (train mean -> 1)", w_scale)

    for name, idx in splits.items():
        ww, yy = w[idx], y[idx]
        log.info("  %-5s: sum(w)=%.4g  tight frac (weighted)=%.4f",
                 name, ww.sum(), (ww * yy).sum() / ww.sum())

    device = torch.device(tcfg.get("device", "cuda")
                          if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ---- flavour penalty: guards, then the constants -----------------------
    flav = None
    if fcats:
        # Signed weights and this penalty are mutually exclusive arms. The
        # signed ones are the data arm (prompt subtraction) and NLO ttbar;
        # neither carries a usable gen `flavor` label, and a category whose
        # truth sum can approach zero has no well-defined ratio to constrain.
        # Raise rather than silently falling back to |w|, so the estimator stays
        # definitionally identical to closure_root.by_flavour_sums.
        if not np.isfinite(w).all() or np.any(w < 0):
            raise SystemExit("--flavour-closure needs non-negative finite "
                             "weights; this parquet has signed ones")
        if float(tcfg.get("q_clamp", 0.) or 0.):
            raise SystemExit("--flavour-closure and train.q_clamp target "
                             "mutually exclusive arms (q_clamp exists for the "
                             "signed-weight data arm)")
        if "flavor" in enc.numerical + enc.categorical:
            raise SystemExit("`flavor` is a grouping variable, never an input — "
                             "it is unknown on data and the model could not be "
                             "deployed")
        flav = np.asarray(cols["flavor"])
    t_xn = torch.from_numpy(Xn).to(device)
    t_xc = torch.from_numpy(Xc).to(device)
    t_y = torch.from_numpy(y).to(device)
    t_w = torch.from_numpy(w).to(device)

    i_tr = torch.from_numpy(splits["train"]).to(device)
    i_va = torch.from_numpy(splits["val"]).to(device)

    net = M.build(cfg, n_numerical=len(enc.numerical),
                  cat_sizes=enc.cat_sizes).to(device)
    n_par = sum(p.numel() for p in net.parameters())
    log.info("Model: %d parameters, cat sizes %s", n_par, enc.cat_sizes)

    opt = torch.optim.AdamW(net.parameters(), lr=float(tcfg["lr"]),
                            weight_decay=float(tcfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=int(tcfg["lr_patience"]))
    reg = float(args.reg_lambda if args.reg_lambda is not None
                else tcfg["reg_lambda"])
    qclamp = float(tcfg.get("q_clamp", 0.) or 0.)
    if qclamp:
        log.info("Clamping the logit to +-%.1f inside the loss (signed weights)",
                 qclamp)
    batch = int(args.batch_size or tcfg["batch_size"])
    cfg["train"] = dict(tcfg, reg_lambda=reg, q_clamp=qclamp, batch_size=batch)  # what is saved must be what ran
    epochs = int(args.epochs if args.epochs is not None else tcfg["epochs"])
    patience = int(tcfg["early_stopping_patience"])

    # ---- flavour penalty: weights, schedule, constants ---------------------
    fc, fw, fw_map, switch_epoch = None, None, {}, epochs
    if fcats:
        fw_map = {c: 1.0 for c in fcats}
        for kv in [s.strip() for s in args.flavour_weights.split(",") if s.strip()]:
            k, _, v = kv.partition("=")
            if k.strip() not in fw_map:
                raise SystemExit(f"--flavour-weights: {k.strip()!r} is not in "
                                 f"--flavour-closure")
            fw_map[k.strip()] = float(v)
        fc = FlavourClosure(flav, y, w, splits["train"], fcats, device,
                            ema_steps=int(args.flavour_ema_steps))
        # fc.names, NOT fcats: the estimator's canonical order is flavours then
        # `all`, which is not the order the flag was typed in.
        fw = torch.tensor([fw_map[c] for c in fc.names], dtype=torch.float64,
                          device=device)
        switch_epoch = int(round(float(args.flavour_switch) * epochs))
        cfg["train"] = dict(cfg["train"], flavour_closure={
            "cats": fcats, "lambda": float(args.flavour_lambda),
            "weights": fw_map, "warmup": int(args.flavour_warmup),
            "switch_epoch": switch_epoch,
            "ema_steps": int(args.flavour_ema_steps)})
        log.info("Flavour closure penalty: %s  lambda %.4g  weights %s",
                 ",".join(fcats), args.flavour_lambda, fw_map)
        log.info("  warm-up %d epochs; RATE form to epoch %d, MATRIX form after;"
                 " EMA %d steps of %d per epoch",
                 args.flavour_warmup, switch_epoch, args.flavour_ema_steps,
                 len(splits["train"]) // batch)
        for c in fcats:
            k = fc.const[c]
            log.info("  %-8s train rows %9d   truth %12.6g   fail sum(w) %12.6g",
                     c, k["n_train"], k["truth"], k["w_fail"])

    best = {"loss": float("inf"), "epoch": -1, "state": None,
            "bce": float("inf")}
    history = []
    g = torch.Generator(device="cpu").manual_seed(seed)
    phase, rt, drift = None, {}, {}
    t0 = time.time()
    for epoch in range(epochs):
        lam, form = 0.0, "rate"
        if fc is not None:
            form = "matrix" if epoch >= switch_epoch else "rate"
            lam = (float(args.flavour_lambda)
                   if epoch >= int(args.flavour_warmup) else 0.0)
            # The objective CHANGES twice: when lambda engages, and at the form
            # switch. A `best` carried across either boundary can never be
            # beaten -- a penalised objective is strictly larger than the BCE it
            # contains, and the two forms are different functions -- so patience
            # would fire at once and the penalty would never get to act. Reset
            # the tracker at every objective change; the previous phase's
            # weights stay in `state` as the fallback.
            if (lam > 0, form) != phase:
                if phase is not None:
                    log.info("Objective change -> lambda %.4g, %s form: best, "
                             "patience and LR-plateau state reset (lr %.2e kept)",
                             lam, form, opt.param_groups[0]["lr"])
                    best = dict(best, loss=float("inf"), epoch=epoch - 1)
                    # The plateau scheduler tracks its own best. The objective
                    # jumps upward at the boundary, so without this it would see
                    # `patience` epochs of "no improvement" and halve the LR
                    # exactly when the new phase needs to move. Re-create it:
                    # the decayed LR is kept (it lives on the optimizer), only
                    # the plateau history is forgotten.
                    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        opt, factor=0.5, patience=int(tcfg["lr_patience"]))
                phase = (lam > 0, form)
                fc.reset()
            # Exact full-train-split anchor, at the parameters in effect right
            # now, so the EMA never carries a staleness bias into the fixed
            # point. `drift` is the estimator's own health check: the EMA's view
            # of each ratio against the exact one it is being re-seeded from.
            _, q_tr = evaluate(net, t_xn[i_tr], t_xc[i_tr], t_y[i_tr],
                               t_w[i_tr], reg, q_clamp=qclamp)
            rt = flavour_ratios(q_tr.cpu().numpy(), w[splits["train"]],
                                y[splits["train"]], flav[splits["train"]], fcats)
            drift = fc.seed(rt, form)
            del q_tr
        net.train()
        perm = i_tr[torch.randperm(len(i_tr), generator=g).to(device)]
        tot, denom = 0.0, 0.0
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            q = net(t_xn[j], t_xc[j])
            l = loss_fn(q, t_y[j], t_w[j], reg, qclamp)
            if fc is not None:
                if lam:
                    l = l + lam * fc.penalty(q, t_y[j], t_w[j], j, form,
                                             fw).to(l.dtype)
                else:
                    # Keep the EMA tracking through warm-up, but leave `l`
                    # untouched, so a warm-up epoch is bit-identical to a
                    # penalty-off epoch.
                    with torch.no_grad():
                        fc.penalty(q, t_y[j], t_w[j], j, form, fw)
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sw = t_w[j].sum().item()
            tot += l.item() * sw
            denom += sw
        tr_loss = tot / denom
        va_loss, q_va = evaluate(net, t_xn[i_va], t_xc[i_va], t_y[i_va],
                                 t_w[i_va], reg, q_clamp=qclamp)
        rec = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
               "lr": opt.param_groups[0]["lr"]}
        score, rv, vpen = va_loss, {}, 0.0
        if fc is not None:
            # The val penalty uses the VAL split's own truth sums, so it is an
            # honest held-out measurement of the same functional rather than the
            # train constraint re-read somewhere else.
            rv = flavour_ratios(q_va.cpu().numpy(), w[splits["val"]],
                                y[splits["val"]], flav[splits["val"]], fcats)
            vpen = sum(fw_map[c] * (rv[c][form] - 1.0) ** 2
                       for c in fcats if c in rv)
            score = va_loss + lam * vpen
            rec.update(form=form, lam=lam, val_pen=vpen, ratios_train=rt,
                       ratios_val=rv, ema_drift=drift)
        del q_va
        sched.step(score)
        history.append(rec)
        flag = ""
        if score < best["loss"] - 1e-6:
            best = {"loss": score, "epoch": epoch, "bce": va_loss,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}}
            flag = " *"
        if fc is None:
            log.info("epoch %3d  train %.6f  val %.6f  lr %.2e%s",
                     epoch, tr_loss, va_loss, opt.param_groups[0]["lr"], flag)
        else:
            log.info("epoch %3d  train %.6f  val %.6f  lr %.2e%s\n"
                     "            %-6s lam %-6.3g pen %.5f   %s%s",
                     epoch, tr_loss, va_loss, opt.param_groups[0]["lr"], flag,
                     form, lam, vpen,
                     "  ".join("%s %.4f" % (c, rv[c][form])
                               for c in fcats if c in rv),
                     ("   ema/exact " + " ".join("%+.1f%%" % (100 * v)
                                                 for v in drift.values())
                      if drift else ""))
        if epoch - best["epoch"] >= patience:
            # Early stopping inside a non-final phase must not end the run, or
            # the MATRIX phase -- the whole point of the schedule -- would never
            # execute. Bring the switch forward instead.
            if fc is not None and epoch + 1 < switch_epoch:
                log.info("Rate phase converged at epoch %d; switching to the "
                         "matrix form now instead of at %d",
                         epoch, switch_epoch)
                switch_epoch = epoch + 1
                continue
            log.info("Early stopping: no val improvement for %d epochs", patience)
            break

    net.load_state_dict(best["state"])
    log.info("Best epoch %d, val loss %.6f (%.1f s)",
             best["epoch"], best["loss"], time.time() - t0)

    # Test metrics. AUC is a sanity check, not the goal: a value near 1 means a
    # tight-WP variable leaked into the inputs (see nff.yaml).
    i_te = torch.from_numpy(splits["test"]).to(device)
    te_loss, q_te = evaluate(net, t_xn[i_te], t_xc[i_te], t_y[i_te], t_w[i_te], reg,
                             q_clamp=qclamp)
    q_te = q_te.cpu().numpy()
    idx = splits["test"]
    auc = weighted_auc(y[idx], q_te, w[idx])
    f_te = 1.0 / (1.0 + np.exp(-q_te))
    closure = float((w[idx] * f_te).sum() / (w[idx] * y[idx]).sum())
    log.info("Test: loss %.6f  AUC %.4f  closure sum(w f)/sum(w tight) = %.4f",
             te_loss, auc, closure)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(),
                "encoding": enc.to_json(),
                "feature_set": fset,
                "config": cfg,
                "splits": {k: v for k, v in splits.items()},
                "weight_scale": float(w_scale)}, out)
    meta = {"ntuples": str(args.ntuples), "sample": args.sample, "subsample": args.subsample,
            "n_rows": int(len(y)), "n_parameters": int(n_par),
            "best_epoch": best["epoch"], "val_loss": best["bce"],
            "test_loss": te_loss, "test_auc": auc, "test_closure": closure,
            "weight_scale": float(w_scale),
            "feature_set": fset,
            "features": {"numerical": enc.numerical,
                         "categorical": enc.categorical},
            "train_config": cfg["train"], "model_config": cfg["model"],
            "history": history}
    if fc is not None:
        # `val_loss` above stays the BCE, which is what every existing reader of
        # these files means by it and what makes arms comparable. The selection
        # score (BCE + lambda x penalty) is a different number and lives here.
        # The per-category closure is reported for EVERY category, not only the
        # penalised ones, because "did b survive" and "where did the error go"
        # are the two questions this arm has to answer.
        allcats = flavour_cats("all," + ",".join(
            n for _c, n in __flav_cats__() if n != "unlabelled"))
        meta["flavour_closure"] = {
            "config": cfg["train"]["flavour_closure"],
            "val_total": best["loss"],
            "constants": fc.const,
            "final_switch_epoch": switch_epoch,
            "train": flavour_ratios(
                evaluate(net, t_xn[i_tr], t_xc[i_tr], t_y[i_tr], t_w[i_tr],
                         reg, q_clamp=qclamp)[1].cpu().numpy(),
                w[splits["train"]], y[splits["train"]],
                flav[splits["train"]], allcats),
            "val": flavour_ratios(
                evaluate(net, t_xn[i_va], t_xc[i_va], t_y[i_va], t_w[i_va],
                         reg, q_clamp=qclamp)[1].cpu().numpy(),
                w[splits["val"]], y[splits["val"]], flav[splits["val"]], allcats),
            "test": flavour_ratios(q_te, w[idx], y[idx], flav[idx], allcats)}
        log.info("Test closure by flavour (matrix form): %s", "  ".join(
            "%s %.4f" % (c, v["matrix"])
            for c, v in meta["flavour_closure"]["test"].items()))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Wrote %s and %s", out, out.with_suffix(".meta.json"))


if __name__ == "__main__":
    main()
