"""Parquet -> tensors for the neural fake factor.

One row per loose gen-fake muon in the measurement region, already trigger-
stitched by `fakeflavor/skim.py`. This module only selects columns, encodes the
categorical ones, standardizes the numerical ones and splits.

The split is group-aware on (sample, era, run, lumi, evt), copied from
`fakeflavor/train.py::split_by_event` for the same reason: MC run number is 1 and
event numbers restart per sample, so 12 QCD pT bins x 4 eras collide constantly
on (run, lumi, evt) alone.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path

import awkward as ak
import numpy as np

from src.utils import get_logger

log = get_logger("neuralff.data")

# Carried through for the comparison, never fed to the model. The two axis
# columns are the axes of the reference map; isTight is the label; weight is
# the analyzer weight for the lepton's stitched trigger path.
#
# The axes are named per flavour: the muon tree (fake.cc) calls them
# mu_conept / mu_abseta, the electron tree (elecfake.cc) el_conept /
# el_abssceta — and the electron one is |scEta|, not |eta|, because the official
# electron map is keyed on the supercluster eta. They are therefore read from
# the config rather than hardcoded, with the muon names as the default so every
# existing muon config and every trained muon bundle keeps working untouched.
DEFAULT_AXES = ("mu_conept", "mu_abseta")
META_COLUMNS = ["run", "lumi", "evt", "sample", "era",
                *DEFAULT_AXES, "isTight", "weight"]


def axis_cols(cfg: dict) -> tuple[str, str]:
    """(pt column, eta column) of the reference map, from binning.{pt,eta}_col."""
    b = cfg.get("binning", {})
    return (str(b.get("pt_col", DEFAULT_AXES[0])),
            str(b.get("eta_col", DEFAULT_AXES[1])))


def meta_columns(cfg: dict) -> list[str]:
    """META_COLUMNS with this config's axis columns substituted in."""
    return ["run", "lumi", "evt", "sample", "era", *axis_cols(cfg),
            "isTight", "weight"]


def axis_labels(cfg: dict) -> tuple[str, str]:
    """Matplotlib labels for the two axis columns.

    The eta label is derived from the column name rather than configured: an
    electron map binned in el_abssceta is binned in the SUPERCLUSTER eta, and a
    plot labelled |eta| would be quietly wrong about which quantity was cut on.
    """
    _, eta = axis_cols(cfg)
    return (r"$p_T^{corr}$ [GeV]",
            r"$|\eta_{SC}|$" if "sceta" in eta.lower() else r"$|\eta|$")


@dataclass
class Encoding:
    """Everything needed to turn raw columns into model inputs, twice.

    Fitted on the training split only and stored with the model, so that
    `compare.py` and any later consumer reproduce the exact same inputs.
    """
    numerical: list[str]
    categorical: list[str]
    mean: np.ndarray                       # per numerical feature
    std: np.ndarray
    lo: np.ndarray = None                  # winsorization bounds, see fit_encoding
    hi: np.ndarray = None
    cat_levels: dict[str, list] = field(default_factory=dict)   # value -> index
    # Numerical features that carry NaN. Each gets a companion 2-level
    # categorical `<feat>__isnan`, appended to `categorical` by fit_encoding, so
    # the network can tell "average jet" from "no jet / no vertex". See the
    # comment in fit_encoding for why that distinction is physics, not plumbing.
    nan_features: list[str] = field(default_factory=list)

    @property
    def cat_sizes(self) -> list[int]:
        return [len(self.cat_levels[c]) for c in self.categorical]

    def to_json(self) -> dict:
        return {
            "numerical": self.numerical,
            "categorical": self.categorical,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "lo": self.lo.tolist(), "hi": self.hi.tolist(),
            # JSON keys must be strings; values may be ints or strings.
            "cat_levels": {k: [str(v) for v in vs]
                           for k, vs in self.cat_levels.items()},
            "nan_features": list(self.nan_features),
        }

    @classmethod
    def from_json(cls, d: dict) -> "Encoding":
        n = len(d["numerical"])
        return cls(numerical=d["numerical"], categorical=d["categorical"],
                   mean=np.asarray(d["mean"], dtype=np.float64),
                   std=np.asarray(d["std"], dtype=np.float64),
                   lo=np.asarray(d.get("lo", [-np.inf] * n), dtype=np.float64),
                   hi=np.asarray(d.get("hi", [np.inf] * n), dtype=np.float64),
                   cat_levels={k: list(v) for k, v in d["cat_levels"].items()},
                   nan_features=list(d.get("nan_features", [])))


def nan_flag_name(feature: str) -> str:
    """Name of the missing-value indicator that accompanies `feature`."""
    return f"{feature}__isnan"


# A `log_<col>` feature is log1p of `<col>`, derived on the fly rather than
# stored. It exists because a variable whose interesting range is a small part
# of its total range gets crushed by plain standardization: `ev_ht` runs to
# 3400 GeV while everything that matters is under 400, so the physical region
# spans 0.57 standardized units. Winsorizing does NOT fix that — the unweighted
# distribution is genuinely broad, and clipping at the 0.9 quantile only moves
# 0.57 to 0.70 — but log1p takes it to 1.63.
#
# Deriving it here rather than in the skim means every consumer (train,
# compare, transfer, the trilepton dump) gets it without being touched, and no
# parquet has to be rebuilt.
LOG_PREFIX = "log_"

# Reconstructed, explicitly defined research observables. No truth, tight-WP
# variable or raw muon pT enters these definitions. This does not by itself
# establish overlap or transfer safety: every candidate still needs validation.
# Undefined ratios are NaN, never an arbitrary large number or epsilon ratio.
ENGINEERED_FEATURES = {
    "eng_had_chfrac": (["jet_chHEF", "jet_neHEF"], "chHEF / (chHEF + neHEF)"),
    "eng_nonmu_chfrac": (["jet_chHEF", "jet_neHEF", "jet_chEmEF", "jet_neEmEF"],
                          "(chHEF + chEmEF) / sum(four hadron/EM energy fractions)"),
    "eng_nonmu_emfrac": (["jet_chHEF", "jet_neHEF", "jet_chEmEF", "jet_neEmEF"],
                          "(chEmEF + neEmEF) / sum(four hadron/EM energy fractions)"),
    "eng_component_entropy": (["jet_chHEF", "jet_neHEF", "jet_chEmEF", "jet_neEmEF"],
                              "-sum(q_i log(q_i))/log(4), q_i = f_i/sum(four fractions); not constituent entropy"),
    "eng_charged_dau_ratio": (["mu_jetNDauCharged", "jet_nconst"],
                             "Muon_jetNDauCharged / Jet_nConstituents; a multiplicity proxy, not an exact charged fraction"),
    "eng_const_density": (["jet_nconst", "jet_area"], "Jet_nConstituents / active jet area"),
    "eng_axis_density": (["jet_dr_mu", "jet_nconst", "jet_area"],
                         "DeltaR(mu,jet) * sqrt(Jet_nConstituents / active jet area)"),
    "eng_axis_area": (["jet_dr_mu", "jet_area"],
                      "DeltaR(mu,jet) / sqrt(active jet area/pi); area is not a literal jet boundary"),
    "eng_ptrel_asym": (["mu_jetPtRelv2", "jet_ptrel"],
                       "(Muon_jetPtRelv2 - custom jet_ptrel) / (Muon_jetPtRelv2 + custom jet_ptrel)"),
    "eng_ptrel_over_conept": (["mu_jetPtRelv2", "mu_conept"],
                              "Muon_jetPtRelv2 / mu_conept; representation-only control for SV3+p"),
    "eng_assoc_lepton_ratio": (["jet_nmuons", "jet_nelectrons", "jet_nconst"],
                               "(Jet_nMuons + Jet_nElectrons) / Jet_nConstituents; associated-object count ratio"),
    "eng_deepjet_cscore": (["jet_deepjet_cvl", "jet_deepjet_cvb"],
                          "CvL*CvB/(CvL+CvB-CvL*CvB): normalized charm tagger score under the shared b/c/light denominator convention; not a calibrated flavour probability"),
    "eng_ptrel_per_sqrt_nconst": (["mu_jetPtRelv2", "jet_nconst"],
                                  "Muon_jetPtRelv2/sqrt(Jet_nConstituents); multiplicity-normalized transverse scale, a representation hypothesis"),
}


# Axis definitions for a BINNED map -- never model inputs, which is why they
# live apart from ENGINEERED_FEATURES (whose definitions promise no raw muon pT).
# A binned map reads ONE value per row, so a per-row choice between two columns
# cannot combine them into a label proxy the way (jet_pt, mu_pt) does in a
# network.
AXIS_FEATURES = {
    # The muon's source-jet pT, with the jet-less muons put where they belong.
    # NanoAOD stores AK4 jets above 15 GeV only, so Muon_jetIdx < 0 means the
    # jet the muon sits in was BELOW 15 GeV (measured: the stored source jets of
    # 10-15 GeV muons have a sharp lower edge at ~15, smeared only by the
    # re-applied JEC). Such a jet is ~the muon itself: it holds >= mu_pt and
    # < 15 GeV, so min(mu_pt, 14.99) files it in the lowest jet-pT bins,
    # ordered by its lower bound. Jet-less muons are the most isolated fakes
    # (tight fraction 0.54 at 10-12 GeV vs 0.24 with a jet), so dropping them
    # or giving them F = 0 loses ~35% of the tight truth at 10-12 GeV.
    "axis_jetpt": (["jet_pt", "mu_pt"],
                   "source-jet pT; min(mu_pt, 14.99) when no jet was stored (< 15 GeV)"),
}

# ---- 3D binned maps: conePt x |eta| x ONE flavour-sensitive category ---------
# The existing 2D map code (compare.binned_fr / transfer.flat_fake_rate) is
# reused unchanged by stacking the categories along the pt axis: category k
# occupies [10 + 90k, 100 + 90k) and holds clip(conePt, 10, 99.99) + 90k, so the
# blocks are contiguous and a conePt edge e of category k is e + 90k. Overflow
# above conePt 100 is therefore CLIPPED into the last conePt bin, as fake.cc and
# bkg.cc do. Category 0 is ALWAYS the jet-less muons (no stored source jet: no
# DeepJet score, no SV, pTrel 0), with coarse conePt bins because they sit at
# conePt < 14; the flavour categories are for muons that have a jet.
CONEPT_EDGES = [10., 12., 14., 17., 20., 30., 50., 100.]
JETLESS_EDGES = [10., 12., 14., 100.]
_CAT_OFFSET = 90.


def _cats_sv(c):          # no SV / SV
    return (np.nan_to_num(np.asarray(c["sv_masssum"], float), nan=0.) > 0).astype(int)


def _cats_svm(c):         # no SV / SV mass <= 1.8 (~ the D mass) / > 1.8
    m = np.nan_to_num(np.asarray(c["sv_masssum"], float), nan=0.)
    return np.where(m <= 0, 0, np.where(m <= 1.8, 1, 2))


def _cats_dj(c):          # DeepJet b, ~ the Run 2 L / M / T working points
    return np.digitize(np.nan_to_num(np.asarray(c["jet_deepjet_b"], float), nan=0.),
                       [0.05, 0.3, 0.7])


def _cats_ptrel(c):       # QCD quartiles of Muon_jetPtRelv2 [GeV]
    return np.digitize(np.asarray(c["mu_jetPtRelv2"], float), [1.6, 2.7, 4.2])


def _cats_cvb(c):         # QCD quartiles of DeepJet CvB (b vs c: < 0.2 is 97% b)
    return np.digitize(np.asarray(c["jet_deepjet_cvb"], float), [0.289, 0.574, 0.736])


def _cats_cvl(c):         # QCD quartiles of DeepJet CvL (c vs light)
    return np.digitize(np.asarray(c["jet_deepjet_cvl"], float), [0.068, 0.171, 0.52])


def _cats_ctag(c):        # DeepJet c-tag WP none / L / M / T (~ the 2017-18 values),
    cvl = np.asarray(c["jet_deepjet_cvl"], float)      # tightest passed wins. In fake
    cvb = np.asarray(c["jet_deepjet_cvb"], float)      # muon jets they barely separate
    t = (cvl > 0.282) & (cvb > 0.267)                  # b from c: T is still 72% b
    m = (cvl > 0.099) & (cvb > 0.325)
    l = (cvl > 0.038) & (cvb > 0.246)
    return np.where(t, 3, np.where(m, 2, np.where(l, 1, 0)))


def _cats_sv3(c):         # the sv3 inputs, binned: SV mass (3) x N_const (<=16, >16)
    n = np.nan_to_num(np.asarray(c["jet_nconst"], float), nan=0.)
    return _cats_svm(c) * 2 + (n > 16).astype(int)


def _cats_sv3m(c):        # as _cats_sv3, split at 7, the 2024 QCD median (only 0.7% of 2024 QCD jets have > 16)
    n = np.nan_to_num(np.asarray(c["jet_nconst"], float), nan=0.)
    return _cats_svm(c) * 2 + (n > 7).astype(int)


def _cats_sv4d(c):        # the sv3 inputs on a grid: SV mass none | 1 GeV bins to 5 | >= 5  x  N_const 5 wide to 25 | >= 25
    m = np.nan_to_num(np.asarray(c["sv_masssum"], float), nan=0.)
    n = np.nan_to_num(np.asarray(c["jet_nconst"], float), nan=0.)
    im = np.where(m <= 0, 0, 1 + np.minimum(np.floor(m), 5)).astype(int)
    return im * 6 + np.minimum(np.floor(n / 5), 5).astype(int)


# name -> (extra columns, number of with-jet categories, category function, doc)
COMPOSITE_AXES = {
    "axis_c2d":    ([], 0, None, "conePt only, measured (control for the published map)"),
    "axis_cjet":   ([], 1, lambda c: np.zeros(len(c["jet_pt"]), int),
                    "jet-less | with jet (control: what separating the jet-less buys)"),
    "axis_csv":    (["sv_masssum"], 2, _cats_sv, "jet-less | no SV | SV"),
    "axis_csvm":   (["sv_masssum"], 3, _cats_svm, "jet-less | no SV | SV mass <= 1.8 | > 1.8"),
    "axis_cdj":    (["jet_deepjet_b"], 4, _cats_dj,
                    "jet-less | DeepJet b < 0.05 | < 0.3 | < 0.7 | >= 0.7"),
    "axis_cptrel": (["mu_jetPtRelv2"], 4, _cats_ptrel,
                    "jet-less | pTrel < 1.6 | < 2.7 | < 4.2 | >= 4.2 GeV"),
    "axis_ccvb":   (["jet_deepjet_cvb"], 4, _cats_cvb,
                    "jet-less | DeepJet CvB quartiles (< 0.289, < 0.574, < 0.736, >=)"),
    "axis_ccvl":   (["jet_deepjet_cvl"], 4, _cats_cvl,
                    "jet-less | DeepJet CvL quartiles (< 0.068, < 0.171, < 0.52, >=)"),
    "axis_cctag":  (["jet_deepjet_cvl", "jet_deepjet_cvb"], 4, _cats_ctag,
                    "jet-less | DeepJet c-tag none / L / M / T"),
    "axis_csv3":   (["sv_masssum", "jet_nconst"], 6, _cats_sv3,
                    "jet-less | SV mass (none, <= 1.8, > 1.8) x N_const (<= 16, > 16)"),
    "axis_csv3m":  (["sv_masssum", "jet_nconst"], 6, _cats_sv3m,
                    "jet-less | SV mass (none, <= 1.8, > 1.8) x N_const (<= 7, > 7), RESULTS 4at"),
    "axis_sv4d":   (["sv_masssum", "jet_nconst"], 42, _cats_sv4d,
                    "jet-less | SV mass (none, 1 GeV bins to 5, >= 5) x N_const (5 wide to 25, >= 25), conePt bins of the map also for the jet-less: 903 cells"),
}
for _n, (_cols, _k, _f, _doc) in COMPOSITE_AXES.items():
    AXIS_FEATURES[_n] = (["mu_conept", "jet_pt", *_cols], _doc)


# axes whose jet-less block keeps all conePt bins of the map instead of JETLESS_EDGES
JETLESS_FULL_PT = {"axis_sv4d"}


def composite_edges(name: str) -> list[float]:
    """The pt-axis edges of a COMPOSITE_AXES map, category blocks in order."""
    k = COMPOSITE_AXES[name][1]
    if name == "axis_c2d":
        return list(CONEPT_EDGES)
    edges = list(CONEPT_EDGES if name in JETLESS_FULL_PT else JETLESS_EDGES)
    for i in range(1, k + 1):
        edges += [e + _CAT_OFFSET * i for e in CONEPT_EDGES[1:]]
    return edges


def _composite_column(cols: dict, name: str) -> np.ndarray:
    _, k, catf, _ = COMPOSITE_AXES[name]
    cp = np.clip(np.asarray(cols["mu_conept"], float), 10., 99.99)
    if name == "axis_c2d":
        return cp
    has_jet = np.isfinite(np.asarray(cols["jet_pt"], float))
    cat = np.where(has_jet, catf(cols) + 1, 0)
    assert cat.max() <= k, (name, cat.max(), k)
    return cp + _CAT_OFFSET * cat


# Built FROM a tight-WP ingredient (Muon_sip3d), so kept out of ENGINEERED_FEATURES,
# whose definitions promise none. Research only: the Case 3 (SIP3D label) test of
# whether the IP3D uncertainty transfers QCD -> ttbar (2026-10-06). Its finite-bin
# light-flavour dAUC on SIP3D < 3 is +0.042 (IP3D itself +0.447): sigma_3D is the
# covariance projected on the IP direction, so it is a mild label proxy. Never a
# deployment input under a SIP3D-containing tight.
LABEL_INGREDIENT_FEATURES = {
    "lbl_ip3d_err": (["mu_ip3d", "mu_sip3d"],
                     "Muon_ip3d / Muon_sip3d in micrometres: the 3D IP uncertainty "
                     "(track (+) PV covariance projected on the IP direction); NaN where sip3d = 0"),
}


def required_columns(name: str) -> list[str]:
    """Expand derived observables to the stored parquet columns they need."""
    if name.startswith(LOG_PREFIX):
        return required_columns(name[len(LOG_PREFIX):])
    if name in ENGINEERED_FEATURES:
        return list(ENGINEERED_FEATURES[name][0])
    if name in LABEL_INGREDIENT_FEATURES:
        return list(LABEL_INGREDIENT_FEATURES[name][0])
    if name in AXIS_FEATURES:
        return list(AXIS_FEATURES[name][0])
    return [name]


def _engineered_column(cols: dict, name: str) -> np.ndarray:
    a = [np.asarray(cols[k], dtype=np.float64) for k in ENGINEERED_FEATURES[name][0]]
    valid = np.logical_and.reduce([np.isfinite(x) & (x >= 0) for x in a])
    def ratio(num, den):
        return np.divide(num, den, out=np.full_like(num, np.nan), where=valid & (den > 0))
    if name == "eng_had_chfrac":
        return ratio(a[0], a[0]+a[1])
    if name in ("eng_nonmu_chfrac", "eng_nonmu_emfrac", "eng_component_entropy"):
        total = sum(a)
        if name == "eng_nonmu_chfrac":
            return ratio(a[0]+a[2], total)
        if name == "eng_nonmu_emfrac":
            return ratio(a[2]+a[3], total)
        out = np.zeros_like(total)
        for x in a:
            q = ratio(x, total)
            term = np.zeros_like(q)
            good = q > 0
            term[good] = q[good]*np.log(q[good])
            out -= term
        out /= np.log(4)
        out[~valid | (total <= 0)] = np.nan
        return out
    if name in ("eng_charged_dau_ratio", "eng_const_density", "eng_ptrel_over_conept"):
        return ratio(a[0], a[1])
    if name == "eng_axis_density":
        return a[0]*np.sqrt(ratio(a[1], a[2]))
    if name == "eng_axis_area":
        return ratio(a[0], np.sqrt(a[1]/np.pi))
    if name == "eng_ptrel_asym":
        return ratio(a[0]-a[1], a[0]+a[1])
    if name == "eng_assoc_lepton_ratio":
        return ratio(a[0]+a[1], a[2])
    if name == "eng_deepjet_cscore":
        valid &= (a[0] <= 1) & (a[1] <= 1)
        out = ratio(a[0]*a[1], a[0]+a[1]-a[0]*a[1])
        # Both rounded ratios can vanish for zero charm score. No b/light
        # decomposition is inferred from that degenerate endpoint.
        out[valid & (a[0] == 0) & (a[1] == 0)] = 0.
        return out
    if name == "eng_ptrel_per_sqrt_nconst":
        return ratio(a[0], np.sqrt(a[1]))
    raise KeyError(name)


def base_column(name: str) -> str:
    """The parquet column a feature name needs; identity unless it is `log_*`."""
    return name[len(LOG_PREFIX):] if name.startswith(LOG_PREFIX) else name


def column(cols: dict, name: str) -> np.ndarray:
    """Feature values, deriving declared observables and log transforms as needed."""
    if name in cols:
        return np.asarray(cols[name])
    if name in ENGINEERED_FEATURES:
        return _engineered_column(cols, name)
    if name == "lbl_ip3d_err":
        ip = np.asarray(cols["mu_ip3d"], dtype=np.float64)
        sip = np.asarray(cols["mu_sip3d"], dtype=np.float64)
        ok = np.isfinite(ip) & np.isfinite(sip) & (sip > 0)
        return np.divide(np.abs(ip), np.abs(sip), out=np.full_like(ip, np.nan), where=ok) * 1e4
    if name in COMPOSITE_AXES:
        return _composite_column(cols, name)
    if name == "axis_jetpt":
        jp = np.asarray(cols["jet_pt"], dtype=np.float64)
        return np.where(np.isfinite(jp) & (jp > 0), jp,
                        np.minimum(np.asarray(cols["mu_pt"], dtype=np.float64), 14.99))
    if name.startswith(LOG_PREFIX):
        return np.log1p(np.asarray(column(cols, name[len(LOG_PREFIX):]), dtype=np.float64))
    raise KeyError(name)


CONSTITUENT_FEATURE_DEFINITIONS = {
    "const_other_n": "Number of other constituents with positive shape weight times pT",
    "const_other_ptd": "sqrt(sum(q_i^2))/sum(q_i), q_i=shape_weight_i*pT_i; exclude only the probe PF identity",
    "const_other_width": "sum(q_i*DeltaR(i,other-constituent vector-sum axis))/sum(q_i)",
    "const_other_r50": "Smallest constituent radius containing >=50% of other-constituent scalar q",
    "const_mu_core_relative": "DeltaR(probe muon,other-constituent axis)/R50; undefined for R50=0",
    "const_other_track_n": "Other eligible charged tracks with pT>=track_pt_min and |eta|<2.4",
    "const_other_disp_n": "Eligible other tracks with |3D IP significance|>sip_threshold",
    "const_other_disp_fraction": "Displaced / eligible other track count; undefined for zero eligible tracks",
    "const_other_sip3d_second": "Second-largest |3D IP significance| among eligible other tracks",
}


def constituent_observables(candidates: dict, probe_index, mu_eta, mu_phi, *,
                           complete, track_pt_min=1., sip_threshold=3.) -> dict:
    """Compute the proposed 1–3 observables in batches of source-jet constituents.

    Each jagged row must contain the COMPLETE constituents of the probe's
    source AK4 jet, with an explicit local PF identity for the probe. A radius
    match to a partial AK8/PF table does not satisfy this contract. ``complete``
    records producer-level completeness, not a guess from geometric proximity.
    Invalid/incomplete rows remain in the output with NaNs and validity flags.

    Required candidate arrays: pt, eta, phi. Optional shape_weight defaults to
    one (appropriate after selecting Run-2 CHS constituents); weights must
    match the chosen constituent definition. Track information is optional but
    sip3d and track_valid must be supplied together. track_valid identifies an
    eligible charged high-purity track with a measured 3D IP significance
    relative to the explicitly chosen PV. Do not substitute sqrt(dxySig^2+
    dzSig^2), a tagger score, or the probe muon's own SIP. Missing this schema
    makes the whole track block unknown, never zero displaced tracks.

    No isolation, conePt, flavour or tight label is used. This is a calculation
    kernel, not a validated FR input set or an adapter for the existing parquet.
    """
    if not np.isfinite(track_pt_min) or track_pt_min < 0 or not np.isfinite(sip_threshold) or sip_threshold < 0:
        raise ValueError("Track thresholds must be finite and nonnegative")
    arrays = {key: ak.Array(value) for key, value in candidates.items()}
    for key, value in arrays.items():
        if bool(ak.any(ak.is_none(value, axis=0))) or bool(ak.any(ak.is_none(value, axis=1))):
            raise ValueError(f"{key}: use explicit NaN/validity flags, not missing jagged entries")
    pt, eta, phi = [ak.values_astype(arrays[key], np.float64) for key in ("pt", "eta", "phi")]
    counts = ak.to_numpy(ak.num(pt, axis=1))
    n = len(counts)
    for key, value in arrays.items():
        if len(value) != n or not np.array_equal(ak.to_numpy(ak.num(value, axis=1)), counts):
            raise ValueError(f"Candidate row lengths differ for {key}")
    index = np.asarray(probe_index)
    complete = np.asarray(complete)
    mu_eta, mu_phi = np.asarray(mu_eta, float), np.asarray(mu_phi, float)
    if any(a.shape != (n,) for a in (index, complete, mu_eta, mu_phi)):
        raise ValueError("Probe index, completeness and muon directions need one value per row")
    if index.dtype.kind not in "iu" or complete.dtype.kind != "b":
        raise ValueError("Probe index must be integral and completeness explicitly boolean")
    weight = ak.values_astype(arrays.get("shape_weight", ak.ones_like(pt)), np.float64)
    other = ak.local_index(pt, axis=1) != index
    finite = ak.to_numpy(ak.all(np.isfinite(pt) & np.isfinite(eta) & np.isfinite(phi)
                               & np.isfinite(weight) & (pt >= 0) & (weight >= 0), axis=1))
    source_ok = complete & (index >= 0) & (index < counts) & finite
    q = ak.where(other, pt*weight, 0.)
    total = ak.to_numpy(ak.sum(q, axis=1))
    ptd_ok = source_ok & np.isfinite(total) & (total > 0)
    den = np.where(ptd_ok, total, 1.)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        px = ak.to_numpy(ak.sum(q*np.cos(phi), axis=1))
        py = ak.to_numpy(ak.sum(q*np.sin(phi), axis=1))
        pz = ak.to_numpy(ak.sum(q*np.sinh(eta), axis=1))
        axis_pt = np.hypot(px, py)
        axis_ok = ptd_ok & np.isfinite(pz) & np.isfinite(axis_pt) & (axis_pt > 1e-12*total)
        axis_eta = np.arcsinh(pz/np.where(axis_ok, axis_pt, 1.))
        axis_phi = np.arctan2(py, px)
        delta_phi = np.arctan2(np.sin(phi-axis_phi), np.cos(phi-axis_phi))
        radius = np.sqrt((eta-axis_eta)**2+delta_phi**2)
        # A one-particle/collinear core has exactly zero radius. Roundoff in
        # eta/phi reconstruction must not manufacture a finite 1e16 core ratio.
        radius = ak.where(radius <= 1e-12, 0., radius)
        ptd = np.sqrt(ak.to_numpy(ak.sum(q*q, axis=1)))/den
        width = ak.to_numpy(ak.sum(ak.where(q > 0, q*radius, 0.), axis=1))/den
    # Per-row cumulative sums avoid cross-event cancellation when momenta span
    # many orders of magnitude. Zero-weight candidates cannot define R50.
    order = ak.argsort(ak.where(q > 0, radius, np.inf), axis=1)
    sorted_q = ak.to_numpy(ak.flatten(q[order]))
    sorted_r = ak.to_numpy(ak.flatten(radius[order]))
    offsets = np.r_[0, np.cumsum(counts)]
    r50 = np.full(n, np.nan)
    for i in np.flatnonzero(axis_ok):
        lo, hi = offsets[i:i+2]
        cdf = np.cumsum(sorted_q[lo:hi], dtype=np.float64)
        k = np.searchsorted(cdf, .5*cdf[-1], side="left")
        r50[i] = sorted_r[lo+k]
    dphi_mu = np.arctan2(np.sin(mu_phi-axis_phi), np.cos(mu_phi-axis_phi))
    dr_mu = np.hypot(mu_eta-axis_eta, dphi_mu)
    relative_ok = axis_ok & np.isfinite(dr_mu) & (r50 > 0)
    relative = np.divide(dr_mu, r50, out=np.full(n, np.nan), where=relative_ok)
    out = {"const_source_valid": source_ok, "const_ptd_valid": ptd_ok,
           "const_axis_valid": axis_ok, "const_core_relative_valid": relative_ok,
           "const_other_n": np.where(source_ok, ak.to_numpy(ak.sum(q > 0, axis=1)), np.nan),
           "const_other_ptd": np.where(ptd_ok, ptd, np.nan),
           "const_other_width": np.where(axis_ok, width, np.nan),
           "const_other_r50": r50, "const_mu_core_relative": relative}
    has_ip, has_quality = "sip3d" in arrays, "track_valid" in arrays
    if has_ip != has_quality:
        raise ValueError("sip3d and track_valid must be supplied together")
    out.update({name: np.full(n, np.nan) for name in CONSTITUENT_FEATURE_DEFINITIONS
                if name not in out})
    out["const_track_ip_valid"] = np.zeros(n, bool)
    if has_ip:
        quality = arrays["track_valid"]
        flat_quality = ak.to_numpy(ak.flatten(quality))
        if flat_quality.dtype.kind != "b":
            raise ValueError("track_valid must be explicitly boolean")
        sip = ak.values_astype(arrays["sip3d"], np.float64)
        eligible = other & quality & (pt >= track_pt_min) & (abs(eta) < 2.4)
        ip_ok = source_ok & ak.to_numpy(ak.all(~eligible | np.isfinite(sip), axis=1))
        nt = ak.to_numpy(ak.sum(eligible, axis=1))
        nd = ak.to_numpy(ak.sum(eligible & (abs(sip) > sip_threshold), axis=1))
        ranked = ak.sort(abs(sip[eligible]), axis=1, ascending=False)
        second = ak.to_numpy(ak.fill_none(ak.pad_none(ranked, 2, axis=1, clip=True)[:, 1], np.nan))
        fraction = np.divide(nd, nt, out=np.full(n, np.nan), where=nt > 0)
        out.update(const_track_ip_valid=ip_ok,
                   const_other_track_n=np.where(ip_ok, nt, np.nan),
                   const_other_disp_n=np.where(ip_ok, nd, np.nan),
                   const_other_disp_fraction=np.where(ip_ok, fraction, np.nan),
                   const_other_sip3d_second=np.where(ip_ok, second, np.nan))
    return out


def feature_spec(cfg: dict, name: str | None = None) -> tuple[str, dict]:
    """Resolve a named feature set from the config.

    Returns (name, {'numerical': [...], 'categorical': [...]}). The name is
    stored with the model so `compare.py` never has to guess which arm it is
    looking at.
    """
    name = name or cfg.get("default_set")
    sets = cfg["feature_sets"]
    if name not in sets:
        raise KeyError(f"unknown feature set {name!r}; have {sorted(sets)}")
    return name, sets[name]


OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater,
       ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}


def label_columns(cfg: dict) -> list[str]:
    """Parquet columns the `label:` block needs, or [] when there is none."""
    lab = cfg.get("label")
    return [str(c) for c, _, _ in lab["all"]] if lab else []


def select_columns(cfg: dict) -> list[str]:
    """Parquet columns the `select:` block needs, or [] when there is none."""
    sel = cfg.get("select")
    return [str(c) for c, _, _ in sel["all"]] if sel else []


def apply_select(out: dict, cfg: dict) -> None:
    """Drop rows failing a config `select:` block, in place.

    `apply_label` can only redefine the fake rate's NUMERATOR. This is the other
    axis: which rows are in the measurement at all. The `nff` ntuples are
    written with no MET/MT cut so that the Inclusive region the official MC maps
    are measured in can be reproduced (fake.cc:551-553); a config that measures
    in MeasReg instead — where the DATA map is measured and where bkg.cc applies
    it — restores that cut here, from the ev_met / ev_mt columns.

    Applied before `apply_label`, so the label's logged tight fraction refers to
    the rows actually kept.

    Two consequences worth knowing. A model's stored `splits` index into the
    rows this leaves behind, so a bundle is only valid against the config it was
    trained with — `compare.py` catches the gross case by range-checking the
    test index. And the loose side still cannot be widened: the parquet only
    holds rows that already passed fake.cc's loose gate.
    """
    sel = cfg.get("select")
    if not sel:
        return
    n0 = len(out["isTight"])
    mask = np.ones(n0, dtype=bool)
    for col, op, val in sel["all"]:
        if op not in OPS:
            raise ValueError(f"select: unknown operator {op!r}; have {sorted(OPS)}")
        mask &= OPS[op](np.asarray(out[str(col)], dtype=np.float64), float(val))
    n1 = int(mask.sum())
    if not n1:
        raise ValueError("select: kept 0 rows of %d — %s" % (n0, sel["all"]))
    for k in out:
        out[k] = out[k][mask]
    log.info("Select %s: kept %d of %d rows (%.2f%%)",
             " AND ".join(f"{c} {o} {v}" for c, o, v in sel["all"]),
             n1, n0, 100. * n1 / n0)


def apply_label(out: dict, cfg: dict) -> None:
    """Redefine the tight label in place from a config `label:` block.

    `nff.yaml` has no such block: there `isTight` is the analyzer's own WP,
    written straight into the parquet by fake.cc, and this is a no-op. A config
    that carries one measures a DIFFERENT working point out of the same rows —
    `nff_pog.yaml` swaps the bespoke tight WP for POG Tight ID + POG PFIsoTight
    — so every consumer downstream (train, compare, transfer) sees the new label
    without knowing a WP was substituted.

    The loose side is untouched, and cannot be widened here: the parquet only
    holds rows that already passed fake.cc's loose gate. So a `label:` block can
    only ever redefine the NUMERATOR of the fake rate.
    """
    lab = cfg.get("label")
    if not lab:
        return
    name = str(lab.get("name", "isTight"))
    mask = np.ones(len(out[name]), dtype=bool)
    for col, op, val in lab["all"]:
        if op not in OPS:
            raise ValueError(f"label: unknown operator {op!r}; have {sorted(OPS)}")
        mask &= OPS[op](np.asarray(out[str(col)], dtype=np.float64), float(val))
    w = np.asarray(out["weight"], dtype=np.float64)
    log.info("Label %s redefined by %s: tight fraction %.4f (was %.4f)",
             name, " AND ".join(f"{c} {o} {v}" for c, o, v in lab["all"]),
             (w * mask).sum() / w.sum(),
             (w * np.asarray(out[name]).astype(bool)).sum() / w.sum())
    out[name] = mask


def load(parquet: Path, cfg: dict, feature_set: str | None = None,
         extra: list[str] | None = None) -> dict:
    """Read the parquet and return raw columns (no encoding yet).

    `extra` pulls additional observables that are not model inputs — observables
    the closure plots bin in, for instance. Declared definitions are materialized
    from their stored dependencies after selection and label reconstruction.
    """
    _, fcfg = feature_spec(cfg, feature_set)
    # Read each raw dependency once, including multi-column engineered features.
    requested = list(fcfg["numerical"]) + list(fcfg["categorical"]) + list(extra or [])
    cols = [raw for c in requested for raw in required_columns(c)]
    # The map axes may be derived (AXIS_FEATURES), so expand them like inputs.
    cols += [raw for c in meta_columns(cfg) for raw in required_columns(c)]
    cols += label_columns(cfg) + select_columns(cfg)
    arr = ak.from_parquet(parquet, columns=sorted(set(cols)))

    out = {}
    for c in sorted(set(cols)):
        if c == "era":                       # keep as string, encoded below
            out[c] = np.asarray(ak.to_numpy(arr[c])).astype(str)
        elif c == "sample":
            out[c] = np.asarray(ak.to_numpy(arr[c])).astype(str)
        else:
            out[c] = ak.to_numpy(arr[c])

    n = len(out["isTight"])
    log.info("Loaded %s: %d rows", parquet, n)
    if n == 0:
        raise ValueError(f"{parquet} has no rows")
    apply_select(out, cfg)
    apply_label(out, cfg)
    for name in list(requested) + list(axis_cols(cfg)):
        if name not in out:
            out[name] = column(out, name)
    return out


def fit_encoding(cols: dict, cfg: dict, train_mask: np.ndarray,
                 feature_set: str | None = None) -> Encoding:
    """Standardization stats and categorical levels, from the training rows only."""
    _, fcfg = feature_spec(cfg, feature_set)
    num, cat = list(fcfg["numerical"]), list(fcfg["categorical"])

    X = np.column_stack([column(cols, f).astype(np.float64) for f in num])
    Xt = X[train_mask]

    # Winsorize before standardizing. Removing the MET/MT cut from the ntuple
    # exposed pathological PUPPI MET values that the cut used to hide: in one
    # QCD pT bin, 0.011% of rows have MET > 1 TeV and the maximum is 5.9e6 GeV.
    # Left alone, a single such row drags the mean by ~13 GeV and inflates the
    # std to ~9000, which collapses every physical MET onto z ~ 0 and destroys
    # the feature. Clipping bounds the influence without dropping the rows, so
    # they still carry their weight in the loss and in the closure sum.
    #
    # Every statistic below is a `nan*` variant. The jet-local feature sets pull
    # columns that are legitimately missing on some rows — `skim.py` turns
    # fake.cc's -999/-99 sentinels into NaN — and a plain np.quantile returns NaN
    # there, which propagates into mean and then std. `std[std <= 0] = 1.0` does
    # NOT repair a NaN (the comparison is False), so the feature would silently
    # standardize to NaN and the network would output NaN for every row.
    # Measured missing fractions on ntuples_nff, QCD / TTLJ:
    #   sv_masssum, jet_nconst        2.31% / 1.07%   muon has no matched source jet
    #   sv_dr_jet, sv_pangle, ...    64.12% / 55.85%  jet cone has no secondary vertex
    q = float(cfg.get("features", {}).get("clip_quantile", 0.9999))
    lo = np.nanquantile(Xt, 1.0 - q, axis=0)
    hi = np.nanquantile(Xt, q, axis=0)
    for j, f in enumerate(num):
        finite = ~np.isnan(X[:, j])
        n_clip = int(((X[:, j] < lo[j]) | (X[:, j] > hi[j])).sum())
        if n_clip:
            log.info("  %-12s clipped to [%.4g, %.4g]  (%d rows, %.4f%%, "
                     "raw max %.4g)", f, lo[j], hi[j], n_clip,
                     100 * n_clip / len(X), np.nanmax(X[:, j]))
        if not finite.all():
            log.info("  %-12s missing in %d rows (%.2f%%) -> imputed to the "
                     "training mean, with a %s indicator", f,
                     int((~finite).sum()), 100 * (~finite).mean(),
                     nan_flag_name(f))
    Xt = np.clip(Xt, lo, hi)

    mean = np.nanmean(Xt, axis=0)
    # A constant column would divide by zero; leave it alone instead. An
    # all-NaN column would give NaN here, which is a real error rather than
    # something to paper over, so it is raised.
    std = np.nanstd(Xt, axis=0)
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        bad = [num[j] for j in range(len(num))
               if not (np.isfinite(mean[j]) and np.isfinite(std[j]))]
        raise ValueError(f"no finite training rows for {bad} — check the column")
    std[std <= 0] = 1.0

    # Which numerical features need a missing-value indicator. Decided on the
    # TRAINING rows: a feature that is complete in training must not grow an
    # extra embedding at evaluation time, or the checkpoint stops describing the
    # model. Order follows `num` so the encoding is reproducible.
    nan_features = [f for j, f in enumerate(num) if np.isnan(X[train_mask, j]).any()]

    levels: dict[str, list] = {}
    njet_max = int(cfg.get("features", {}).get("njet_max", 6))
    for c in cat:
        v = column(cols, c)
        if np.issubdtype(np.asarray(v).dtype, np.number):
            # Integer counts: clip the sparse tail into the last category so the
            # embedding table does not carry near-empty rows.
            levels[c] = list(range(njet_max + 1))
        else:
            levels[c] = sorted(set(v[train_mask].tolist()))
    # The indicators are ordinary 2-level categoricals appended after the
    # configured ones. Not a workaround: "does this jet have a reconstructed
    # secondary vertex" is the heavy-flavour handle itself, and its rate differs
    # between the samples (64% vs 56%) for a physical reason. Note that when a
    # set carries several features missing on the SAME rows (sv_dr_jet and
    # sv_pangle are), the duplicate indicators are perfectly correlated; that
    # costs one embedding row each and is not worth special-casing.
    cat = list(cat) + [nan_flag_name(f) for f in nan_features]
    for f in nan_features:
        levels[nan_flag_name(f)] = [0, 1]

    return Encoding(numerical=num, categorical=cat, mean=mean, std=std,
                    lo=lo, hi=hi, cat_levels=levels, nan_features=nan_features)


def encode(cols: dict, enc: Encoding) -> tuple[np.ndarray, np.ndarray]:
    """Raw columns -> (standardized numerical, categorical index) arrays.

    Missing values are imputed to 0 *after* standardizing, i.e. to the training
    mean, and flagged by the `<feat>__isnan` indicators that `fit_encoding`
    appended to `enc.categorical`. Imputing to the mean rather than to a
    sentinel keeps the numerical input in-distribution, and the indicator is
    what actually carries "this jet has no secondary vertex".
    """
    Xn = np.column_stack([column(cols, f).astype(np.float64)
                          for f in enc.numerical])
    missing = np.isnan(Xn)
    Xn = (np.clip(Xn, enc.lo, enc.hi) - enc.mean) / enc.std
    Xn[missing] = 0.0
    if not np.isfinite(Xn).all():
        raise ValueError("non-finite values survived encoding — a feature has "
                         "inf, or lo/hi/mean/std came out non-finite")

    # Column index of every numerical feature, so an indicator can find its own.
    num_pos = {f: j for j, f in enumerate(enc.numerical)}
    flags = {nan_flag_name(f): missing[:, num_pos[f]].astype(np.int64)
             for f in enc.nan_features}

    idx = []
    for c in enc.categorical:
        lv = enc.cat_levels[c]
        v = flags[c] if c in flags else column(cols, c)
        if np.issubdtype(v.dtype, np.number):
            # levels are 0..njet_max; everything above goes in the last one.
            i = np.clip(v.astype(np.int64), 0, len(lv) - 1)
        else:
            lookup = {str(x): k for k, x in enumerate(lv)}
            # An era absent from training (cannot happen in the current setup,
            # but a silent 0 would be a wrong answer, not a crash) -> last index.
            i = np.array([lookup.get(str(x), len(lv) - 1) for x in v],
                         dtype=np.int64)
        idx.append(i)
    Xc = np.column_stack(idx) if idx else np.zeros((len(Xn), 0), dtype=np.int64)
    return Xn.astype(np.float32), Xc.astype(np.int64)


def split_by_event(cols: dict, frac: float, seed: int,
                   sel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Group-aware split: returns (keep, held-out) boolean masks over `sel` rows.

    `sel` is an index array into the full table; the returned masks are over the
    same rows in the same order.
    """
    take = (lambda a: a) if sel is None else (lambda a: a[sel])
    _, sample_code = np.unique(take(cols["sample"]), return_inverse=True)
    _, era_code = np.unique(take(cols["era"]), return_inverse=True)
    key = np.stack([sample_code, era_code, take(cols["run"]),
                    take(cols["lumi"]), take(cols["evt"])], axis=1)
    _, group = np.unique(key, axis=0, return_inverse=True)

    rng = np.random.default_rng(seed)
    n_groups = int(group.max()) + 1
    perm = rng.permutation(n_groups)
    held = np.zeros(n_groups, dtype=bool)
    held[perm[:int(round(frac * n_groups))]] = True
    is_held = held[group]
    return ~is_held, is_held


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer on uint64, wrapping."""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return x ^ (x >> np.uint64(31))


def event_uniform(cols: dict, seed: int) -> np.ndarray:
    """A number in [0, 1) per row from its event key (sample, era, run, lumi, evt) and the seed alone.

    `split_by_event` permutes the event groups of whatever rows are loaded, so two row sets of the same events get
    different splits. The data arm trains three classifiers on three row sets of one parquet (tight rows, LNT rows,
    data rows); with this split an event is in the same split for all three.
    """
    h = np.full(len(cols["isTight"]), _mix64(np.uint64(seed)), dtype=np.uint64)
    for name in ("sample", "era"):
        vals, inv = np.unique(np.asarray(cols[name]).astype(str), return_inverse=True)
        h = _mix64(h ^ np.array([zlib.crc32(v.encode()) for v in vals], dtype=np.uint64)[inv])
    for name in ("run", "lumi", "evt"):
        h = _mix64(h ^ np.asarray(cols[name]).astype(np.uint64))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def make_splits(cols: dict, cfg: dict) -> dict[str, np.ndarray]:
    """50 / 25 / 25 train / val / test index arrays (the paper's split).

    `train.split: hash` draws each event's split from its key (`event_uniform`) instead of permuting the loaded
    event groups; without it every arm splits as before.
    """
    tcfg = cfg["train"]
    seed = int(tcfg["seed"])
    n = len(cols["isTight"])
    all_idx = np.arange(n)

    if tcfg.get("split") == "hash":
        u = event_uniform(cols, seed)
        t_frac = float(tcfg["test_size"])
        v_hi = t_frac + (1. - t_frac) * float(tcfg["val_size"])
        idx_te, idx_va, idx_tr = all_idx[u < t_frac], all_idx[(u >= t_frac) & (u < v_hi)], all_idx[u >= v_hi]
        log.info("Split (hash of the event key): train=%d (%.0f%%) val=%d (%.0f%%) test=%d (%.0f%%)",
                 len(idx_tr), 100 * len(idx_tr) / n, len(idx_va),
                 100 * len(idx_va) / n, len(idx_te), 100 * len(idx_te) / n)
        return {"train": idx_tr, "val": idx_va, "test": idx_te}

    keep, test = split_by_event(cols, float(tcfg["test_size"]), seed)
    idx_te = all_idx[test]
    idx_tv = all_idx[keep]
    tr, va = split_by_event(cols, float(tcfg["val_size"]), seed + 1, sel=idx_tv)
    idx_tr, idx_va = idx_tv[tr], idx_tv[va]

    log.info("Split: train=%d (%.0f%%) val=%d (%.0f%%) test=%d (%.0f%%)",
             len(idx_tr), 100 * len(idx_tr) / n, len(idx_va),
             100 * len(idx_va) / n, len(idx_te), 100 * len(idx_te) / n)
    return {"train": idx_tr, "val": idx_va, "test": idx_te}
