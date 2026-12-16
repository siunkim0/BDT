"""Closure-test plots drawn with the project's own ROOT plotter.

Same numbers as `deck_figs.py --transfer`, drawn through
`/data6/Users/snuintern2/hi/track/Tools/Plotter.py::ComparisonCanvas` so they
match the house style used everywhere else (padUp/padDown, filled stack, hatched
stat band, "Data / Pred" ratio pad).

The mapping onto that class:

    drawData(...)        <- Observed  = sum of w over TIGHT muons (TTLJ truth)
    drawBackgrounds(...) <- Expected  = sum of w*F over LOOSE-and-NOT-TIGHT muons
    drawRatio()          -> Observed / Expected

Two environments are needed and neither has both halves, so this runs in two
passes over the same file:

    # 1. torch + awkward live in the venv; ROOT does not
    .venv-fakeflavor/bin/python -m neuralff.closure_root --dump

    # 2. ROOT lives in the container; torch does not. LCG's ROOT is a CentOS-7
    #    build and dies on ai-tamsa1 with libssl.so.10, hence singularity.
    singularity exec /data6/Users/snuintern2/private-el9.sif bash -c '...
        micromamba activate Nano; python -m neuralff.closure_root --draw'
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

PLOTTER_DIR = str(Path(__file__).resolve().parent)

# Observable -> (bin edges, x-axis title). Same six as the matplotlib version.
VARS = {
    "mu_conept": (np.array([10, 12, 14, 17, 20, 25, 30, 40, 50, 70, 100, 200.]),
                  "p_{T}^{corr}(#mu^{fake}) [GeV]"),
    # Raw pT alongside the cone-corrected one: conePt = pt x (1 + max(0, iso-0.1)),
    # so the pair shows whether a mis-modelled closure lives in the pT itself or
    # in the isolation correction applied on top of it.
    "mu_pt": (np.array([10, 12, 14, 17, 20, 25, 30, 40, 50, 70, 100, 200.]),
              "p_{T}(#mu^{fake}) [GeV]"),
    # The pT of the muon's SOURCE jet (Muon_jetIdx -> the pre-cleaning Jet
    # collection, fake.cc), which is the pt axis of nff_jet.yaml's binned map.
    # NaN for a jet-less muon, and np.histogram drops NaN, so this panel covers
    # only the muons that HAVE a jet -- on both sides, so it still closes.
    "jet_pt": (np.array([10, 12, 14, 17, 20, 25, 30, 40, 50, 70, 100, 200.]),
               "p_{T}(jet^{#mu, fake}) [GeV]"),
    # SIGNED eta, as AN-25-154 Fig. 50/51 plot it, in the same 0.2-wide bins
    # |eta| used. The map and every arm are functions of |eta|, so the folded
    # and unfolded versions carry identical information and the estimator is
    # symmetric about 0 by construction; this is a display choice that costs
    # half the events per bin and buys a left/right asymmetry check.
    "mu_eta": (np.linspace(-2.4, 2.4, 25), "#eta(#mu^{fake})"),
    "ev_met": (np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 130, 170, 400.]),
               "PUPPI E_{T}^{miss} [GeV]"),
    "ev_mt": (np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 130, 170, 400.]),
              "M_{T}(#mu, E_{T}^{miss}) [GeV]"),
    "ev_njet40": (np.arange(0.5, 7.5), "N_{jets} (p_{T} > 40 GeV)"),
    "ev_awayjet_pt": (np.array([40, 50, 60, 70, 85, 100, 120, 150, 200, 300, 600.]),
                      "p_{T}(away jet) [GeV]"),
}

# Theory variations of the APPLICATION sample -> the parquet column that carries
# w_var / w_nominal for it. `--weight-vars` selects from this; `nom` is the
# unreweighted run and is what every figure outside plots/scale/ uses.
#
# The measurement side cannot be varied and does not need to be: QCD_MuEnriched
# is pythia8 and has no LHEScaleWeight branch at all (nPSWeight == 1 as well),
# so both the binned map and the network are frozen while the sample they are
# applied to moves. That is exactly how a data-measured fake rate behaves.
#
# The index map is NanoAOD's own 9-entry ordering, verified from the branch doc
# string in all eight eras (nominal at [4], mean exactly 1.0):
#   [0] R.5 F.5  [1] R.5 F1  [2] R.5 F2  [3] R1 F.5  [4] R1 F1 (nominal)
#   [5] R1  F2   [6] R2  F.5 [7] R2  F1  [8] R2 F2
# fake.cc writes the raw vector under these names rather than calling
# AnalyzerCore::GetScaleVariation(), which assumes the 8-entry convention and is
# off by one for every "up" on these files.
SCALE_VARS = {
    "nom":   None,
    "mufup": "w_scale5",        # renscfact 1,   facscfact 2
    "mufdown": "w_scale3",        # renscfact 1,   facscfact 0.5
    "murup": "w_scale7",        # renscfact 2,   facscfact 1
    "murdown": "w_scale1",        # renscfact 0.5, facscfact 1
    "isrup": "w_isr_up",
    "isrdown": "w_isr_dn",
    "fsrup": "w_fsr_up",
    "fsrdown": "w_fsr_dn",
}

# How a variation is named on a ROOT page. TLatex, so no en-dashes and no
# unicode multiplication sign — see the figure conventions in CLAUDE.md.
SCALE_TITLE = {
    "nom": "", "mufup": "#mu_{F}#times2", "mufdown": "#mu_{F}/2",
    "murup": "#mu_{R}#times2", "murdown": "#mu_{R}/2",
    "isrup": "ISR#times2", "isrdown": "ISR/2",
    "fsrup": "FSR#times2", "fsrdown": "FSR/2",
}

# §4u's ttbar modelling variations, and the reason they are a SEPARATE table.
#
# These are dedicated retuned SAMPLES, not weights: TTTo2L2Nu_TuneCP5up et al.
# share no events with the nominal, so there is nothing to multiply `weight` by
# and `--weight-vars` must keep refusing them. They reach the label the same way
# a weight variation does — the dump stamps `<era>_<var>` into `era_label`, which
# is what lets --era-table collate the set — so only the *display* side is
# shared, through split_label() / era_display() below.
#
# Two consequences that belong next to the names, because both bite the reader
# of the numbers rather than the writer of the code:
#   - the variations exist only for TTLL (dileptonic). There is no
#     TTToSemiLeptonic_TuneCP5up, so §4u is not comparable to §4l's TTLJ.
#   - the shift against nominal carries a FULL statistical error. §4l's
#     correlated-error cancellation (same rows, delta method) does not apply.
TUNE_TITLE = {
    "cp5up": "CP5 up", "cp5down": "CP5 down",
    "cr1": "CR1 (QCD-inspired)", "cr2": "CR2 (gluon move)",
    "hdampup": "h_{damp}#times2", "hdampdown": "h_{damp}/2",
    "mtopdown": "m_{t} = 171.5", "mtopup": "m_{t} = 173.5",
}

# Every suffix `era_label` may carry, for the display helpers only.
LABEL_TITLE = {**SCALE_TITLE, **TUNE_TITLE}

# The AN-25-154 Fig. 50 observables, for the trilepton closure (--trilepton),
# in grid order: three columns, two rows.
#
# Row 1 is the AN's mu-mu-mu row verbatim. Row 2 is the SAME two opposite-sign
# pairs under the other ordering — by |M - mZ| instead of by mass — plus eta of
# the fake candidate, which the AN draws only in its e-mu-mu row. (Fig. 50's two
# p_T(l^fake) panels are the same variable in the two channels, not two
# different quantities.)
#
# The e-mu-mu channel now exists too, as VARS_TRILEP_EMM below — this comment
# used to say it was unreachable, which it was until elecfake.cc grew a tree.
#
# BINNING IS THE AN'S, EXACTLY. ClosFakeRate.cc fills every mass with
# (200, 0, 200) and pT with (300, 0, 300), i.e. 1 GeV, and the 3Mu nonprompt eta
# with (48, -2.4, 2.4), i.e. 0.1. Fig. 50 prints "Events / 5 GeV", so it is a
# rebin by 5 for mass and pT and by 2 for eta. An earlier version of this dict
# used coarse variable-width edges on the assumption that the sample was thin;
# it is not — Observed is ~390 weighted events, the same order as the AN's own
# mu-mu-mu row — so the AN's fixed bins are reproduced instead of approximated.
_MASSBINS = np.arange(0., 205., 5.)          # [0, 200] in 5 GeV, as Fig. 50
_ETABINS = np.arange(-2.4, 2.5, 0.2)         # 0.2, as Fig. 50
_PTBINS  = np.arange(0., 305., 5.)          # [0, 300] in 5 GeV, as Fig. 50's pT
_M3LBINS = np.arange(0., 410., 10.)         # [0, 400] in 10 GeV, trilepton mass
VARS_TRILEP = {
    "pair_lowM_mass":  (_MASSBINS, "M(#mu^{+}#mu^{-})_{<} [GeV]"),
    "pair_highM_mass": (_MASSBINS, "M(#mu^{+}#mu^{-})_{>} [GeV]"),
    "nonprompt_pt":    (_MASSBINS, "p_{T}^{corr}(#mu^{fake}) [GeV]"),
    "ZCand_mass":      (_MASSBINS, "M(#mu^{+}#mu^{-}) closest to m_{Z} [GeV]"),
    "nZCand_mass":     (_MASSBINS, "M(#mu^{+}#mu^{-}) other pair [GeV]"),
    "nonprompt_eta":   (_ETABINS,  "#eta(#mu^{fake})"),
    # Not in Fig. 50. Added for the DY closure, where the OS pair closest to
    # m_Z is a real Z: its mass is the region's own sanity check and its pT is
    # the recoil the fake muon lives beside. Both have been branches since the
    # tree was defined (closnff.cc:385-398); the ttbar npz written before this
    # simply do not carry them, and vars_for() drops them there.
    # Neither takes _MASSBINS: on ttbar 2.3% of ZCand_pt and 22.1% of m3l fall
    # above 200 GeV, and this dump refuses to draw the overflow. pT gets
    # ClosFakeRate's own pT range (300 GeV, rebinned by 5 like the AN's), m3l a
    # 400 GeV range in 10 GeV bins — a trilepton mass simply lives higher than
    # a dilepton one.
    "ZCand_pt":        (_PTBINS,   "p_{T}(#mu^{+}#mu^{-}) closest to m_{Z} [GeV]"),
    "m3l":             (_M3LBINS,  "M(#mu#mu#mu) [GeV]"),
}

# The e-mu-mu row of Fig. 50: M(mu+ mu-), pT(l^fake), eta(l^fake). Three panels,
# not six — that is the whole row, and there is no second opposite-sign pair to
# order, because 1E2Mu has exactly one.
#
# Same rebinning rule as above, applied to ClosFakeRate.cc's 1E2Mu fills:
# pair/mass (200, 0, 200) and nonprompt/pt (300, 0, 300) rebin by 5 to 5 GeV,
# and nonprompt/eta is (50, -2.5, 2.5) — so rebin by 2 gives 0.2, the SAME width
# as the mu-mu-mu row's, over the wider +-2.5 the electron acceptance reaches.
#
# eta here is the ordinary eta, not scEta: ClosFakeRate.cc:280 fills
# nonprompt.Eta(), and this figure exists to be laid next to the AN's. The fake
# rate itself is still looked up on |scEta| — the map's axis and the plot's axis
# are simply different quantities, and closnff.cc writes both.
_ETABINS_EMM = np.arange(-2.5, 2.6, 0.2)
VARS_TRILEP_EMM = {
    "pair_mass":     (_MASSBINS,     "M(#mu^{+}#mu^{-}) [GeV]"),
    "nonprompt_pt":  (_MASSBINS,     "p_{T}(l^{fake}) [GeV]"),
    "nonprompt_eta": (_ETABINS_EMM,  "#eta(l^{fake})"),
}

# The OS dimuon channel (closnff channel 2), i.e. the region bkg.cc actually
# deploys the matrix method in. `pair_mass` / `pair_pt` are the SAME branches
# 1E2Mu uses -- closnff fills them with M(mu1 mu2) / pT(mu1 mu2) there -- so no
# new branch was needed. `ev_met` and `ev_njet` are in the set because they are
# what bkg.cc cuts on (MET > 40, njet >= 2), so the closure can be read as a
# function of the cuts that define the deployment region.
#
# Deliberately absent: m3l, ZCand_*, nZCand_*, pair_lowM|highM_* all need three
# leptons. closnff leaves them as default-constructed Particles, i.e. 0.0 and
# NOT the -999 sentinel, so a panel built on them would look like a real
# distribution piled up at zero rather than failing.
VARS_DIMU = {
    "pair_mass":     (_MASSBINS,    "M(#mu#mu) [GeV]"),
    "pair_pt":       (_PTBINS,      "p_{T}(#mu#mu) [GeV]"),
    "nonprompt_pt":  (_MASSBINS,    "p_{T}(#mu^{fake}) [GeV]"),
    "nonprompt_eta": (_ETABINS,     "#eta(#mu^{fake})"),
    "ev_met":        (_PTBINS,      "PUPPI E_{T}^{miss} [GeV]"),
    "ev_njet":       (np.arange(-0.5, 8.5), "N_{jets} (p_{T} > 20 GeV)"),
}

# Which tree slots carry which flavour, per channel, in slot order. closnff.cc
# fills mu1..mu3 and el1 on every row and sentinels the ones the channel does
# not use, so this table — not the row contents — is what says how many leptons
# there are and what each one is.
# `2mu_ss` is closnff channel 3: the SAME-SIGN dimuon region. Same two slots,
# same cuts and same branches as `2mu` (channel 2) -- only the charge sum
# differs, and closnff decides it once, at the channel split.
#
# It exists because the OS region is structurally unusable: its sideband is
# 99.46% both-prompt (DY_CLOSURE_STATUS.md 2c), real Z->mumu with a *prompt*
# muon failing tight isolation, so the matrix method predicted 5,053 fakes
# against a truth of 21.5. Z->mumu is opposite-sign by construction, so
# same-sign removes exactly that contamination and keeps the fakes.
#
# `2e1mu` is closnff channel 4 (2026-10-13, tag closdyee): Z->ee + ONE muon.
# The electrons tag the Z and are NOT fake-rate slots -- the closure requires
# both of them tight offline (--select 'el1_isTight == 1, el2_isTight == 1'),
# so the muon is the only lepton that can fail and only the muon fake factor
# enters. dump_trilepton refuses the channel without that select (see the guard
# there). pair_mass / pair_pt are M(ee) / pT(ee) there, ZCand_mass the same.
# `3mu_z` (2026-10-28, the DATA validation) reads the same channel-0 rows as
# `3mu` but treats them like 2e1mu: the OS pair closest to the Z
# (closnff's ZCand) is the tag, both its muons must be tight, and ONLY the
# remaining same-sign muon (`nonprompt_slot`) is a fake-rate slot. It is built
# per row as a virtual `np_` slot in dump_trilepton. Events whose OTHER OS
# pairing is also inside the Z window are vetoed (which muon is the Z's is then
# ambiguous). The Z cuts are part of the channel's definition, not a --select.
CHANNEL_CODE = {"3mu": 0, "1e2mu": 1, "2mu": 2, "2mu_ss": 3, "2e1mu": 4,
                "3mu_z": 0, "3mu_zraw": 0}
CHANNEL_SLOTS = {
    "3mu":    [("mu1_", "mu"), ("mu2_", "mu"), ("mu3_", "mu")],
    "1e2mu":  [("mu1_", "mu"), ("mu2_", "mu"), ("el1_", "el")],
    "2mu":    [("mu1_", "mu"), ("mu2_", "mu")],
    "2mu_ss": [("mu1_", "mu"), ("mu2_", "mu")],
    "2e1mu":  [("mu1_", "mu")],
    "3mu_z":  [("np_", "mu")],
    "3mu_zraw": [("np_", "mu")],
}
# Z window of the tag pair and of the ambiguity veto in `3mu_z`, GeV.
Z_WINDOW_3MU_Z = 15.0
# The one primary dataset each channel's DATA rows may come from. A closnff data
# job writes every channel it finds (there is no PD overlap removal), so a
# DoubleMuon file also holds 1E2Mu rows and a SingleElectron file 3Mu rows;
# reading a channel from two PDs double counts. Enforced on files whose rows
# are data (isData), MC files are unaffected.
CHANNEL_DATA_PD = {"3mu": {"DoubleMuon"}, "3mu_z": {"DoubleMuon"}, "3mu_zraw": {"DoubleMuon"},
                   "1e2mu": {"MuonEG"}, "2mu": {"SingleMuon"},
                   "2mu_ss": {"SingleMuon"}, "2e1mu": {"SingleElectron", "EGamma"}}
VARS_EEM = {
    "pair_mass":     (_MASSBINS,    "M(e^{+}e^{-}) [GeV]"),
    "pair_pt":       (_PTBINS,      "p_{T}(e^{+}e^{-}) [GeV]"),
    "nonprompt_pt":  (_MASSBINS,    "p_{T}(#mu^{fake}) [GeV]"),
    "nonprompt_eta": (_ETABINS,     "#eta(#mu^{fake})"),
    "ev_met":        (_PTBINS,      "PUPPI E_{T}^{miss} [GeV]"),
    "ev_njet":       (np.arange(-0.5, 8.5), "N_{jets} (p_{T} > 20 GeV)"),
    "m3l":           (_M3LBINS,     "M(ee#mu) [GeV]"),
}
VARS_ZMM = {
    "ZCand_mass":    (_MASSBINS,    "M(#mu^{+}#mu^{-})_{Z} [GeV]"),
    "ZCand_pt":      (_PTBINS,      "p_{T}(#mu^{+}#mu^{-})_{Z} [GeV]"),
    "nonprompt_pt":  (_MASSBINS,    "p_{T}(#mu^{fake}) [GeV]"),
    "nonprompt_eta": (_ETABINS,     "#eta(#mu^{fake})"),
    "ev_met":        (_PTBINS,      "PUPPI E_{T}^{miss} [GeV]"),
    "ev_njet":       (np.arange(-0.5, 8.5), "N_{jets} (p_{T} > 20 GeV)"),
    "m3l":           (_M3LBINS,     "M(3#mu) [GeV]"),
}
CHANNEL_VARS = {"3mu": VARS_TRILEP, "1e2mu": VARS_TRILEP_EMM,
                "2mu": VARS_DIMU, "2mu_ss": VARS_DIMU, "2e1mu": VARS_EEM,
                "3mu_z": VARS_ZMM, "3mu_zraw": VARS_ZMM}


MU_MASS = 0.10566


def _raw_zpair_3mu(ch: dict) -> dict:
    """`3mu_zraw` (2026-10-30): redo closnff's Z pairing with RAW muon 4-vectors.

    closnff pairs the cone-pT-SCALED muons (the AN's ClosFakeRate convention,
    closnff.cc:429-484), so a failing third muon enters the pairing and the
    nZCand mass with its cone-corrected momentum. Here the same choice is made
    from mu{i}_pt/eta/phi (raw) and mu{i}_charge: the two OS pairs are (ss_a, os)
    and (ss_b, os), ZCand is the one closer to 91.2, the fake candidate is the
    other same-sign muon. Returns the replacement branches plus `raw_ok`
    (|sum q| = 1 and both raw OS masses > 12, the analyzer's M > 12 redone raw).
    """
    pt = np.stack([np.asarray(ch[f"mu{i}_pt"], dtype=np.float64) for i in (1, 2, 3)])
    eta = np.stack([np.asarray(ch[f"mu{i}_eta"], dtype=np.float64) for i in (1, 2, 3)])
    phi = np.stack([np.asarray(ch[f"mu{i}_phi"], dtype=np.float64) for i in (1, 2, 3)])
    q = np.stack([np.asarray(ch[f"mu{i}_charge"]).astype(np.float64) for i in (1, 2, 3)])
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    e = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + MU_MASS ** 2)
    qs = q.sum(axis=0)
    raw_ok = np.abs(qs) == 1
    sgn = np.sign(qs)
    # the OS muon is the one whose charge differs from the sum's sign
    is_os = (q != sgn[None, :])
    os_i = np.argmax(is_os, axis=0)
    ss = np.array([[1, 2], [0, 2], [0, 1]])[os_i]           # the two same-sign slots
    n = pt.shape[1]; r = np.arange(n)
    def pair(a, b):
        E, X, Y, Z = (e[a, r] + e[b, r], px[a, r] + px[b, r], py[a, r] + py[b, r], pz[a, r] + pz[b, r])
        return np.sqrt(np.maximum(E ** 2 - X ** 2 - Y ** 2 - Z ** 2, 0.)), np.hypot(X, Y)
    mA, ptA = pair(ss[:, 0], os_i); mB, ptB = pair(ss[:, 1], os_i)
    a_is_z = np.abs(mA - 91.2) < np.abs(mB - 91.2)
    raw_ok &= (mA > 12) & (mB > 12)
    np_i = np.where(a_is_z, ss[:, 1], ss[:, 0])
    return {"nonprompt_slot": np_i + 1,
            "ZCand_mass": np.where(a_is_z, mA, mB), "ZCand_pt": np.where(a_is_z, ptA, ptB),
            "nZCand_mass": np.where(a_is_z, mB, mA), "nZCand_pt": np.where(a_is_z, ptB, ptA),
            "raw_ok": raw_ok}


def _np_slot_3mu_z(ch: dict, raw: bool = False, zwin: float = Z_WINDOW_3MU_Z,
                   min_dr: float = 0.) -> tuple[dict, np.ndarray]:
    """`3mu_z`: add the virtual `np_` slot and redefine region / n_fail.

    raw=True (`3mu_zraw`) first replaces nonprompt_slot / ZCand_* / nZCand_* with
    the raw-4-vector pairing of _raw_zpair_3mu; nonprompt_pt/eta/phi follow the
    new fake candidate (nonprompt_pt stays its cone pT, as closnff defines it).
    zwin (`--z-window`, default 15 GeV) is the half-width of BOTH the Z-tag window
    and the ambiguity veto.

    np_<x> = mu{nonprompt_slot}_<x> per row, for every per-muon branch. The
    returned mask is the channel's own definition: a valid nonprompt slot, both
    Z muons tight, |M(Z) - 91.2| < 15 and the other OS pair NOT in that window.
    region / n_fail then describe the np_ muon alone (SR = it is tight), which
    is what the matrix method with one FR slot needs. nZCand_mass is built by
    closnff from the cone-pT-scaled 4-vector of the np_ muon (closnff.cc:445),
    the same convention as the FR's own conePt axis.
    """
    raw_ok = None
    if raw:
        rp = _raw_zpair_3mu(ch)
        raw_ok = rp.pop("raw_ok")
        ch = {**ch, **rp}
    idx = np.asarray(ch["nonprompt_slot"]).astype(int) - 1
    valid = (idx >= 0) & (idx <= 2)
    if raw_ok is not None:
        valid &= raw_ok
    ii = np.where(valid, idx, 0)
    out = dict(ch)
    for k in ch:
        if k.startswith("mu1_"):
            b = k[4:]
            if all(f"mu{i}_{b}" in ch for i in (2, 3)):
                out["np_" + b] = np.choose(
                    ii, [np.asarray(ch[f"mu{i}_{b}"]) for i in (1, 2, 3)])
    t = np.stack([np.asarray(ch[f"mu{i}_isTight"]).astype(bool) for i in (1, 2, 3)])
    np_t = out["np_isTight"].astype(bool)
    z_tight = (t.sum(axis=0) - np_t.astype(int)) == 2
    zm = np.asarray(ch["ZCand_mass"]).astype(np.float64)
    nzm = np.asarray(ch["nZCand_mass"]).astype(np.float64)
    in_z = np.abs(zm - 91.2) < zwin
    ambiguous = np.abs(nzm - 91.2) < zwin
    out["region"] = np.where(np_t, 0, 1)
    out["n_fail"] = (~np_t).astype(int)
    if raw:
        out["nonprompt_pt"] = out["np_conept"]
        out["nonprompt_eta"] = out["np_eta"]
        out["nonprompt_phi"] = out["np_phi"]
    mask = valid & z_tight & in_z & ~ambiguous
    if min_dr > 0:
        # --np-min-dr: the FR muon must sit dR > min_dr from BOTH other muons. Not in
        # closnff (no lepton-lepton dR anywhere) nor in the FR measurement (1 loose mu);
        # an offline cleanliness cut, 0.7-0.8% of the DY3Lzr10 events at 0.4.
        eta = np.stack([np.asarray(ch[f"mu{i}_eta"], dtype=np.float64) for i in (1, 2, 3)])
        phi = np.stack([np.asarray(ch[f"mu{i}_phi"], dtype=np.float64) for i in (1, 2, 3)])
        r = np.arange(eta.shape[1])
        far = np.ones(eta.shape[1], dtype=bool)
        for k in range(3):
            dphi = np.angle(np.exp(1j * (phi[k] - phi[ii, r])))
            far &= (ii == k) | (np.hypot(eta[k] - eta[ii, r], dphi) > min_dr)
        mask &= far
    return out, mask

# Integrated luminosity per era, in fb^-1, read off the framework's own
# data/Run3_v13_Run2_v9/<era>/Trigger/HLT_Path.json "Full" entry (which is in
# pb^-1). Used only for the per-era panel label — the aggregate keeps the
# rounded 138 fb^-1 the Run 2 figures have always carried. Run 3 is 13.6 TeV.
LUMI_FB = {"2016preVFP": 19.52, "2016postVFP": 16.81, "2017": 41.48,
           "2018": 59.83, "2022": 7.91, "2022EE": 26.67, "2023": 17.79,
           "2023BPix": 9.45,
           # 2024 (NanoAODv15, v15 analyzer): v15 data/Run3_v15_Run2_v15/2024/Trigger/HLT_Path.json "Full"
           "2024": 108.95,
           # Whole-run sums, for the aggregate dumps. Without these an
           # aggregate falls back to the hardcoded "STACK/Run2 138 fb^-1",
           # which would silently mislabel a Run 3 sum.
           "Run2": 138.0, "Run3": 61.82,
           # The data arm (RESULTS 4j) first ran on 2016preVFP + 2016postVFP
           # only, so that pair needs its own sum rather than Run2's 138.
           "2016": 36.33,
           # The trilepton aggregate is labelled Run2ALL, matching
           # plots/closure_root/; same luminosity as Run2.
           "Run2ALL": 138.0}
RUN3_ERAS = ("2022", "2022EE", "2023", "2023BPix", "Run3", "2024")
# Canonical ordering for the per-era table; anything unknown sorts after.
ERA_ORDER = ("2016preVFP", "2016postVFP", "2017", "2018") + RUN3_ERAS


def split_label(lab: str) -> tuple[str, str | None]:
    """`era_label` -> (era, variation or None).

    §4l stamps the theory variation into the label ("Run2_muRup") so that
    --era-table collates a set of variations with no new code. Everything that
    resolves a luminosity or a centre-of-mass energy has to look past that
    suffix, or a Run 3 variation silently draws itself at 13 TeV.

    §4u's ttbar modelling variations ("Run2_cp5up") ride the same suffix even
    though they are separate samples rather than weights, so both tables are
    consulted here. Longest suffix first: `cp5down` and `hdampdown` would
    otherwise never be reached if a shorter key happened to match.
    """
    for v in sorted(LABEL_TITLE, key=len, reverse=True):
        if v != "nom" and lab.endswith(f"_{v}"):
            return lab[: -len(v) - 1], v
        if v == "nom" and lab.endswith("_nom"):
            return lab[:-4], "nom"
    return lab, None


def era_display(lab: str | None) -> str | None:
    """The era label as it should appear on a page: "Run2_muRup" -> "Run2 #mu_{R}#times2"."""
    if not lab:
        return lab
    era, wvar = split_label(lab)
    return era if wvar in (None, "nom") else f"{era} {LABEL_TITLE[wvar]}"


def lumi_info(era: str) -> str:
    """The `lumiInfo` string ComparisonCanvas prints top-right, for one era."""
    era, _ = split_label(era)
    ecm = "13.6TeV" if era in RUN3_ERAS else "13TeV"
    return "L_{int} = %.1f fb^{-1} (%s)" % (LUMI_FB[era], ecm)


def ratio_with_err(num, num_err, den, den_err):
    """Expected/Observed and its statistical error.

    The two are built from disjoint event sets — Observed from the SR, Expected
    from the sideband — so they are uncorrelated and the relative errors add in
    quadrature. Nothing here covers the model's own uncertainty; this is the MC
    statistical error of the closure test and nothing more.
    """
    if den == 0:
        return float("nan"), float("nan")
    r = num / den
    if num == 0:
        return r, abs(num_err / den)
    return r, abs(r) * float(np.hypot(num_err / num, den_err / den))


# NOTE: FLAT_LABEL / ARM_LABEL / est_label used to live here and produced the
# legend "QCD binned map   [0.834]" / "neural + sv_masssum, N_{const} [0.901]" /
# "stat (Expected)".  The user asked for plain `binned` / `neural` / `stat` with
# no ratio in brackets; summary() emits those literals directly and NOTHING else
# reads these names.  They were deleted rather than left dead so the old legend
# cannot come back by someone re-wiring them.  Do not reintroduce.
# (deck_figs.py has its OWN unrelated ARM_LABEL -- that one is still in use.)


def ests_in(d, args) -> list[str]:
    """Estimators carried by an npz, optionally narrowed by --only-arms.

    The bar-chart figure wants every arm in the file, but drawing 12 estimators
    x 6 observables is 72 canvases and a 12-series summary nobody can read. So
    one dump carries them all and the drawing passes select.
    """
    ests = [str(e) for e in d["estimators"]]
    want = getattr(args, "only_arms", None)
    if not want:
        return ests
    sel = [a for a in want.split(",") if a]
    missing = [a for a in sel if a not in ests]
    if missing:
        raise SystemExit(f"{missing} not in the npz (has {ests})")
    return sel


def vars_for(d) -> dict:
    """Which observable set an npz was built with.

    The drawing passes take the answer from the file rather than from a flag, so
    a per-muon npz can never be drawn with trilepton axes or vice versa, and a
    3Mu npz can never be drawn with the e-mu-mu row's three panels.
    """
    if "trilepton" not in d.files:
        # Filter to what this file actually carries: VARS grows over time
        # (mu_eta was added after the first per-muon npz were written) and a
        # missing key would raise deep inside the histogram loop instead of
        # simply not drawing a panel that was never dumped.
        return {k: v for k, v in VARS.items() if f"{k}__edges" in d.files}
    # Older trilepton npz files predate the channel key and are all 3Mu.
    chan = str(d["channel"][0]) if "channel" in d.files else "3mu"
    # Filtered for the same reason as the per-muon branch above: CHANNEL_VARS
    # grows (ZCand_pt and m3l were added for the DY closure), and an npz written
    # before an entry existed must simply not draw that panel rather than raise
    # inside the histogram loop.
    return {k: v for k, v in CHANNEL_VARS[chan].items()
            if f"{k}__edges" in d.files}


def estimators(args) -> list[str]:
    """"flat" plus every requested neural arm, in the order given.

    `--arms` replaced the old fixed ("flat", "neural") pair so the jet-local
    feature sets can be drawn on the same canvas as the binned map. A single
    `--arm paper5` still works and reproduces the previous behaviour.
    """
    arms = [a for a in args.arms.split(",") if a]
    return ["flat"] + arms


# ---- the per-flavour closure split ----------------------------------------
#
# Codes are fake.cc's (0=b 1=c 2=uds 3=g 4=pileup) plus two that are REAL
# classes rather than sentinels:
#   -1  jet-less   the fake has no matched source jet. Carries the Run 3
#                  pathology (map 8.34 in ttbar R3) and must never be dropped.
#   -9  unlabelled trilepton only: 0 or >1 non-prompt leptons, so "the fake's
#                  flavour" is not defined. Kept ONLY so the per-category sums
#                  can be checked against the inclusive total; it is not a
#                  physics category and the figure omits it.
# Order is load-bearing: it is the order the split figure plots.
BYFLAV_CATS = [(0, "b"), (1, "c"), (2, "uds"), (3, "g"), (4, "pileup"),
               (-1, "jetless"), (-9, "unlabelled")]


def by_flavour_sums(out: dict, flav, w, tight, fail, F, ests, log) -> None:
    """Per-category truth and expected sums, in the caller's existing pass.

    This exists so the per-flavour figure costs 1 dump per cell instead of 7.
    The numbers used to come from re-running the whole dump once per category
    with `--select 'fake_flavor == N'`; at 7 categories x 4 regions x 10 labels
    that is 280 passes over the same trees, and the figure could then disagree
    with the closure it sat beside because they came from different files.

    Every category is written even when empty, so the npz schema does not
    depend on which flavours a particular era happened to contain.

    The sums are ASSERTED against the inclusive totals the caller already
    wrote. That check is the whole safety argument for computing them here: if
    the categories do not partition the rows, the figure is wrong in a way no
    amount of looking at it would reveal.
    """
    flav = np.asarray(flav)
    names = [n for _c, n in BYFLAV_CATS]
    out["flavsplit__cats"] = np.array(names)
    for code, name in BYFLAV_CATS:
        m = flav == code
        mt, mf = m & tight, m & fail
        out[f"flavsplit__{name}__truth"] = np.array([w[mt].sum()])
        out[f"flavsplit__{name}__truth_err"] = np.array(
            [np.sqrt((w[mt] ** 2).sum())])
        for est in ests:
            we = w[mf] * F[est][mf]
            out[f"flavsplit__{name}__exp_{est}"] = np.array([we.sum()])
            out[f"flavsplit__{name}__exp_{est}_err"] = np.array(
                [np.sqrt((we ** 2).sum())])

    # Partition check. rtol, not equality: these are different summation
    # ORDERS over the same float64 values, so the last bits legitimately differ.
    def _close(a, b):
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)

    tot = sum(out[f"flavsplit__{n}__truth"][0] for n in names)
    if not _close(tot, out["truth_total"][0]):
        raise SystemExit(
            f"--by-flavour: category truth sums to {tot!r} but truth_total is "
            f"{out['truth_total'][0]!r}. The categories do not partition the "
            f"rows — an unexpected flavour code is present.")
    for est in ests:
        te = sum(out[f"flavsplit__{n}__exp_{est}"][0] for n in names)
        if not _close(te, out[f"total_{est}"][0]):
            raise SystemExit(
                f"--by-flavour: category exp_{est} sums to {te!r} but "
                f"total_{est} is {out[f'total_{est}'][0]!r}.")

    unseen = sorted(set(np.unique(flav).tolist()) - {c for c, _n in BYFLAV_CATS})
    if unseen:
        raise SystemExit(f"--by-flavour: flavour codes {unseen} are not in "
                         f"BYFLAV_CATS; the partition check passed only by "
                         f"accident. Add them or fix the input.")
    log.info("by-flavour: %s", "  ".join(
        f"{n} {out[f'flavsplit__{n}__truth'][0]:.4g}" for n in names
        if out[f"flavsplit__{n}__truth"][0] != 0))


def weight_vars(args) -> list[str]:
    """The theory variations to dump, defaulting to the nominal weight alone.

    Without `--weight-vars` this is `["nom"]` and `dump()` behaves exactly as it
    did before the flag existed, writing one npz to `--npz` unchanged. With it,
    `--npz` must carry a `{var}` placeholder — otherwise every variation would
    write over the same file and only the last would survive, silently.
    """
    if not getattr(args, "weight_vars", None):
        return ["nom"]
    wvars = [v for v in args.weight_vars.split(",") if v]
    unknown = [v for v in wvars if v not in SCALE_VARS]
    if unknown:
        raise SystemExit(f"--weight-vars: unknown {unknown}; known are "
                         f"{sorted(SCALE_VARS)}")
    if len(wvars) > 1 and "{var}" not in str(args.npz):
        raise SystemExit("--weight-vars with more than one variation needs "
                         "'{var}' in --npz, e.g. "
                         "--npz 'neuralff/plots/scale/Run2_{var}.npz'")
    return wvars


def dump(args) -> None:
    """Pass 1: compute Observed/Expected per bin and save to npz."""
    from src.utils import get_logger, load_yaml
    from . import data as D
    from .fakefactor import FakeFactor
    from .transfer import flat_fake_rate, EXTRA_COLUMNS
    from fakeflavor.closure import FR_CLAMP_HI, FR_CLAMP_LO

    log = get_logger("neuralff.closure_root")
    cfg = load_yaml(args.config)
    # --select is ANDed into the config's own block rather than replacing it,
    # so a config that already declares a region (nff_data.yaml's MeasReg) keeps
    # it. data.select_columns() then loads the columns and apply_select() logs
    # the kept fraction — nothing else here has to know about the cut.
    if getattr(args, "select", None):
        triples = [t.split() for t in args.select.split(",") if t.strip()]
        if any(len(t) != 3 for t in triples):
            raise SystemExit(f"--select: expected 'col op val' triples, got "
                             f"{args.select!r}")
        cfg.setdefault("select", {}).setdefault("all", []).extend(
            [[c, o, float(v)] for c, o, v in triples])
        log.info("Extra select: %s", cfg["select"]["all"])
    ests = estimators(args)
    arms = ests[1:]

    # Every arm needs its own columns, because the feature sets differ. Load the
    # union once: data.load takes `extra`, and a column asked for twice is
    # de-duplicated inside it.
    # Every observable we histogram has to be loaded, not just the model
    # inputs — otherwise adding a variable to VARS raises a KeyError deep in
    # the histogram loop instead of at load time.
    extra = list(EXTRA_COLUMNS) + list(VARS)
    # `flavor` is not a model input and not an observable, so it only gets
    # loaded when the split is actually asked for.
    if getattr(args, "by_flavour", False):
        extra.append(getattr(args, "flavour_col", "flavor") or "flavor")
    # Theory variations of the application sample. Their columns ride in through
    # the same `extra` list; the reweighting itself happens at fill time, below.
    wvars = weight_vars(args)
    wcols = [SCALE_VARS[v] for v in wvars if SCALE_VARS[v]]
    if wcols:
        # Fail here, by name, rather than inside ak.from_parquet: the `nff` and
        # `nffb` parquets predate these branches and the message that comes out
        # of awkward does not say which tag is needed.
        import pyarrow.parquet as pq
        have = set(pq.ParquetFile(Path(args.ntuples)).schema_arrow.names)
        missing = sorted(set(wcols) - have)
        if missing:
            raise SystemExit(
                f"{args.ntuples} has no {missing}. The theory-variation "
                f"columns only exist in the `nffs` tag — skim "
                f"samples_nffs.yaml / samples_nffs3.yaml first.")
    extra += wcols
    ffs = {}
    for arm in arms:
        ffs[arm] = FakeFactor(Path(args.models) / f"nff_{args.source}_{arm}.pt")
        extra += list(ffs[arm].enc.numerical)
        extra += [c for c in ffs[arm].enc.categorical if "__isnan" not in c]
    # Any arm's feature set is a valid `feature_set` argument; the union of all
    # of them rides in via `extra`, so the loaded dict serves every model.
    base_set = ffs[arms[0]].feature_set if arms else args.arm
    cols = D.load(Path(args.ntuples), cfg, base_set, extra=sorted(set(extra)))

    # --split restricts to one fold of the TRAINING split, for the self-closure
    # (source == application sample). It has to be applied here: the indices
    # address the array data.load() returns under this config, which is exactly
    # what train.py split, and the --era cut below would renumber the rows.
    #
    # Two guards, because a silent misalignment here would look like a physics
    # result. The folds must agree across arms (they are one split, drawn once
    # per source, not per arm), and the loaded row count must equal their total
    # — if the config's `select:` block has moved since training, or --ntuples
    # points at a different sample, that sum no longer matches and the indices
    # mean nothing.
    if getattr(args, "split", "all") != "all":
        if not arms:
            raise SystemExit("--split needs at least one arm: the fold is read "
                             "from a model checkpoint, and `flat` has none.")
        folds = {a: ffs[a].splits for a in arms}
        ref_arm = arms[0]
        ref = folds[ref_arm]
        for a in arms[1:]:
            for k in ("train", "val", "test"):
                if not np.array_equal(np.asarray(folds[a][k]),
                                      np.asarray(ref[k])):
                    raise SystemExit(
                        f"--split: arm {a} has a different {k} fold from "
                        f"{ref_arm}. These arms were not trained against one "
                        f"split, so no fold is common to them.")
        n_split = sum(len(np.asarray(ref[k])) for k in ("train", "val", "test"))
        n_have = len(np.asarray(cols["weight"]))
        if n_split != n_have:
            raise SystemExit(
                f"--split: {args.ntuples} gives {n_have} rows under this "
                f"config but the split covers {n_split}. The indices address "
                f"the training array, so they are meaningless here — check "
                f"that --ntuples is the sample the arms were TRAINED on and "
                f"that the config's `select:` block is unchanged.")
        idx = np.asarray(ref[args.split])
        keep = np.zeros(n_have, dtype=bool)
        keep[idx] = True
        cols = {k: (v[keep] if hasattr(v, "__len__") and len(v) == n_have else v)
                for k, v in cols.items()}
        log.info("split %s: %d of %d rows (%.1f%%)", args.split,
                 int(keep.sum()), n_have, 100.0 * keep.mean())

    # --era restricts to one era. The per-muon closure has no selection beyond
    # the fake-rate measurement region itself, so this is a straight row cut on
    # the era column rather than a file selection.
    if args.era or args.label:
        lab = args.label or args.era
        if args.era:
            keep = np.asarray(cols["era"]).astype(str) == args.era
            if not keep.any():
                raise SystemExit(f"no rows with era == {args.era}")
            cols = {k: (v[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v)
                    for k, v in cols.items()}
            log.info("era %s: %d of %d rows", args.era, int(keep.sum()), len(keep))

    w_nom = np.asarray(cols["weight"], dtype=np.float64)
    tight = np.asarray(cols["isTight"]).astype(bool)
    fail = ~tight

    # bkg.cc's clamp, applied to the map AND to every arm, exactly as
    # `dump_trilepton` already does (see the block near `fmat` below).
    #
    # This path went unclamped for a long time without anyone noticing, because
    # every arm the study had built was blunt enough never to reach the ceiling:
    # the binned map's f peaks near 0.54 and `sv3` clamps 0 rows. The moment a
    # sharper arm arrived it mattered enormously — F = f/(1-f) has a pole, and
    # `sv3c` read 20.10 unclamped against 0.908 clamped, `sv3mc` 588.7 against
    # 1.024. The clamp is not tuning: measured, the answer is flat from a
    # ceiling of 0.90 to 0.999 and only "no ceiling at all" diverges, so what it
    # removes is a numerical tail rather than a choice.
    #
    # The clipped COUNT is logged and stored, because an arm that needs the
    # clamp is an arm whose estimate rests on the clamp, and that has to be
    # visible beside its closure rather than hidden by it.
    # `compare.official_json: null` means no published map exists for this
    # working point (nff_wp.yaml's matched loose WP, nff_pog.yaml's POG tight),
    # so the `flat` reference has to be MEASURED from the source sample under
    # the same config — era by era, exactly as the published map was measured
    # for the analysis. transfer.py and deck_figs.py already took
    # --source-ntuples for this; dump() was the one consumer that did not, and
    # it used to die inside flat_fake_rate with a message naming a flag that
    # did not exist here.
    #
    # Loaded WITHOUT the --era cut above: measured_maps() keys the tables by
    # era and flat_fake_rate() then looks each row up in its own era's map, so
    # restricting the source to one era would leave the other maps empty.
    src = None
    if cfg["compare"].get("official_json") is None:
        if not args.source_ntuples:
            raise SystemExit(
                f"{args.config} has compare.official_json: null, so the binned "
                f"map must be measured from the source sample — pass "
                f"--source-ntuples (the QCD parquet --source was trained on).")
        src = D.load(Path(args.source_ntuples), cfg, base_set)
        log.info("Measuring the flat map from %s (%d rows)",
                 args.source_ntuples, len(src["isTight"]))

    f_est = {"flat": flat_fake_rate(cols, cfg, args.source_sample, src=src)}
    for arm in arms:
        f_est[arm] = ffs[arm].fake_rate({k: v for k, v in cols.items()})
    F, n_clipped = {}, {}
    for est, f_raw in f_est.items():
        f_raw = np.asarray(f_raw, dtype=np.float64)
        # Rows the binned map has NO cell for (nff_jet.yaml: jet_pt is NaN for
        # a muon with no source jet, `binning.missing_axis: zero`). The map
        # predicts nothing there, so F stays exactly 0 -- the clamp would lift
        # it to 0.001 and count every such row as "leaning on the clamp".
        nopred = np.zeros(len(f_raw), dtype=bool)
        if est == "flat" and cfg["binning"].get("missing_axis") == "zero":
            nopred = ~np.isfinite(np.asarray(cols[D.axis_cols(cfg)[0]],
                                             dtype=np.float64))
        n_clipped[est] = int((((f_raw < FR_CLAMP_LO) | (f_raw > FR_CLAMP_HI))
                              & ~nopred).sum())
        fc = np.clip(f_raw, FR_CLAMP_LO, FR_CLAMP_HI)
        F[est] = np.where(nopred, 0.0, fc / (1.0 - fc))
        if nopred.any():
            log.info("%s: %d of %d rows have no map cell -> F = 0", est,
                     int(nopred.sum()), len(f_raw))
        if n_clipped[est]:
            log.warning("%s: %d of %d rows clipped into [%.3f, %.3f] — this "
                        "estimate leans on the clamp", est, n_clipped[est],
                        len(f_raw), FR_CLAMP_LO, FR_CLAMP_HI)

    # One load, one set of fake factors, N npz. The estimators do not depend on
    # the event weight — `FakeFactor` never sees it and `flat_fake_rate` is a
    # lookup on (conePt, |eta|) — so a theory variation only rescales the fill
    # weight. Re-invoking the module per variation would re-read the parquet and
    # re-run the network for nothing.
    for wvar in wvars:
        wcol = SCALE_VARS[wvar]
        if wcol is None:
            w = w_nom
        else:
            s = np.asarray(cols[wcol], dtype=np.float64)
            log.info("%s: weight x %s  mean %.4f  range [%.3f, %.3f]",
                     wvar, wcol, s.mean(), s.min(), s.max())
            if np.all(s == 1.0):
                log.warning("%s is identically 1 — the sample carries no such "
                            "variation (pythia8 LO?), or the branch never "
                            "got filled", wcol)
            w = w_nom * s

        out = {}
        for var, (edges, _) in VARS.items():
            x = np.clip(np.asarray(cols[var], dtype=np.float64), edges[0],
                        edges[-1] - 1e-9)
            out[f"{var}__edges"] = edges
            # Observed: the truth, identical for both estimators.
            out[f"{var}__obs"] = np.histogram(x[tight], bins=edges,
                                              weights=w[tight])[0]
            out[f"{var}__obs_err"] = np.sqrt(
                np.histogram(x[tight], bins=edges, weights=w[tight] ** 2)[0])
            for est in ests:
                ww = w[fail] * F[est][fail]
                out[f"{var}__exp_{est}"] = np.histogram(x[fail], bins=edges,
                                                        weights=ww)[0]
                out[f"{var}__exp_{est}_err"] = np.sqrt(
                    np.histogram(x[fail], bins=edges, weights=ww ** 2)[0])

        # Totals, so the drawing pass can assert the histograms integrate to the
        # transfer table rather than trusting that they do.
        out["truth_total"] = np.array([w[tight].sum()])
        out["truth_total_err"] = np.array([np.sqrt((w[tight] ** 2).sum())])
        # Raw ROW counts, which are the caveat the bar chart carries in its
        # subtitle. `dump_trilepton` already writes its own `n_events`; without
        # these the bar chart had to re-read the parquet to say how many muons
        # a number rested on, which is a second source of truth for a figure
        # whose whole point is that it agrees with the npz beside it.
        out["n_rows"] = np.array([len(w)])
        out["n_tight"] = np.array([int(tight.sum())])
        for est in ests:
            out[f"n_clipped_{est}"] = np.array([n_clipped[est]])
        for est in ests:
            we = w[fail] * F[est][fail]
            out[f"total_{est}"] = np.array([we.sum()])
            out[f"total_{est}_err"] = np.array([np.sqrt((we ** 2).sum())])
        if getattr(args, "by_flavour", False):
            # Per-muon: `flavor` IS the fake's own flavour, one lepton per row,
            # so no -9 category can arise here (the trilepton dump is where a
            # multi-fake event has to be labelled).
            by_flavour_sums(out, np.asarray(cols[getattr(args, "flavour_col", "flavor") or "flavor"],
                                            dtype=int),
                            w, tight, fail, F, ests, log)
        # The SHIFT from nominal, with the error it actually has.
        #
        # A variation reweights the same rows, so R_var and R_nom are strongly
        # correlated and the marginal errors above overstate the error on their
        # difference by a large factor -- on the 2022 test, by ~5x. Quoting the
        # shift against the marginal error would call a real effect a
        # fluctuation. This is the delta method on the four sums, using the
        # per-row covariance of weighted sums (Cov(sum a_i, sum b_i) = sum
        # a_i b_i); tight and fail are disjoint, so the two blocks are
        # independent and add. Exact to first order, and unlike a bootstrap it
        # costs nothing.
        if wcol is not None:
            wt, wf = w_nom[tight], w_nom[fail]
            s_t, s_f = s[tight], s[fail]
            O0, Ov = wt.sum(), (wt * s_t).sum()
            vO0, vOv, cO = (wt ** 2).sum(), ((wt * s_t) ** 2).sum(), \
                (wt ** 2 * s_t).sum()
            for est in ests:
                a = wf * F[est][fail]
                E0, Ev = a.sum(), (a * s_f).sum()
                vE0, vEv, cE = (a ** 2).sum(), ((a * s_f) ** 2).sum(), \
                    (a ** 2 * s_f).sum()
                gE0, gEv = -1.0 / O0, 1.0 / Ov
                gO0, gOv = E0 / O0 ** 2, -Ev / Ov ** 2
                var = (gO0 ** 2 * vO0 + gOv ** 2 * vOv + 2 * gO0 * gOv * cO
                       + gE0 ** 2 * vE0 + gEv ** 2 * vEv + 2 * gE0 * gEv * cE)
                out[f"shift_{est}"] = np.array([Ev / Ov - E0 / O0])
                out[f"shift_{est}_err"] = np.array([np.sqrt(max(var, 0.0))])
        # The variation rides in the label, which is what makes --era-table
        # collate a set of variations into one table with no new code.
        lab = args.label or args.era
        if getattr(args, "weight_vars", None):
            lab = f"{lab or 'ALL'}_{wvar}"
        if lab:
            out["era_label"] = np.array([lab])
        # Which estimators this file carries, so --draw / --summary / --pair do
        # not have to be given the same --arms list again and cannot disagree
        # with it.
        out["estimators"] = np.array(ests)
        # Where the fake rate was measured, for the --bars caption (`data` =
        # the MeasReg data arm, prompt-subtracted).
        out["source"] = np.array([args.source])

        dest = Path(str(args.npz).replace("{var}", wvar))
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, **out)
        log.info("Wrote %s  (truth %.1f; %s)", dest, out["truth_total"][0],
                 ", ".join(f"{e} {out[f'total_{e}'][0]:.1f}" for e in ests))


def dump_trilepton(args) -> None:
    """Pass 1 for the AN-25-154 Fig. 50 closure, on closnff's `clos` tree.

    This is a different object from the per-muon closure above. There the
    population is loose muons in the fake-rate measurement region; here it is
    trilepton EVENTS in the HcToWA selection, and the prediction is the matrix
    method with its inclusion-exclusion signs:

        Observed(X) = sum_{SR}  w                                   1[X in bin]
        Expected(X) = sum_{SB}  w (-1)^(N_fail+1) prod_fail f/(1-f) 1[X in bin]

    SR = every loose lepton tight, SB = at least one loose-not-tight. The weight
    is `TriLeptonBase::GetFakeWeight` exactly: one factor of f/(1-f) per
    fail-side lepton, alternating sign so the overlaps are not double counted.

    Both channels come out of ONE closnff job (their lepton multiplicities are
    exclusive), so `--channel` selects which half of the tree is used. The sign
    rule is flavour-agnostic — a failing electron counts exactly like a failing
    muon — but the fake rate itself is not: in 1E2Mu the two muon slots are
    evaluated with the muon model and the muon map, and the electron slot with
    the electron ones. That is why this function carries two configs.

    The tree is small (~10^5 events over both samples and four eras), so it is
    read straight with uproot — no parquet step, unlike the 13.6M-row FR ntuple.
    """
    import uproot
    from src.utils import get_logger, load_yaml
    from .fakefactor import FakeFactor
    from .transfer import flat_fake_rate
    # `D` is the event dict below, so the comparison table is imported under
    # another name rather than shadowed.
    from .data import OPS as D_OPS
    from fakeflavor.closure import FR_CLAMP_HI, FR_CLAMP_LO

    log = get_logger("neuralff.closure_root")
    chan = args.channel
    if chan not in CHANNEL_SLOTS:
        raise SystemExit(f"--channel must be one of {sorted(CHANNEL_SLOTS)}")
    slots = CHANNEL_SLOTS[chan]
    V = CHANNEL_VARS[chan]

    ests = estimators(args)
    arms = ests[1:]

    # Per-flavour config, model stem and official-map sample key. The muon entry
    # is what every existing 3Mu invocation already used; the electron entry is
    # only consulted when a slot is an electron, so a 3Mu run never needs
    # enff.yaml or an electron model to exist.
    need_el = any(fl == "el" for _, fl in slots)
    per_flavour = {
        "mu": {"cfg": load_yaml(args.config), "sample": args.source_sample,
               "models": {a: Path(args.models) / f"nff_{args.source}_{a}.pt"
                          for a in arms}},
    }
    # `compare.official_json: null` (nff_wp.yaml's matched loose WP, nff_pog.yaml)
    # means the binned map has to be MEASURED from the source sample instead of
    # read from fr/*.json. Same contract as the per-muon dump() above; done here
    # too so the trilepton closure can be run at a WP with no published map.
    # Only the MUON slot needs it in practice -- enff.yaml keeps its official
    # map -- but it is keyed by flavour so an electron config can set it later.
    if per_flavour["mu"]["cfg"]["compare"].get("official_json") is None:
        if not args.source_ntuples:
            raise SystemExit(
                f"{args.config} has compare.official_json: null, so the binned "
                f"map must be measured from the source sample — pass "
                f"--source-ntuples (the QCD parquet --source was trained on).")
        from . import data as D_load
        cfg_mu = per_flavour["mu"]["cfg"]
        per_flavour["mu"]["src"] = D_load.load(
            Path(args.source_ntuples), cfg_mu,
            cfg_mu.get("default_set", "paper5"))
        log.info("Measuring the flat map from %s (%d rows)",
                 args.source_ntuples,
                 len(per_flavour["mu"]["src"]["isTight"]))
    if need_el:
        el_arms = ([a for a in args.arms_el.split(",") if a] if args.arms_el
                   else [f"e{a}" for a in arms])
        if len(el_arms) != len(arms):
            raise SystemExit(f"--arms-el has {len(el_arms)} entries but --arms "
                             f"has {len(arms)}; they are paired by position")
        per_flavour["el"] = {
            "cfg": load_yaml(args.config_el), "sample": args.source_sample_el,
            "models": {a: Path(args.models) / f"nff_{args.source_el}_{e}.pt"
                       for a, e in zip(arms, el_arms)}}
        log.info("1E2Mu slot pairing: %s",
                 ", ".join(f"{a} -> {e}" for a, e in zip(arms, el_arms)))

    ffs = {}
    for fl, spec in per_flavour.items():
        for a, path in spec["models"].items():
            if not path.exists():
                raise SystemExit(f"{path} missing — train the {fl} arm first")
            ffs[(fl, a)] = FakeFactor(path)

    # fake.cc writes -999 / -99 where a quantity does not exist, and skim.py
    # turns those into NaN before training. The models therefore expect NaN, and
    # data.encode() imputes it. Feeding -999 straight in would be a silently
    # wrong input, so the same conversion is applied here.
    FSENT, ISENT = -999.0, -99

    # TTLL only, because that is what the AN runs: chain.sh submits
    # ClosFakeRate on Skim_TriLep_TTLL_powheg and nothing else. TTLJ needs two
    # fake muons to reach a 3-muon final state, so it contributes 0.42% of the
    # Observed — invisible, but there is no reason to carry a sample the
    # reference does not. Pass --closnff-glob to widen it.
    # --era restricts the dump to one era's directory. The era is not a branch
    # (see below — it is derived from the directory name), so this is a file
    # selection, not a row cut, and the default keeps every era exactly as
    # before. Only the leaf of --closnff-glob is reused, so the two options
    # compose: --era 2018 --closnff-glob '*_clos/TT*_powheg.root' gives 2018's
    # TTLL and TTLJ.
    # The directory suffix comes from --closnff-tag, not from a literal, so a
    # second submission under another tag (DY's `closdy`, which carries the
    # OpenJet selection) is reachable per era. Default `clos` keeps every
    # existing command byte-identical.
    glob_pat = (f"{args.era}_{args.closnff_tag}/{Path(args.closnff_glob).name}"
                if args.era else args.closnff_glob)
    # --closnff takes a comma-separated LIST of roots and overlays them: the
    # union of the matches, deduplicated on (directory name, file name), with
    # the LAST root listed winning. One root behaves exactly as before.
    #
    # Why this exists: Run 2 `closttop` cannot be read from a single root.
    # OpenJet/2017_closttop/TTLL_powheg.root is a zero-key stub (an OOM-killed
    # hadd) and the only healthy 2017 tree is the Skip2Mu resubmission, while
    # 2016preVFP / 2016postVFP / 2018 exist only under OpenJet. The overlay
    # takes the healthiest copy of each era without moving files on /gv0.
    #
    # Mixing the two vintages is safe for a --channel 3mu closure BY
    # CONSTRUCTION, not by assumption: closnff.cc:208-214 defines is2Mu as
    # exactly 2 loose muons and is3Mu as exactly 3, so they are mutually
    # exclusive, and `--userflags Skip2Mu` returns only on is2Mu. The 3mu rows
    # are identical between the two tags.
    #
    # MEASURED 2026-09-08 on the one era written under both tags, 2023BPix
    # closdy DYJets: OpenJet has 12,308,761 rows (ch0 5,164 · ch1 3,621 · ch2
    # 12,299,976) and Skip2Mu has 8,785 (ch0 5,164 · ch1 3,621, no ch2). The
    # 3mu and 1E2Mu counts are identical and 5,164 + 3,621 = 8,785 exactly, so
    # Skip2Mu removes channel 2 and nothing else -- and a Skip2Mu file being
    # ~1400x smaller is the flag working, not a truncated job.
    roots = [Path(r) for r in str(args.closnff).split(",") if r]
    by_key, root_of = {}, {}
    for root in roots:
        for f in sorted(root.glob(glob_pat)):
            key = (f.parent.name, f.name)
            by_key[key] = f              # later root wins
            root_of[key] = root
    files = [by_key[k] for k in sorted(by_key)]
    if len(roots) > 1:
        for k in sorted(by_key):
            log.info("overlay: %s/%s <- %s", k[0], k[1], root_of[k])
    # `DYJets*` also matches DYJets_MG / DYJets10to50_MG / DYJetsToMuMu_MiNNLO,
    # which are ALTERNATIVE GENERATORS for the same process, not extra slices.
    # Summing them double-counts DY, silently and by a factor of nearly two:
    # measured, 2016preVFP DY Observed goes 1048.7 -> 2049.4 when DYJets_MG is
    # present. It only started biting when a resubmission produced those files
    # in the closdy directories for the first time.
    drop = [d for d in (getattr(args, "closnff_exclude", "") or "").split(",") if d]
    if drop:
        keep = [f for f in files if not any(d in f.name for d in drop)]
        for f in files:
            if f not in keep:
                log.info("excluded by --closnff-exclude: %s", f.name)
        files = keep
    if not files:
        raise SystemExit(f"no closnff outputs matching {glob_pat} "
                         f"under {args.closnff}")
    log.info("reading %d file(s): %s", len(files),
             ", ".join(sorted({f.name for f in files})))

    # Read CHUNKED and cut rows as they arrive, rather than materialising the
    # whole tree. The 2mu channel is 10-26 M rows per era and ~90% of those are
    # all-tight prompt Z->mumu; every branch for all of them would need well over
    # 10 GB. Those rows contribute to NEITHER sum -- --truth-fake removes them
    # from Observed and they are not in the sideband -- so dropping them here is
    # exactly equivalent to dropping them later, just affordable. The counts are
    # accumulated BEFORE the truth cut so the log still reports the real size of
    # the region.
    code = CHANNEL_CODE[chan]
    prompt_cols = [p + "isPrompt" for p, _ in slots]
    truth_fake = bool(getattr(args, "truth_fake", False))
    # --prompt-sub: the DATA closure. Data rows keep w = 1; MC rows are kept only
    # where every FR-slot lepton is prompt and enter with w -> -k*w, so every
    # weighted sum below is (data - prompt MC) without the code knowing it --
    # the same convention as the data arm's parquet (skim.py). Truth-fake and the
    # flavour split are MC-truth tools and mean nothing on data.
    prompt_sub = bool(getattr(args, "prompt_sub", False))
    prompt_k = float(getattr(args, "prompt_scale", 1.0))
    if prompt_sub and (truth_fake or getattr(args, "by_flavour", False)):
        raise SystemExit("--prompt-sub is the data closure: --truth-fake and "
                         "--by-flavour need MC truth and cannot be combined")
    # 3mu_z + a `label:` block: only the FR slot (np_) is relabelled, by the
    # label block below, which loops over `slots`. The Z muons' tightness is the
    # TREE's (analysis) tight, fixed at read time in _np_slot_3mu_z -- the tag
    # keeps its own definition, as the electrons do in 2e1mu.
    n_drop_pd = {}

    parts = []
    n_chan = n_sr_raw = 0
    for path in files:
        # <era>_<tag>, so the era is everything before the LAST underscore.
        # Not .replace("_clos", ""): that turns `2018_closdy` into `2018dy`,
        # which is not an era the model was trained on -- the guard below would
        # catch it, but only after the whole tree had been read. No era name
        # contains an underscore (2016preVFP, 2022EE, 2023BPix).
        era = path.parent.name.rsplit("_", 1)[0]
        kept = 0
        with uproot.open(path) as f:
            if "clos" not in f:
                log.warning("%s has no `clos` tree — skipping", path)
                continue
            is_data_file = False
            for ch_arr in f["clos"].iterate(step_size="200 MB", library="np"):
                m = ch_arr["channel"].astype(int) == code
                if "isData" in ch_arr and np.asarray(ch_arr["isData"]).astype(bool).any():
                    is_data_file = True
                    pd_ = path.stem.split("_")[0]
                    if pd_ not in CHANNEL_DATA_PD[chan]:
                        n_drop_pd[path.stem] = n_drop_pd.get(path.stem, 0) + int(m.sum())
                        continue
                if chan in ("3mu_z", "3mu_zraw"):
                    ch_arr, mz = _np_slot_3mu_z(ch_arr, raw=(chan == "3mu_zraw"),
                                                zwin=float(getattr(args, "z_window", Z_WINDOW_3MU_Z)),
                                                min_dr=float(getattr(args, "np_min_dr", 0.) or 0.))
                    m &= mz
                reg = np.asarray(ch_arr["region"]).astype(int)
                n_chan += int(m.sum())
                n_sr_raw += int((m & (reg == 0)).sum())
                if prompt_sub and not is_data_file:
                    allp = np.ones(len(m), dtype=bool)
                    for c in prompt_cols:
                        allp &= np.asarray(ch_arr[c]).astype(bool)
                    m &= allp
                if truth_fake:
                    allp = np.ones(len(m), dtype=bool)
                    for c in prompt_cols:
                        allp &= ch_arr[c].astype(bool)
                    m &= (reg == 1) | ~allp
                k = int(m.sum())
                if k == 0:
                    continue
                sub = {kk: np.asarray(v)[m] for kk, v in ch_arr.items()}
                sub["era"] = np.full(k, era, dtype=object)
                sub["sample"] = np.full(k, path.stem, dtype=object)
                parts.append(sub)
                kept += k
        log.info("%-22s %-14s %9d rows kept%s", era, path.stem, kept,
                 "  [data]" if is_data_file else "")
    for stem, k in sorted(n_drop_pd.items()):
        log.info("not read for %s: %s (data from another primary dataset, %d "
                 "channel rows)", chan, stem, k)

    if not parts:
        raise SystemExit(f"no {chan} rows survived the read-time cut in "
                         f"{len(files)} file(s) under {glob_pat}")
    # Trees written at different times carry different branch sets — closnff
    # has gained per-slot `flavor`, `jet_chmult/nemult`, `pass_mu8/17` and the
    # c-arm block over successive submissions, and a glob can straddle two
    # vintages. Take the INTERSECTION and say loudly what was dropped: the old
    # behaviour (`parts[0].keys()`) died with a bare KeyError deep inside a
    # dict comprehension that named a branch but not the file responsible.
    keys = set(parts[0].keys())
    for p_ in parts[1:]:
        keys &= set(p_.keys())
    union = set().union(*(set(p_.keys()) for p_ in parts))
    if union - keys:
        by_file = {}
        for p_ in parts:
            for miss in (union - set(p_.keys())):
                by_file.setdefault(str(p_["sample"][0]) + "/" + str(p_["era"][0]),
                                   []).append(miss)
        log.warning("branch sets differ across the %d file(s) read; dropping %d "
                    "branch(es) present in some but not all: %s",
                    len(parts), len(union - keys),
                    ", ".join(sorted(union - keys)[:12])
                    + (" ..." if len(union - keys) > 12 else ""))
        for src, miss in sorted(by_file.items()):
            log.warning("   %-28s is missing %d of them", src, len(miss))
        log.warning("   -> re-run closnff for the older era(s) if an arm needs "
                    "any of these; slot_cols() will otherwise hand the model "
                    "NaN for those rows.")
    keys = sorted(keys)
    D = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    log.info("Channel %s: %d events in the region, SR %d before the truth cut",
             chan, n_chan, n_sr_raw)

    # Derived, so --select can express bkg.cc's Z veto. The cut is
    # |mll - 91.2| > 15, an OR of two ranges, and --select ANDs `col op val`
    # triples -- it cannot say that. bkg.cc's region is then, in full:
    #   'pair_dmz > 15, pair_mass > 20, ev_njet >= 2, ev_met > 40'
    if "pair_mass" in D:
        D["pair_dmz"] = np.abs(D["pair_mass"].astype(np.float64) - 91.2)

    # The flavour of the fake ITSELF, so a closure can be split by what the fake
    # came from rather than by what the event contains. `ev_nbjet` tags the
    # EVENT: in DY it separates light from heavy fakes, but in ttbar it is nearly
    # blind (b quarks are always there, tagged or not), which is why ttbar's
    # b-free and b-tagged closures come out identical.
    #
    # Defined only when exactly one lepton is non-prompt, which is the case a
    # flavour label is meaningful for; everything else gets -1 and is excluded by
    # any `fake_flavor == n` cut. fake.cc's coding: 0=b 1=c 2=uds 3=g 4=pileup.
    # `flavor` as well as `isPrompt`: the original 2026-08 `clos` trees predate
    # the per-slot flavour branch, and the ttbar Fig. 50 regression still runs on
    # them. Guarding on isPrompt alone made that command crash.
    fcol = getattr(args, "flavour_col", "flavor") or "flavor"
    if all(p + "isPrompt" in D and p + fcol in D for p, _ in slots):
        npr = np.stack([~D[p + "isPrompt"].astype(bool) for p, _ in slots])
        flav = np.stack([D[p + fcol].astype(np.float64) for p, _ in slots])
        one = npr.sum(axis=0) == 1
        # -9 for "no single fake to label" (0 or >1 non-prompt). NOT -1: fake.cc
        # already uses -1 for a real category, the JET-LESS fake (no matched
        # jet), which deck_figs' F_cancellation shows carrying map ratio 7.31 in
        # Run 3. Collapsing the two would hide that class inside a bookkeeping
        # sentinel — which is exactly the mistake this column exists to avoid.
        D["fake_flavor"] = np.where(one, (flav * npr).sum(axis=0), -9.0)
        D["n_nonprompt"] = npr.sum(axis=0).astype(np.float64)

    for k, v in D.items():
        if v.dtype.kind == "f":
            D[k] = np.where(v == FSENT, np.nan, v)
        # `el` as well as `mu`: the electron slot's jet_nconst / sv_ntracks
        # carry the same integer sentinel, and leaving -99 in place would feed
        # the model a value it never saw in training.
        elif v.dtype.kind in "iu" and k.startswith(("mu", "el", "np_")):
            D[k] = np.where(v == ISENT, np.nan, v.astype(np.float64))

    # Keep only this channel. One closnff job writes both, and the unused slots
    # of the other channel are sentinel — so mixing them would put a sentinel
    # lepton into the fake-weight product.
    keep = D["channel"].astype(int) == CHANNEL_CODE[chan]
    if not keep.any():
        raise SystemExit(f"no {chan} events in the tree — was closnff run "
                         f"before the {chan} channel existed? (1E2Mu and 2Mu "
                         f"were both added after the first clos trees)")
    D = {k: v[keep] for k, v in D.items()}
    n = int(keep.sum())
    log.info("Channel %s: %d of %d events", chan, n, len(keep))

    # --select, the same 'col op val' triples --dump takes. The closure regions
    # of one closnff submission are row slices of one tree, not separate jobs:
    # with `closdy` (OpenJet) the DY region is no cut at all, DY+b is
    # `ev_nbjet >= 1`, and `ev_njet >= 2, ev_nbjet >= 1` puts DY back into the
    # AN's own Fig. 50 region for a like-for-like read against ttbar.
    if getattr(args, "select", None):
        triples = [t.split() for t in args.select.split(",") if t.strip()]
        if any(len(t) != 3 for t in triples):
            raise SystemExit(f"--select: expected 'col op val' triples, got "
                             f"{args.select!r}")
        sel = np.ones(n, dtype=bool)
        for col, op, val in triples:
            if col not in D:
                raise SystemExit(f"--select: no branch {col!r} in the clos "
                                 f"tree. Available: {sorted(D)[:12]} ...")
            if op not in D_OPS:
                raise SystemExit(f"--select: unknown operator {op!r}, "
                                 f"expected one of {sorted(D_OPS)}")
            sel &= D_OPS[op](D[col].astype(np.float64), float(val))
        if not sel.any():
            raise SystemExit(f"--select {args.select!r} kept 0 of {n} events")
        D = {k: v[sel] for k, v in D.items()}
        log.info("Select %s: kept %d of %d events (%.1f%%)", triples,
                 int(sel.sum()), n, 100.0 * sel.sum() / n)
        n = int(sel.sum())

    # 2e1mu: the electrons are the Z tag, not fake-rate slots, so every row must
    # have both of them tight. Checked HERE, before a `label:` block rewrites
    # n_fail from the muon slot alone -- after that the n_fail check further down
    # could no longer see a failing electron.
    if chan == "2e1mu":
        both = D["el1_isTight"].astype(bool) & D["el2_isTight"].astype(bool)
        if not both.all():
            raise SystemExit(
                f"--channel 2e1mu: {int((~both).sum())} of {n} events have a "
                f"non-tight Z electron. Pass --select 'el1_isTight == 1, "
                f"el2_isTight == 1' -- only the muon may fail.")

    # An era the model never trained on is a SILENT wrong answer, not a crash:
    # data.py maps an unknown level to the last index, so a 2022 muon would be
    # evaluated with 2018's era embedding and a number would come back. This is
    # not hypothetical — once Run 3 landed on /gv0 the default
    # `*_clos/TTLL_powheg.root` started matching eight eras instead of four, and
    # the aggregate quietly went from 389.23 to 558.04 weighted events with the
    # Run 3 rows scored by a Run 2 model. Refuse instead.
    seen_eras = sorted(set(D["era"].tolist()))
    for (fl, arm), ff in ffs.items():
        known = [str(x) for x in ff.enc.cat_levels.get("era", [])]
        unknown = [e for e in seen_eras if e not in known]
        if unknown:
            raise SystemExit(
                f"{fl} model for arm '{arm}' was trained on eras {known}, but "
                f"this dump contains {unknown}. Those rows would be scored with "
                f"the last era's embedding and the result would look plausible. "
                f"Use --era, or point --source at a bundle trained on them.")

    # A config `label:` block (nff_isowp.yaml, nff_sipwp.yaml) redefines TIGHT
    # out of the slot's own columns, as data.apply_label does for a parquet.
    # Valid here because in the 3mu channel closnff uses tight ONLY for the
    # per-slot isTight, n_fail and region (closnff.cc:446-448, 673); the event
    # selection itself (3 loose, charge, pair masses, jets) never reads it. So
    # recomputing isTight per slot and region = (n_fail == 0 ? SR : SB) gives
    # exactly the tree the analyzer would have written with that tight. The
    # loose side is the tree's and cannot move. Muon slots only.
    lab = per_flavour["mu"]["cfg"].get("label")
    if lab:
        from . import data as D_lab
        if any(fl != "mu" for _, fl in slots):
            raise SystemExit("a `label:` block is only supported for the 3mu channel")
        n_sr_old = int((D["region"].astype(int) == 0).sum())
        tights = []
        for p, _ in slots:
            m = np.ones(n, dtype=bool)
            for col, op, val in lab["all"]:
                if not str(col).startswith("mu_"):
                    raise SystemExit(f"label column {col!r} has no slot branch")
                m &= D_lab.OPS[op](D[p + str(col)[3:]].astype(np.float64), float(val))
            D[p + "isTight"] = m
            tights.append(m)
        D["n_fail"] = (~np.stack(tights)).sum(axis=0)
        D["region"] = np.where(D["n_fail"] == 0, 0, 1)
        log.info("Label %s: SR %d -> %d events (tight recomputed per slot)",
                 " AND ".join(f"{c} {o} {v}" for c, o, v in lab["all"]),
                 n_sr_old, int((D["region"] == 0).sum()))

    w = D["weight"].astype(np.float64)
    if prompt_sub:
        is_data = D["isData"].astype(bool)
        if not is_data.any():
            raise SystemExit("--prompt-sub: no data rows were read -- check "
                             "--closnff-glob and the channel's primary dataset "
                             f"({sorted(CHANNEL_DATA_PD[chan])})")
        w = np.where(is_data, w, -prompt_k * w)
    region = D["region"].astype(int)
    sr, sb = region == 0, region == 1
    n_fail = D["n_fail"].astype(int)

    # --truth-fake: restrict OBSERVED to events with at least one non-prompt
    # lepton, which is bkg.cc:230-233's own split ("both prompt -> prompt, else
    # fake"). Needed in 2mu and pointless in 3mu: a third muon in a dilepton
    # sample is a fake by construction, but in a dimuon region the all-tight SR
    # is dominated by genuinely prompt pairs, which the matrix method is not
    # trying to predict and which would swamp the closure.
    #
    # EXPECTED is deliberately NOT filtered. The matrix method is supposed to
    # absorb prompt contamination of the sideband through the p = 1 assumption;
    # truth-filtering both sides would test a different, easier claim.
    if getattr(args, "truth_fake", False):
        # Belt and braces: the all-prompt SR events were already dropped at READ
        # time (the `truth_fake` cut in the chunk loop above), so this mask is a
        # no-op and only exists to guarantee the invariant if that ever changes.
        # Report against `n_sr_raw`, the pre-filter SR count, rather than against
        # `sr.sum()` — comparing an already-filtered array to itself printed
        # "N -> N" for a flag that had in fact removed 16% of the events, which
        # reads as "the flag did nothing".
        prompt = np.stack([D[p + "isPrompt"].astype(bool) for p, _ in slots])
        keep_sr = ~prompt.all(axis=0)
        sr = sr & keep_sr
        log.info("Truth-fake: SR %d -> %d events (>=1 non-prompt lepton), "
                 "%.1f%% of SR events dropped as genuinely prompt",
                 n_sr_raw, int(sr.sum()),
                 100.0 * (1 - int(sr.sum()) / max(n_sr_raw, 1)))

    log.info("Total %d events: SR %d (sum w %.2f), SB %d (sum w %.2f)",
             n, sr.sum(), w[sr].sum(), sb.sum(), w[sb].sum())
    if prompt_sub:
        for nm, mm in (("SR", sr), ("SB", sb)):
            dat = w[mm & is_data].sum()
            mc = -w[mm & ~is_data].sum()
            log.info("Prompt-sub %s: data %d events, prompt MC %.2f weighted "
                     "(x%.2f) = %.1f%% of data", nm, int((mm & is_data).sum()),
                     mc, prompt_k, 100.0 * mc / max(dat, 1e-9))

    # Per slot, build the column dict each estimator expects. The FR ntuple's
    # names are unprefixed; here every lepton quantity is mu{i}_* or el1_*.
    # The two flavours differ in exactly two names — the map's axes — because
    # the electron map is keyed on conePt x |scEta|, not conePt x |eta|.
    log.info("ev_ht for the models: %s", "ev_ht25 (jets pT > 25, = fake.cc)" if "ev_ht25" in D
             else "ev_ht (closnff jets pT > 20; training used pT > 25)")

    def slot_cols(prefix: str, flavour: str) -> dict:
        p = prefix
        axes = ({"mu_conept": D[p + "conept"], "mu_abseta": D[p + "abseta"],
                 "mu_pt": D[p + "pt"]} if flavour == "mu" else
                {"el_conept": D[p + "conept"], "el_abssceta": D[p + "abssceta"],
                 "el_pt": D[p + "pt"]})
        # jet_chmult / jet_nemult exist only in closnff output written after
        # 2026-08-18, and only carry a value on Run 3 (Run 2 NanoAODv9 has no
        # such branch). Missing -> an all-NaN column rather than a KeyError, so
        # the Run 2 trees keep working untouched; `sv3m` is the only arm that
        # reads them, and on Run 2 rows it would see NaN — which is why that arm
        # is gated to Run 3 in nff.yaml rather than merely discouraged.
        nan = np.full(len(D["era"]), np.nan)
        return {**axes, "ev_mt": D[p + "mt"],
                # Signed eta and phi (2026-10-28, the data arms sv3phi/sv1phi).
                "mu_eta": D.get(p + "eta", nan), "mu_phi": D.get(p + "phi", nan),
                # The transverse IP uncertainty (2026-11-02, the sv3sdxy arm); a NanoAOD
                # Muon branch closnff has always written, never wired up before.
                "mu_dxyerr": D.get(p + "dxyerr", nan),
                # fake.cc writes mu_dxysig = dXY / max(dXYerr, 1e-6) (SIGNED); closnff has only the two parts
                "mu_dxysig": (D[p + "dxy"] / np.maximum(D[p + "dxyerr"], 1e-6)
                              if p + "dxy" in D and p + "dxyerr" in D else nan),
                "sv_masssum": D[p + "sv_masssum"], "sv_dr_jet": D[p + "sv_dr_jet"],
                "sv_pangle": D[p + "sv_pangle"], "jet_nconst": D[p + "jet_nconst"],
                # sv10's two additions. closnff has written these since the
                # tree was defined; they were simply never wired up because no
                # arm asked for them before.
                "jet_dr_mu": D[p + "jet_dr_mu"],
                "sv_ptratio": D[p + "sv_ptratio"],
                "jet_chmult": D.get(p + "jet_chmult", nan),
                "jet_nemult": D.get(p + "jet_nemult", nan),
                # The c-arm block, added to closnff 2026-09-06. Same `.get`
                # treatment as the multiplicities: a tree written before that
                # submission yields NaN rather than a KeyError, so the older
                # eras keep working for the arms that do not need these.
                # An arm that DOES need them on such an era would be fed NaN,
                # which is why the concatenation above names the offending file.
                # `jet_deepjet_b` has been written by closnff.cc:632 since
                # the tree was defined; it was simply never wired up, because
                # no arm asked for it before `bc4`. Verified present in every
                # closnff output on disk, both vintages.
                "jet_deepjet_b":   D.get(p + "jet_deepjet_b",   nan),
                "mu_jetPtRelv2":   D.get(p + "jetPtRelv2",      nan),
                # Added to closnff 2026-09-08, for the sv3n / sv3nr arms. Like
                # jetPtRelv2 it is a NanoAOD Muon branch, so it carries a value
                # even for a jet-less muon; the .get keeps every tree written
                # before that submission working for arms that do not need it.
                "mu_jetNDauCharged": D.get(p + "jetNDauCharged", nan),
                "jet_ptrel":       D.get(p + "jet_ptrel",       nan),
                "jet_deepjet_cvl": D.get(p + "jet_deepjet_cvl", nan),
                "jet_deepjet_cvb": D.get(p + "jet_deepjet_cvb", nan),
                # The source jet's pT: NaN (sentinel) for a jet-less muon, which
                # is how a derived map axis (data.AXIS_FEATURES) tells them apart.
                "jet_pt": D.get(p + "jet_pt", nan),
                "ev_met": D["ev_met"], "ev_njet40": D["ev_njet40"],
                # Event-level, so no slot prefix: HT belongs to the event, not
                # to one of its three muons. closnff has written it since the
                # tree was defined (closnff.cc:373); `sv3h` / `sv3mh` are the
                # first arms to ask for it.
                # HT: closnff jets are pT > 20, fake.cc's (training) are pT > 25. Trees from
                # tag closdyh* on (2026-11-03) carry ev_ht25 / ev_njet25 with fake.cc's
                # definition; use them when present. Older trees fall back to the pT > 20
                # sum, as before (logged once below).
                "ev_ht": D["ev_ht25"] if "ev_ht25" in D else D["ev_ht"],
                "ev_njet25": D.get("ev_njet25", nan),
                "ev_njet30": D.get("ev_njet30", nan),     # closnff since tag closdyj* (pT > 30, fake.cc's)
                "era": D["era"], "isTight": D[p + "isTight"].astype(bool)}

    # f per (estimator, slot). The flat map is applied with bkg.cc's clamp, and
    # the neural arms get the same clamp so the two are compared on equal terms
    # — f -> 1 makes f/(1-f) diverge and one event would own the sum.
    # An arm whose input the tree does not carry would be handed an all-NaN
    # column, which `data.encode` imputes to the TRAINING MEAN — producing a
    # plausible-looking number with no information in it. Fail by name instead.
    # This is the failure mode the branch-set warning above only hints at.
    for flavour, est in [(f, e) for f, e in ffs] if False else []:
        pass
    for (flavour, est), ff_ in ffs.items():
        probe = slot_cols(slots[0][0], flavour)
        for feat in ff_.enc.numerical:
            base = feat.replace("log_", "", 1) if feat.startswith("log_") else feat
            if base not in probe:
                continue
            col = np.asarray(probe[base], dtype=np.float64)
            if col.size and not np.isfinite(col).any():
                raise SystemExit(
                    f"arm '{est}' needs '{base}', and every row of it is NaN in "
                    f"these trees — the branch is missing, not the value. Re-run "
                    f"closnff for this tag/era, or drop '{est}' from --arms. "
                    f"(Continuing would feed the model the training mean and "
                    f"return a number that looks fine and means nothing.)")

    n_slot = len(slots)
    n_clamped = {e: 0 for e in ests}
    fmat = {e: np.zeros((n_slot, n)) for e in ests}
    from . import data as D_axis
    for k, (prefix, flavour) in enumerate(slots):
        c = slot_cols(prefix, flavour)
        spec = per_flavour[flavour]
        # A map binned in a DERIVED axis (data.AXIS_FEATURES: jet-pT, or the
        # conePt x category composites) is materialized from the slot's columns
        # here; a stored axis (conePt) is already in `c` and this is a no-op.
        ax = D_axis.axis_cols(spec["cfg"])[0]
        if "flat" in ests and ax not in c:
            c[ax] = D_axis.column(c, ax)
        for est in ests:
            f = (flat_fake_rate(c, spec["cfg"], spec["sample"],
                                src=spec.get("src")) if est == "flat"
                 else ffs[(flavour, est)].fake_rate(c))
            n_clamped[est] += int(((f < FR_CLAMP_LO) | (f > FR_CLAMP_HI)).sum())
            fmat[est][k] = np.clip(f, FR_CLAMP_LO, FR_CLAMP_HI)

    tight = np.stack([D[p + "isTight"].astype(bool) for p, _ in slots])
    fail = ~tight
    if not np.array_equal(fail.sum(axis=0), n_fail):
        raise SystemExit("n_fail branch disagrees with the per-slot isTight "
                         "flags — the tree slots and the region flag are out of "
                         "sync")

    wfake = {}
    for est in ests:
        F = fmat[est] / (1.0 - fmat[est])          # f/(1-f) per slot
        prod = np.prod(np.where(fail, F, 1.0), axis=0)
        # (-1)^(N_fail+1): + for one failing lepton, - for two, + for three.
        # Flavour-agnostic, exactly as TriLeptonBase::GetFakeWeight — a failing
        # electron enters the product and the sign the same way a muon does.
        wfake[est] = np.where(n_fail > 0, (-1.0) ** (n_fail + 1) * prod, 0.0)

    from .deck_figs import _chi2

    out = {}
    for var, (edges, _) in V.items():
        # Rows outside the axis are DROPPED, not clipped into the last bin.
        # ROOT's FillHist puts them in the overflow bin, which Fig. 50 does not
        # draw, so folding them in would make our last bin disagree with the
        # AN's by construction. The cost is that a histogram no longer
        # integrates to the inclusive total, so a per-variable in-range total is
        # stored below and the drawing pass asserts against that instead.
        x = D[var].astype(np.float64)
        inr = (x >= edges[0]) & (x < edges[-1])
        out[f"{var}__edges"] = edges

        m = sr & inr
        out[f"{var}__obs"] = np.histogram(x[m], bins=edges, weights=w[m])[0]
        out[f"{var}__obs_err"] = np.sqrt(
            np.histogram(x[m], bins=edges, weights=w[m] ** 2)[0])
        out[f"{var}__truth_total"] = np.array([w[m].sum()])

        for est in ests:
            m = sb & inr
            ww = w[m] * wfake[est][m]
            out[f"{var}__exp_{est}"] = np.histogram(x[m], bins=edges,
                                                    weights=ww)[0]
            out[f"{var}__exp_{est}_err"] = np.sqrt(
                np.histogram(x[m], bins=edges, weights=ww ** 2)[0])
            out[f"{var}__total_{est}"] = np.array([ww.sum()])

            # The AN prints both chi2 in every panel, and they answer different
            # questions: `rate` includes the normalization, `shape` rescales
            # Expected to Observed's integral first so a normalization miss and
            # a distribution miss can be told apart. Computed here rather than
            # in the drawing pass because scipy lives in the venv and the ROOT
            # pass runs in the container.
            ob, oe = out[f"{var}__obs"], out[f"{var}__obs_err"]
            ex, ee = out[f"{var}__exp_{est}"], out[f"{var}__exp_{est}_err"]
            r_c2, r_p, ndf = _chi2(ob, ex, oe, ee)
            k = ob.sum() / ex.sum() if ex.sum() > 0 else 1.0
            s_c2, s_p, _ = _chi2(ob, ex * k, oe, ee * k)
            out[f"{var}__chi2_{est}"] = np.array([r_c2, r_p, s_c2, s_p, ndf])

        # A large out-of-range fraction would be a silent bias in the plot, so
        # it is logged rather than assumed small.
        drop = w[~inr].sum() / w.sum()
        if drop > 1e-4:
            log.info("  %-16s %.2f%% of the weight is outside [%g, %g] and is "
                     "not drawn (ROOT would put it in the overflow bin)",
                     var, 100 * drop, edges[0], edges[-1])

    # Inclusive totals, each with its own MC statistical error sqrt(sum w^2).
    # The aggregate never needed these — at 389 weighted events over four eras
    # the ratio was quoted to four decimals and read as exact. Split per era it
    # is 53-167 events, and a bare ratio would invite reading a 5% swing as a
    # real era dependence when it is a 1-sigma fluctuation. SR and SB are
    # disjoint event sets, so Observed and Expected are independent and the
    # ratio error is the plain quadrature sum of the two relative errors.
    out["truth_total"] = np.array([w[sr].sum()])
    out["truth_total_err"] = np.array([np.sqrt((w[sr] ** 2).sum())])
    for est in ests:
        we = w[sb] * wfake[est][sb]
        out[f"total_{est}"] = np.array([we.sum()])
        out[f"total_{est}_err"] = np.array([np.sqrt((we ** 2).sum())])
    # The error on the DIFFERENCE of two estimators' Expected. Both are sums over
    # the same sideband events and share Observed, so comparing two arms with the
    # quadrature of their own errors double-counts everything they have in common
    # -- at DY's statistics that hides a real 3% difference inside a 6% bar.
    # Divide by truth_total for the error on Delta(Exp/Obs).
    for i, a in enumerate(ests):
        for b in ests[i + 1:]:
            d = w[sb] * (wfake[a][sb] - wfake[b][sb])
            out[f"paired_err__{a}__{b}"] = np.array([np.sqrt((d ** 2).sum())])
    if getattr(args, "by_flavour", False):
        # `fake_flavor` is only defined when the tree carries the per-slot
        # flavour branch — the original 2026-08 `clos` trees predate it, and the
        # Fig. 50 regression still runs on them. Fail by name rather than with a
        # KeyError deep in the accumulation.
        if "fake_flavor" not in D:
            raise SystemExit(
                "--by-flavour: these trees have no per-slot `flavor` branch, so "
                "the fake's own flavour cannot be labelled. Re-run closnff, or "
                "drop --by-flavour for this tag.")
        # SR is Observed and SB is Expected here, exactly as tight/fail are in
        # the per-muon dump, so the same accumulator serves both.
        by_flavour_sums(out, D["fake_flavor"].astype(int),
                        w, sr, sb, wfake, ests, log)
    out["estimators"] = np.array(ests)
    out["trilepton"] = np.array([1])
    # Absent on an all-era dump, so `--era-table` and `draw` can tell the two
    # apart rather than guessing from the filename.
    if args.era or args.label:
        out["era_label"] = np.array([args.label or args.era])
    # Which eras this dump actually covers, always. The partition check needs it:
    # once Run 3 exists, a directory of per-era npz spans eras the Run 2
    # aggregate never included, and summing all of them against it is a
    # guaranteed false alarm.
    out["eras"] = np.array(sorted(set(D["era"].tolist())))
    # Read back by vars_for(), so a 3Mu npz can never be drawn with the
    # e-mu-mu row's three panels or the other way round.
    out["channel"] = np.array([chan])
    # The selection this dump was built from, so a figure can print its own
    # provenance instead of carrying a typed-in event count and sample name that
    # go stale the next time --closnff-glob or --era changes.
    out["n_events"] = np.array([len(w)])
    out["samples"] = np.array(sorted(set(D["sample"].tolist())))
    out["source"] = np.array([args.source])
    if prompt_sub:
        out["prompt_sub"] = np.array([prompt_k])
        out["n_data_sr"] = np.array([int((sr & is_data).sum())])
        out["prompt_mc_sr"] = np.array([-w[sr & ~is_data].sum()])
        out["prompt_mc_sb"] = np.array([-w[sb & ~is_data].sum()])

    dest = Path(args.npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, **out)
    log.info("Wrote %s", dest)
    o, oe = out["truth_total"][0], out["truth_total_err"][0]
    log.info("Observed (SR) = %.2f +- %.2f%s", o, oe,
             f"   [era {args.era}]" if args.era else "")
    for est in ests:
        t, te = out[f"total_{est}"][0], out[f"total_{est}_err"][0]
        r, re_ = ratio_with_err(t, te, o, oe)
        log.info("  %-8s Expected = %8.2f +- %6.2f   Exp/Obs = %.4f +- %.4f   "
                 "(clamped %d of %d lepton evaluations)", est, t, te, r, re_,
                 n_clamped[est], n_slot * n)



# ------------------------------------------------------- input-scan drawing
# Mirrored from deck_figs.py rather than imported: that module pulls in
# matplotlib and awkward, and the ROOT container has neither. deck_figs owns
# the computation, this file owns the drawing, and fr_scan.npz is the contract.
FR_SCAN_ORDER = [
    "mu_pt", "mu_conept", "mu_abseta", "mu_dxy", "mu_ip3d", "mu_sip3d",
    "mu_miniiso", "mu_miniiso_neu", "mu_pfiso04", "mu_ptErr", "mu_segmentComp",
    "mu_nStations", "mu_highPurity", "mu_jetPtRelv2", "mu_jetRelIso",
    "mu_jetNDauCharged", "jet_abseta", "jet_dr_mu", "jet_muEF", "jet_nconst",
    "jet_nmuons", "ev_met", "ev_mt", "sv_masssum", "sv_mass", "sv_pt",
    "sv_ptratio", "sv_dlensig", "sv_dxysig", "sv_pangle", "sv_ntracks",
    "sv_dr_jet", "ev_njet40", "ev_ht",
]
FR_SCAN_GROUP_ORDER = ["Run2", "Run3", "2016preVFP", "2016postVFP", "2017",
                       "2018", "2022", "2022EE", "2023", "2023BPix"]
FR_BODY_FEATURES = ("jet_nconst", "sv_masssum", "sv_dr_jet", "mu_abseta",
                    "ev_mt", "ev_met")
# Axis labels in TLatex. Needed because "_" is TLatex's SUBSCRIPT operator, so
# a raw column name renders as a subscript or, if the braces do not balance,
# as nothing at all -- which is how the x titles came out blank the first time.
FR_AXIS_LABEL = {
    "mu_pt": "p_{T}(#mu) [GeV]",
    "mu_conept": "p_{T}^{corr}(#mu) [GeV]",
    "mu_abseta": "|#eta(#mu)|",
    "mu_dxy": "d_{xy}(#mu) [cm]",
    "mu_ip3d": "IP_{3D}(#mu) [cm]",
    "mu_sip3d": "SIP_{3D}(#mu)",
    "mu_miniiso": "I_{mini}(#mu)",
    "mu_miniiso_neu": "I_{mini}^{neutral}(#mu)",
    "mu_pfiso04": "I_{PF}^{#DeltaR<0.4}(#mu)",
    "mu_ptErr": "#sigma(p_{T})(#mu) [GeV]",
    "mu_segmentComp": "segment compatibility",
    "mu_nStations": "matched muon stations",
    "mu_highPurity": "high-purity track",
    "mu_jetPtRelv2": "p_{T}^{rel}(#mu, jet) [GeV]",
    "mu_jetRelIso": "jet relative isolation",
    "mu_jetNDauCharged": "charged daughters of the jet",
    "jet_abseta": "|#eta(jet)|",
    "jet_dr_mu": "#DeltaR(#mu, jet axis)",
    "jet_muEF": "muon energy fraction of the jet",
    "jet_nconst": "N_{const}(jet)",
    "jet_nmuons": "muons among the jet constituents",
    "ev_met": "PUPPI p_{T}^{miss} [GeV]",
    "ev_mt": "M_{T}(#mu, p_{T}^{miss}) [GeV]",
    "sv_masssum": "#Sigma m_{SV} [GeV]",
    "sv_mass": "m_{SV} [GeV]",
    "sv_pt": "p_{T}(SV) [GeV]",
    "sv_ptratio": "p_{T}(SV) / p_{T}(jet)",
    "sv_dlensig": "decay-length significance",
    "sv_dxysig": "transverse flight significance",
    "sv_pangle": "SV pointing angle",
    "sv_ntracks": "tracks in the SV",
    "sv_dr_jet": "#DeltaR(SV, jet axis)",
    "ev_njet40": "N_{jet} (p_{T} > 40 GeV)",
    "ev_ht": "H_{T} [GeV]",
}


def fr_label(feat):
    """TLatex axis label; falls back to the name with the subscript escaped."""
    return FR_AXIS_LABEL.get(feat, feat.replace("_", "#scale[0.9]{#_}"))


# The two variables that DEFINE the tight WP. f(x) against either is a step
# function by construction, so their "information" is not a measurement of
# anything and they must not appear on the selection plane at all. deck_figs
# excludes them the same way; the ROOT version did not, and they showed up as
# the two highest points on the plot.
FR_WP_DEFINING_NAMES = {"mu_miniiso", "mu_sip3d"}

# Compact labels for the selection plane. The axis-title labels are too long to
# sit next to a marker, and most of the sv_* band is unlabelled anyway -- the
# message there is the cluster, not the individual points.
FR_PLANE_LABEL = {
    "jet_nconst": "N_{const}(jet)", "sv_masssum": "#Sigma m_{SV}",
    "mu_conept": "p_{T}^{corr}", "mu_abseta": "|#eta|",
    "ev_met": "p_{T}^{miss}", "ev_mt": "M_{T}", "ev_njet40": "N_{jet}",
    "ev_ht": "H_{T}",
    "mu_miniiso_neu": "I_{mini}^{neu}", "mu_pfiso04": "I_{PF}^{0.4}",
    "mu_jetRelIso": "jet rel. iso", "jet_muEF": "muon E frac.",
    "mu_ip3d": "IP_{3D}", "mu_dxy": "d_{xy}", "mu_pt": "p_{T}",
    "mu_jetPtRelv2": "p_{T}^{rel}",
    "mu_jetNDauCharged": "N_{ch}(jet)", "jet_dr_mu": "#DeltaR(#mu, jet)",
    "jet_abseta": "|#eta(jet)|", "sv_dr_jet": "#DeltaR(SV, jet)",
}

# Must stay identical to deck_figs.FR_WP_PROXY's keys — this is the ROOT port of
# the same figure, and the two are only comparable if they classify the same way.
# `mu_jetPtRelv2` was retired from both on 2026-09-05 (Spearman 0.219 against
# miniiso, cleaner than jet_nconst's 0.350, which is already an sv3 input); see
# the note on deck_figs.FR_WP_PROXY and nff.yaml's "the c arms" block.
FR_WP_PROXY_NAMES = {"mu_miniiso_neu", "mu_pfiso04", "mu_jetRelIso",
                     "jet_muEF", "mu_ip3d", "mu_dxy", "mu_pt"}
FR_EVENT_NAMES = {"ev_met", "ev_mt", "ev_njet40", "ev_ht"}
FR_SELECTED_NAMES = {"sv_masssum", "jet_nconst"}
FR_AXIS_NAMES = {"mu_conept", "mu_abseta"}


def fr_scan_draw(args) -> None:
    """Pass 2 for the input scan: redraw fr_scan.npz with ROOT.

    `deck_figs.py --fr-scan` computes the profiles and writes the npz; this
    reads it back and draws. Same split as the closure plots (`--dump` /
    `--draw`) and for the same reason: torch and awkward live in the venv, ROOT
    lives in the container, and neither environment has both.

    `Plotter.py`'s two classes are stack plotters -- THStack, drawBackgrounds,
    drawData, drawRatio -- and these figures are none of those: several
    profiles overlaid, no stack, no ratio pad. What is reused from it is the
    house style, so the CMS mark, the lumi string and the margins land where
    they do on every other figure in the deck.

    Three products:
      FR_<group>.png       every candidate input, 6 x N pads, one page per era
      FR_<group>_body.png  the six the paper carries in the body
      F_selection_plane.png  the selection plane of Rule 3
    """
    sys.path.insert(0, PLOTTER_DIR)
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetTextFont(42)

    d = np.load(args.npz)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    feats = [k[len("__edges__"):] for k in d.files if k.startswith("__edges__")]
    feats = [f for f in FR_SCAN_ORDER if f in feats]
    groups = [g[len("__fbar__"):] for g in d.files if g.startswith("__fbar__")]
    groups = [g for g in FR_SCAN_GROUP_ORDER if g in groups]

    C_QCD = ROOT.TColor.GetColor("#a93226")
    C_TT = ROOT.TColor.GetColor("#1a5276")
    keep = []                       # ROOT owns nothing here; hold every object

    def series(feat, group, tag):
        """TGraphErrors of f(x) for one sample, plus the undefined-value point.

        The undefined rows are drawn as an open marker to the LEFT of the axis
        rather than dropped. For the sv_* block they are 64% of the sample and
        their fake rate is the heavy-flavour handle itself.
        """
        ed = d["__edges__" + feat]
        f = d[f"{group}__{feat}__{tag}__f"]
        e = d[f"{group}__{feat}__{tag}__err"]
        mid = 0.5 * (ed[:-1] + ed[1:])
        ok = np.isfinite(f)
        g = ROOT.TGraphErrors(int(ok.sum()))
        for i, k in enumerate(np.flatnonzero(ok)):
            g.SetPoint(i, float(mid[k]), float(f[k]))
            g.SetPointError(i, 0.0, float(e[k]))
        nf = float(np.atleast_1d(d[f"{group}__{feat}__{tag}__nan_f"])[0])
        gn = None
        if np.isfinite(nf):
            ne = float(np.atleast_1d(d[f"{group}__{feat}__{tag}__nan_err"])[0])
            gn = ROOT.TGraphErrors(1)
            gn.SetPoint(0, float(ed[0] - 0.10 * (ed[-1] - ed[0])), nf)
            gn.SetPointError(0, 0.0, ne)
        return g, gn

    def draw_pad(pad, feat, group, small):
        pad.cd()
        pad.SetLeftMargin(0.16 if small else 0.13)
        pad.SetBottomMargin(0.19 if small else 0.15)
        pad.SetRightMargin(0.04)
        pad.SetTopMargin(0.10 if small else 0.09)
        pad.SetTicks(1, 1)

        ed = d["__edges__" + feat]
        span = float(ed[-1] - ed[0])
        has_nan = np.isfinite(
            float(np.atleast_1d(d[f"{group}__{feat}__QCD__nan_f"])[0]))
        x0 = float(ed[0]) - (0.16 * span if has_nan else 0.0)
        x1 = float(ed[-1])

        gs = {}
        ymax = 0.0
        for tag in ("QCD", "ttbar", "ttbar_matched"):
            g, gn = series(feat, group, tag)
            gs[tag] = (g, gn)
            for gg in (g, gn):
                if gg is None:
                    continue
                for i in range(gg.GetN()):
                    ymax = max(ymax, gg.GetY()[i] + gg.GetEY()[i])

        frame = pad.DrawFrame(x0, 0.0, x1, 1.32 * ymax if ymax > 0 else 1.0)
        frame.GetXaxis().SetTitle(fr_label(feat))
        frame.GetYaxis().SetTitle("fake rate f")
        for ax in (frame.GetXaxis(), frame.GetYaxis()):
            ax.SetTitleFont(42)
            ax.SetLabelFont(42)
            ax.SetLabelSize(0.055 if small else 0.040)
            ax.SetTitleSize(0.060 if small else 0.045)
            ax.SetNdivisions(505)
        frame.GetXaxis().SetTitleOffset(1.25 if small else 1.15)
        frame.GetYaxis().SetTitleOffset(1.35 if small else 1.30)
        keep.append(frame)

        # The matched ttbar goes underneath: it is the control, the two filled
        # series are the measurements being compared.
        st = ((("ttbar_matched", C_TT, 26, 0), ("ttbar", C_TT, 20, 1),
               ("QCD", C_QCD, 20, 1)))
        for tag, col, mk, filled in st:
            g, gn = gs[tag]
            g.SetMarkerStyle(mk)
            g.SetMarkerColor(col)
            g.SetLineColor(col)
            g.SetMarkerSize(0.7 if small else 1.1)
            g.Draw("P SAME")
            keep.append(g)
            if gn is not None:
                gn.SetMarkerStyle(25 if filled else 24)
                gn.SetMarkerColor(col)
                gn.SetLineColor(col)
                gn.SetMarkerSize(0.7 if small else 1.1)
                gn.Draw("P SAME")
                keep.append(gn)
        if has_nan:
            ln = ROOT.TLine(float(ed[0]) - 0.05 * span, 0.0,
                            float(ed[0]) - 0.05 * span, 1.32 * ymax)
            ln.SetLineStyle(3)
            ln.SetLineColor(ROOT.kGray + 1)
            ln.Draw("SAME")
            keep.append(ln)

        sp = fr_spread_np(d[f"{group}__{feat}__QCD__f"],
                          d[f"{group}__{feat}__ttbar_matched__f"])
        tex = ROOT.TLatex()
        tex.SetNDC()
        tex.SetTextFont(42)
        tex.SetTextSize(0.062 if small else 0.042)
        col = (ROOT.kGray + 2 if not np.isfinite(sp) else
               ROOT.kGreen + 3 if sp < 1.25 else
               ROOT.kBlack if sp < 1.6 else ROOT.kRed + 1)
        tex.SetTextColor(col)
        lab = f"{sp:.2f}" if np.isfinite(sp) else "n/a"
        # Only the spread. The x axis already names the variable, and repeating
        # it here clipped the longer labels against the pad edge.
        tex.DrawLatex(pad.GetLeftMargin(), 0.935,
                      f"f_{{t#bar{{t}}}}/f_{{QCD}} spread  #font[62]{{{lab}}}")
        keep.append(tex)

    def cms_mark(cvs, group, x=0.02, y=0.35):
        # Drawn in the reserved top strip (`head` below), whose own NDC runs
        # 0..1, so these coordinates are within the strip and cannot collide
        # with the first row of pads however many rows there are.
        cvs.cd()
        t = ROOT.TLatex()
        t.SetNDC()
        t.SetTextFont(61)
        t.SetTextSize(0.50)
        t.DrawLatex(x, y, "CMS")
        t2 = ROOT.TLatex()
        t2.SetNDC()
        t2.SetTextFont(52)
        t2.SetTextSize(0.42)
        t2.DrawLatex(x + 0.052, y, "Simulation Work in progress")
        t3 = ROOT.TLatex()
        t3.SetNDC()
        t3.SetTextFont(42)
        t3.SetTextSize(0.42)
        t3.SetTextAlign(31)
        rt = "13 TeV" if group.startswith(("2016", "2017", "2018", "Run2")) \
            else "13.6 TeV"
        t3.DrawLatex(0.995, y, f"{group}  ({rt})")
        keep.extend([t, t2, t3])

    def legend(cvs):
        lg = ROOT.TLegend(0.36, 0.05, 0.80, 0.75)
        lg.SetNColumns(3)
        lg.SetFillStyle(0)
        lg.SetBorderSize(0)
        lg.SetTextFont(42)
        lg.SetTextSize(0.42)
        for tag, col, mk, txt in (("QCD", C_QCD, 20, "QCD"),
                                  ("ttbar", C_TT, 20, "t#bar{t}"),
                                  ("m", C_TT, 26, "t#bar{t} cell-matched")):
            g = ROOT.TGraph(1)
            g.SetPoint(0, -1e9, -1e9)
            g.SetMarkerStyle(mk)
            g.SetMarkerColor(col)
            g.SetLineColor(col)
            lg.AddEntry(g, txt, "p")
            keep.append(g)
        lg.Draw()
        keep.append(lg)

    # ---- one page per group, every candidate ------------------------------
    for group in groups:
        ncol = 6
        nrow = int(np.ceil(len(feats) / ncol))
        cvs = ROOT.TCanvas(f"fr_{group}", "", 420 * ncol, 360 * nrow + 60)
        h = 60.0 / (360 * nrow + 60)
        head = ROOT.TPad("head", "", 0, 1 - h, 1, 1)
        body_pad = ROOT.TPad("body", "", 0, 0, 1, 1 - h)
        head.Draw()
        body_pad.Draw()
        keep.extend([head, body_pad])
        body_pad.Divide(ncol, nrow, 0.004, 0.004)
        for i, feat in enumerate(feats):
            draw_pad(body_pad.cd(i + 1), feat, group, small=True)
        cms_mark(head, group)
        legend(head)
        cvs.SaveAs(str(out / f"FR_{group}.png"))
        print(f"[saved] {out / f'FR_{group}.png'}")
        keep.clear()

    # ---- the six the paper carries ---------------------------------------
    for group in groups:
        body = [f for f in FR_BODY_FEATURES if f in feats]
        cvs = ROOT.TCanvas(f"frb_{group}", "", 1800, 1160)
        h = 60.0 / 1160
        head = ROOT.TPad("headb", "", 0, 1 - h, 1, 1)
        body_pad = ROOT.TPad("bodyb", "", 0, 0, 1, 1 - h)
        head.Draw()
        body_pad.Draw()
        keep.extend([head, body_pad])
        body_pad.Divide(3, 2, 0.006, 0.006)
        for i, feat in enumerate(body):
            draw_pad(body_pad.cd(i + 1), feat, group, small=False)
        cms_mark(head, group)
        legend(head)
        cvs.SaveAs(str(out / f"FR_{group}_body.png"))
        print(f"[saved] {out / f'FR_{group}_body.png'}")
        keep.clear()

    fr_selection_plane_root(d, feats, out, groups[0], keep)


def fr_spread_np(fq, ft):
    """max/min of f(ttbar)/f(QCD) over bins where both are measured.

    Duplicated from deck_figs rather than imported: that module pulls in
    matplotlib and awkward, neither of which exists in the ROOT container.
    """
    m = np.isfinite(fq) & np.isfinite(ft) & (fq > 0) & (ft > 0)
    if m.sum() < 2:
        return np.nan
    r = np.asarray(ft)[m] / np.asarray(fq)[m]
    return float(r.max() / r.min())


def fr_information_np(f, pop, nan_f, nan_frac, fbar):
    """Population-weighted RMS of f(x) about the inclusive f, over it."""
    v = list(f) + ([nan_f] if np.isfinite(nan_f) else [])
    q = list(pop) + ([nan_frac] if np.isfinite(nan_f) else [])
    v, q = np.asarray(v), np.asarray(q)
    m = np.isfinite(v) & (q > 0)
    if m.sum() < 2 or fbar <= 0:
        return np.nan
    return float(np.sqrt((q[m] * (v[m] - fbar) ** 2).sum() / q[m].sum()) / fbar)


def fr_selection_plane_root(d, feats, out, group, keep) -> None:
    """The Rule 3 selection plane, drawn with ROOT.

    Both coordinates come from the MC alone, before any fake-rate model is
    trained, which is the point of the figure: the selection is reproducible
    without rerunning the study.
    """
    import ROOT
    fbar = float(d["__fbar__" + group][0])
    pts = {}
    for f in [x for x in feats if x not in FR_WP_DEFINING_NAMES]:
        info = fr_information_np(
            d[f"{group}__{f}__QCD__f"], d[f"{group}__{f}__QCD__pop"],
            float(np.atleast_1d(d[f"{group}__{f}__QCD__nan_f"])[0]),
            float(np.atleast_1d(d[f"{group}__{f}__QCD__nan_frac"])[0]), fbar)
        sp = fr_spread_np(d[f"{group}__{f}__QCD__f"],
                          d[f"{group}__{f}__ttbar_matched__f"])
        if np.isfinite(info) and np.isfinite(sp):
            pts[f] = (sp, 100 * info)

    def cls(f):
        if f in FR_WP_PROXY_NAMES:
            return "wp"
        if f in FR_EVENT_NAMES:
            return "event"
        if f in FR_SELECTED_NAMES:
            return "sel"
        if f in FR_AXIS_NAMES:
            return "axis"
        return "other"

    C_QCD = ROOT.TColor.GetColor("#a93226")
    C_TT = ROOT.TColor.GetColor("#1a5276")
    style = {"wp": (ROOT.kGray + 1, 5, 1.4, "excluded: WP proxy (Rule 1)"),
             "event": (C_QCD, 21, 1.5, "excluded: event-level (Rule 2)"),
             "other": (C_TT, 20, 1.3, "jet-local candidate"),
             "axis": (ROOT.kGray + 2, 33, 1.9, "axes of the deployed map"),
             "sel": (ROOT.kGreen + 3, 29, 3.2, "selected")}

    cvs = ROOT.TCanvas("selplane", "", 1300, 1000)
    cvs.SetLeftMargin(0.11)
    cvs.SetRightMargin(0.04)
    cvs.SetBottomMargin(0.12)
    cvs.SetTopMargin(0.09)
    cvs.SetTicks(1, 1)
    xs = [v[0] for v in pts.values()]
    ys = [v[1] for v in pts.values()]
    frame = cvs.DrawFrame(min(xs) - 0.02, -4, max(xs) + 0.05, max(ys) * 1.12)
    frame.GetXaxis().SetTitle(
        "transfer spread   max/min of f_{t#bar{t}}(x) / f_{QCD}(x)")
    frame.GetYaxis().SetTitle(
        "information   RMS_{p(x)}[ f(x) ] / #bar{f}   [%]")
    for ax in (frame.GetXaxis(), frame.GetYaxis()):
        ax.SetTitleFont(42)
        ax.SetLabelFont(42)
        ax.SetTitleSize(0.038)
        ax.SetLabelSize(0.032)
    keep.append(frame)

    # Lower right: the only corner of this plane that is empty, since a useful
    # input is high and to the left and a badly transferring one carries little
    # information anyway.
    lg = ROOT.TLegend(0.55, 0.13, 0.95, 0.36)
    lg.SetFillStyle(0)
    lg.SetBorderSize(0)
    lg.SetTextFont(42)
    lg.SetTextSize(0.026)
    for k in ("wp", "event", "other", "axis", "sel"):
        sel = [f for f in pts if cls(f) == k]
        if not sel:
            continue
        col, mk, sz, txt = style[k]
        g = ROOT.TGraph(len(sel))
        for i, f in enumerate(sel):
            g.SetPoint(i, *pts[f])
        g.SetMarkerStyle(mk)
        g.SetMarkerColor(col)
        g.SetMarkerSize(sz)
        g.Draw("P SAME")
        lg.AddEntry(g, txt, "p")
        keep.append(g)
    lg.Draw()
    keep.append(lg)

    # Only the points the argument turns on are labelled: the two selected, the
    # two map axes, the three the locality rule removes, and the WP proxies that
    # would otherwise look like the best inputs on the plot. The sv_* band is
    # left bare -- fourteen overlapping labels said less than the cluster does.
    LABELLED = (FR_SELECTED_NAMES | FR_AXIS_NAMES | FR_EVENT_NAMES
                | {"mu_miniiso_neu", "mu_pfiso04", "mu_jetRelIso", "jet_muEF",
                   "mu_ip3d", "mu_dxy", "mu_jetNDauCharged", "jet_dr_mu"})
    NUDGE = {"ev_njet40": (0.004, -3.0), "ev_met": (0.004, 1.5),
             "ev_ht": (0.005, 1.8),
             "ev_mt": (0.004, 1.5), "mu_dxy": (-0.026, 1.5),
             "jet_dr_mu": (-0.034, 1.5), "mu_jetNDauCharged": (-0.052, 2.0),
             "mu_pfiso04": (-0.042, 2.5), "jet_muEF": (0.004, -3.0),
             "mu_abseta": (0.004, 1.5), "sv_masssum": (0.005, 1.8),
             "jet_nconst": (0.005, 1.8)}
    for f, (x, y) in pts.items():
        if f not in LABELLED:
            continue
        k = cls(f)
        dx, dy = NUDGE.get(f, (0.004, 1.5))
        t = ROOT.TLatex()
        t.SetTextFont(62 if k == "sel" else 42)
        t.SetTextSize(0.027)
        t.SetTextColor(ROOT.kBlack if k in ("sel", "event") else ROOT.kGray + 3)
        t.DrawLatex(x + dx, y + dy,
                    FR_PLANE_LABEL.get(f, fr_label(f)))
        keep.append(t)

    t = ROOT.TLatex()
    t.SetNDC()
    t.SetTextFont(61)
    t.SetTextSize(0.040)
    t.DrawLatex(0.11, 0.935, "CMS")
    t2 = ROOT.TLatex()
    t2.SetNDC()
    t2.SetTextFont(52)
    t2.SetTextSize(0.032)
    t2.DrawLatex(0.185, 0.935, "Simulation Work in progress")
    t3 = ROOT.TLatex()
    t3.SetNDC()
    t3.SetTextFont(42)
    t3.SetTextSize(0.030)
    t3.SetTextAlign(31)
    t3.DrawLatex(0.96, 0.935, f"{group}, inclusive f = {fbar:.3f}  (13 TeV)")
    keep.extend([t, t2, t3])

    cvs.SaveAs(str(out / "F_selection_plane.png"))
    print(f"[saved] {out / 'F_selection_plane.png'}")


def draw(args) -> None:
    """Pass 2: build TH1Ds and draw them with the project's ComparisonCanvas."""
    sys.path.insert(0, PLOTTER_DIR)
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from Plotter import ComparisonCanvas

    d = np.load(args.npz)
    ests = ests_in(d, args)
    V = vars_for(d)
    trilep = "trilepton" in d.files
    era_label = str(d["era_label"][0]) if "era_label" in d.files else None
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # Sanity: every histogram must reproduce its own total. For the per-muon
    # closure that total is the inclusive one; for the trilepton closure the
    # axis range excludes the overflow (see dump_trilepton), so the reference is
    # the per-variable in-range total instead. Either way a bin silently
    # dropping rows is caught.
    for est in ests:
        for var in V:
            key = f"{var}__total_{est}" if trilep else f"total_{est}"
            ref = d[key][0]
            s = d[f"{var}__exp_{est}"].sum()
            if abs(s / ref - 1) > 1e-6:
                raise SystemExit(f"{var}/{est}: histogram sums to {s:.2f} but "
                                 f"{key} is {ref:.2f} — a bin is dropping rows")

    def th1(name, edges, vals, errs):
        h = ROOT.TH1D(name, "", len(edges) - 1, np.asarray(edges, dtype=float))
        for i, (v, e) in enumerate(zip(vals, errs), start=1):
            h.SetBinContent(i, float(v))
            h.SetBinError(i, float(e))
        return h

    # [0, 2] is Fig. 50's own Obs/Exp range, so the trilepton panels take it by
    # default — these figures exist to be laid next to the AN's and a range of
    # my own invention defeats that. It also keeps paper5 on the frame, which
    # lands near 0.09 here and inside [0.4, 1.4] would simply not be drawn,
    # reading as "no points" rather than "catastrophically off".
    #
    # The per-muon closure uses [0.5, 1.5]: its statistical errors are ~100x
    # smaller (13.6M rows against 390 weighted events), so the AN's range would
    # spend most of the pad on empty space. Only the figures that claim to
    # reproduce Fig. 50 take Fig. 50's axes.
    #
    # --ratio-range overrides both, for a zoomed second version of the same
    # panels where the agreement is easier to read off.
    # The three muon kinematic panels are the ones read against the AN's own
    # figures, so they take the AN's [0, 2] even in the per-muon set; the event
    # observables keep the tighter range their errors justify.
    WIDE_RATIO = {"mu_pt", "mu_conept", "mu_abseta", "mu_eta", "jet_pt"}

    def ratio_for(var):
        if args.ratio_range:
            return [float(v) for v in args.ratio_range.split(",")]
        if trilep or var in WIDE_RATIO:
            return [0.0, 2.0]
        return [0.5, 1.5]

    keep = []
    for est in ests:
        for var, (edges, xtitle) in V.items():
            config = {
                "xTitle": xtitle,
                "yTitle": "Events",
                "xRange": [float(edges[0]), float(edges[-1])],
                "ratio": ratio_for(var),   # chosen above
                "logy": args.logy,
                # A per-era npz carries its own era; the aggregate keeps the
                # Run 2 stack label it has always had.
                "era": era_display(era_label) or "STACK/Run2",
                "lumiInfo": (lumi_info(era_label) if era_label
                             else "L_{int} = 138 fb^{-1} (13TeV)"),
                # The per-muon panels count whole events (y runs to ~12000, a
                # five-digit tick label); the trilepton ones stop in the
                # hundreds. Widen the left margin only where it is needed, so
                # the trilepton panels keep the deck's standard proportions.
                **({} if trilep else {"leftMargin": 0.16,
                                      "yTitleOffset": 1.7}),
            }
            obs = th1(f"Observed_{est}_{var}", edges, d[f"{var}__obs"],
                      d[f"{var}__obs_err"])
            exp = th1("Expected", edges, d[f"{var}__exp_{est}"],
                      d[f"{var}__exp_{est}_err"])
            keep += [obs, exp]

            c = ComparisonCanvas(config=config)
            # ComparisonCanvas hardcodes TCanvas("c","",720,900). That portrait
            # shape tiles badly into a 3x2 grid, so --canvas lets the grid pass
            # ask for something wider. Resized from the caller: Plotter.py is
            # shared with other projects and is not edited here.
            if args.canvas:
                cw, ch = (int(v) for v in args.canvas.lower().split("x"))
                c.cvs.SetCanvasSize(cw, ch)
            # One "background" only: the matrix-method prediction. The stack and
            # its `systematics` clone are then the same histogram, so the hatched
            # band is the prediction's own statistical error — which is what the
            # closure test wants shown.
            c.drawBackgrounds({"Expected": exp}, {"Expected": ROOT.kAzure + 7})
            c.drawData(obs)
            c.drawRatio()

            # Plotter.drawRatio() clones the RATIO into ratioSyst, so its band
            # follows the points instead of sitting at 1 — and TH1::Divide also
            # folds the prediction's error into the point error, double-counting
            # it. The AN-25-154 Fig. 50 convention is the other way round:
            #   points : obs/exp  +-  (observed stat)/exp
            #   band   : 1        +-  (expected stat)/exp
            # so the band shows how well the prediction itself is known.
            # ratioSyst is a clone of ratio, so it inherits the marker too and
            # Draw("e2&f&same") stamps a second set of points at 1 — which reads
            # as if the data sat at 1 and something else fell below it.
            c.ratioSyst.SetMarkerSize(0)
            c.ratioSyst.SetLineWidth(0)

            ob, oe = d[f"{var}__obs"], d[f"{var}__obs_err"]
            ex, ee = d[f"{var}__exp_{est}"], d[f"{var}__exp_{est}_err"]
            for i in range(1, len(edges)):
                e_i = ex[i - 1]
                if e_i > 0:
                    c.ratio.SetBinContent(i, ob[i - 1] / e_i)
                    c.ratio.SetBinError(i, oe[i - 1] / e_i)
                    c.ratioSyst.SetBinContent(i, 1.0)
                    c.ratioSyst.SetBinError(i, ee[i - 1] / e_i)
                else:
                    for h in (c.ratio, c.ratioSyst):
                        h.SetBinContent(i, 0.)
                        h.SetBinError(i, 0.)

            c.drawLegend()
            # Plotter.py hardcodes "Data" and "Data / Pred", which are wrong here:
            # the points are MC truth, not data. It is shared with other projects,
            # so relabel from the caller instead of editing it.
            c.legend.Clear()
            c.legend.AddEntry(obs, "Observed", "lep")
            c.legend.AddEntry(exp, f"Expected", "f")
            c.legend.AddEntry(c.systematics, "stat", "f")
            c.legend.SetTextSize(0.040)
            c.ratio.GetYaxis().SetTitle("Obs / Exp")
            c.finalize()

            # Plotter.finalize() draws the ratio with "p&hist" — markers only,
            # so the points get no bin-width bar and no error bar, unlike the
            # Observed points in the upper pad which are drawn with "e1". Redraw
            # it on top with "e1" so both pads read the same way.
            c.padDown.cd()
            c.ratio.Draw("e1&same")
            c.padDown.RedrawAxis()

            # The two chi2 lines, in Fig. 50's own wording and position. `rate`
            # includes the normalization; `shape` rescales Expected to
            # Observed's integral first, so the two separate "wrong total" from
            # "wrong distribution". Computed in the dump pass (scipy is in the
            # venv, not necessarily in this container) and only drawn here.
            #
            # The inclusive closure number deliberately does NOT go here — it is
            # the same value on every panel of a grid, so repeating it six times
            # adds nothing. It gets its own figure (deck_figs.fig_closure_bars).
            if f"{var}__chi2_{est}" in d.files:
                r_c2, r_p, s_c2, s_p, _ = d[f"{var}__chi2_{est}"]
                c.padUp.cd()
                tex = ROOT.TLatex()
                tex.SetNDC()
                tex.SetTextFont(42)
                tex.SetTextSize(0.038)
                # Below Plotter.finalize()'s own labels, which sit at NDC y 0.83
                # ("CMS") and 0.78 ("Work in progress"), and at the same x —
                # taken from the pad's left margin so the two never drift apart
                # and neither can land on the y axis.
                xt = c.padUp.GetLeftMargin() + 0.055
                tex.DrawLatex(xt, 0.71,
                              f"Rate: #chi^{{2}}/ndf = {r_c2:.2f} (p = {r_p:.2f})")
                tex.DrawLatex(xt, 0.65,
                              f"Shape: #chi^{{2}}/ndf = {s_c2:.2f} (p = {s_p:.2f})")
                keep.append(tex)
            c.cvs.cd()
            # Plotter.savefig() hardcodes a Higgs/ path, so save directly.
            name = f"closure_{est}_{var}.png"
            c.cvs.SaveAs(str(outdir / name))
            print(f"[saved] {outdir / name}")
            del c


def summary(args) -> None:
    """All six observables on one canvas: Obs/Exp for both estimators.

    The per-variable slides show the full closure; this is the one-glance
    comparison — 2x3 pads, both estimators overlaid, common y range, so the
    difference between them can be read across every variable at once.
    """
    sys.path.insert(0, PLOTTER_DIR)
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)

    d = np.load(args.npz)
    ests = ests_in(d, args)
    V = vars_for(d)
    # --only-vars narrows the grid to a named subset, in the order given, and
    # renames the output so the full panel is not overwritten by it.
    stem = "all"
    if args.only_vars:
        want = [v for v in args.only_vars.split(",") if v]
        missing = [v for v in want if v not in V]
        if missing:
            raise SystemExit(f"--only-vars: {missing} not in this npz; "
                             f"have {list(V)}")
        V = {v: V[v] for v in want}
        stem = "_".join(v.replace("mu_", "") for v in want)
    # [0, 2] everywhere: this is the one-glance panel, so a range that clips a
    # bin — the per-muon set used to sit at [0.4, 1.4] and dropped points off
    # the frame — hides exactly what it exists to show. --ratio-range overrides.
    RATIO_RANGE = ([float(v) for v in args.ratio_range.split(",")]
                   if args.ratio_range else (0.0, 2.0))
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # 3 columns, as many rows as the observable set needs: six panels for the
    # mu-mu-mu row, three for the e-mu-mu one.
    ncol = 3
    nrow = (len(V) + ncol - 1) // ncol
    cvs = ROOT.TCanvas("summary", "", 700 * ncol, 575 * nrow)
    cvs.Divide(ncol, nrow, 0.004, 0.006)
    # flat is always red (it is the thing being beaten or not); the arms cycle
    # through a fixed palette so the same arm keeps its colour across figures.
    PALETTE = [ROOT.kAzure + 2, ROOT.kGreen + 2, ROOT.kOrange + 7,
               ROOT.kViolet + 1, ROOT.kCyan + 2, ROOT.kMagenta + 2]
    COL = {"flat": ROOT.kRed + 1}
    for i, est in enumerate(e for e in ests if e != "flat"):
        COL[est] = PALETTE[i % len(PALETTE)]
    # The stat band belongs to one prediction; use the last neural arm, which is
    # the one the reader is being asked about.
    band_est = ests[-1]
    keep = []
    for k, (var, (edges, xtitle)) in enumerate(V.items(), start=1):
        pad = cvs.cd(k)
        pad.SetGrid()
        pad.SetLeftMargin(0.13)
        pad.SetBottomMargin(0.13)
        edges = np.asarray(edges, dtype=float)
        # Same convention as the per-variable plots: a band at 1 carrying the
        # prediction's own statistical error. Drawn first, under the points.
        band = ROOT.TH1D(f"band_{var}", "", len(edges) - 1, edges)
        for i in range(1, len(edges)):
            e_i = d[f"{var}__exp_{band_est}"][i - 1]
            if e_i > 0:
                band.SetBinContent(i, 1.0)
                band.SetBinError(i, d[f"{var}__exp_{band_est}_err"][i - 1] / e_i)
        band.SetFillColorAlpha(12, 0.6)
        band.SetFillStyle(3144)
        band.SetMarkerSize(0)
        band.GetYaxis().SetRangeUser(*RATIO_RANGE)
        band.GetYaxis().SetTitle("Observed / Expected")
        band.GetYaxis().SetTitleSize(0.05)
        band.GetYaxis().SetTitleOffset(1.15)
        band.GetYaxis().SetLabelSize(0.045)
        band.GetXaxis().SetTitle(xtitle)
        band.GetXaxis().SetTitleSize(0.05)
        band.GetXaxis().SetTitleOffset(1.1)
        band.GetXaxis().SetLabelSize(0.045)
        band.Draw("e2")
        keep.append(band)

        series = {}
        for est in ests:
            h = ROOT.TH1D(f"r_{est}_{var}", "", len(edges) - 1, edges)
            for i in range(1, len(edges)):
                e = d[f"{var}__exp_{est}"][i - 1]
                o = d[f"{var}__obs"][i - 1]
                if e > 0:
                    h.SetBinContent(i, o / e)
                    h.SetBinError(i, d[f"{var}__obs_err"][i - 1] / e)
            h.SetLineColor(COL[est])
            h.SetMarkerColor(COL[est])
            h.SetMarkerStyle(20)
            h.SetMarkerSize(1.0)
            h.SetLineWidth(2)
            h.GetYaxis().SetRangeUser(*RATIO_RANGE)
            h.GetYaxis().SetTitle("Observed / Expected")
            h.GetYaxis().SetTitleSize(0.05)
            h.GetYaxis().SetTitleOffset(1.15)
            h.GetYaxis().SetLabelSize(0.045)
            h.GetXaxis().SetTitle(xtitle)
            h.GetXaxis().SetTitleSize(0.05)
            h.GetXaxis().SetTitleOffset(1.1)
            h.GetXaxis().SetLabelSize(0.045)
            # The band is already drawn, so every series goes on top of it.
            h.Draw("e1&same")
            series[est] = h
            keep.append(h)
        line = ROOT.TLine(edges[0], 1.0, edges[-1], 1.0)
        line.SetLineStyle(2)
        line.SetLineWidth(2)
        line.Draw("same")
        keep.append(line)
        # The legend goes in the N_jet pad, not the first one: every estimator
        # is near 1.0 in the top-left pad and the legend sat on top of the
        # points, while the lower half of the N_jet pad is empty in all of them.
        # With only three panels (the e-mu-mu row) there is no pad 5, so it
        # falls back to the last one — eta of the fake lepton, whose lower
        # corners are empty for the same reason.
        if k == (5 if len(V) >= 5 else len(V)):
            dy = 0.052
            leg = ROOT.TLegend(0.16, 0.15, 0.93, 0.15 + dy * (len(ests) + 1))
            leg.SetFillStyle(0)
            leg.SetBorderSize(0)
            leg.SetTextSize(0.038)
            for est in ests:
                # Bare "binned" / "neural", no arm spelled out and no inclusive
                # ratio in brackets: the ratio belongs on the bar chart and in
                # the table, not repeated on every panel of this one.
                # --legend-arms (opt-in, so every existing figure keeps its
                # labels): the arm's own name, for figures with several neural
                # arms that "neural" would make indistinguishable.
                leg.AddEntry(series[est],
                             "binned" if est == "flat" else
                             (est if getattr(args, "legend_arms", False) else "neural"),
                             "lep")
            leg.AddEntry(band, "stat", "f")
            leg.Draw()
            keep.append(leg)
        pad.RedrawAxis()

    dest = outdir / f"summary_ratio_{stem}.png"
    cvs.SaveAs(str(dest))
    print(f"[saved] {dest}")


def draw_cms(args) -> None:
    """Pass 2, alternative backend: the AN-25-154 Fig. 51 look.

    Same npz, same numbers, different page. `draw()` uses Plotter.py's
    ComparisonCanvas; this uses plotter.py's cmsstyle `StackedCanvas`, which is
    what the AN's own figures are drawn with. Both are kept because the deck
    and RESULTS.md still reference the ComparisonCanvas figures.

    Needs ROOT and cmsstyle, i.e. the container, exactly like --draw.
    """
    import ROOT
    import cmsstyle as CMS
    from .plotter import StackedCanvas

    d = np.load(args.npz)
    ests = ests_in(d, args)
    V = vars_for(d)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    lab = str(d["era_label"][0]) if "era_label" in d.files else "Run2"
    # cmsstyle assembles "<lumi> fb^{-1} (<energy> TeV)" (SetLumi), so the era
    # name has to travel inside the lumi string. AN Fig. 51: "Run2, 138 fb^-1".
    # A §4l variation rides in the label as a suffix; it belongs on the page but
    # not in the lumi lookup, and it must not decide the beam energy.
    era, wvar = split_label(lab)
    lu = LUMI_FB.get(era)
    # LABEL_TITLE, not SCALE_TITLE: §4u's tune variations use the same suffix
    # mechanism but live in their own table. This line used to duplicate
    # era_display()'s body and so knew only about §4l -- which is exactly how it
    # came to raise KeyError on the first tune page it was handed.
    shown = era_display(lab) or era
    lumi = shown if lu is None else "%s, %g" % (shown, lu)   # the framework's value as it is, e.g. 108.95 for 2024
    energy = 13.6 if era in RUN3_ERAS else 13

    def th1(name, edges, y, ye):
        h = ROOT.TH1D(name, "", len(edges) - 1, edges)
        # Before SetBinError: StackedCanvas calls Sumw2() itself, which is a
        # no-op once the structure exists and therefore leaves these errors
        # alone instead of replacing them with sqrt(N).
        h.Sumw2()
        for i, (c, e) in enumerate(zip(y, ye), 1):
            h.SetBinContent(i, float(c))
            h.SetBinError(i, float(e))
        return h

    def ytitle(edges, xtitle):
        """AN-25-154 Fig. 51's y-axis: "Events / 5 GeV" on the mass and pT
        panels, plain "Events" on the eta one.

        So the width is printed only when it is well defined AND the axis is in
        GeV. Variable-width axes (the per-muon conePt/MET/away-jet edges) have
        no single width, and "[GeV]" is matched as the trailing unit rather than
        anywhere in the string -- N_{jets} (p_{T} > 40 GeV) is a count, not GeV.
        """
        w = np.diff(edges)
        if not np.allclose(w, w[0]) or not xtitle.rstrip().endswith("[GeV]"):
            return "Events"
        v = float(w[0])
        return f"Events / {v:g} GeV"

    for var, (_, xtitle) in V.items():
        edges = np.asarray(d[f"{var}__edges"], dtype="float64")
        # One y range across the estimators, or a flat|neural pair cannot be
        # compared by eye.
        ymax = 2.0 * max([float(np.max(d[f"{var}__obs"]))] +
                         [float(np.max(d[f"{var}__exp_{e}"])) for e in ests])
        for est in ests:
            obs = th1(f"obs_{est}_{var}", edges,
                      d[f"{var}__obs"], d[f"{var}__obs_err"])
            exp = th1(f"exp_{est}_{var}", edges,
                      d[f"{var}__exp_{est}"], d[f"{var}__exp_{est}_err"])
            cfg = {
                # Two entries only: three or more means "rebin to these edges",
                # and the histogram is already in its final binning.
                "xRange": [float(edges[0]), float(edges[-1])],
                "yRange": [0.0, 2.0], "yMax": ymax,
                "xTitle": xtitle, "yTitle": ytitle(edges, xtitle),
                "ratioTitle": "Obs / Exp",
                "energy": energy, "lumi": lumi,
                "extraText": "Work in progress",
                "dataLabel": "Observed", "systLabel": "stat",
            }
            if args.ratio_range:
                cfg["yRange"] = [float(v) for v in args.ratio_range.split(",")]
            # --simulation (opt-in, so the data-arm pages keep theirs): "CMS
            # Simulation" on one line, in cmsstyle's extra-text font and size,
            # no "Work in progress", and both legend entries marked as MC. The
            # longer entries need the legend box moved left.
            elabel = "Expected"
            if getattr(args, "simulation", False):
                cfg["cmsText"] = "CMS #scale[0.76]{#font[52]{Simulation Preliminary}}"
                cfg["cmsTextFont"] = 62
                cfg["extraText"] = ""
                cfg["dataLabel"] = "MC, Observed"
                cfg["legend"] = (0.62, 0.58, 0.94, 0.88)
                elabel = "MC, Expected"
            if getattr(args, "prescaled", False):
                cfg["lumiText"] = f"{shown}, Prescaled"
                cfg["lumiTextDX"] = 0.0165
            cv = StackedCanvas(obs, {elabel: exp}, cfg)
            cv.drawPadUp()
            # 4-digit y labels collide with the axis title on a square pad.
            CMS.GetcmsCanvasHist(cv.canv.GetPad(1)).GetYaxis().SetMaxDigits(3)
            cv.drawPadDown()
            dest = outdir / f"closure_{est}_{var}.png"
            cv.canv.SaveAs(str(dest))
            print(f"[saved] {dest}")


def bars(args) -> None:
    """Pass 3 (venv, matplotlib only): the inclusive-closure bar chart.

    Promoted into the repo from a session scratchpad driver, which is why this
    exists as a mode rather than a script: the 40 `closure_bars.png` under
    `plots/sample/` were produced by a file in /tmp that imported the private
    `deck_figs._closure_bars`, and it survived only by luck. Anything the study
    cites has to be regenerable from the repo.

    Generalised from that driver in one way that matters: the bar set comes from
    `--only-arms` instead of being the hardcoded pair (binned, one arm), because
    the c-arm comparison needs six.

    Needs matplotlib, NOT ROOT — run it in the venv like `--pair`.
    """
    import numpy as _np
    from src.utils import get_logger
    from .deck_figs import _closure_bars

    log = get_logger("neuralff.closure_root")
    d = np.load(args.npz, allow_pickle=True)
    ests = ests_in(d, args)
    o, oe = float(d["truth_total"][0]), float(d["truth_total_err"][0])
    if o <= 0:
        raise SystemExit(f"{args.npz}: truth_total is {o}, nothing to divide by")

    # `flat` is the deployed map and gets the reference label; every arm keeps
    # its real name. The old driver relabelled the single arm to "neural", which
    # cannot work once there is more than one of them.
    base_arms = {"sv3", "sv3m", "paper5", "paper5_rawpt"}
    names, kinds, fam, vals, errs = [], [], [], [], []
    for est in ests:
        if f"total_{est}" not in d.files:
            log.warning("%s not in %s — skipping that bar", est, args.npz)
            continue
        t, te = float(d[f"total_{est}"][0]), float(d[f"total_{est}_err"][0])
        names.append("binned" if est == "flat" else est)
        kinds.append(est)
        # `njet` is _closure_bars' "use the lighter blue" flag. Reused here to
        # separate the arms UNDER TEST from the established baselines, so the
        # new family reads as one block instead of four identical blue bars.
        fam.append(est not in base_arms and est != "flat")
        vals.append(t / o)
        # Observed and Expected come from disjoint row sets (tight vs fail, or
        # SR vs SB), so the two errors are independent.
        # abs: a diverging arm can make the SUM negative in the trilepton region,
        # where the matrix weight carries (-1)^(n_fail+1) — paper5 reaches
        # Exp/Obs = -16 on DY Run 2. The ratio keeps its sign (it is the
        # result); the error bar is a magnitude.
        errs.append(abs(t / o) * _np.hypot(te / t, oe / o) if t else 0.0)
    if not names:
        raise SystemExit(f"{args.npz} holds none of {ests}")

    # An estimator can DIVERGE rather than merely be wrong: `paper5` in the
    # trilepton region reaches Exp/Obs 17-47 with ~27% of its lepton
    # evaluations clamped, because its f saturates and F = f/(1-f) has a pole.
    # Letting it set the y range flattens every informative bar onto the axis,
    # so bars above `--bars-offscale` are excluded from the range and drawn off
    # the top with their true value printed inside, which _closure_bars already
    # does. Excluded from the RANGE only -- never from the chart.
    off = float(args.bars_offscale)
    # Off scale in EITHER direction. A negative predicted total is not a small
    # number, it is a broken estimator, and letting it set the lower limit
    # flattens every real bar just as a huge one does at the top.
    inr = [i for i, v in enumerate(vals) if 0.0 <= v <= off]
    if not inr:                       # everything diverged; show it all
        inr = list(range(len(vals)))
    v_in = _np.array([vals[i] for i in inr])
    e_in = _np.array([errs[i] for i in inr])
    lo = min(list(v_in - e_in) + [1.0])
    hi = max(list(v_in + e_in) + [1.0])
    n_off = len(vals) - len(inr)
    if n_off:
        log.warning("%d bar(s) outside [0, %.2f] drawn off scale: %s", n_off, off,
                    ", ".join(f"{names[i]}={vals[i]:.2f}"
                              for i in range(len(vals))
                              if not (0.0 <= vals[i] <= off)))
    pad = max(0.03 * (hi - lo), 0.02)
    # Rounded: _closure_bars prints the lower limit verbatim in its
    # "y-axis truncated at ..." note, and 0.7799999 reads as a bug.
    ylim = (_np.floor((lo - pad) * 100) / 100, _np.ceil((hi + pad) * 100) / 100)

    trilep = "trilepton" in d.files
    lab = str(d["era_label"][0]) if "era_label" in d.files else ""
    what = "PER EVENT" if trilep else "PER MUON"
    title = args.bars_title or (
        f"Inclusive closure {what}" + (f" — {args.bars_sample}" if
                                       args.bars_sample else "")
        + (f", {lab}" if lab else ""))

    def human(n):
        return f"{n/1e6:.2f}M" if n >= 1e6 else f"{int(n):,}"

    # Counts come from the npz, never from a second read of the input.
    if "n_rows" in d.files and "n_tight" in d.files:
        stat = (f"{human(d['n_rows'][0])} loose rows  ·  Observed = "
                f"{o:,.0f} weighted ({human(d['n_tight'][0])} tight rows)")
    elif "n_events" in d.files:
        stat = (f"{human(d['n_events'][0])} events  ·  "
                f"Observed = {o:,.0f} weighted")
    else:
        stat = f"Observed = {o:,.0f} weighted"
    region = args.bars_region or (
        "3 loose $\\mu$, 0 veto e, DblMu trigger" if trilep else
        "1 loose $\\mu$ + away jet > 40 GeV, no MET/$M_T$ cut")
    sub = args.bars_subtitle or (
        f"{region}  ·  {stat}  ·  matrix form, the sum bkg.cc computes")
    if "source" in d.files and str(d["source"][0]).startswith("data"):
        cap = ("Fake rate measured on DATA (MeasReg, prompt MC subtracted) and "
               "only APPLIED here. "
               + ("Observed = data - prompt MC (scale %.2f). " % float(d["prompt_sub"][0])
                  if "prompt_sub" in d.files else "")
               + "Error bars are statistical only.")
    else:
        cap = ("Fake rate measured on QCD_MuEnriched and only APPLIED here — "
               "nothing is retrained. Error bars are statistical only and nothing "
               "in them covers model uncertainty; on these samples they are the "
               "dominant caveat, not a footnote.")
    out = Path(args.out)
    dest = out / "closure_bars.png" if out.suffix != ".png" else out
    dest.parent.mkdir(parents=True, exist_ok=True)
    # `tight` moves the "y-axis truncated" note to the top and puts a label
    # that would straddle the truth line inside its bar instead. It is meant for
    # a narrow y range, which is what a per-era trilepton panel has once a
    # diverging arm is off scale -- the note otherwise lands on the last bar.
    _closure_bars(names, vals, fam, ylim, title, sub, cap, dest,
                  errs=errs, kinds=kinds, tight=(ylim[1] - ylim[0]) < 0.30,
                  legend=("Red = the binned map bkg.cc deploys today   ·   "
                          "grey = the reference arm   ·   "
                          "blue = jet-local arms"))
    log.info("Wrote %s   %s", dest, "  ".join(
        f"{n} {v:.3f}+-{e:.3f}" for n, v, e in zip(names, vals, errs)))


def pair(args) -> None:
    """Pass 3: stitch the estimators side by side, one image per observable.

    The deck convention for an estimator comparison is n-up on one slide, so the
    pairing happens here rather than in the slide list. Needs only PIL, so it
    runs in the venv like the dump pass. With --arms carrying several arms this
    would get too wide for a slide, so pass --pair-arms to pick which two or
    three go on the strip (default: flat plus the last arm).
    """
    from PIL import Image
    outdir = Path(args.out)
    d = np.load(args.npz)
    ests = [str(e) for e in d["estimators"]]
    V = vars_for(d)
    if args.pair_arms:
        want = [a for a in args.pair_arms.split(",") if a]
        missing = [a for a in want if a not in ests]
        if missing:
            raise SystemExit(f"{missing} not in {args.npz} (has {ests})")
        ests = want
    elif len(ests) > 2:
        ests = ["flat", ests[-1]]

    # --pair runs in the venv and --draw in the container, so it is easy to fix
    # a plot, redraw, and forget to re-stitch — the deck then shows the OLD
    # figure with no error anywhere. Refuse to build from stale inputs.
    npz_mtime = Path(args.npz).stat().st_mtime
    for var in V:
        for est in ests:
            src = outdir / f"closure_{est}_{var}.png"
            if not src.exists():
                raise SystemExit(f"{src} missing — run --draw first")
            if src.stat().st_mtime < npz_mtime:
                raise SystemExit(
                    f"{src} is older than {args.npz} — re-run --draw before "
                    f"--pair, or the deck will show the previous figures")

    for var in V:
        ims = [Image.open(outdir / f"closure_{est}_{var}.png")
               for est in ests]
        h = max(i.height for i in ims)
        w = sum(i.width for i in ims)
        canvas = Image.new("RGB", (w, h), "white")
        x = 0
        for i in ims:
            canvas.paste(i, (x, 0))
            x += i.width
        dest = outdir / f"pair_{var}.png"
        canvas.save(dest)
        print(f"[saved] {dest}")


def grid(args) -> None:
    """Tile one estimator's six panels into a 3 x 2 image, as AN Fig. 50 does.

    The AN shows a grid because the panels are meant to be read against each
    other; one observable per slide makes the reader do that comparison from
    memory. Each tile is a full ComparisonCanvas panel — upper pad with the
    filled Expected, the Observed points and the hatched band, plus the Obs/Exp
    pad underneath — so the anatomy is exactly the per-variable plots', just
    arranged.

    PIL only, so it runs in the venv like --pair.
    """
    from PIL import Image
    outdir = Path(args.out)
    d = np.load(args.npz)
    V = vars_for(d)
    ests = [a for a in (args.grid_arms or ",".join(str(e) for e in
                                                   d["estimators"])).split(",") if a]
    ncol = int(args.grid_cols)

    npz_mtime = Path(args.npz).stat().st_mtime
    for est in ests:
        srcs = [outdir / f"closure_{est}_{var}.png" for var in V]
        for s in srcs:
            if not s.exists():
                raise SystemExit(f"{s} missing — run --draw first")
            # Same staleness guard as --pair: --draw runs in the container and
            # this runs in the venv, so it is easy to redraw and forget to
            # re-tile, and the deck would then show the previous figures with no
            # error anywhere.
            if s.stat().st_mtime < npz_mtime:
                raise SystemExit(f"{s} is older than {args.npz} — re-run --draw "
                                 f"before --grid")

        ims = [Image.open(s) for s in srcs]
        cw = max(i.width for i in ims)
        ch = max(i.height for i in ims)
        nrow = (len(ims) + ncol - 1) // ncol
        canvas = Image.new("RGB", (cw * ncol, ch * nrow), "white")
        for k, im in enumerate(ims):
            canvas.paste(im, ((k % ncol) * cw, (k // ncol) * ch))
        dest = outdir / f"grid_{est}.png"
        canvas.save(dest)
        print(f"[saved] {dest}  ({ncol}x{nrow}, {canvas.width}x{canvas.height})")


def era_table(args) -> None:
    """Collate several per-era npz into one markdown table, eras x arms.

    Reads only the inclusive totals, so it needs neither ROOT nor torch and
    runs in either environment. `--npz` is a glob here rather than one file:
    the per-era dumps are written side by side as trilep_<era>.npz, and the
    point of this mode is to read all of them at once.

    An all-era npz (no `era_label`) is accepted and labelled ALL, so the
    aggregate can sit in the same table as its parts — which is also how the
    partition is checked by eye: the per-era Observed must sum to it.
    """
    from src.utils import get_logger
    log = get_logger("neuralff.closure_root")

    # Path().glob() raises on an absolute pattern rather than returning
    # nothing, so the absolute case has to be dispatched before the call, not
    # left to the `or`.
    if args.npz.startswith("/"):
        paths = sorted(Path("/").glob(args.npz.lstrip("/")))
    else:
        paths = sorted(Path().glob(args.npz))
    if not paths:
        raise SystemExit(f"no npz matching {args.npz}")

    rows, ests_seen = {}, []
    for path in paths:
        d = np.load(path)
        era = str(d["era_label"][0]) if "era_label" in d.files else "ALL"
        if "truth_total_err" not in d.files:
            raise SystemExit(
                f"{path} predates the per-era errors — re-run --dump for it "
                f"(the aggregate npz in plots/deck/ is one of these)")
        cell = {"obs": (float(d["truth_total"][0]),
                        float(d["truth_total_err"][0])),
                "eras": [str(x) for x in d["eras"]] if "eras" in d.files
                        else ([era] if era != "ALL" else [])}
        for est in d["estimators"]:
            est = str(est)
            if est == "eras":       # not an estimator; guard the key collision
                continue
            if est not in ests_seen:
                ests_seen.append(est)
            cell[est] = ratio_with_err(float(d[f"total_{est}"][0]),
                                       float(d[f"total_{est}_err"][0]),
                                       *cell["obs"])
        rows[era] = cell
        log.info("%-14s %s", era, path)

    order = [e for e in ERA_ORDER if e in rows]
    order += sorted(set(rows) - set(order) - {"ALL"})
    if "ALL" in rows:
        order.append("ALL")
    # Only arms present in EVERY npz go in — a column that is blank for half
    # the eras reads as a measurement that failed rather than one not run.
    ests = [e for e in ests_seen if all(e in rows[k] for k in order)]
    dropped = [e for e in ests_seen if e not in ests]
    if dropped:
        log.warning("not in every npz, omitted from the table: %s",
                    ", ".join(dropped))

    head = ["era", "Observed"] + [f"`{e}`" for e in ests]
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join(["---"] * len(head)) + "|"]
    for era in order:
        c = rows[era]
        cells = [f"**{era}**" if era == "ALL" else era,
                 "%.2f ± %.2f" % c["obs"]]
        cells += ["%.4f ± %.4f" % c[e] for e in ests]
        out.append("| " + " | ".join(cells) + " |")

    # The partition check from the plan, done here because this is the only
    # place that has every era's number in hand at once.
    # Only the eras the aggregate itself covers — a Run 3 npz in the same
    # directory is not part of a Run 2 sum and must not be added into it.
    agg_eras = set(rows.get("ALL", {}).get("eras", []))
    parts = [e for e in order if e != "ALL" and e in agg_eras]
    skipped = [e for e in order if e != "ALL" and e not in agg_eras]
    if "ALL" in rows and parts:
        tot = sum(rows[e]["obs"][0] for e in parts)
        agg = rows["ALL"]["obs"][0]
        ok = abs(tot / agg - 1) < 1e-6 if agg else False
        out.append("")
        out.append(f"Sum over {len(parts)} eras = {tot:.2f} against the "
                   f"aggregate {agg:.2f} — {'a partition' if ok else 'MISMATCH'}"
                   + (f" (not in the aggregate, excluded: {', '.join(skipped)})"
                      if skipped else ""))
        if not ok:
            log.error("per-era Observed does not sum to the aggregate")

    print("\n".join(out))


# ---------------------------------------------------------------- data / MC
# The same comparison as deck_figs' F_datamc, drawn through the analysis
# group's own plotter (aa/SKNanoAnalyzer/python/plotter.py, KinematicCanvas) so
# it sits next to the AN's figures in the house style. Every number comes from
# `deck_figs.datamc_hists`, which the matplotlib version also calls — the two
# renderings cannot disagree.
#
# Two passes for the same reason as the closure plots: awkward lives in the
# venv, ROOT and cmsstyle live in the container.

DATAMC_AXIS = {
    "sv_masssum": ("#Sigma m_{SV} [GeV]", "#Sigma m_{SV}"),
    "jet_nconst": ("N_{const}(jet)", "N_{const}"),
    "jet_chmult": ("N_{ch}(jet)", "N_{ch}"),
    "jet_nemult": ("N_{neut}(jet)", "N_{neut}"),
    "mu_conept": ("p_{T}^{corr}(#mu) [GeV]", "p_{T}^{corr}"),
    "mu_abseta": ("|#eta(#mu)|", "|#eta|"),
    "ev_ht": ("H_{T} [GeV]", "H_{T}"),
    "ev_met": ("PUPPI E_{T}^{miss} [GeV]", "E_{T}^{miss}"),
    "ev_mt": ("M_{T}(#mu, E_{T}^{miss}) [GeV]", "M_{T}"),
    "ev_njet40": ("N_{jets} (p_{T} > 40 GeV)", "N_{jet}"),
    # The two c-arm candidates. Both are a muon momentum transverse to the jet
    # axis, but they are NOT the same quantity (|r| 0.591): mu_jetPtRelv2 is the
    # NanoAOD Muon branch and is never missing, jet_ptrel is computed in fake.cc
    # from the matched jet and is NaN when there is none.
    "mu_jetPtRelv2": ("p_{T}^{rel}(#mu, jet) [GeV]", "p_{T}^{rel} (Muon br.)"),
    "jet_ptrel": ("p_{T}^{rel}(#mu, jet) [GeV], jet-derived", "p_{T}^{rel}"),
}


def datamc_dump(args) -> None:
    """Pass 1 (venv): area-normalized data and MC shapes, era-matched."""
    import numpy as _np
    from src.utils import get_logger, load_yaml
    from .deck_figs import datamc_hists, datamc_vars, _chi2

    log = get_logger("neuralff.closure_root")
    cfg = load_yaml(args.config)
    names = [v for v in (args.datamc_vars or "").split(",") if v]
    H = datamc_hists(args.data_parquet, args.mc_parquet, cfg.get("select"),
                     variables=datamc_vars(names))

    out = {"eras": _np.array(H["eras"]),
           "vars": _np.array(list(H["vars"])),
           "miss_data": _np.array([H["missing"]["data"]]),
           "miss_mc": _np.array([H["missing"]["QCD MC"]])}
    for var, v in H["vars"].items():
        for k in ("edges", "data", "data_err", "mc", "mc_err",
                  "ratio", "ratio_err"):
            out[f"{var}__{k}"] = _np.asarray(v[k])
        out[f"{var}__weighted"] = _np.array([v["weighted"]])
        out[f"{var}__max"] = _np.array([v["max"]])
        # Both histograms are area-normalized, so rescaling one onto the
        # other's integral is a no-op and the AN's "rate" and "shape" chi2
        # coincide. Only one is computed, and it is labelled Shape — printing a
        # Rate chi2 for a comparison that has had its normalization divided out
        # would be quoting a number that cannot say anything.
        out[f"{var}__chi2"] = _np.array(_chi2(v["data"], v["mc"],
                                              v["data_err"], v["mc_err"]))

    dest = Path(args.npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _np.savez(dest, **out)
    for var, v in H["vars"].items():
        log.info("  %-12s population-weighted |data/MC - 1| = %.1f%%  "
                 "(worst populated bin %.0f%%)", var,
                 100 * v["weighted"], 100 * v["max"])
    log.info("Wrote %s  (eras %s)", dest, ", ".join(H["eras"]))


def datamc_draw(args) -> None:
    """Pass 2 (container): one ComparisonCanvas per variable.

    Same anatomy as the Fig. 50 closure panels drawn above — filled Expected,
    Observed points, hatched stat band, Obs/Exp pad with the band at 1 — so the
    two comparisons read the same way. The mapping:

        Observed  <- data, prompt-subtracted
        Expected  <- QCD MC
        stat      <- the MC's own statistical error
        Obs / Exp <- data / MC, which is what drawRatio already forms

    Both histograms are area-normalized, so the y axis is a fraction rather
    than a yield and there is only one chi2 to quote (see the dump pass).
    """
    sys.path.insert(0, PLOTTER_DIR)
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from Plotter import ComparisonCanvas

    d = np.load(args.npz, allow_pickle=False)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    def th1(name, edges, vals, errs):
        h = ROOT.TH1D(name, "", len(edges) - 1, np.asarray(edges, dtype=float))
        for i, (v, e) in enumerate(zip(vals, errs), start=1):
            h.SetBinContent(i, float(v))
            h.SetBinError(i, float(e))
        return h

    keep = []
    for var in [str(v) for v in d["vars"]]:
        edges = d[f"{var}__edges"]
        obs = th1(f"obs_{var}", edges, d[f"{var}__data"], d[f"{var}__data_err"])
        exp = th1("QCD MC", edges, d[f"{var}__mc"], d[f"{var}__mc_err"])
        keep += [obs, exp]

        config = {
            "xTitle": DATAMC_AXIS.get(var, (var, var))[0],
            "yTitle": "Fraction of loose muons",
            "xRange": [float(edges[0]), float(edges[-1])],
            "ratio": [0.4, 1.6],
            "era": "STACK/Run2",
            # Blank on purpose: this runs on PRESCALED triggers, so an
            # integrated luminosity would be a wrong number, not a missing one.
            "lumiInfo": "(13 TeV)",
        }
        c = ComparisonCanvas(config=config)
        c.drawBackgrounds({"QCD MC": exp}, {"QCD MC": ROOT.kAzure + 7})
        c.drawData(obs)
        c.drawRatio()

        # Same correction as the closure panels: drawRatio clones the RATIO into
        # ratioSyst, so the band would follow the points instead of sitting at
        # 1, and TH1::Divide folds the prediction's error into the point error.
        # Points carry the data error; the band carries the MC error, at 1.
        c.ratioSyst.SetMarkerSize(0)
        c.ratioSyst.SetLineWidth(0)
        ob, oe = d[f"{var}__data"], d[f"{var}__data_err"]
        ex, ee = d[f"{var}__mc"], d[f"{var}__mc_err"]
        for i in range(1, len(edges)):
            e_i = ex[i - 1]
            if e_i > 0:
                c.ratio.SetBinContent(i, ob[i - 1] / e_i)
                c.ratio.SetBinError(i, oe[i - 1] / e_i)
                c.ratioSyst.SetBinContent(i, 1.0)
                c.ratioSyst.SetBinError(i, ee[i - 1] / e_i)
            else:
                for h in (c.ratio, c.ratioSyst):
                    h.SetBinContent(i, 0.)
                    h.SetBinError(i, 0.)

        c.drawLegend()
        # Plotter.py hardcodes "Data" and "Data / Pred"; the points here are
        # prompt-subtracted data and the ratio is against simulation, so both
        # get relabelled from the caller rather than by editing the shared file.
        c.legend.Clear()
        c.legend.AddEntry(obs, "Data", "lep")
        c.legend.AddEntry(exp, "QCD MC", "f")
        c.legend.AddEntry(c.systematics, "stat", "f")
        c.legend.SetTextSize(0.040)
        c.ratio.GetYaxis().SetTitle("Data / MC")
        c.finalize()

        # finalize() draws the ratio with "p&hist" — no bin-width bar and no
        # error bar, unlike the points in the upper pad. Redraw with "e1".
        c.padDown.cd()
        c.ratio.Draw("e1&same")
        c.padDown.RedrawAxis()

        # The chi2 and the two summary percentages are still computed in the
        # dump pass and printed below, but deliberately NOT drawn: the figure is
        # the shape comparison itself, and the numbers belong in the text that
        # cites it rather than on top of it.
        c2, p, _ = d[f"{var}__chi2"]
        w, m = 100 * d[f"{var}__weighted"][0], 100 * d[f"{var}__max"][0]

        c.cvs.cd()
        # Plotter.savefig() hardcodes a Higgs/ path, so save directly.
        dest = outdir / f"datamc_{var}.png"
        c.cvs.SaveAs(str(dest))
        print(f"[saved] {dest}   shape chi2/ndf {c2:.2f}  weighted {w:.1f}%")
        del c


# ------------------------------------------------- flavour composition pairs
# The format of fakeflavor/plots/origin_cells/figs/pairs/<era>/: QCD on the left,
# ttbar on the right, one normalized curve per flavour with its weighted fraction
# in the legend, CMS / Work in progress, per-era lumi. Those composites are
# stitched from a separate histogram pipeline which has no HT plot, so this
# builds the same figure straight from the `nff` parquets.
#
# Region: those references are Inclusive — their M_T runs smoothly to 200 with no
# cut — which is what `ntuples_nff` holds and what every HT number in RESULTS
# §4h refers to. (The older flavor_v3/figs/origin/pairs set DOES carry the
# MeasReg cut; its M_T stops dead at 25. They are not the same plots.)
#
# jet-less is drawn as a fifth curve, which the reference does not have. Flavour
# is defined by the source jet and those muons have none — but in Run 3 they are
# 21% of the measurement and their HT is the entire mechanism, so leaving them
# out would hide the thing the figure is being made for. --flav-no-jetless
# reproduces the reference's four exactly.

# (code, label, ROOT colour) — colours match the reference: uds blue, g red,
# c green, b magenta.
FLAV_ORDER = [(2, "uds", 4), (3, "g", 2), (1, "c", 3), (0, "b", 6),
              (-1, "jet-less", 1)]
FLAV_NOTE = {"QCD MuEnriched": "QCD #mu-enriched",
             "TTLJ": "TTLJ (semileptonic t #bar{t})",
             "TTLL": "TTLL (dileptonic t #bar{t})"}
# /fb, for the lumi label. Run 2 total is Plotter.LumiInfo's 138.
FLAV_LUMI = {"2016preVFP": 19.5, "2016postVFP": 16.8, "2017": 41.5,
             "2018": 59.83, "Run2": 138.0,
             "2022": 7.98, "2022EE": 26.67, "2023": 17.794, "2023BPix": 9.45,
             "Run3": 61.9, "2024": 108.95}
RUN_ERAS = {"Run2": ["2016preVFP", "2016postVFP", "2017", "2018"],
            "Run3": ["2022", "2022EE", "2023", "2023BPix"]}


def flavour_dump(args) -> None:
    """Pass 1 (venv): normalized per-flavour shapes of one variable, per sample."""
    import numpy as _np
    import awkward as ak
    from src.utils import get_logger

    log = get_logger("neuralff.closure_root")
    b = [float(x) for x in args.flav_bins.split(",")]
    edges = _np.linspace(b[0], b[1], int(b[2]) + 1) if len(b) == 3 else _np.array(b)
    var = args.flav_var
    keep_eras = RUN_ERAS.get(args.flav_era, [args.flav_era])
    order = [f for f in FLAV_ORDER if not (args.flav_no_jetless and f[0] == -1)]

    out = {"edges": edges, "var": _np.array([var]),
           "era": _np.array([args.flav_era]),
           "flav": _np.array([f[1] for f in order]),
           "samples": _np.array([s.split("=", 1)[0]
                                 for s in args.flav_samples.split(",")])}
    for spec in args.flav_samples.split(","):
        tag, path = spec.split("=", 1)
        arr = ak.from_parquet(path, columns=[var, "flavor", "weight", "era"])
        era = _np.asarray(ak.to_numpy(arr["era"])).astype(str)
        m0 = _np.isin(era, keep_eras)
        x = _np.asarray(ak.to_numpy(arr[var]), dtype=_np.float64)[m0]
        fl = _np.asarray(ak.to_numpy(arr["flavor"]), dtype=int)[m0]
        w = _np.asarray(ak.to_numpy(arr["weight"]), dtype=_np.float64)[m0]
        del arr
        if not len(w):
            raise SystemExit(f"{tag}: no rows for era {args.flav_era}")
        # The legend fractions are over the PLOTTED categories, not over every
        # row, so they sum to 100 — which is what the reference does ("jet-
        # matched mu only": its four flavours add to exactly 100.0). With
        # jet-less included the five add to 100 instead.
        tot = sum(w[fl == c].sum() for c, _n, _c2 in order)
        for code, name, _c in order:
            m = (fl == code) & _np.isfinite(x)
            n, _ = _np.histogram(x[m], bins=edges, weights=w[m])
            s = n.sum()
            out[f"{tag}__{name}"] = n / s if s > 0 else n
            out[f"{tag}__{name}__frac"] = _np.array([100 * w[fl == code].sum() / tot])
        log.info("%-16s %s: %d rows, fractions %s", tag, args.flav_era, len(x),
                 "  ".join(f"{n} {out[f'{tag}__{n}__frac'][0]:.1f}%"
                           for _c2, n, _c3 in order))
    dest = Path(args.npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _np.savez(dest, **out)
    log.info("Wrote %s", dest)


def flavour_draw(args) -> None:
    """Pass 2 (container): one canvas per sample, stitched QCD | ttbar."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)

    d = np.load(args.npz, allow_pickle=False)
    edges = np.asarray(d["edges"], dtype=float)
    var, era = str(d["var"][0]), str(d["era"][0])
    names = [str(x) for x in d["flav"]]
    colour = {n: c for _k, n, c in FLAV_ORDER}
    xtitle = DATAMC_AXIS.get(var, (var, var))[0]
    lumi = FLAV_LUMI.get(era)
    lumi_s = (f"L_{{int}} = {lumi:g} fb^{{-1}} (13TeV)" if lumi
              else f"{era} (13TeV)")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    made = []
    for tag in [str(s) for s in d["samples"]]:
        cw, ch = (int(v) for v in args.flav_canvas.split(","))
        cvs = ROOT.TCanvas(f"c_{tag}", "", cw, ch)
        cvs.SetLeftMargin(0.14); cvs.SetRightMargin(0.05)
        cvs.SetTopMargin(0.08); cvs.SetBottomMargin(0.13)
        keep, hists, ymax = [], [], 0.
        for name in names:
            y = d[f"{tag}__{name}"]
            h = ROOT.TH1D(f"h_{tag}_{name}", "", len(edges) - 1, edges)
            for i, v in enumerate(y, start=1):
                h.SetBinContent(i, float(v))
            h.SetLineColor(colour[name]); h.SetLineWidth(2)
            h.GetXaxis().SetTitle(xtitle); h.GetXaxis().SetTitleSize(0.045)
            h.GetXaxis().SetLabelSize(0.04)
            h.GetYaxis().SetTitle("normalized"); h.GetYaxis().SetTitleSize(0.045)
            h.GetYaxis().SetTitleOffset(1.45); h.GetYaxis().SetLabelSize(0.04)
            ymax = max(ymax, h.GetMaximum())
            hists.append((h, name, float(d[f"{tag}__{name}__frac"][0])))
            keep.append(h)
        # --logy is not cosmetic for these inputs: p_{T}^{rel} and the sv_*
        # block fall by five or six orders of magnitude, and on a linear axis
        # every flavour is one spike in the first two bins with the entire
        # discriminating tail flattened onto zero. Opt-in, so figures already
        # made with this mode are unchanged unless they are re-run with it.
        logy = bool(getattr(args, "logy", False))
        if logy:
            cvs.SetLogy()
            pos = [h.GetBinContent(i) for h, _n, _f in hists
                   for i in range(1, h.GetNbinsX() + 1)
                   if h.GetBinContent(i) > 0]
            ylo = max(min(pos), ymax * 1e-7) if pos else 1e-6
        for k, (h, _n, _f) in enumerate(hists):
            if logy:
                h.GetYaxis().SetRangeUser(ylo * 0.5, ymax * 5)
            else:
                h.GetYaxis().SetRangeUser(0, ymax * 1.45)
            h.Draw("hist" if k == 0 else "hist&same")

        tex = ROOT.TLatex(); tex.SetNDC()
        tex.SetTextFont(61); tex.SetTextSize(0.055)
        tex.DrawLatex(0.18, 0.855, "CMS")
        tex.SetTextFont(52); tex.SetTextSize(0.042)
        tex.DrawLatex(0.18, 0.795, "Work in progress")
        tex.SetTextFont(42); tex.SetTextSize(0.036)
        tex.DrawLatex(0.18, 0.735, FLAV_NOTE.get(tag, tag))
        tex.DrawLatex(0.56, 0.935, lumi_s)
        keep.append(tex)

        leg = ROOT.TLegend(0.62, 0.60, 0.94, 0.87)
        leg.SetFillStyle(0); leg.SetBorderSize(0); leg.SetTextSize(0.038)
        for h, name, frac in hists:
            leg.AddEntry(h, f"{name} ({frac:.1f}%)", "l")
        leg.Draw(); keep.append(leg)
        cvs.RedrawAxis()
        dest = outdir / f"flav_{var}_{era}_{tag.replace(' ', '')}.png"
        cvs.SaveAs(str(dest))
        made.append((tag, dest))
        print(f"[saved] {dest}")
        del cvs

    # Stitch with the reference's caption above each panel.
    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(p) for _t, p in made]
    pad = args.flav_pad
    canvas = Image.new("RGB", (sum(i.width for i in ims),
                               max(i.height for i in ims) + pad), "white")
    dr = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/urw-base35/NimbusRoman-Regular.otf", 30)
    except OSError:
        font = None
    x = 0
    for (tag, _p), im in zip(made, ims):
        canvas.paste(im, (x, pad))
        w = dr.textlength(tag, font=font) if font else 8 * len(tag)
        dr.text((x + (im.width - w) / 2, pad / 4), tag, fill="black", font=font)
        x += im.width
    dest = outdir / f"{args.flav_name or f'flav_{var}_{era}'}_pair.png" \
        if not args.flav_name else outdir / f"{args.flav_name}.png"
    canvas.save(dest)
    print(f"[saved] {dest}")


TRAINRES_SPLITS = ("train", "test")
TRAINRES_F_EDGES = np.linspace(0.0, 1.0, 51)
TRAINRES_ROC_GRID = np.linspace(0.0, 1.0, 501)


def trainres_dump(args) -> None:
    """Pass 1 of the training-result figures (venv): one model's loss history,
    and its ROC curve and output f on the training and test splits, to --npz.

    The splits are the ones stored in the model bundle, so the test numbers must
    reproduce the meta.json ones; they are checked here before anything is
    written. Losses and AUCs use train.py's own loss_fn and weighted_auc.
    """
    import json
    import torch
    from sklearn.metrics import roc_curve
    from . import data as D
    from .fakefactor import FakeFactor
    from .train import loss_fn, weighted_auc

    arm = args.arms.split(",")[0]
    path = Path(args.models) / f"nff_{args.source}_{arm}.pt"
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    ff = FakeFactor(path, device="cpu")
    cols = D.load(Path(args.source_ntuples), ff.cfg, ff.feature_set)
    n = len(cols["isTight"])
    if n != meta["n_rows"]:
        raise SystemExit(f"{args.source_ntuples}: {n} rows, the model was trained on {meta['n_rows']}")
    y = np.asarray(cols["isTight"]).astype(np.float32)
    w = (np.asarray(cols["weight"], dtype=np.float64) / ff.weight_scale).astype(np.float32)
    reg = float(meta["train_config"].get("reg_lambda", 0.) or 0.)
    qclamp = float(meta["train_config"].get("q_clamp", 0.) or 0.)

    h = meta["history"]
    out = {"hist_epoch": np.array([r["epoch"] for r in h]),
           "hist_train": np.array([r["train_loss"] for r in h]),
           "hist_val": np.array([r["val_loss"] for r in h]),
           "best_epoch": np.array([meta["best_epoch"]]),
           "meta_val_loss": np.array([meta["val_loss"]]),
           "meta_test_loss": np.array([meta["test_loss"]]),
           "meta_test_auc": np.array([meta["test_auc"]]),
           "f_edges": TRAINRES_F_EDGES, "roc_fpr": TRAINRES_ROC_GRID,
           "n_negative_weight": np.array([int((w < 0).sum())]),
           "label": np.array([f"nff_{args.source}_{arm}"])}
    rng = np.random.default_rng(12345)
    for s in TRAINRES_SPLITS:
        idx = ff.splits[s]
        q = ff.logit({k: v[idx] for k, v in cols.items()})
        ys, ws = y[idx], w[idx]
        loss = loss_fn(torch.from_numpy(q), torch.from_numpy(ys),
                       torch.from_numpy(ws), reg, qclamp).item()
        # Statistical error of a weighted mean of per-row losses.
        q64, y64, w64 = q.astype(np.float64), ys.astype(np.float64), ws.astype(np.float64)
        per_row = np.logaddexp(0., q64) - y64 * q64
        mean = (w64 * per_row).sum() / w64.sum()
        loss_err = np.sqrt((w64 ** 2 * (per_row - mean) ** 2).sum()) / w64.sum()
        auc = weighted_auc(ys, q, ws)
        boot = [weighted_auc(ys[b], q[b], ws[b])
                for b in (rng.integers(0, len(idx), len(idx)) for _ in range(args.trainres_boot))]
        fpr, tpr, _ = roc_curve(ys, q, sample_weight=np.abs(ws))
        f = 1.0 / (1.0 + np.exp(-q64))
        out.update({f"n_{s}": np.array([len(idx)]),
                    f"loss_{s}": np.array([loss]), f"loss_err_{s}": np.array([loss_err]),
                    f"auc_{s}": np.array([auc]), f"auc_err_{s}": np.array([np.std(boot, ddof=1)]),
                    f"roc_tpr_{s}": np.interp(TRAINRES_ROC_GRID, fpr, tpr)})
        for name, m in (("tight", ys == 1), ("lnt", ys == 0)):
            hw = np.histogram(f[m], bins=TRAINRES_F_EDGES, weights=w64[m])[0]
            hw2 = np.histogram(f[m], bins=TRAINRES_F_EDGES, weights=w64[m] ** 2)[0]
            out[f"f_{name}_{s}"] = hw / w64[m].sum()
            out[f"f_{name}_err_{s}"] = np.sqrt(hw2) / w64[m].sum()
        print(f"[{s}] rows {len(idx)}  loss {loss:.6f} +- {loss_err:.6f}  "
              f"AUC {auc:.6f} +- {out[f'auc_err_{s}'][0]:.6f} ({args.trainres_boot} bootstraps)")
    print(f"[meta] best epoch {meta['best_epoch']}  val loss {meta['val_loss']:.6f}  "
          f"test loss {meta['test_loss']:.6f}  test AUC {meta['test_auc']:.4f}")
    ok = (f"{out['loss_test'][0]:.6f}" == f"{meta['test_loss']:.6f}"
          and f"{out['auc_test'][0]:.4f}" == f"{meta['test_auc']:.4f}")
    print("GATE " + ("PASS" if ok else "FAIL") + ": test loss and AUC against the meta.json")
    if not ok:
        raise SystemExit(1)
    Path(args.npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.npz, **out)
    print(f"[saved] {args.npz}")


def trainres_draw(args) -> None:
    """Pass 2 of the training-result figures (container, ROOT + cmsstyle), in the
    look of the --draw-cms closure figures: loss versus epoch, ROC on the training
    and test samples, and f for tight and loose-not-tight muons."""
    import ROOT
    import cmsstyle as CMS
    ROOT.gROOT.SetBatch(True)
    d = np.load(args.npz)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    CMS.SetEnergy(13.6)
    CMS.SetExtraText("")
    CMS.SetCmsText("CMS #scale[0.76]{#font[52]{Simulation Preliminary}}")
    CMS.SetCmsTextFont(62)
    CMS.cmsstyle.cms_lumi = "2024"
    blue, red = ROOT.TColor.GetColor("#5790fc"), ROOT.TColor.GetColor("#e42536")
    grey = ROOT.kGray + 2
    keep = []

    def graph(x, y):
        g = ROOT.TGraph(len(x), np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64"))
        keep.append(g)
        return g

    def save(c, name):
        c.cd()
        c.RedrawAxis()
        dest = outdir / name
        c.SaveAs(str(dest))
        print(f"[saved] {dest}")

    # (a) loss versus epoch, best epoch marked
    ep, tr, va = d["hist_epoch"], d["hist_train"], d["hist_val"]
    best = float(d["best_epoch"][0])
    lo, hi = float(min(tr.min(), va.min())), float(max(tr.max(), va.max()))
    y0, y1 = lo - 0.05 * (hi - lo), hi + 0.55 * (hi - lo)
    c = CMS.cmsCanvas("trainres_loss", float(ep[0]), float(ep[-1]) + 1., y0, y1,
                      "Epoch", "Loss", square=True, iPos=11, extraSpace=0.02)
    CMS.GetcmsCanvasHist(c).GetYaxis().SetNdivisions(505)
    line = ROOT.TLine(best, y0, best, lo + 0.75 * (hi - lo))
    CMS.cmsDrawLine(line, lcolor=grey, lstyle=ROOT.kDashed, lwidth=2)
    gt, gv = graph(ep, tr), graph(ep, va)
    CMS.cmsDraw(gt, "L", msize=0., lcolor=blue, lwidth=3)
    CMS.cmsDraw(gv, "L", msize=0., lcolor=red, lwidth=3, lstyle=ROOT.kDashed)
    leg = CMS.cmsLeg(0.40, 0.66, 0.90, 0.86, textSize=0.036)
    leg.AddEntry(gt, "Training sample", "L")
    leg.AddEntry(gv, "Validation sample", "L")
    leg.AddEntry(line, "Lowest validation loss", "L")
    save(c, "trainres_loss.png")

    # (b) ROC on the training and test samples, with the event weights
    x = d["roc_fpr"]
    c = CMS.cmsCanvas("trainres_roc", 0., 1., 0., 1.05, "Loose-not-tight efficiency",
                      "Tight efficiency", square=True, iPos=11, extraSpace=0.02)
    diag = ROOT.TLine(0., 0., 1., 1.)
    CMS.cmsDrawLine(diag, lcolor=grey, lstyle=ROOT.kDotted, lwidth=2)
    g_tr, g_te = graph(x, d["roc_tpr_train"]), graph(x, d["roc_tpr_test"])
    CMS.cmsDraw(g_tr, "L", msize=0., lcolor=blue, lwidth=4)
    CMS.cmsDraw(g_te, "L", msize=0., lcolor=red, lwidth=2, lstyle=ROOT.kDashed)
    leg = CMS.cmsLeg(0.36, 0.16, 0.92, 0.30, textSize=0.038)
    leg.AddEntry(g_tr, "Training sample, AUC = %.4f" % d["auc_train"][0], "L")
    leg.AddEntry(g_te, "Test sample, AUC = %.4f" % d["auc_test"][0], "L")
    save(c, "trainres_roc.png")

    # (c) the output f, tight and loose-not-tight, training against test
    edges = np.asarray(d["f_edges"], dtype="float64")
    filled = np.nonzero(sum(d[f"f_{n}_{s}"] for n in ("tight", "lnt")
                            for s in TRAINRES_SPLITS))[0]
    xmax = float(edges[min(filled[-1] + 2, len(edges) - 1)])
    ymax = 1.8 * max(float(d[f"f_{n}_{s}"].max()) for n in ("tight", "lnt")
                     for s in TRAINRES_SPLITS)
    width = float(edges[1] - edges[0])
    c = CMS.cmsCanvas("trainres_output", 0., xmax, 0., ymax, "Network output #it{f}",
                      "Fraction / %g" % width, square=True, iPos=11,
                      extraSpace=0.02)
    CMS.GetcmsCanvasHist(c).GetYaxis().SetNdivisions(505)
    leg = CMS.cmsLeg(0.36, 0.58, 0.88, 0.82, textSize=0.032)
    for name, col, text in (("tight", red, "Tight"), ("lnt", blue, "Loose-not-tight")):
        h = {}
        for s in TRAINRES_SPLITS:
            hh = ROOT.TH1D(f"f_{name}_{s}", "", len(edges) - 1, edges)
            hh.Sumw2()
            for i, (v, e) in enumerate(zip(d[f"f_{name}_{s}"], d[f"f_{name}_err_{s}"]), 1):
                hh.SetBinContent(i, float(v))
                hh.SetBinError(i, float(e))
            keep.append(hh)
            h[s] = hh
        CMS.cmsDraw(h["train"], "HIST", msize=0., lcolor=col, lwidth=3, fstyle=0)
        CMS.cmsDraw(h["test"], "PE", marker=20, msize=0.9, mcolor=col, lcolor=col)
        leg.AddEntry(h["train"], f"{text}, training sample", "L")
        leg.AddEntry(h["test"], f"{text}, test sample", "PE")
    save(c, "trainres_output.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dump", action="store_true", help="pass 1, needs the venv")
    p.add_argument("--draw", action="store_true", help="pass 2, needs ROOT")
    p.add_argument("--trainres-dump", action="store_true",
                   help="training-result pass 1 (venv): loss history, ROC and f "
                        "on the train and test splits of nff_<source>_<first of --arms>, to --npz. Reads --models and --source-ntuples.")
    p.add_argument("--trainres-boot", type=int, default=30,
                   help="--trainres-dump only: bootstrap resamples for the AUC error")
    p.add_argument("--trainres-draw", action="store_true",
                   help="training-result pass 2 (container): the three CMS-style "
                        "figures of --npz, into --out")
    p.add_argument("--draw-cms", action="store_true",
                   help="pass 2 in the AN-25-154 Fig. 51 style (plotter.py's "
                        "cmsstyle StackedCanvas) instead of Plotter.py's "
                        "ComparisonCanvas. Same npz, same numbers. Needs ROOT "
                        "and cmsstyle, i.e. the container.")
    p.add_argument("--fr-scan-draw", action="store_true",
                   help="pass 2 for the input scan: redraw deck_figs' "
                        "fr_scan.npz with ROOT. Needs ROOT, so it runs in the "
                        "container; --npz points at the npz and --out at the "
                        "directory to write into.")
    p.add_argument("--bars", action="store_true",
                   help="pass 3 (venv, matplotlib -- NOT ROOT): the inclusive "
                        "closure bar chart, predicted/truth per estimator, to "
                        "<out>/closure_bars.png. The bar set comes from "
                        "--only-arms.")
    p.add_argument("--bars-sample", default="",
                   help="--bars only: sample name for the title, e.g. 'DY'")
    p.add_argument("--bars-title", default="",
                   help="--bars only: replace the whole title")
    p.add_argument("--bars-subtitle", default="",
                   help="--bars only: replace the whole subtitle, counts included")
    p.add_argument("--bars-offscale", default="2.0",
                   help="--bars only: bars above this are excluded from the "
                        "y-range and drawn off the top with their value "
                        "printed inside. Stops a diverging arm (paper5 in the "
                        "trilepton region) from flattening the chart.")
    p.add_argument("--bars-region", default="",
                   help="--bars only: the selection clause of the subtitle; "
                        "defaults to the per-muon or trilepton region text")
    p.add_argument("--pair", action="store_true",
                   help="pass 3, stitch flat|neural two-up for the deck")
    p.add_argument("--summary", action="store_true",
                   help="all six observables' Obs/Exp on one canvas (needs ROOT)")
    p.add_argument("--only-vars", default=None,
                   help="--summary only: comma list of observables to keep, in "
                        "the order they should be tiled. Writes "
                        "summary_ratio_<stem>.png instead of _all.png.")
    p.add_argument("--only-arms", default=None,
                   help="--draw / --summary: narrow to these estimators, when "
                        "the npz carries more than is worth drawing")
    p.add_argument("--grid", action="store_true",
                   help="tile one estimator's six panels 3x2, as AN Fig. 50")
    p.add_argument("--grid-arms", default=None,
                   help="--grid only: which estimators get a grid (default: all "
                        "in the npz)")
    p.add_argument("--grid-cols", default=3,
                   help="--grid only: columns in the tile")
    p.add_argument("--ratio-range", default=None,
                   help="--draw only: 'LO,HI' for the Obs/Exp pad, overriding "
                        "the default (Fig. 50's [0,2] for trilepton, [0.5,1.5] "
                        "per muon). Use e.g. 0.5,1.5 for a zoomed version.")
    p.add_argument("--canvas", default=None,
                   help="--draw only: per-panel canvas size, e.g. 900x760. "
                        "ComparisonCanvas defaults to 720x900, which tiles into "
                        "a grid too tall for a 16:9 slide.")
    p.add_argument("--trilepton", action="store_true",
                   help="dump the AN-25-154 Fig. 50 trilepton closure from the "
                        "closnff `clos` trees instead of the per-muon one")
    p.add_argument("--channel", default="3mu", choices=sorted(CHANNEL_SLOTS),
                   help="--trilepton only: which Fig. 50 row. One closnff job "
                        "writes both channels, so this selects rows rather than "
                        "files. 1e2mu evaluates its electron slot with the "
                        "electron model and map (--config-el, --source-el).")
    p.add_argument("--closnff",
                   default=os.environ.get("SKNANO_OUTPUT", "/gv0/Users/snuintern2/SKNanoOutput") + "/closnff",
                   help="--trilepton only: holds <era>_clos/TT*_powheg.root. "
                        "Accepts a COMMA-SEPARATED list of roots, overlaid: the "
                        "union of the matches, deduplicated on (directory, "
                        "file) with the last root listed winning. Use it to "
                        "take the healthiest copy of each era across two "
                        "submission tags, e.g. "
                        "'.../closnff/OpenJet,.../closnff/OpenJet_Skip2Mu' "
                        "where 2017_closttop is a zero-key stub under the "
                        "first. Safe for --channel 3mu across a Skip2Mu "
                        "boundary; see the comment at the glob.")
    p.add_argument("--by-flavour", action="store_true",
                   help="--dump (with or without --trilepton): also accumulate "
                        "per-flavour truth and expected sums in the SAME pass, "
                        "into flavsplit__<cat>__{truth,exp_<est>} keys of the "
                        "same npz. Categories are 0=b 1=c 2=uds 3=g 4=pileup "
                        "-1=jet-less (a real class, not a sentinel) and, "
                        "trilepton only, -9=unlabelled (0 or >1 non-prompt). "
                        "Replaces re-running the dump once per "
                        "`--select 'fake_flavor == N'`, and the sums are "
                        "asserted to partition the inclusive totals. NOTE the "
                        "distinct --flavour-dump, which is a different mode "
                        "(per-flavour SHAPES of one variable).")
    p.add_argument("--z-window", type=float, default=Z_WINDOW_3MU_Z,
                   help="--channel 3mu_z / 3mu_zraw: half-width [GeV] of both the Z-tag window "
                        "|M(Z) - 91.2| < w and the ambiguity veto on the other OS pair (default 15)")
    p.add_argument("--flavour-col", default="flavor",
                   help="--by-flavour: the label column (per-muon) / per-slot branch suffix "
                        "(trilepton). `flavor_dr` = the dR<0.4 hardest-jet label of the r23drjet "
                        "production (default `flavor`, the NanoAOD jetIdx match)")
    p.add_argument("--np-min-dr", type=float, default=0.,
                   help="--channel 3mu_z / 3mu_zraw: require dR(FR muon, each other muon) > this "
                        "(default 0 = off; closnff has no lepton-lepton dR cut)")
    p.add_argument("--simulation", action="store_true",
                   help="--draw-cms: 'CMS Simulation Preliminary' on one line with no 'Work in "
                        "progress', and the legend reads 'MC, Observed' / 'MC, Expected'")
    p.add_argument("--prescaled", action="store_true",
                   help="--draw-cms: '<era>, Prescaled' in place of '<era>, <lumi> fb^-1' (Mu8 / Mu17 selections)")
    p.add_argument("--legend-arms", action="store_true",
                   help="--summary: label each neural arm by its name instead of "
                        "the bare 'neural' (for figures with several neural arms)")
    p.add_argument("--prompt-sub", action="store_true",
                   help="--dump --trilepton only: the DATA closure. Rows with "
                        "isData keep w = 1; MC rows are kept only where every "
                        "FR-slot lepton is prompt and enter with w -> -k*w "
                        "(k = --prompt-scale), so Observed and Expected are "
                        "data minus prompt MC. Data rows are read only from the "
                        "channel's own primary dataset (CHANNEL_DATA_PD).")
    p.add_argument("--prompt-scale", type=float, default=1.0,
                   help="k for --prompt-sub (the +-20%% systematic: 0.8, 1.2)")
    p.add_argument("--truth-fake", action="store_true",
                   help="--dump --trilepton only: restrict Observed to events "
                        "with at least one non-prompt lepton, reproducing "
                        "bkg.cc:230-233 ('both prompt -> prompt, else fake'). "
                        "Required for --channel 2mu, where the all-tight SR is "
                        "dominated by genuinely prompt dimuon pairs the matrix "
                        "method never claims to predict. Expected is NOT "
                        "filtered: p = 1 is supposed to absorb sideband prompt "
                        "contamination. Pointless for 3mu, where a third muon "
                        "is a fake by construction.")
    p.add_argument("--closnff-tag", default="clos",
                   help="--trilepton --era only: the submission tag, i.e. the "
                        "suffix of the <era>_<tag>/ directory. `clos` is the "
                        "AN's ttbar selection; `closdy` is the DY submission "
                        "run with --userflags OpenJet, whose jet>=2 && "
                        "b-jet>=1 is left to --select instead. Ignored without "
                        "--era, where --closnff-glob carries the directory.")
    p.add_argument("--label", default=None,
                   help="--dump --trilepton only: stamp an arbitrary label into "
                        "the npz for the panel header (e.g. Run2, Run3 for an "
                        "aggregate dump). --era sets this automatically.")
    p.add_argument("--era", default=None,
                   help="--dump --trilepton only: restrict to one era's "
                        "<era>_clos/ directory and stamp the era into the npz, "
                        "so the closure can be read per era instead of as the "
                        "Run 2 sum. Omit for the aggregate, unchanged.")
    p.add_argument("--era-table", action="store_true",
                   help="collate several per-era npz (--npz is a GLOB here) "
                        "into one markdown table of Exp/Obs +- stat. Needs "
                        "neither ROOT nor torch.")
    p.add_argument("--closnff-exclude", default="",
                   help="comma-separated substrings; any matched file is "
                        "SKIPPED. `DYJets*` also matches the alternative-"
                        "generator samples (DYJets_MG, DYJets10to50_MG, "
                        "DYJetsToMuMu_MiNNLO), which are different generators "
                        "for the SAME process — summing them double-counts DY. "
                        "Measured: including DYJets_MG took the 2016preVFP DY "
                        "closure's Observed from 1048.7 to 2049.4. Use "
                        "'_MG,_MiNNLO' for the DY tags.")
    p.add_argument("--closnff-glob", default="*_clos/TTLL_powheg.root",
                   help="--trilepton only: which samples go in. TTLL alone by "
                        "default, matching the AN's Skim_TriLep_TTLL_powheg; "
                        "'*_clos/TT*_powheg.root' adds TTLJ back")
    p.add_argument("--config", default="neuralff/config/nff.yaml")
    p.add_argument("--select", default=None,
                   help="extra row cut ANDed with the config's own `select:` "
                        "block, as comma-separated 'col op val' triples, e.g. "
                        "'ev_nawayjetb40 == 1'. The DY+b closure region is a "
                        "subset of the DY parquet rather than a sample of its "
                        "own, and copying nff.yaml to add two lines is worse "
                        "than a flag. Both dumps: --dump ANDs it into the "
                        "config's `select:` block, --dump --trilepton cuts the "
                        "`clos` tree rows directly (e.g. 'ev_nbjet >= 1').")
    p.add_argument("--split", default="all",
                   choices=["all", "train", "val", "test"],
                   help="per-muon --dump only: restrict to one fold of the "
                        "training split, read from the arms' own checkpoints. "
                        "Meant for the SELF-closure, where --ntuples is the "
                        "sample the arms were trained on and 'all' would be "
                        "63%% in-sample; 'test' is the held-out quarter and is "
                        "the same population the arm table's `QCD closure` "
                        "column is computed on. Refuses to run if the arms do "
                        "not share one split or if the loaded row count does "
                        "not match it.")
    p.add_argument("--weight-vars", default=None,
                   help="comma list of theory variations of the APPLICATION "
                        f"sample, from {sorted(SCALE_VARS)}. One npz per "
                        "variation, so --npz must contain '{var}'. The "
                        "estimators are untouched — only the fill weight is "
                        "rescaled. Needs the `nffs` tag's parquet. --dump only.")
    p.add_argument("--ntuples",
                   default="fakeflavor/data/ntuples_nff/TTLJ.parquet")
    p.add_argument("--models", default="neuralff/data/models")
    p.add_argument("--source", default="qcd")
    p.add_argument("--source-sample", default="QCD_MuEnriched")
    p.add_argument("--source-ntuples", default=None,
                   help="the parquet the source map/model was measured on, "
                        "e.g. fakeflavor/data/ntuples_nff3/QCD_MuEnriched.parquet. "
                        "REQUIRED when the config sets compare.official_json: "
                        "null (nff_wp.yaml, nff_pog.yaml) — the binned `flat` "
                        "reference is then measured from this sample under the "
                        "config's own `select:`, era by era, instead of read "
                        "from fr/fakerate_muon_*.json. Ignored otherwise. Same "
                        "flag and same meaning as transfer.py's.")
    # Electron counterparts, consulted only when a slot is an electron
    # (--channel 1e2mu). A 3Mu run never touches these, so it needs neither
    # enff.yaml nor a trained electron model.
    p.add_argument("--config-el", default="neuralff/config/enff.yaml",
                   help="--channel 1e2mu only: the electron config, whose "
                        "binning/axes/official map drive the electron slot")
    p.add_argument("--source-el", default="eqcd",
                   help="--channel 1e2mu only: electron model stem, i.e. "
                        "nff_<source-el>_<electron arm>.pt")
    p.add_argument("--source-sample-el", default="QCD_EMEnriched",
                   help="--channel 1e2mu only: key into the electron config's "
                        "compare.official_name for the binned map")
    p.add_argument("--arms-el", default=None,
                   help="--channel 1e2mu only: electron arms paired BY POSITION "
                        "with --arms (default: each muon arm A -> 'eA', which is "
                        "the naming enff.yaml uses)")
    p.add_argument("--arm", default="paper5",
                   help="single-arm shorthand; --arms wins if both are given")
    p.add_argument("--arms", default=None,
                   help="comma-separated neural arms to draw alongside the "
                        "binned map, e.g. 'paper5,sv1,sv4'")
    p.add_argument("--pair-arms", default=None,
                   help="--pair only: which estimators go on the strip "
                        "(default: flat plus the last arm)")
    # Default under plots/deck/transfer/ so make_decks.py finds them without a
    # copy step — that is where deck_figs.py --transfer writes too.
    p.add_argument("--npz",
                   default="neuralff/plots/deck/transfer/closure_hists.npz")
    p.add_argument("--out", default="neuralff/plots/deck/transfer/root")
    p.add_argument("--logy", action="store_true")
    p.add_argument("--datamc-dump", action="store_true",
                   help="data/MC shapes -> npz (needs the venv)")
    p.add_argument("--datamc-draw", action="store_true",
                   help="draw them with aa/SKNanoAnalyzer's KinematicCanvas "
                        "(needs ROOT + cmsstyle, i.e. the container)")
    p.add_argument("--data-parquet",
                   default="fakeflavor/data/ntuples_nffdata/data_sub.parquet")
    p.add_argument("--mc-parquet",
                   default="fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet")
    p.add_argument("--flavour-dump", action="store_true",
                   help="per-flavour normalized shapes -> npz (needs the venv)")
    p.add_argument("--flavour-draw", action="store_true",
                   help="draw them QCD | ttbar, the flavor_v3 pairs format")
    p.add_argument("--flav-var", default="ev_ht")
    p.add_argument("--flav-bins", default="0,600,40",
                   help="'lo,hi,nbins' or explicit comma-separated edges")
    p.add_argument("--flav-samples",
                   default="QCD MuEnriched=fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet,"
                           "TTLJ=fakeflavor/data/ntuples_nff/TTLJ.parquet",
                   help="comma list of 'label=parquet'")
    p.add_argument("--flav-era", default="Run2",
                   help="one era, or Run2 / Run3 for that run's four")
    p.add_argument("--flav-no-jetless", action="store_true",
                   help="drop the jet-less curve, i.e. the reference's four")
    p.add_argument("--flav-canvas", default="975,945",
                   help="per-panel canvas WxH. The default makes the stitched "
                        "pair 1950x1002, the size of the plots in "
                        "fakeflavor/plots/origin_cells/figs/pairs/<era>/, so it "
                        "sits in that set without being the odd one out.")
    p.add_argument("--flav-pad", type=int, default=57,
                   help="caption band height above the panels")
    p.add_argument("--flav-name", default=None,
                   help="output basename; default flav_<var>_<era>_pair")
    p.add_argument("--datamc-vars", default=None,
                   help="comma list of variables to compare; default is the "
                        "two inputs sv3 adds. mu_conept / mu_abseta are the "
                        "control: they are the map's own axes.")
    args = p.parse_args()
    # --arm is the old single-model interface; keep it working by folding it in.
    # `is None`, not falsy: `--arms ""` means "the binned map alone, no neural
    # arm", which is how a channel is validated before any model exists for it.
    if args.arms is None:
        args.arms = args.arm
    if args.flavour_dump:
        flavour_dump(args)
    elif args.flavour_draw:
        flavour_draw(args)
    elif args.datamc_dump:
        datamc_dump(args)
    elif args.datamc_draw:
        datamc_draw(args)
    elif args.trainres_dump:
        trainres_dump(args)
    elif args.trainres_draw:
        trainres_draw(args)
    elif args.dump:
        dump_trilepton(args) if args.trilepton else dump(args)
    elif args.draw:
        draw(args)
    elif args.draw_cms:
        draw_cms(args)
    elif args.fr_scan_draw:
        fr_scan_draw(args)
    elif args.bars:
        bars(args)
    elif args.pair:
        pair(args)
    elif args.grid:
        grid(args)
    elif args.summary:
        summary(args)
    elif args.era_table:
        era_table(args)
    else:
        raise SystemExit("pick --dump, --draw, --bars, --datamc-dump, --datamc-draw, "
                         "--fr-scan-draw, --pair, "
                         "--grid, --summary or "
                         "--era-table")


if __name__ == "__main__":
    main()
