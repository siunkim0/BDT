"""Feature definitions for the muon source-jet flavor classifier.

`FEATURES_FULL` order is **load-bearing**: xgboost stores columns positionally,
so any C++/ONNX consumer must feed them in exactly this order. The HZZ side of
this repo was already bitten once by a feature-ordering bug (see BDT/README.md).
Append new features at the end; never reorder.

One deliberate exception, 2026-08-09: `mu_pogTight` was **removed** from the
middle of MUON_FEATURES rather than left in place, which shifts the positional
index of every column after it. Every model trained before that date is
therefore incompatible with this module and has to be retrained (the `_v3`
generation) or read through its own `.meta.json`, which records the exact
feature list it was fitted with — `evaluate.py` already does the latter. Nothing
downstream breaks because no C++/ONNX consumer of the flavor models exists;
`bkg.cc` reads a TH2D, not a booster.
"""
from __future__ import annotations
# Class codes as written by fake::FlavorCode. 4 (pileup) and -1 (unmatched)
# are filtered out in skim.py; -2 marks DATA (no truth flavor at all).
CLASSES = {0: "b", 1: "c", 2: "uds", 3: "g"}
N_CLASSES = len(CLASSES)

# Columns the skim must carry through but which must never be fed to the BDT.
LABEL_COLUMNS = [
    "flavor", "flavor_fine", "genflavor",   # truth labels
    "isTight", "isPrompt", "leptonType",    # FR numerator / prompt tag
    "isData", "mcweight",
    "pass_mu8", "pass_mu17", "w_mu8", "w_mu17",
    "run", "lumi", "evt",                   # event id — split by these, not by muon
    "path", "weight", "era", "sample",      # added by skim.py
]

# Muon-level inputs. All are reconstructed quantities available in data.
MUON_FEATURES = [
    "mu_pt",
    "mu_conept",          # requested explicitly: FR is binned in this
    "mu_abseta",          # signed eta deliberately dropped — FR is eta-symmetric,
                          # so signed eta only lets the trees chase fluctuations
    "mu_dxy", "mu_dxyerr", "mu_dxysig",
    "mu_dz", "mu_dzerr", "mu_dzsig",
    "mu_ip3d", "mu_sip3d",
    "mu_miniiso", "mu_miniiso_chg", "mu_miniiso_neu",
    "mu_pfiso03", "mu_pfiso03_chg", "mu_pfiso04",
    "mu_tkreliso",
    "mu_ptErr", "mu_ptErrRel", "mu_tunepRelPt",
    "mu_segmentComp", "mu_nStations", "mu_nTrkLayers",
    "mu_mvaTTH", "mu_mvaLowPt", "mu_softMva",
    "mu_tightCharge",
    # mu_pogTight removed 2026-08-09. It is the POG tight muon ID flag, and it
    # was sitting in every set below including `nowp` and `direct`, the two
    # whose entire purpose is to contain no tight-WP information. POG tight is
    # not the analysis tight WP (that is `isTight` = POG medium + |SIP3D| < 3 +
    # miniPFRelIso < 0.1) but it is a hard ID flag correlated with it, and it
    # ranked 9th by gain in `slim` — too load-bearing to leave unexamined.
    "mu_isGlobal", "mu_isStandalone", "mu_highPurity",
    "mu_jetPtRelv2", "mu_jetRelIso", "mu_jetNDauCharged",
]

# Matched source jet (Muon_jetIdx -> Jet). Sentinel -999 is converted to NaN in
# the skim so xgboost's native missing-value handling takes over.
#
# Note that after the skim these are never actually missing: dropping the
# `unmatched` class (flavor == -1) is exactly the cut that guarantees a matched
# jet, which is why `mu_hasJet` is not a feature — skim.py reports it as
# CONSTANT = 1. The NaN handling is therefore defensive only.
#
# Consequence for deployment: an unmatched muon in data has no valid jet block
# and the model has never seen one. Such muons must be handled *outside* the
# classifier as their own category (~3.3% of loose fakes), exactly as the
# per-flavor FR study already treats them.
JET_FEATURES = [
    "jet_pt", "jet_rawpt", "jet_abseta", "jet_mass", "jet_area",
    "jet_dr_mu", "jet_ptratio", "jet_ptrel",
    "jet_chHEF", "jet_neHEF", "jet_chEmEF", "jet_neEmEF",
    "jet_muEF", "jet_muonSubtr",
    "jet_nconst", "jet_nmuons", "jet_nelectrons",
    "jet_deepjet_b", "jet_deepjet_cvb", "jet_deepjet_cvl", "jet_deepjet_qg",
    "jet_qgl", "jet_puIdDisc",
    "jet_tightId", "jet_loosePuId",
]

# Event-level context.
EVENT_FEATURES = [
    "ev_met", "ev_mt",          # ev_mt requested explicitly
    "ev_dphi_mu_met", "ev_ht",
    "ev_njet25", "ev_njet30", "ev_njet40", "ev_njet60",
    "ev_awayjet_pt", "ev_awayjet_dr", "ev_awayjet_dphi",
    "ev_nPV", "ev_nPVsGood", "ev_rho",
]

# Secondary vertex (IVF) reconstructed inside the source jet, added in the
# `bdtflav2` ntuple. The SV with the largest decay-length significance within
# dR < 0.4 of the jet axis is taken as the representative one; sentinels mark
# the ~75% of rows with no SV at all and become NaN in the skim.
#
# Motivation: the flat 4-class model is capped by two separate walls. uds-vs-g
# is at its information ceiling (dedicated binary AUC 0.693 vs 0.670 for the
# single best feature) and no Run 2 variable will move it. b-vs-c is not
# (0.840 vs 0.780 for jet_deepjet_cvb) — the BDT is still extracting +0.06
# there, so that is where new information can pay. B and C hadrons differ in
# exactly what an SV measures: mass (~5 vs ~2 GeV), track multiplicity, and
# flight distance. DeepJet uses SVs internally but exposes only three numbers,
# so the raw variables are not redundant with it.
#
# Appended at the END of FEATURES_FULL, not inside JET_FEATURES: inserting
# there would shift every EVENT_FEATURES column and break the positional
# contract this module's docstring is about.
SV_FEATURES = [
    "sv_n",                                 # matched SVs in the jet cone
    "sv_masssum",                           # Σ mass over all matched SVs
    "sv_mass", "sv_pt", "sv_ptratio",       # leading SV (max dlenSig)
    "sv_dlensig", "sv_dxysig", "sv_pangle", "sv_chi2", "sv_ntracks",
    "sv_dr_jet", "sv_dr_mu",
]

FEATURES_FULL = MUON_FEATURES + JET_FEATURES + EVENT_FEATURES + SV_FEATURES

# Flavor taggers evaluated on the muon's *own* jet encode almost the same
# information as Jet_hadronFlavour, i.e. very nearly the label itself, and are
# the inputs most likely to be mismodeled in data. Train a second model without
# them so the data/MC risk of the headline result can be judged.
#
# The sv_* block belongs here too: raw SV variables are flavor-tagging inputs
# in their own right, so leaving them in would stop `notag` from being a
# genuine no-flavor-tagging control.
TAGGER_FEATURES = [
    "jet_deepjet_b", "jet_deepjet_cvb", "jet_deepjet_cvl", "jet_deepjet_qg",
    "jet_qgl",
] + SV_FEATURES
FEATURES_NOTAG = [f for f in FEATURES_FULL if f not in TAGGER_FEATURES]

# One rule: **no output of another ML model is an input to this one.**
#
# Motivation is data/MC robustness rather than leakage. On the 86-feature model
# the top four features by gain are jet_deepjet_b, mu_softMva, jet_deepjet_cvl
# and jet_deepjet_cvb — ~29% of the total gain sits in four numbers that are
# themselves network outputs, each with its own training sample, its own
# mismodeling, and its own calibration. `noml` asks what survives without them.
#
# Differs from `notag` in both directions, so they are not nested:
#   * `notag` drops the whole sv_* block; `noml` KEEPS it. Vertex mass, flight
#     significance and track count are raw reconstructed quantities, not
#     scores, and with the taggers gone they are the only b/c handle left.
#   * `notag` keeps the three muon MVAs; `noml` drops them. mvaTTH, mvaLowPt
#     and softMva are network outputs like any other — softMva alone is rank 2
#     by gain.
# jet_puIdDisc is the pileup-ID BDT output and goes too, together with
# jet_loosePuId, which is just a threshold on it. jet_tightId stays: cut-based,
# not learned.
ML_OUTPUT_FEATURES = [
    "jet_deepjet_b", "jet_deepjet_cvb", "jet_deepjet_cvl", "jet_deepjet_qg",
    "jet_qgl", "jet_puIdDisc", "jet_loosePuId",
    "mu_mvaTTH", "mu_mvaLowPt", "mu_softMva",
]
FEATURES_NOML = [f for f in FEATURES_FULL if f not in ML_OUTPUT_FEATURES]

# `noml` trimmed to the features that actually earned their place. Its gain is
# concentrated — top 25 carry 65.9% of it, ranks 51-76 only 14.6%, and
# mu_tightCharge was never split on at all — so this set asks what the long
# tail was worth.
#
# Two provenances, deliberately kept visible:
#   * the first 25 are the top 25 by GAIN of `flavor_noml_qcd`, read off the
#     saved booster on 2026-08-04, **minus `mu_pogTight`** — which ranked 9th
#     and was dropped deliberately on 2026-08-09 (see the MUON_FEATURES
#     comment), leaving 24. Do not "restore" it from the old gain ranking: it
#     is gone from FEATURES_FULL, so the subset assert below would fail anyway.
#     Gain came from the trees, which saw only the training split, so val/test
#     were never used to choose features.
#   * the last 8 were named by hand as physically motivated kinematics that the
#     gain ranking had dropped. None of them was already in the top 25.
#     "jet eta" is jet_abseta — jet_eta is in EXCLUDED, see the comment there.
#
# A literal list, not a computed one: this module must not depend on a trained
# model existing on disk. Regenerate by re-reading the booster if the parent
# model is ever retrained.
_SLIM_TOP25 = [
    "sv_masssum", "sv_mass", "mu_highPurity", "sv_pangle", "jet_nmuons",
    "sv_ptratio", "sv_ntracks", "mu_segmentComp", "mu_miniiso",
    "mu_ip3d", "sv_dr_jet", "mu_miniiso_neu", "sv_pt", "mu_sip3d",
    "mu_nStations", "mu_pfiso04", "sv_dlensig", "mu_conept", "jet_muEF",
    "mu_jetPtRelv2", "mu_ptErr", "mu_jetNDauCharged", "mu_jetRelIso",
    "sv_dxysig",
]
_SLIM_ADDED = [
    "mu_pt", "mu_abseta", "mu_dxy",
    "jet_nconst", "jet_abseta", "jet_dr_mu",
    "ev_met", "ev_mt",
]
_SLIM_SET = set(_SLIM_TOP25) | set(_SLIM_ADDED)
# Ordered like every other set, so a model's columns stay in FEATURES_FULL
# order regardless of which set it was trained on.
FEATURES_SLIM = [f for f in FEATURES_FULL if f in _SLIM_SET]
# Fail loudly on a typo rather than silently training on a smaller set.
# 32, not 33, since 2026-08-09: mu_pogTight left the top-25 half of the list.
assert len(FEATURES_SLIM) == 32, (
    f"FEATURES_SLIM has {len(FEATURES_SLIM)}, expected 32; unknown name(s): "
    f"{sorted(_SLIM_SET - set(FEATURES_FULL))}")
assert not set(FEATURES_SLIM) - set(FEATURES_NOML), \
    "FEATURES_SLIM must stay a subset of FEATURES_NOML (no ML outputs)"

# `slim` + event HT, 2026-08-30. The one variable the neural-fake-factor study
# (BDT/neuralff RESULTS.md 4h) identified as carrying the QCD/ttbar difference
# that survives at fixed flavour AND fixed conePt: <HT> is 72 GeV in QCD versus
# 246 in ttbar, and conditioning the true fake rate on conePt x HT closes the
# b ratio from 0.85 to 0.94 and the jet-less one from 0.54 to 1.02, where
# conditioning on N_jet does not.
#
# `slim` already carries the other two event variables (ev_met, ev_mt) and
# already carries jet_nconst, so this is a one-column delta against the arm
# every _v3 deck is built on -- which is the point: the gain ranking of this
# model against `slim`'s says how much of the separation HT was holding, and
# where it took the gain from.
#
# Ordered through FEATURES_FULL like every other set, so ev_ht lands in the
# EVENT_FEATURES block between ev_mt and ev_njet40 rather than at the end.
_SLIM_HT_SET = _SLIM_SET | {"ev_ht"}
FEATURES_SLIM_HT = [f for f in FEATURES_FULL if f in _SLIM_HT_SET]
assert len(FEATURES_SLIM_HT) == 33, (
    f"FEATURES_SLIM_HT has {len(FEATURES_SLIM_HT)}, expected 33")

# `slim` without the two variables the flat FR map is binned in, by name. The
# question it is meant to ask: what separation survives when the model cannot
# see WHERE IN THE MAP the muon sits?
#
# MEASURED on the true-b slice, 2026-08-12, and it matters for how the result
# reads: this set removes the two NAMES, not the information. Still present are
#   jet_abseta   |r| = 0.996  against mu_abseta   (the muon is inside the jet)
#   mu_pt        |r| = 0.988  against mu_conept   (Spearman 0.969)
#   mu_ptErr     |r| = 0.724  against mu_conept   (track error scales with pT)
#   sv_pt        |r| = 0.673  against mu_conept
# so a model given `slim_nokin` can reconstruct both variables almost exactly.
# If this arm lands on top of plain `slim`, the correct reading is "the proxies
# carry it", NOT "the kinematics do not matter" — check whether mu_pt and
# jet_abseta rose to the top of the gain ranking, which is the signature.
# Dropping those two as well (28 features) is the variant that closes the leak;
# it was offered and deliberately not taken (2026-08-12).
FR_MAP_VARS = ["mu_conept", "mu_abseta"]
FEATURES_SLIM_NOKIN = [f for f in FEATURES_SLIM if f not in FR_MAP_VARS]
assert len(FEATURES_SLIM_NOKIN) == 30, (
    f"FEATURES_SLIM_NOKIN has {len(FEATURES_SLIM_NOKIN)}, expected 30")

# The next rung: every MUON-level pT and eta column gone, `mu_pt` included.
# `slim_nokin` above was defeated exactly as its comment predicted — mu_pt
# walked straight into mu_conept's rank-1 gain slot and the AUC did not move
# (b 0.7590 vs 0.7587, c 0.6713 vs 0.6725, measured 2026-08-12) — so this set
# takes mu_pt out too.
#
# NOT a "no kinematics" set, and must never be labelled one. `jet_abseta` is
# still here at |r| = 0.996 against mu_abseta (the muon is inside the jet), so
# |eta| is untouched; `mu_ptErr` (0.724) and `sv_pt` (0.673) still track
# conePt. What this removes is the muon's own pT and eta columns, which is why
# it is called `nomukin` and not `nokin`.
MU_KIN_VARS = ["mu_conept", "mu_pt", "mu_abseta"]
FEATURES_SLIM_NOMUKIN = [f for f in FEATURES_SLIM if f not in MU_KIN_VARS]
assert len(FEATURES_SLIM_NOMUKIN) == 29, (
    f"FEATURES_SLIM_NOMUKIN has {len(FEATURES_SLIM_NOMUKIN)}, expected 29")

# Rung 4 of the same peel: mu_ptErr goes too, since it took rank 1 by gain in
# the 29-feature model (412 on b). Peel order, by measured |r| against
# mu_conept on the true-b slice, so the next rung is a one-line edit:
#   mu_pt .988 | mu_ptErr .724 | sv_pt .673 | mu_jetNDauCharged .481 |
#   jet_nconst .387        ... and jet_abseta .996 against mu_abseta.
#
# PEELING ONE AT A TIME DOES NOT WORK, and that is measured, not assumed. An
# XGBoost regressor fitted on whatever remains reconstructs mu_conept at
# R2 = 0.974 / 0.971 / 0.964 / 0.959 / 0.961 for the 32 / 30 / 29 / 28 / 27
# feature sets: conePt is distributed across the whole set, not carried by any
# one column, so no amount of removing its proxies individually will blind the
# model to it. |eta| is the opposite -- jet_abseta is its SOLE carrier and
# dropping that one column takes R2 from 0.996 to 0.511. See RESULTS.md 15.1.
KIN_PEEL_28 = ["mu_conept", "mu_abseta", "mu_pt", "mu_ptErr"]
FEATURES_SLIM_NOMUKIN28 = [f for f in FEATURES_SLIM if f not in KIN_PEEL_28]
assert len(FEATURES_SLIM_NOMUKIN28) == 28, (
    f"FEATURES_SLIM_NOMUKIN28 has {len(FEATURES_SLIM_NOMUKIN28)}, expected 28")

# Variables that define the tight WP (the FR numerator) or track it closely.
# The tight WP is |SIP3D| < 3 and miniPFRelIso < 0.1 on top of POG medium ID,
# so every isolation and IP-significance variable is partly the numerator
# itself; `mu_conept` literally contains miniiso
# (pt x (1 + max(0, miniiso - 0.1))); and the lepton MVAs (softMva, mvaTTH,
# mvaLowPt) are trained on isolation + IP and so track it too.
#
# Dropping these costs real discriminating power, but it is the control the
# leakage diagnostic calls for: if FR is not flat vs predicted probability at
# fixed true flavor, the `full` model's flavor-weighted FR is biased, and the
# difference against `nowp` measures by how much. `mu_pt` replaces `mu_conept`.
WP_FEATURES = [
    "mu_conept",
    "mu_sip3d", "mu_ip3d", "mu_dxysig", "mu_dzsig",
    "mu_miniiso", "mu_miniiso_chg", "mu_miniiso_neu",
    "mu_pfiso03", "mu_pfiso03_chg", "mu_pfiso04",
    "mu_tkreliso", "mu_jetRelIso",
    "mu_mvaTTH", "mu_mvaLowPt", "mu_softMva",
]
FEATURES_NOWP = [f for f in FEATURES_FULL if f not in WP_FEATURES]

# ---------------------------------------------------------------------------
# The direct route:  P(tight | loose, x)  used *as* the fake rate.
# ---------------------------------------------------------------------------
# Here the feature set is not a diagnostic choice, it is a correctness
# requirement, and it is the opposite of what "no leakage by construction"
# suggested. `bkg.cc` evaluates the FR on the muon that **failed** the tight WP
# (categories TL and LL, Analyzers/src/bkg.cc:237-252) and applies e = f/(1-f).
# So f must be evaluated on loose-not-tight muons while being measured on all
# loose muons. Any input that is part of the tight WP is therefore fatal, not
# merely inelegant: on every muon bkg.cc asks about, miniiso > 0.1 and the model
# correctly answers f = 0, predicting zero fake background.
#
# Two failure modes have to be separated here.
#
# *Bias* is not the problem. If f(x) is the true conditional then
# sum_{loose,!tight} w f/(1-f) = sum_i w_i f(x_i) = N(tight) identically, for any
# x whatsoever -- the fail-side estimator is unbiased even when x contains the WP.
# What breaks is *efficiency*: if x determines tightness then f is 0 or 1 on
# every fail-side muon, every term is either 0 or (after bkg.cc's clamp at 0.95)
# a meaningless constant, and the estimate collapses to zero. So the requirement
# is that x must leave f genuinely intermediate on the fail side, and a high
# tightness AUC is the symptom of violating it, not a sign of a good model.
#
# The rule that enforces it, stated once: **no input may be a function of
# miniPFRelIso or of SIP3D.** Correlation with them is fine and useful (jet_muEF
# and jet_ptratio reach single-variable AUC 0.65 and stay); functional
# dependence is fatal.
#
# `mu_conept` is such a function, which is why it is excluded here despite being
# what the current map is binned in. Because conePt = pt x (1 + max(0, miniiso -
# 0.1)), conePt == pt *exactly* when miniiso <= 0.1: measured on QCD the
# indicator conePt == pt agrees with miniiso <= 0.1 for 99.9999% of rows and
# P(tight | conePt > pt) = 0.0000 exactly, so conePt/pt alone has AUC 0.933 for
# tightness. Feeding conePt with anything that recovers pt is feeding miniiso,
# and pt is recoverable many ways -- directly, or as jet_ptratio x jet_pt, or as
# mu_ptErr / mu_ptErrRel. Pruning those one at a time is whack-a-mole; dropping
# conePt closes all of them at once and costs nothing, since raw mu_pt carries
# the same kinematic scale WP-independently. (Two measured confirmations that
# the leak is real: keeping both scored AUC 0.9726, and dropping only mu_pt
# still scored 0.9580.) This is also the exact mechanism behind the flavor
# route's leakage-diagnostic failure -- every flavor feature set contains both
# columns, so those models had an exact tightness tag available throughout.
TIGHT_WP_VARS = [
    "mu_conept",          # exact WP tag in combination with any pt proxy

    # miniPFRelIso < 0.1 -- the isolation half of the WP, plus every other
    # isolation flavour and the two muon-jet relative isolations.
    "mu_miniiso", "mu_miniiso_chg", "mu_miniiso_neu",
    "mu_pfiso03", "mu_pfiso03_chg", "mu_pfiso04", "mu_tkreliso",
    "mu_jetRelIso", "mu_jetPtRelv2",
    # |SIP3D| < 3 -- the impact-parameter half. The unnormalized values and
    # their errors go too, since sip3d is recoverable from a (value, error)
    # pair; b/c lifetime information survives on the jet side via the taggers.
    "mu_dxy", "mu_dxyerr", "mu_dxysig",
    "mu_dz", "mu_dzerr", "mu_dzsig",
    "mu_ip3d", "mu_sip3d",
    # lepton MVAs are trained on exactly the variables above.
    "mu_mvaTTH", "mu_mvaLowPt", "mu_softMva",
]
FEATURES_DIRECT = [f for f in FEATURES_FULL if f not in TIGHT_WP_VARS]
# NOTE: mu_pogTight used to survive this filter and sat inside `direct` and
# `nowp` — a hard muon-ID flag in the two sets defined by having no tight-WP
# information. It left FEATURES_FULL on 2026-08-09, so both sets lost it for
# free, and **every direct_* model on disk predates that** and is stale.

# The existing flat map expressed as a feature set: a direct model on these two
# inputs must reproduce FR2D within statistics, which is what makes it the
# baseline for "does adding variables help?" rather than a separate method.
# conePt is admissible *here* precisely because mu_pt is absent and there is
# nothing else to reconstruct it from — measured AUC 0.692 with textbook
# reliability, versus 0.958-0.973 once a pt proxy is added back.
FEATURES_DIRECT_MAP = ["mu_conept", "mu_abseta"]

# ---------------------------------------------------------------------------
# The origin route:  P(ttbar | QCD or ttbar, x)  at fixed true flavor.
# ---------------------------------------------------------------------------
# `--target origin` asks whether a fake from a *b* jet in ttbar is a different
# object from a fake from a b jet in QCD (and likewise for c, uds, g). The point
# is not the classifier: it is that per-flavor FR was measured NOT to be
# sample-universal (RESULTS.md §7 — FR_c 0.4507 in QCD vs 0.3540 in TTLJ at Mu8
# [10,12)x[0,0.9)), and the whole flavor-weighted route died on that. This
# measures how large the process difference is and which variables carry it.
#
# The 14 ev_* variables answer a much easier and different question — ttbar
# events have more jets, more HT and a harder away jet, so a model given them
# tags the *process* and says nothing about the fake. `local` keeps only what is
# measured on the muon and on its own source jet, so separation here means the
# fake object itself differs. Read it against the `direct_map` arm (conePt,
# |eta| only), which is the part the existing flat FR map already absorbs.
FEATURES_LOCAL = MUON_FEATURES + JET_FEATURES + SV_FEATURES
assert not set(FEATURES_LOCAL) - set(FEATURES_FULL), \
    "FEATURES_LOCAL must stay a subset of FEATURES_FULL"

# ---------------------------------------------------------------------------
# The non-SV c study:  P(tight | loose, x)  inside `flavor == c & sv_n == 0`.
# ---------------------------------------------------------------------------
# The population where the neural fake-rate arms fail. `sv_masssum` is their
# only b/c handle and it is CONSTANT here (no reconstructed vertex), so the arm
# gives b and c the same fake factor and over-predicts c by ~1.47, exactly as
# the flavour-blind binned map does. 89% of c-flavour fakes live here.
#
# Built by RELAXING `direct` in two places and tightening it in one, each
# measured rather than argued (Spearman |rho| against the two variables that
# DEFINE tight -- miniPFRelIso and |SIP3D| -- on inclusive QCD Run 2; the
# study's own threshold is 0.37):
#
#   RELEASED, because they measured clean:
#     mu_jetPtRelv2   0.219 / 0.012   the muon's momentum transverse to the jet
#                                     axis, set by the parent hadron mass
#                                     (m_B 5.28 vs m_D 1.87 GeV). Cleaner than
#                                     jet_nconst (0.350), which every arm in the
#                                     study already trains on.
#     mu_conept       kept as the map's own axis. Admissible ONLY because mu_pt
#                     is absent -- the PAIR determines miniiso exactly. This is
#                     the same argument that lets FEATURES_DIRECT_MAP keep it.
#
#   KEPT OUT, because they measured dirty -- these were judgement calls in
#   `direct` and the measurement upheld them:
#     mu_pfiso04 0.561, mu_jetRelIso 0.466, jet_muEF 0.368, and with them
#     jet_muonSubtr / jet_ptratio (~0.37-0.43). The whole "muon's share of the
#     jet" family reads isolation back, however different it looks.
#
#   DROPPED as constant: the sv_* block. Under `--sv none` every one of them is
#   0 or NaN, so they are dead weight that xgboost would still split on.
#
# The ML outputs (jet_deepjet_*, jet_qgl, jet_puIdDisc, mu_mva*, mu_softMva)
# stay out deliberately: the question is which PHYSICAL variable moves the fake
# rate, and a tagger score answers it with another model's opinion.
# Every member of the set was measured, not just the two being added, and the
# sweep caught three more over the line:
#     mu_conept          0.416   EXCLUDED -- see below
#     jet_neEmEF         0.378   dropped
#     mu_jetNDauCharged  0.372   dropped
# The last two sit within noise of 0.37 and are the obvious first things to put
# back if the importance study comes out thin; they are excluded here so that
# the same threshold is applied to every candidate rather than only to the ones
# that were not wanted. jet_muEF (0.368) goes with them: it is under the line,
# but jet_muonSubtr and jet_ptratio in the same "muon's share of the jet"
# family are at 0.43, and keeping one third of a family is not a rule.
#
# mu_conept is EXCLUDED, following FEATURES_DIRECT. It was briefly kept here on
# the precedent of FEATURES_DIRECT_MAP; that was WRONG, and the error is worth
# recording because the marginal correlations do not show it. That precedent
# holds only because conePt sits there ALONE, with nothing to divide by. This
# set is full of pT proxies -- Spearman against mu_pt, measured inside the
# slice:  jet_rawpt 0.910   jet_pt 0.909   mu_ptErr 0.906   jet_mass 0.771
# -- and since conePt = pt x (1 + max(0, miniiso - 0.1)), conePt over any one
# of them recovers the isolation. Not theoretical: the model trained with
# conePt in scored test AUC 0.9361, squarely inside the 0.95-0.97 band this
# file already documents as the signature of the leak, against ~0.69 for the
# honest map baseline.
#
# With conePt gone the pT proxies are harmless -- there is no isolation
# numerator left for them to pair with -- so jet_pt, jet_rawpt, jet_mass and
# mu_ptErr all STAY, as the physical variables they are. That is the same
# bargain FEATURES_DIRECT strikes.
_CNOSV_DROP = set(TIGHT_WP_VARS) - {"mu_jetPtRelv2"}
_CNOSV_DROP |= {"mu_jetRelIso", "jet_muEF", "jet_muonSubtr", "jet_ptratio",
                "jet_neEmEF", "mu_jetNDauCharged",
                "jet_deepjet_b", "jet_deepjet_cvb", "jet_deepjet_cvl",
                "jet_deepjet_qg", "jet_qgl", "jet_puIdDisc"}
FEATURES_CNOSV = [f for f in FEATURES_FULL
                  if f not in _CNOSV_DROP and not f.startswith("sv_")]

# ---------------------------------------------------------------------------
# The KS feature list:  every x variable of the bin-by-bin QCD-vs-TTLJ SIP3D KS
# scan, hi/track/Tools/plots/v22_Run2/ks_binbybin_QCDvsTTLJ_2022EE/incl/ (81
# KS_vs_<X>.png, defined in fakesel_overlay.py::SIP3DX_VARS), minus the three
# miniIso columns (MiniIso, MiniIsoChg, MiniIsoNeu) -> 78. Same order as
# SIP3DX_VARS: muon, jet, tagger, SV, event.
#
# Not a subset of FEATURES_FULL, deliberately, to match the KS list one to one:
#   * mu_eta, mu_phi, jet_eta (signed) and ev_nTrueInt (MC truth) are in
#     EXCLUDED for every other set.
#   * mu_ip3derr = |IP3D| / |SIP3D| and mu_invip3derr = |SIP3D| / |IP3D| are not
#     ntuple branches. They are defined exactly as fakesel_overlay.py defines
#     them and must be added to the parquet before training (NaN where the
#     denominator is 0); load() reads columns by name and will raise otherwise.
#
# mu_sip3d is not here (it is the KS y axis, not an x variable), and neither is
# miniIso, but both are recoverable: IP3D / IP3DErr = SIP3D exactly, and
# conePt / pt = 1 + (miniIso - 0.1) whenever miniIso > 0.1. Kept anyway, by
# decision (2026-11-07) -- this set reproduces the KS list, not a leak-free one.
FEATURES_KS78 = [
    # muon
    "mu_pt", "mu_conept", "mu_eta", "mu_phi",
    "mu_dxy", "mu_dxyerr", "mu_dxysig", "mu_dz", "mu_dzerr", "mu_dzsig",
    "mu_ip3d", "mu_ip3derr", "mu_invip3derr",
    "mu_pfiso03", "mu_pfiso03_chg", "mu_pfiso04", "mu_tkreliso",
    "mu_ptErr", "mu_ptErrRel", "mu_segmentComp", "mu_nStations",
    "mu_nTrkLayers", "mu_mvaTTH", "mu_mvaLowPt", "mu_softMva",
    "mu_jetPtRelv2", "mu_jetRelIso", "mu_jetNDauCharged",
    # jet
    "jet_pt", "jet_rawpt", "jet_eta", "jet_mass", "jet_area", "jet_dr_mu",
    "jet_ptratio", "jet_ptrel", "jet_chHEF", "jet_neHEF", "jet_chEmEF",
    "jet_neEmEF", "jet_muEF", "jet_muonSubtr", "jet_nconst", "jet_nmuons",
    "jet_nelectrons",
    # tagger
    "jet_deepjet_b", "jet_deepjet_cvb", "jet_deepjet_cvl", "jet_deepjet_qg",
    "jet_qgl", "jet_puIdDisc",
    # SV
    "sv_n", "sv_mass", "sv_masssum", "sv_pt", "sv_ptratio", "sv_dlensig",
    "sv_dxysig", "sv_pangle", "sv_chi2", "sv_ntracks", "sv_dr_jet", "sv_dr_mu",
    # event
    "ev_met", "ev_mt", "ev_dphi_mu_met", "ev_ht",
    "ev_njet25", "ev_njet30", "ev_njet40", "ev_njet60",
    "ev_awayjet_pt", "ev_awayjet_dr", "ev_awayjet_dphi",
    "ev_nPV", "ev_nPVsGood", "ev_rho", "ev_nTrueInt",
]
assert len(FEATURES_KS78) == len(set(FEATURES_KS78)) == 78, \
    "FEATURES_KS78 must be the 78 distinct KS x variables"

# 2024 (NanoAODv15): ks78 minus the two inputs NanoAODv15 does not carry, Muon_mvaTTH and Jet_qgl. As in Run 3,
# jet_puIdDisc stays and is all-NaN (PUPPI jets have no pileup ID), so 75 inputs are live.
FEATURES_KS76 = [f for f in FEATURES_KS78 if f not in ("mu_mvaTTH", "jet_qgl")]
# the analysis-note set: ks76 without the all-NaN jet_puIdDisc and without jet_ptrel, the analyzer's own version of
# mu_jetPtRelv2 (same quantity twice)
FEATURES_KS74 = [f for f in FEATURES_KS76 if f not in ("jet_puIdDisc", "jet_ptrel")]
assert len(FEATURES_KS74) == 74
# the inputs of the sv1 fake-factor network, without and with Muon_jetNDauCharged (2026-12-01): does the charged
# multiplicity add flavour information to the three inputs?
FEATURES_SV1 = ["mu_conept", "mu_abseta", "sv_masssum"]
FEATURES_SV1_NCH = FEATURES_SV1 + ["mu_jetNDauCharged"]
# the inputs of the sv3 fake-factor network: sv1 plus the number of constituents of the source jet
FEATURES_SV3 = FEATURES_SV1 + ["jet_nconst"]
# sv1 plus dR(SV, jet), whose gain in the TT-trained ks74 (119.3) is close to that of jet_nconst (127.0) (2026-12-02)
FEATURES_SV1_DRSV = FEATURES_SV1 + ["sv_dr_jet"]

FEATURE_SETS = {
    "full": FEATURES_FULL,
    "notag": FEATURES_NOTAG,
    "noml": FEATURES_NOML,
    "slim": FEATURES_SLIM,
    "slim_ht": FEATURES_SLIM_HT,
    "slim_nokin": FEATURES_SLIM_NOKIN,
    "slim_nomukin": FEATURES_SLIM_NOMUKIN,
    "slim_nomukin28": FEATURES_SLIM_NOMUKIN28,
    "nowp": FEATURES_NOWP,
    "direct": FEATURES_DIRECT,
    "direct_map": FEATURES_DIRECT_MAP,
    "local": FEATURES_LOCAL,
    "cnosv": FEATURES_CNOSV,
    "ks78": FEATURES_KS78,
    "ks76": FEATURES_KS76,
    "ks74": FEATURES_KS74,
    "sv1": FEATURES_SV1,
    "sv1_nch": FEATURES_SV1_NCH,
    "sv3": FEATURES_SV3,
    "sv1_drsv": FEATURES_SV1_DRSV,
}

# Branches present in the ntuple that are deliberately NOT features:
#   mu_pogMedium, mu_isTracker, mu_isPFcand  — implied by the loose WP
#                                              (POG medium ID), so constant
#   mu_eta, mu_phi                           — see mu_abseta comment; phi adds
#                                              only detector noise
#   jet_eta                                  — replaced by derived jet_abseta
#   ev_hasAway30/40                          — hasAway30 is the ntuple gate and
#                                              hasAway40 is the Central region
#                                              cut, both constant after the skim
#   ev_hasAway60                             — redundant with ev_awayjet_pt
#   ev_nTrueInt                              — MC truth, does not exist in data
#   mu_hasJet                                — constant after the skim, see above
EXCLUDED = [
    "mu_pogMedium", "mu_isTracker", "mu_isPFcand", "mu_hasJet",
    "mu_eta", "mu_phi", "jet_eta",
    "ev_hasAway30", "ev_hasAway40", "ev_hasAway60",
    "ev_nTrueInt",
]
