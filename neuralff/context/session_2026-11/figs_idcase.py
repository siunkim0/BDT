"""Closure bars + flavour split, binned vs NEURAL (= sv3), for the two ID cases.
The npz are copied with only `flat` and `sv3` kept and sv3 renamed `neural`, so
every figure label says "neural". Venv, matplotlib.   $V figs_idcase.py
"""
import sys, os
BDT = os.environ.get("NEURALFR_BDT", "/data6/Users/snuintern2/BDT")
sys.path.insert(0, BDT); os.chdir(BDT)
import numpy as np
from pathlib import Path
from neuralff import deck_figs as DF
OUT = Path("neuralff/plots/idcase")
DISP = {"qcd1L": "QCD 1L (self)", "tt1L": "$t\\bar{t}$ 1L", "DY1L": "DY 1L",
        "DY1Lhad": "DY 1L, hadron fakes only", "DY3L": "DY 3L (trilepton 3$\\mu$)", "DY2e1m": "DY 2e1$\\mu$ (Z$\\to$ee + $\\mu$)",
        "DY3Lz": "DY 3$\\mu$, Z tag (Z$\\to\\mu\\mu$ + $\\mu$)", "DY3Lzm": "DY 3$\\mu$, Z tag, MET/$M_T$ < 25",
        "DY3Lzr": "DY 3$\\mu$, Z tag (raw p$_T$ pairing)", "DY3Lzrm": "DY 3$\\mu$, Z tag raw, MET/$M_T$ < 25",
        "DY3Lw10j": "DY 3$\\mu$, Z $\\pm$10, $\\geq$2j 0b", "DY3Lw10jm": "DY 3$\\mu$, Z $\\pm$10, $\\geq$2j 0b, MET/$M_T$ < 25",
        "DY3Lzr10": "DY 3$\\mu$, Z tag $\\pm$10 (raw p$_T$ pairing)",
        "DY3Lzr10dr": "DY 3$\\mu$, Z tag $\\pm$10, $\\Delta$R(fake, $\\mu$) > 0.4",
        "tt1L_noSV": "$t\\bar{t}$ 1L, source jet without SV", "tt1L_SV": "$t\\bar{t}$ 1L, source jet with SV"}
SEL = {"qcd1L": "1 loose $\\mu$ + away jet > 40 GeV, no MET/$M_T$ cut  ·  HELD-OUT test split",
       "tt1L": "1 loose $\\mu$ + away jet > 40 GeV, no MET/$M_T$ cut",
       "DY1L": "1 loose $\\mu$ + away jet > 40 GeV, no MET/$M_T$ cut  ·  every non-prompt muon",
       "DY1Lhad": "1 loose $\\mu$ + away jet > 40 GeV  ·  only muons from hadron decays (leptonType <= -2)",
       "DY3L": "3 loose $\\mu$ (Z + 1), AN trilepton selection, no jet cut  ·  SR = all tight, Observed with >= 1 non-prompt",
       "DY3Lz": "3 loose $\\mu$: tight OS pair with |m - 91.2| < 15, other OS pair outside (veto); FR on the 3rd $\\mu$ only  ·  Observed = 3rd $\\mu$ non-prompt",
       "DY3Lzm": "as DY 3$\\mu$ Z tag, plus MET < 25 and $M_T$(3rd $\\mu$) < 25 (the data validation region's cuts)",
       "DY3Lzr": "as DY 3$\\mu$ Z tag, but the Z pairing and the veto use RAW muon 4-vectors (not cone-p$_T$-scaled)",
       "DY3Lzrm": "raw-4-vector Z pairing/veto, plus MET < 25 and $M_T$(3rd $\\mu$) < 25",
       "DY3Lw10j": "Z tag with |m - 91.2| < 10 and the other OS pair outside 10 GeV; >= 2 jets (pT > 20), 0 DeepJet-M b jets; FR on the 3rd $\\mu$",
       "DY3Lw10jm": "as Z $\\pm$10, >=2 jets, 0 b, plus MET < 25 and $M_T$(3rd $\\mu$) < 25",
       "DY3Lzr10": "3 loose $\\mu$, raw-4-vector pairing: tight OS pair with |m - 91.2| < 10, other OS pair outside 10 GeV (veto), both OS M > 12, no jet cut; FR on the 3rd $\\mu$ only",
       "DY3Lzr10dr": "3 loose $\\mu$, raw-4-vector pairing: tight OS pair with |m - 91.2| < 10, other OS pair outside 10 GeV (veto), both OS M > 12, no jet cut; FR on the 3rd $\\mu$ only, $\\Delta$R > 0.4 from both other $\\mu$",
       "DY2e1m": "2 tight OS e with |m$_{ee}$ - 91.2| < 15 + 1 loose $\\mu$ (closnff 2E1Mu)  ·  only the $\\mu$ can fail, Observed = non-prompt $\\mu$",
       "tt1L_noSV": "1 loose $\\mu$ + away jet > 40 GeV  ·  only muons whose source jet has no SV (sv_n == 0, incl. jet-less)",
       "tt1L_SV": "1 loose $\\mu$ + away jet > 40 GeV  ·  only muons whose source jet has >= 1 SV"}
R = "neuralff/plots/idcase/_raw"
KEEP_PT = {"flat": "flat", "sv3": "neural", "sv3pt": "neural (pT)"}
KEEP_SD = {"flat": "flat", "sv3": "neural", "sv3sdxy": "neural+sigma_dxy"}
KEEP_NC = {"flat": "flat", "sv1": "neural SV", "sv3": "neural"}
KEEP_NH = {"flat": "flat", "sv1": "neural SV", "sv1n": "neural SV+Nch", "sv3": "neural"}
KEEP_EV = {"flat": "flat", "sv3": "neural", "sv3h": "neural+HT", "sv3nj": "neural+nJet", "sv3hnj": "neural+HT+nJet"}
KEEP_PR = {"flat": "flat", "sv3": "neural", "sv3p": "neural+pTrel(μ)"}
KEEP_DY = {"flat": "flat", "sv3": "neural", "sv1": "neural (DY arm)"}
KEEP_BN = {"flat": "flat", "sv3": "neural"}
KEEP_PA = {"flat": "flat", "sv3": "neural", "sv3pa": "neural+SV angle"}
KEEP_CJ = {"flat": "flat", "sv3": "neural", "sv1cj": "neural (CvL+nJet)"}
KEEP_NJ = {"flat": "flat", "sv3": "neural", "sv1cj": "neural (CvL+nJet)", "sv1n30": "neural (nJet)"}
KEEP_DX = {"flat": "flat", "sv3": "neural", "sv1n25d": "neural (nJet25+dxy sig.)"}
KEEP_CV = {"flat": "flat", "sv3": "neural", "sv0c": "neural (CvL)", "sv1c": "neural (CvL+SV)"}
CASES = {
  "case1_miniiso": dict(
      src={"qcd1L": "neuralff/plots/wpsplit/iso/c2d/qcd1L/Run2.npz",
           "tt1L": "neuralff/plots/wpsplit/iso/c2d/tt1L/Run2.npz",
           "DY1L": f"{R}/miniiso/DY1L/Run2.npz", "DY1Lhad": f"{R}/miniiso/DY1Lhad/Run2.npz",
           "DY3L": f"{R}/miniiso/DY3L/Run2.npz"},
      wp="Case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with miniIso < 0.1 (SIP3D < 5 on both sides)"),
  "case2_pfiso": dict(
      src={r: f"{R}/pfiso/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY1L", "DY1Lhad")},
      wp="Case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, PfRelIso04 < 0.4;  "
         "tight: the same with PfRelIso04 < 0.1 (no SIP3D, no miniIso)"),
  "case3_sip": dict(
      src={"qcd1L": "neuralff/plots/wpsplit/sip/c2d/qcd1L/Run2.npz",
           "tt1L": "neuralff/plots/wpsplit/sip/c2d/tt1L/Run2.npz",
           "DY1L": f"{R}/sip/DY1L/Run2.npz", "DY1Lhad": f"{R}/sip/DY1Lhad/Run2.npz",
           "DY3L": f"{R}/sip/DY3L/Run2.npz",
           "DY3Lz": f"{R}/sip/DY3Lz/Run2.npz", "DY3Lzm": f"{R}/sip/DY3Lzm/Run2.npz",
           "DY3Lzr": f"{R}/sip/DY3Lzr/Run2.npz", "DY3Lzrm": f"{R}/sip/DY3Lzrm/Run2.npz",
           "DY3Lw10j": f"{R}/sip/DY3Lw10j/Run2.npz", "DY3Lw10jm": f"{R}/sip/DY3Lw10jm/Run2.npz"},
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  "case4_full": dict(
      src={"qcd1L": "neuralff/plots/wpsplit/full/c2d/qcd1L/Run2.npz",
           "tt1L": "neuralff/plots/wpsplit/full/c2d/tt1L/Run2.npz",
           "DY1L": "neuralff/plots/binned3d_oldwp/c2d/DY1L/Run2.npz",
           "DY1Lhad": "neuralff/plots/binned3d_oldwp/c2d/DY1Lhad/Run2.npz",
           "DY3L": "neuralff/plots/binned3d_oldwp/c2d/DY3L/Run2.npz",
           "DY3Lz": f"{R}/full_z/DY3Lz/Run2.npz", "DY3Lzm": f"{R}/full_z/DY3Lzm/Run2.npz",
           "DY3Lzr": f"{R}/full_z/DY3Lzr/Run2.npz", "DY3Lzrm": f"{R}/full_z/DY3Lzrm/Run2.npz",
           "DY3Lw10j": f"{R}/full_z/DY3Lw10j/Run2.npz", "DY3Lw10jm": f"{R}/full_z/DY3Lw10jm/Run2.npz"},
      wp="Case 4 (analysis WP) — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 and miniIso < 0.1"),
  # the NoSIP3D production (tag nffns). qcd1L / tt1L from the earlier no-SIP3D
  # study (same config nff_nosip.yaml, model nff_qcdns_sv3.pt); no DY3L exists
  "case5_nosip": dict(
      src={"qcd1L": "neuralff/plots/newid/qcd1L/Run2.npz",
           "tt1L": "neuralff/plots/jetbin_oldwp/nosip/tt1L/Run2.npz",
           "DY1L": f"{R}/nosip/DY1L/Run2.npz", "DY1Lhad": f"{R}/nosip/DY1Lhad/Run2.npz"},
      wp="Case 5 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.6;  "
         "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
  "case3_sip_ptrel": dict(
      src={r: f"{R}/sip_p/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY1L", "DY1Lhad", "DY3L")},
      keep={"flat": "flat", "sv3": "neural", "sv3p": "neural+pTrel"},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); "
         "neural+pTrel = the same + mu_jetPtRelv2",
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  "case4_mupt_jetpt": dict(
      src={r: f"{R}/full_mj/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY1L", "DY1Lhad", "DY3L")},
      keep={"flat": "flat", "sv3": "neural", "mj6": "mupt+jetpt(6)"},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); mupt+jetpt(6) = network on "
         "(mu pT, jet pT, |eta|, SV mass sum, jet N_const, mu_jetPtRelv2), no conePt",
      no_bkgcc=True,
      wp="Case 4 (analysis WP) — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 and miniIso < 0.1"),
  # case 3 with the DeepJet arms -- inputs the rules exclude because the taggers read
  # the muon's own IP (F_tagger_uses_sip3d_light.png); shown to see what they do
  "case3_dj": dict(
      src={r: f"{R}/sip_dj/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "tt1L_noSV", "tt1L_SV", "DY1L", "DY1Lhad")},
      keep={"flat": "flat", "sv3": "neural", "sv3b": "neural+DJ b", "sv3cvb": "neural+DJ CvB",
            "sv3bcvb": "neural+DJ b+CvB"},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); +DJ b / +DJ CvB / +DJ b+CvB = the same "
         "+ the source jet's DeepJet b / CvB / both (taggers read the muon's own IP: excluded by the rules)",
      no_bkgcc=True,
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  # case 3 with the IP3D-uncertainty arm (sigma = IP3D / SIP3D, the label's denominator)
  "case3_sig": dict(
      src={r: f"{R}/sip_sig/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "tt1L_noSV", "tt1L_SV", "DY1L", "DY1Lhad")},
      keep={"flat": "flat", "sv3": "neural", "sv3pv": "neural+PV score", "sv3sig": "neural+sigma_IP"},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); +PV score = the same + log(PV sum pT^2); "
         "+sigma_IP = the same + log(IP3D / SIP3D), the 3D impact-parameter uncertainty",
      no_bkgcc=True,
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  # jet_dr_mu arms. Bars per region (user's choice): ttbar = binned, sv3, sv3dr;
  # DY = binned, sv3, svdr; QCD self = all four. qcd1L must stay FIRST: the
  # flavour-split legend is drawn from panel 0 only, and that panel has every arm
  "case4_dr": dict(
      src={r: f"{R}/full_dr/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY1L", "DY1Lhad", "DY3L", "DY2e1m")},
      keep_by_region={
          "qcd1L": {"flat": "flat", "sv3": "neural", "sv3dr": "neural+dR", "svdr": "neural SV+dR (no Nconst)"},
          "tt1L": {"flat": "flat", "sv3": "neural", "sv3dr": "neural+dR"},
          **{r: {"flat": "flat", "sv3": "neural", "svdr": "neural SV+dR (no Nconst)"}
             for r in ("DY1L", "DY1Lhad", "DY3L", "DY2e1m")}},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); neural+dR = the same + "
         "dR(mu, jet); neural SV+dR (no Nconst) = (conePt, |eta|, SV mass sum, dR(mu, jet))",
      no_bkgcc=True,
      wp="Case 4 (analysis WP) — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 and miniIso < 0.1"),
  # jet_dr_mu arms. Bars per region (user's choice): ttbar = binned, sv3, sv3dr;
  # DY = binned, sv3, svdr; QCD self = all four. qcd1L must stay FIRST: the
  # flavour-split legend is drawn from panel 0 only, and that panel has every arm
  "case3_dr": dict(
      src={r: f"{R}/sip_dr/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY1L", "DY1Lhad", "DY3L", "DY2e1m")},
      keep_by_region={
          "qcd1L": {"flat": "flat", "sv3": "neural", "sv3dr": "neural+dR", "svdr": "neural SV+dR (no Nconst)"},
          "tt1L": {"flat": "flat", "sv3": "neural", "sv3dr": "neural+dR"},
          **{r: {"flat": "flat", "sv3": "neural", "svdr": "neural SV+dR (no Nconst)"}
             for r in ("DY1L", "DY1Lhad", "DY3L", "DY2e1m")}},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); neural+dR = the same + "
         "dR(mu, jet); neural SV+dR (no Nconst) = (conePt, |eta|, SV mass sum, dR(mu, jet))",
      no_bkgcc=True,
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  # case 3 (SIP3D label) with the primary-vertex arms (tag nffpv): does a network use the
  # PV quality (log PV sum pt^2, ndof, chi2, nPVgood) that a binned axis barely used?
  "case3_pv": dict(
      src={r: f"{R}/sip_pv/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "tt1L_noSV", "tt1L_SV", "DY1L", "DY1Lhad")},
      keep={"flat": "flat", "sv3": "neural", "sv3pv": "neural+PV score", "sv3pva": "neural+PV all"},
      nn="neural = network on (conePt, |eta|, SV mass sum, jet N_const); +PV score = the same + log(PV sum pT^2); "
         "+PV all = + log(PV sum pT^2), PV ndof, PV chi2, N good PV",
      no_bkgcc=True,
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  # one DeepJet output at a time on sv1, the same five bars in every region
  "case3_svdj": dict(
      src={r: f"{R}/sip_svdj/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY1L", "DY1Lhad", "DY3L", "DY2e1m")},
      keep={"flat": "flat", "sv1": "neural SV", "sv1cvb": "neural SV+CvB", "sv1cvl": "neural SV+CvL",
            "sv1b": "neural SV+b"},
      nn="neural SV = network on (conePt, |eta|, SV mass sum); +CvB / +CvL / +b = the same + the source "
         "jet's DeepJet CvB / CvL / b (the taggers read the muon's own IP: excluded by the rules)",
      no_bkgcc=True,
      wp="Case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.6;  "
         "tight: the same with SIP3D < 3 (miniIso < 0.6 on both sides)"),
  # Run 3 ID cases (2026-10-30, tags nff3{ns,wp,ni} / closdy3{ns,wp,ni}); one
  # production per loose WP, binned c2d map + sv3 measured on Run 3 QCD (sv3m dropped
  # from the figures 2026-11-01: binned and neural only, as Run 2)
  **{f"run3_{c}": dict(
      src={r: f"{R}/r3_{k}/{r}/Run3.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run3", bare=True,     # binned + neural only (as Run 2), no caption / footer
      no_bkgcc=True, wp=w)
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  # Run 2 twins (2026-10-31, tags nff2{ns,wp,ni} / closdy2{ns,wp,ni}): the same WPs, the
  # same regions, written into the run3_case* folders as <region>/Run2/ so the two runs
  # sit side by side. sv3 only -- the jet multiplicities do not exist in Run 2
  **{f"run2_{c}": dict(
      src={r: f"{R}/r2_{k}/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run2", dir=f"run3_{c}", bare=True,
      no_bkgcc=True, wp=w.replace("Run 3 case", "Run 2 case"))
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  # 2026-11-02: + sv3pt (conePt -> raw muon pT), both runs, folders run3_case*_mupt
  **{f"run3_{c}_mupt": dict(
      src={r: f"{R}/pt_r3_{k}/{r}/Run3.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run3", bare=True, keep=KEEP_PT, no_bkgcc=True, wp=w)
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  **{f"run2_{c}_mupt": dict(
      src={r: f"{R}/pt_r2_{k}/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run2", dir=f"run3_{c}_mupt", bare=True, keep=KEEP_PT, no_bkgcc=True, wp=w.replace("Run 3 case", "Run 2 case"))
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  # 2026-11-02: + sv3sdxy (sv3 + sigma(dxy)), both runs, folders run3_case*_sdxy
  **{f"run3_{c}_sdxy": dict(
      src={r: f"{R}/sd_r3_{k}/{r}/Run3.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run3", bare=True, keep=KEEP_SD, no_bkgcc=True, wp=w)
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  **{f"run2_{c}_sdxy": dict(
      src={r: f"{R}/sd_r2_{k}/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run2", dir=f"run3_{c}_sdxy", bare=True, keep=KEEP_SD, no_bkgcc=True, wp=w.replace("Run 3 case", "Run 2 case"))
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  # 2026-11-02: jet_nconst on/off: sv1 (conePt, |eta|, SV mass) vs sv3, both runs, folders run3_case*_sv1
  **{f"run3_{c}_sv1": dict(
      src={r: f"{R}/nc_r3_{k}/{r}/Run3.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run3", bare=True, keep=KEEP_NC, no_bkgcc=True, wp=w)
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  **{f"run2_{c}_sv1": dict(
      src={r: f"{R}/nc_r2_{k}/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run2", dir=f"run3_{c}_sv1", bare=True, keep=KEEP_NC, no_bkgcc=True, wp=w.replace("Run 3 case", "Run 2 case"))
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  # 2026-11-04: the same three arms on DY with dR(fake, other mu) > 0.4, beside DY without it
  **{f"run{n}_case2_full_dyarm_dr": dict(
      src={r: f"{R}/dydr_r{n}_full/{r}/Run{n}.npz" for r in ("DY3Lzr10", "DY3Lzr10dr")},
      run=f"Run{n}", dir="run3_case2_full_dyarm_dr", bare=True, keep=KEEP_DY, no_bkgcc=True,
      wp=(f"Run {n} case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
          "tight: the same with SIP3D < 3 and miniIso < 0.1"))
     for n in ("3", "2")},
  # 2026-11-03: case-2 DY arm chosen by dy_scan.py (sv1 = no jet_nconst) beside sv3 (the tt arm)
  **{f"run{n}_case2_full_dyarm": dict(
      src={r: f"{R}/dy_r{n}_full/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run=f"Run{n}", dir="run3_case2_full_dyarm", bare=True, keep=KEEP_DY, no_bkgcc=True,
      wp=(f"Run {n} case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
          "tight: the same with SIP3D < 3 and miniIso < 0.1"))
     for n in ("3", "2")},
  # 2026-11-03: + mu_jetPtRelv2 (sv3p), the c handle; both runs, folders run3_case*_ptrel
  **{f"run{n}_{c}_ptrel": dict(
      src={r: f"{R}/pr_r{n}_{k}/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run=f"Run{n}", dir=f"run3_{c}_ptrel", bare=True, keep=KEEP_PR, no_bkgcc=True,
      wp=w.replace("Run 3 case", f"Run {n} case"))
     for n in ("3", "2")
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  # 2026-11-02: + sv3h / sv3nj / sv3hnj (HT, N jets pT > 25), both runs, folders run3_case*_evt
  **{f"run3_{c}_evt": dict(
      src={r: f"{R}/ev_r3_{k}/{r}/Run3.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run3", bare=True, keep=KEEP_EV, no_bkgcc=True, wp=w)
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
  **{f"run2_{c}_evt": dict(
      src={r: f"{R}/ev_r2_{k}/{r}/Run2.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10")},
      run="Run2", dir=f"run3_{c}_evt", bare=True, keep=KEEP_EV, no_bkgcc=True, wp=w.replace("Run 3 case", "Run 2 case"))
     for c, k, w in (
      ("case1_nosip", "nosip",
       "Run 3 case 1 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, miniIso < 0.4;  "
       "tight: the same with miniIso < 0.1 (no SIP3D on either side)"),
      ("case2_full", "full",
       "Run 3 case 2 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5, miniIso < 0.4;  "
       "tight: the same with SIP3D < 3 and miniIso < 0.1"),
      ("case3_sip", "sip",
       "Run 3 case 3 — loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, SIP3D < 5;  "
       "tight: the same with SIP3D < 3 (no miniIso on either side)"))},
}
# 2026-11-04: case 2 shows pile-up on every flavour-split panel, and gains the per-muon DY 1L
# region (FR-measurement selection on DY MC, fake.sh r23dy1l -> dy1l_r*_full) once it is dumped
# run3_case2_full keeps its original figures: the pile-up versions are NEW files there
# (`tag` -> *_pileup.png, `bars_for` -> only the new DY1L bars are drawn). dyarm_dr is binned +
# neural only (user, 2026-11-04)
for n in ("3", "2"):
    CASES[f"run{n}_case2_full_pileup"] = dict(CASES[f"run{n}_case2_full"], src=dict(CASES[f"run{n}_case2_full"]["src"]),
                                              dir="run3_case2_full", tag="_pileup", show_pileup=True,
                                              bars_for=("DY1L",))
    for k in (f"run{n}_case2_full_dyarm", f"run{n}_case2_full_dyarm_dr"):
        CASES[k]["show_pileup"] = True
    CASES[f"run{n}_case2_full_dyarm_dr"]["keep"] = KEEP_BN
    # the run3_case2_full flavour split (QCD 1L, tt 1L, DY 3mu; binned + neural, pile-up hidden)
    # with the DY panel swapped for its dR(fake, mu) > 0.4 version -- new files in dyarm_dr
    CASES[f"run{n}_case2_full_dr3"] = dict(
        src={"qcd1L": f"{R}/r{n}_full/qcd1L/Run{n}.npz", "tt1L": f"{R}/r{n}_full/tt1L/Run{n}.npz",
             "DY3Lzr10dr": f"{R}/dydr_r{n}_full/DY3Lzr10dr/Run{n}.npz"},
        run=f"Run{n}", dir="run3_case2_full_dyarm_dr", bare=True, keep=KEEP_BN, no_bkgcc=True,
        tag="_qcd_tt_dy", bars_for=(), wp=CASES[f"run{n}_case2_full"]["wp"])
    # run3_case2_full_sv1 (binned / neural SV / neural) + the DY 1L panel -- new *_dy1l files there
    CASES[f"run{n}_case2_full_sv1_dy1l"] = dict(
        CASES[f"run{n}_case2_full_sv1"], dir="run3_case2_full_sv1", tag="_dy1l", bars_for=("DY1L",),
        src=dict(CASES[f"run{n}_case2_full_sv1"]["src"], DY1L=f"{R}/dy1l_r{n}_full/DY1L/Run{n}.npz"))
    # sv3 + SV pointing angle (sv3pa) on all four regions, folder run3_case2_full_svpa
    CASES[f"run{n}_case2_full_svpa"] = dict(
        src={r: f"{R}/pa_r{n}_full/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10", "DY1L")},
        run=f"Run{n}", dir="run3_case2_full_svpa", bare=True, keep=KEEP_PA, no_bkgcc=True,
        wp=CASES[f"run{n}_case2_full"]["wp"])
    # the _pileup figure (QCD, tt, DY 3mu, DY 1L; binned + neural; pile-up shown) with the fake's
    # flavour from dR<0.4 hardest-jet matching instead of jetIdx -- folder run3_case2_full_drjet
    CASES[f"run{n}_case2_full_drjet"] = dict(
        src={r: f"{R}/drj_r{n}_full/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10", "DY1L")},
        run=f"Run{n}", dir="run3_case2_full_drjet", bare=True, keep=KEEP_BN, no_bkgcc=True,
        show_pileup=True, bars_for=(),
        wp=CASES[f"run{n}_case2_full"]["wp"] + "  ·  fake flavour: hardest reco jet within $\\Delta$R < 0.4")
    # sv1cj (conePt, |eta|, N jets pT>30, SV mass, DeepJet CvL) on all four regions, folder run3_case2_full_svcj
    CASES[f"run{n}_case2_full_svcj"] = dict(
        src={"qcd1L": f"{R}/cj1_r{n}_full/qcd1L/Run{n}.npz", "tt1L": f"{R}/cj1_r{n}_full/tt1L/Run{n}.npz",
             "DY3Lzr10": f"{R}/cj3_r{n}_full/DY3Lzr10/Run{n}.npz", "DY1L": f"{R}/cj1_r{n}_full/DY1L/Run{n}.npz"},
        run=f"Run{n}", dir="run3_case2_full_svcj", bare=True, keep=KEEP_CJ, no_bkgcc=True,
        wp=CASES[f"run{n}_case2_full"]["wp"])
    # sv1n30 (conePt, |eta|, N jets pT>30, SV mass) beside sv3 and sv1cj -- does CvL cause sv1cj's clamping?
    CASES[f"run{n}_case2_full_svnj"] = dict(
        src={r: f"{R}/n30_r{n}_full/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10", "DY1L")},
        run=f"Run{n}", dir="run3_case2_full_svnj", bare=True, keep=KEEP_NJ, no_bkgcc=True,
        wp=CASES[f"run{n}_case2_full"]["wp"])
    # sv1n25d (conePt, |eta|, N jets pT>25, SV mass, mu_dxysig) beside sv3, folder run3_case2_full_svdxy
    CASES[f"run{n}_case2_full_svdxy"] = dict(
        src={r: f"{R}/d25_r{n}_full/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10", "DY1L")},
        run=f"Run{n}", dir="run3_case2_full_svdxy", bare=True, keep=KEEP_DX, no_bkgcc=True,
        wp=CASES[f"run{n}_case2_full"]["wp"])
    # sv0c (conePt, |eta|, CvL) and sv1c (+ SV mass) beside sv3, folder run3_case2_full_cvl
    CASES[f"run{n}_case2_full_cvl"] = dict(
        src={r: f"{R}/cvl_r{n}_full/{r}/Run{n}.npz" for r in ("qcd1L", "tt1L", "DY3Lzr10", "DY1L")},
        run=f"Run{n}", dir="run3_case2_full_cvl", bare=True, keep=KEEP_CV, no_bkgcc=True,
        wp=CASES[f"run{n}_case2_full"]["wp"])
    # QCD 1L, tt 1L, DY 1L only (binned + neural, pile-up shown) -- new files in run3_case2_full
    CASES[f"run{n}_case2_full_dy1l"] = dict(
        src={"qcd1L": f"{R}/r{n}_full/qcd1L/Run{n}.npz", "tt1L": f"{R}/r{n}_full/tt1L/Run{n}.npz",
             "DY1L": f"{R}/dy1l_r{n}_full/DY1L/Run{n}.npz"},
        run=f"Run{n}", dir="run3_case2_full", bare=True, keep=KEEP_BN, no_bkgcc=True,
        tag="_qcd_tt_dy1l", show_pileup=True, bars_for=(), wp=CASES[f"run{n}_case2_full"]["wp"])
    dy1l = f"{R}/dy1l_r{n}_full/DY1L/Run{n}.npz"
    if os.path.exists(dy1l):
        for k in (f"run{n}_case2_full_pileup", f"run{n}_case2_full_dyarm"):
            CASES[k]["src"]["DY1L"] = dy1l
# 2024 (NanoAODv15, v15 fake analyzer), case 2: QCD 1L / tt 1L / DY 1L (no DY 3mu: closnff not ported to v15)
CASES["run2024_case2_full"] = dict(
    src={r: f"{R}/r24_full/{r}/2024.npz" for r in ("qcd1L", "tt1L", "DY1L")},
    run="2024", dir="run2024_case2_full", bare=True, keep=KEEP_BN, no_bkgcc=True,
    wp=CASES["run3_case2_full"]["wp"].replace("Run 3 case 2", "2024 (NanoAODv15) case 2"))
# 2026-11-23: jet_nconst on/off in 2024 -- sv1 (conePt, |eta|, SV mass) beside sv3; twin of run3_case2_full_sv1
CASES["run2024_case2_full_sv1"] = dict(
    src={r: f"{R}/r24_sv1/{r}/2024.npz" for r in ("qcd1L", "tt1L", "DY1L")},
    run="2024", dir="run2024_case2_full_sv1", bare=True, keep=KEEP_NC, no_bkgcc=True,
    wp=CASES["run2024_case2_full"]["wp"])
# 2026-12-01: sv1n (conePt, |eta|, SV mass, mu_jetNDauCharged) beside sv1 and sv3
CASES["run2024_case2_full_sv1n"] = dict(
    src={r: f"{R}/r24_sv1n/{r}/2024.npz" for r in ("qcd1L", "tt1L", "DY1L")},
    run="2024", dir="run2024_case2_full_sv1n", bare=True, keep=KEEP_NH, no_bkgcc=True,
    wp=CASES["run2024_case2_full"]["wp"])
# 2026-12-08: the MVA-based ID (dump_idcase.py r24pm_full), binned vs neural (sv3), the run2024_case2_full layout
CASES["run2024_promptmva_full"] = dict(
    src={r: f"{R}/r24pm_full/{r}/2024.npz" for r in ("qcd1L", "tt1L", "DY1L")},
    run="2024", dir="run2024_promptmva_full", bare=True, keep=KEEP_BN, no_bkgcc=True,
    wp="2024 (NanoAODv15) MVA-based ID \u2014 loose: POG Medium, |dZ| < 0.1, TkRelIso < 0.4, |dxy| < 0.05, SIP3D < 8, "
       "miniIso < 0.4;  tight: the same with promptMVA > 0.85")
# 2026-11-29: the same layout for the other 2024 productions / cuts (dump_idcase.py: e8, mr, mra)
for _t in ("e8", "mr", "mra", "e8mr", "e8mra"):
    for _k in ("run2024_case2_full", "run2024_case2_full_sv1"):
        _e = _k.replace("run2024_", f"run2024{_t}_")
        _w = {"mr": "  ·  MET < 25, M_T < 25 GeV", "mra": "  ·  QCD: MET < 25, M_T < 25 GeV"}.get(_t.replace("e8", ""), "")
        CASES[_e] = dict(CASES[_k], src={r: v.replace("/r24_", f"/r24{_t}_") for r, v in CASES[_k]["src"].items()}, dir=_e,
                         wp=CASES[_k]["wp"] + _w)
KEEP = {"flat": "flat", "sv3": "neural"}
PANELS = {}      # folder -> run -> [(region, title, rows)], for the Run 2 | Run 3 figure

def est_of(key, ests):
    for e in sorted(ests, key=len, reverse=True):
        for suf in (f"_{e}_err", f"_{e}"):
            if key.endswith(suf):
                pre = key[:-len(suf)]
                if pre.endswith("__exp") or pre in ("total", "n_clipped"):
                    return e, pre, suf.endswith("_err")
    return None

def rename(src, dst, KEEP=KEEP):
    d = np.load(src, allow_pickle=True)
    ests = [str(x) for x in d["estimators"]]
    out = {}
    for k in d.files:
        hit = est_of(k, ests)
        if hit is None:
            out[k] = d[k]; continue
        e, pre, err = hit
        if e in KEEP:
            out[f"{pre}_{KEEP[e]}" + ("_err" if err else "")] = d[k]
    out["estimators"] = np.array([KEEP[e] for e in ests if e in KEEP])
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out)
    return dst

for case, c in CASES.items():
    if sys.argv[1:] and case not in sys.argv[1:]:
        continue
    panels = []
    run = c.get("run", "Run2")
    run_disp = run.replace("Run", "Run ")
    folder = c.get("dir", case)
    for r, src in c["src"].items():
        if not os.path.exists(src):
            print("[skip]", src, flush=True); continue
        keep = c.get("keep_by_region", {}).get(r, c.get("keep", KEEP))
        npz = rename(src, OUT / folder / r / f"{run}.npz", keep)
        ests = list(keep.values())
        d = np.load(npz, allow_pickle=True)
        o, oe = float(d["truth_total"][0]), float(d["truth_total_err"][0])
        vals, errs = [], []
        for e in ests:
            t, te = float(d[f"total_{e}"][0]), float(d[f"total_{e}_err"][0])
            vals.append(t / o); errs.append(t / o * np.hypot(te / t, oe / o))
        lo = min(min(v - e for v, e in zip(vals, errs)), 1.0); hi = max(max(v + e for v, e in zip(vals, errs)), 1.0)
        pad = max(0.03 * (hi - lo), 0.02)
        ylim = (np.floor((lo - pad) * 100) / 100, np.ceil((hi + pad) * 100) / 100)
        n = int(d["n_rows"][0]) if "n_rows" in d.files else int(d["n_events"][0])
        unit = "loose rows" if "n_rows" in d.files else "events"
        sub = (f"{SEL[r]}  ·  {n/1e6:.2f}M {unit}  ·  Observed = {o:,.0f} weighted  ·  "
               + ("matrix form" if c.get("no_bkgcc") else "matrix form, the sum bkg.cc computes"))
        if c.get("bars_for") is None or r in c["bars_for"]:
            dest = OUT / folder / r / run / "closure_bars.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            DF._closure_bars(["binned" if e == "flat" else e for e in ests], vals,
                             [e != "flat" for e in ests], ylim,
                             f"Inclusive closure PER MUON — {DISP[r]}, {run_disp}", sub,
                             "" if c.get("bare") else
                             c["wp"] + ".  Binned = (conePt, |eta|) map measured on QCD; " +
                             c.get("nn", "neural = network on (conePt, |eta|, SV mass sum, jet N_const)") +
                             ". Errors are statistical only.",
                             dest, errs=errs, kinds=ests, tight=True, key=not c.get("bare"))
            print(f"[saved] {dest}   " + "  ".join(f"{e} {v:.3f}+-{er:.3f}" for e, v, er in zip(ests, vals, errs)), flush=True)
        rows = DF.flavour_split_rows(npz, ests)
        if r == "DY1L" or c.get("show_pileup"):   # pile-up is ~40% of DY 1L truth (no gen match)
            rows["show"] = {"pileup"}
        panels.append((f"{DISP[r]}  {run}", rows))
        PANELS.setdefault((folder, c.get("tag", "")), {}).setdefault(run, []).append((r, f"{DISP[r]}  {run}", rows))
    if panels:
        tag = c.get("tag", "")
        fname = (f"F_flavour_split_{folder}{tag}.png" if folder == case or (tag and run == "Run3")
                 else f"F_flavour_split_{folder}_{run}{tag}.png")
        DF.fig_flavour_split(panels, OUT / folder, fname=fname,
                             suptitle="Closure by the fake's own flavour: binned vs neural",
                             subtitle=c["wp"], abs_sum=True, footer=not c.get("bare"))
        print(f"[saved] {OUT/folder}/{fname}", flush=True)
# Run 2 | Run 3, region by region, for every folder that holds both runs
for (folder, tag), runs in PANELS.items():
    if not {"Run2", "Run3"} <= set(runs):
        continue
    r3 = {r: (t, rows) for r, t, rows in runs["Run3"]}
    both = []
    for r, t, rows in runs["Run2"]:
        if r in r3:
            both += [(t, rows), r3[r]]
    fname = f"F_flavour_split_{folder}_Run2_vs_Run3{tag}.png"
    DF.fig_flavour_split(both, OUT / folder, fname=fname,
                         suptitle="Closure by the fake's own flavour: Run 2 | Run 3, binned vs neural",
                         subtitle=CASES[folder]["wp"].replace("Run 3 case", "Case"),
                         abs_sum=True, footer=False)
    print(f"[saved] {OUT/folder}/{fname}", flush=True)
# Run 3 (2022-23, NanoAODv13) | 2024 (NanoAODv15), case 2, QCD 1L / tt 1L / DY 1L, region by region
if "2024" in PANELS.get(("run2024_case2_full", ""), {}):
    r24 = {r: (t, rows) for r, t, rows in PANELS[("run2024_case2_full", "")]["2024"]}
    both = []
    for r in ("qcd1L", "tt1L", "DY1L"):
        src3 = OUT / "run3_case2_full" / r / "Run3.npz"
        if r not in r24 or not src3.exists():
            continue
        rows3 = DF.flavour_split_rows(src3, ["flat", "neural"])
        if r == "DY1L":
            rows3["show"] = {"pileup"}
        both += [(f"{DISP[r]}  Run3", rows3), r24[r]]
    if both:
        fname = "F_flavour_split_run2024_case2_full_Run3_vs_2024.png"
        DF.fig_flavour_split(both, OUT / "run2024_case2_full", fname=fname,
                             suptitle="Closure by the fake's own flavour: Run 3 (2022-23, NanoAODv13) | 2024 (NanoAODv15), binned vs neural",
                             subtitle=CASES["run2024_case2_full"]["wp"].replace("2024 (NanoAODv15) case", "Case"),
                             abs_sum=True, footer=False)
        print(f"[saved] {OUT}/run2024_case2_full/{fname}", flush=True)
print("FIGS IDCASE DONE", flush=True)
