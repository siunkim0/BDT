"""Dumps for the two ID cases (binned conePt map, measured on QCD, vs sv3).
  miniiso : tight = loose & miniIso < 0.1, SIP3D < 5 on both (= wpsplit `iso`;
            QCD / tt1L are reused from plots/wpsplit/iso/c2d, only DY1L here)
  pfiso   : PF-iso WP, tag nffj (loose PfRelIso04 < 0.4, tight < 0.1)
Output plots/idcase/_raw/<case>/<region>/Run2.npz.   $V dump_idcase.py [case ...]
"""
import sys, os, time
BDT = os.environ.get("NEURALFR_BDT", "/data6/Users/snuintern2/BDT")
sys.path.insert(0, BDT); os.chdir(BDT)
from neuralff import closure_root as C
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("IDCASE_RAW", "neuralff/plots/idcase/_raw")   # an existing npz is skipped, so re-dump elsewhere
QN, QJ = "fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet", "fakeflavor/data/ntuples_nffj/QCD_MuEnriched.parquet"
CLOS = os.environ.get("SKNANO_OUTPUT", "/gv0/Users/snuintern2/SKNanoOutput") + "/closnff"
# the DY trilepton closure as context/dump_cjet_pr.py runs DY_trilep; a config
# `label:` block is applied per slot by dump_trilepton (analysis-WP trees only)
DY3L = ["--trilepton", "--channel", "3mu", "--truth-fake",
        "--closnff", f"{CLOS}/OpenJet,{CLOS}/OpenJet_Skip2Mu", "--closnff-tag", "closdy",
        "--closnff-glob", "201*_closdy/DYJets*.root", "--closnff-exclude", "_MG,_MiNNLO"]
# the DY 2E1Mu closure (closnff channel 4, tag closdyee, 2026-10-13): Z->ee tag + one
# muon. Both electrons tight and |m_ee - 91.2| < 15 offline, so only the muon can fail
# and only the muon fake factor enters. Same OpenJet_Skip2Mu layout as closdy.
DY2E1M = ["--trilepton", "--channel", "2e1mu", "--truth-fake",
          "--closnff", f"{CLOS}/OpenJet_Skip2Mu", "--closnff-tag", "closdyee",
          "--closnff-glob", "201*_closdyee/DYJets*.root", "--closnff-exclude", "_MG,_MiNNLO",
          "--select", "el1_isTight == 1, el2_isTight == 1, pair_dmz < 15"]
# 3mu_z (2026-10-30): the DATA validation's Z->mumu+mu construction on the same DY MC
# trees as DY3L -- Z = the OS pair closest to 91.2 (|m - 91.2| < 15), the other OS pair
# NOT in the window (ambiguity veto), both Z muons tight (analysis tight), and only the
# remaining muon is a fake-rate slot. DY3Lzm adds the data VR's MET < 25 & M_T < 25.
DY3LZ = ["--trilepton", "--channel", "3mu_z", "--truth-fake",
         "--closnff", f"{CLOS}/OpenJet,{CLOS}/OpenJet_Skip2Mu", "--closnff-tag", "closdy",
         "--closnff-glob", "201*_closdy/DYJets*.root", "--closnff-exclude", "_MG,_MiNNLO"]
DY3LZM = DY3LZ + ["--select", "ev_met < 25, np_mt < 25"]
# the same with the Z pairing / ambiguity veto redone from RAW muon 4-vectors
# (closnff pairs cone-pT-scaled muons); closure_root --channel 3mu_zraw
DY3LZR = ["3mu_zraw" if x == "3mu_z" else x for x in DY3LZ]
DY3LZRM = DY3LZR + ["--select", "ev_met < 25, np_mt < 25"]
# 2026-10-30: Z window AND ambiguity veto narrowed to 10 GeV, plus >= 2 jets and
# no b-tagged jet in the event (jets are lepton-cleaned, so the fake's own jet is
# not counted); M > 12 kept
DY3LW10J = DY3LZ + ["--z-window", "10", "--select", "ev_njet >= 2, ev_nbjet == 0"]
DY3LW10JM = DY3LZ + ["--z-window", "10", "--select", "ev_njet >= 2, ev_nbjet == 0, ev_met < 25, np_mt < 25"]
# Run 3 ID cases (2026-10-30, fake.sh block r3id): one production per loose WP,
# tags nff3{ns,wp,ni} (fake MakeTree) / closdy3{ns,wp,ni} (closnff OpenJet,Skip2Mu).
# DY 3mu = raw-4-vector Z pairing, Z window AND ambiguity veto +-10 GeV, M > 12
# kept, no jet cut; FR on the 3rd muon only, Z muons keep the analysis tight.
# Run 2 twin (2026-10-31, fake.sh block r2id): the same WPs (MatchWP underneath),
# tags nff2{ns,wp,ni} / closdy2{ns,wp,ni}, sv3 only (no jet multiplicities in Run 2)
def r3dy(flagdir, tag, years="202"):
    return ["--trilepton", "--channel", "3mu_zraw", "--truth-fake", "--z-window", "10",
            "--closnff", f"{CLOS}/{flagdir}", "--closnff-tag", tag,
            "--closnff-glob", f"{years}*_{tag}/DYJets*.root", "--closnff-exclude", "_MG,_MiNNLO"]
def r3job(cfg, tag, flagdir, run="Run3", arms=None, dytag=None):
    nt = f"fakeflavor/data/ntuples_{tag}"
    r = run[-1]                                   # "3" or "2"
    return dict(cfg=f"neuralff/config/{cfg}", src=f"qcd{r}" + tag[-2:],
                arms=arms or ("sv3,sv3m" if r == "3" else "sv3"),
                q=f"{nt}/QCD_MuEnriched.parquet", label=run,
                reg={"qcd1L": ["--ntuples", f"{nt}/QCD_MuEnriched.parquet", "--split", "test"],
                     "tt1L": ["--ntuples", f"{nt}/TTLJ.parquet"],
                     "DY3Lzr10": r3dy(flagdir, dytag or f"closdy{r}" + tag[-2:], "202" if r == "3" else "201")})
JOBS = {
  "miniiso": dict(cfg=f"{HERE}/cfg_iso_axis_c2d.yaml", src="qcdiso", arms="sv3", q=QN,
                  reg={"DY3L": DY3L, "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                       "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                                   "--select", "leptonType <= -2"]}),
  # case 3: tight = loose & SIP3D < 3 (iso the same on both sides) = wpsplit `sip`
  "sip": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsip", arms="sv3", q=QN,
              reg={"DY3L": DY3L, "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                   "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                               "--select", "leptonType <= -2"],
                   "DY3Lz": DY3LZ, "DY3Lzm": DY3LZM, "DY3Lzr": DY3LZR, "DY3Lzrm": DY3LZRM,
                   "DY3Lw10j": DY3LW10J, "DY3Lw10jm": DY3LW10JM}),
  # case 4 (analysis WP) twin of the 3mu_z regions above, same config/source/arm as the
  # case4_full figure (measured c2d map, nff_qcd_sv3)
  "full_z": dict(cfg=f"{HERE}/cfg_full_axis_c2d.yaml", src="qcd", arms="sv3", q=QN,
                 reg={"DY3Lz": DY3LZ, "DY3Lzm": DY3LZM, "DY3Lzr": DY3LZR, "DY3Lzrm": DY3LZRM,
                      "DY3Lw10j": DY3LW10J, "DY3Lw10jm": DY3LW10JM}),
  # case 5: the NoSIP3D production (tag nffns): loose miniIso < 0.6, tight < 0.1,
  # no SIP3D on either side. qcd1L / tt1L are reused from plots/newid/qcd1L and
  # plots/jetbin_oldwp/nosip/tt1L (same config, source and model); DY3L has no
  # closnff production at this WP (closnff is PF-iso only now)
  "nosip": dict(cfg="neuralff/config/nff_nosip.yaml", src="qcdns", arms="sv3",
                q="fakeflavor/data/ntuples_nffns/QCD_MuEnriched.parquet",
                reg={"DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffns/DY.parquet"],
                     "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffns/DY.parquet",
                                 "--select", "leptonType <= -2"]}),
  # case 3 again, with sv3p (+ mu_jetPtRelv2) beside sv3; every region re-dumped
  # so flat / sv3 must reproduce the case-3 numbers (tt 1.264 / 1.207)
  "sip_p": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsip", arms="sv3,sv3p", q=QN,
                reg={"qcd1L": ["--ntuples", QN, "--split", "test"],
                     "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff/TTLJ.parquet"],
                     "DY3L": DY3L, "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                     "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                                 "--select", "leptonType <= -2"]}),
  # case 4 (analysis WP) with the mu_pt + jet_pt arms beside sv3. sv3 first: its
  # feature set is the one the (older) cfg copy knows. flat / sv3 must reproduce
  # case 4 (tt 1.109 / 0.995)
  "full_mj": dict(cfg=f"{HERE}/cfg_full_axis_c2d.yaml", src="qcd", arms="sv3,mj6,mj2", q=QN,
                  reg={"qcd1L": ["--ntuples", QN, "--split", "test"],
                       "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff/TTLJ.parquet"],
                       "DY3L": DY3L, "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                       "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                                   "--select", "leptonType <= -2"]}),
  # case 5 again with sv3d (+ signed mu_dxy, model nff_qcdns_sv3d.pt) beside sv3;
  # every region re-dumped so flat / sv3 must reproduce case 5 (tt 1.017 / 0.915)
  "nosip_d": dict(cfg="neuralff/config/nff_nosip.yaml", src="qcdns", arms="sv3,sv3d",
                  q="fakeflavor/data/ntuples_nffns/QCD_MuEnriched.parquet",
                  reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nffns/QCD_MuEnriched.parquet",
                                 "--split", "test"],
                       "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nffns/TTLJ.parquet"],
                       "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffns/DY.parquet"],
                       "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffns/DY.parquet",
                                   "--select", "leptonType <= -2"]}),
  # case 3 (SIP3D label) with the primary-vertex arms, on the nffpv parquet (tag
  # nffpv = nff rows + ev_pv* branches). sv3 first: the dump's base set must be one
  # the cfg copy knows. nff_qcdsippv_sv3.pt is either a copy of nff_qcdsip_sv3.pt
  # (only if the gate shows identical rows, so its splits are valid) or retrained.
  # flat / sv3 must then reproduce case 3 (tt 1.264 / 1.207). The tt1L SV / no-SV
  # slices show whether PV fixes the no-SV b shift (QCD cannot be sliced: --select
  # is incompatible with --split test).
  "sip_pv": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsippv", arms="sv3,sv3pv,sv3pvn,sv3pva",
                 q="fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet",
                 reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet",
                                "--split", "test"],
                      "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet"],
                      "tt1L_noSV": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet",
                                    "--select", "sv_n == 0"],
                      "tt1L_SV": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet",
                                  "--select", "sv_n > 0"],
                      "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/DY.parquet"],
                      "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffpv/DY.parquet",
                                  "--select", "leptonType <= -2"]}),
  # case 3 with the DeepJet arms (a deliberate test of the excluded taggers):
  # sv3 + DJ b / + DJ CvB / + both, same nffpv rows and splits as sip_pv
  "sip_dj": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsippv", arms="sv3,sv3b,sv3cvb,sv3bcvb",
                 q="fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet",
                 reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet",
                                "--split", "test"],
                      "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet"],
                      "tt1L_noSV": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet",
                                    "--select", "sv_n == 0"],
                      "tt1L_SV": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet",
                                  "--select", "sv_n > 0"],
                      "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/DY.parquet"],
                      "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffpv/DY.parquet",
                                  "--select", "leptonType <= -2"]}),
  # case 3 with the IP3D-uncertainty arm: sv3 + log(sigma = IP3D/SIP3D), beside
  # sv3pv (PV score), same nffpv rows and splits as sip_pv
  "sip_sig": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsippv", arms="sv3,sv3pv,sv3sig",
                 q="fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet",
                 reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/QCD_MuEnriched.parquet",
                                "--split", "test"],
                      "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet"],
                      "tt1L_noSV": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet",
                                    "--select", "sv_n == 0"],
                      "tt1L_SV": ["--ntuples", "fakeflavor/data/ntuples_nffpv/TTLJ.parquet",
                                  "--select", "sv_n > 0"],
                      "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffpv/DY.parquet"],
                      "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffpv/DY.parquet",
                                  "--select", "leptonType <= -2"]}),
  # jet_dr_mu arms (2026-10-13): sv3dr = sv3 + jet_dr_mu (the ttbar arm), svdr = sv3
  # with jet_nconst -> jet_dr_mu (the DY arm), beside sv3, at the analysis WP
  # (case 4) and on the SIP3D label (case 3). Every region is dumped with all three
  # arms; figs_idcase picks the bars per region. flat / sv3 must reproduce case 4
  # (tt 1.109 / 0.995) and case 3 (tt 1.264 / 1.207)
  "full_dr": dict(cfg=f"{HERE}/cfg_full_axis_c2d.yaml", src="qcd", arms="sv3,sv3dr,svdr", q=QN,
                  reg={"qcd1L": ["--ntuples", QN, "--split", "test"],
                       "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff/TTLJ.parquet"],
                       "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                       "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                                   "--select", "leptonType <= -2"],
                       "DY3L": DY3L, "DY2e1m": DY2E1M}),
  "sip_dr": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsip", arms="sv3,sv3dr,svdr", q=QN,
                 reg={"qcd1L": ["--ntuples", QN, "--split", "test"],
                      "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff/TTLJ.parquet"],
                      "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                      "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                                  "--select", "leptonType <= -2"],
                      "DY3L": DY3L, "DY2e1m": DY2E1M}),
  # case 3, one DeepJet output at a time on sv1 (2026-10-26): sv1 = (conePt, |eta|,
  # SV mass sum), + CvB / CvL / b. Same regions as sip_dr; flat must reproduce it
  "sip_svdj": dict(cfg=f"{HERE}/cfg_sip_axis_c2d.yaml", src="qcdsip", arms="sv1,sv1cvb,sv1cvl,sv1b", q=QN,
                   reg={"qcd1L": ["--ntuples", QN, "--split", "test"],
                        "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff/TTLJ.parquet"],
                        "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet"],
                        "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffdy/DY.parquet",
                                    "--select", "leptonType <= -2"],
                        "DY3L": DY3L, "DY2e1m": DY2E1M}),
  "r3_nosip": r3job("nff3_nosip.yaml", "nff3ns", "OpenJet_Skip2Mu_LooseNoSIP"),
  "r3_full":  r3job("nff3_wp.yaml",    "nff3wp", "OpenJet_Skip2Mu_MatchWP"),
  "r3_sip":   r3job("nff3_sip.yaml",   "nff3ni", "OpenJet_Skip2Mu_MatchWP_LooseNoIso"),
  "r2_nosip": r3job("nff3_nosip.yaml", "nff2ns", "OpenJet_Skip2Mu_MatchWP_LooseNoSIP", "Run2"),
  "r2_full":  r3job("nff3_wp.yaml",    "nff2wp", "OpenJet_Skip2Mu_MatchWP", "Run2"),
  "r2_sip":   r3job("nff3_sip.yaml",   "nff2ni", "OpenJet_Skip2Mu_MatchWP_LooseNoIso", "Run2"),
  # 2026-11-02: sv3 with conePt -> raw muon pT (sv3pt), beside sv3, both runs. flat / sv3
  # must reproduce r3_* / r2_* exactly
  "pt_r3_nosip": r3job("nff3_nosip.yaml", "nff3ns", "OpenJet_Skip2Mu_LooseNoSIP", arms="sv3,sv3pt"),
  "pt_r3_full":  r3job("nff3_wp.yaml",    "nff3wp", "OpenJet_Skip2Mu_MatchWP", arms="sv3,sv3pt"),
  "pt_r3_sip":   r3job("nff3_sip.yaml",   "nff3ni", "OpenJet_Skip2Mu_MatchWP_LooseNoIso", arms="sv3,sv3pt"),
  "pt_r2_nosip": r3job("nff3_nosip.yaml", "nff2ns", "OpenJet_Skip2Mu_MatchWP_LooseNoSIP", "Run2", arms="sv3,sv3pt"),
  "pt_r2_full":  r3job("nff3_wp.yaml",    "nff2wp", "OpenJet_Skip2Mu_MatchWP", "Run2", arms="sv3,sv3pt"),
  "pt_r2_sip":   r3job("nff3_sip.yaml",   "nff2ni", "OpenJet_Skip2Mu_MatchWP_LooseNoIso", "Run2", arms="sv3,sv3pt"),
  # 2026-11-02: sv3 + sigma(dxy) (sv3sdxy), beside sv3, both runs; flat / sv3 must reproduce r3_* / r2_*
  "sd_r3_nosip": r3job("nff3_nosip.yaml", "nff3ns", "OpenJet_Skip2Mu_LooseNoSIP", arms="sv3,sv3sdxy"),
  "sd_r3_full":  r3job("nff3_wp.yaml",    "nff3wp", "OpenJet_Skip2Mu_MatchWP", arms="sv3,sv3sdxy"),
  "sd_r3_sip":   r3job("nff3_sip.yaml",   "nff3ni", "OpenJet_Skip2Mu_MatchWP_LooseNoIso", arms="sv3,sv3sdxy"),
  "sd_r2_nosip": r3job("nff3_nosip.yaml", "nff2ns", "OpenJet_Skip2Mu_MatchWP_LooseNoSIP", "Run2", arms="sv3,sv3sdxy"),
  "sd_r2_full":  r3job("nff3_wp.yaml",    "nff2wp", "OpenJet_Skip2Mu_MatchWP", "Run2", arms="sv3,sv3sdxy"),
  "sd_r2_sip":   r3job("nff3_sip.yaml",   "nff2ni", "OpenJet_Skip2Mu_MatchWP_LooseNoIso", "Run2", arms="sv3,sv3sdxy"),
  # 2026-11-03: is jet_nconst useful? sv1 (conePt, |eta|, SV mass sum) beside sv3; old DY trees.
  # flat / sv3 must reproduce r3_* / r2_*
  **{f"nc_r{r}_{k}": r3job(f"nff3_{c}.yaml", f"nff{r}{t}", fd, f"Run{r}", arms="sv1,sv3")
     for r in ("3", "2")
     for k, c, t in (("nosip", "nosip", "ns"), ("full", "wp", "wp"), ("sip", "sip", "ni"))
     for fd in [{"3": {"ns": "OpenJet_Skip2Mu_LooseNoSIP"}, "2": {"ns": "OpenJet_Skip2Mu_MatchWP_LooseNoSIP"}}[r].get(t,
                {"wp": "OpenJet_Skip2Mu_MatchWP", "ni": "OpenJet_Skip2Mu_MatchWP_LooseNoIso"}.get(t))]},
  # 2026-11-03: + event activity (sv3h / sv3nj / sv3hnj); DY from the closdyh* trees, whose
  # ev_ht25 / ev_njet25 match fake.cc's pT > 25 definition. flat / sv3 must reproduce r3_* / r2_*
  **{f"ev_r{r}_{k}": r3job(f"nff3_{c}.yaml", f"nff{r}{t}", fd, f"Run{r}", arms="sv3,sv3h,sv3nj,sv3hnj",
                            dytag=f"closdyh{r}{t}")
     for r in ("3", "2")
     for k, c, t in (("nosip", "nosip", "ns"), ("full", "wp", "wp"), ("sip", "sip", "ni"))
     for fd in [{"3": {"ns": "OpenJet_Skip2Mu_LooseNoSIP"}, "2": {"ns": "OpenJet_Skip2Mu_MatchWP_LooseNoSIP"}}[r].get(t,
                {"wp": "OpenJet_Skip2Mu_MatchWP", "ni": "OpenJet_Skip2Mu_MatchWP_LooseNoIso"}.get(t))]},
  # 2026-11-03: + mu_jetPtRelv2 (sv3p), the c handle; old DY trees. flat / sv3 must reproduce r3_* / r2_*
  **{f"pr_r{r}_{k}": r3job(f"nff3_{c}.yaml", f"nff{r}{t}", fd, f"Run{r}", arms="sv3,sv3p")
     for r in ("3", "2")
     for k, c, t in (("nosip", "nosip", "ns"), ("full", "wp", "wp"), ("sip", "sip", "ni"))
     for fd in [{"3": {"ns": "OpenJet_Skip2Mu_LooseNoSIP"}, "2": {"ns": "OpenJet_Skip2Mu_MatchWP_LooseNoSIP"}}[r].get(t,
                {"wp": "OpenJet_Skip2Mu_MatchWP", "ni": "OpenJet_Skip2Mu_MatchWP_LooseNoIso"}.get(t))]},
  # 2026-11-03: case-2 DY-arm scan. Every trained arm in one dump so paired_err__a__b covers all
  # pairs; DY from closdyh*wp (ev_ht25 for sv3h/sv1h). flat / sv3 must reproduce r3_full / r2_full
  **{f"dy_r{r}_full": r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}",
                            arms="sv1,sv3,sv3pt,sv3h,sv3nj,sv3hnj,sv3sdxy,sv3p,sv0,svdr,sv1h,sv1p",
                            dytag=f"closdyh{r}wp")
     for r in ("3", "2")},
  # 2026-11-04: case-2 DY closure with dR(FR mu, each other mu) > 0.4 (--np-min-dr), DY only;
  # DY3Lzr10 (no dR) rides along as the gate: it must equal dy_r*_full exactly
  **{f"dydr_r{r}_full": dict(cfg="neuralff/config/nff3_wp.yaml", src=f"qcd{r}wp",
                             arms="sv1,sv3,sv3pt,sv3h,sv3nj,sv3hnj,sv3sdxy,sv3p,sv0,svdr,sv1h,sv1p",
                             q=f"fakeflavor/data/ntuples_nff{r}wp/QCD_MuEnriched.parquet", label=f"Run{r}",
                             reg={"DY3Lzr10": r3dy("OpenJet_Skip2Mu_MatchWP", f"closdyh{r}wp", f"20{'2' if r == '3' else '1'}"),
                                  "DY3Lzr10dr": r3dy("OpenJet_Skip2Mu_MatchWP", f"closdyh{r}wp",
                                                     f"20{'2' if r == '3' else '1'}") + ["--np-min-dr", "0.4"]})
     for r in ("3", "2")},
  # 2026-11-04: case-2 per-muon DY 1L (FR-measurement selection on DY MC, fake.sh r23dy1l,
  # skimmed into ntuples_nff{3,2}wpdy); QCD / tt / DY 3mu npz are reused from r*/dy_r*
  **{f"dy1l_r{r}_full": dict(cfg="neuralff/config/nff3_wp.yaml", src=f"qcd{r}wp", arms="sv1,sv3",
                             q=f"fakeflavor/data/ntuples_nff{r}wp/QCD_MuEnriched.parquet", label=f"Run{r}",
                             reg={"DY1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]})
     for r in ("3", "2")},
  # 2026-11-04: sv3 + SV pointing angle (sv3pa), case 2, all four regions incl. the per-muon DY 1L
  **{f"pa_r{r}_full": dict(_j, arms="sv3,sv3pa", reg=dict(_j["reg"], DY1L=["--ntuples",
                           f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]))
     for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}")]},
  # 2026-11-07: case 2, flavour by dR<0.4 hardest-jet matching (r23drjet label `flavor_dr`). QCD/tt/DY1L
  # read the existing parquets + that label (*_lab, same rows/order); DY 3mu reads the closdy{r}wpdr
  # trees. Totals must equal r*_full / dy1l_r*_full exactly; only the categories may move
  **{f"drj_r{r}_full": dict(cfg="neuralff/config/nff3_wp.yaml", src=f"qcd{r}wp", arms="sv3",
                            q=f"fakeflavor/data/ntuples_nff{r}wp/QCD_MuEnriched.parquet", label=f"Run{r}",
                            reg={"qcd1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdr/QCD_MuEnriched_lab.parquet",
                                           "--split", "test", "--flavour-col", "flavor_dr"],
                                 "tt1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdr/TTLJ_lab.parquet",
                                          "--flavour-col", "flavor_dr"],
                                 "DY3Lzr10": r3dy("OpenJet_Skip2Mu_MatchWP", f"closdy{r}wpdr",
                                                  "202" if r == "3" else "201") + ["--flavour-col", "flavor_dr"],
                                 "DY1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdrdy/DY_lab.parquet",
                                          "--flavour-col", "flavor_dr"]})
     for r in ("3", "2")},
  # 2026-11-07: sv1cj (conePt, |eta|, N jets pT>30, SV mass, DeepJet CvL) beside sv3. cj1 = QCD / tt / DY 1L
  # (existing parquets); cj3 = DY 3mu from the closdyj{r}wp trees (closnff + ev_njet30)
  **{f"cj1_r{r}_full": dict(_j, arms="sv3,sv1cj",
                            reg={"qcd1L": _j["reg"]["qcd1L"], "tt1L": _j["reg"]["tt1L"],
                                 "DY1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]})
     for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}")]},
  **{f"cj3_r{r}_full": dict(_j, arms="sv3,sv1cj", reg={"DY3Lzr10": _j["reg"]["DY3Lzr10"]})
     for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}", dytag=f"closdyj{r}wp")]},
  # 2026-11-07: sv1n30 (sv1cj without CvL) beside sv3 and sv1cj, all four regions; DY 3mu from closdyj{r}wp
  **{f"n30_r{r}_full": dict(_j, arms="sv3,sv1cj,sv1n30",
                            reg=dict(_j["reg"], DY1L=["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]))
     for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}", dytag=f"closdyj{r}wp")]},
  # 2026-11-07: sv1n25d (conePt, |eta|, N jets pT>25, SV mass, mu_dxysig) beside sv3, all four regions;
  # DY 3mu from closdyj{r}wp (ev_njet25 + mu{i}_dxy / dxyerr, dxysig built in closure_root.slot_cols)
  **{f"d25_r{r}_full": dict(_j, arms="sv3,sv1n25d",
                            reg=dict(_j["reg"], DY1L=["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]))
     for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}", dytag=f"closdyj{r}wp")]},
  # 2026-11-09: sv0c (conePt, |eta|, CvL) and sv1c (+ SV mass) beside sv3, all four regions; DY 3mu from closdyj{r}wp
  **{f"cvl_r{r}_full": dict(_j, arms="sv3,sv0c,sv1c",
                            reg=dict(_j["reg"], DY1L=["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]))
     for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}", dytag=f"closdyj{r}wp")]},
  # 2026-11-16 (paper-logic review): FAIR BINNED BASELINES at case 2. `flat` = the measured map with a
  # category axis (data.COMPOSITE_AXES): cjet = jet-less | with jet; csvm = + SV mass none / <= 1.8 / > 1.8;
  # csv3 = sv3's own two inputs binned (SV mass x N_const <= 16 / > 16). sv3 rides along as the gate: it
  # must reproduce r*_full / dy1l_r*_full exactly
  **{f"bax_{ax}_r{r}_full": dict(_j, cfg=f"{HERE}/cfg_wp_axis_{ax}.yaml", arms="sv3",
                                 reg=dict(_j["reg"], DY1L=["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]))
     for ax in ("cjet", "csvm", "csv3") for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}")]},
  # TRUTH-FLAVOUR binned map: nff3_wp.yaml + `select: flavor == N` (cfg_wp_flav_<nm>.yaml), which filters the
  # source and the target alike, so `flat` is QCD flavour N -> target flavour N. No model (arms ""), per-muon
  # regions only. The direct test of "same flavour, conePt, |eta| => same fake factor"
  **{f"tf_{nm}_r{r}_full": dict(cfg=f"{HERE}/cfg_wp_flav_{nm}.yaml", src=f"qcd{r}wp", arms="",
                                q=f"fakeflavor/data/ntuples_nff{r}wp/QCD_MuEnriched.parquet", label=f"Run{r}",
                                reg={"tt1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wp/TTLJ.parquet"],
                                     "DY1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]})
     for nm in ("b", "c", "uds", "g", "pu", "jl") for r in ("3", "2")},
  # (the truth-flavour map WITH a topology axis is review_topo.py, not a job here: transfer.measured_maps
  # refuses a map with empty cells, and a b-only map has an empty jet-less block)
  # FLAVOUR-PURE networks (config/nff3_wp_{b,c}.yaml, models nff_qcd{r}wp{b,c}_sv3.pt, train_split.sh
  # qcd{r}wp{b,c}:sv3): sv3 trained on ONE truth flavour, applied to that flavour only. flat here is the
  # truth-flavour map again and must equal tf_{b,c}_*; qcd1L is the model's own held-out quarter
  **{f"fp_{f}_r{r}_full": dict(cfg=f"neuralff/config/nff3_wp_{f}.yaml", src=f"qcd{r}wp{f}", arms="sv3",
                               q=f"fakeflavor/data/ntuples_nff{r}wp/QCD_MuEnriched.parquet", label=f"Run{r}",
                               reg={"qcd1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wp/QCD_MuEnriched.parquet",
                                              "--split", "test"],
                                    "tt1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wp/TTLJ.parquet"],
                                    "DY1L": ["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]})
     for f in ("b", "c") for r in ("3", "2")},
  # SEED study (2026-11-16): sv3 retrained with train.seed 43..46 (cfg_wp_seed<N>.yaml; the seed sets the split AND
  # the initialisation), models nff_qcd{r}wps<N>_sv3.pt. Same four regions as the reference; `flat` must equal
  # r*_full exactly, the spread of sv3 across seeds is the training uncertainty
  **{f"sd{n}_r{r}_full": dict(_j, cfg=f"{HERE}/cfg_wp_seed{n}.yaml", src=f"qcd{r}wps{n}", arms="sv3",
                              reg=dict(_j["reg"], DY1L=["--ntuples", f"fakeflavor/data/ntuples_nff{r}wpdy/DY.parquet"]))
     for n in (43, 44, 45, 46) for r in ("3", "2")
     for _j in [r3job("nff3_wp.yaml", f"nff{r}wp", "OpenJet_Skip2Mu_MatchWP", f"Run{r}")]},
  # 2026-11-16: 2024 (NanoAODv15, the v15 fake analyzer), case 2. QCD 1L (test split) / tt 1L / DY 1L; no DY 3mu
  # (closnff is not ported to v15). Binned map and network (nff_qcd24wp_sv3) both measured on 2024 QCD.
  # Parquets: v15 RNTuple -> TTree (v15_to_ttree.py) -> fakeflavor.skim (samples_nff24wpks{,_tt,dy}.yaml), the
  # 2026-11-26 production (MakeTree_MatchWP_KS): row for row the 2026-11-16 nff24wp parquets plus 17 columns.
  "r24_full": dict(cfg="neuralff/config/nff3_wp.yaml", src="qcd24wp", arms="sv3",
                   q="fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", label="2024",
                   reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", "--split", "test"],
                        "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/TTLJ.parquet"],
                        "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpksdy/DY.parquet"]}),
  # 2026-11-18: the same 2024 regions with the PAPER's inputs (arXiv:2511.06972 §4: pT, MET, eta, N_jets, m_T =
  # feature set paper5 = conePt, |eta|, MET, M_T, N_jet(40) + era), model nff_qcd24wp_paper5 (--reg-lambda 0),
  # beside sv3 so one npz carries binned / sv3 / paper5. Own dir: r24_full is left untouched.
  "r24_paper5": dict(cfg="neuralff/config/nff3_wp.yaml", src="qcd24wp", arms="sv3,paper5",
                     q="fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", label="2024",
                     reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", "--split", "test"],
                          "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/TTLJ.parquet"],
                          "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpksdy/DY.parquet"]}),
  # 2026-11-23: jet_nconst on/off in 2024 -- sv1 (conePt, |eta|, SV mass) beside sv3, model nff_qcd24wp_sv1
  # (--reg-lambda 0). The 2024 twin of the Run 3 nc_r3_full job; own dir, r24_full untouched.
  "r24_sv1": dict(cfg="neuralff/config/nff3_wp.yaml", src="qcd24wp", arms="sv3,sv1",
                  q="fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", label="2024",
                  reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", "--split", "test"],
                       "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/TTLJ.parquet"],
                       "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpksdy/DY.parquet"]}),
  # 2026-12-01: sv1n = sv1 + Muon_jetNDauCharged (model nff_qcd24wp_sv1n, --reg-lambda 0) beside sv3 and sv1
  "r24_sv1n": dict(cfg="neuralff/config/nff3_wp.yaml", src="qcd24wp", arms="sv3,sv1,sv1n",
                  q="fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", label="2024",
                  reg={"qcd1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/QCD_MuEnriched.parquet", "--split", "test"],
                       "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpks/TTLJ.parquet"],
                       "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nff24wpksdy/DY.parquet"]}),
  # gate: the case-2 DY3Lzr10 on the EXISTING closdywp trees (OpenJet,MatchWP of
  # 2026-09-14), flat only -- Observed and flat must equal r3_full's DY3Lzr10
  "r3_full_gate": dict(cfg="neuralff/config/nff3_wp.yaml", src="qcd3wp", arms="",
                       q="fakeflavor/data/ntuples_nff3wp/QCD_MuEnriched.parquet", label="Run3",
                       reg={"DY3Lzr10": ["--trilepton", "--channel", "3mu_zraw", "--truth-fake", "--z-window", "10",
                                         "--closnff", f"{CLOS}/OpenJet_MatchWP", "--closnff-tag", "closdywp",
                                         "--closnff-glob", "202*_closdywp/DYJets*.root",
                                         "--closnff-exclude", "_MG,_MiNNLO"]}),
  "pfiso": dict(cfg="neuralff/config/nff_pfiso.yaml", src="qcdpf", arms="sv0,sv3", q=QJ,
                reg={"qcd1L": ["--ntuples", QJ, "--split", "test"],
                     "tt1L": ["--ntuples", "fakeflavor/data/ntuples_nffj/TTLJ.parquet"],
                     "DY1L": ["--ntuples", "fakeflavor/data/ntuples_nffj/DY.parquet"],
                     "DY1Lhad": ["--ntuples", "fakeflavor/data/ntuples_nffj/DY.parquet",
                                 "--select", "leptonType <= -2"]}),
}
# 2026-11-29: the three 2024 jobs on the other 2024 parquets, with the models retrained on their QCD (train_split.sh).
# job prefix -> (model source, QCD parquet tag, tt/DY parquet tag)
#   e8  veto electron |SIP3D| < 8 (AN-25-154 Table 10; production ElSIP8)
#   mr  + MET < 25, M_T < 25 on every sample;  mra  the cut on QCD only (the map and the training), tt and DY uncut
#   pm  the MVA-based ID production (2026-12-08, MakeTree_PromptMVA): loose = Medium, |dZ|<0.1, TkRelIso<0.4, |dxy|<0.05,
#       SIP3D<8, miniIso<0.4; tight = + promptMVA > 0.85
for _t, (_src, _q, _app) in {"e8": ("qcd24e8", "nff24e8", "nff24e8"),
                             "mr": ("qcd24mr", "nff24mr", "nff24mr"), "mra": ("qcd24mr", "nff24mr", "nff24wpks"),
                             "e8mr": ("qcd24e8mr", "nff24e8mr", "nff24e8mr"), "e8mra": ("qcd24e8mr", "nff24e8mr", "nff24e8"),
                             "pm": ("qcd24pm", "nff24pm", "nff24pm")}.items():
    for _k in ("r24_full", "r24_paper5", "r24_sv1"):
        _j = JOBS[_k]
        JOBS[_k.replace("r24_", f"r24{_t}_")] = dict(
            _j, src=_src, q=_j["q"].replace("nff24wpks", _q),
            reg={r: [x.replace("nff24wpks", _q if r == "qcd1L" else _app) for x in a] for r, a in _j["reg"].items()})
for case in (sys.argv[1:] or list(JOBS)):
    j = JOBS[case]
    for r, extra in j["reg"].items():
        lab = j.get("label", "Run2")
        npz = f"{RAW}/{case}/{r}/{lab}.npz"
        if os.path.exists(npz): print("[skip]", npz, flush=True); continue
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        a = ["--dump", "--by-flavour", "--config", j["cfg"], "--source-ntuples", j["q"],
             "--source", j["src"], "--arms", j["arms"], "--npz", npz, "--label", lab, *extra]
        print("$ closure_root " + " ".join(a), flush=True)
        sys.argv = ["closure_root"] + a; t = time.time(); C.main(); print(f"   [{time.time()-t:.0f}s]", flush=True)
print("IDCASE DUMPS DONE", flush=True)
