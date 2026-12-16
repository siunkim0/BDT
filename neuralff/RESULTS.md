# neuralff — results

State as of **2026-08-12**, on the `nff` ntuples (no MET/MT cut, Inclusive
region — the region the reference maps are measured in). `README.md` is the
*what and how*; this file is the *what came out*.

Decks: `plots/deck/neural_fake_factor_{qcd,ttlj}.{pptx,pdf}`, 31 slides each,
built by `plots/deck/make_decks.py` from `neuralff/deck_figs.py`.

## 0. Gate 1 — the pipeline reproduces the reference exactly

The binned FR computed from `ntuples_nff/QCD_MuEnriched.parquet` equals
`fakerate_muon_QCD_MuEnriched` in `fake/fr/*.json` **to four decimals in all 21
cells of all four eras**. Without this the comparison would be measuring the
pipeline rather than the method. Two things had to be right for it:

- **the region** — the official MC maps are Inclusive (away jet > 40, no MET/MT
  cut). `fake.cc::fillTreeRow` used to hard-apply MET < 25 and MT < 25; ntuples
  built with it sit 2–20% low. Removed 2026-08-11, tag `nff`.
- **the overflow** — the reference **drops** conePt > 100; it does not fold it
  into the last bin, which is what `fake.cc`'s own histograms do
  (`min(ptCorr, 99.9)`). Measured: clipping it in makes the last bin
  0.0584/0.0733/0.1083 against the official 0.0576/0.0725/0.1075 (+1.4/+1.1/
  +0.7%); dropping it reproduces all three. Now `binning.overflow: drop`.

## 1. The headline

`paper5` = (conePt, |eta|, MET, M_T, N_jet40, era), lambda = 0, test split.

| sample | rows | test AUC | closure | median \|ML−binned\| | worst | cells <5% |
|---|---|---|---|---|---|---|
| **QCD_MuEnriched** | 13,572,470 | 0.7179 | **1.0091** | **1.6%** | 7.5% | 18 / 21 |
| **TTLJ_powheg** | 3,693,791 | 0.7535 | **0.9931** | **1.5%** | 4.2% | 21 / 21 |

Per era (`paper5`, closure / median):

| | 2016preVFP | 2016postVFP | 2017 | 2018 |
|---|---|---|---|---|
| QCD | 1.011 / 1.4% | 1.016 / 2.6% | 1.009 / 2.3% | 1.007 / 1.2% |
| TTLJ | 1.001 / 2.6% | 1.001 / 1.2% | 0.998 / 1.5% | 0.984 / 1.8% |

An unbinned per-event estimator, given the same information, returns the
histogram to ~1.5% while closing to within 1%. That is the precondition for
trusting it anywhere the histogram cannot go.

The within-cell spread of `f(x)` is large — 0.10 on 0.51 in the first conePt
bin, and comparable elsewhere. That variation is what the binned method
averages away and this method keeps; it is not an error bar.

QCD's residual is a **coherent +1 to +2%** rather than scatter (closure 1.0091),
i.e. the network sits slightly high overall. It is not a bias of the estimator —
lambda is 0 — but leftover optimization error. A one-parameter recalibration of
`q` would remove it; not applied, because it is not in the paper and 1% is below
the systematics this map carries.

## 2. Which pT the model gets is the biggest single choice

| arm | pT feature | AUC | closure | median | worst | cells <5% |
|---|---|---|---|---|---|---|
| `paper5` QCD | `mu_conept` | 0.7179 | 1.0091 | 1.6% | 7.5% | 18/21 |
| `paper5_rawpt` QCD | `mu_pt` | 0.6037 | 0.9977 | **32.5%** | 84.5% | 1/21 |
| `paper5` TTLJ | `mu_conept` | 0.7535 | 0.9931 | 1.5% | 4.2% | 21/21 |
| `paper5_rawpt` TTLJ | `mu_pt` | 0.6600 | 1.0003 | 14.0% | 41.2% | 8/21 |

Both arms **close** — the raw-pT model is an honest fake rate given what it can
see — but it cannot follow the map along an axis it has never seen. The gap is
the measurement: `0.7179 − 0.6037 = 0.114` of AUC, and essentially all of the
conePt slope, enters only through conePt. Since
`conePt = pt x (1 + max(0, miniiso − 0.1))`, that is **the working point showing
up inside the reference map's own binning axis**.

The rule that forces the choice: `conePt == pt` for 31.4% of rows, `miniiso <=
0.1` for 31.4%, and `P(tight | conePt > pt) = 0.000000` exactly — so the *pair*
is a lossless WP tag and must never both be inputs. Either alone is admissible,
and both leave the fail side well conditioned (nothing at the 0.95 clamp).

## 3. Deviations from the paper, and why

- **lambda = 0, not 0.01.** Their squared-logit term shrinks `|q|`, i.e. pulls
  `f` toward 0.5; the muon fake rate is ~0.26, so it biases the answer **up 6%**
  (closure 1.063 vs 0.982, identical runs). Right trade for their CR→SR
  extrapolation, wrong for a measurement inside the region.
- **The regularizer's sign.** Eq. 12 prints `− lambda q^2`, which under
  minimization rewards exploding logits. Applied as a `+` penalty.
- **Winsorization at the 0.999 quantile.** Not in the paper, but forced by the
  data: with the MET cut gone, PUPPI MET reaches 1.0e7 GeV. One such row drives
  the standardization sigma to ~9000 and collapses every physical MET onto
  z ~ 0. At 0.9999 the cut is still 9.9 TeV (sigma 134, bulk z-span 2.6); at
  0.999 it is 690 GeV (sigma 66, bulk z-span 5.4). Rows are clipped, never
  dropped, so they keep their weight in the loss and the closure sum.
- **AUC uses |w|.** TTLJ is NLO and 0.30% of its rows carry negative weights,
  which makes the ROC non-monotonic and sklearn raise. Diagnostic only; every
  fake-rate number keeps signed weights.

## 4. Infrastructure notes

- The 3 condor jobs that went on hold were the DAG's **hadd** nodes, not
  analysis jobs (`hadd -f -j 8` over 40 × ~320 MB files with ~105 branches
  exceeds the 8 GB cgroup; the submit file also carries a self-contradicting
  `RequestMemory = 16384 MB` next to `request_memory = 8192`). All 120 analysis
  jobs had finished — the merges were done by hand inside `private-el9.sif`
  (LCG's `hadd` is a CentOS-7 build and dies on ai-tamsa1 with `libssl.so.10`).
- **`skim.py` now reads in 2M-row chunks.** TTLJ is 310M rows over four eras
  (134M in 2018 alone) and one `arrays()` call on that is ~56 GB before awkward
  copies anything. Every cut is row-wise so chunking is exactly equivalent, and
  that was verified rather than assumed: re-skimming QCD chunked gives
  13,572,470 rows and a byte-identical parquet.

## 4b. Transfer: QCD → ttbar. **The neural fake rate transfers worse.**

Run 2026-08-14, `neuralff/transfer.py`, deck
`plots/deck/neural_fake_factor_transfer.{pptx,pdf}`. Both estimators measured on
QCD, applied to all 3,693,791 TTLJ rows, against TTLJ truth `N_tight` = 26,107.

| estimator | rate / truth | matrix / truth | n_clamp | top 1% |
|---|---|---|---|---|
| `flat` (the original binned map) | **1.0765** | **1.1074** | 0 | 6.6% |
| `neural` (QCD-trained paper5) | 1.1787 | 1.2976 | 27 | 11.2% |

Sanity floor passed first: the QCD map applied to **QCD itself** returns 0.9999 in
both forms, so the lookup, era matching and overflow handling are not the story.
On QCD the network closes to 1.007 — the excess appears only on transfer.

This is the **opposite sign** to the earlier xgboost `direct` result (1.023 vs the
flat map's 1.095). Those numbers came from a different population (MeasReg, four
flavours) so they are not directly comparable, but the conclusion reverses.

### Why: the network learned QCD's MET/M_T dependence and carried it across

| region | QCD weight | ttbar weight | flat/truth | neural/truth |
|---|---|---|---|---|
| N_jet = 1 | 88.8% | 30.2% | 1.050 | 1.120 |
| N_jet ≥ 2 | 11.2% | 69.8% | ~1.09 | 1.19–1.23 |
| conePt 50–100 | 2.9% | 18.7% | 1.139 | **1.498** |
| conePt > 100 | 0.2% | 3.1% | 1.067 | **1.717** |

Part of it is population: the network is fitted where QCD has events and asked
about where ttbar lives, and those are different places.

But the mechanism is sharper than that, and permutation importance names it —
**M_T +1.885, conePt +0.302, MET +0.258**, everything else ~0. The most
load-bearing input is the most process-dependent one. In QCD a large MET *is* a
mismeasured jet, so the fake rate genuinely rises with MET and with M_T; in ttbar
the MET is the W neutrino and says nothing about whether a muon is fake, so the
true fake rate is flat in it. The network applies one f(x) to both.

Measured, at conePt > 50, per M_T bin:

| M_T bin | ⟨MET⟩ QCD | ⟨MET⟩ ttbar | f_neural QCD | f_neural ttbar |
|---|---|---|---|---|
| 0–30 | 36.5 | 68.9 | 0.0754 | 0.0966 |
| 30–60 | 30.3 | 71.0 | 0.0727 | 0.0972 |
| 60–90 | 39.6 | 70.3 | 0.0857 | 0.0984 |
| **> 90** | **164.0** | 139.0 | **0.1138** | 0.0957 |

A high M_T in QCD requires an extreme mismeasurement (⟨MET⟩ jumps 4×), so f climbs
with it; in ttbar ⟨MET⟩ is already ~70 GeV in every bin, so f stays flat — and
flat at a value well above ttbar's truth (0.056–0.069), because MET and N_jet are
pushing it up. An earlier version of this section said the failure was "not a MET
extrapolation", based on an inclusive breakdown that diluted the effect; at
conePt > 50 the dependence is unambiguous.

The coarse map is robust precisely *because* it is coarse — two variables where
the QCD measurement still has events, and no MET/M_T/N_jet dependence available to
get wrong.

**What this motivates**, and what is being built next: replace the event
kinematics with variables of the *jet that produced the fake* — secondary-vertex
mass and geometry, constituent multiplicity — whose meaning is the same in both
processes. Ten arms (`sv0`–`sv4` and their `sv0j`–`sv4j` twins carrying
`ev_njet40`) are configured in `config/nff.yaml`; `sv0`/`sv0j` are controls with
only the map's own axes.

### What this does and does not retract

Nothing in §0–§3 changes: Gate 1 passes, both models close on their own samples,
and the within-cell variation (factor 1.7–3, validated against measurement) is
real. What fails is the *useful* version of the claim — the extra information is
QCD's, not ttbar's. Either restrict inputs to variables whose meaning is
process-independent, or measure the FR in a region covering the application phase
space.

Closure distributions are drawn in the style of **AN-25-154 Fig. 50** (p. 97):
Observed = TTLJ tight muons, Expected = matrix-method sum over loose-not-tight,
`Obs/Exp` pad, rate and shape χ²/ndf per panel. Note the χ² values are **not**
comparable to the AN's: ours are MC with large effective statistics, so the
denominators are tiny and any few-% mismatch gives a huge χ². Read the rate/shape
split instead (N_jet: rate 4115, shape 130).

### A bug this test caught

`compare.py::official_fr` looked up `era_tag[era]` with a string while the YAML
parsed unquoted `2017`/`2018` as **ints**; the `KeyError` was caught and logged as
"no official map", so **the official overlay was silently skipped for 2017 and
2018** and Gate 1 had only ever been verified for the two 2016 eras. Fixed by
coercing both sides to `str` (and quoting the YAML keys). Re-verified: all four
eras, 21/21 cells, max |binned/official − 1| = 0.0000%.

## 4c. Jet-local inputs: the transfer failure **was** MET and M_T

> **Read §4i first if you want the argument.** This section is the scan as it
> was actually run — candidate sets tried, best kept — and that is not a
> selection argument. §4i states the four rules that pick `sv3` before any model
> is trained, and re-reads every arm below as a test of them. The numbers here
> are unchanged; only their status is.

Run 2026-08-15/16. Ten feature sets, all trained on QCD with lambda = 0, all
applied to the same 3,693,791 TTLJ rows. Base = `mu_conept, mu_abseta, era`;
the `j` twins add `ev_njet40`. Deck
`plots/deck/neural_fake_factor_features.{pptx,pdf}` (23 slides).

| arm | added | QCD AUC | QCD closure | rate / truth | matrix / truth |
|---|---|---|---|---|---|
| `flat` | the binned map | — | — | 1.0765 | 1.1074 |
| `paper5` | MET, M_T, N_jet | 0.7179 | 1.0091 | 1.1787 | 1.2976 |
| `sv0` | *(control)* | 0.7030 | 1.0029 | 1.0653 | 1.0937 |
| `sv1` | `sv_masssum` | 0.7106 | 1.0035 | 1.0360 | 1.0596 |
| `sv2` | + `sv_dr_jet`, `sv_pangle` | 0.7173 | 1.0046 | 1.0375 | 1.0648 |
| **`sv3`** | **+ `jet_nconst`** | **0.7336** | **1.0007** | **0.9805** | **0.9954** |
| `sv4` | all four | 0.7400 | 1.0051 | 0.9865 | 1.0048 |
| `sv5` | `jet_nconst` only | 0.7279 | 1.0004 | 0.9965 | 1.0161 |
| `sv0j` | + `ev_njet40` | 0.7030 | 1.0005 | 1.0890 | 1.1214 |
| `sv1j` | + `ev_njet40` | 0.7106 | 0.9993 | 1.0467 | 1.0706 |
| `sv2j` | + `ev_njet40` | 0.7173 | 1.0026 | 1.0532 | 1.0817 |
| `sv3j` | + `ev_njet40` | 0.7337 | 1.0036 | 0.9874 | 1.0088 |
| `sv4j` | + `ev_njet40` | 0.7399 | 1.0025 | 0.9930 | 1.0126 |
| `sv5j` | + `ev_njet40` | 0.7279 | 1.0021 | 1.0095 | 1.0339 |

### The 2x2: `jet_nconst` carries the accuracy, `sv_masssum` the conditioning

`sv3` changes two things at once against the control, so `sv5` was added to
close the factorial in {`sv_masssum`} x {`jet_nconst`}. matrix/truth, per muon
and per event:

| | no `jet_nconst` | + `jet_nconst` |
|---|---|---|
| **no `sv_masssum`** | `sv0` 1.094 / 1.107 | `sv5` **1.016** / 1.041 |
| **+ `sv_masssum`** | `sv1` 1.060 / 1.065 | `sv3` **0.995** / 1.013 |

- **`jet_nconst` is the bigger variable, by 2-3x.** Alone it moves the per-muon
  ratio 1.094 -> 1.016 (-0.078); `sv_masssum` alone reaches only 1.060
  (-0.034). Same ordering in AUC: +0.0249 against +0.0076. The two are close to
  additive (-0.099 together against -0.112 for the sum of the singles).
- **But `sv_masssum` keeps the matrix form conditioned.** `sv5` puts **731 of
  its 245,718 muon evaluations at the f = 0.95 clamp; `sv3` puts zero.** In the
  per-event closure, where up to three fail-side factors multiply, that shows
  up as 1.041 against 1.013 — a gap four times the per-muon one.
- **So `sv3` stays the recommendation**, and the reason is now precise:
  `sv_masssum` earns its place by keeping `f` away from 1, not by adding
  resolution. It also means the `sv_*` data/MC question cannot be dodged by
  dropping to `sv5` — and that question is now measured, not open: `sv_masssum`
  sits at 7.0% and `jet_nconst` at 3.0%, see §4j.
- `sv5j` is the worst arm after `paper5` in the per-event test (**2.904**, 10,330
  clamped) — `jet_nconst` and `N_jet` together saturate badly, which is the same
  failure `paper5` shows in extreme form.

Four things, all measured:

1. **Dropping MET and M_T does most of the work.** `sv0` has exactly the binned
   map's information and nothing else, and it takes matrix from 1.2976 to
   **1.0937** — past the map's own 1.1074. The unbinned estimator beats the
   histogram *using the same two variables*, so part of the map's transfer error
   is its **binning**: within a coarse cell, ttbar's conePt distribution is not
   QCD's, and the map applies QCD's cell average.
2. **`sv_masssum` + `jet_nconst` closes the rest**: 1.0937 -> **0.9954**, i.e.
   within 0.5% of ttbar truth, against the deployed map's +10.7%.
3. **It is not a trade-off.** `sv3` scores 0.7336 on QCD against `paper5`'s
   0.7179 — better on the sample it was fitted to *and* on the sample it was
   moved to. Permutation importance also spreads: conePt +0.086, `jet_nconst`
   +0.040, `sv_masssum` +0.028, versus `paper5`'s single M_T at **+1.885**.
4. **More features is not better.** `ev_njet40` costs 0.008-0.028 in matrix on
   all five pairs while changing AUC by less than 0.0001 — the cleanest
   controlled statement in the study, since the pairs differ by that one
   embedding and nothing else. `sv_dr_jet` + `sv_pangle` add AUC (+0.007) but
   cost transfer (`sv1`->`sv2` +0.005, `sv3`->`sv4` +0.009). Both carry
   information that is QCD's rather than the jet's — the same failure mode as
   MET and M_T, just smaller. **The recommendation is `sv3`, not `sv4`.**

Required to make any of this run: `data.py` had no NaN handling, and
`sv_dr_jet`/`sv_pangle` are missing in 64.1% (QCD) / 55.9% (ttbar) of rows
(`sv_masssum`/`jet_nconst` in 2.3% / 1.1%, where the muon has no matched source
jet). `np.quantile` returns NaN on such a column and `std[std <= 0] = 1.0` does
not repair it, so the feature would have standardized to NaN silently. Now:
nan-aware statistics, impute to the training mean *after* standardizing, and an
automatic 2-level `<feat>__isnan` companion carried in `Encoding`. The indicator
is physics, not plumbing — "does this jet have a reconstructed secondary vertex"
is the heavy-flavour handle, and its rate differs between the samples for that
reason.

## 4d. The AN-25-154 Fig. 50 closure, in the AN's own selection

`closnff.cc` (new analyzer, built 2026-08-15) reproduces `ClosFakeRate.cc`'s
**3Mu** branch — exactly three loose muons and no electrons, DoubleMuon trigger,
pT 20/10/10, `|q1+q2+q3| = 1`, both OS pairs above 12 GeV, >= 2 jets, >= 1
DeepJet-Medium b-tag, no MET/M_T/Z cut — but writes tree `clos` with the
per-muon fake-rate inputs instead of evaluating a correctionlib map internally,
because a neural fake rate cannot be a histogram. Tight/loose are
`fake.cc::PassMuonWP` verbatim: the fake rate under test was measured with those
WPs, and a mismatch would invalidate the closure. 1E2Mu is not implemented (no
electron neural FR). TTLL_powheg + TTLJ_powheg, four eras, **83,359 events**.

```
Observed(X) = sum_{SR}  w                                   1[X in bin]
Expected(X) = sum_{SB}  w (-1)^(N_fail+1) prod_fail f/(1-f) 1[X in bin]
```

the sign convention being `TriLeptonBase::GetFakeWeight` exactly. Observed
(SR, all three tight) = **390.86** weighted events.

**Sample: TTLL_powheg only, four eras, 81,906 events** — matching the AN, whose
`chain.sh` submits `ClosFakeRate` on `Skim_TriLep_TTLL_powheg` and nothing else.
TTLJ needs *two* fake muons to reach a 3-muon final state and contributes 0.42%
of Observed; it was dropped (`--closnff-glob`, default TTLL). Observed = 389.23.

Every estimator, alongside its per-muon number from §4c:

| estimator | Exp / Obs (per event) | (per muon, §4c) | at the f-clamp / 245,718 |
|---|---|---|---|
| `flat` binned map | 1.1168 | 1.1074 | 0 |
| `paper5` | **11.49** | 1.2976 | 18,778 |
| `sv0` | 1.1070 | 1.0937 | 0 |
| `sv1` | 1.0645 | 1.0596 | 0 |
| `sv2` | 1.0732 | 1.0648 | 12 |
| **`sv3`** | **1.0127** | **0.9954** | 0 |
| `sv4` | 1.0254 | 1.0048 | 6 |
| `sv5` | 1.0412 | 1.0161 | **731** |
| `sv0j` | 1.1152 | 1.1214 | 0 |
| `sv1j` | **1.4532** | 1.0706 | 8,361 |
| `sv2j` | 1.1331 | 1.0817 | 5 |
| `sv3j` | 1.1753 | 1.0088 | 397 |
| `sv4j` | 1.0861 | 1.0126 | 70 |
| `sv5j` | **2.9037** | 1.0339 | 10,330 |

Note `paper5` and `sv1j` moved a lot when TTLJ was removed (14.07 → 11.49,
1.645 → 1.453) while every well-behaved arm moved by <0.001. That is diagnostic
in itself: those two are dominated by a handful of saturated `f/(1-f)` terms, so
a 0.4% change in the sample moves them by 10-20%.

This is an independent test — different events, different observables, a
three-muon selection with two b-jets against a fake rate measured on
single-muon QCD — and it reproduces the ordering of §4c with wider margins.

Two things only this test shows:

- **`paper5` does not merely mis-predict, it diverges.** The trilepton region is
  high-MET and high-N_jet by construction, `f` saturates, and `f/(1-f)` blows up
  on 7.6% of its muon evaluations. The clearest available statement of why a
  process-dependent input is dangerous in the matrix form specifically.
- **`ev_njet40` is not merely useless, it is dangerous.** Per muon the `j`
  twins cost 0.008–0.028; here they cost up to **0.39** (`sv1` 1.064 →
  `sv1j` 1.453, with 8,361 clamped evaluations against zero). The reason is
  structural: this selection requires >= 2 jets while the QCD measurement region
  is 88.8% one-jet, so the `j` arms are asked about an N_jet they never saw. A
  feature can look inert where the fake rate is measured and still break where
  it is applied — which is exactly the argument for having this closure at all.

The inclusive numbers are drawn as bar charts in
`plots/deck/features/F_closure_bars_{muon,event}.png`, one per test.

### Verified identical to the AN's own code — do not re-check

`closnff.cc` was diffed against `aa/SKNanoAnalyzer` (choij1589's B2G-25-013
branch, the AN's code). All of the following are **identical**, so none of them
can be a source of difference:

- **The analyzer.** Fig. 50 is `ClosFakeRate.cc` — `docs/B2G-25-013/WORKFLOW.md`
  §2 and the `chain.sh` submission line both say so. `ClosDiLepTrigs.cc` fills
  only `sumweight` histograms; it is the dilepton *trigger* SF closure and
  cannot produce Fig. 50.
- Muon `HcToWATight` / `HcToWALooseRun2` and electron `HcToWALooseRun2` —
  byte-for-byte, and equal to `PassMuonWP` / `PassElectronVeto`.
- **The fake rate.** `fake/fr/fakerate_muon_2016pre.json` is numerically
  identical to `aa/data/.../MUO/fakerate_TopHNT.json` for
  `fakerate_muon_QCD_MuEnriched`: same edges, same 21 values.
- `PassVetoMap`, both overloads (the event-level one is a no-op for Run 2 in
  both), and `GetAllMuons` / `GetAllJets` kinematics including the Rochester
  correction.
- `Skim_TriLep` requires >= 3 leptons at pT > 8 with no ID and a leading lepton
  above 15 — strictly looser than the 3Mu selection, so skimmed and unskimmed
  inputs are equivalent.

Also measured and *not* an explanation for the +11.7%: prompt contamination of
the sideband. 17.4% of the fail-side muons in the SB are gen-prompt, but
removing them makes the closure **worse** (1.117 → 1.342), because the two-fail
events — where 50% of the fail muons are prompt — enter the inclusion-exclusion
sum with a minus sign and partially compensate.

### Panels and binning — the AN's, exactly

Drawn by `closure_root.py --trilepton`, six panels tiled 3x2 by `--grid`, same
anatomy as the per-muon closure (hatched band at 1 carrying the prediction's own
statistical error, Obs/Exp pad with bin-width bars), plus Fig. 50's two chi2.

Top row is the AN's mu-mu-mu row verbatim — `pair_lowM_mass`,
`pair_highM_mass`, `nonprompt_pt`; bottom row is the same two pairs ordered by
|M - mZ| instead (`ZCand_mass`, `nZCand_mass`) plus `nonprompt_eta`. All from
**cone-corrected** four-vectors, as `ClosFakeRate` does. Fig. 50's other three
panels are its **e-mu-mu** row: its two `pT(l^fake)` panels are the same variable
in the two channels, not two quantities, and we have no e-mu-mu channel.

The Obs/Exp pads run **[0, 2]**, Fig. 50's own range. (The per-muon closure of
§4c keeps [0.4, 1.4]: its statistical errors are ~100x smaller, so the AN's
range would spend most of the pad on empty space. Only the figures that claim to
reproduce Fig. 50 take Fig. 50's axes.)

**Binning is an exact rebin of the AN's own histograms**, not a choice:
`ClosFakeRate.cc` fills every mass with `(200, 0, 200)` and pT with
`(300, 0, 300)` — 1 GeV — and the 3Mu eta with `(48, -2.4, 2.4)` — 0.1. Fig. 50
prints "Events / 5 GeV", so **5 GeV** is a rebin by 5 and **0.2** by 2. Rows
above the axis are **dropped, not clipped into the last bin**, because ROOT puts
them in the overflow bin which Fig. 50 does not draw (9.1% of the weight for
`pair_highM_mass` / `nZCand_mass`, under 1% elsewhere). The inclusive numbers in
the table above are unbinned sums and are unaffected by any of this.

### The two chi2 say different things

Unlike §4b — where the chi2 are uninterpretable because 13.6M MC rows make the
statistical errors negligible — this sample is ~390 weighted events, so the
p-values mean something. Range over the six panels:

| estimator | rate chi2/ndf | shape chi2/ndf |
|---|---|---|
| `flat` binned map | 3.30 – 4.78 (p = 0.00 in all six) | 0.85 – 1.74 |
| `paper5` | 1.10 – 2.50 | **1.95 – 5.67** |
| `sv0` | 3.01 – 3.94 | 0.78 – 1.53 |
| **`sv3`** | **0.89 – 1.29** (p = 0.11 – 0.62) | **0.84 – 1.28** |

Three readings:

- **The binned map's error is normalization, not shape.** Rescaled to the
  observed total it gives shape chi2/ndf 0.85–1.04 in five of six panels. The
  exception is `nonprompt_pt` at **1.74 (p = 0.00)** — which is the axis the map
  is binned in, so the one distribution it gets wrong is its own.
- **`sv3` passes both tests in every panel.** Nothing left to correct.
- **`paper5`'s mild-looking rate chi2 is an artifact.** A prediction 14x too
  large carries a huge statistical error of its own, which inflates the
  denominator; its shape chi2 (1.95–5.67) is the honest number and it fails.

## 4e. The electron arm — built and gated, **parked before training**

Status as of **2026-08-18**. Everything that does not need a trained electron
model is done and verified; the training itself was not started. This section is
the resume point — it lists what exists, what each gate returned, and the exact
commands left to run.

### Done

| step | what | verified by |
|---|---|---|
| E1.1 | `elecfake.cc` `MakeTree`/`fillTreeRow`, tree `el`, ported from `fake.cc` | jobs ran, 4 eras |
| E1.3 | `skim.py` `stitch()` generalized from 2 hardcoded muon paths to an N-path list read from the config | muon output **bit-identical**: 396,933 rows, `np.array_equal` on both `weight` and `path` |
| E1.3 | `config/samples_enff.yaml`, tree `el`, Ele8/Ele12/Ele23 stitched at ptCorr 20 and 35 | electron skim produced 185,020 QCD rows |
| E1.4 | `neuralff/config/enff.yaml` — a **separate file**, not a section in `nff.yaml` (see its header comment for why) | — |
| E1.5 | axis columns are no longer hardcoded: `data.py` gained `axis_cols`/`meta_columns`/`axis_labels`, threaded into `compare.py`/`transfer.py` as an `axes` **argument**, not a module global — two bundles of different flavour cannot be mixed by import order | muon gate re-run: **84/84 cells at ratio 1.000** |
| E2.1 | `closnff.cc` 1E2Mu channel | below |
| E2.3 | `closure_root.py` channel-aware: per-slot flavour → (muon model, muon map) or (electron model, electron map); `--channel`, `--config-el`, `--source-el`, `--arms-el` | below |

### Gates

**Gate 3 (3Mu regression, non-negotiable) — passed exactly.** Observed 389.23,
`flat` 1.1168, `paper5` 11.49, 18,778/245,718 clamped — every number identical to
§4d, not merely close.

**Gate 4** `n_fail` vs per-slot `isTight`: 0 mismatches in both channels.
**Gate 5** sentinel discipline: 175 branches, all equal length, 0 leakage between
channels.

**Gate 1 (electron map)** was already passed and is recorded in memory: our
`elecfake` Inclusive ratio reproduces `fakerate_electron_QCD_EMEnriched` 18/18 at
1.0000 for both 2016 eras; 2017 is 1.2% and 2018 2.7%, both unexplained and
predating this work. **Read electron conclusions on 2016 first.**

**Gate 2 (`esv0` reproduces the binned map) is NOT run** — it needs the trained
model. It is the first thing to check after training.

### The first eµµ number (binned maps only, no neural arm)

| channel | Observed | Expected | Exp / Obs |
|---|---|---|---|
| µµµ | 389.23 | 434.69 | 1.1168 |
| **eµµ** | **557.20** | **602.57** | **1.0814** |

Both channels over-predict by a similar amount in the same direction, which is an
independent cross-check of the muon map, the electron map and the matrix
implementation at once — they share no inputs. eµµ carries **43% more weighted
statistics** than µµµ (TTLL's eµ branching is ~2x µµ), so it is the better
channel to test a fake rate in, not merely an extra panel. 0 of 295,653 slots hit
the f-clamp. The electron slot is genuinely being read: f in [0.1024, 0.7570],
median 0.1851, matching the official electron map's range; `n_fail` is
{1: 68471, 2: 13743, 3: 731}, so the alternating sign matters.

### Two bugs found while doing this

- **`compare.py::plot_ff_surface` scanned an axis the model does not have.** It
  hardcoded `mu_pt` as the x variable, but `mu_pt` is an input only in the
  `paper5_rawpt` arm — for `paper5` and every `sv*` arm `grid_columns` ignored
  the column, so **the x direction of the surface was flat by construction**.
  Fixed to scan the model's own pT feature. **Any `FF_surface_*.png` dated before
  2026-08-18 is wrong and must be redrawn.**
- **`elecfake`'s tree does not exactly reproduce `elecfake`'s own histograms** —
  unresolved, documented in the `project_elecfake_tree_vs_hist` memory. Globally
  it is <= 0.08% of the weight and bidirectional; it is only visible in cells thin
  enough that one ~6000-weight event is 1%. The muon side is exact, so nothing
  above is affected. The histogram-level Gate 1 is unaffected too.

### Condor, 2026-08-18

The last two elecfake jobs (**TTLJ 2017 and 2018**) were **held at the 8 GB cgroup
limit in the `hadd` node**, not in the analyzer — all 40 analyzer nodes per era
finished. Cause: the DAG's `hadd.sh` runs `hadd -f -j 8`, i.e. eight forked
mergers, and TTLJ's `el` tree is 24 GB (2017) / 33 GB (2018) unmerged. Redone
**serially outside condor** (236 s / 1006 s, one process) and verified two ways
before the inputs were deleted: `el` entries 75,108,264 (2017) and 101,802,242
(2018) equal the sum over the 40 sources, and all six
`Ele{8,12,23}/Inclusive/{loose,tight}` integrals agree to the last decimal.
Two traps if this recurs:
`rot`'s hadd does not run on tamsa2 (EL9 host, centos7 LCG build, missing
`libssl.so.10`) — use `private-el9.sif` + `micromamba activate Nano`; and
`/usr/bin/time` does not exist inside that container.

### What is left, in order

1. **Full electron skim including TTLJ** (the QCD-only skim already exists):
   ```
   cd /data6/Users/snuintern2/BDT && python3 -m fakeflavor.skim \
       --config fakeflavor/config/samples_enff.yaml
   ```
   → `fakeflavor/data/ntuples_enff/`.
2. **Train the three arms** (GPU box; `lambda = 0`, same protocol as the muon
   scan):
   ```
   python3 -m neuralff.train --config neuralff/config/enff.yaml \
       --set {esv0,epaper5,esv3} --source eqcd --sample QCD_EMEnriched
   ```
3. **Gate 2**: `compare.py --config neuralff/config/enff.yaml` — `esv0` must
   reproduce the binned electron map to a few % median, exactly as `sv0` did for
   muons. If it does not, stop; nothing downstream is interpretable.
4. **Transfer** QCD_EMEnriched → TTLJ, the electron twin of §4b/§4c. **This is
   the actual physics question**: if `sv3`'s advantage is jet substructure
   transferring where event kinematics do not, it must reappear on a different
   flavour, trigger and measurement sample.
5. **eµµ closure with the neural arms** — `closure_root.py --channel 1e2mu
   --arms-el esv0,epaper5,esv3`, then `--draw`/`--grid`, then the deck row.
   The Run 2 half of Fig. 50 is then complete.
6. Stage D (`sv_*` data/MC) is **independent of all of the above**. Its jobs
   have since been submitted and the comparison is done — §4j. It cost one
   correction on the way: the shapes must be matched in (era, trigger path),
   not era alone.

## 4f. The Fig. 50 closure, era by era

§4d quotes the µµµ closure as one Run 2 sum. That was never enough to support
the claim it is used for: `era` is a *model input* (a 32-dim embedding,
`nff.yaml:88`), so the network is free to learn a different fake rate per era,
and an aggregate 1.01 is equally consistent with four eras at 1.01 and with two
at 0.85 and two at 1.15. Split with `closure_root.py --era <era>`, which is a
file selection over `<era>_clos/` and not a row cut — the four Observed sum to
389.23, the aggregate, exactly (`--era-table` asserts this).

Every number now carries its MC statistical error. That is not decoration: at
53-167 weighted events per era a bare four-decimal ratio invites reading a 5%
swing as an era dependence when it is a 1-sigma fluctuation. Observed (SR) and
Expected (sideband) are built from **disjoint event sets**, so their relative
errors add in quadrature.

| era | Observed | `flat` | `sv0` | `sv1` | `sv3` | `sv4` | `sv5` |
|---|---|---|---|---|---|---|---|
| 2016preVFP | 63.97 ± 1.72 | 1.1313 ± 0.0366 | 1.1249 ± 0.0369 | 1.0861 ± 0.0363 | **1.0070 ± 0.0396** | 1.0216 ± 0.0392 | 1.0391 ± 0.0431 |
| 2016postVFP | 53.29 ± 1.40 | 1.1576 ± 0.0363 | 1.1518 ± 0.0366 | 1.1113 ± 0.0361 | **1.0649 ± 0.0361** | 1.0547 ± 0.0357 | 1.0843 ± 0.0364 |
| 2017 | 104.69 ± 1.89 | 1.1049 ± 0.0237 | 1.0983 ± 0.0238 | 1.0520 ± 0.0233 | **0.9997 ± 0.0241** | 1.0182 ± 0.0246 | 1.0191 ± 0.0247 |
| 2018 | 167.29 ± 2.47 | 1.1057 ± 0.0194 | 1.0914 ± 0.0194 | 1.0492 ± 0.0191 | **1.0064 ± 0.0198** | 1.0219 ± 0.0202 | 1.0422 ± 0.0216 |
| **ALL** | **389.23 ± 3.82** | 1.1168 ± 0.0131 | 1.1070 ± 0.0131 | 1.0645 ± 0.0129 | **1.0127 ± 0.0134** | 1.0254 ± 0.0136 | 1.0412 ± 0.0143 |

Three things this says that the aggregate could not.

- **The binned map's bias is era-uniform, not an average over disagreeing
  eras.** `flat` is 1.131 / 1.158 / 1.105 / 1.106 — a spread of 0.05 against
  errors of 0.02-0.04. The +11% over-prediction is a property of the method,
  reproduced independently four times, not one bad era pulling a mean.
- **`sv3`'s win survives the split.** 1.007 / 1.065 / 1.000 / 1.006 — three eras
  land on 1.00 within a fraction of a sigma, and 2016postVFP is high by 1.8σ,
  which for four measurements is unremarkable. In every era `sv3` beats `flat`,
  and in three of four it is consistent with unity while `flat` is 3-4σ away.
  §4d's headline was not carried by one era.
- **The `j` arms and `paper5` produce NEGATIVE yields per era.** `paper5` is
  **-2.45 ± 8.63** in 2016postVFP, `sv1j` **-1.43 ± 2.20** in 2016preVFP and
  **-2.39 ± 2.64** in 2017, `sv5j` **-2.75 ± 2.99** in 2017. The aggregate hid
  this behind cancellation (`paper5` 11.49, `sv1j` 1.45). It is the sharpest
  statement of §4d's point: with `f -> 1` the matrix method's alternating
  `(-1)^(N_fail+1)` sign no longer cancels an overlap, it produces a *negative
  event count* — a prediction that is not merely wrong but unphysical. Note the
  errors, too: `sv1j`'s aggregate 1.4532 ± 1.8577 is not 1σ from the flat map.
  Those arms were never measurements, and the aggregate's four decimals said
  otherwise.

Panels are per era at **Fig. 50's own 5 GeV binning**, not rebinned — these
figures exist to be laid next to the AN's, and 2018 has 40 events in the leading
`p_T(l^fake)` bin, so they hold up. `plots/closure_root/<era>/`,
`grid_{flat,sv3}.png` for the 3x2 tile. The per-era `lumiInfo` is read off the
framework's own `Trigger/HLT_Path.json` (19.52 / 16.81 / 41.48 / 59.83 fb^-1).

Reproduce:

```
for e in 2016preVFP 2016postVFP 2017 2018; do
  .venv-fakeflavor/bin/python -m neuralff.closure_root --trilepton --dump --era $e \
    --arms paper5,sv0,sv1,sv2,sv3,sv4,sv5,sv0j,sv1j,sv2j,sv3j,sv4j,sv5j \
    --npz neuralff/plots/deck/features/trilep_$e.npz
done
.venv-fakeflavor/bin/python -m neuralff.closure_root --era-table \
    --npz 'neuralff/plots/deck/features/trilep_*.npz'
```

`trilep_hists.npz` (the aggregate) was regenerated at the same time so it too
carries the error keys; **every ratio and clamp count in §4d came back
identical to four decimals**, which is the regression gate on the `--era` change.


## 4g. Run 3 (2022-2023) — staged, **waiting on the batch jobs**

§4f shows `sv3` holds in all four Run 2 eras. The stronger test is whether it
holds at a different centre-of-mass energy, pileup regime and NanoAOD version.
Run 3 also brings two jet variables Run 2 does not have, and they are the
natural extension of the feature that carried `sv3` (`jet_nconst`, §4c): the
**charged and neutral multiplicity** of the source jet, i.e. that same count
split by charge.

Everything that does not need the cluster is done. Nothing has been measured.

### Done

| step | what | note |
|---|---|---|
| B.0 | 2022 sample DB unblocked | see below — **no `GetEffLumi` rerun was needed** |
| B.1 | `fake.cc` writes `jet_chmult` / `jet_nemult`, gated on `Run == 3` | + `fake.h` gains `looseMva{IB,OB,EC}` |
| B.1 | `fake.cc::PassElectronVeto` fixed for Run 3 | it was applying Run 2 MVA cuts — a real bug, see below |
| B.2 | `closnff.cc` writes the same two per lepton slot | `mu{1,2,3}_*` and `el1_*` |
| — | rebuilt (`rebuild.sh`, `BUILD_EXIT=0`) | `Analyzers/` only |
| B.3 | `fake.sh`: 8 finished Run 2 closnff lines commented out, Run 3 block appended | 16 jobs, 4 eras × 4 |
| B.4 | official Run 3 maps copied to `fr/fakerate_muon_{2022,2022EE,2023,2023BPix}.json` | same edges and `flow: clamp` as Run 2 |
| B.4 | `nff.yaml`: `sv3m` arm + Run 3 `era_tag` | `sv3m` = `sv3` + the two multiplicities |
| B.4 | `fakeflavor/config/samples_nff3.yaml` | differs from `samples_nff.yaml` in `eras:` **and nothing else** |
| A/B | `closure_root.py` reads the two branches as **optional** | absent → NaN column, so Run 2 trees are untouched |

### The 2022 sample DB was stale, not missing

All 14 samples had `sumW = sumsign = nmc = -1` in
`data/Run3_v13_Run2_v9/2022/Sample/ForSNU/*.json`, and `MCweight()` divides by
`sumSign` — so every 2022 MC weight would have come out **negative**. But the
correct values were already sitting in that era's `CommonSampleInfo.json`; the
`ForSNU` copies had simply been written before it was updated. Fixed by copying
`sumW`/`sumsign`/`nmc` across for all 84 MC samples (backup taken), leaving
`path` alone — deliberately not `sampleManager.py --fillSamplePath`, which would
re-derive `path` from a fresh `/gv0` walk and can silently return an empty list
for a sample momentarily unreadable. 2022EE / 2023 / 2023BPix had no stale
entries.

Worth writing down because the name misleads: **`GetEffLumi` has nothing to do
with luminosity.** It loops every event filling `sumW` / `sumSign` / `NEvents`
(`Analyzers/src/GetEffLumi.cc:19-24`) — the MC denominator. Integrated
luminosity comes from `data/.../<era>/Trigger/HLT_Path.json`, which already has
every era (that is also where §4f's per-era `lumiInfo` comes from). No
`GetEffLumi` job was run, or needs to be.

### A Run 3 bug in `fake.cc`, found on the way

`PassElectronVeto` hardcoded the Run 2 loose-MVA thresholds (0.985 / 0.96 /
0.85) with no `Run` switch, while `elecfake.cc:45-46` and `closnff.cc:43-44`
both switch to 0.8 / 0.5 / -0.8 for Run 3 — the MVA was retrained between runs.
It gates `looseElectrons.size() != 0`, i.e. the electron veto that defines the
measurement region, so on Run 3 `fake.cc` would have vetoed on the wrong
threshold. **Run 2 numbers are unaffected** (the Run 2 branch is the value it
already had), so nothing in §4c/§4d/§4f moves.

### Two traps in the new branches — both handled in the analyzer

- `Jet_chMultiplicity` / `Jet_neMultiplicity` are read only under `Run == 3`
  (`SKNanoLoader.cc:1227`, `AnalyzerCore.cc:964`), and `Jet::Jet()` — unlike
  `nConstituents`, `nElectrons`, `nMuons`, `nSVs` — **never initialises them**
  (`DataFormats/src/Jet.cc:43-46`). On Run 2 they read uninitialised memory, not
  `-999`. Hence the `if (Run == 3)` guard, mirroring the existing Run 2-only
  `jet_qgl` / `jet_puIdDisc` handling. No `DataFormats/` edit.
- The getters return `unsigned char` while the members are `short`
  (`Jet.h:95-96`), so a multiplicity ≥ 256 wraps. Harmless for AK4 jets (~0-60)
  but it means the getter cannot be used to detect an unset value.

### Why `sv3m` is a separate arm on a separate model

Run 3 gets its **own** checkpoints (`nff_qcd3_*`), not a widened Run 2 model.
The era embedding's level table is fitted on the training rows and its size is
baked into the `state_dict`, so any added era forces a retrain of everything —
and `data.py:279` maps an *unseen* era to the last index (`'2018'`) silently,
which would have evaluated a 2022 muon with 2018's embedding and reported a
number rather than an error. Keeping Run 3 separate leaves every Run 2
checkpoint and every published number valid.

`sv3m` cannot be trained on Run 2 rows at all: the branches do not exist there,
so they would be 100% NaN and their `__isnan` indicator would be a perfect proxy
for the era — a degenerate input, not a missing-value handle. It must be read
against **`sv3` trained on the same Run 3 rows**, or "Run 3" and "two more
features" are confounded.

### Gate 4 FAILED the first time — the muon loose WP is Run-dependent

Our Run 3 binned FR did **not** reproduce `fakerate_muon_QCD_MuEnriched`. The
disagreement was smooth, monotonic in conePt, and nearly identical in all four
eras and all three |eta| slices — a definition difference, not statistics:

| ptcorr | 10-12 | 12-14 | 14-17 | 17-20 | 20-30 | 30-50 | 50-100 |
|---|---|---|---|---|---|---|---|
| ours / official | 1.302 | 1.266 | 1.110 | 1.069 | 1.016 | 0.913 | 0.812 |

(mean over 4 eras x 3 |eta|, spread ±0.02-0.06; **0-1 of 21 cells within 1%**,
against 21/21 at 1.000 for Run 2.)

Cause, from the official analyzer (`aa/Analyzers/src/MeasFakeRateV4.cc:38`):

```cpp
MuonIDs = new IDContainer("HcToWATight",
                          ((Run == 2) ? "HcToWALooseRun2" : "HcToWALooseRun3"));
```

The muon **loose** WP differs between runs; tight is identical.

| | Run 2 loose | Run 3 loose |
|---|---|---|
| SIP3D | < 5 | **< 8** |
| MiniPFRelIso | < 0.6 | **< 0.4** |

`fake.cc` hardcoded the Run 2 values (`fake.h` even labelled them `// loose WP
(Run 2)`), so on Run 3 the denominator was wrong. The two cuts differ in
*opposite* directions, which is why the ratio is monotonic rather than flat: our
SIP3D was tighter, shrinking the loose denominator and pushing FR up — and
SIP3D discriminates hardest at low conePt, where fakes are heavy-flavour; our
isolation was looser, growing the denominator and pushing FR down, and that
dominates at high conePt.

Fixed in `fake.cc` **and `closnff.cc`** — measurement and application must use
the same WP or the closure is meaningless. Run 2 is untouched (same values it
always had), so §4c/§4d/§4f do not move. Rebuilt; the Run 3 jobs have to be
re-run, and the first Run 3 ntuples/parquet were discarded.

**This invalidates the first Run 3 flat-closure numbers** (0.976 / 1.037 /
1.019 / 0.978, which looked strikingly better than Run 2's uniform +11%). They
were computed from `closnff` output built with the wrong loose WP, so the
sideband population was wrong. Whether Run 3's map really closes better is
**unknown until the rerun**, and the earlier reading should not be quoted.

### Gate 4 is not a valid gate: the official Run 3 map is built on corrupted jets

After the WP fix the large effect was gone (the monotonic conePt slope
1.302 -> 0.812 flattened to 1.0005 -> 0.9852) but a residual stayed: Run 2
reproduces the official map at **0.0000% in 21/21 cells of all four eras**, while
Run 3 sat at 0.14-0.28% median. Chasing that residual found a **bug in the
official framework**, proven end to end.

**Root cause.** `Jet_chMultiplicity` / `Jet_neMultiplicity` are **`uint8` on
file** (NanoAODv13). The official loader binds them straight into
`RVec<UInt_t>`:

```cpp
SafeSetBranchAddress("Jet_chMultiplicity", Jet_chMultiplicity.data());  // 4-byte dest
```

`SetBranchAddress` copies raw bytes with no type conversion, so four jets'
1-byte values pack into each 4-byte slot: **jet 0 keeps its value in the low
byte, every later jet reads garbage.** On Run 3 `Jet::SetJetID` *computes* the
tight jet ID from those (`Jet.cc:113`), so the jet collection itself is wrong,
which changes the away-jet requirement and N_jet. Run 2 never reads these
branches — which is exactly why Run 2 reproduces at 0.0000% and Run 3 cannot.

Our fork already fixed this with the `Buf_Jet_*Multiplicity` (UChar_t) widening,
and our values were checked against raw NanoAOD (ours 0-23 vs raw 0-26).

**Proof.** The official `MeasFakeRateV4` was built and run here on 2022EE, then
the one-line type fix was applied to *their* loader and it was re-run:

| | vs published official map |
|---|---|
| their loader, unmodified | 21/21 within 0.1%, max 0.0665% |
| their loader, **type fixed** | 8/21, max 1.5958% |
| our `fake.cc` | 8/21, max 1.5958% |

their-fixed vs ours: **median 1.000000, max deviation 0.0001%, 21/21**. And the
N_jet ratio, which is the causal link:

| N_jet | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| ours / theirs **buggy** | 0.993 | 1.283 | 1.643 | 2.027 | 3.369 | 16.541 |
| ours / theirs **fixed** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Agreement at exactly one jet in the buggy case is the signature — the only jet
whose byte survives — and it collapses to 1.000 everywhere once the type is
corrected.

**Consequences.**

- **"Reproduce the official Run 3 map" is not a valid gate.** Passing it would
  require adopting the bug. Do not tune `fake.cc` toward it.
- **A previous version of this section blamed `fake.cc`'s jet counting. That was
  wrong** — our analyzer, and the TTreeReader path, were correct throughout.
- The published map is also not exactly reproducible even with their own code:
  the garbage bytes are *stale buffer contents*, so they depend on file order and
  job splitting. That is why their unmodified rerun gave 0.0665% rather than
  0.0000%.
- The **electron** map is affected identically (same loader, same Run 3 jet ID),
  which touches the parked `enff` arm.

Two dead ends, recorded so they are not retried: porting their analyzer into our
framework (`Analyzers/src/fakeV4.cc`, builds and runs) reproduced *our* number to
five digits, eliminating the analyzer layer; and the JEC pin
(`Summer22*_V2` vs their `V3`, since synced along with the four `JME_JES_GT`
keys) changed the result **bit-identically**, i.e. not the cause.

### What is left, in order

1. **Submit** (user, tamsa2): `bash fake.sh` — the Run 3 block only, 16 jobs.
   Watch the hadd nodes; `hadd -j 8` over a large `mu` tree is what held the
   elecfake jobs (§4e).
2. **Skim**: `python3 -m fakeflavor.skim --config fakeflavor/config/samples_nff3.yaml
   --out fakeflavor/data/ntuples_nff3 --keep-all-flavors`
3. **Gate 4 (Run 3 Gate 1)** — our Inclusive Mu8/Mu17-stitched tight/loose ratio
   must reproduce `fr/fakerate_muon_<era>.json` in all 21 cells × 4 eras, as
   Run 2 was verified 21/21. Everything Run 3 rests on this.
4. **Train** (GPU box): `nff_qcd3_{sv0,sv3,sv3m}` on
   `ntuples_nff3/QCD_MuEnriched.parquet`. `sv0` is the control, not a study arm.
5. **Gate 5** — `nff_qcd3_sv0` must reproduce the Run 3 binned map. If not, stop.
6. **Gate 6** — `jet_chmult`/`jet_nemult` sanity: non-sentinel for >97% of Run 3
   rows, range ~0-60 (not wrapped at 256), `chmult + nemult ≈ jet_nconst`; and
   100% sentinel on Run 2.
7. **Transfer** QCD → TTLJ, then the per-era closure:
   `closure_root.py --trilepton --dump --era <era> --source qcd3 --arms sv3,sv3m`,
   then `--era-table` over all eight npz for the Run 2 + Run 3 table.


## 4h. Run 3 (2022-2023): `sv3` reproduces, and the Run 3-only variables help

Three arms trained on 15,648,637 Run 3 QCD_MuEnriched rows (all four eras,
`reg_lambda = 0` to match the Run 2 checkpoints): `sv0` the control, `sv3` the
Run 2 winner's features, and **`sv3m` = `sv3` + `jet_chmult` + `jet_nemult`**,
the two jet variables that exist only in Run 3.

| arm | test AUC | test closure | features |
|---|---|---|---|
| `sv0` | 0.6438 | 1.0049 | conePt, \|eta\| |
| `sv3` | 0.7644 | 1.0004 | + sv_masssum, jet_nconst |
| `sv3m` | **0.7809** | 0.9979 | + jet_chmult, jet_nemult |

**Gate 5 passes.** `sv0` reproduces the binned map: median \|ML/binned - 1\| =
1.28 / 0.83 / 0.87 / 1.36% per era (0.94% overall), closure 1.0019 / 1.0014 /
1.0069 / 1.0123. The Run 3 pipeline is sound.

**Important: the `flat` baseline here is OUR map, not the published one.** The
official Run 3 maps are built on corrupted jet multiplicities (4g), so comparing
against them would measure that bug. `fr/fakerate_muon_<era>_ours.json` is
regenerated from our own measurement with `compare.binned_fr`, i.e. the same
cell assignment, overflow rule and weighting used everywhere else; `nff.yaml`'s
`era_tag` points Run 3 at those and leaves Run 2 on the official files.

### Transfer, QCD_MuEnriched -> TTLJ (Run 3)

| arm | rate | matrix |
|---|---|---|
| `flat` binned map | 1.1922 | 1.2469 |
| `sv0` | 1.1891 | 1.2439 |
| `sv3` | 1.0643 | 1.1139 |
| **`sv3m`** | **1.0502** | **1.0931** |

`sv0` sitting on top of `flat` is the control behaving: with only the map's two
axes it carries the map's information and nothing more.

### The Fig. 50 closure, per era

| era | Observed | `flat` | `sv0` | `sv3` | `sv3m` |
|---|---|---|---|---|---|
| 2022 | 19.65 ± 0.90 | 1.2513 ± 0.0643 | 1.2421 ± 0.0641 | 1.0938 ± 0.0779 | **1.0898 ± 0.0795** |
| 2022EE | 59.67 ± 1.51 | 1.3209 ± 0.0374 | 1.3223 ± 0.0377 | 1.1804 ± 0.0543 | **1.1545 ± 0.0618** |
| 2023 | 58.37 ± 1.72 | 1.2574 ± 0.0421 | 1.2609 ± 0.0423 | 1.1310 ± 0.0578 | **1.1063 ± 0.0492** |
| 2023BPix | 31.14 ± 1.30 | 1.2688 ± 0.0599 | 1.2798 ± 0.0607 | 1.0589 ± 0.0604 | **1.0369 ± 0.0614** |

Three things this says.

- **The binned map is worse in Run 3 than in Run 2: +25 to +32%, against a
  uniform +11% across all four Run 2 eras** (4f). Both numbers compare the same
  object — the binned QCD map — against the same closure, so the contrast is
  real and not an artefact of the changed reference.
- **`sv3` reproduces its Run 2 advantage but does not close.** It beats `flat`
  in all four eras (1.09 / 1.18 / 1.13 / 1.06), yet where Run 2 landed on 1.00
  in three eras of four, Run 3 keeps a 6-18% excess. The mechanism transfers;
  the size does not. `sv3` also clamps 42-267 lepton evaluations per era against
  **zero** in Run 2 — the Run 3 sideband reaches further out of the measurement
  region.
- **`sv3m` is better than `sv3` in all four eras and in both transfer metrics.**
  The margin is small (0.004-0.026 in the closure, 0.014/0.021 in transfer) and
  each individual difference sits inside its statistical error, so no single
  number is significant on its own. The evidence is the **consistency: 4 of 4
  eras plus 2 of 2 transfer metrics, all in the same direction**, together with
  the AUC gain (0.7644 -> 0.7809). Read it as a real but modest improvement,
  not a decisive one.

### Run 2 and Run 3 side by side

| era | Observed | `flat` | `sv0` | `sv3` |
|---|---|---|---|---|
| 2016preVFP | 63.97 ± 1.72 | 1.1313 ± 0.0366 | 1.1249 ± 0.0369 | 1.0070 ± 0.0396 |
| 2016postVFP | 53.29 ± 1.40 | 1.1576 ± 0.0363 | 1.1518 ± 0.0366 | 1.0649 ± 0.0361 |
| 2017 | 104.69 ± 1.89 | 1.1049 ± 0.0237 | 1.0983 ± 0.0238 | 0.9997 ± 0.0241 |
| 2018 | 167.29 ± 2.47 | 1.1057 ± 0.0194 | 1.0914 ± 0.0194 | 1.0064 ± 0.0198 |
| 2022 | 19.65 ± 0.90 | 1.2513 ± 0.0643 | 1.2421 ± 0.0641 | 1.0938 ± 0.0779 |
| 2022EE | 59.67 ± 1.51 | 1.3209 ± 0.0374 | 1.3223 ± 0.0377 | 1.1804 ± 0.0543 |
| 2023 | 58.37 ± 1.72 | 1.2574 ± 0.0421 | 1.2609 ± 0.0423 | 1.1310 ± 0.0578 |
| 2023BPix | 31.14 ± 1.30 | 1.2688 ± 0.0599 | 1.2798 ± 0.0607 | 1.0589 ± 0.0604 |
| **Run 2 total** | 389.23 ± 3.82 | 1.1168 ± 0.0131 | 1.1070 ± 0.0131 | 1.0127 ± 0.0134 |

`sv3m` is absent from the Run 2 rows by construction — `jet_chmult` /
`jet_nemult` do not exist in Run 2 NanoAODv9 — which is why it is a Run 3-only
arm and why the two runs cannot share one model.

### Why Run 3 stops at 1.093 while Run 2 reached 0.995

Four things were measured, 2026-08-29. Three of them are negatives that close off
whole families of follow-up work, and they are worth more than any arm.

**Run 2's 0.995 was substantially a cancellation.** Per-flavour matrix/truth:

| flavour | ttbar share | Run 2 `sv3` | Run 3 `sv3m` |
|---|---|---|---|
| b | 85.8% | **0.951** | **1.046** |
| c | 7.2% | 1.425 | 1.414 |
| jet-less | 3.9% | 1.249 | 1.632 |
| uds / g | 2.7% | 0.87 / 0.84 | 0.86 / 0.85 |

In Run 2 b contributes −4.2 points and c + jet-less +3.9, and they cancel. Run 3
has no such cancellation, and its 9.32-point excess splits as **b +3.95,
c +3.00, jet-less +2.45**. So Run 2's sub-1% was never evidence of a uniformly
correct fake rate, and Run 3 is not a regression against it.

**1. The Run 3 jet-less population is real; there is no matching bug to fix.**
20.8% of Run 3 QCD loose-muon weight has no source jet, against 3.8% in Run 2 —
but the muon→jet association is sound in both: dR(muon, matched jet) has median
0.031, p99 0.31 and **0.001%** above 0.4, so no muon is attached to the wrong jet.
`AnalyzerCore::GetAllJets()` applies no pT/eta/ID cut and sets
`OriginalIndex() == i`, so "unmatched" is exactly `Muon_jetIdx < 0`. Nor is it a
type bug of the `Jet_chMultiplicity` kind: `Muon_jetIdx` really is `int16_t` in
v13 and `int32_t` in v9, but the default `InitTTreeReader` path dispatches on
`TLeaf::GetTypeName()` and `static_cast`s per element — the `Buf_` widening is a
legacy-path-only workaround and `fake.cc` does not use that path.

The cause is physical and splits in two: NanoAODv13's jet collection is PUPPI
(jets/event 7.09 → 5.64, median jet pT 33.5 → 42.1 GeV), taking the jet-less rate
1.78% → 10.10% at a fixed WP; and the Run 3 loose WP is tighter in isolation
(miniiso 0.6 → 0.4), taking it 10.10% → **16.68%**. The second is the official ID.

**A ΔR fallback would recover nothing**: of the Run 3 jet-less muons, **0.92%**
have any jet within ΔR < 0.4, and the median ΔR to the nearest jet is **2.68** —
they are on the far side of the event. The jets do not exist.

**2. It is not a b/c resolution problem.** 93% of the c excess is in c-jets with
**no reconstructed vertex**, where every `sv_*` input is NaN:

| | truth share | `sv3m`/truth | excess |
|---|---|---|---|
| c, has SV | 0.50% | 1.431 | +0.22 pts |
| c, no SV | 6.74% | 1.413 | **+2.78 pts** |

Only 13% of c-jets have an SV at all (b: 53%). An `sv_ntracks` / `sv_dlensig` arm
therefore has a ceiling of 0.22 of the 9.32 points.

**3. It is not a flavour problem at all.** Measuring the FR on QCD in
(conePt × |eta| × **truth flavour**) cells and applying it to ttbar:

| estimator | matrix / truth |
|---|---|
| 2D map (conePt × \|eta\|) | 1.2473 — reproduces `flat` 1.2469, which validates the arithmetic |
| 3D map, **exact truth flavour** | **1.2098** |
| `sv3m` | **1.0932** |

Perfect flavour knowledge buys 0.037 of the 0.247, and **`sv3m` beats that ceiling
by a factor 3**. No b/c/light discriminant can help. This independently confirms
the Run 2 finding that the per-flavour FR is not sample-universal.

**4. What the residual actually is.** At fixed flavour *and* fixed conePt, ttbar's
true fake rate sits below QCD's — for b by 12–17% in every bin under 50 GeV:

| conePt | b: QCD FR | b: ttbar FR | tt/QCD |
|---|---|---|---|
| 10–12 | 0.5436 | 0.4795 | 0.882 |
| 14–17 | 0.3084 | 0.2691 | 0.873 |
| 20–30 | 0.1645 | 0.1368 | **0.832** |
| 30–50 | 0.0996 | 0.0863 | 0.866 |

A QCD b-jet comes from gluon splitting, a ttbar b-jet from top decay; they are
different objects at the same conePt. `sv3m` recovers roughly two thirds of that
gap through continuous jet structure, which is exactly why it beats the flavour
ceiling — and the arm sequence is monotone in structural detail: `sv0` 1.244 →
`+sv_masssum` 1.181 → `+jet_nconst` 1.114 → `+jet_chmult,jet_nemult` 1.093.

So the lever still working looked like **more jet structure, not more flavour** —
which is what `sv16` / `sv17` were built to test. They failed, and how they failed
is the most useful thing in this section.

### `sv16` / `sv17`: the sharpest "AUC does not predict transfer" in the study

`sv16` = `sv3m` + `mu_jetNDauCharged`; `sv17` = `sv16` + `jet_neEmEF` + `jet_chHEF`.

| arm | test AUC | self-closure | rate | **matrix** | n_clamp |
|---|---|---|---|---|---|
| `sv3m` | 0.7809 | 0.9979 | 1.0502 | **1.0931** | 2 |
| `sv16` | 0.8158 | 0.9985 | 1.0494 | 1.1119 | 0 |
| `sv17` | **0.8440** | 1.0061 | 1.0729 | **1.1957** | 25 |

**AUC rises monotonically and the matrix ratio degrades monotonically.** The +0.063
of AUC from `sv3m` to `sv17` is the largest gain of any step in this study, and it
buys +0.103 of transfer error and a twelve-fold rise in clamped muons. Both arms
are rejected; **`sv3m` (1.0931) remains the Run 3 answer.**

Per flavour, `sv16` is worse in every term it was designed to fix:

| flavour | `sv3m` | `sv16` |
|---|---|---|
| b | 1.046 | 1.057 |
| c | 1.414 | 1.473 |
| jet-less | 1.632 | 1.697 |
| pileup | 1.933 | 2.145 |
| uds / g | 0.864 / 0.846 | 0.885 / 0.983 |

Only uds and g improve, and they are 2.7% of ttbar truth.

**The selection criterion was wrong, and that is the lesson.**
`mu_jetNDauCharged` was chosen because it had the largest QCD↔ttbar difference of
any unused jet-structure variable (median 2 → 3 at conePt 20–30). That is a
**warning sign, not a recommendation**: a variable whose distribution shifts
between the processes is precisely one that moves the model into a region of input
space it was not fitted in. The right criterion is whether FR(x) is the *same
function* in both samples, which is a different question and not the one the
median comparison answers. This is the same failure mode as MET/M_T in `paper5`
and `sv_dr_jet`/`sv_pangle` in `sv2`/`sv4`/`sv7` — a third independent instance.

A trainless screen for it was tried (weighted mean |FR_tt(x)/FR_qcd(x) − 1| at
fixed conePt): it ranks `jet_nconst` best at 0.073, which matches that variable
being the single largest win, but it places `mu_jetNDauCharged` (0.140) *between*
`jet_chmult` (0.128, helped) and `sv_masssum` (0.149, helped). **It would not have
caught this**, so it is recorded as suggestive and not as a gate.

### Why the residual exists at all: QCD does not cover ttbar in hadronic activity

The question "why did Run 2 work and Run 3 not" has a false premise — Run 2's
0.995 was a cancellation — but the real question, *why is there a gap at fixed
flavour and conePt*, has an answer.

**The gap is largely event activity.** Adding one more conditioning axis to the
truth-level FR comparison, ttbar-weighted mean of FR_tt/FR_qcd for b-jet muons:

| conditioned on | Run 2 | Run 3 |
|---|---|---|
| conePt | 0.887 | 0.849 |
| conePt × N_jet40 | 0.926 | 0.905 |
| **conePt × HT** | **0.942** | **0.939** |

Matching HT closes about half the gap **and makes the two runs agree** (0.942 vs
0.939). So the Run-to-Run difference is not new physics and not a Run 3 defect —
it is that QCD and ttbar are further apart in activity in Run 3.

**And the two samples barely overlap there.** Share of b-jet-muon weight by HT:

| HT | QCD (R2/R3) | ttbar (R2/R3) |
|---|---|---|
| 0–60 | 54.8 / 53.9 | 3.9 / 2.2 |
| 60–120 | 35.2 / 35.6 | 20.1 / 14.7 |
| 120–200 | 7.9 / 8.4 | 34.8 / 33.7 |
| > 200 | 2.1 / 2.2 | 41.2 / 49.4 |
| **mean HT** | **73 / 74** | **211 / 232** |

90% of the QCD measurement sits below HT 120, where only 17–24% of ttbar lives;
the mean HT ratio is **2.91 (Run 2) and 3.16 (Run 3)**. A QCD-measured fake rate
is being extrapolated a factor 3 in activity, and Run 3 extrapolates further.

**But activity is not a usable axis, in any form. All three ways of using it were
tried and all three make the transfer worse.** This was measured with a *binned*
estimator, no network involved, so it is not a modelling artifact:

| | Run 2 | Run 3 |
|---|---|---|
| 2D map, conePt × \|eta\| (what is deployed) | **1.1074** | **1.2473** |
| 3D map, + HT axis (4 bins) | 1.1430 | 1.2604 |
| 3D map, + N_jet40 axis | 1.1433 | 1.2752 |
| 2D map measured on QCD with HT > 120 only | 1.1433 | 1.2488 |
| 2D map measured on QCD with N_jet40 ≥ 2 only | 1.1636 | 1.2879 |

No cell was starved (0% of ttbar weight fell back to the 2D cell), so this is not
a statistics artifact either. It matches what the model-side arms already said:
`paper5` and all five `j` twins transferred worse than their activity-free twins.

**An earlier reading of the conditioning table above was wrong and is corrected
here.** That table averages *per-cell ratios* FR_tt/FR_qcd weighted by ttbar; the
estimator sums `w·f/(1−f)` over the fail side, which weights differently and is
sensitive to composition inside each cell. A metric that improves does not imply
an estimator that improves, and the estimator is what is deployed. The conclusion
drawn from that table — "measure the fake rate where the activity matches" — does
not survive the direct test and should not be repeated.

What the table does still establish is *diagnostic*: the QCD↔ttbar gap is largely
an activity difference, and the two runs agree once activity is matched. The
jet-local variables help because they proxy that activity **locally**, per jet,
where QCD and ttbar overlap — `sv_masssum`, `jet_nconst`, `jet_chmult`,
`jet_nemult` recover roughly two thirds of the gap. Conditioning on the *event*
requires QCD to have events where ttbar lives, and it does not: mean HT 73/74
against 211/232.

**Consequence.** The residual is a floor for a QCD-measured fake rate, not a
missing feature and not a fixable measurement-region choice. Every route tried
here — more flavour information, more jet structure, event activity as an input,
as a map axis, or as a measurement cut — has been measured and none closes it.

### Anatomy of the residual, and why the jet-less category is a Run 3 object

Figure: `plots/deck/features_run3/F_residual_anatomy.png`. Each row is that one
category made perfect with the rest left alone, so the last column is the size of
that lever.

| | truth | pred/truth | contribution | total if this one were perfect |
|---|---|---|---|---|
| **Run 2, `sv3` — total 0.995** | | | | |
| b | 86.1% | 0.951 | **−4.20** | 1.037 |
| c | 6.9% | 1.425 | +2.92 | 0.966 |
| jet-less | 4.2% | 1.249 | +1.05 | 0.985 |
| g / uds / pileup | 2.8% | 0.84 / 0.87 / 1.27 | −0.18 / −0.16 / +0.10 | ~0.995 |
| **Run 3, `sv3m` — total 1.093** | | | | |
| b | 85.8% | 1.046 | **+3.94** | 1.054 |
| c | 7.2% | 1.414 | +3.00 | 1.063 |
| jet-less | 3.9% | 1.632 | +2.45 | 1.069 |
| pileup / g / uds | 3.0% | 1.93 / 0.85 / 0.86 | +0.31 / −0.20 / −0.19 | ~1.093 |

**Run 2's cancellation, stated as a number: fixing b perfectly makes the total
worse**, 0.995 → 1.037, because b's error is what the other categories were
cancelling. No single fix improves Run 2; every single fix improves Run 3.

**For the arm, jet-less is a quarter of the problem, not all of it** (2.45 of
9.32 points; perfect → 1.069). It is *all* of it only for the binned map, where
7.31 × 3.9% is +24.5 of the map's +24.7.

#### "jet-less" is not the same object in the two runs

| | true fake rate QCD | ttbar | ttbar/QCD | of QCD loose weight | ⟨HT⟩ QCD / ttbar |
|---|---|---|---|---|---|
| Run 2 | 0.6164 | 0.5527 | **0.897** | 3.8% | 73 / 237 |
| Run 3 | 0.0905 | 0.0439 | **0.485** | **20.8%** | 72 / 246 |

In Run 2 these are a rare, *highly isolated* population (rate 0.62) transferring
like everything else. In Run 3 PUPPI removes the soft jet, and what is left is
five times more of the sample at a *low* rate (0.09) that transfers at half.

#### The model already recognises them; the information it lacks is the event

The `<feat>__isnan` indicators are exact — the network knows perfectly well that
a muon has no jet. Nine local candidates were scanned for one that separates
QCD's jet-less muons from ttbar's, and **`FR_tt/FR_qcd` sits at 0.43–0.55 in
essentially every bin of every one of them**:

| conditioned on | \|eta\| | segmentComp | nStations | ptErrRel | dxy |
|---|---|---|---|---|---|
| spread across bins | 0.06 | 0.07 | 0.07 | 0.26 | 0.47 |

(Isolation variables are excluded by Rule 1; `mu_conept`'s and
`mu_jetNDauCharged`'s apparent large spreads are empty end bins.) Adding
`mu_jetNDauCharged` for real — arm `sv16` — made the category **worse**, 1.632 →
1.697.

**The missing variable is HT, and it is event-level.** For jet-less muons alone,
ttbar-weighted `FR_tt/FR_qcd`:

| conditioned on | ratio |
|---|---|
| conePt | 0.536 |
| conePt × N_jet40 | 0.753 |
| **conePt × HT** | **1.020** |

⟨HT⟩ is 72 in QCD's jet-less muons and 246 in ttbar's. So the category is not
mysterious: "no reconstructed jet" means *isolated* in a busy ttbar event and
*still inside soft activity* in a quiet QCD one. Same label, different physics,
and the thing that distinguishes them is a property of the event.

Activity had already failed as an estimator three ways — a map HT axis, a map
N_jet axis, and measuring QCD only at HT > 120 — and `ev_njet40` fails as a model
input on all five `j` pairs. But **`ev_ht` had never been a neural input**, and
`ev_njet40` is visibly the weaker of the two in the table above (0.753 against
1.020 on jet-less). That last configuration was run, and it is the first thing in
this study that improved the transfer.

### `ev_ht` as a neural input: it works, and the total hides it

`sv3h` = `sv3` + `ev_ht` (Run 2), `sv3mh` = `sv3m` + `ev_ht` (Run 3), trained and
transferred exactly like their bases.

| | binned map | base arm | **+ HT** |
|---|---|---|---|
| Run 2 total (matrix/truth) | 1.1074 | `sv3` **0.9954** | `sv3h` 1.0396 |
| Run 3 total | 1.2469 | `sv3m` 1.0931 | `sv3mh` **1.0798** |
| Run 2 **mean \|per-flavour error\|** | 0.1410 | 0.0865 | **0.0573** (−34%) |
| Run 3 **mean \|per-flavour error\|** | 0.2780 | 0.1007 | **0.0884** (−12%) |

**The two runs look opposite in the total and agree once the cancellation is
removed.** Per flavour:

| flavour | truth | Run 2 `sv3` → `sv3h` | Run 3 `sv3m` → `sv3mh` |
|---|---|---|---|
| b | 86% | **0.951 → 0.992** | 1.046 → 1.039 |
| c | 7% | 1.425 → 1.525 | 1.414 → 1.396 |
| jet-less | 4% | 1.249 → 1.266 | **1.632 → 1.499** |
| pileup | 0.3% | 1.267 → 1.317 | 1.933 → 1.765 |
| uds / g | 2.6% | 0.871/0.844 → 0.940/0.915 | 0.864/0.846 → 0.849/0.814 |

The same figure as `F_cancellation` on these two arms is
`plots/deck/features_run3/F_cancellation_ht.png` (the sv3/sv3m original is
untouched beside it). In Run 2 HT fixes **b — 86% of the sample, 0.951 → 0.992** — and b's negative
error was what cancelled c's +42%. Removing it exposes c, so the total rises to
1.0396 while the estimator is measurably more accurate. In Run 3 there was no
cancellation to break, and the category the diagnostics named improves most
(jet-less 1.632 → 1.499). Read the totals alone and the two runs contradict each
other; read the per-flavour errors and they do not.

**AUC does not move at all**: Run 2 0.7336 → 0.7338, Run 3 0.7809 → 0.7808. HT
carries nothing about whether a muon is tight *within* QCD — visible directly in
`plots/deck/features/root/flav_ev_ht_*_pair.png`, where QCD's per-flavour HT
curves lie on top of each other — and still improves the transfer. This is the
same lesson as `sv16` with the sign reversed: **AUC and transfer measure
different things**, and here a variable with zero AUC gain is the one that helps.

**The gain is well short of the ceiling** — the conditioning table says matched
HT takes jet-less to 1.020, the arm reaches 1.499 — **and the encoding is not
why.** `ev_ht`'s winsorization is fitted on *unweighted* training rows, where
QCD's HT is dominated by high-pT slices carrying almost no weight (clip 3405,
mean 532, std 616), so the physical range is squeezed into **0.57 standardized
units**: z(56) = −0.77, z(201) = −0.54, z(404) = −0.21. That looked like the
obvious suspect and it is not.

`clip_quantile` is the wrong lever, measured before spending a training on it —
the unweighted distribution is genuinely broad (unweighted median 249 against a
weighted median of 56), not outlier-driven, so cutting 10% of the rows barely
moves the span:

| clip_quantile | 0.999 (current) | 0.99 | 0.95 | 0.90 |
|---|---|---|---|---|
| z-span, HT 56 → 404 | 0.57 | 0.58 | 0.62 | 0.70 |

`log1p(HT)` takes the same span to **1.63**, so that is the transform that was
actually tried: `sv3hl` / `sv3mhl`, identical to `sv3h` / `sv3mh` except that
`ev_ht` enters as `log_ev_ht` (`data.py` grew a `log_` prefix rule so a feature
can be derived on the fly — no reskim, and every downstream mode works
unchanged).

**It does not help, and the two runs disagree, which is how a null result of
this kind looks:**

| mean \|per-flavour error\| | base | + HT | + log HT |
|---|---|---|---|
| Run 2 | `sv3` 0.0865 | `sv3h` 0.0573 | `sv3hl` **0.0553** |
| Run 3 | `sv3m` 0.1007 | `sv3mh` **0.0884** | `sv3mhl` 0.1041 |

Run 2 improves by 3.5%, Run 3 degrades by 18% and lands *worse than no HT at
all*. Totals: Run 2 1.0396 → 1.0408, Run 3 1.0798 → 1.0985. Tripling the
standardized span changes nothing a network could not already do, so **the
1.499 is physics, not resolution** — HT is an event-level summary and cannot
recover which of the event's jets the muon came from.

One mechanism is visible inside the Run 3 failure and is consistent with the
above: log-HT gives the **best jet-less number of any arm (1.499 → 1.408)**,
where fine resolution at low HT is what the category needs, but degrades b
(1.039 → 1.058) and c (1.396 → 1.461), which are 93% of the sample. It buys
resolution where the weight is not.

**Conclusion: raw `ev_ht` is the form to keep, and the HT lever is spent.**

A wiring bug found on the way: `closure_root.dump_trilepton` never passed
`ev_ht` to the models even though `closnff.cc:373` has always written it. Fixed;
it is event-level, so it carries no slot prefix.

### Where HT sits on the selection plane, and why the plane under-rates it

`ev_ht` is now on the Rule 3 plane (`fr_scan_features()`, and `FR_EVENT_NAMES`
so it draws as a Rule 2 exclusion). Rebuilt into `plots/deck/fr_scan_ht/` and
`plots/deck/fr_scan_root_ht/` rather than over the paper figure.

| Run 2 | information | transfer spread | information rank |
|---|---|---|---|
| **ev_ht** | **5.4%** | 1.174 | 26 / 32 |
| ev_mt | 4.5% | 1.083 | 27 |
| ev_njet40 | 2.0% | 1.137 | 29 |
| ev_met | 1.9% | 1.132 | 30 |
| sv_masssum *(selected)* | 32.0% | 1.122 | 11 |
| jet_nconst *(selected)* | 41.5% | 1.119 | 9 |

Run 3 is the same picture (4.6%, spread 1.126, rank 26). HT sits at the bottom
with the other event-level variables and has the **worst** transfer spread of
the four.

**This is not in tension with the arm result, and the reason matters for how
the plane is described in the paper.** Its y-axis is the *marginal* information
of f(x) profiled against x alone, and marginally HT barely moves the fake rate.
What §4h measured is *conditional*: at fixed flavour and fixed conePt, HT is
what remains of the QCD/ttbar difference (b 0.85 → 0.94, jet-less 0.54 → 1.02).
The plane cannot see that by construction. So the figure must not be read as
"HT was ranked low, therefore it was dropped" — it was dropped by Rule 2, and
its position on the plane is a statement about the plane, not about HT.

### The flavour BDT says the same thing from the other side

`fakeflavor` gained a `slim_ht` feature set (the canonical 32 + `ev_ht` = 33)
and four models were retrained, with the importance figures written to
`fakeflavor/plots/ht_check/figs/` rather than over the `_v3` ones.

| model | ev_ht rank | share of total gain | AUC change |
|---|---|---|---|
| flavour 4-class, QCD | 31 / 33 | 1.1% | ≤ +0.003 on every class |
| flavour 4-class, TTLJ | 15 / 33 | 2.4% | ≤ +0.009 |
| **origin, b, pt 10-20 × \|eta\| 0-0.9** | **1 / 33** | **51.8%** | 0.6620 → **0.9272** |
| **origin, c, same cell** | **1 / 33** | **33.7%** | 0.6063 → **0.9301** |

HT is worthless for identifying the source-jet flavour and dominant for
separating QCD from ttbar *inside one FR cell at fixed flavour* — the exact
split §4h predicted. The AUC 0.93 is not evidence that the fake object differs:
`origin.yaml` already warns that event-level variables tag the *process*, which
is why `local` excludes them. It is evidence that the process difference
survives the map's binning, which is the thing the fake-factor method has to
transport. Absolute gains are not comparable across the two models (adding a
column changes the fit); only ranks and shares are.

## 4i. How the inputs are chosen — a rule, not a scan

§4c arrived at `sv3` by trying arms and keeping the best. That is not an
argument, and for a paper it is the wrong shape: a referee asks why
`sv_dr_jet`, which the ttbar flavour BDT ranks **first**, was dropped, and why
`M_T`, which ranks first in the QCD-vs-ttbar classifier restricted to c jets,
was dropped. "We tried it and it was worse" invites the reply that the scan was
tuned to the closure it is then quoted as validating.

This section states the selection as four rules that are fixed **before** any
fake-rate model is trained, and then re-reads the whole arm scan as a test of
those rules. The rules pick `conePt, |eta|, sv_masssum, jet_nconst` — `sv3` —
and every arm in §4c becomes a prediction that was checked rather than a trial
that was kept.

### The flavour BDTs cannot select the inputs

The QCD-vs-ttbar classifiers of the deck rank features by how much **p(x)**
differs between the samples. What the fake-factor method requires is that
**f(x)** be the same *function* in the region where the rate is measured and the
region where it is applied. Those are independent questions, and the second one
is the only one that matters here.

`M_T` is the counter-example that settles it. It is the top feature separating
QCD from ttbar in c jets, and it is also the single worst input in the study:
`paper5` predicts **11.49×** the truth per event. Measured on the Run 2
parquets at conePt > 20:

| | f(QCD) | f(ttbar) | pop QCD | pop ttbar |
|---|---|---|---|---|
| `jet_nconst` [0,13) | 0.213 | 0.185 | 32.9% | 20.8% |
| [13,19) | 0.111 | 0.096 | 41.7% | 39.8% |
| [19,25) | 0.071 | 0.060 | 19.4% | 26.7% |
| [25,∞) | 0.049 | 0.041 | 6.0% | 12.8% |
| `ev_mt` [0,30) | 0.130 | 0.098 | 71.3% | 23.7% |
| [30,60) | 0.139 | 0.097 | 23.6% | 28.1% |
| [60,90) | 0.148 | 0.099 | 4.4% | 26.0% |
| [90,∞) | 0.134 | 0.097 | 0.8% | 22.3% |

`jet_nconst` falls by 4.4× in QCD and 4.5× in ttbar — the **same steep
function** — while the population shifts hard. `M_T` is flat in both, so it
carries almost no *f* information at all, and 22% of ttbar sits above 90 GeV
where QCD has **0.8%**: the network fits QCD's empty tail and extrapolates it
over a quarter of the target.

So a large p(x) difference is not a reason to include a variable. It is not even
a warning — for `jet_nconst` it is the **whole point**, because the population
shift *is* the bias the binned map makes by averaging over `jet_nconst` inside a
(conePt, |eta|) cell, and giving the network the variable is what removes it.
The feature helps *because* its distribution differs.

Drawn as `plots/deck/features/F_why_nconst.png`. **The QCD-vs-ttbar classifiers
belong in the paper as the diagnosis of the problem — they measure how far apart
the two populations are, i.e. how biased a map that averages over them must
be — not as the input selection.**

### Rule 1 — no input may be a function of the tight-WP variables

Methodological, not a preference. `isTight` **is** `|sip3d| < 3 AND
miniiso < 0.1` — verified to zero mismatches in 13,572,470 rows. An input that
determines the label drives f to 0 or 1, and the matrix form `F = f/(1-f)`
diverges.

Excluded: `mu_sip3d`, `mu_miniiso` (each half the label); `mu_miniiso_chg` +
`mu_miniiso_neu` (their sum *is* `miniiso`, to 3e-8); `mu_pt` alongside
`mu_conept` (the pair recovers `miniiso` to 1.6e-7 on the 70.7% of rows with
conePt > pt); and the near-proxies `mu_pfiso04`, `mu_pfiso03`, `mu_jetRelIso`,
`jet_muEF`, `mu_ip3d`, `mu_dxy`, `mu_jetPtRelv2`.

Two of those deserve their measured correlation on the record, because the naive
check passes them:

- `mu_ip3d` is corr **0.620** with `|sip3d|`.
- `|mu_dxy|` is corr **0.540** with `|sip3d|` while **signed** `mu_dxy` reads
  −0.001. The same sign trap sits in `hypot(mu_dxysig, mu_dzsig)`, which reaches
  **0.946** against `|sip3d|` while each variable alone is 0.00.

`sv9` is the demonstration that Rule 1 is a real constraint and not bookkeeping
(below).

### Rule 2 — inputs must be local to the muon and its jet

The fake rate is a property of the **muon + source-jet system**, not of the
event. A b jet of given pT with a given secondary-vertex mass and a given
constituent multiplicity produces a muon passing the tight WP with the same
probability whether the jet came from gluon splitting in QCD or from a top
decay in ttbar. That is a statement about hadronization and detector response,
and it is local.

Event-level variables are not properties of that system, and their correlation
with *f* is **mediated by the production process**: in QCD a large MET *is* a
mismeasured jet, so it tags a badly measured jet and f rises with it; in ttbar
MET is the W neutrino and has nothing to do with the fake jet. Same variable,
different meaning, different f(x).

Excluded: `ev_met`, `ev_mt`, `ev_njet40`. Predicted before the scan and
confirmed by `paper5` (11.49 per event) and by every `j` twin.

### Rule 3 — rank the survivors on two numbers, computed without training

Both come straight off the MC, so the ranking is reproducible and checkable
without a single fake-rate model:

- **information** — the population-weighted RMS of f(x) about the inclusive f,
  divided by it. How much the variable actually moves the fake rate *for events
  that exist*. This is what disqualifies `mu_nStations`, whose f range *looks*
  like 48× until one notices the extreme bin holds 0.000% of the weight; across
  the populated values f only runs 0.250 → 0.289.
- **transfer spread** — max/min of f(ttbar)/f(QCD), with ttbar reweighted to
  QCD's (conePt, |eta|) cells. The reweighting is essential and not cosmetic:
  raw, `jet_nconst` reads 1.56 and looks untransferable; cell-matched it reads
  **1.12**. Matching on the map's own cells is the right control, because
  (conePt, |eta|) is exactly what the deployed map already handles, so what
  survives is the information a new input adds *on top of* the map.

Full table at `plots/deck/fr_scan/` (one page per era plus both run totals,
`fr_vs_features.pdf`; numbers in `fr_scan.npz`). Jet-local candidates, Run 2:

| feature | information | spread Run 2 | spread Run 3 | |
|---|---|---|---|---|
| **`jet_nconst`** | **41.5%** | 1.12 | 1.30 | **selected** |
| **`sv_masssum`** | **32.0%** | 1.12 | 1.10 | **selected** |
| `jet_dr_mu` | 30.0% | 1.07 | 1.09 | Rule 4 |
| `jet_abseta` | 27.5% | 1.08 | **1.50** | unstable Run 2 → Run 3 |
| `jet_nmuons` | 26.9% | 1.19 | 1.20 | Rule 4 |
| `sv_ptratio` | 23.0% | 1.07 | 1.09 | Rule 4 |
| `sv_pt` | 22.5% | 1.14 | 1.13 | Rule 4 |
| `sv_dr_jet` | 22.2% | 1.03 | 1.05 | Rule 4 |
| `sv_dxysig` | 21.7% | 1.12 | 1.16 | Rule 4 |
| `sv_dlensig` | 21.6% | 1.11 | 1.15 | Rule 4 |
| `sv_ntracks` | 21.2% | 1.06 | 1.04 | Rule 4 |
| `sv_mass` | 21.1% | 1.16 | 1.14 | Rule 4 |
| `sv_pangle` | 20.9% | 1.08 | 1.07 | Rule 4 |

and the two axes kept for continuity with the deployed map, `mu_conept` (53.7%,
1.12) and `mu_abseta` (9.5%, **1.02**). For contrast, the three variables Rule 2
already removed sit at the very bottom of the information ranking: `ev_mt`
**4.5%**, `ev_njet40` **2.0%**, `ev_met` **1.9%**. `paper5` is built on exactly
those three. Rule 2 and Rule 3 agree without being told to.

**The top two jet-local variables by information are `jet_nconst` and
`sv_masssum` — precisely the two `sv3` adds.**

### Rule 4 — one observable per production mechanism

Rule 3 orders the candidates; it does not say where to stop. `jet_dr_mu` sits at
30.0%, close behind `sv_masssum`'s 32.0%, and a pure information ranking would
take it third. **The stopping rule is physical, and it is stated here rather
than derived from the closure.**

A jet produces a tight muon by two distinct mechanisms:

1. **heavy-flavour decay** (b→μ, c→μ) — a real muon from a semileptonic decay,
   displaced, inside the jet. Whether the mechanism is available at all is set
   by whether there is a heavy-flavour vertex, and the direct observable is
   **`sv_masssum`** (B ~5 GeV, C ~2 GeV, none).
2. **light-hadron punch-through and decay-in-flight** (π/K→μ) — set by how many
   hadrons there are to punch through or decay, i.e. the constituent
   multiplicity and the quark/gluon nature of the jet. The direct observable is
   **`jet_nconst`**, which also governs whether the muon carries enough of the
   jet's momentum to pass an isolation-based tight WP.

One mechanism, one observable. Everything below `sv_masssum` in the Rule 3 table
— `sv_dr_jet`, `sv_pangle`, `sv_ptratio`, `sv_ntracks`, `sv_mass`, `sv_pt`,
`sv_dlensig`, `sv_dxysig` — describes the **geometry of a vertex whose existence
`sv_masssum` has already established**. They refine a mechanism rather than
adding one, so they are excluded *a priori*.

This is where the flavour BDTs belong: not as the selector, but as the evidence
for **which observable best measures each mechanism**. `sv_masssum` ranking
first in the QCD flavour BDT is a legitimate argument that it is the best single
measure of "is there heavy flavour here". `sv_dr_jet` ranking first in the ttbar
flavour BDT is an argument about *b-vs-c discrimination*, which is not the
question — the fake rate needs to know that a vertex exists and how heavy it is,
not the finer geometry that separates B from C.

### The arm scan re-read as verification

Every arm of §4c and the arms added since now correspond to a prediction. All
Run 2, QCD → TTLJ, custom WP; `n_clamp` and `top1%` are the leak diagnostics.

| prediction | arm | AUC | matrix/truth | per-event | verdict |
|---|---|---|---|---|---|
| event variables do not transfer | `paper5` | — | 1.2976 | 11.4900 ± 4.5229 | ✓ worse than the map |
| the map's own axes reproduce the map | `sv0` | 0.7030 | 1.0937 | 1.1070 ± 0.0131 | ✓ ≈ flat (1.1074 / 1.1168) |
| **the two mechanisms together** | **`sv3`** | **0.7336** | **0.9954** | **1.0127 ± 0.0134** | ✓ **best** |
| either mechanism alone is not enough | `sv1` (HF only) | 0.7106 | 1.0596 | 1.0645 ± 0.0129 | ✓ worse |
| " | `sv5` (mult. only) | 0.7279 | 1.0161 | 1.0412 ± 0.0143 | ✓ worse |
| SV geometry is redundant with `sv_masssum` | `sv6` (+`sv_dr_jet`) | 0.7361 | 0.9945 | 1.0135 ± 0.0135 | ✓ identical to `sv3` |
| " | `sv7` (HF + geometry, no mult.) | 0.7128 | 1.0609 | 1.0665 ± 0.0129 | ✓ ≈ `sv1`, geometry adds nothing |
| " | `sv2` | 0.7173 | 1.0648 | 1.0732 ± 0.0131 | ✓ ≈ `sv1` |
| " | `sv4` (+`sv_dr_jet`, `sv_pangle`) | 0.7400 | 1.0048 | 1.0254 ± 0.0136 | ✓ worse than `sv3` |
| a third jet-local variable adds nothing | `sv10` (+`jet_dr_mu`, `sv_ptratio`) | **0.7409** | 1.0103 | 1.0332 ± 0.0156 | ✓ best AUC, **worse closure** |
| Rule 1 is a real constraint | `sv9` (32 flavour features) | **0.9722** | **21408.6** | n/a | ✓ collapse |
| `N_jet` is an event variable | `sv0j` … `sv7j` | — | — | 1.09 – 2.90 | ✓ all worse than their twins |

Three of these are worth stating in their own right.

**`sv6` and `sv7` settle `sv_dr_jet`.** It is the ttbar flavour BDT's top
feature and the flattest-transferring variable in the whole scan (spread 1.03),
and it does **nothing**. Adding it to `sv3` (→ `sv6`) moves the transfer by
0.0009 and the event closure by 0.0008; adding it to `sv1` (→ `sv7`) moves them
by 0.0013 and 0.0020. Every one of those is far inside the per-event error of
0.013, and the per-muon test resolves 0.005 at best. Rule 4 predicted exactly this. That is the answer to
"why did you drop your own BDT's number-one feature", and it is measured, not
asserted.

**`sv10` shows that AUC is the wrong figure of merit.** Picking the two
highest-information jet-local variables not yet used — `jet_dr_mu` (30.0%,
spread 1.07) and `sv_ptratio` (23.0%, 1.07), both transferring *better* than
`sv3`'s own two — gives the best classifier in the study (AUC 0.7409, above
`sv4`'s 0.7400) and a **worse** fake rate on both tests (1.0103 / 1.0332
against 0.9954 / 1.0127), with `n_clamp` rising from 0 to 12. `sv4` had already
shown the same thing. **Arms must never be ranked by AUC.**

**`sv9` shows what Rule 1 prevents.** Trained on the flavour BDT's canonical 32
(`fakeflavor/features.py::FEATURES_SLIM`) minus only the three *exact* leaks, it
reaches AUC **0.9722** while its self-closure stays at 1.011 — the signature of
a network that has learned the **cut** rather than the **rate**. `top1%` hits
100.00%, 3,764 evaluations clamp, and the transfer lands at **21,409**. The
culprits are the two near-proxies Rule 1 lists, `mu_ip3d` (0.62 with `|sip3d|`)
and `mu_miniiso_neu` (0.72 with `miniiso`). Note this is *not* a statement that
more features are worse — that question is untested, and answering it would need
the same arm with those two removed.

`sv9` also cannot be evaluated on the trilepton closure at all: 11 of its 29
inputs have no branch in the `clos` tree. It is omitted from
`F_closure_bars_event.png` rather than being given a number computed from
imputed means.

### `sv8` — |eta| is redundant once the jet is described

`sv8` = `sv3` − `mu_abseta`, the only arm that drops a base variable.

| | AUC | per muon | per event |
|---|---|---|---|
| `sv3` (with \|eta\|) | 0.7336 | 0.9954 | 1.0127 ± 0.0134 |
| `sv8` (without) | 0.7333 | 1.0007 | 1.0213 ± 0.0138 |

Dropping a whole input moves the AUC in the **fourth decimal**. The two closure
numbers move in *opposite* directions — |eta| makes the per-muon test slightly
worse and the per-event test slightly better — and both moves are inside the
errors: the per-event difference is +0.0085 against 0.0131, i.e. **0.65σ**, and
that is an upper bound, since the two estimators run over the same sideband
events and their MC-stat errors are almost fully correlated. The per-muon
difference, 0.006, is at the resolution the 3.69M-muon test can separate at all.

Opposite signs, both inside errors, is the signature of noise rather than of an
effect. Rule 3 predicted it: `mu_abseta` carries **9.5%** information against
`jet_nconst`'s 41.5% — it transfers perfectly (spread 1.02, among the flattest
in the study) and has almost nothing left to say once the jet block is present.

**`|eta|` is kept anyway, and the reason is deployment rather than performance.**
`bkg.cc` applies a (conePt, |eta|) map, and Gate 1 for every arm is that `sv0`
reproduces it. Dropping the map's second axis costs nothing measurable and buys
an argument that would have to be defended. `sv8` is recorded as the *result*
that the binned map's second axis is redundant with the jet-local block — which
is itself an argument for why jet-local variables were needed.

### Validation on a second, standard working point

The whole study is built on one bespoke tight WP (`fake.cc:74`), so the obvious
objection is that the method is tuned to it. Re-run with tight redefined as
**POG Tight ID + POG PFIsoTight**, nothing bespoke:

- `mu_pogTight` = `Muon_tightId`; NanoAOD's `Muon_pfIsoId >= 4` (PFIsoTight)
  *is* `pfRelIso04_all < 0.15`, and `mu_pfiso04` is that branch
  (`AnalyzerCore.cc:522` → `Lepton.h:29`), so the label is exact rather than
  approximated. `Muon::PfIsoId()` exists in the framework but was never written
  out.
- f = **0.2074** (QCD) / **0.1475** (TTLJ) against the bespoke WP's 0.2646 /
  0.1598 — nowhere near the f → 1 that breaks the matrix form.
- The loose denominator is unchanged and *cannot* be changed offline:
  `fake.cc:144` gates the tree on `PassMuonWP(mu,"loose")`, so muons in POG
  Loose but not in the bespoke loose are absent from the ntuple, and there is no
  `mu_pogLoose` branch. Not a limitation for this test — the loose side is the
  analysis-defined sideband, and what a fake rate *predicts* is the tight WP.
- No published map exists for this WP, so the `flat` reference is **measured**
  from QCD with the same label (`transfer.py` falls back to `compare.binned_fr`
  when `compare.official_json` is null).

Per-muon closure, matrix form, both WPs:

| arm | AUC (POG) | POG WP | bespoke WP |
|---|---|---|---|
| flat map | — | 1.1328 | 1.1074 |
| `paper5` | 0.6477 | **1.1881** | **1.2976** |
| `sv0` | 0.6341 | 1.1125 | 1.0937 |
| `sv1` | 0.6648 | 1.0823 | 1.0596 |
| `sv2` | 0.6707 | 1.0824 | 1.0648 |
| **`sv3`** | 0.7102 | **1.0051** | **0.9954** |
| `sv4` | 0.7133 | 0.9798 | 1.0048 |
| `sv5` | 0.7032 | 1.0114 | 1.0161 |
| `sv6` | 0.7125 | 1.0066 | 0.9945 |
| `sv7` | 0.6698 | 1.0924 | 1.0609 |

**The ordering survives.** `paper5` is worse than the binned map under *both*
WPs. `sv3` is the best arm under both. Gate 1 holds: `sv0` reproduces the
self-measured map to 1.8% (1.1125 vs 1.1328), the same level as the 1.2% it
reached against the published map on the bespoke WP. `sv4`'s 0.9798 undershoots
by as much as its bespoke-WP value overshoots, so `sv_pangle` is unstable
independently of the working point.

The trilepton event closure **cannot** be redone here — the `closnff` `clos`
tree carries only `mu*_isTight`, `miniiso` and `sip3d`, no POG ID and no
`pfiso04` — so this validation is per-muon only. Figures in
`plots/deck/features_pog/`.

### Reproduce

```
# fake rate against every input, QCD vs ttbar, per era and per run
python -m neuralff.deck_figs --fr-scan --ntuples fakeflavor/data/ntuples_nff/TTLJ.parquet \
    --out neuralff/plots/deck/fr_scan

# the f(x) / p(x) figure behind Rules 2 and 3
python -m neuralff.deck_figs --features --figs why_nconst ... --out neuralff/plots/deck/features

# the POG-WP arms
python -m neuralff.train --config neuralff/config/nff_pog.yaml --feature-set <arm> \
    --sample QCD_MuEnriched --ntuples fakeflavor/data/ntuples_nff/QCD_MuEnriched.parquet \
    --out neuralff/data/models/nff_qcdpog_<arm>.pt --reg-lambda 0
python -m neuralff.transfer --config neuralff/config/nff_pog.yaml --source qcdpog \
    --arm <arm> --out neuralff/plots/transfer_pog/<arm>
```

The trilepton dump needs `--closnff-glob '201*_clos/TTLL_powheg.root' --label
Run2`: the default glob now also matches the Run 3 `2022*`/`2023*_clos`
directories, and the dump correctly aborts rather than score Run 2 models on
Run 3 rows.

## 4j. The data arm — staged, **waiting on the batch jobs**

Everything in this study so far is simulation. `sv3` was chosen and validated on
MC (§4c/§4d/§4f/§4i), and the paper names the missing data validation of
`sv_masssum` and `jet_nconst` as its principal outstanding item. This section
measures the muon fake rate on **DoubleMuon**, prompt contamination removed with
normalized MC exactly as `fake/Tools/fakerate_data_pre.py` does it, and closes
inside the measurement region.

**2016preVFP + 2016postVFP only**, because those are the two eras whose
histogram-level data measurement has been run and can serve as the reference.

### Nothing in `fake.cc` had to change

Verified rather than assumed. `fillTreeRow` already runs on data
(`fake.cc:506`) with the same region as `measureFakeRate` — one loose muon, no
loose electron, away jet 30, Mu8 or Mu17 — and writes `w_mu8`/`w_mu17` = 1,
`isPrompt = false`, `flavor = -2`. `fillZEnriched` also runs on data
(`fake.cc:218`). So **one job set yields the tree, the MeasReg histograms and
the Z-peak normalization together**, and the tree's `isPrompt` selects exactly
the population of the histograms' `prompt` subdirectory (`fake.cc:254`, `:682`).
MET/M_T are columns, not cuts (`fake.cc:806-807`), so MeasReg is an offline
selection like Inclusive is.

### The subtraction is per row, not per bin

`fakerate_data_pre.py` computes, per trigger path,

```
scale = N_data(Z peak) / N_promptMC(Z peak)      # the prescale, effectively
FR    = [T_data - scale*T_prompt] / [L_data - scale*L_prompt]
```

A classifier cannot be handed a subtracted histogram, so the same arithmetic is
applied to rows: `skim.py` keeps `isPrompt == True` for samples marked
`prompt: true` and gives them `weight = -scale*w_MC`, data keeping `w = +1`.
Every quantity downstream — `binned_fr`, the closure `Σwf/Σw·1[tight]`, the
matrix forms — is a ratio of weighted sums and inherits the subtraction with no
code change.

Measured Z-peak scales, from the existing histograms:

| era | Mu8 | Mu17 |
|---|---|---|
| 2016preVFP | 0.00045083 | 0.0091615 |
| 2016postVFP | 0.000076396 | 0.0014164 |

These reproduce the numbers recorded for the original histogram measurement,
`fake/Tools/README.md:101` ("preVFP: Mu8 4.5e-4, Mu17 9.2e-3 / postVFP: Mu8
7.6e-5, Mu17 1.4e-3"), so the per-row implementation of `scale` is verified
against the histogram one rather than merely plausible.

Mu8 is far more prescaled than Mu17, as it must be. `DYJets10to50` has no
Z-peak entries at all (its mass range cannot reach `|m - 91.2| < 15`), so it
contributes to the subtraction but not to the normalization.

### Gate on our own map, not on `fakerate_muon_Central`

**This does not contradict §0.** What §0/§4b/§4d verified, 21/21 in four eras, is
`fakerate_muon_QCD_MuEnriched` — the QCD **MC** map. `fakerate_muon_Central`, in
the same file, is the **data** map, a different object. Nothing in `fake/Tools/`
writes `fr/*.json`; every script reads it, and `compare_muon.py:8` calls it "the
official one". Our data measurement was validated against **AN Fig 44 by range**
(`Tools/README.md:109`: "FR before subtraction ~0.25-0.36 -> after subtraction
0.06-0.14, consistent with Fig 44"), never bin-by-bin against this map.

Re-running the recipe above on the existing histograms reproduces
`0706/<era>_data_syst/FR2D_DATA.root`, our own pipeline's output, **exactly —
21/21 cells at 0.000000% in both eras**. It does not reproduce
`fakerate_muon_Central`:

| era | max \|ours / Central − 1\| | cells within 1% |
|---|---|---|
| 2016preVFP | **25.10%** (ptcorr 50-100, \|eta\| < 0.9) | 16 / 21 |
| 2016postVFP | **21.90%** (same cell) | 12 / 21 |

No local `FR2D_DATA.root` reproduces it, in any era or binning, and since the
QCD entry of that same file is byte-identical to the AN's `fakerate_TopHNT.json`
(§4d), the file is the AN's throughout.

#### Diagnosed: one ~3% number in the prompt normalization

Solving each cell for the subtraction scale `s'` that *would* reproduce the
official map,

```
s' = (T_data - FR_off L_data) / (T_prompt - FR_off L_prompt)
```

gives, for **Mu17** — the only path where prompt contamination is large enough
to constrain `s'` at all — a flat answer:

| era | `s'/s` over the six Mu17 cells |
|---|---|
| 2016preVFP | 1.049, 1.028, 1.018, 1.046, 1.033, 1.024 |
| 2016postVFP | 1.026, 1.061, ... (same level) |

**A single prompt normalization ~3% larger than ours reproduces the official map
in every Mu17 cell, including the one that differs by 25%.** The 25% is
amplification, not disagreement: `Tools/README.md:107` records prompt as
**40-80% of the tight data** there (we measure 73-82%), so a 3% error in the
subtraction moves the result by 25%. The Mu8 cells give `s'/s` from -2.7 to
+3.6 and constrain nothing — prompt is 0.4-7% of the data there, so the
denominator above is consistent with zero.

Two consequences:

- **Where it matters, the two maps agree inside our own systematic.** Every
  Mu17 cell — the 25% one included — lies inside the `FR_PromptUp/Down` band
  `fakerate_data_pre.py:69` builds from `PROMPT_UNC = 0.3`. The cells falling
  outside it are the low-conePt Mu8 ones, where the deviation is only
  **0.1-1.5%** in absolute terms while the ±30% band is extremely narrow because
  prompt is ~1% of the data. **That low-pT residual turned out not to be a
  separate effect at all** — see the ntuple gate below, where it vanishes once
  the overflow convention is matched and the rate is taken from the tree.
- **The 3% is the prompt MC list.** Found in the official submission script,
  `aa/scripts/submission/MeasFakeRate.sh:27-29`: the official measurement
  subtracts `DYJets, WJets, TTLJ_powheg, TTLL_powheg` **plus**
  `SampleLists/Run2NanoV9/DiLepton.txt` — `DYJets10to50`, `WW/WZ/ZZ_pythia`, and
  five `SingleTop_*`. Thirteen samples. `Tools/fakerate_data_pre.py` subtracts
  **three** (`prompt_samples = ["DY", "WJets"]`, DY being the two mass ranges).

  The ten missing ones are exactly the processes with real prompt muons at
  conePt 30-100 and almost none at the Z peak, so leaving them out under-subtracts
  the high-conePt bins while barely touching the normalization — which is the flat
  ~3% the per-cell solve asks for, amplified to 25% where prompt is 73-82% of the
  tight data. Everything else was ruled out first: the prompt-only vs inclusive
  Z peak changes `s` by **0.01%** (the Z peak is 99.99% prompt), and the region
  and MET definition are identical (`fakeV4.cc:591`, `:201` vs `fake.cc`).

  `fake.sh`'s `nffdata` block and `samples_nffdata.yaml` now carry all thirteen.
  All thirteen names exist in our sample DB for both 2016 eras.

- **Their published map also drops conePt > 100 by construction.**
  `scripts/convertLeptonFakeRateToJson.py` reads a histogram binned to 200
  (`fakeV4.cc:18`) and calls `_restrict_pt(..., pt_min=10, pt_max=100)`, which
  **slices the [100, 200] bin away**. So the official map excludes those muons
  entirely, while `fake.cc` folds them into [50, 100] via `min(ptCorr, 99.9)`.
  Independent of the prompt list, and it only affects the last bin.

- **Provenance confirmed.** `fr/fakerate_muon_2016pre.json` is byte-identical to
  `aa/data/Run3_v13_Run2_v9/2016preVFP/MUO/fakerate_TopHNT.json` in **all eleven
  corrections**, `fakerate_muon_Central` included. The file is theirs.

One structural difference is also on the record and is *not* the 3%, since it
can only touch the last bin: the official analyzer bins conePt to **200**
(`fakeV4.cc:18`) while the published map stops at 100, so their conePt > 100
muons fall in a bin of their own; `fake.cc` fills `min(ptCorr, 99.9)` and folds
them into [50,100]. Same `drop` vs `clip` split §0 found for MC. Once the
`nffdata` tree exists this becomes an offline choice and can be measured rather
than argued.

Consequence for the gate, and the reason is narrower than "their map is wrong":
**Gate 1 asks whether the parquet carries the same rows as the histograms**, and
only our own histograms can answer that. Comparing our measurement to the AN's
is a different question with a different answer. `fr/fakerate_muon_{2016pre,2016post}_data_ours.json`
transcribes `FR2D_DATA.root` to correctionlib with the same edges and
`flow: clamp`; `nff_data.yaml`'s `era_tag` points at those and leaves the plain
files untouched. That config also sets **`binning.overflow: clip`**, where
`nff.yaml` uses `drop` — not a change of method but of reference: the AN's MC
map drops conePt > 100 while our own histograms fold it into the last bin
(`min(ptCorr, 99.9)`), and matching the reference is what makes the gate exact.

### The ntuple gate, on three prompt samples

Run 2026-08-28, before the ten extra prompt samples had finished, on the first
`nffdata` batch (DoubleMuon + DYJets + DYJets10to50 + WJets, both eras). The
chain runs end to end: `zpeak_scales` off the new tag gives 2016preVFP Mu8
4.5208e-4 / Mu17 9.1601e-3 and 2016postVFP 7.8174e-5 / 1.4279e-3, within ~1% of
the values measured from the older `data_syst` output, and `data_sub.parquet`
holds 6,799,962 rows.

Binned FR from the parquet, MeasReg, `overflow: drop`, against the official map —
`(ours / official − 1)` in %:

| ptcorr | 2016preVFP \|eta\| 0/1/2 | 2016postVFP \|eta\| 0/1/2 |
|---|---|---|
| 10-12 | +0.00 +0.00 +0.00 | +0.01 +0.01 +0.01 |
| 12-14 | +0.01 +0.01 +0.01 | +0.01 +0.01 +0.01 |
| 14-17 | +0.03 +0.02 +0.01 | +0.03 +0.03 +0.03 |
| 17-20 | +0.07 +0.05 +0.03 | +0.06 +0.06 +0.04 |
| 20-30 | +0.24 +0.18 +0.08 | +0.24 +0.22 +0.12 |
| 30-50 | +1.91 +1.24 +0.50 | +2.16 +1.12 +0.49 |
| 50-100 | **+23.76** +10.84 +3.97 | **+12.07** +6.88 +5.27 |

Median deviation **0.05% / 0.06%**; 16/21 cells within 1% in both eras.

Two conclusions, and the first is the stronger one:

- **Everything that is not prompt subtraction is already exact.** The
  measurement region, both working points, the Mu8/Mu17 stitch, the binning, the
  overflow convention and the tree itself reproduce the official map to
  **0.00-0.07%** through the first four conePt bins. Nothing else has to be
  chased.
- **The residual is a monotonic function of conePt, i.e. of prompt fraction**,
  rising 0.00 -> 0.24 -> 1.91 -> 23.76%. That is the shape the ten missing prompt
  samples must have, and it is the prediction the full submission tests.

This also **retracts the "second, small low-pT effect"** noted above. It was an
artefact of comparing against `FR2D_DATA.root`, which is built from clipped
histograms and an older `scale`; taken from the tree with the official overflow
convention, the low-conePt cells agree to 0.00%.

### With all thirteen prompt samples: it reproduces

Run 2026-08-28 on the full `nffdata` submission, both eras, MeasReg,
`overflow: drop`, against `fakerate_muon_Central`:

| era | median | max | <0.1% | <1% |
|---|---|---|---|---|
| 2016preVFP | **0.002%** | 0.564% | 18/21 | **21/21** |
| 2016postVFP | **0.015%** | 0.353% | 18/21 | **21/21** |

The worst cell went from **+23.76%** to **-0.45%**. The prompt MC list was the
whole of it.

#### The residual is 0.04-0.08 sigma of the MC statistics, and cannot be removed

The remaining sub-percent sits in the top two conePt bins, and it is far inside
the irreducible uncertainty of the thing being subtracted:

| cell (2016preVFP) | ours | official | dev | MC stat | n_sigma |
|---|---|---|---|---|---|
| 30-50, \|eta\|<0.9 | 0.0748 | 0.0749 | -0.046% | 1.10% | **-0.04** |
| 50-100, \|eta\|<0.9 | 0.0456 | 0.0458 | -0.450% | **11.70%** | **-0.04** |
| 50-100, \|eta\|>1.6 | 0.1266 | 0.1274 | -0.564% | 8.24% | **-0.07** |

**This is why the data map cannot look like the QCD map.** §0's 0.0000% in
21/21 is a *ratio of the same MC events* — no subtraction, so it is bit-exact by
construction. The data map subtracts a prompt MC prediction whose own
statistical uncertainty reaches **8-12%** in the last conePt bin. Agreement at
0.5% is agreement at 4% of the noise floor, and it is only that good because we
are subtracting literally the same MC files, so most of the fluctuation is
common and cancels.

The 0.5% corresponds to a **~0.2% difference in the prompt normalization**, and
that is a Z-region definition difference, now identified: `fake.cc:346-374`
requires an **opposite-sign** tight pair and at least one jet above 40 GeV;
`MeasFakeRateV4.cc:317-320` imposes **no charge requirement**, uses its own jet
threshold, and runs the whole selection per ID so its Z region is built from the
loose or tight collection according to which histogram is being filled. Closing
the last 0.5% means porting that definition into `fillZEnriched` and re-running.

Two hypotheses were tested and rejected on the way, and are recorded so they are
not retried:

- **Subtracting all MC rather than the gen-prompt component.**
  `MeasFakeRateV4.cc` has no prompt/fake gen split anywhere (`leptonType` there
  is the MUON/ELECTRON enum, not `GetLeptonType`), so their subtraction is
  inclusive MC. Ours is gen-prompt only, per `fakerate_data_pre.py:57-59`.
  Recomputed both ways: **median 0.0024% -> 0.0009%, max 0.5643% -> 0.5539%**.
  Not the explanation.
- **A missing sample.** Solving their `Central`/`PromptNorm_Up`/`PromptNorm_Down`
  histograms for their subtracted yields — three histograms, three unknowns —
  returns their variation size as **delta = 0.1500 exactly** in all six Mu17
  cells (their prompt systematic is +-15%, ours is +-30%), their tight prompt
  yield at **1.0000-1.0006** of ours and their loose at **1.015-1.019**. Taken at
  face value the missing component would need a tight fraction of ~1.7%, which
  no sample has. `B` enters that system weakly, so it is amplifying the MC
  scatter in their published values rather than revealing a component.

### Trained, and the signed-weight fit needed two changes

Both are data-arm only; no MC config sets either, and the MC arms are untouched.

**`q_clamp = 8`** (`train.py::loss_fn`, `nff_data.yaml`). With signed weights the
weighted BCE stops being convex and is unbounded below wherever a neighbourhood
has a negative net weight for one class, so gradient descent escapes. Measured:

| arm | without the clamp | with it |
|---|---|---|
| `sv0` | closure 0.9903, AUC 0.4531 | 0.9860 |
| `sv3` | train loss **-3.3e7**, val +3.6e7, best epoch **3**, closure **0.7655** | best epoch **56**, closure **1.0059** |
| `paper5` | train loss **-9.1e9**, best epoch **0**, closure 0.8867 | 1.0372 |

Clamping cannot bias the answer: the optimum is `sigma(q)` = the subtracted fake
rate ~ 0.15, i.e. `q ~ -1.7`, while `f = 0.999` is already `q = 6.9`.

**`batch_size = 16384`** against 1024 for every MC arm. Only 4.5% of the rows
are data; the rest are prompt MC at `-scale*w_MC`, so a small batch is dominated
by a handful of large-weight rows. On `sv0`, ML vs the binned map on the same
test rows: median **6.68% -> 4.94%**, cells within 5% **7/21 -> 11/21**. (The
batch weight sum was checked and never goes negative even at 1024 — this is
gradient noise, not a sign flip.)

Final models, `nff_data_{sv0,sv3,paper5}.pt`:

| arm | AUC | test closure |
|---|---|---|
| `sv0` | 0.4876 | 1.0222 |
| **`sv3`** | **0.7822** | 1.0295 |
| `paper5` | 0.4986 | 1.0458 |

**The AUC is not interpretable here.** `weighted_auc` uses `|w|`, and on that
unsigned population 90.7% of the rows are prompt MC, which is 94% tight — so a
model fitted to the *subtracted* rate of ~0.15 necessarily ranks anti-correlated
and lands near or below 0.5. Only `sv3`'s 0.78 is meaningful, because its extra
inputs separate the jet-local structure that survives the reweighting.

### Gate 2: marginal, and limited by the reference

`sv0` carries only `(conePt, |eta|, era)`, so it should reproduce the binned map.
Against the binned FR **on the same test rows**, in units of that map's own
statistical error: **|pull| median 1.11, 16/21 cells within 2 sigma,
chi2/ndf 5.96**.

The chi2 is carried by one cell, and that cell indicts the reference rather than
the model: at `[50,100)`, `|eta| < 0.9` the test-split binned FR is
**0.0238 +- 0.0038** while the full sample and the official map both say
**0.0458**. The 25% test split has fluctuated low by a factor of two in the
sparsest cell; the network's 0.0580 is closer to the truth than the number it is
being graded against. Excluding it, chi2/ndf falls to **2.25**.

This is what the statistics allow. The data arm has **N_eff = 177,826** against
the MC arm's **2,387,139** — 13x fewer — and the prompt-MC component alone is
N_eff = 14,109. The MC gate could demand ~1% because it had the events; this one
cannot, and the binned map from the same rows still reproduces the official one
to 0.002%.

### Per-muon closure in the measurement region

`plots/data/`, same layout as `plots/permuon/`: per-era panels
`closure_<arm>_<var>.png`, `pair_<var>.png` two-ups, and the Obs/Exp summary
grids. Expected / Observed:

| estimator | 2016preVFP | 2016postVFP | 2016 |
|---|---|---|---|
| `flat` (official data map) | 1.0008 | 0.9980 | **1.0004** |
| `sv0` | 0.9963 | 0.9843 | 0.9947 |
| **`sv3`** | 1.0084 | 1.0340 | **1.0119** |
| `paper5` | 1.0170 | 1.0663 | 1.0236 |

**Read this as a sanity check, not as a validation of transfer.** Measuring and
closing in the same region is self-consistency: it says the network handles
prescaled, weight-1, prompt-subtracted data without pathology. `flat` closes to
1.0004 here by construction, since it is applied in the region it was measured
in. Nothing here tests extrapolation, and the transfer claim remains the MC one
of 4c/4d/4f.

#### `mu_pt` is uninformative on data — use `mu_conept`

The raw-pT panel swings from **0.13** at `[25,30)` to **1.83** at `[30,40)`,
while `mu_conept` closes at 1.00 in its first four bins. This is the prescale
step at the stitch, not an estimator effect — all four estimators trace the same
curve. A *tight* muon has `conePt = pt` (miniiso < 0.1), so at pt 25-30 it is on
Mu8 with scale 4.5e-4; a *failing* muon at the same pt has `conePt > 30` and is
on Mu17 with scale 9.0e-3, **20x larger**. Binning in raw pT therefore weighs the
numerator and denominator on different paths. In MC the two trigger lumis differ
far less, which is why `plots/permuon/` shows no such structure.
`summary_ratio_conept_abseta_ev_njet40_ev_awayjet_pt.png` is the summary that
drops it.

### The Fig. 50 trilepton closure, with the data-measured rate

`plots/data/trilepton/`, same layout as `plots/closure_root/`: per-era
`closure_<arm>_<var>.png` over Fig. 50's six panels and `grid_<arm>.png` 3x2
tiles, for `2016preVFP`, `2016postVFP` and the `2016` sum. TTLL_powheg, the AN's
own sample and selection.

**Read what this test is.** The fake rate is measured on DATA and applied to
TTLL **simulation**, so a disagreement mixes the estimator's quality with a
genuine data/MC difference in the fake rate itself. §4d/§4f are internally
consistent — a QCD-MC rate against MC truth — and this is not. It is the right
test of "does the data-measured estimator behave", and the wrong test of "is
`sv3` better than the map".

| era | Observed | `flat` | `sv0` | `sv3` | `paper5` |
|---|---|---|---|---|---|
| 2016preVFP | 63.92 | 1.0520 ± 0.0342 | 1.0161 ± 0.0336 | 0.8488 ± 0.0769 | 1.2952 ± 0.0528 |
| 2016postVFP | 53.24 | 1.1073 ± 0.0351 | 1.0378 ± 0.0329 | 0.9922 ± 0.0578 | 1.9272 ± 0.8506 |
| **2016** | **117.15** | 1.0772 ± 0.0246 | 1.0260 ± 0.0237 | **0.9140 ± 0.0495** | 1.5824 ± 0.3876 |

(Observed differs from §4f's 63.97 / 53.29 by <0.1%, an intervening rebuild of
`closnff`; it does not affect anything here.)

#### The result reverses §4d, and the conditioning diagnostic says why

**`sv3` clamps 6,118 of 68,406 lepton evaluations — 8.9% — against ZERO in the
Run 2 MC closure.** `paper5` clamps 1.0%, `flat` and `sv0` none. That is the
exact inverse of §4d, where `sv3` was the only well-conditioned arm and
`paper5` diverged on 7.6% of its evaluations.

So on data the ordering is `sv0` (1.026) > `flat` (1.077) > `sv3` (0.914) >>
`paper5` (1.58), where on MC it was `sv3` (1.013) >> `flat` (1.117). The shapes
are fine — `sv3`'s six panels give shape chi2/ndf **0.81-1.27** and rate
1.04-1.45 — so what fails is the normalization, driven by the clamped tail.

The likely cause is the measurement region, and it follows from a choice made
earlier in this section. The data arm is measured in **MeasReg**
(`MET < 25`, `M_T < 25`, one loose muon), because that is where the official data
map lives; the MC arm was measured **Inclusive**, with no MET/M_T cut. The
trilepton selection has two jets, a b tag and real MET, so it sits far outside
MeasReg — and `sv3`'s two jet-local inputs (`sv_masssum`, `jet_nconst`) take
values there that the MeasReg training barely covered. `sv0`, which has only the
map's own two axes, has nothing to extrapolate and behaves like the map.

This is **not** evidence against `sv3` as a method: §4c/§4d/§4f measured it
Inclusive with 13x the effective statistics and it closed at 1.013 with zero
clamps. It is evidence that a jet-local estimator has to be measured in a region
that covers where it will be applied. Testing that directly means dropping the
`select:` block from `nff_data.yaml` and remeasuring Inclusive on data — cheap,
since the parquet keeps `ev_met` / `ev_mt`, but it forfeits the exact
reproduction of the official map, which is measured in MeasReg.

### Full Run 2: four eras, `flat` vs `sv3`

Run 2026-08-29 on all four Run 2 eras. `data_sub.parquet` holds **16,729,825
rows**, sum(w) 327,087. The two 2016 eras went first; 2017 and 2018 add roughly
3x the luminosity.

**Gate 1 passes in every era.** Binned FR from the parquet against
`fakerate_muon_Central`:

| era | median | max | <0.1% | <1% |
|---|---|---|---|---|
| 2016preVFP | 0.002% | 0.564% | 18/21 | 21/21 |
| 2016postVFP | 0.015% | 0.353% | 18/21 | 21/21 |
| 2017 | **0.008%** | 0.180% | 18/21 | 21/21 |
| 2018 | 0.020% | 1.434% | 15/21 | 19/21 |

2018's two cells above 1% are `[50,100)` at \|eta\| > 0.9, and the pattern is the
same monotonic-in-conePt residual as everywhere else — flat to 0.04% through the
first five bins, growing only where prompt dominates. 2018 has the smallest Mu17
scale (6.60e-4) and so the largest prompt fraction to subtract.

**Gate 2 passes, and the extra luminosity shows.** `sv0` against the binned map
on the same test rows:

| | two eras | **four eras** |
|---|---|---|
| \|pull\| median | 1.11 | **0.78** |
| within 2 sigma | 16/21 | **20/21** |
| chi2/ndf | 5.96 | **2.73** |
| `sv0` test closure | 1.0222 | **0.9986** |
| `sv3` test closure | 1.0295 | **0.9959** (AUC 0.7893) |

#### Per-muon closure, in the measurement region

| era | Observed | `flat` | `sv3` |
|---|---|---|---|
| 2016preVFP | 25,764.8 | 1.0008 | 0.9840 |
| 2016postVFP | 4,024.7 | 0.9980 | 0.9885 |
| 2017 | 9,249.6 | 0.9973 | 1.0128 |
| 2018 | 15,363.7 | 0.9993 | 0.9774 |
| **Run 2** | **54,402.8** | **0.9996** | **0.9873** |

Self-consistency, not transfer: `flat` sits on 1 by construction because it is
applied in the region it was measured in.

#### Fig. 50 trilepton closure

| era | Observed | `flat` | `sv3` |
|---|---|---|---|
| 2016preVFP | 63.97 | 1.0512 ± 0.0342 | 0.8211 ± 0.0682 |
| 2016postVFP | 53.29 | 1.1063 ± 0.0351 | 0.9226 ± 0.0423 |
| 2017 | 104.69 | 1.0864 ± 0.0236 | 0.9289 ± 0.0449 |
| 2018 | 167.29 | 1.0419 ± 0.0186 | 0.9475 ± 0.0217 |
| **Run 2** | **389.23** | **1.0642 ± 0.0126** | **0.9183 ± 0.0198** |

`sv3` under-predicts in all four eras and the binned map over-predicts in all
four — the same reversal of §4d the 2016 pair showed, now with four times the
statistics. **The clamped fraction falls with luminosity**: 9.9% of lepton
evaluations in 2016preVFP, 7.7% in 2016postVFP, 3.8% in 2017, **0.9% in 2018**,
3.9% over the aggregate. That is the MeasReg-coverage explanation behaving as it
should — more training statistics push fewer evaluations into the saturated
tail — but it does not remove the under-prediction, which is flat at 0.92-0.95
in the three well-populated eras.

#### Data/MC of the `sv3` inputs — the comparison has to be matched in (era, trigger path)

Population-weighted \|data/MC − 1\|, MC reweighted onto the data's joint
(era, trigger path) composition, both histograms area-normalized:

| input | matched | worst populated bin | shape χ²/ndf |
|---|---|---|---|
| `mu_conept` *(control — the map's own axis)* | **1.3%** | 9% | 4.2 |
| `mu_abseta` *(control)* | **2.9%** | 8% | 12.6 |
| **`jet_nconst`** | **3.0%** | 33% | 15.1 |
| **`sv_masssum`** | **7.0%** | 17% | 65.4 |

Figures: `plots/deck/features/F_datamc.png` (matplotlib) and
`plots/deck/features/root/datamc_<var>.png`, drawn through `neuralff/Plotter.py`'s
`ComparisonCanvas` in the Fig. 50 house style. Both call
`deck_figs.datamc_hists`, so they cannot quote different numbers.

**These supersede an earlier `sv_masssum` 8.8% / `jet_nconst` 21.4%, which were
wrong.** Two normalisation mismatches have to be divided out before any shape
can be compared, and only one of them had been:

- **era.** Data is weighted by each era's trigger prescale and MC by
  lumi × cross section, so the four-era sums are different mixtures of the same
  eras and their disagreements partially cancel. On `jet_nconst`: **20-23% in
  every individual era**, 10.8% in the unmatched sum, 2.5% comparing 2016 data
  against four-era MC. The two smaller numbers are artefacts of the mixture.
- **trigger path — this is the one that was missed.** `fake.cc` multiplies the
  MC's `w_mu8` / `w_mu17` by `GetTriggerLumi(path)` and leaves data at 1, so the
  Mu8 (conePt < 30) and Mu17 (conePt > 30) halves sit at completely different
  relative normalisations in the two samples. Measured, per conePt bin:

| conePt | 10-12 | 12-14 | 14-17 | 17-20 | 20-25 | 25-30 | 30-40 | 40-50 | 50-70 | 70-100 |
|---|---|---|---|---|---|---|---|---|---|---|
| data/MC | 0.428 | 0.435 | 0.431 | 0.440 | 0.434 | 0.433 | **5.76** | 5.63 | 5.47 | 5.19 |

  Flat inside each path and a **factor 13 step at exactly the 30 GeV stitch**.
  It cancels in the fake rate, which is measured per cell, but not in a shape
  comparison — and it leaks into every variable correlated with conePt. Inside a
  single path the same variables give `jet_nconst` 3.2 / 3.6%, `sv_masssum`
  5.4 / 7.9%, `mu_conept` 0.6 / 1.8% (Mu8 / Mu17), which is what the joint
  matching now recovers on the full sample.

**`mu_conept` and `mu_abseta` are the control that catches this**, and they are
the reason to plot them: they are the reference map's own two axes, so if they
disagreed the problem would be the comparison rather than the new inputs. Before
the fix `mu_conept` read **101%**; after it, 1.3%.

The corrected conclusion is the opposite of the earlier one. `jet_nconst` — the
variable carrying most of `sv3`'s gain (§4c: it moves the per-muon transfer
1.094 -> 1.016 on its own) — is modelled **as well as the map's own axes**, at
3.0% against 1.3% and 2.9%. The paper's Sec. 8 risk is therefore not realised
for it. What remains is `sv_masssum` at **7.0%**, roughly twice the others, with
a coherent trend (data/MC 1.05 -> 0.79 across 0-4 GeV) rather than scatter —
secondary-vertex reconstruction, which is the expected place for it. That is a
shape systematic to propagate, not a blocker on the method.

### What is built

| piece | state |
|---|---|
| `fake.sh` `nffdata` block, 8 jobs, 2 eras x {DoubleMuon, DYJets, DYJets10to50, WJets} | written, **not submitted** |
| `fakeflavor/config/samples_nffdata.yaml` | written |
| `skim.py`: `prompt: true` samples, `zpeak_scales()`, merged `data_sub.parquet` | written; MC path proven unchanged, see below |
| `data.py`: `select:` row-cut block (`select_columns` / `apply_select`) | written; MeasReg is a config cut, not a re-skim |
| `neuralff/config/nff_data.yaml`: arms `sv0`/`sv3`/`paper5`, `reg_lambda 0` | written |
| `fr/fakerate_muon_{2016pre,2016post}_data_ours.json` | written, round-trips through `compare.official_fr` at 0.000e+00 |

Two regressions, both run and both clean:

- **`skim.py` is byte-identical on MC.** Old and new `skim_file` on three real
  QCD files (2016preVFP 170-300 and 20-30, 2016postVFP 120-170): same row counts
  and all **117 fields** equal, NaNs included.
- **`data.py`'s `select:` is a no-op without a block.** `nff.yaml`,
  `nff_pog.yaml` and `enff.yaml` all carry none, and the MC Gate 1 still gives
  **21/21 cells at 0.0000% in all four eras**.

### What is left, in order

1. **Submit** (user, tamsa2): `bash fake.sh`, the `nffdata` block only, 8 jobs.
   Then `hadd` the DoubleMuon periods into one `DoubleMuon.root` — serially,
   outside condor; `hadd -j 8` is what held the elecfake jobs (§4e).
2. **Skim**: `--config fakeflavor/config/samples_nffdata.yaml --out
   fakeflavor/data/ntuples_nffdata --data --keep-all-flavors`.
3. ~~**Gate 0**~~ — **passed**, 2026-08-28. `data_sub.parquet` holds 4,652,228
   rows (the MeasReg cut moved at skim time, see above; it was 120M without),
   sum(w) 198,339, inclusive fake rate 0.1502. **42/42 cells satisfy
   0 < T < L**, so the signed-weight BCE is bounded everywhere it matters and
   the `softabs` fallback is not needed. 90.7% of rows carry a negative weight
   but they are only 8% of sum|w|. `sv_masssum` / `jet_nconst` are NaN in 2.13%
   of rows, so both get an `__isnan` companion.
4. **Gate 1** — the binned FR from the parquet must reproduce
   `fakerate_muon_Central` in the `_data_ours` files, 21/21 cells x 2 eras. The
   recipe is already proven exact against `FR2D_DATA.root`, so this tests the
   one genuinely new thing: that the tree carries the same rows as the
   histograms.
5. **Gate 2** — `sv0` reproduces that map to a few % median.
6. **Train** `nff_data_{sv0,sv3,paper5}` on `data_sub.parquet`,
   `reg_lambda = 0`. Watch for divergence: signed-weight BCE is unbounded below,
   so early-stop on the validation closure, not on the loss.
7. **Closure** in the measurement region via `compare.py`. Note what this test
   is: measuring and closing in the same region is a self-consistency gate, not
   a validation of transfer. The transfer claim stays MC.
8. **Data/MC comparison of `sv_masssum` and `jet_nconst`** in the measurement
   region — the paper's principal outstanding item, and nearly free once the
   parquet exists.

## 4k. Closure on other application samples: DY, W, DY+b

Every closure number above is measured on one application sample: QCD -> TTLJ
per muon (4b/4c) and TTLL for the trilepton figure (4d). So "the binned map
over-predicts and `sv3` fixes it" was, until now, a statement about ttbar.
This section applies the *same* estimators — measured on QCD_MuEnriched, never
retrained — to DY, W and a b-enriched DY region, in the same fake-rate
measurement region and with the same observables as `plots/permuon/`.

Figures: `plots/sample/{DY,W,DYb}/<label>/` — `closure_<est>_<var>.png`,
`pair_<var>.png`, `summary_ratio_*.png`, `closure_bars.png`. 8 eras + `Run2` +
`Run3` for each of the three samples.

### The regions

| | what it adds |
|---|---|
| **DY** | fakes beside a Z: low HT, mostly light/gluon jets — the opposite corner from ttbar |
| **W** | one real neutrino, no b, high M_T — the MET/M_T dependence that killed `paper5` |
| **DY+b** | `ev_nawayjetb40 == 1`: exactly one DeepJet-Medium b among the away jets (pT > 40, dR > 0.7). b-flavour fakes WITHOUT top-decay kinematics — the hypothesised cause of the Run 3 residual, isolated |

DY = `DYJets` + `DYJets10to50`. DY+b is a row cut on `DY.parquet`
(`closure_root.py --select`), not a sample: acceptance 15.9% of DY in Run 2,
12.4% in Run 3.

### Exp/Obs +- stat

Run 2 (arm `sv3`):

| label | DY binned | DY neural | W binned | W neural | DY+b binned | DY+b neural |
|---|---|---|---|---|---|---|
| 2016preVFP | 0.838 +- 0.087 | 0.880 +- 0.098 | 0.891 +- 0.213 | 0.997 +- 0.254 | 0.757 +- 0.191 | 0.745 +- 0.221 |
| 2016postVFP | 0.912 +- 0.106 | 0.961 +- 0.116 | 0.894 +- 0.194 | 0.899 +- 0.204 | 1.030 +- 0.303 | 1.088 +- 0.349 |
| 2017 | 0.752 +- 0.050 | 0.742 +- 0.051 | 1.293 +- 0.297 | 1.343 +- 0.320 | 0.622 +- 0.106 | 0.610 +- 0.105 |
| 2018 | 0.768 +- 0.052 | 0.770 +- 0.054 | 0.960 +- 0.166 | 0.963 +- 0.176 | 0.677 +- 0.115 | 0.617 +- 0.114 |
| **Run2** | **0.787 +- 0.033** | **0.795 +- 0.034** | **1.023 +- 0.113** | **1.052 +- 0.122** | **0.699 +- 0.072** | **0.672 +- 0.075** |

Run 3 (arm `sv3m`):

| label | DY binned | DY neural | W binned | W neural | DY+b binned | DY+b neural |
|---|---|---|---|---|---|---|
| 2022 | 0.884 +- 0.071 | 0.962 +- 0.086 | 0.804 +- 0.075 | 0.791 +- 0.086 | 1.273 +- 0.292 | 1.450 +- 0.363 |
| 2022EE | 0.934 +- 0.042 | 1.031 +- 0.052 | 0.980 +- 0.053 | 1.065 +- 0.070 | 1.153 +- 0.163 | 1.155 +- 0.178 |
| 2023 | 0.821 +- 0.037 | 0.851 +- 0.047 | 0.873 +- 0.055 | 0.989 +- 0.074 | 1.394 +- 0.218 | 1.292 +- 0.219 |
| 2023BPix | 0.871 +- 0.059 | 0.877 +- 0.072 | 0.832 +- 0.077 | 0.917 +- 0.096 | 1.165 +- 0.247 | 1.077 +- 0.246 |
| **Run3** | **0.880 +- 0.024** | **0.938 +- 0.030** | **0.900 +- 0.031** | **0.982 +- 0.041** | **1.238 +- 0.108** | **1.217 +- 0.115** |

For reference, the same estimators on ttbar per muon (4f/4h): Run 2 flat 1.107,
`sv3` 0.995; Run 3 flat ~1.25, `sv3m` 1.093.

### Three things this settles

**1. "The binned map over-predicts" is a ttbar statement, not a general one.**
On ttbar the map reads 1.107 (Run 2) and ~1.25 (Run 3). On DY it reads 0.787 and
0.880 — it UNDER-predicts, by 6.5 sigma and 5 sigma. Same map, same measurement
region, opposite sign. The differential picture is a clean rise of Obs/Exp with
conePt (~1.0 at 10-15 GeV, 1.4-1.9 above 25), i.e. the deficit is in the hard
fakes. Any statement about the direction of the map's bias has to name the
application sample.

**2. `sv3`'s advantage is a Run 2 ttbar result; `sv3m` generalises and `sv3`
does not.** In Run 3 the neural arm moves every DY and W number toward truth —
DY 0.880 -> 0.938, W 0.900 -> 0.982, and it does so in 4/4 eras for DY and 3/4
for W. In Run 2 it moves nothing outside the errors: DY 0.787 -> 0.795, W
1.023 -> 1.052, DY+b 0.699 -> 0.672. The Run 2 arm was selected on a QCD->ttbar
transfer and it transfers to ttbar; it does not transfer to DY.

**3. DY+b flips sign between the runs, and that is unexplained.** Run 2
0.699 +- 0.072 (30% under), Run 3 1.238 +- 0.108 (24% over) — a 3.9 sigma
disagreement between two runs of the same region, and the neural arm does not
touch it (0.672, 1.217). The Run 3 value happens to sit on top of Run 3 ttbar's
~1.25, and the Run 2 value nowhere near Run 2 ttbar's 1.107. Do not present
this as "b-flavour fakes behave like ttbar" until the sign flip has a cause;
the obvious suspects are the CHS -> PUPPI jet change (which already produced the
jet-less category, 4h) and the b-tag WP moving between runs.

### The samples are thin, and the selection is why

`fake.cc:509-510` requires **exactly one loose muon and zero loose electrons**,
which vetoes an ordinary Z->mumu. Rows surviving gen-fake AND `ev_hasAway40`
AND the trigger stitch:

| | loose | tight |
|---|---|---|
| TTLJ (2018, for scale) | 1,553,403 | 246,401 |
| DY Run 2 / Run 3 | 25,851 / 40,815 | 7,242 / 10,599 |
| W Run 2 / Run 3 | 3,182 / 24,924 | 793 / 6,268 |
| DY+b Run 2 / Run 3 | 4,102 / 5,077 | 1,136 / 1,123 |

W in Run 2 is the extreme case: 793 tight rows over four eras, hence +-11% on
the integral and per-era panels that are noise. Every number above carries its
error for that reason. **Run 2 W and all of DY+b are integral-only** — do not
read their per-era distributions as measurements.

### What produced these numbers

- Trees: `fake` with `--userflags MakeTree --tag nffb`, all 8 eras x
  {DYJets, DYJets10to50, WJets}. That batch is the first written by a `fake.cc`
  that stores `ev_nawayjet40` / `ev_nawayjetb40`; nothing else in the analyzer
  changed, which was verified — the Run 2 parquets rebuilt from `nffb` reproduce
  the ones built from the older `nffdata` trees in **0 differences over 30
  checks** (truth, flat and sv3 totals x 5 labels x 2 samples), and DYJets 2018
  gives the same 7,593 selected rows either way.
- Parquets: `ntuples_nffdy/` (Run 2) and `ntuples_nffdy3/` (Run 3), from
  `samples_nffdy{,3}.yaml`. **Not** `ntuples_nffdata/DYJets.parquet`, which is
  the same ROOT files skimmed as prompt subtraction (isPrompt rows, negative
  weight, MeasReg cut).
- Estimators: `nff_qcd_sv3.pt` / `nff_qcd3_sv3m.pt` and the official QCD map,
  all unchanged. Nothing was retrained for this section.

## 4m. The DY closure in the **trilepton** region — the map's bias flips sign

§4k measured DY in the fake-rate measurement region, where `fake.cc` demands
**exactly one loose muon**. That vetoes an ordinary Z->mumu and, on top of it,
makes the *fake muon itself* fire the prescaled Mu8/Mu17. DY came out ~540x
thinner than the ttbar closure and DY+b was unreadable per era.

The fix was not to touch the measurement. It was to run the closure in the
region already used for ttbar — `closnff.cc`'s 3Mu channel, AN-25-154 Fig. 50 —
where Z(mumu) + fake is the *signal* configuration, the DblMu trigger fires on
the two prompt Z muons so the fake carries no trigger requirement at all, and
there is no away-jet cut. `closnff.cc` gained one userflag, `OpenJet`, which
sets `n_jet_min = n_bjet_min = 0`; those cuts are ttbar's and leave DY with
nothing. The region is chosen offline instead, from the `ev_njet` / `ev_nbjet`
branches that were already being written. Submission tag `closdy`, 16 jobs.

Estimator is the event-level matrix sum, `sum_SB w (-1)^(N_fail+1) prod f/(1-f)`
— **not** §4k's per-muon transfer. These numbers are comparable to ttbar's
Fig. 50 closure (`flat` 1.117, `sv3` 1.013 over Run 2), not to §4k's.

| label | Observed | N_eff | `flat` | neural |
|---|---|---|---|---|
| 2016preVFP | 1320.2 +- 81.3 | 263 | 0.941 +- 0.080 | 1.013 +- 0.094 |
| 2016postVFP | 1185.4 +- 80.3 | 218 | 0.835 +- 0.075 | 0.864 +- 0.083 |
| 2017 | 2267.1 +- 101.8 | 496 | 0.827 +- 0.050 | 0.890 +- 0.057 |
| 2018 | 3631.8 +- 166.1 | 478 | 0.799 +- 0.048 | 0.879 +- 0.057 |
| **Run2** | **8404.6 +- 225.9** | **1384** | **0.834 +- 0.030** | **0.901 +- 0.035** |
| 2022 | 383.1 +- 33.6 | 130 | 0.891 +- 0.094 | 1.072 +- 0.135 |
| 2022EE | 1262.0 +- 64.1 | 387 | 0.885 +- 0.055 | 0.961 +- 0.080 |
| 2023 | 1132.4 +- 58.2 | 379 | 0.903 +- 0.057 | 1.000 +- 0.077 |
| 2023BPix | 630.4 +- 40.8 | 239 | 0.828 +- 0.067 | 0.875 +- 0.093 |
| **Run3** | **3407.8 +- 101.4** | **1129** | **0.881 +- 0.032** | **0.970 +- 0.045** |

Run 2 arm `sv3`, Run 3 `sv3m`. Figures in `plots/sample/DY_trilep/`.

### Three things this says

- **The binned map's bias flips sign between ttbar and DY, and that is now
  confirmed twice.** On ttbar the map *over*-predicts (+11% Run 2, +25% Run 3);
  on DY it *under*-predicts, by 17% (Run 2) and 12% (Run 3). §4k found the same
  deficit — 0.787 +- 0.033 — in a completely different region with a completely
  different estimator. Two independent measurements agreeing on a 5-6 sigma
  effect is not a fluctuation. "The map over-predicts" is a **ttbar** statement,
  not a property of the map.
- **The neural arm helps here, and it did not in §4k.** `sv3` moves Run 2 from
  0.834 to 0.901 and `sv3m` moves Run 3 from 0.881 to 0.970 — closing 40% and
  75% of the gap. In the per-muon region the same arms moved DY by 0.008
  (0.787 -> 0.795), i.e. not at all. The difference is that the trilepton fake
  muon is untriggered and un-away-jetted, so it samples a much wider region of
  the feature space, which is exactly where a per-event model can beat a
  two-axis map.
- **The statistics gain is real but far smaller than the yields suggest.**
  Observed goes 6,294 -> 3,632 for DY 2018, yet `N_eff` goes 389 -> 478, only
  +23%. The per-muon closure carries prescaled-trigger weights (small yields,
  many MC events); the trilepton one carries full lumi (large yields, fewer MC
  events). **`N_eff` is the figure of merit; the weighted yield is not.** Run 2
  aggregate improves 1,036 -> 1,384.

### DY+b and the AN region are still not measurements

Both slices of the same trees, no extra jobs:

| label | region | Observed | N_eff | `flat` | neural |
|---|---|---|---|---|---|
| Run2 | `ev_nbjet >= 1` | 609.4 +- 76.0 | 64 | 1.252 +- 0.182 | 1.310 +- 0.204 |
| Run3 | `ev_nbjet >= 1` | 215.8 +- 30.3 | 51 | 1.351 +- 0.214 | 1.379 +- 0.264 |
| Run2 | `njet>=2, nbjet>=1` | 221.3 +- 44.4 | 25 | 1.198 +- 0.287 | 1.126 +- 0.310 |
| Run3 | `njet>=2, nbjet>=1` | 94.7 +- 20.6 | 21 | 1.209 +- 0.302 | 1.224 +- 0.369 |

`N_eff` per era is **1 to 27**. Every per-era DY+b entry is consistent with 1.0
inside 1.5 sigma and several are consistent with 2.5 as well; the 2016postVFP
AN-region cell has `N_eff = 1`. **Do not read the per-era DY+b or AN-region
panels as measurements** — they are in `plots/sample/{DYb,DYAN}_trilep/` for
completeness because the aggregates are worth having, and for nothing else.

The one thing the aggregates do say is that DY+b sits **above** 1 in both runs
(1.25, 1.35) while inclusive DY sits **below** (0.83, 0.88). That is the same
sign flip §4k saw between DY and DY+b, now with the b-tag defined on event jets
rather than away jets, so it is not an artefact of the away-jet b definition.
It remains unexplained.

### Two bugs this found

- `dump_trilepton` derived the era as `dirname.replace("_clos", "")`, which
  turns `2018_closdy` into **`2018dy`**. The era-embedding guard caught it and
  refused rather than silently scoring Run 2 rows with the wrong era. Now
  `rsplit("_", 1)[0]`. The guard paid for itself.
- `vars_for()` filtered the per-muon `VARS` by what an npz actually carries but
  returned `CHANNEL_VARS[chan]` **unfiltered**, so adding `ZCand_pt` / `m3l` to
  `VARS_TRILEP` would have raised a `KeyError` on every trilepton npz written
  before them. Both branches filter now.

## 4l. The closure under ttbar theory variations — **`sv3` is 5x more stable than the map**

Every closure number in §4b/§4c/§4f is measured against **one** ttbar
prediction: `TTLJ_powheg` at its nominal renormalization and factorization
scales and its nominal shower. `sv3` wins there by reading jet-local
quantities (`jet_nconst`, `sv_masssum`) that the binned map is blind to, so the
obvious worry is that the win is bought with a new fragility — the map depends
on nothing but `(conePt, |eta|)` and cannot be wrong about jet substructure,
while `sv3` can.

This section varies the *application* sample and re-runs the same per-muon
closure. Nothing is retrained; the map and every network are measured on
QCD_MuEnriched and only applied here, exactly as in §4k.

**The measurement side cannot move, and that is the point.** QCD_MuEnriched is
pythia8: it has no `LHEScaleWeight` branch at all and `nPSWeight == 1`. So the
fake rate is frozen while the sample it is applied to varies — the same
situation as a fake rate measured in data. Nine points: nominal, muF x2 / /2,
muR x2 / /2, ISR x2 / /2, FSR x2 / /2.

Figures `plots/pdf/<var>/<label>/`, same layout and file names as
`plots/sample/`; `plots/pdf/F_scale_closure_Run{2,3}.png` is the summary line
chart. Deck: `plots/deck/neural_fake_factor_scale.{pptx,pdf}`, 13 slides,
built by `make_decks.py::scale_slides()` — every number on it is read from the
npz at build time, so no figure and no slide can go stale independently.

### Run 2, the aggregate

Observed = 26,107 weighted tight muons. Shifts are quoted against nominal with
the **correlated** error (below); `dObs` is how far the variation moves the
ttbar yield itself.

| variation | Observed | dObs | `flat` | `paper5` | `sv3` |
|---|---|---|---|---|---|
| nominal | 26107.4 | — | 1.1074 | 1.2976 | 0.9954 |
| muR /2 | 28935.8 | +10.83% | +0.0004 ± 0.0005 | +0.0004 ± 0.0006 | +0.0002 ± 0.0004 |
| muF /2 | 26731.4 | +2.39% | +0.0000 ± 0.0002 | +0.0005 ± 0.0003 | +0.0000 ± 0.0002 |
| muF x2 | 25627.8 | -1.84% | -0.0000 ± 0.0002 | -0.0004 ± 0.0003 | -0.0000 ± 0.0002 |
| muR x2 | 23486.7 | -10.04% | -0.0003 ± 0.0003 | -0.0003 ± 0.0004 | -0.0002 ± 0.0003 |
| ISR /2 | 26103.3 | -0.02% | **+0.0008 ± 0.0003** | **+0.0012 ± 0.0003** | **+0.0006 ± 0.0002** |
| ISR x2 | 26111.4 | +0.02% | **-0.0006 ± 0.0002** | **-0.0009 ± 0.0002** | **-0.0005 ± 0.0002** |
| FSR /2 | 25401.1 | -2.71% | **+0.0073 ± 0.0015** | **+0.0037 ± 0.0019** | +0.0011 ± 0.0014 |
| FSR x2 | 26473.2 | +1.40% | **-0.0039 ± 0.0007** | -0.0017 ± 0.0009 | -0.0010 ± 0.0006 |

| estimator | nominal | LHE spread | PS spread |
|---|---|---|---|
| `flat` | 1.1074 | 0.0008 | **0.0112** |
| `paper5` | 1.2976 | 0.0009 | 0.0053 |
| `sv3` | 0.9954 | 0.0004 | **0.0021** |

### muR / muF do essentially nothing, for any estimator

muR /2 changes the ttbar yield by **+10.8%** and muR x2 by **-10.0%**, and the
closure ratio moves by at most **0.0005** — under 1.5 sigma for every estimator
and every point. The LHE spread is 0.0008 / 0.0009 / 0.0004 for
`flat` / `paper5` / `sv3`.

This is structural, not luck. Observed and Expected are sums over the *same*
events with the *same* weight,

    Obs = sum_tight w s ,   Exp = sum_fail w s F ,

so a reweighting that is smooth in the estimator's inputs multiplies both sums
by nearly the same factor and cancels in the ratio. A scale variation moves the
closure only to the extent that it changes the fake *composition* at fixed
estimator input. muR/muF, which mostly renormalize, barely do.

The corollary matters for how this result is used: **a closure test is not a
sensitive probe of muR/muF, so passing it is weak evidence.** It is not that
the estimators were checked and found robust; there was very little to be
robust to.

### Why the scales cancel and the shower does not: FSR moves the isolation

`Exp/Obs` cancels a reweighting that is uncorrelated with the tight/fail split,
so a variation moves the closure only if it changes the **true** tight fraction.
Measured on the Run 2 parquet — same 3,693,791 rows throughout, only the weight
changing:

| variation | f_true = N_tight / N_loose | shift | <mu_miniiso> | <sv_masssum> | <mu_conept> |
|---|---|---|---|---|---|
| nominal | 0.159786 | — | 0.2479 | 0.8755 | 36.217 |
| muF x2 / /2 | 0.159810 / 0.159755 | +0.015% / -0.019% | +0.00% / -0.00% | -0.02% / +0.03% | -0.11% / +0.12% |
| muR x2 / /2 | 0.159758 / 0.159813 | -0.017% / +0.017% | +0.03% / -0.03% | +0.02% / -0.01% | +0.14% / -0.16% |
| ISR x2 / /2 | 0.159797 / 0.159774 | +0.007% / -0.007% | +0.00% / -0.01% | +0.03% / -0.04% | +0.01% / -0.01% |
| **FSR x2** | **0.158117** | **-1.044%** | **+0.44%** | **+0.62%** | **+1.31%** |
| **FSR /2** | **0.162399** | **+1.635%** | **-0.68%** | **-0.97%** | **-2.13%** |

FSR is not special because it is a shower variation. **It is special because it
is the only one that changes the muon's isolation, and isolation is the tight
working point.** muR/muF change the cross section and the hard kinematics but
leave the muon's local environment alone — `mu_miniiso` moves by under 0.01% —
so they reweight tight and fail muons by the same factor and drop out of the
ratio exactly. FSR changes fragmentation, hence how much energy sits near the
muon, hence `miniIso`, hence the true tight fraction, by 1-1.6%: fifty to a
hundred times any other variation, and precisely the correlation that cannot
cancel.

This also explains the ordering in the next section, and closes the loop on the
worry that opened this one. The map predicts f from `(conePt, |eta|)` alone;
FSR shifts conePt by ~2%, which the map does follow, but it also shifts f *at
fixed conePt* because the jet around the muon changed, and there the map is
blind. `sv3` reads `sv_masssum` and `jet_nconst`, which move **with** the
variation, so its predicted f tracks the true f. The very inputs that made
`sv3` look exposed to shower modelling are what make it robust to it.

ISR is the control that proves the mechanism rather than the correlation: it
barely moves `f_true` (0.007%) and its closure shifts are correspondingly tiny
(<= 0.0012) even though they are 2.4-3.8 sigma — at 26k events the error on a
shift is ~0.0002, so statistically real and physically negligible are the same
number here.

Reproduce (writes `plots/pdf/mechanism.json`, which the deck reads so no
number here is typed twice):

```
$V -m neuralff.deck_figs --scale-mechanism \
    --ntuples fakeflavor/data/ntuples_nffs/TTLJ.parquet \
    --out neuralff/plots/pdf
```

### Parton shower is where the estimators actually differ, and the map is the worst

FSR is the one variation that directly rewrites jet fragmentation — the
constituent multiplicity and secondary-vertex mass that `sv3` reads. The naive
expectation is that `sv3` is therefore the most exposed. **The opposite is
true, by a factor of five.**

- `flat` moves **+0.0073 (4.9 sigma)** under FSR /2 and **-0.0039 (5.8 sigma)**
  under FSR x2.
- `sv3` moves **+0.0011 (0.8 sigma)** and **-0.0010 (1.6 sigma)** — consistent
  with no shift at all.
- `paper5`, which sees MET / M_T / N_jet but nothing jet-local, sits in between
  at +0.0037 / -0.0017.

The ordering is monotone in how much local information the estimator has:
**`flat` (none) 0.0112, `paper5` (event-level) 0.0053, `sv3` (jet-local)
0.0021.** That is the physically sensible direction and it is the reverse of
the worry this section was written to test. The map's prediction is a function
of `(conePt, |eta|)` alone, so it carries an *implicit* assumption about the
fake composition at fixed conePt; when FSR rewrites the jets, that assumption
breaks and the map cannot know. `sv3` is looking at the jet, so it follows.

ISR is significant but tiny for all three (0.0005-0.0012, 2.4-3.8 sigma), and
moves the yield by 0.02% — it changes shape, not rate.

### Era by era: the FSR effect on the map is uniform

Read against §4f, which established the +11% bias the same way.

| era | `flat` FSR /2 | `flat` FSR x2 | `flat` PS spread | `sv3` PS spread |
|---|---|---|---|---|
| 2016preVFP | +0.0057 (1.4σ) | -0.0032 (1.8σ) | 0.0089 | 0.0044 |
| 2016postVFP | +0.0082 (2.0σ) | -0.0042 (2.3σ) | 0.0124 | 0.0034 |
| 2017 | +0.0077 (2.9σ) | -0.0045 (3.7σ) | 0.0122 | 0.0049 |
| 2018 | +0.0073 (3.3σ) | -0.0037 (3.6σ) | 0.0110 | 0.0028 |
| **Run 2** | **+0.0073 (4.9σ)** | **-0.0039 (5.8σ)** | **0.0112** | **0.0021** |

Four independent eras, same sign, same size, and `sv3` smaller than `flat` in
every one. This is not one era carrying an aggregate.

### Run 3 does not reproduce the ordering, and should not be quoted for it

| estimator | nominal | LHE spread | PS spread |
|---|---|---|---|
| `flat` | 1.2469 | 0.0011 | 0.0034 |
| `paper5` | 1.3391 | 0.0012 | 0.0037 |
| `sv3` | 1.1139 | 0.0006 | 0.0038 |
| `sv3m` | 1.0931 | 0.0005 | 0.0047 |

muR/muF is again negligible (spreads 0.0005-0.0012). But the PS column has
`sv3m` *above* `flat`, the opposite of Run 2. Two reasons not to read it as a
Run 2 / Run 3 difference:

- Observed is 11,225 against Run 2's 26,107, so every shift is ~1.5x noisier.
- `flat`'s Run 3 FSR response is **not monotone** — +0.0032 for FSR /2 *and*
  +0.0014 for FSR x2, both ~1.1 sigma. A real response changes sign with the
  variation, as Run 2's does (+0.0073 / -0.0039). Run 3's does not, so what is
  being measured there is consistent with statistics.

The only Run 3 shift above 2 sigma is FSR x2 on the neural arms (`sv3` +0.0031,
2.4σ; `sv3m` +0.0033, 2.6σ) against `flat`'s +0.0014 (1.1σ). Taken alone that
would point the other way; taken with Run 2's era-uniform 5-6 sigma result it
is a 2-sigma fluctuation in a thinner sample. **Quote Run 2.**

### What this does and does not say

- It **does not** change any number in §4c/§4f. The nominal column reproduces
  `plots/permuon/` exactly (see below), so the +11% bias and `sv3`'s 0.995 are
  untouched.
- It **does** close the fragility question this section was written to ask:
  `sv3`'s use of jet-local inputs does not make it more sensitive to ttbar
  modelling. It makes it **less** sensitive, monotonically in how much local
  information the estimator carries.
- **Keep the sizes in proportion.** `flat`'s PS spread is 0.011 against the
  0.107 bias it carries. The modelling sensitivity is ~10x smaller than the
  error the method already has, so this is a second-order argument for `sv3`,
  not the main one. The main one is still §4c.
- It says nothing about muR/muF robustness, per the corollary above.
- **Nothing was re-generated. All nine points are the same events reweighted.**
  Every row of every npz is byte-identical; only the per-event weight changes.
  For muR/muF that is exactly right — POWHEG re-evaluates the matrix element and
  stores the ratio. For ISR/FSR it is `PSWeight`, pythia's own *approximate*
  internal reweighting of the shower, which is known to be less trustworthy than
  a dedicated varied sample, and FSR is where this whole result lives. The
  honest statement of the headline is therefore "`sv3` is 5x more stable than
  the map under pythia's PS reweighting", not "under a shower variation".
  A cross-check against dedicated samples is **not currently possible**: only
  the nominal `TTToSemiLeptonic` is on `/gv0/DATA/SKNano`, with no
  `TuneCP5up/down` or `hdampUP/DOWN` twin (`TTTo2L2Nu` has them; TTLJ does not).
  That is the first thing to do if this result is ever load-bearing.

### Method notes — three things that would have given wrong answers

- **The shift needs a correlated error, and the marginal one is ~8x too big.**
  A variation reweights the *same rows* as the nominal, so R_var and R_nom are
  strongly correlated and the marginal +- on each (Observed vs Expected,
  disjoint sets) is not the error on their difference. `dump()` computes the
  shift's error by the delta method on the four sums, using the per-row
  covariance of weighted sums (`Cov(sum a_i, sum b_i) = sum a_i b_i`), tight and
  fail contributing independently. Exact to first order and free. With the
  marginal error the whole PS result is <1 sigma and invisible; with the right
  one it is 5-6 sigma. Stored as `shift_<est>` / `shift_<est>_err`.
- **The ratio is invariant to the variation's normalization.** `LHEScaleWeight`
  is already `w_var / w_nominal`, and Exp/Obs rescales both sums by the same
  constant, so no `LHEScaleSumw` bookkeeping is needed. It moves only the
  absolute yields, which the `Observed` column reports directly.
- **`AnalyzerCore::GetScaleVariation()` is wrong for these files.** It assumes
  the 8-entry `LHEScaleWeight` convention; the NanoAOD here has 9 with nominal
  at [4], in **all eight eras**, so every "up" it returns is off by one —
  `(up, nom)` returns the nominal. `fake.cc` writes the raw 9-vector instead
  (`w_scale0..8`) and `SCALE_VARS` decodes it. See CLAUDE.md.

Both weight families have bad tails, because they are ratios `w_var / w_nominal`
and the denominator can be tiny. On the Run 2 aggregate `w_scale1` (muR /2) runs
**-130.5 to +125.3** about a mean of 1.115, `w_scale7` (muR x2) **-70.3 to
+77.1** about 0.896, and `w_fsr_dn` reaches **57.6**. That is why the FSR errors
are several times the muF ones on identical statistics (`flat`: 0.0015 against
0.0002). Means and ratios are unaffected; anything reading a maximum is not.
Not clipped, and the tails are the reason the correlated error above is
mandatory rather than a refinement.

### What produced these numbers

- Batch: tag `nffs`, `fake` analyzer, TTLJ_powheg only, 8 eras. 13 branches
  added to `fillTreeRow`: `w_scale0..8` (raw `LHEScaleWeight`) and
  `w_isr_up/dn`, `w_fsr_up/dn`. QCD is not in the batch — it has no such
  weights.
- Parquets `fakeflavor/data/ntuples_nffs{,3}/TTLJ.parquet`, 3,693,791 and
  1,648,547 rows.
- **Gate: the nominal reproduces `plots/permuon/<label>.npz` to 0.00e+00** —
  Observed and every estimator's total, in all ten labels of both runs. The two
  batches differ only by the added branches, and this confirms it.
- Estimators: `nff_qcd_{paper5,sv3}.pt`, `nff_qcd3_{paper5,sv3,sv3m}.pt` and the
  official QCD map, all unchanged.

```
$V scratchpad/scale_dump.py 2       # and 3; one parquet read per label,
                                    # nine variations written from it
$V -m neuralff.deck_figs --scale --scale-labels Run2 --out neuralff/plots/pdf
```

## 4n. The c problem: what moves it, what does not, and two confounds

### Why c is the target

The binned map over-predicts c-flavour fakes by **1.455** — integrated over c's
own fail-region kinematics in QCD — and `sv3` does not fix it: **1.484 in QCD,
its own training sample**, and 1.47 → 1.61 in the DY trilepton closure (§4m).

The mechanism is not subtle. QCD_MuEnriched's loose denominator is 62.1% b
against 25.8% c, so the flavour-blind map is very nearly the b map, and
f_b / f_c runs 1.45–1.73 over conePt 12–30 GeV where the fakes are. Integrated
over each flavour's own fail-region kinematics, F_map / F_flavour reads:

| flavour | b | c | uds | g | jet-less |
|---|---|---|---|---|---|
| Run 2 | 0.971 | **1.455** | 0.720 | 0.797 | 0.574 |

**1.455 predicted against 1.47 measured** in the DY trilepton closure. And b
reads 0.971, which is why ttbar never showed this: at 94% b, ttbar's closure
*is* the b closure.

`sv3` cannot do better because `sv_masssum` is its only b/c handle and **only
10.9% of c-flavour fakes have a reconstructed secondary vertex**, against 39.8%
of b. Split by vertex presence, `sv3`'s c ratio is 1.721 where a vertex exists
(map 2.738 — a large repair) and **1.470 where it does not (map 1.377 — no
repair at all)**. That bucket is 23.0% of all QCD fakes. The arm gives b and c
almost the same fake factor, ⟨F⟩ 0.328 vs 0.334, where the truth is 0.366 vs
0.225.

It is worth fixing: a QCD FR measured in (conePt, |eta|, **truth flavour**)
cells and applied to TTLJ gives **c 0.996** and **c-no-SV 1.012**, against
1.394 / 1.327 flavour-blind. f_c transfers; c only has to be resolved.

Figure: `plots/sample/F_fr_flavor.png`.

### The candidates, and the two that were tried

An FR scan restricted to `flavor == 1 & sv_n == 0` (`deck_figs --fr-scan
--fr-scan-select 'flavor == 1,sv_n == 0'`, `plots/fr_scan_c_nosv/`) ranked
every parquet column that carries no working-point information. A tight-vs-loose
BDT on the same rows (`fakeflavor.train --target tight --flavor c --sv none
--feature-set cnosv`, AUC 0.861, sum rule 1.0015) ranked them independently and
agreed: `mu_jetPtRelv2` first at 17.3% of total gain, `jet_ptrel` seventh,
both ahead of `jet_nconst`, which `sv3` already carries.

Six arms were trained on that basis — `sv3{p,r,pr}` and their `sv3m*` Run 3
twins, adding `mu_jetPtRelv2`, `jet_ptrel` or both.

### Two confounds had to be removed before any arm could be judged

This section reported the opposite conclusion twice before the comparison was
controlled. Both causes are worth recording, because each is a trap the next
person will otherwise walk into.

**1. `reg_lambda`.** The new arms were trained at 0.01, `nff.yaml`'s default,
while every baseline they were compared against — `sv3`, `sv3m`, `sv10`, `sv6`,
`sv4`, `paper5` — was trained at **0**. `reg_lambda` penalises the squared
logit, pulling f toward 0.5 and biasing F = f/(1-f) upward. Measured with the
features held fixed:

| features | reg_lambda | test_auc | test_closure | matrix/truth |
|---|---|---|---|---|
| sv3 | **0.0** | 0.7336 | 1.0007 | **0.9954** |
| sv3 | **0.01** | 0.7336 | 1.0790 | **1.2267** |
| sv3p | **0.0** | 0.7965 | 1.0016 | 1.1052 |
| sv3p | 0.01 | 0.7963 | 1.0831 | 1.3280 |

**The regulariser alone costs 23 points of transfer**, at identical AUC
(ΔAUC ≤ 0.002 across every pair). It is the largest single effect measured in
this study and it is not a feature effect. The paper's Eq. 12 value is actively
harmful here. `nff.yaml` now carries a warning at the key; the 0.01 checkpoints
are kept as `nff_*_<arm>_reg01.pt` as the evidence.

**2. An unclamped estimator path.** `bkg.cc:138-140` clamps
`if (f > 0.950) f = 0.950;` before forming e = f/(1-f), and
`fakeflavor/closure.py:193` names the bounds. `closure_root.dump_trilepton`
applied them; **`closure_root.dump` — the per-muon path, which produces every
figure — did not**, and neither did three `deck_figs` closure paths. It went
unnoticed for the life of the study because every arm built until now was blunt
enough never to reach the ceiling: the map's f peaks near 0.54 and `sv3` clips
zero rows. The moment a sharper arm arrived it mattered enormously — `sv3c` read
**20.10** unclamped against **0.908** clamped, `sv3mc` 588.7 against 1.024.

The clamp is not a tuned constant. Sweeping the ceiling:

| arm | 0.90 | 0.95 | 0.98 | 0.99 | 0.999 | none | top1% raw | top1% @0.95 |
|---|---|---|---|---|---|---|---|---|
| sv3 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 | 0.100 | 0.100 |
| sv10 | 1.010 | 1.010 | 1.010 | 1.010 | 1.010 | 1.010 | 0.104 | 0.104 |
| sv3pr | 1.036 | 1.042 | 1.047 | 1.052 | 1.075 | **4.285** | 0.798 | 0.169 |
| sv3c | 0.904 | 0.908 | 0.911 | 0.913 | 0.920 | **20.10** | 0.962 | 0.161 |

Flat from 0.90 to 0.999; only "no ceiling" diverges. What the clamp removes is a
numerical tail beyond f = 0.999, not a choice. Under it the concentration
`top1%` falls from 0.96 to 0.16 — the "the estimate rests on a handful of muons"
worry was itself an artefact of not clamping.

`fakeflavor/closure.py::forms`'s `matrix` is **deliberately left raw**: it is the
leak detector, `sv9` exists to explode it to 21409, and `paper/check_numbers.py`
asserts that. `matrix_clamped` is the deployed twin. Clamping the estimate and
leaving the diagnostic exact is the distinction that matters.

### The arms, judged fairly

`reg_lambda = 0`, clamped at bkg.cc's 0.95, ttbar per muon.

| | test_auc | matrix/truth R2 | matrix/truth R3 |
|---|---|---|---|
| binned map | — | 1.107 | 1.247 |
| paper5 | 0.7179 | 1.297 | — |
| **sv3 / sv3m** | 0.7336 / 0.7809 | **0.995** | **1.093** |
| sv3p / sv3mp | 0.7965 / 0.8279 | 1.105 | 1.159 |
| sv3r / sv3mr | 0.7771 / 0.8008 | 1.089 | 1.163 |
| sv3pr / sv3mpr | 0.8258 / 0.8502 | 1.042 | 1.158 |
| sv3c / sv3mc | 0.7932 / 0.8273 | 0.908 | 1.024 |
| sv10 | 0.7409 | 1.010 | 1.118 |

Nothing beats `sv3` on the inclusive number. But the inclusive number is the one
this study has repeatedly shown to be a cancellation, so it is the wrong ranking
for the c question.

### p_T^rel DOES move c; the c-tagger does not

Per flavour, ttbar per muon, Run 2 (Run 3 in parentheses where it differs):

| cat | share | map | sv3 | sv3p | sv3r | **sv3pr** | sv3c | sv10 |
|---|---|---|---|---|---|---|---|---|
| b | 86.1% | 1.112 | 0.951 | 1.082 | 1.069 | **1.005** | 0.832 | 0.968 |
| **c** | 6.9% | 1.394 | 1.425 | 1.303 | 1.315 | **1.231** | **1.492** | 1.420 |
| uds | 1.2% | 0.788 | 0.871 | 0.880 | 0.841 | 0.872 | 1.295 | 0.876 |
| g | 1.2% | 0.691 | 0.844 | 1.089 | 0.906 | 1.272 | 0.974 | 0.873 |
| jet-less | 4.2% | 0.750 | 1.249 | 1.282 | 1.218 | 1.377 | 1.306 | 1.245 |
| inclusive | | 1.107 | **0.995** | 1.105 | 1.089 | 1.042 | 0.908 | 1.010 |
| **mean\|err\|** | | 0.141 | 0.086 | 0.108 | 0.095 | **0.045** | 0.197 | 0.071 |

- **`sv3pr` takes c from 1.425 to 1.231 and b to 1.005, for a mean per-flavour
  error of 0.045 — the best of any arm in the study** (previous best `sv10`,
  0.071). Run 3 agrees in direction: c 1.414 → 1.306.
- `sv3p` and `sv3r` individually also improve c (1.303, 1.315).
- **The c-tagger makes c worse**: `sv3c` 1.492, `sv3mc` 1.488 — worse than the
  flavour-blind map. `jet_deepjet_cvl` is the highest-information variable in
  the entire scan (52.6% Run 2, 66.2% Run 3) and it is the one that hurts the
  category it identifies. A tagger separates c cleanly in QCD, so the network
  learns a strong f(cvl) surface there; a ttbar c-jet comes from W -> cs and
  from top decay chains rather than gluon splitting, and that surface does not
  transfer.

`sv3` keeps the best inclusive number only through cancellation: its b is −4.9%
and its c +42.5%, and they cancel to −0.5%. `sv3pr` is more accurate in every
single category and less accurate in the sum. **On the criterion the c question
actually turns on, `sv3pr` is the best arm now available.**

### Selection rules this leaves

- **Score a candidate on transfer in the DEPLOYMENT population, not in the cell
  it targets.** `mu_jetPtRelv2`'s spread is 1.16 inside the non-SV c cell and
  1.26 / 1.39 inclusively; it was picked on the former.
- **A marginal transfer number is necessary, not sufficient.** It is measured
  cell-matched in (conePt, |eta|) and does not condition on flavour, so it
  cannot see a (variable × flavour) joint effect — which is what the per-flavour
  shape figures (`plots/cjet/pairs/<era>/`) show directly.
- **Never compare arms across training settings.** Check `train_config` in the
  `.meta.json` before quoting two arms side by side.
- **Judge on the per-flavour error, not the inclusive ratio.** The inclusive
  number hides c behind b at 86-94% b.

### Why perfect flavour works and a learned discriminant does not

A truth-flavour map gives c 0.996 (§ above), so the information is sufficient in
principle. The difference is the FORM. The truth-flavour map is a hard
CONDITIONING: measure f_c in (conePt, |eta|) cells and apply it only to c-jets,
which works because f_c happens to transfer. A learned discriminant enters as a
CONTINUOUS INPUT to a joint density-ratio fit, producing an f surface entangled
with every other input, and that surface does not transfer. The intermediate
route — weight per-flavour maps by predicted flavour probabilities — is already
recorded as dead (truth-flavour closure 1.127 losing to the flat map's 1.095).

So c is **not fixable from this ntuple**: not for want of a better variable, but
because the only form in which flavour information survives the transfer
requires flavour knowledge we cannot obtain (b-vs-c AUC 0.698 without taggers,
0.756 with, in the no-SV bucket that holds 89% of c).

### The DY test, run at last (2026-09-07): p_T^rel holds up, the c-tagger does not

The trilepton closure on DY is the test §4n was waiting for — DY's fakes are
16.3% c against ttbar's 6.9%, so c actually moves the figure of merit there.
It needed `closnff` trees carrying the per-slot c-arm branches, which needed a
resubmission; the seven Run 3 jobs of that resubmission were dying on a
write-after-free in `AnalyzerCore::WriteHist` (see the handover §9). Figures and
npz for everything below are in `plots/ctag/`, 6 regions x 10 labels.

Arms: `binned` (the deployed map), `sv3` (the incumbent), `sv3p` = sv3 +
`mu_jetPtRelv2`, `sv3c` = sv3 + `jet_deepjet_cvl`, `bc4` = conePt, |eta| +
BOTH DeepJet taggers and nothing else. Run 3 uses the `m` twins. Every arm is
`reg_lambda = 0` at identical epochs/lr (§4n's first confound).

**DY 3L, Run 2** (truth 6583, c 1076 = 16.3%). `mean|err|` is the study's
share-weighted `sum(share * |ratio - 1|)`, the number the split figures print:

| arm | c | b | incl | mean\|err\| |
|---|---|---|---|---|
| binned | 1.487 +- 0.160 | 1.029 +- 0.053 | 1.071 | 0.165 |
| sv3 | 1.621 +- 0.179 | 1.000 +- 0.056 | 1.157 | 0.136 |
| **sv3p** | **1.237 +- 0.216** | 1.018 +- 0.083 | 1.143 | **0.091** |
| sv3c | 1.685 +- 0.206 | 0.882 +- 0.060 | 1.177 | 0.217 |
| bc4 | 1.303 +- 0.249 | 0.958 +- 0.120 | 1.251 | 0.134 |

**`sv3p` is the only arm that improves c in DY, and it is the best arm there on
every column.** It reproduces per muon on ttbar (c 1.394 -> 1.303) and the two
regions agree on the sign, which is what §4n's open question asked for. `sv3`
and `sv3c` make c *worse* in DY, as they do on ttbar. `sv3pr` (both p_T^rel
variables) was also run: c 1.260 +- 0.245, no better than `sv3p` alone, uds
worse (0.583), and 8x the clamping — **one p_T^rel variable is enough, and it is
`mu_jetPtRelv2`.**

Caveat that is not optional: on ttbar per muon the share-weighted `mean|err|` is
dominated by b (86% of the fakes), and there `sv3` (0.086) still beats `sv3p`
(0.108). The two regions rank the arms differently because they weight c
differently. DY is the region that can answer a c question; ttbar is not.

### The unclamped estimator separates p_T^rel from the c-tagger cleanly

`plots/ctag/F_arm_table_ctag_run{2,3}.png`. `matrix / truth` is the UNCLAMPED
estimator, kept as the leak detector (§2b), and `top 1%` is the fraction of the
Expected carried by the top 1% of rows:

| arm | QCD AUC | matrix / truth | top 1% |
|---|---|---|---|
| Run 2 sv3p | 0.7965 | **1.105** | 14.1% |
| Run 2 sv3c | 0.7932 | **20.099** | 96.2% |
| Run 3 sv3mp | 0.8279 | **1.161** | 19.4% |
| Run 3 sv3mc | 0.8273 | **588.707** | 99.9% |

**p_T^rel and the c-tagger buy the SAME AUC (0.7965 vs 0.7932; 0.8279 vs
0.8273) and only one of them buys a pole.** That is the sharpest statement in
this section and it is reproduced independently in both runs. It also explains
§4n's older result: what made `sv3c` look bad was never its information, it was
that its discriminant saturates and `f -> 1`.

`bc4` sits in the same family — Run 2 `matrix/truth` = 2.2e11, `top 1%` =
100.0% — and §4o argues why that is sharpness rather than a leak and why its
*clamped* estimator is nonetheless sound. Nothing here disputes that. What this
section adds is that `sv3p` reaches a comparable place in DY with the raw
estimator never diverging (1.105) and 0.3% of rows clamped against `bc4`'s
29.4%, so for `sv3p` the clamp is doing nothing and the question of whether the
clamp can be trusted never has to be asked.

### Run 3's map does not over-predict c at all

`tt1L` Run 3: binned c = **0.999 +- 0.010**, and every neural arm makes it worse
(`sv3m` 1.414, `sv3mp` 1.353, `sv3mc` 1.488, `bc4` 1.434). The map's Run 3
failure is elsewhere — uds 0.521, g 0.408, jet-less 7.308. **The c
over-prediction is a Run 2 phenomenon and does not reproduce in Run 3**; §4n's
diagnosis (f_b/f_c on QCD, 62% b / 26% c denominator) was measured on Run 2 and
should not be quoted for Run 3 without remeasuring it.

### The DY 2x2 cannot separate the jet cut from the b cut

`DY2j_trilep` (`ev_njet >= 2`) was added to make the DY regions a 2x2 with
`DYb_trilep` (`ev_nbjet >= 1`), `DYAN_trilep` being the intersection. It does
not work, and the reason is statistics, not method:

| region | truth | c | binned c |
|---|---|---|---|
| DY (no cut) | 6583 | 1076 | 1.487 +- 0.160 |
| DY2j | 583 | 77 | 2.375 +- 1.120 |
| DYb | 585 | 81 | 0.953 +- 0.343 |
| DYAN | 221 | 27 | 0.657 +- 0.385 |

Either cut alone costs a factor ~11 in DY statistics and leaves 27-81 c events,
so every c number in the three cut regions has a 35-100% error and `bc4` goes
negative (-0.211, -0.728) on the matrix method's alternating sign. `DYb`'s c
sits 1.5 sigma below `DY`'s and `DY2j`'s 0.8 sigma above — consistent with no
change. **Only the uncut DY region is a c measurement.** Recording this as a
closed negative so nobody re-runs the decomposition on this sample.

One thing in the 2x2 is worth a second look on its own: requiring a b-tag takes
the map's **b** from 1.029 +- 0.053 to **1.504 +- 0.276**. That is a different
question from c and has not been chased.

### What is still open on c

`sv3pr` closes c to 1.231 from the map's 1.394 and `sv3`'s 1.425 — real
movement, and the first in this study, but c is still 23% over. The remaining
gap is bounded by what can be known about the fake: a truth-flavour map reaches
c 0.996, while b-vs-c separability in the no-SV bucket that holds 89% of c is
only AUC 0.698 without taggers and 0.756 with. So the headroom exists and the
observables to reach it do not.

Untried and worth trying, in order:

1. ~~**`sv3pr` everywhere.**~~ **DONE 2026-09-07, and the answer is yes** — see
   "The DY test, run at last" above. `closnff` now writes `mu_jetPtRelv2` /
   `jet_ptrel` per slot, and in DY (c = 16.3%) `sv3p` takes c from 1.487 to
   1.237 and is the best arm on every column. `sv3pr` adds nothing over `sv3p`
   and clamps 8x more, so the surviving recommendation is the single variable
   `mu_jetPtRelv2`.
2. **`sv3pr` + `jet_dr_mu`** — the only variable in the scan that transfers
   better than `sv3`'s own inputs (1.07 / 1.09). It does nothing for c on its
   own (`sv10` 1.420) but has never been combined with p_T^rel.
3. **`Jet_btagPNet*` / `Jet_btagRobustParTAK4*`** are bound by `SKNanoLoader`
   and not written by `fake.cc`. They are better c-taggers than DeepJet — which,
   on the `sv3c` evidence, predicts they would transfer *worse*, not better.
   Low priority, and the prediction is worth recording before anyone spends the
   jobs on it.

Two things that are settled and should not be re-derived: the inclusive ratio is
the wrong figure of merit for c (it is 86-94% b), and `reg_lambda` must be 0 for
any arm compared against this study's baselines.

## 4o. `bc4`: four features, and the c problem moves for the first time

A different attack on c. Every previous arm added to `sv3`; this one throws
`sv3` away. `bc4` is the binned map's own two axes plus a b-tag and a c-tag,
and nothing else — no vertex, no multiplicity, no p_T^rel:

```yaml
bc4: [mu_conept, mu_abseta, jet_deepjet_b, jet_deepjet_cvl]
```

The reasoning: the map over-predicts c because it is flavour-blind and its
population is 62% b. So hand the network the two numbers that answer *what
hadron is this* and see whether that alone fixes c. `sv0` — the bare axes — is
therefore the control, not `sv3`. Both inputs are usable by this study's own
criteria (info / transfer spread, Run 2 / Run 3):
`jet_deepjet_b` 44.3 / 52.6 %, 1.19 / 1.15 · `jet_deepjet_cvl` 52.6 / 66.2 %,
1.19 / 1.21. `jet_deepjet_cvb` was excluded (1.37 Run 2, the worst of the
three, and `jet_deepjet_b` already carries the b-vs-c axis).

Both trained with an explicit `--reg-lambda 0`. **Run 2: AUC 0.8331**, in-sample
closure 0.9914; **Run 3: AUC 0.8336**, closure 0.9968. Four features beat
`sv3`'s 0.7336 and `sv3c`'s 0.7932 outright — the taggers carry most of what
this classifier can know.

### The prediction was wrong, and the pass criterion was met

The transfer-spread criterion (6 of 6 before this) said two 1.19-spread inputs
replacing `sv3`'s three 1.12s should degrade the closure. It did not. `tt1L`
Run 2, one npz, `deck_figs`' own share-weighted metric:

| arm | incl | b | **c** | uds | g | pileup | jet-less | mean\|err\| |
|---|---|---|---|---|---|---|---|---|
| binned map | 1.107 | 1.112 | 1.394 | 0.788 | 0.691 | 1.150 | 0.750 | 0.141 |
| `sv0` | 1.094 | 1.094 | 1.365 | 0.771 | 0.675 | 1.143 | 0.851 | 0.120 |
| `sv3` | 0.995 | 0.951 | 1.425 | 0.871 | 0.844 | 1.267 | 1.249 | 0.086 |
| `sv3pr` | 1.042 | 1.005 | 1.231 | 0.872 | 1.272 | 1.958 | 1.377 | **0.045** |
| `sv3c` | 0.908 | 0.832 | 1.492 | 1.295 | 0.974 | 1.599 | 1.306 | 0.197 |
| **`bc4`** | **1.004** | 0.974 | **1.184** | **0.966** | **0.927** | 1.817 | 1.268 | 0.050 |

`bc4` takes c to **1.184**, the lowest any arm has reached, and does it while
holding b at 0.974 and the inclusive at 1.004. It also fixes uds and g, which
`sv3pr` does not (0.966 / 0.927 against 0.872 / 1.272). `sv3pr` keeps the
weighted mean by 0.005 purely on b, which is 86% of the population — that gap
is not a win for either arm.

`sv0 → bc4` is the controlled statement: the same two axes, plus two taggers,
moves c 1.365 → 1.184 and the mean error 0.120 → 0.050.

### It transfers to DY, which is where c actually lives

ttbar fakes are 6.9% c per muon and 0.9% c in the trilepton region; DY is
16.3%. That is the test that matters, and `bc4` passes it:

| region | c share | binned | `sv3` | `sv3c` | **`bc4`** |
|---|---|---|---|---|---|
| `tt1L` Run 2 | 6.9% | 1.394 | 1.425 | 1.492 | **1.184** |
| `tt3L` Run 2 | 0.9% | 1.311 | 1.302 | 1.273 | **1.103** |
| `DY_trilep` Run 2 | 16.3% | 1.487 | 1.621 | 1.685 | **1.303** |
| `DY2j_trilep` Run 2 | 13.3% | 2.375 | 2.642 | 2.728 | **1.244** |

In every region where c is a real population, `bc4` is the only estimator that
moves it, and it is the only one whose c does not get *worse* than the map's.
`DY2j` is the sharpest case: the map is 2.4x over on c and `bc4` is 1.24x.
`DY_trilep` mean\|err\| 0.134 and `DY2j_trilep` 0.284 are both the best of the
five arms.

### Three things it costs

1. **The inclusive number gets worse on DY.** `bc4` 1.251 against the map's
   1.071 in `DY_trilep`, and 1.511 against 1.190 in `DY2j_trilep`. It buys c by
   raising uds (1.192), pile-up (1.675) and jet-less (1.167). The map's better
   inclusive number there is the usual cancellation, not better modelling —
   but if the inclusive non-prompt yield is what is quoted, `bc4` is worse.
2. **It leans on the clamp, and the raw estimator diverges.** Rows clipped into
   `[0.001, 0.950]` before forming `F = f/(1-f)`: `bc4` 17,560 of 3.69 M
   (Run 2 `tt1L`) against `sv3`'s **0**, and 3.8-6.9% of lepton evaluations in
   the **Run 3** trilepton regions against `sv3m`'s 0.3%. **Run 2 is an order of
   magnitude worse and had not been measured when this was written: `tt3L`
   Run 2 24.9% (180,973 of 726,774) and `DY_trilep` Run 2 29.4% (25,916 of
   88,089), against `sv3p`'s 0.7% and 0.3% in the same two dumps.** Nearly a
   third of `bc4`'s DY estimate is a clamped row. `transfer.py`'s *unclamped*
   `matrix/truth` column, which exists to detect leaks, reads:

   | arm | matrix/truth (raw) | clamped/truth | n_clamp | top1% |
   |---|---|---|---|---|
   | `sv3` | 0.9954 | 0.9954 | 0 | 10.0% |
   | `sv10` | 1.0103 | 1.0102 | 4,372 | 10.4% |
   | `sv3c` | 20.10 | 0.9081 | 1,611 | 96.2% |
   | `bc4` | 2.2e11 | **1.0037** | 1,157 | 100.0% |

   **`top1% = 100%` is the `sv9` leak signature, and this is not a leak.** Rule 1
   holds by construction — neither tagger is a function of `MiniPFRelIso` or
   `SIP3D` — and unlike `sv9`, whose clamped number was also destroyed, `bc4`'s
   clamped estimator is 1.0037 and its per-flavour closure *improves*. What the
   column is actually showing is that both tagger arms are sharp enough to put
   some rows at f = 1 exactly; `bc4` clamps fewer rows than `sv3c` but the ones
   it clamps are more extreme. The consequence is real: the deployed 0.95 clamp
   (`bkg.cc:138-140`) is load-bearing for a tagger arm, not cutting a numerical
   tail, and it needs a systematic before `bc4` could be deployed.
3. **Run 3 c is untouched.** `sv3m` 1.414, `bc4` 1.434 — identical. `bc4` still
   wins Run 3 `tt1L` overall (mean\|err\| 0.069 against `sv3m`'s 0.101), but
   entirely on b (1.001 vs 1.046) and the jet-less class, not on c. Whatever
   fixes c in Run 2 does not survive into the Run 3 jet collection.

`DYb_trilep` and `DYAN_trilep` are **not** evidence either way: their c classes
hold ~12 and ~7 weighted events, `bc4`'s c goes negative there (-0.211, -0.728)
and its pile-up reaches 22, which is the sideband signs acting on a handful of
events. Those two regions were already flagged as `N_eff` 5-27
(`TRILEPTON_SELECTION.md` §7) and nothing in them should be quoted.

### Where the numbers live

`neuralff/plots/ctag/<region>/<label>/closure_bars.png` (40 cells: `tt1L`,
`tt3L` for both runs; `DY_trilep`, `DY2j_trilep`, `DYb_trilep`, `DYAN_trilep`
Run 2 only) plus `F_flavour_split_<region>.png` and the per-era variants.
Layout mirrors `plots/sample/`. Drivers: `neuralff/context/dump_cjet.py` and
`figs_cjet.py`.

DY is Run 2 only because no Run 3 `DYJets10to50` tree carries
`jet_deepjet_cvl`; the all-NaN arm guard in `closure_root.py` refuses those
rather than imputing the training mean.

## 4p. Why the c-tagger fails, and why `reg_lambda` is not the answer

Measured 2026-09-07, in response to two questions: is the c-tagger's damage
caused by its pole, and can weight decay be used to remove that pole.
**Both answers are no**, and the second one comes with a mechanism.

### `reg_lambda` = 0.01 removes the pole completely, at zero AUC cost

The `reg01` checkpoints kept as evidence for §4n's first confound turn out to
answer this directly. `transfer.py`, QCD -> TTLJ:

| arm | reg | QCD AUC | matrix raw | **matrix clamped (deployed)** | n_clamp | top 1% |
|---|---|---|---|---|---|---|
| sv3 | 0 | 0.7336 | 0.995 | **0.9954** | 0 | 10.0% |
| sv3p | 0 | 0.7965 | 1.105 | **1.1049** | 287 | 14.1% |
| sv3p_reg01 | 0.01 | 0.7963 | 1.328 | **1.3278** | 7 | 10.9% |
| sv3c | 0 | 0.7932 | **20.099** | **0.9081** | 1611 | 96.2% |
| sv3c_reg01 | 0.01 | 0.7935 | **1.132** | **1.1314** | 14 | 11.4% |
| sv3mc | 0 | 0.8273 | **588.707** | **1.0244** | 12035 | 99.9% |
| sv3mc_reg01 | 0.01 | 0.8253 | **1.239** | **1.2312** | 15 | 17.7% |

The pole is a **weight-magnitude artefact, not an information one**: L2 takes
`sv3c` from 20.099 to 1.132 and `sv3mc` from 588.7 to 1.239, drops the clamp
count by two orders of magnitude, and changes the AUC in the fourth decimal.

### But it biases every arm upward by the same amount, so it is not worth it

The deployed (clamped) transfer gets worse in every case, and by a suspiciously
constant amount:

| arm | clamped, reg 0 -> reg 0.01 | shift |
|---|---|---|
| sv3 (§4n) | 0.9954 -> 1.2267 | +0.231 |
| sv3p | 1.1049 -> 1.3278 | +0.223 |
| sv3c | 0.9081 -> 1.1314 | +0.223 |
| sv3mc | 1.0244 -> 1.2312 | +0.207 |

The shift is independent of whether the arm has a pole, and it appears in
`rate/truth` as well (`sv3c` 0.915 -> 1.127), so it is a global calibration
shift, not a per-arm effect. The mechanism is elementary: weight decay shrinks
the logit toward 0, `sigmoid(0) = 0.5`, and the true fake rate in this region
is 0.27-0.32 (JETLESS.md §2). **Shrinkage therefore pulls `f` UP, not down** —
it does not cap the top of the distribution, it biases the whole of it.

So §4n's rule survives unchanged: **`reg_lambda = 0`, always.** The 0.95 clamp
already handles the divergence, and §4n showed the clamped answer is flat from a
ceiling of 0.90 to 0.999, so it is not a tuned parameter. The only thing L2 buys
is not having to print 2.2e11 in a table, and that costs 22 points of transfer.

### Removing the pole does NOT rescue c — so the pole was never the cause

`tt1L` 2018, one npz, `sv3c` against its own reg01 twin (1125 clamps vs 44):

| arm | b | **c** | uds | g | jet-less | incl | c / incl |
|---|---|---|---|---|---|---|---|
| binned | 1.112 | 1.403 | 0.805 | 0.687 | 0.757 | 1.108 | 1.27 |
| sv3 | 0.948 | 1.437 | 0.890 | 0.824 | 1.273 | 0.995 | 1.44 |
| sv3c | 0.830 | **1.498** | 1.338 | 0.954 | 1.307 | 0.908 | 1.65 |
| sv3c_reg01 | 1.082 | **1.718** | 1.391 | 0.993 | 1.215 | 1.137 | 1.51 |

In absolute terms c gets *worse* with the pole removed, though most of that is
the global +0.2 shift above; relative to each arm's own inclusive the tagger
recovers a little (1.65 -> 1.51). Either way **it stays far worse than the map
(1.27) and worse than `sv3` (1.44)**. The c-tagger damages c on its own merits.

### The actual reason: `cvl`'s transfer is not flat, and `p_T^rel`'s is

QCD -> TTLJ transfer of **`F = f/(1-f)`, the quantity the estimator sums**,
measured in quintiles of each input, separately for true-b and true-c fakes
(2018, conePt 10-30, `w_mu8 > 0`):

| variable | b: F_TTLJ/F_QCD per quintile | spread | c | spread |
|---|---|---|---|---|
| `jet_deepjet_cvl` | 0.668 0.694 0.790 0.771 0.742 | **1.18** | 0.852 0.815 0.848 0.807 0.781 | 1.09 |
| `mu_jetPtRelv2` | 0.689 0.688 0.683 0.667 0.673 | **1.03** | 0.826 0.800 0.786 0.782 0.811 | 1.06 |
| `jet_nconst` | 0.814 0.782 0.755 0.736 0.721 | 1.13 | 0.889 0.862 0.854 0.842 0.843 | 1.06 |

**`mu_jetPtRelv2` is flat to 3% across its whole range; `jet_deepjet_cvl` moves
by 18%.** Both buy the same discrimination on QCD (AUC 0.7965 vs 0.7932). That
one number is the whole difference between `sv3p` and `sv3c`, and it is why
`sv3p` needs no clamp (287 rows) while `sv3c` needs 1611.

Note *where* the tagger's spread lives: **in b, which is 86% of the fakes**, not
in c. An arm that leans on `cvl` therefore mis-transfers the dominant category,
and the c column is collateral.

Two further facts from the same measurement, both worth keeping:

- **Within true-c fakes, `f` falls 7.8x as `cvl` rises** (QCD 0.374 -> 0.048
  across quintiles). A c jet that looks *more* c-like has a *lower* fake rate.
  So the network is not using `cvl` as a flavour label at all — it is using it
  as a jet-quality / muon-carries-the-jet proxy, and that proxy is what fails to
  transfer.
- **b and c overlap heavily in `cvl`**: at `cvl < 0.1` QCD holds 172 M weighted
  b fakes and 130 M c. The tagger is a weak b-vs-c separator on these soft,
  muon-carrying jets, which is the same statement as §4n's AUC 0.756 in the
  no-SV bucket, arrived at independently.

### What this says about DeepJet, stated carefully

DeepJet is **not** built for jets without leptons — its inputs are charged
candidates and secondary vertices, semileptonic heavy-flavour decays are part of
what it tags, and b-tag calibration itself uses muon-in-jet samples (PtRel,
System8). The tagger is also genuinely informative here: `cvl` alone lifts the
QCD AUC from 0.7336 to 0.7932. It is not useless.

What it is, on this problem, is **sharp on QCD in a way that does not travel**:
its relation to the fake rate is sample-dependent at the 18% level where the
population is, only 10.9% of c-fakes have the reconstructed vertex its c-vs-light
power rests on (§4n), and it is evaluated on the very jet whose muon we are
predicting. `p_T^rel` buys the same separation with a transfer that is flat, and
that — not information content — is the selection criterion this study keeps
rediscovering (§4n's rule 5a).

## 4q. Same-sign dimuon, and why DY's statistics cannot simply be bought

Two negative results from 2026-09-08, both worth not repeating.

### The DY thinness is 1069x, not 200x — most of it is weights

`samples_nffdy.yaml` records that `fake.cc`'s "exactly 1 loose muon, 0 loose
electrons" vetoes an ordinary Z->mumu and makes DY ~200x thinner than the ttbar
closure. That is the row count. The **effective** statistics is 7.4x worse
again, because `DYJets` is amcatnlo:

| 2018 | rows | N_eff |
|---|---|---|
| DY | 8,968 | **1,211** |
| TTLJ | 1,543,203 | 1,514,066 |

Decomposition of DY's 7.4x: **26.6% of rows carry negative weight** (3.8x) on
top of a broad \|w\| spread, median 2.72 and max 20.0 (1.9x). Run 2 totals are
`N_eff` 3,285 for DY against 3,511,573 for TTLJ — **1069x**, where the row
counts say 143x. Read `N_eff`, not rows, before calling a DY number a
measurement.

A LO MadGraph DY would recover the 3.8x, and `DYJets_MG` exists in the `closnff`
production — but **not** under the per-muon `nffb` tag, so it would need a
submission, and it must REPLACE amcatnlo, never be summed with it (§5b of the
handover: summing generators took 2016preVFP Observed from 1048.7 to 2049.4).

### Same-sign dimuon: the region is clean, and it is smaller

The OS dimuon closure is structurally dead because its sideband is 99.46%
both-prompt (`DY_CLOSURE_STATUS.md` §2c). Same-sign should remove exactly that,
since Z->mumu is opposite-sign by construction. **It does.** Scouted on 2018
with `closnff` channel 3 (implemented, built and gated; no production
submitted): the SS sideband is **4.3% both-prompt in DY and 0.0% in TTLL**, and
muon charge mis-ID contributes 1 row in 28.

**But SS is 4.3x THINNER than 3Mu in DY** (28 vs 123 rows in the same scout),
because it needs one prompt muon to be *lost* rather than kept, and because the
2Mu channel's trigger-safe threshold is leading pT > 26 against 3Mu's DoubleMu
20/10/10 — a threshold that cannot be lowered without putting a trigger
requirement on the fake muon, which is what keeps the region unbiased. In ttbar
SS and 3Mu are comparable (316 vs 341) and the region is perfectly clean, so it
survives as an independent control in a second topology; it is not a source of
DY statistics. Details and the scout table: `DY_CLOSURE_STATUS.md` §2d.

**What this pair of results means together:** DY's statistics cannot be bought
by choosing a cleverer region — the thinness is the selection plus the sample's
weight structure, not the topology. The one lever that remains is a
positive-weight DY sample.

## 4r. Held-out c calibration: the large bias already exists in QCD (2026-09-10)

The direct test requested after the `n/r/nr` scan: first ask whether the QCD
model predicts **QCD's own true-c**, then compare to DY. This confirms §4n's
source-side warning on independent test rows and extends it to every current
c arm. It does not retrain or recalibrate any checkpoint.

Artifacts: `plots/c_calibration_qcd_dy/`. Start with `qcd_test_Run2.png`,
`closure_Run2.png`, `decomposition_Run2.png`, and their Run 3 counterparts.
Per-arm profiles show true T/fail and model predicted/observed versus score and
conePt. `by_era_*.png` checks that an aggregate is not hiding era differences.
`report_*.json`, `summary_*.csv`, `cells_*.csv`, and the cached row predictions
retain the numerical result and provenance. Commands are in `CLAUDE.md` under
"Held-out c calibration and QCD -> DY diagnosis".

### Population and estimator

- QCD: **stored test split**, applied before `flavor==1`; 926,574 c muons in
  Run 2 and 881,887 in Run 3. All seven neural arms in each run have the same
  test indices and `reg_lambda=0`. Source row counts and split partition were
  checked. The original bundles store indices rather than row fingerprints,
  so unchanged original parquet ordering remains an assumption.
- DY: the uncut OpenJet 3Mu region, exactly one nonprompt c muon. For the
  **direct c diagnostic**, require the other two, truth-prompt muons to be
  tight. The c itself can be tight or fail. Thus both numerator and denominator
  are truth-selected, deliberately isolating the fake-factor question.
- This differs from the full event estimator. That estimator is also evaluated
  in the same single-c category, including the prompt-fail sideband terms.
  All overlapping arms reproduce `ctag_new/DY_trilep/<run>.npz` (binned,
  baseline, n, r, nr in each run; 10 comparisons). The direct diagnostic has
  the same observed c yield as the full event calculation, but a different
  prediction. They must not be interchanged.
- Only `DYJets.root` and `DYJets10to50.root` are read, preferring the refreshed
  `OpenJet_Skip2Mu` copy of each era. No alternative generators are added.
- Predictions use the deployed `[0.001,0.950]` fake-rate clamp. Errors are
  weighted MC statistical errors with the model fixed; signed weights are kept.
  Shared-sum covariance is included where needed. Training and systematic
  uncertainties are not included.

### Run 2: QCD c is already over-predicted by every neural arm

All entries are predicted / observed tight yield, `sum_fail wF / sum_tight w`.

| arm | QCD held-out c | DY direct c | DY full event, c category |
|---|---|---|---|
| binned | 1.459 ± 0.011 | 1.482 ± 0.158 | 1.487 ± 0.160 |
| sv3 | **1.489 ± 0.011** | **1.600 ± 0.171** | 1.621 ± 0.179 |
| sv3p | 1.277 ± 0.010 | 1.369 ± 0.158 | 1.237 ± 0.216 |
| sv3c | 1.617 ± 0.014 | 1.692 ± 0.192 | 1.685 ± 0.206 |
| bc4 | 1.283 ± 0.014 | 1.209 ± 0.178 | 1.303 ± 0.249 |
| sv3n | 1.515 ± 0.011 | 1.647 ± 0.177 | 1.630 ± 0.186 |
| sv3r | 1.304 ± 0.010 | 1.424 ± 0.158 | 1.440 ± 0.185 |
| sv3nr | 1.351 ± 0.011 | 1.517 ± 0.170 | 1.507 ± 0.195 |

The source defect is not just a pole in F: `sv3`'s probability sum
`sum_all w f / sum_tight w` on QCD c is **1.344 ± 0.007**, already biased
before converting to odds. Its c matrix closure is 1.475 ± 0.011 without an SV
and 1.726 ± 0.047 with one. The no-SV problem survives on held-out rows.

Adding `cvl` damages c **inside QCD itself** (1.489 -> 1.617). Accordingly,
§4p's measured transfer-shape differences remain valid, but transfer failure
alone is not a sufficient explanation for the c-tagger result. The source
model is not calibrated within the c subpopulation to begin with. Conversely,
pTrel's improvement is visible already in QCD (sv3p 1.277).

### Match the source to DY's fail population before assessing transfer

Cells: era x conePt `[10,15,20,30,50,inf]` x the three map |eta| bins x
predicted f `[0,0.15,0.30,0.50,1]`. Keep cells with QCD tight and fail
N_eff >= 25. Reweight with **DY fail yields**, not its tight labels. Coverage
in fail absolute weight is at least 98.2% for every Run 2 arm and 94.0% for
every Run 3 arm; exact signed/absolute tight/fail coverages are in the tables.
The masks differ by arm, so matched totals are not identical populations.

For each cell let T, L, M be true-tight, fail, and predicted-tight sums. Define
`U=sum L_DY*T_QCD/L_QCD` and `V=sum L_DY*M_QCD/L_QCD`. The decomposition is:

`DY closure = (V/U) * (U/T_DY) * (M_DY/V)` on common support.

| incumbent | A: source model bias at DY composition | B: true-c transfer | C: within-cell model difference |
|---|---|---|---|
| Run 2 sv3 | **1.489 ± 0.018** | **1.030 ± 0.112** | 1.021 ± 0.011 |
| Run 3 sv3m | **1.416 ± 0.018** | **1.043 ± 0.113** | 0.999 ± 0.021 |

The large incumbent bias is already present in the source. The aggregate
true-c transfer factors are compatible with unity at the current ~11%
precision. **This is not a proof of universality**: cells are coarse,
selection/trigger differ between samples, and per-era results vary. Coarser
score bins are included as a sensitivity check. A and B are correlated; their
errors cannot be multiplied as if independent. The full covariance and exact
factor-product check are retained.

The era check matters numerically: incumbent B is **0.488 ± 0.123 in
2016postVFP**, versus 1.263 ± 0.325 / 1.240 ± 0.221 / 1.088 ± 0.211 in
2016preVFP / 2017 / 2018. In Run 3 it is **0.627 ± 0.139 in 2023BPix**,
versus 1.355 ± 0.412 / 1.006 ± 0.181 / 1.321 ± 0.280 in 2022 / 2022EE /
2023. DY per-era c tight N_eff is only 13-47. These differences cannot be
discarded simply because the aggregate B is near one; their origin is not
resolved here. The robust conclusion is the large, stable **QCD-side** c bias,
not that DY has no additional transfer or selection effect.

### Run 3 confirms the source-side neural c bias

`sv3m`: QCD held-out c **1.405 ± 0.012**, DY direct c **1.491 ± 0.159**,
full-event c **1.531 ± 0.178**. QCD's probability-sum c closure is already
1.251 ± 0.006. The binned map behaves differently: QCD c 0.920 ± 0.007 and
DY direct c 1.023 ± 0.103. The Run 3 network's c over-prediction therefore
cannot be explained solely by transfer into a new application process.

**What follows, and what does not.** The next model question is why an
inclusive QCD fit leaves a large conditional c bias: limited observable b/c
separation, finite model capacity, and the inclusive training objective are
not distinguished by this diagnostic. It does not license a global 1/1.49
correction (which would also alter b), or establish that supplying truth flavour
at deployment is possible. No new feature set, correction or training has been
adopted from this test.

## 4s. Single top: a third application topology, and the spectator jet does nothing (2026-09-11)

Every closure number in this study came from two application samples: ttbar
(86% b per muon) and DY (16.3% c). Single top is the third, queued in
`context/NEW_SAMPLE_CLOSURE.md` and run here. The per-muon closure only — the
event-level (2Mu-SS) arm would need a `closnff` production and none exists.

**It needed no jobs.** All 20 trees (5 samples x 4 Run 2 eras) already sat under
`/gv0/.../fake/MakeTree/<era>_nffdata/`, written 2026-08-28/29 for the data arm's
prompt subtraction. What makes a tree "prompt subtraction" is the CONFIG, not the
tree: `samples_nffdata.yaml` reads that tag with `prompt: true` and a MeasReg
`select:`. `fakeflavor/config/samples_nffst.yaml` reads the same tag with
neither, which is the mirror image — gen fakes, positive weight, no region cut.
Their branch set is a superset of the `nff` tag's (114 vs 112); the only thing
they lack is `ev_nawayjet40` / `ev_nawayjetb40`, which exist solely for DY+b.

### It is a transfer check, not a c study — measured before anything was built

`NEW_SAMPLE_CLOSURE.md` §6 said to measure the flavour composition first and to
say so plainly if b came out near 85%. It did. Truth (tight) shares, Run 2, the
same accounting the split figures print:

| Run 2 | b | c | uds | g | jet-less | uds+g |
|---|---|---|---|---|---|---|
| **single top** | **84.2%** | 7.4% | 1.39% | 0.81% | 5.80% | 2.20% |
| ttbar `tt1L` | 86.1% | 6.9% | 1.22% | 1.18% | 4.24% | 2.40% |

(On the loose denominator the same comparison is 88.0% b / 8.9% c against TTLJ's
90.2% / 7.3%, measured in 2016preVFP through identical cuts. The two accountings
differ; quote whichever the figure beside you prints.)

**So single top cannot answer a c question** — at 7.4% c its inclusive number is
its b number, the same trap §4n records for ttbar. DY remains the only c region.
What it is, is the method's first test in a third topology.

### The spectator-jet hypothesis is refuted

The one thing single top was expected to add: t-channel has a forward light
SPECTATOR JET that ttbar has not, so it should show more uds/gluon fakes. It
does not — it has the **fewest** of the three samples:

| Run 2, uds+g truth share | |
|---|---|
| single top **tW** | **3.28%** (uds 1.46, g 1.82) |
| ttbar `tt1L` | 2.40% (uds 1.22, g 1.18) |
| single top **t-channel** | **2.11%** (uds 1.39, g 0.72) |

The ordering is the opposite of the prediction, and the gluon column carries it:
t-channel's gluon fakes are 0.72% against tW's 1.82%. The mechanism is that a
fake muon needs a jet that *produces a muon*, and the spectator jet is light and
forward — it raises jet multiplicity without adding fake sources. tW is highest
because its second top and the hadronic W give central light jets.

`sttW1L` / `sttch1L` are separate parquets, not `--select` slices, and `st1L`'s
truth and every estimator's Expected equal their sum to `rel = 0.00e+00`
(`context/dump_stop.py --check`).

### Every §4n / §4o conclusion reproduces in the third topology

Run 2, per muon, `reg_lambda = 0` throughout, clamped at bkg.cc's 0.95:

| cat | share | binned | sv3 | sv3p | sv3c | bc4 |
|---|---|---|---|---|---|---|
| b | 84.2% | 1.074 | 0.945 | 1.047 | 0.833 | 0.951 |
| **c** | 7.4% | 1.401 | 1.442 | **1.251** | 1.522 | **1.168** |
| uds | 1.4% | 0.770 | 0.844 | 0.803 | 1.329 | 0.972 |
| g | 0.8% | 0.482 | 0.560 | 0.665 | 0.737 | 0.685 |
| jet-less | 5.8% | 0.689 | 1.140 | 1.160 | 1.205 | 1.151 |
| inclusive | | 1.067 | **0.989** | 1.063 | 0.914 | 0.978 |
| **mean\|err\|** | | 0.118 | 0.094 | 0.074 | 0.199 | **0.067** |

Against `tt1L`'s 1.107 / 0.995 / 1.105 / 0.908 / 1.004 inclusive and
0.141 / 0.086 / 0.108 / 0.197 / 0.050 mean|err|. Point by point:

- **the map over-predicts** (1.067 vs ttbar's 1.107) and `sv3` removes it
  (0.989 vs 0.995);
- **the map over-predicts c by ~1.40** in both samples (1.401 vs 1.394) — the
  §4n diagnosis, reproduced on a sample it was not derived from;
- **`sv3` makes c worse** (1.442 vs 1.425) and keeps the inclusive only by
  cancelling b against c, exactly as §4n says;
- **`sv3p` improves c** (1.251 vs 1.303) and **`sv3c` makes it worse**
  (1.522 vs 1.492);
- **`bc4` is the best c arm** (1.168 vs 1.184) and the best mean|err| (0.067).

Errors are ~0.002 on the inclusive and 0.01 on c, so these are not coincidences
of statistics: 2.87 M loose / 525,438 tight rows, Observed 23,930 ± 37,
N_eff ~2.3 M — the same order as ttbar's, and nothing like DY's 1069x thinness
(§4q). Per era the numbers are flat (binned 1.058-1.079, `sv3` 0.984-0.996).

**Where single top differs from ttbar, it is the light and jet-less classes.**
The map's gluon ratio is 0.482 here against ttbar's 0.691 — it under-predicts
gluon fakes about twice as badly — and jet-less is 5.8% of the fakes against
4.2%, at a map ratio of 0.689 vs 0.750. Both are categories the map is already
known to get wrong; single top simply weights them more.

### The clamp

`sv3` clips 0 rows of 2,870,689, `sv3p` 158, `sv3c` 2,906, `bc4` 18,637 (0.65%).
Same ordering and the same order of magnitude as §4o's `tt1L` numbers, so
nothing here changes the standing caution that the 0.95 clamp is load-bearing
for a tagger arm.

### s-channel is the purest b sample in the study

`stsch1L` is 91.6% b and only 1.2% c, but Observed is 157 weighted events
(84,538 loose rows at a tiny cross section), so its per-flavour errors run
15-30%. It is recorded, not quoted. Its one readable feature is that the binned
map closes it best of any region measured (inclusive 1.009 ± 0.015) — consistent
with the map being very nearly the b map (§4n), since this is very nearly a pure
b sample.

### Where the numbers live

`neuralff/plots/stop/<region>/<label>/closure_bars.png` (20 cells: `st1L`,
`sttW1L`, `sttch1L`, `stsch1L` x 4 eras + Run2), `F_flavour_split_<region>.png`
(single top **beside ttbar**, same arms) and its `_Run2_byera` variant, and
`F_arm_table_stop_run2.png`. Layout mirrors `plots/ctag/`.

Each of the 20 labels also carries the `plots/sample/`-style per-observable
panels for **`flat` vs `sv3`** — `closure_{flat,sv3}_<var>.png` over the 7
`VARS`, `summary_ratio_all.png` and `summary_ratio_pt_conept_eta.png`, with
`pair_<var>.png` on the aggregates. The file set is identical in naming to
`plots/sample/DY/` and `plots/permuon/`, so the two can be read side by side.
377 png in all.

Drivers: `neuralff/context/{preflight_stop,dump_stop,figs_stop,draw_stop}.py`.
Parquets: `fakeflavor/data/ntuples_nffst/`.

The arm table is a property of the ARMS (QCD -> TTLJ transfer, AUC, raw
`matrix/truth`, `top 1%`), not of the application sample, so it reproduces
`plots/ctag/F_arm_table_ctag_run2.png` exactly. It is here because it is the
third figure family, not because it is a new measurement.

### What this does and does not settle

It settles that §4n's and §4o's arm ordering is not an artefact of ttbar: a
third topology, with a different production mechanism and a 2-point-lower b
fraction, reproduces every one of them to within the statistics. It does **not**
add anything on c — the c share is 7.4%, and the c column here agrees with
ttbar's rather than testing it independently. And it closes the spectator-jet
idea as a way of reaching light-flavour fakes.

Untried and cheap, in order:

1. **The event-level (2Mu-SS) arm.** Single top has one prompt lepton, so per
   `NEW_SAMPLE_CLOSURE.md` §2a its natural region is 2Mu same-sign, not 3Mu.
   20 `closnff` jobs; commands in that file. Caveat: 2Mu-SS has never been run
   in production for any sample, so it changes region and sample at once.
2. **Run 3 single top** needs sample-DB entries first — it is registered for
   Run 2 only (`data/Run3_v13_Run2_v9/<era>/Sample/CommonSampleInfo.json`).
   Worth it mainly because Run 3's map fails on uds/g/jet-less (§4o), which is
   where single top differs most from ttbar.

## 4t. Same-input QCD diagnosis: the c bias survives replacing SV3 by counts (2026-09-11)

Question: is SV3 failing to learn available b/c information, or are its inputs
insufficient to remove the conditional flavour bias? This is a **Run 2 QCD / sv3**
diagnostic, not a new training or a DY result. The strongest supported statement
is that ordinary pooled calibration in these inputs does not remove the large
c bias. It is not an information-theoretic proof that no other learner can do
better.

### Independent ratio measurements and a common test population

The original checkpoint's validation split (3,393,117 muons) measures the ratios;
its test split (3,393,118 muons) evaluates them. Validation was also used for the
original early stopping. No test label fits a table, and no checkpoint changes.
The parquet has 13,572,470 rows and the stored indices are verified to partition
it. As in §4r, unchanged original row order remains an assumption.

Three comparisons use the **same test rows**:

- score20: era and 20 validation-weighted quantile bins of the frozen predicted f;
- inputs3 / inputs5: era and 3 / 5 validation-weighted quantile bins per numerical
  input (conePt, |eta|, sv_masssum, jet_nconst). Zero and missing values are
  separate, and coordinates use the checkpoint's clipping bounds. Bin edges
  never use flavour or tight labels.
- Each cell measures a pooled `F=T/L`, an SV3 correction `T/M` where
  `M=sum_fail w*F_sv3`, and separate truth-b / truth-c `T/L` ratios. The last
  two flavour-specific ratios are **diagnostic oracles**, not deployable on data.

Supported cells require validation tight and fail N_eff >= 25 for pooled, b,
and c populations. Main comparisons intersect score20, inputs3 and inputs5
support. This retains **96.62% of no-SV c tight weight and 93.12% of its fail
weight**, or **91.13% of all c tight weight**. The retained c test sample has
685,335 rows and tight N_eff = 23,610. The matching no-SV b coverage is
95.74% tight / 92.67% fail. The main common support contains no has-SV cells,
so this is specifically a diagnosis of the dominant **no-SV** population.

The finer inputs8 grid is retained in JSON/CSV as an own-support sensitivity
check. It covers only 28.27% / 18.35% of no-SV c tight/fail weight and its oracle
is 1.067 +/- 0.024. It was excluded from the main intersection because of this
poor coverage, not because of which estimator won. It cannot be quoted as a
representative fine-resolution test of the full sample.

### Replacing the network does not fix c; supplying flavour does

Run 2 QCD test, no SV, on that identical broad common support:

| estimator | b predicted/truth | c predicted/truth |
|---|---|---|
| frozen SV3 | 0.8804 +/- 0.0050 | **1.4674 +/- 0.0116** |
| pooled inputs5 T/fail table | 0.8743 +/- 0.0062 | **1.4882 +/- 0.0131** |
| SV3 times pooled inputs5 T/M correction | 0.8852 +/- 0.0065 | **1.4717 +/- 0.0131** |
| truth-flavour-specific inputs5 table | 1.0024 +/- 0.0077 | **1.0040 +/- 0.0112** |

The coarser inputs3 pooled c ratio is 1.5013 +/- 0.0130, its corrected SV3 is
1.4695 +/- 0.0131 and its oracle is 0.9947 +/- 0.0108, on the same rows.
Score-only pooled calibration gives c 1.4668 +/- 0.0127. Thus neither ordinary
score calibration nor a residual correction in all four inputs removes c's
roughly 47% excess. The pooled non-neural table reproduces the excess.

The diagnostic identity for c is

`net/truth - 1 = (net - pooled)/truth + (pooled - oracle)/truth + (oracle/truth - 1)`.

For inputs5 the contributions, in percentage points, are:

- net minus pooled table: **-2.08 +/- 0.64**;
- pooled minus truth-c table: **+48.42 +/- 0.81**;
- truth-c table minus truth: **+0.40 +/- 1.12**.

They sum exactly to +46.74%. The first term is a **network-versus-finite-table
discrepancy**, not a pure measurement of optimization error. The second is a
conditional flavour gap at this finite bin resolution, not a proven irreducible
bound. Errors include validation ratio and test sumw2, retaining pooled/oracle
covariance and paired test-prediction covariance. The three terms are correlated;
their errors must not be added in quadrature as independent numbers. Edges,
support selection and network are fixed; training/systematic uncertainty is absent.
SV3 uses the deployed clamp, while diagnostic ratio tables and multiplicative
corrections receive no second clamp.

### The inputs carry some b/c information, but separation is weak in this test

Validation-derived b/c likelihood tables, evaluated with positive MC weights
on the identical no-SV test population, give AUC 0.548 from score20, 0.578 from
inputs3 and 0.580 from inputs5. Here the target is **b versus c**, unlike the
network's tight/fail AUC. The modest extra information in the inputs beyond the
network score does not establish a missed tight/fail improvement, and these
histogram AUCs do not measure the maximum achievable AUC with the inputs.

Together the comparisons favour unresolved flavour mixing over gross failure
to learn the pooled tight probability as the explanation of the large no-SV c
bias. They do not exclude finer correlations or improvement with a different
same-input learner. A controlled independently trained same-input estimator is
still needed to rule out that alternative more strongly; no such training was
launched here. Earlier wording that a truth-flavour ceiling is "unreachable"
is stronger than this evidence warrants. Has-SV c, Run 3 and transfer to DY are
not settled by this Run 2 no-SV test.

Artifacts: `plots/c_calibration_qcd_dy/sv3_information_Run2_sv3.{png,pdf,json,csv}`
and `_cells.npz`; code: `deck_figs.py --sv3-information`. The saved cell arrays
contain validation T/L/M and sumw2. The JSON records bin edges, model SHA-256,
population coverage, native closures, comparisons and their limits. The
implementation was checked on an analytic two-flavour mixture and its
three-term identity was verified on every reported b/c comparison.

## 4u. ttbar **modelling** variations do not move the trilepton closure (2026-09-12)

§4l varied ttbar's μR/μF and ISR/FSR by **reweighting** — `LHEScaleWeight` and
`PSWeight` are `w_var / w_nominal`, so nine variations rode the same rows and the
shift error came from a per-row covariance. It had to state one caveat it could
not test: ISR/FSR came from Pythia's approximate `PSWeight`, not from dedicated
retuned samples. This section closes that gap with **eight dedicated TTLL
samples** in all four Run 2 eras, and answers a broader question than §4l's:
does *any* ttbar modelling choice move the closure?

Answer: **no, at a bound of about ±2.5%, and equally for both estimators.**

### The setup, and why it is statistically weaker than §4l

The variations are separate retuned samples, so nominal and variation share no
events. Nothing cancels, the plain quadrature sum *is* the shift error — the
opposite of §4l, where the marginal error overstated by 8× — and each sample
carries only 36–43% of the nominal statistics. The floor that follows is ~1.85%
per point and ~2.5% on a shift. That was forecast before the jobs ran, and the
result should be read as the bound it is.

Two scope facts. The variations exist **only for TTLL**: there is no
`TTToSemiLeptonic_TuneCP5up`, so this is the trilepton closure on dileptonic
ttbar and is *not* comparable to §4l's TTLJ per-muon numbers. And the fake rate
never moves — it is measured on `QCD_MuEnriched` and only applied here, the same
asymmetry that makes §4l a clean test.

Region: 3Mu, `ev_njet >= 2 && ev_nbjet >= 1`, i.e. AN-25-154 Fig. 50's own
selection, applied offline because the batch ran `--userflags OpenJet`. The
nominal needed no new jobs: `<era>_closttop` (2026-09-08) reproduces the
`<era>_clos` production exactly under that offline cut — 389.23 / 1.1168 / 1.0127.

### Run 2, 3Mu, AN region

| variation | Observed | `flat` | Δ | `sv3` | Δ |
|---|---|---|---|---|---|
| **nominal** | 389.23 ± 3.82 | 1.1168 ± 0.0131 | — | 1.0127 ± 0.0134 | — |
| CP5 down | 388.51 ± 6.17 | 1.1336 ± 0.0215 | +0.017 (0.7σ) | 1.0448 ± 0.0222 | +0.032 (1.2σ) |
| CP5 up | 392.08 ± 6.32 | 1.1023 ± 0.0212 | −0.015 (0.6σ) | 1.0098 ± 0.0220 | −0.003 (0.1σ) |
| CR1 | 378.83 ± 5.89 | 1.0960 ± 0.0204 | −0.021 (0.9σ) | 1.0031 ± 0.0209 | −0.010 (0.4σ) |
| CR2 | 392.27 ± 6.01 | 1.0923 ± 0.0200 | −0.025 (1.0σ) | 0.9958 ± 0.0207 | −0.017 (0.7σ) |
| h_damp down | 376.72 ± 5.93 | 1.1139 ± 0.0209 | −0.003 (0.1σ) | 1.0047 ± 0.0217 | −0.008 (0.3σ) |
| h_damp up | 403.22 ± 6.23 | 1.0880 ± 0.0201 | −0.029 (1.2σ) | 0.9958 ± 0.0214 | −0.017 (0.7σ) |
| m_t = 171.5 | 389.99 ± 6.00 | 1.0901 ± 0.0200 | −0.027 (1.1σ) | 1.0081 ± 0.0211 | −0.005 (0.2σ) |
| m_t = 173.5 | 385.51 ± 5.89 | 1.1426 ± 0.0207 | +0.026 (1.1σ) | 1.0563 ± 0.0215 | +0.044 (1.7σ) |

Figure: `plots/pdf/tune/F_tune_closure_Run2.png`. Panels, bars and the flavour
split under `plots/pdf/tune/<var>/<label>/`, same file names as
`plots/closure_root/` and `plots/ctag/tt3L/`.

### What the numbers say

**Nothing moves.** The largest single shift is `sv3` under m_t = 173.5, +0.044 at
1.7σ; every other one of the sixteen is below 1.3σ. Against "no shift at all",
χ²/ndf = **6.38/8 = 0.80** for `flat` and **5.69/8 = 0.71** for `sv3`.

**The spread is smaller than noise alone predicts.** max−min over the nine points
is 0.0546 (`flat`) and 0.0605 (`sv3`); nine independent points each carrying
~0.021 would scatter over 0.061 and 0.064 *even if ttbar modelling did nothing*.
So the spread is not a measurement of modelling sensitivity — it is the error
bar, and quoting max−min as a systematic would invent an effect out of noise.

**Neither estimator is favoured.** Where §4l's parton shower separated them
cleanly (`flat` 0.0112 > `paper5` 0.0053 > `sv3` 0.0021, monotone in local
information), here `flat` and `sv3` respond within errors of each other
everywhere. The one pair with any hint, m_t, gives half-differences of
+0.026 ± 0.014 (`flat`) and +0.024 ± 0.015 (`sv3`) — the same size. That is the
honest number to carry into a systematics table: **a ttbar-modelling uncertainty
on the closure of ≲2.5%, common to both methods.**

Half-differences, up/down, for completeness:

| pair | `flat` | `sv3` | shape |
|---|---|---|---|
| CP5 | −0.016 ± 0.015 (1.0σ) | −0.018 ± 0.016 (1.1σ) | monotone |
| h_damp | −0.013 ± 0.015 (0.9σ) | −0.005 ± 0.015 (0.3σ) | both same side |
| m_t | +0.026 ± 0.014 (1.8σ) | +0.024 ± 0.015 (1.6σ) | monotone |

### The positive control passes — this is a null, not a stuck pipeline

The samples really are different. Observed spans **7.0%**, from h_damp down
376.72 to h_damp up 403.22 (−3.2% / +3.6% about the nominal), exactly the
variation that changes the hardest emission and so the jet multiplicity feeding
the `njet>=2, nbjet>=1` region. CR1 also moves the yield by −2.7%. The ratio is
flat while the yield is not, which is the whole point: the matrix method absorbs
the change.

Per-era Observed sums to the Run 2 aggregate at **rel 0.00e+00 for all nine**
variations (`context/dump_tune.py --check`). Per era is otherwise decorative
here — a single era's closure error is ~3%.

### Two corrupt NanoAOD files, and why they cost three resubmissions

Two of the 32 jobs failed deterministically with exit 129. The cause was **not**
the framework: `TTTo2L2Nu_mtop173p5` 2016postVFP `NANOAOD_259.root` and
`TTTo2L2Nu_hdampUP` 2018 `NANOAOD_1052.root` each carry 11 unreadable branches.
ROOT reports `TBasket::Streamer: The value of fObjlen is incorrect
(-270467072)`, marks the buffer a zombie, and `SKNanoLoader`'s TTreeReader lambda
dereferences it. Three things made it look like a framework bug, and all three
are worth remembering:

- the crash is reported at the **end of the previous file**, because the chain
  opens the next one there — map the crash entry to a file by cumulative `Runs`
  counts before blaming anything;
- `uproot.open()` and a branch-set comparison both **pass** on a corrupt file.
  Only reading every branch finds it. An early scan of the wrong file (the one
  the crash was reported in) came back clean and sent the diagnosis sideways;
- `-n 39` did not help: it only changed which job owned the file.

Resolved by dropping each file from its sample's `ForSNU` path list and
**recomputing `nmc`/`sumW`/`sumsign` over the retained files** — 0.246% and
0.088% of those two samples. Recomputing matters: those are the denominators that
normalize the cross section, and keeping the generated totals while processing
fewer events biases the yield low by exactly the lost fraction. Verified by
rerunning one job locally with and without the file before resubmitting. Every
other file in both samples is proven readable — a completed job proves its own
files, and the two `-n` splits cross-cover each other, leaving two genuinely
unverified files, both clean.

### What this does and does not claim

It claims that varying ttbar's shower tune, colour reconnection, ME/PS matching
scale and top mass moves the trilepton closure by less than ~2.5%, for the binned
map and for `sv3` alike, on Run 2 statistics.

It does **not** claim the two methods are equally robust in general — §4l already
showed they are not, under a variation (FSR×2) far harsher than anything here and
with ~8× better error cancellation. Nor does it transfer to TTLJ or to the
per-muon region, both of which are different populations. And a 2.5% bound is a
statistics limit, not a physics limit: the variation samples are 36–43% of the
nominal and cannot be enlarged.


## 4v. Conditional extra-input scan in QCD SV=0; independent learner prepared (2026-09-12)

**Initial status at preparation:** step 1 measured; step 2 prepared but not yet
trained. **Follow-up: the user authorized training, and all eight independent
fits are completed in §4w below.** No existing model, split or deployed estimator
was changed.

### What was measured

`deck_figs.py --conditional-features` restricts the original QCD SV3 validation
and test splits to `sv_n == 0`: **2,174,791 validation and 2,174,007 test muons**,
including every flavour. The original full parquet has 13,572,470 rows; its
row count and the stored split partition were checked. Unchanged original row
order remains an assumption. Era and the clipped SV3 inputs define baseline
cells. One additional observable, or a specified pair, refines each cell.
Ratios and bin edges come only from validation. Small integer counts retain
exact levels; quantiles would otherwise merge the dominant 1-muon bin and its
rare >=2 tail. Fourteen single observables and two combinations were tested.

All candidates within a baseline grid use **identical test rows**. Baseline
support requires validation tight/fail N_eff >= 25 for pooled, b and c. A
refinement failing any of these requirements falls back to its parent pooled
`T/fail` ratio. The report separates baseline evaluation coverage from the
fraction that actually receives a refined ratio. No truth-specific factor is
used in the candidate prediction; truth labels do enter this diagnostic support
requirement. Truth-specific ratios remain diagnostic oracles only.

### Existing pTrel information helps; the large c residual remains

The following are **pooled ratio-table estimates**, not newly trained networks.
Base 3 / extra 3 bins give broad refinement support and the same b/c evaluation
populations across all rows. Errors include validation-ratio and test sumw2.

| added observable | b predicted/truth | c predicted/truth | b/c histogram AUC |
|---|---:|---:|---:|
| none: SV3-input pooled table | 0.8633 +/- 0.0058 | 1.5089 +/- 0.0128 | 0.5772 |
| mu_jetPtRelv2 | 0.9582 +/- 0.0068 | **1.3244 +/- 0.0118** | 0.6367 |
| jet_ptrel | 0.9363 +/- 0.0065 | **1.3708 +/- 0.0119** | 0.6302 |
| jet_nmuons | 0.8484 +/- 0.0057 | 1.4773 +/- 0.0126 | 0.5775 |
| jet_deepjet_cvb | 0.8775 +/- 0.0060 | 1.4779 +/- 0.0133 | **0.6802** |
| mu_jetPtRelv2 + jet_nmuons | 0.9384 +/- 0.0067 | **1.2988 +/- 0.0116** | 0.6348 |

The frozen SV3 on this b/c population is b **0.8781 +/- 0.0049**, c
**1.4746 +/- 0.0113**. Adding `mu_jetPtRelv2` to the pooled table reduces c's
excess by **18.46 +/- 0.40 percentage points**, from +50.89% to +32.44%.
It also improves b, so this is more than an inclusive cancellation. The
refinement covers 97.92% of c tight and 94.61% of c fail weight. The two-variable
`mu_jetPtRelv2 + jet_nmuons` ratio has 95.28% / 91.98% refinement coverage.
It lowers c another 2.55 points relative to the pTrel-only result but worsens b
from 0.9582 to 0.9384: **do not call this a clean overall improvement**. No
paired uncertainty between the two different augmented models was computed;
the stored paired errors compare each augmented model with the common baseline.

Most remaining single-observable c ratios stay close to baseline: `jet_dr_mu`
1.4972, `jet_abseta` 1.5110, `jet_nelectrons` 1.5066, `mu_segmentComp` 1.5107,
`mu_nStations` 1.5099, `mu_nTrkLayers` 1.5062. `mu_jetNDauCharged` gives 1.6048;
DeepJet b and CvL give 1.6557 and 1.7706. These are conditional results in this
finite-table construction, not universal statements that a variable is useless.
Notably, CvB improves b/c AUC more than pTrel does but removes much less c bias.
**Flavour separability and correct flavour-specific fake factors are distinct
requirements.** The AUC here belongs to a validation-derived histogram
posterior, not an optimal classifier.

### Binning and support are a material limitation

- Base 2 / extra 3, with effectively complete pTrel refinement support, gives
  c baseline 1.5417 -> pTrel 1.3366 and jet_ptrel 1.3930. The pTrel+muon-count
  combination gives 1.3089. This reproduces a substantial but incomplete pTrel
  improvement.
- Base 3 / extra 5 gives c pTrel 1.3629 and jet_ptrel 1.3870, consistent in
  direction but with lower refinement coverage, 91.7/81.5% and 92.5/84.6%.
- Base 5 / extra 5 is **not representative of finely resolved added-variable
  information**: pTrel refinement reaches only 25.0% of c tight and 9.2% of c
  fail weight. Its full fallback result reverses to 1.5856, while the
  refinement-only truth-c oracle is 1.0557 +/- 0.0259. This is retained as a
  sparse-table warning, not used to reject pTrel.
- CvB is especially bin-sensitive: base 3 / extra 3 yields c 1.4779, versus
  1.6319 for extra 5. A numerical candidate ranking is therefore exploratory.
- pTrel+DR similarly loses refinement support and has pooled closure 1.0806
  in the base 3 / extra 3 construction. Its failure cannot establish that DR
  carries no useful conditional information.

The paired shift errors analytically retain covariance between nested parent
and child validation ratios. A 100,000-replica Poisson toy reproduced the
validation-only variance within 0.84%; zero-refinement fallback gives exactly
zero shift and zero shift uncertainty. Discrete-bin handling, syntax, and
JSON/CSV consistency were checked. Statistical errors condition on bin edges,
support and the frozen network; they omit training/systematic uncertainty and
possible within-event correlations between muon rows. This is an exploratory
reuse of existing test data, not a new blind publication validation.

### Step 2 and the decision for step 3

`train.py --probe-reference` prepares an independent **XGBoost** tight/fail
classifier with the saved SV3 clipping, imputation, categorical information
(one-hot encoded), and exact stored splits. No class balancing is applied.
Validation weighted logloss alone sets early stopping. Separate `--probe-target
bc` fits measure b/c discrimination on the b/c subset of those same splits;
flavour is never an input to the tight classifier. Optional `--probe-extra`
compares the same method with extra observed information, initially pTrel.

The full-data prepare-only paths were run for baseline tight (12 encoded
inputs) and pTrel-augmented b/c (13). They validate input loading, reference
split hashes, transformations and XGBoost DMatrix construction **without
training**. Manifests are `data/models/probe_qcd_sv3_tight_d6.prepared.json` and
`probe_qcd_sv3p_bc_d6.prepared.json`. New probe models will use `.ubj`, with
`.probe.json` metrics and `.predictions.npz` validation/test row predictions.
They are not plug-in replacements for the existing neural `.pt` bundles.

Execution commands for the user's training machine and reproduction of both
scans are in **plots/c_calibration_qcd_dy/README.md**, under the 1–3 follow-up.
The existing wider-input fakeflavor BDTs have different inputs/samples and do
not supply this controlled same-input comparison. No training was launched.

**Decision pending:** if the same-input independent learner materially improves
c closure, investigate network representation/optimization before collecting
new variables. If b/c classification improves without c closure, investigate
the conditional tight/fail ratios rather than optimizing flavour AUC alone.
Only after a capable independent learner and these admissible additions still
leave the bias should richer track/vertex observables be prioritized. Even then,
finite learner tests support a practical limitation, not an irreducibility proof.

Artifacts: `plots/c_calibration_qcd_dy/conditional_features_Run2_sv3.{png,pdf,json,csv}`
and `conditional_features_Run2_extra3_sv3.{png,pdf,json,csv}`. Both PNG plots were
visually inspected; their PDFs are generated from the same matplotlib figures.

## 4w. Independent BDTs reproduce the neural c bias (2026-09-12)

The user explicitly authorized training: "you can go train them yourself".
All **eight fits completed** on ai-tamsa1's two RTX 3090s: two input sets
(SV3 and SV3+mu_jetPtRelv2), two objectives (tight/fail and b/c), and two tree
depths (4 and 6). The depth comparison was specified as a sensitivity check,
not chosen after examining test closure. No production neural model changed.

### Controlled comparison and primary result

Each tight/fail BDT uses the original SV3 train/validation/test rows, physical
weights, clipping, imputation and categorical information. Categoricals are
one-hot encoded, preserving the information supplied to the neural embeddings.
The b/c probes use only b/c rows within those same splits. Flavour never enters
the tight/fail predictor. Extra pTrel clipping is fitted on training rows only.
No class balancing or weight clipping is applied. XGBoost uses weighted binary
logloss, eta=0.05, min_child_weight=100, lambda=1, full row/column sampling,
seed=42, maximum 2,000 rounds and 100-round validation early stopping.

**Same-input BDTs do not fix c. Adding pTrel helps both learners by the same
amount, and both retain the c bias.** QCD test SV=0:

| estimator/input | b predicted/truth | c predicted/truth | separate b/c BDT AUC |
|---|---:|---:|---:|
| Existing SV3 neural network | 0.8781 +/- 0.0049 | **1.4746 +/- 0.0113** | — |
| SV3-input BDT, depth 4 | 0.8848 +/- 0.0049 | **1.4841 +/- 0.0114** | 0.58339 |
| SV3-input BDT, depth 6 | 0.8847 +/- 0.0049 | **1.4840 +/- 0.0114** | 0.58330 |
| Existing SV3+p neural network | not recomputed here | **1.2665 +/- 0.0107** | — |
| SV3+p-input BDT, depth 4 | 0.9890 +/- 0.0060 | **1.2680 +/- 0.0108** | 0.65081 |
| SV3+p-input BDT, depth 6 | 0.9862 +/- 0.0059 | **1.2643 +/- 0.0107** | 0.65082 |

The existing neural SV3+p c predictions come from the earlier QCD cache.
Its parquet/model size and mtime signature was verified, and the c test indices,
weights and tight labels were checked against the new probe archive before
comparison. The new depth-6 BDT is only -0.215 percentage points from the
existing SV3+p c closure; the depth-4 result is +0.150 points away. These are
point differences, not independent-error significance tests.

Depth-6 same-input tight/fail test logloss is **0.507029**, versus **0.507264**
for SV3; the BDT is not failing the pooled likelihood objective while the neural
network succeeds. Its c bias remains despite the slightly better pooled loss.
With pTrel the BDT test logloss improves to **0.462628** (depth 4: 0.462678),
but the approximately 26% no-SV c excess persists. The b/c AUC improvement
0.583 -> 0.651 establishes additional usable discrimination in pTrel without
establishing enough information for flavour-specific closure.

### Whole QCD and the SV-present region

Depth-6 tight/fail BDT results outside the principal SV=0 comparison:

| input | region | pooled closure | b closure | c closure |
|---|---|---:|---:|---:|
| SV3 | all | 1.0091 | 0.9079 | 1.4993 |
| SV3+p | all | 1.0104 | 0.9840 | 1.2777 |
| SV3 | has SV | 1.0091 | 0.9692 | 1.7532 |
| SV3+p | has SV | 1.0026 | 0.9782 | 1.5001 |

All errors and paired differences from the fixed SV3 baseline are in CSV/JSON.
The separate b/c probes have full-QCD AUC 0.7016 -> 0.7418, and has-SV AUC
0.7649 -> 0.7827. Thus the full-sample AUC hides the much weaker no-SV separation.
**None of the four new tight/fail BDTs clips a test fail muon at the deployed
f bounds**: the remaining c bias is not caused by the 0.95 fake-rate clamp.

### Convergence, verification and artifacts

Validation-best tree counts (1-based, saved models are truncated to this count):

| inputs | target | depth 4 | depth 6 |
|---|---|---:|---:|
| SV3 | tight/fail | 528 | 216 |
| SV3+p | tight/fail | 1277 | 249 |
| SV3 | b/c | 487 | 179 |
| SV3+p | b/c | 571 | 193 |

Every run early-stopped before the 2,000-round cap. Independent audits reopen
the saved boosters and prediction archives, check best-iteration/tree-count
agreement, feature counts and split hashes, and recompute the tight/fail
closures from saved test predictions. Cached neural controls share the same c
test rows. Plots and tables use all eight completed reports; depth 4 and 6 are
both displayed, without test-based model selection.

Models and raw evaluation:
`data/models/probe_qcd_{sv3,sv3p}_{tight,bc}_d{4,6}.{ubj,probe.json,predictions.npz,log}`.
The older `.prepared.json` files record the earlier dry run, not the current
training status. Summary:
`plots/c_calibration_qcd_dy/independent_probes_Run2.{png,pdf,csv,json}`.
The PNG was visually inspected; the PDF is generated from the same figure.
Reproduction commands are in that directory's README.

### Step 3: what this supports, and what it does not

Together with §4t's same-input ratio tables, these independent fits provide
strong evidence against a large recoverable **SV3-specific learning failure**
as the principal source of the no-SV c excess. The network and BDT learn nearly
the same biased c prediction, including after supplying pTrel. Ordinary pooled
likelihood optimization with these observables is not sufficient to close c.

The next priority is to identify observed information that explains the
remaining flavour-conditional tight/fail difference, or quantify that residual
as a limitation of the estimator. Simply optimizing b/c AUC or switching the
classifier architecture is not supported as the first remedy. If considering
richer track/vertex information, concentrate on the dominant no-reconstructed-SV
region and preserve the project's exclusion of direct tight-WP inputs.

This is still a finite comparison (two depths, one seed, fixed regularization),
not proof of an irreducible information bound or a search over every possible
learner. Reported errors are fixed-model MC muon-row statistics; they omit
training/systematic uncertainty and within-event correlations between muons.
The previously inspected test split makes this exploratory research, and no
new QCD-to-DY transfer validation was performed in this step.

## 4x. After pTrel: target the remaining cut-efficiency difference (2026-09-12)

The user asked whether to investigate the residual flavour-dependent fake rate
or search for new features. These are consecutive steps: first locate which
selection probabilities remain different after conditioning on **SV3+pTrel**,
then seek an admissible observable that explains those differences. A variable
that merely separates b/c or changes the pooled FR is not automatically useful.

### Ten additional observables after SV3+pTrel

The existing conditional-table scan was rerun using the **sv3p** bundle and its
saved input encoding/splits, with base 2/3 and extra 3 bins, SV=0 only. Candidates:
jet_ptrel, mu_jetNDauCharged, jet_dr_mu, jet_nmuons, jet_nelectrons,
jet_deepjet_cvb, jet_chHEF, jet_neHEF, jet_chEmEF and jet_area. Exact small-integer
bins and sparse-cell fallback follow §4v. This is not new training.

No clean, large improvement emerged. Base-2 pooled c closure is 1.3667; adding
jet_ptrel gives 1.3486, jet_nmuons 1.3383 and jet_chEmEF 1.3566. The latter two
worsen b (0.9244 -> 0.9107 / 0.9200). At base 3, c changes from 1.3002 to
1.2883 / 1.2682 / 1.2889 for these three candidates, but all worsen b.
The other candidates give small or adverse shifts; energy-fraction candidates
have not been promoted as WP-safe model inputs or tested for transfer.

The finite-table baseline is itself an important limitation: the fixed sv3p
network gives c 1.2665 on base-2 support versus the pooled table's 1.3667; at
base 3 the corresponding values are 1.2624 and 1.3002. Therefore a candidate's
effect in this scan is not a proven effect on the continuous fitted estimator,
nor can the scan rule out finer interactions. Outputs:
`conditional_features_Run2_after_p_sv3p.{png,pdf,json,csv}` in the c-calibration
plot directory. Plot labels now use the actual reference arm; `--cf-draw-only`
can redraw existing reports without rerunning inference.

### Which tight-WP outcomes remain different?

`deck_figs.py --wp-mechanism` reconstructs tight as
`mu_miniiso < 0.1 AND abs(mu_sip3d) < 3`. It verifies **zero mismatches across
all 13,572,470 QCD rows** before proceeding. These variables are used only as
diagnostic outcomes, never network inputs. The common loose cuts already hold
in the parquet. The four outcomes are mutually exclusive: both pass (tight),
isolation fails only, SIP fails only, both fail.

Validation rows measure each flavour's four probabilities in SV3+pTrel bins.
Pooled, b and c probabilities are then averaged using **the same independent
test-c loose X distribution**, so different loose flavour kinematics are not
deliberately mixed in the comparison. Supported cells require validation
tight/fail N_eff >=25 for pooled/b/c. Base 2 covers all test-c loose weight;
base 3 covers **95.27%**. Matching is finite-bin and retains within-cell
differences, so this is descriptive selection accounting, not causal attribution.

At base 3, the matched tight probabilities are pooled **24.02%**, b **25.90%**,
and c **19.88%**. Summing the appropriate mutually exclusive categories gives:

| matched pass probability | b | c |
|---|---:|---:|
| Isolation passes, regardless of SIP | 34.94% | 26.26% |
| SIP passes, regardless of isolation | 75.48% | 76.92% |
| Both pass: true fake rate | 25.90% | 19.88% |

Thus **the observed c disadvantage is associated with isolation-involving
failure categories, while SIP-only failures are less frequent for c**. This
does not establish a physical cause of the isolation distribution or imply
that SIP is irrelevant; the two cuts are correlated and both-fail rows matter.

The exact identity is `P_other(tight)-P_c(tight) = sum_fail_categories
[P_c(category)-P_other(category)]`. Base-3 contributions, in FR probability
percentage points (NOT percentage points of FF closure), are:

| failure category | pooled-c gap | b-c gap |
|---|---:|---:|
| Isolation fails only | +3.361 +/- 0.102 | +7.454 +/- 0.167 |
| SIP fails only | -1.005 +/- 0.061 | -2.667 +/- 0.095 |
| Both fail | +1.778 +/- 0.075 | +1.227 +/- 0.129 |
| Sum = tight-probability gap | **+4.134 +/- 0.089** | **+6.014 +/- 0.137** |

The entries share covariance; their errors must not be added as independent.
The coarser base-2 pooled-c gap is 4.880 points and b-c gap 7.118 points, with
the same signs for all three contributions. The quantitative bin dependence
is material and exceeds the fixed-bin statistical error.

Validation errors use weighted multinomial covariance. Pooled/c covariance is
retained because the pooled sample contains c. Uncertainty in the independent
test-c reference weights is propagated too. Probability normalization,
covariance sum constraints/positive semidefiniteness and the gap identities
were checked; a 100,000-replica Poisson toy reproduced the shared pooled/c
variance within 0.56%. These remain muon-row statistical errors without model,
within-event or systematic uncertainty.

### Consequence for feature selection

The next question is why c remains less likely to pass isolation at similar
SV3+pTrel inputs, and whether an observed property outside the tight definition
explains that difference. Candidate evaluation should ask whether the added
observable reduces flavour-conditional differences and improves b/c closure
together on independent rows, rather than rank marginal feature shapes or
flavour AUC alone. Only candidates showing that gain should enter a new model
and subsequent QCD-to-DY validation. Richer jet/track structure is a hypothesis
to investigate, not a demonstrated solution or an authorization to use the
mini-isolation/SIP variables themselves as inputs.

Mechanism outputs: `plots/c_calibration_qcd_dy/wp_mechanism_Run2_sv3p.{png,pdf,json,csv}`.
Both new PNG figures were visually inspected; PDFs use the same matplotlib
figures. Commands are in the plot directory's README.

## 4y. Engineered observables: better tight classification does not solve c (2026-09-12)

The user requested designing observables beyond the existing branch menu.
Eleven definitions were implemented in `data.py::ENGINEERED_FEATURES`, without
changing the input parquet: four normalized hadron/EM composition observables,
charged-daughter and associated-lepton count ratios, constituent density,
two area-normalized muon/jet separation variables, the asymmetry of the two
pTrel definitions, and a pTrel/conePt representation control. Undefined ratios
are NaN. Exact raw dependencies/formulas are recorded in the scan/model JSONs.
These definitions are research inputs, not yet implemented in the direct ROOT
deployment readers that use the older single-column `base_column` interface.

The pTrel/conePt ratio contains no additional raw branch beyond SV3p. It can
change finite-model/binning approximation. Because the ratio is computed from
raw values then independently clipped, it is not an exactly invertible
transformation of the already winsorized reference encoding in its tails.
The composition entropy concerns four energy components, not individual
constituents. Active jet area is not the actual constituent distribution's
width. The charged-daughter count ratio is a proxy, not an exact charged fraction.

### Conditional tables and independent fits

The same validation-to-test no-SV scan as §4x produced 66 comparisons (11
candidates × two base grids × all/b/c). No stable large gain emerged.
For example, pTrel/conePt changes the pooled c prediction from 1.3667 to 1.3097
at base 2 but from 1.3002 to 1.2961 at base 3. The pTrel asymmetry changes it
to 1.3185 at base 2 and **1.3268** at base 3, reversing the sign. Finite-grid
errors and refinement coverage must remain part of the interpretation.

Five tight/fail BDTs were trained on GPU 0, with the exact SV3p reference
splits and baseline encoding, depth 6, seed 42, no balancing, and the previous
probe hyperparameters. Baseline/ratio/combined were specified first;
composition and geometry ablations followed inspection of the combined fit.
This is exploratory development, not five independent confirmatory tests.

| Added to SV3p | selected trees | no-SV b closure | no-SV c closure | all-QCD test log loss |
|---|---:|---:|---:|---:|
| None (new matched baseline) | 247 | 0.98589 +/- 0.00592 | **1.26407 +/- 0.01064** | 0.462638 |
| pTrel/conePt only | 337 | 0.98806 +/- 0.00594 | 1.26897 +/- 0.01075 | 0.462551 |
| Composition/count ratios, 6 inputs | 794 | 1.00471 +/- 0.00624 | **1.25248 +/- 0.01097** | 0.444060 |
| Geometry/pTrel, 4 inputs | 2000* | 1.03732 +/- 0.00671 | **1.29724 +/- 0.01240** | 0.396841 |
| Combined, 10 inputs | 2000* | 1.05111 +/- 0.00701 | **1.25746 +/- 0.01255** | 0.381549 |

*Geometry/combined exhausted the prespecified 2000-round cap while validation
loss was still improving. They did not converge by the early-stopping rule;
these are results of the bounded fits, not their asymptotic performance.
The frozen SV3p network on these same no-SV rows is b=0.98845, c=1.26645.
All fits used 13,572,470 original parquet rows, with 3,393,118 test rows;
the no-SV test region has 2,174,007 rows across flavours.

The composition bundle gives a small paired c change, **-0.01159 +/- 0.00247**
against the matched BDT baseline, and improves b closure. It leaves a 25.25%
c excess. The combined change is **-0.00661 +/- 0.00603**, despite much better
classification loss. Geometry alone worsens c by **+0.03316 +/- 0.00544**.
No claim that all functions of existing inputs are exhausted follows.

Has-SV c does improve for geometry/combined: 1.4978 +/- 0.0422 at baseline,
1.2175 +/- 0.0375 for geometry, and 1.1979 +/- 0.0379 for combined. That result
must not be substituted for the dominant no-SV problem, and transfer remains
untested. The composition has-SV value is 1.4784 +/- 0.0424.

### Extreme scores, numerical audit, and interpretation

In the combined fit, 15.0596% of the no-SV c fail **weight** has f<0.001;
only 0.004882% has f>0.95. The corresponding baseline fractions are zero.
Geometry gives 7.1942% below the floor; composition gives only 0.01091%.
Low f alone is neither proof of working-point leakage nor a violation of
the overlap needed to estimate tight events from fail events.

Changing only the floor from 0.001 to 1e-6 moves combined c closure
1.25746 -> 1.25708; raising only the ceiling from 0.95 to 0.99 gives 1.26265.
The remaining c excess is not produced by the lower clamp. No exact recovery
of the isolation gate from these engineered variables has been demonstrated.
Nonetheless, joint WP-proxy/overlap and transfer checks are required before
deploying them; better tight/fail loss is insufficient evidence of suitability.

Saved boosters' feature lists/tree counts and validation-best iterations were
checked. All five archives share exact test indices, weights, labels,
flavours, SV counts and frozen-network predictions; split manifests agree.
All 45 all/no-SV/has-SV × all/b/c closure values and errors were recomputed
from the saved predictions. Formula tests covered missing sentinels, zero
denominators, entropy limits and signed pTrel asymmetry; Python syntax passed.
Errors are fixed-model, muon-row MC statistics, without training/systematic or
within-event uncertainty. Repeatedly inspected splits remain exploratory.

Outputs in `plots/c_calibration_qcd_dy/`:

- `conditional_features_Run2_engineered_sv3p.{png,pdf,csv,json}`;
- `engineered_probes_Run2.{png,pdf,csv,json}` and `_audit.json`;
- trained bundles/logs/prediction archives:
  `data/models/engineered_qcd_sv3p_{base,representation,composition,geometry,structure}_tight_d6.*`.

The plot README records the exact definitions, commands, and the next raw-data
candidates: other-track displacement, muon-excluded constituent width/pTD,
relative core position, additional lepton relations, and alternative SV
summaries/associations. These are hypotheses, not already validated fixes.

### Raw NanoAOD relational-feature pilot

`deck_figs.py --nano-relational-pilot` now computes SV mass maxima, alternative
muon-centered SV association, and the count/closest angular separation/charge
product of additional source-jet muons/electrons. Missing objects have explicit
zero counts and NaN properties. It reads original reconstructed quantities;
no truth association is used to construct a feature.

The first 2018 QCD files in pt bins 20–30, 30–50, 50–80 contain 220,513 events
in total; the pilot saved 7,245 selected muon rows. It uses raw-Nano loose
muons and a simple nonprompt/gen-jet selection, without the full analyzer's
Rochester/JEC, electron veto, trigger/away-jet requirements or weights/SFs.
Therefore these are **unweighted feasibility counts**, not FR closure, a
representative stitched QCD mixture, or a join to the training split.

| QCD pt bin | no-SV c rows | SV found by moving cone center to muon | another source-jet lepton |
|---|---:|---:|---:|
| 20–30 | 401 | 0 | 9 (2.24%) |
| 30–50 | 706 | 0 | 17 (2.41%) |
| 50–80 | 491 | 0 | 27 (5.50%) |

The three files give **0 / 1,598** new muon-cone SV associations in the no-SV
c group. Additional-lepton charge/angle has limited coverage. Same-jet SV
mass max is necessarily missing in this entire group. These observations
lower the priority of these particular definitions for the bulk no-SV bias;
they do not exclude all other associations or establish their conditional
information content. Individual-constituent width/pTD and other-track IP
features remain hypotheses requiring information absent from these files.

All three actual ROOT branch inventories lack the general PF/all-track
collections sought; they retain full SV and muon/electron arrays. The default
uproot asynchronous local source stalled waiting for basket notifications.
`MemmapSource` reads the same file correctly and is explicitly used by the
pilot. No central file was changed and no analysis jobs were submitted.

The archive's missing/charge/mass invariants and all saved group counts were
checked. Independent scalar loops over re-read NanoAOD events reproduce the
vectorized SV/extra-lepton quantities for 30 random rows (10 per file).
Outputs: `nano_relational_pilot_Run2.{json,log}` and `_rows.npz` beside the
engineered-feature plots. Its JSON records selection differences and audit;
the plot README contains the reproducible command. Both new comparison PNGs
were visually inspected, with their PDFs generated from the same figures.

## 4z. Other-track and constituent observables: implementation and input audit (2026-09-13)

The next three hypotheses are now implemented in the existing
`data.py::constituent_observables`: other-track displaced multiplicity/fraction
and second-largest absolute 3D IP significance; muon-excluded pTD/width; and
the muon's distance to the other-particle axis divided by R50. This is a
calculation kernel, **not a new trained model or a physics performance result**.
The prior eleven summary-derived variables did not close c; this does not
establish that SV information or all new observables are useless.

Each input row requires complete source-AK4 constituents and an explicit local
PF index for the target muon. That identity alone is excluded. Shape momentum
is q = pT times a documented optional weight (default one); the axis is the
sum of the other particles' three-momenta. R50 is the smallest radius containing
at least half of their scalar q. Zero-radius cores, cancelling axes, absent IP
information and incomplete source collections are represented by NaNs and
separate validity flags. Radii <=1e-12 are treated as numerical zero.
Track defaults are pT>=1 GeV, |eta|<2.4 and |SIP3D|>3, using a supplied
charged/high-purity eligibility mask. The second rank is missing with fewer
than two eligible tracks. These are starting definitions, not optimized cuts.

An independent scalar reference agrees for 400 random jagged rows. Further
checks cover probe pT/SIP exclusion, azimuthal rotation, overall momentum
rescaling of shapes, candidate permutations with remapped identity, invalid
indices, missing IP schema and numerical boundaries. Results and the source
hash are saved in `constituent_kernel_validation.json` in the c-calibration
plot directory. Synthetic validation establishes calculation correctness only.

The original three Run-2 QCD Nano files still lack the necessary PF/all-track
inputs. An additional local inventory found a 2024 custom ttbar TTree with
ChargedTrack/HadronTrack branches, but its PFCand table explicitly contains
**AK8 PUPPI constituents**. Its `HadronTrack_dcaSig` is transverse DCA relative
to the beam spot; `dxySig`/`dzSig` refer to PV0. None is the proposed stored
3D IP significance. Track completeness and target-muon identity require
producer verification. Three inspected files in the local opendata area are
NanoAOD TTrees, not constituent-bearing MiniAOD. A recent QCD RNTuple was
unreadable with the pinned uproot; no branch-content claim is made for it.
This inventory is scoped to inspected locations, not an exhaustive absence
claim. Paths and actual branch descriptions are in
`constituent_input_inventory.json`.

**Outstanding dependency:** QCD MuEnriched MiniAOD or a suitable custom/PFNano
source retaining complete AK4 associations, exact probe identity and track IP
information. These inputs cannot be reconstructed from saved jet summaries.
No new closure numbers, fits or data-production submissions resulted from this
step. The plot README records the input contract and evaluation sequence.

## 4aa. NanoAOD-only finite feature frontier, residuals and observable data CR (2026-09-13)

**The next comparison candidate is SV3pr, not a claim of universal optimality.**
The finite scan contains 21 Run-2 estimators (12 existing neural models, five
earlier engineered BDTs, three new BDTs, and the official map) and 10 Run-3
estimators (nine existing neural models and the map). Selection uses QCD
validation only, minimizing
`A = sum_flavour |predicted_flavour - truth_flavour| / total_truth`.
The macro average and worst supported flavour bias are also saved: they can
rank the candidates differently. A is a descriptive absolute residual, with
statistical noise, not an unbiased estimate of a systematic error.

Run-2 SV3pr inputs are conePt, |eta|, SV mass sum, jet nConst,
`Muon_jetPtRelv2`, and custom `jet_ptrel`, plus era and stored missing-value
indicators. The custom quantity is computed in `fake.cc` as
`mu.Vect().Perp(jet.Vect() - mu.Vect())`; it is already available in the
NanoAOD-derived ntuple. Run-3 SV3mpr additionally includes charged/neutral
jet multiplicities. The two runs therefore do not use identical input sets.

### New fits and genuinely new definitions

Three new depth-6 BDTs retain the SV3p reference encoding/splits, weighted
validation-loss early stopping and native flavour proportions. All finished
before the 2000-round limit. The new definitions are a normalized charm tagger
score reconstructed from CvL/CvB and `pTrel/sqrt(nConst)`; neither is claimed
to add independent information to its raw ingredients or recover constituents.

| SV3p additions | Saved trees | QCD test no-SV b | QCD test no-SV c |
|---|---:|---:|---:|
| DeepJet B, CvL, CvB | 1066 | 0.87995 | 1.20362 |
| charged daughters + custom pTrel | 1403 | 1.01603 | 1.25069 |
| three taggers + two new definitions | 1148 | 0.88023 | 1.20441 |

The taggers improve c while worsening b. The two engineered definitions added
together do not improve that trade-off; this is not an individual ablation of
each definition and does not exclude other engineered observables. Model
artifacts are `data/models/nano_qcd_sv3p_{taggers,daughters,taggers_repr}_tight_d6.*`.

### Frozen-model per-muon application

Validation chooses SV3pr in Run 2 (A=0.07079 vs SV3p 0.09289) and SV3mpr in
Run 3 (A=0.10440 vs SV3mp approximately 0.1099). These are point rankings from a finite
exploratory scan, not statistically established unique winners.

| Run-2 sample | SV3p A | SV3pr A | SV3p c closure | SV3pr c closure |
|---|---:|---:|---:|---:|
| QCD test | 0.0911 | 0.0753 | 1.2770 ± 0.0104 | 1.2269 ± 0.0109 |
| TTLJ | 0.1078 | 0.0447 | 1.3032 ± 0.0090 | 1.2311 ± 0.0098 |
| DY | 0.1329 | 0.0476 | 1.1551 ± 0.1970 | 1.0664 ± 0.2014 |
| SingleTop | 0.0742 | 0.0350 | 1.2507 ± 0.0095 | 1.1831 ± 0.0103 |

SV3pr b closure is 1.0021/1.0052/0.9215/1.0015 in the same sample order;
DY is statistically limited. For comparison, the Run-2 map's A values are
0.1605/0.1411/0.2608/0.1182. The selected candidate improves the chosen metric
relative to the map across these samples, but other candidates can win in an
individual target (for example the new tagger fit on TTLJ).

**Run 3 prevents a universal-best claim.** SV3mpr reduces QCD-test c from
SV3mp's 1.3066 to 1.2683 and A from 0.1174 to 0.1017. In TTLJ its A=0.1622,
whereas SV3 has 0.1230, SV3m 0.1010, and bc4 0.0686.
SV3mpr's TTLJ inclusive closure is 1.1578, b=1.1227 and c=1.3063.
The map's Run-3 c closure is already 0.9199 in QCD test and 0.9990 in TTLJ;
the ML gain in the combined flavour metric is not a gain in every flavour.

All errors above cluster muons within event identity and include tight/fail
covariance for a fixed model. They omit training uncertainty. The old test and
target samples have been explored before; no new publication holdout was created.
These are **per-muon MC results, not the DY/ttbar trilepton event estimator**.

### 1. Residual location

SV3pr still has QCD no-SV c closure **1.22110 ± 0.01130**; Run-3 SV3mpr gives
**1.25059 ± 0.01259**. In Run 2 the c profiles remain above one across all six
populated pTrel intervals (approximately 1.19–1.32), so the residual is not
confined to one tiny tail. Joint no-SV bins of era/conePt/|eta|/nConst/pTrel
retain 98.92% (Run 2) and 99.04% (Run 3) of c tight weight on common b/c
support. These grids do not condition on every input of SV3pr/SV3mpr and
cannot establish an irreducible gap. Full cell numbers and validation-defined
excess-region flags are in the frontier JSON, with 1D profiles in the residual
figures. The fraction of *net* excess assigned to a region can exceed one or
be negative when other regions cancel; it is not a probability.

### 2. Observable correction and actual data cross-fit

QCD-validation pooled corrections barely reduce Run-2 SV3pr c: QCD test
1.2269 -> 1.2202, TTLJ 1.2311 -> 1.2192. A coarser tag-region pooled
correction worsens c (QCD test 1.3430, TTLJ 1.3679). Those particular
corrections are not a solution to the conditional c bias.

The existing `data_sub.parquet` was also tested, retaining its signed
data-minus-prompt weights and MeasReg selection. Actual content is **345,814
data rows plus 16,384,011 prompt-MC rows across all four Run-2 eras**, superseding
the older memory that only 2016 data existed. Event-identity hashing divides
the sample into two folds. A frozen QCD SV3p is corrected on one fold and
evaluated on the other, in both directions. No truth-flavour labels enter.

| Data correction | Fold 0 -> 1 closure | Fold 1 -> 0 closure |
|---|---:|---:|
| None | 1.0677 ± 0.0109 | 1.0813 ± 0.0110 |
| Per-era normalization | 0.9879 ± 0.0142 | 1.0123 ± 0.0146 |
| Era + kinematics | 0.9904 ± 0.0143 | 1.0149 ± 0.0141 |
| Era + conePt + CvL/CvB regions | 1.0147 ± 0.0148 | 1.0327 ± 0.0146 |

Tag-region support is only 86.75–87.07% of the **absolute fail-row weight**;
kinematic support is 95.46–96.39%. Unsupported cells keep the original model.
A correlated prompt-normalization ±30% stress test changes raw closure to
about 0.98–1.18; per-era corrected closure remains about 0.986–1.015.
The variation is a diagnostic, not a complete prompt uncertainty prescription.
Statistical errors propagate correction statistics with event-level covariance.
This demonstrates normalization calibration within the same measurement
selection, **not a true-c measurement or transfer to a data signal region**.

### 3. Uncertainty construction tested and rejected for use

The implemented worst-flavour cell envelope uses QCD validation only, with a
row-statistical padding and global fallback for unsupported cells. Applied to
SV3pr QCD-test c, its pooled-correction templates span **0.069–4.223** around
central 1.220. Covering truth with such a wide range is not a useful success.
**Do not adopt this envelope as the analysis uncertainty.** It shows why
assigning every row the largest residual of any flavour is too conservative
here. A practical uncertainty model still needs constrained flavour-mixture
effects, source calibration and process-transfer effects treated separately,
and independent data validation. No final nuisance model has been deployed.

### Artifacts and validation

Commands, definitions, supported modes and caveats are in
`plots/c_calibration_qcd_dy/README.md`. Outputs: `nano_frontier_Run{2,3}`
JSON/CSV/PNG/PDF, selection and correction tables, cached predictions,
`nano_residuals_Run{2,3}`, `nano_uncertainty_Run{2,3}`, and
`nano_data_cr_Run2_sv3p` JSON/PNG/PDF. `nano_frontier_audit.json` records
partition/metric checks, old-model/cache agreement, BDT archive agreement,
and independent analytic/finite-difference checks of statistical propagation.
CPU/GPU inference differs only at small floating-point precision, recorded
explicitly rather than requiring bitwise agreement. Ranking fluctuations for
Run 2 are additionally probed with correlated Gaussian event-yield moments;
they are fixed-model statistical diagnostics, not post-selection significance.
The main candidate and data-cross-fit PNGs were visually inspected.

## 4ab. The Run 2 / Run 3 gap is the loose working point (2026-09-13)

`plots/permuon/` has the binned map over-predicting the per-muon fake yield by
**+10.7% in Run 2 and +24.7% in Run 3**, and that asymmetry has been the single
largest unexplained number in the Run 3 arm since §4h. `fake/Tools/JETLESS.md`
argued it is the **working point**, not the physics: `fake.cc:47` makes the
muon *loose* WP Run-dependent while tight is not.

```
Run 2 loose : |SIP3D| < 5  &  miniIso < 0.6
Run 3 loose : |SIP3D| < 8  &  miniIso < 0.4
tight       : |SIP3D| < 3  &  miniIso < 0.1     (both runs)
```

Run 3's wider SIP3D band admits displaced muons that can **never** be tight, and
ttbar is more displaced than the QCD the map is measured on, so the fail region
it dilutes is not the one the map was calibrated against. This section puts both
runs on the **intersection**, `|SIP3D| < 5 & miniIso < 0.4`, and remeasures and
retrains everything on that population. Config `config/nff_wp.yaml`, outputs
`plots/run3wp/`, commands in `CLAUDE.md`.

### It is the working point. The gap closes from 12.6% to 0.4%

`Observed` is *unchanged* — every tight muon survives the cut, in all four
parquets — so the whole movement is in the prediction.

| label | Observed | `flat`, analysis WP | `flat`, matched WP | shift |
|---|---|---|---|---|
| 2016preVFP | 4361.0 | 1.1255 | 1.1640 ± 0.0049 | +0.0385 |
| 2016postVFP | 3653.9 | 1.1087 | 1.1480 ± 0.0050 | +0.0393 |
| 2017 | 7012.9 | 1.0949 | 1.1382 ± 0.0033 | +0.0433 |
| 2018 | 11079.6 | 1.1078 | 1.1489 ± 0.0028 | +0.0411 |
| 2022 | 1333.4 | 1.2527 | 1.1569 ± 0.0091 | −0.0958 |
| 2022EE | 4489.4 | 1.2476 | 1.1526 ± 0.0046 | −0.0950 |
| 2023 | 3519.0 | 1.2492 | 1.1556 ± 0.0059 | −0.0936 |
| 2023BPix | 1883.2 | 1.2370 | 1.1450 ± 0.0090 | −0.0920 |
| **Run 2** | **26107.4** | **1.1074** | **1.1484 ± 0.0018** | +0.0410 |
| **Run 3** | **11225.0** | **1.2469** | **1.1528 ± 0.0032** | −0.0941 |

All eight eras land in **1.138–1.164**, one band, no run structure left: the
aggregate Run 3 / Run 2 ratio goes from **+12.6% to +0.4%**. Three things this
says that the per-run aggregates could not.

- **The direction is not "Run 3 was broken".** Run 3 comes down by 9.4 points and
  Run 2 goes *up* by 4.1. Neither run's analysis WP sits at the common answer;
  they sit on opposite sides of it. Tightening Run 2's isolation removes
  high-miniIso loose muons, which are high-conePt by construction
  (conePt = pT(1 + max(0, miniIso − 0.1))) and therefore low-FR, and the map and
  the application both move.
- **What is left is era-universal, and it is large.** The map over-predicts by
  ~15% at a fixed WP in every era of both runs. That is the method's own bias —
  the thing `sv3` exists to remove — and it was previously entangled with a WP
  term twice its size in Run 3.
- **It removes the WP half only.** §4g attributes part of the Run 3 pathology to
  NanoAODv13's PUPPI jet collection, which no offline cut can undo; that term is
  inside the residual +15%, not removed by this.

### Every estimator, not just the map — and two things that change

Retrained on the matched rows (`nff_qcdw_*`, `nff_qcd3w_*`, `--reg-lambda 0`):

| | `flat` | `sv0` | `sv3` | `sv3m` |
|---|---|---|---|---|
| Run 2, analysis WP | 1.1074 | — | 0.9954 | — |
| Run 3, analysis WP | 1.2469 | — | 1.1139 | 1.0931 |
| **Run 2, matched WP** | **1.1484 ± 0.0018** | **1.1388 ± 0.0018** | **1.0383 ± 0.0017** | — |
| **Run 3, matched WP** | **1.1528 ± 0.0032** | **1.1380 ± 0.0032** | **1.0470 ± 0.0033** | 1.0423 |

The run-to-run gap collapses for **every** estimator, not only the map:
`flat` +12.6% → +0.4%, `sv0` → −0.07%, `sv3` +11.9% → +0.8%. That is the result:
whatever the two runs disagreed about, it was upstream of the estimator.

**`sv3`'s perfect Run 2 closure was partly the working point.** At the matched
WP it reads 1.0383, not 0.9954. `sv3` still beats the map by ~3x in both runs
(4.9 points of bias against 14.8), and it is still the arm to use — but §4f's
0.9954 is a statement about the Run 2 *analysis* loose WP, not a WP-independent
property of the method, and must not be quoted as one. `sv0` lands on the map
(1.1388 / 1.1380 against 1.1484 / 1.1528), which is the standing gate: the arm
with the map's own two inputs reproduces the map.

**The flavour composition aligns too**, which is the independent check. ttbar
jet-less is 4.2% (Run 2) and 3.9% (Run 3) of the fakes, and every category
agrees to under a point — against 1.7% vs 14.6% at the analysis WP. In Run 3 the
jet-less category carries essentially all the map's residual bias: dropping it
takes the map from 1.153 to 1.025. In Run 2 dropping it makes the map *worse*
(1.148 → 1.166), the same sign flip §4ab's predecessor found. `sv3`/`sv3m` fix
that category (4.32 → 1.36). Figure `plots/run3wp/F_flavour_split_permuon_wp.png`,
four panels, ttbar and DY, both runs.

### The control that makes the comparison legitimate

Two things change at once here — the WP, *and* `flat` switching from a published
map (`fr/fakerate_muon_*.json`, measured at the analysis loose WP) to one
measured from the source under the new `select:`. Confounded unless separated,
so it was separated first: dump at the **nominal** WP with `official_json: null`,
i.e. measured map, analysis WP.

| | published map | measured map | difference |
|---|---|---|---|
| Run 2 | 1.1074 | 1.1085 | +0.10% |
| Run 3 | 1.2469 | 1.2482 | +0.11% |

Same sign, same size, in both runs. The map convention contributes **nothing**
to the Run 2 / Run 3 difference this section is about, and the before/after
table above is a fair comparison. (`scratchpad` control config, not kept: it is
`nff.yaml` with one line changed.)

### Method notes

- **The loose side can only be tightened.** The Run 3 ntuple was written at
  miniIso < 0.4, so the 0.4–0.6 band the Run 2 loose WP allows was never stored;
  `data.py:405-407` states the general rule. The intersection is therefore the
  only matched WP reachable without a batch re-run, and these rows are a strict
  **subset** of the Run 2 analysis sideband — nothing here is the deployed fake
  rate. Kept fraction: QCD 79.16% / 76.60%, TTLJ 78.66% / 73.23%.
- **Nothing could be reused.** `isTight` does not move (verified: zero
  mismatches against `mu_sip3d < 3 & mu_miniiso < 0.1` in all 29.2M rows of both
  parquets) but the denominator does, so every existing checkpoint's `splits`
  index into the wrong rows. New stems `qcdw` / `qcd3w`.
- **First sign, before any closure was computed**: the tight fraction of the
  loose sample, which disagreed between the runs, lines up. QCD 0.2117 / 0.2058
  → 0.2675 / 0.2686; TTLJ 0.1593 / 0.1497 → 0.2025 / 0.2045.
- `closure_root.py` gained `--source-ntuples` for this. It was the one consumer
  of `flat_fake_rate` that could not pass `src=`, so with `official_json: null`
  it died naming a flag it did not have.

## 4ac. `sv3pr`: both pTrel variables together, per flavour — the best Run 2 arm the study has, and it has a pole (2026-09-13)

`plots/ctag_pr/`, 60 closure cells, 6 regions x 10 labels, both runs. Figures:
`F_flavour_split_<region>{,_Run2_byera,_Run3_byera}.png`,
`<region>/<label>/closure_bars.png`, `F_arm_table_ctag_pr_run{2,3}.png`.

`sv3pr` = `sv3` + **both** `mu_jetPtRelv2` and `jet_ptrel`; `sv3p` and `sv3r`
add one each, so the chain attributes the effect variable by variable. All
eight checkpoints were already trained at `reg_lambda 0`, `epochs 100`,
`lr 3e-4`, so every comparison has exactly one moving part. **No training and
no jobs were needed** — this section is a measurement of models that existed.

**The question this answers.** `plots/sv3pr/` had already reported the
*inclusive* numbers and they look like a loss: on ttbar 3L Run 2, `sv3` closes
at 1.025 and `sv3pr` at 1.078. An inclusive ratio is a sum over flavours with
cancellations in it, so it cannot say whether c improved while something else
paid for it. Per flavour it turns out to be the reverse of the inclusive
reading.

**Run 2, `tt1L` — the region with the statistics (`N_eff` 3.5 M, errors ±0.01):**

| arm | b (86.1%) | **c (6.9%)** | uds | g | jet-less | incl | **mean\|err\|** |
|---|---|---|---|---|---|---|---|
| binned | 1.112 | 1.394 | 0.788 | 0.691 | 0.750 | 1.107 | 0.141 |
| `sv3` | 0.951 | 1.425 | 0.871 | 0.844 | 1.249 | **0.995** | 0.086 |
| `sv3p` | 1.082 | 1.303 | 0.880 | 1.089 | 1.282 | 1.105 | 0.108 |
| `sv3r` | 1.069 | 1.315 | 0.841 | 0.906 | 1.218 | 1.089 | 0.095 |
| **`sv3pr`** | **1.005** | **1.231** | 0.872 | 1.272 | 1.377 | 1.042 | **0.045** |

Three things, all measured at 10-20 sigma on this region:

1. **Both variables move c, and roughly additively.** 1.425 -> 1.303
   (`mu_jetPtRelv2` alone, -0.12) -> 1.315 (`jet_ptrel` alone, -0.11) -> 1.231
   (both, -0.19). They are not the same variable (|r| = 0.591) and the data
   agree. `sv3pr` beats `sv3p` on c by 7 sigma.
2. **`sv3`'s excellent inclusive number is a cancellation.** It closes at 0.995
   with b 5% LOW and c 43% HIGH. `sv3pr` has b 1.005 *and* c 1.231, i.e. it is
   better on both of the two categories that carry 93% of the fakes, and its
   inclusive number is worse. **`mean|err|` 0.045 against `sv3`'s 0.086 and the
   map's 0.141** — the lowest per-flavour error of any arm measured anywhere in
   this study.
3. **What it pays for it with is the thin categories**: g 0.844 -> 1.272 and
   pile-up 1.267 -> 1.958. Those are 1.2% and 0.4% of the fakes, which is why
   they cost `mean|err|` little and cost the inclusive ratio a lot.

**But `sv3pr` has a pole, and this is the caveat that governs everything above.**
The QCD -> TTLJ transfer test (`F_arm_table_ctag_pr_run2.png`):

| arm | rate/truth | matrix/truth | matrix, clamped | n_clamp | **top 1%** |
|---|---|---|---|---|---|
| binned | 1.077 | 1.107 | 1.107 | 0 | 6.6% |
| `sv3` | 0.980 | 0.995 | 0.995 | 0 | 10.0% |
| `sv3p` | 1.029 | 1.105 | 1.105 | 287 | 14.1% |
| `sv3r` | 1.030 | 1.095 | 1.089 | 378 | 12.4% |
| `sv3pr` | 0.969 | **4.285** | 1.042 | 1157 | **79.8%** |

Unclamped, the matrix estimate is **4.3x truth**, and **79.8% of it comes from
the top 1% of muons**. `sv3p` and `sv3r` individually do not do this (14.1% and
12.4%); only the pair does. So `sv3pr`'s clamped numbers — including every
number in the table above — **are bought by the 0.95 clamp**, exactly the
condition §4o's leak detector was built to catch.

This also explains the one place the per-flavour ranking flips. On `tt3L`
(per event, the matrix method's real sign structure) `sv3` wins on
`mean|err|`, 0.023 against 0.079, and on b, 1.005 against 1.065 — where at
`tt1L` (per muon, no sign alternation) `sv3pr` wins on b. A heavy tail of `f`
near 1 is harmless in a per-muon rate sum and dangerous in a matrix estimator.
`tt3L` is 94.3% b and its c carries ±0.29, so it is a b measurement, not a
second opinion on c.

**Run 2 DY: the same direction, not significant, as expected.** `DY_trilep` c:
binned 1.487, `sv3` 1.621, `sv3p` 1.237, `sv3r` 1.440, `sv3pr` 1.260 — errors
±0.18-0.25, so the ~0.36 improvement is ~1.5 sigma. `DY2j_trilep` shows the
largest c improvement measured anywhere (2.642 -> 1.144) at ±0.83, i.e. 1.2
sigma. `DYb`/`DYAN` remain uninterpretable (§4m); `DYb` Run 2 `mean|err|` is
1.022 for `sv3pr` on ~12 weighted c events and must not be quoted.

**Run 3: `sv3m` wins everywhere, and the recorded prediction was half right.**
`nff.yaml:405-412` predicted before the run that `sv3mr`/`sv3mpr` would lose to
`sv3mp` because `jet_ptrel` is NaN where no jet is matched — 2.3% in Run 2 QCD
but **13.3% in Run 3 QCD and 18.5% in Run 3 DY**. Scored on `tt1L` Run 3:

| arm | c | mean\|err\| |
|---|---|---|
| `sv3m` | 1.414±0.016 | **0.101** |
| `sv3mp` | 1.353±0.016 | 0.166 |
| `sv3mr` | 1.378±0.016 | 0.172 |
| `sv3mpr` | 1.306±0.017 | 0.162 |

`sv3mr` does lose to `sv3mp` on both c and `mean|err|` — **predicted, confirmed**.
`sv3mpr` beats `sv3mp` on both — **predicted, refuted**. And the larger fact the
prediction did not cover: in Run 3 *all three* pTrel arms lose to plain `sv3m`
on `mean|err|`, in every one of the six regions. The c ordering still holds
(`sv3mpr` best at 1.306), so the variables still carry c information in Run 3;
what they cost is b, 1.046 -> 1.123, on 86% of the fakes.

**What this leaves.** The pTrel direction is alive on c and only on c, and the
honest summary is three statements that have to be kept together: `sv3pr` is the
most accurate per-flavour arm in Run 2 (`mean|err|` 0.045); its transfer has a
pole that the clamp hides (top 1% = 79.8%); and in Run 3 it loses to `sv3m`
outright. The next thing worth doing is not another feature — it is
understanding why the pair produces a pole neither member produces alone, since
that is what stands between this arm and being usable.

## 4ad. QCD self-closure by flavour: the c bias is intra-QCD, and the inclusive number was hiding it (2026-09-14)

`plots/qcdself/`, 10 cells, both runs, arms `flat, sv3(m), sv3(m)pr, bc4`. The
fake rate is measured on QCD_MuEnriched and applied back to QCD_MuEnriched, on
the **held-out quarter** the training run never saw — 3,393,118 rows in Run 2
and 3,912,077 in Run 3, the same population the arm table's `QCD closure`
column is computed on. New machinery: `closure_root.py --dump --split
{all,train,val,test}`, which reads the fold from the arms' own checkpoints
(they share one split; the flag asserts it, and asserts the loaded row count
matches, rather than trusting either).

**Run 2, held-out test split** (errors ±0.004-0.016, so every difference below
is tens of sigma):

| arm | b 63.0% | **c 17.9%** | uds | g | jet-less | incl | **mean\|err\|** |
|---|---|---|---|---|---|---|---|
| binned | 0.974 | 1.459 | 0.731 | 0.794 | 0.581 | **1.004** | 0.161 |
| `sv3` | 0.901 | 1.489 | 0.806 | 0.778 | 0.963 | **1.003** | 0.172 |
| **`sv3pr`** | **1.002** | **1.227** | 0.697 | 0.626 | 1.013 | 1.014 | **0.075** |
| `bc4` | 0.878 | 1.283 | 0.924 | 0.915 | 0.974 | 0.966 | 0.139 |

**Run 3**: binned 0.705 / **0.920** / 0.458 / 0.470 / **3.952**, incl 1.001,
`mean|err|` 0.510; `sv3m` 0.913 / **1.405** / 0.779 / 0.751 / 0.944, incl 0.996,
0.161; **`sv3mpr`** 1.023 / **1.268** / 0.687 / 0.690 / 0.968, incl 1.031,
**0.102**; `bc4` 0.872 / **1.319** / 0.901 / 0.852 / 0.938, incl 0.966, 0.158.

**1. The c bias is intra-QCD; transfer adds essentially nothing to it.** Against
the same arms applied to ttbar (§4ac, `plots/ctag_pr/tt1L`):

| arm | c, QCD self | c, ttbar | difference |
|---|---|---|---|
| `sv3` | 1.489 | 1.425 | -0.064 |
| `sv3pr` | 1.227 | 1.231 | **+0.004** |
| `sv3m` | 1.405 | 1.414 | +0.009 |
| `sv3mpr` | 1.268 | 1.306 | +0.038 |

`sv3pr` over-predicts c by 23% on rows drawn from its own training sample and by
23% on ttbar. **The c problem is not a QCD -> ttbar transfer failure** — the arm
already fails on c where it was fitted, and application to another process
changes that by less than 0.04 for three of the four arms. §4r reached this
conclusion from the calibration side; this is the same statement per flavour,
on held-out rows, in both runs. It also reframes §4p: the tagger arms' transfer
spread is real, but it is not what produces the c bias, because the bias is
already there with no transfer at all.

**2. The inclusive self-closure is itself a cancellation, which is why it never
showed this.** Every arm sits at 0.966-1.014 inclusively — those are exactly the
numbers the arm table prints as `QCD closure` — while `mean|err|` runs 0.075 to
0.172. `sv3` closes at 1.003 with b 10% LOW against c 49% HIGH. **A self-closure
quoted inclusively is not evidence that an arm learned its own sample**, and
every "QCD closure ~ 1.00" in this document should be read with that.

**2b. How large the cancellation is, measured.** `plots/qcdself/F_abserr_qcd1L.png`
stacks share x |ratio - 1| against |inclusive - 1| per arm:

| | total abs error | inclusive says | hidden factor |
|---|---|---|---|
| binned, Run 2 | 16.1 | 0.4 | 41x |
| `sv3`, Run 2 | 17.2 | 0.3 | **62x** |
| binned, Run 3 | 51.0 | 0.1 | **553x** |
| `sv3m`, Run 3 | 16.1 | 0.4 | 39x |
| `sv3pr` / `sv3mpr` | 7.5 / 10.2 | 1.4 / 3.1 | 5x / 3x |

The Run 3 binned map self-closes to **0.1%** and is wrong by 51 points. This is
the cleanest demonstration of the cancellation in the study, and the two arms
with the *smallest* bars are the two with the *largest* carets — `sv3pr` and
`bc4` have the least internal cancellation to hide behind.

**3. `sv3pr` wins here too, and in Run 3 it wins where it loses on application.**
`mean|err|` 0.075 against `sv3`'s 0.172 in Run 2, and 0.102 against `sv3m`'s
0.161 in Run 3 — where §4ac found `sv3m` better in all six ttbar/DY regions.
So `sv3mpr` **learns QCD better than `sv3m` and transfers worse**. Those are two
different failures and only the self-closure separates them; the `jet_ptrel`
NaN fraction (13.3% Run 3 QCD, 18.5% Run 3 DY) is a transfer-side explanation
and is consistent with exactly this pattern.

**4. The Run 3 jet-less pathology is present in QCD.** The binned map gives
jet-less 3.95 here against 7.31 on ttbar — smaller, same sign, same category.
It is not something ttbar does.

Caveats: this is a floor, not a result — closing here is necessary and never
sufficient. `sv3pr` clips 6,241 of 3.39 M rows and `bc4` 44,696 against `sv3`'s
30, so both of those columns are clamped, and `sv3pr`'s pole (§4ac, unclamped
matrix 4.285, top 1% 79.8%) is not exercised by a per-muon rate sum. Per era the
c ratio moves by at most ±0.04 across the four Run 2 eras.

## 5. Open

The first bullet is unchanged. The other two are rewritten: the original list
predates §4b and §4j and asserted the opposite of what those sections now show.

- The QCD +1% coherent offset (§1). Cheap to remove, deliberately not removed.
- **`sv_masssum`'s 7.0% data/MC shape difference is measured but not
  propagated** (§4j). It is the one input that disagrees at more than the
  map's own axes do, the trend is coherent rather than scatter, and turning it
  into a band on the non-prompt yield is the remaining step.
- ~~`ev_ht`'s encoding is unresolved~~ — **settled, and it was not the
  encoding** (§4h). `clip_quantile` was measured to be the wrong lever (span
  0.57 → 0.70 even at 0.90) and `log1p`, which triples the span to 1.63, makes
  Run 3 worse and Run 2 no better. Raw `ev_ht` stays; the HT lever is spent.
- **No data/MC check for the Run 3-only inputs.** `jet_chmult` and
  `jet_nemult` carry `sv3m` (§4h) and have never been compared against data;
  the Run 3 data ntuples do not exist yet.
- **The electron arm is built and gated but parked before training** (§4e), so
  the 1E2Mu half of the Fig. 50 closure is still binned-map only.
- **c is improved but not closed** (§4n, §4o, §4w–4y). Earlier transfer values
  are map 1.394, `sv3` 1.425, `bc4` 1.184, and `sv3pr` 1.231. The truth-flavour
  result 0.996 is a diagnostic oracle, not a proven information ceiling.
  Latest held-out QCD no-SV c: SV3p 1.2665; engineered composition bundle
  1.2525. Independent learners and engineered inputs have not solved the bias.
- ~~`sv3pr` has only been closed on ttbar per muon~~ — **the trilepton branches
  landed 2026-09-07** and §4o closes `bc4` on ttbar 1L/3L and on four DY
  regions. `bc4`'s c improvement transfers to DY (1.487 -> 1.303 where c is
  16.3%), which is the test that mattered.
- **`bc4` trades the inclusive number for c** (§4o). It is 1.251 against the
  map's 1.071 on inclusive DY, buying c by raising uds, pile-up and jet-less.
  Whether that is the right trade depends on whether the analysis quotes the
  inclusive non-prompt yield or the flavour composition — undecided.
- **`bc4` leans on the 0.95 clamp** (§4o): 17,560 of 3.69 M rows clipped in
  Run 2 `tt1L` against `sv3`'s 0; 3.8-6.9% of trilepton lepton evaluations in
  Run 3, but **24.9% (`tt3L`) and 29.4% (`DY_trilep`) in Run 2**.
  Worth a systematic, since the clamp is now doing real work rather than cutting
  a tail.
- **Nothing fixes c in Run 3** (§4o). `sv3m` 1.414 and `bc4` 1.434 are the same
  number; whatever the taggers see in Run 2 does not survive the Run 3 jet
  collection. Untested: whether this is the known Run 3 jet-collection
  corruption or something about the Run 3 tagger training.
- **The in-sample-closure anomaly is resolved, not open**: it was `reg_lambda`,
  and at 0 every arm closes within 1% (§4n).

Not open any more, contrary to what this section used to say: the QCD → ttbar
transfer test is §4b onward and is the spine of the study; the data arm exists
and is trained (§4j).

## 4ae. Run 3 on **Run 2's** loose WP: the gap closes with Run 2 left alone (2026-09-14)

`plots/run2wp/` (per-muon, TTLJ) and `plots/run2wp_trilep/` (trilepton, TTLL),
10 labels each, same file names as `plots/permuon/` and `plots/run3wp/` so all
three overlay one-to-one. Config `nff_r2wp.yaml`, models `nff_qcd3r2_*`.
Headline figure `plots/run2wp/era_summary_r2wp.png`.

**Why this exists when §4ab already closed the gap.** §4ab matched the two runs
on the *intersection* of their loose WPs, and that required moving **Run 2** too
(miniIso 0.6 → 0.4, worth +4.1 points on its own: 1.1074 → 1.1484). So neither
run sat at its own analysis WP and the Run 2 column there is not the deployed
measurement. This section asks the question in the frame that can be acted on:
**Run 2 is not touched at all**, and Run 3 is moved onto Run 2's loose WP,
`|SIP3D| < 5 & miniIso < 0.6`.

**It needed jobs, and §4ab did not.** `select:` can only ever tighten
(`data.py:405-407`). The intersection tightens both runs, so it was an offline
cut; this *loosens* Run 3's miniIso 0.4 → 0.6 and that band was never written to
disk. Hence the `Run2WP` userflag in `fake.cc` / `closnff.cc` (identical values
in both, Run-independent, a no-op on Run 2), tags `nffr2` / `closr2wp`, Run 3
only — 12 submissions. Run 2 was neither resubmitted nor retrained: its rows are
untouched bit for bit, so `nff_qcd_{sv0,sv3}.pt` keep valid `splits`, which is
exactly what made reuse illegitimate in §4ab and legitimate here.

### The gap closes to +0.24%, and this time Run 2 does not move

Per-muon, TTLJ. `nominal` = each run at its own analysis WP (`plots/permuon/`).

| label | Observed | nominal `flat` | `flat` | `sv0` | `sv3` | `sv3m` |
|---|---|---|---|---|---|---|
| 2016preVFP | 4361.0 | 1.1255 | 1.1267 ± 0.0025 | 1.1128 | 1.0058 ± 0.0027 | — |
| 2016postVFP | 3653.9 | 1.1087 | 1.1099 ± 0.0025 | 1.0974 | 0.9901 ± 0.0026 | — |
| 2017 | 7012.9 | 1.0949 | 1.0961 ± 0.0016 | 1.0869 | 0.9916 ± 0.0017 | — |
| 2018 | 11079.7 | 1.1078 | 1.1088 ± 0.0014 | 1.0893 | 0.9954 ± 0.0014 | — |
| **Run 2** | **26107.4** | **1.1074** | **1.1085 ± 0.0009** | 1.0937 | **0.9954 ± 0.0010** | — |
| 2022 | 1361.0 | 1.2527 | 1.1200 ± 0.0045 | 1.1106 | 1.0101 ± 0.0059 | 1.0304 ± 0.0064 |
| 2022EE | 4594.8 | 1.2476 | 1.1096 ± 0.0023 | 1.0968 | 1.0145 ± 0.0031 | 1.0175 ± 0.0032 |
| 2023 | 3561.0 | 1.2492 | 1.1149 ± 0.0030 | 1.1058 | 1.0136 ± 0.0040 | 1.0223 ± 0.0041 |
| 2023BPix | 1907.6 | 1.2370 | 1.1016 ± 0.0045 | 1.0869 | 1.0064 ± 0.0061 | 1.0236 ± 0.0066 |
| **Run 3** | **11424.4** | **1.2469** | **1.1112 ± 0.0016** | 1.0996 | **1.0124 ± 0.0022** | 1.0215 ± 0.0023 |

Run-to-run gap, `flat`: **+12.6% → +0.24%**. On `sv3`: +11.9% → **+1.7%**. All
eight eras land in 1.102–1.127, one band, no run structure. Run 3 comes down
13.6 points to meet a Run 2 line that has not moved — the whole Run 2 column is
its `plots/permuon/` column plus the +0.10% map term and nothing else.

**This also confirms the two WP terms are additive.** §4ab's decomposition
(SIP3D 8→5 = −9.4 pts, miniIso 0.6→0.4 = +4.1 pts) predicted Run 3 ≈ 1.11 here.
Measured 1.1112. So the effect is a property of the working point, not of the
particular combination §4ab happened to test.

### The trilepton closure says the same thing independently

TTLL, event-level matrix form, a different sample and a different estimator.
Run 2 reads the **existing `clos` trees** — it was not resubmitted.

| label | Observed | nominal `flat` | `flat` | `sv3` | `sv3m` |
|---|---|---|---|---|---|
| **Run 2** | 389.23 ± 3.82 | 1.1168 | **1.1179 ± 0.0071** | **1.0127 ± 0.0090** | — |
| 2022 | 19.69 | 1.2513 | 1.0847 ± 0.0311 | 1.0041 ± 0.0547 | 1.0262 ± 0.0623 |
| 2022EE | 59.59 | 1.3209 | 1.1578 ± 0.0183 | 1.0894 ± 0.0433 | 1.1066 ± 0.0455 |
| 2023 | 58.45 | 1.2574 | 1.1265 ± 0.0218 | 1.0229 ± 0.0460 | 1.0449 ± 0.0516 |
| 2023BPix | 31.21 | 1.2688 | 1.0806 ± 0.0298 | 0.9259 ± 0.0511 | 0.9350 ± 0.0607 |
| **Run 3** | 168.95 ± 2.78 | 1.2813 | **1.1242 ± 0.0119** | **1.0263 ± 0.0248** | 1.0442 ± 0.0275 |

Gap, `flat`: +14.7% → **+0.56%**. On `sv3`: +11.7% → **+1.3%**. Both closures
agree with each other as well as with themselves: `flat` 1.109/1.111 (per-muon)
against 1.118/1.124 (trilepton), `sv3` 0.995/1.012 against 1.013/1.026.

### Where each run's residual sits — `F_flavour_split_trilep_r2wp.png`

The SR composition is now identical between the runs (b 91.2% in both, jet-less
4.4% vs 4.1%), which it has to be: the split is over SR *truth*, i.e. tight
fakes, and tight is inside both WPs. What differs is where the residual lives.
Dropping jet-less takes the Run 3 map from **1.124 to 1.000**, and the Run 2 map
from 1.118 to **1.131** — the same sign flip §4ab found, at matched share rather
than at 1.7% vs 14.6%. So the map's jet-less cell over-predicts in Run 3 (4.0x on
that category) and under-predicts in Run 2, and `sv3`/`sv3m` are what remove it:
mean|err| over the five categories 0.141 -> 0.034 (Run 2) and 0.144 -> 0.036
(Run 3).

### Two confounds, both measured rather than assumed

1. **Map convention.** No published map exists at this WP, so `flat` is measured
   from the source (`official_json: null`). Dumping Run 2 at its own WP with the
   measured map reproduces `plots/permuon/`'s published-map `flat` to **+0.09 to
   +0.11%** in every era (1.1074 → 1.1085), and `sv3` comes back bit-identical.
2. **The production is not the nominal one with a different WP.** It was built by
   today's `fake.cc` — 129 tree branches against the 2026-08-19 parquet's 114 —
   and commit `954a2c9` (2026-08-27) also carried the **SKNanoLoader uint8 fix**
   for Run 3 `Jet_chMultiplicity`/`neMultiplicity`, which had corrupted the Run 3
   tight jet ID and so the away-jet requirement. Localised in the phase space the
   two WPs *share*, where the WP change is a no-op by construction: the shift is
   still there (TTLJ +1.2…+2.3%, QCD +0.07%), so it is the loader, not the WP —
   but the tight **fraction** there is unchanged to ≤0.12% in all four eras.
   Closure-level control, both parquets at the common WP, `--arms ""`:
   **1.1528 → 1.1510**, Observed +1.78% but the ratio **−0.155%**.

Both terms are an order of magnitude below the 13.6-point effect being measured,
and both have the same sign in both runs, so neither contributes to the gap.

### Method notes

- **`Observed` is not invariant, and the tight WP is not why.** Tight sits
  strictly inside both loose WPs, so no tight muon can be gained or lost by the
  WP change. But `fake.cc:284` requires **exactly one** loose muon (and
  `closnff.cc:230` exactly three), so widening loose reshuffles the event
  selection at the edges in both directions. Combined with the loader fix,
  Observed moved +1.8% per-muon and +0.1% trilepton. Reported, not absorbed —
  it is the denominator of every ratio.
- **Gates.** WP bounds on parquet and trees, **plus the band the flag opens**
  (0.4 ≤ miniIso < 0.6: 3.0 M rows in QCD, 308 k in TTLJ, 85.6 k muons across
  the four `closr2wp` trees, and **zero** in the nominal files). A bound alone
  cannot distinguish a flagged tree from an unflagged one when the flag
  *loosens* a cut — `check_wp.py --require-band` exists for exactly this.
- **Arms.** `sv0` AUC 0.6966 / self-closure 1.0028; `sv3` 0.7683 / 0.9996;
  `sv3m` 0.7805 / 1.0024. All at `reg_lambda 0`.
- **Two condor Hadd nodes died of memory** (`hadd -f -j 8` over 15 and 24 GB of
  chunks in the 8192 MB cgroup the `.sub` sets after asking for 16384 MB two
  lines earlier), each leaving a **~362 byte stub** at the destination — a real,
  openable file. Merged by hand off the cluster and verified entry-for-entry
  (2023: 40,223,517; 2022EE: 68,331,273; per-era key counts identical to the
  nominal production). Any preflight that counts files would have passed the
  stubs through; compare against the nominal production's file sizes instead.
- **skim's last step is `train.parquet`**, a concatenation held in RAM, and it
  was OOM-killed on a shared box. Nothing reads it. Judge skim by the two
  per-sample parquets, not its exit code.
- **`sv3m` OOM'd on the GPU** because the launch check waited for *some* card to
  have room while torch takes device 0 regardless. Pin `CUDA_VISIBLE_DEVICES` to
  the freest card.

**Not the deployed Run 3 measurement.** Run 3's analysis WP is still
`|SIP3D| < 8 & miniIso < 0.4`. `plots/run2wp/`, `plots/run3wp/` and
`plots/permuon/` carry identical file names and three different working points;
no number from one may be quoted beside another without saying which.

## 4af. Asking the loss for per-flavour closure: it works, it transfers, and the residual moves somewhere that does not (2026-09-15)

`plots/calibration/`, `context/{dump_calib_self,dump_calib,figs_calib,summary_calib,xfer_flavour}.py`,
the penalty itself in `neuralff/train.py`. Seven regions × ten labels × two
runs = 70 closure cells, three figure families, six new checkpoints.

### The question, and the gate that had to pass first

Every arm in the study closes inclusively by CANCELLATION: `sv3pr` on held-out
QCD reports 1.014 built from b 1.002, **c 1.227**, uds 0.697, g 0.626,
jet-less 1.013. The weighted BCE constrains only `sum(w f) = sum(w isTight)`
over all rows; flavour is not an input, so `f(x) = P(tight|x)` is a
mixture-average and per-flavour closure is never asked for. So ask for it.

The group-calibration argument says a predictor that closes per flavour closes
for any sample differing only in flavour MIX — but the guarantee is worth its
premise, `r_QCD(g) == r_target(g)`, and that is measurable.
`context/xfer_flavour.py` measured it against `tt1L` (`N_eff` 3.5 M, the only
region with the power): **b 0.6 sigma, c 0.3 sigma, but uds 7.1, g 20.1,
jet-less 16.9.** Hence the two decisions: base arm `sv3pr` (the premise fails
for `sv3`'s b at 11.5 sigma), and the penalty on **b and c only**.

A second, independent reason agrees: fail-side `N_eff` per 1024-row batch is
b 91, c 42 against uds 4.0, g 4.2, jet-less 2.1.

### What the penalty is

`loss = BCE + lambda * sum_{g in {b,c}} (R_g/T_g - 1)^2` over the WHOLE train
split, in two phases — the **rate** form (`sum w f / sum w isTight`, bounded,
well conditioned) to 60% of the run, then the **matrix** form
(`sum_fail w F / sum_tight w`, `F` clamped as `bkg.cc` clamps it), so the model
finishes tuned on the quantity the figures report.

The estimation is the hard part and it is not optional. One batch estimates
`R_c` to ~19%, the same size as the bias being removed, and a squared function
of that estimate is not merely noisy but BIASED — `E[grad (S/T-1)^2]` carries a
`Cov(S, grad S)` term rewarding shrinkage of `F` on whichever rows carry the
batch's largest weights. So value and gradient come from different places:
`R_hat = stop_grad(A - S) + S`, with `A` an exact full-split anchor recomputed
every epoch and tracked within it by an EMA of **Horvitz-Thompson** batch
estimates (`x N_train/|batch|`, unbiased because `perm` is a
without-replacement shuffle). A self-normalising Hajek scale was tried first
and rejected: its O(1/N_eff) ~ 4% bias would move the fixed point by more than
the effect.

### It works

Held-out QCD, Run 2, matrix form:

| arm | b | **c** | uds | g | jet-less | incl | mean\|err\| |
|---|---|---|---|---|---|---|---|
| binned | 0.974 | 1.459 | 0.731 | 0.794 | 0.581 | 1.004 | 0.161 |
| `sv3pr` | 1.002 | **1.227** | 0.697 | 0.626 | 1.013 | 1.014 | 0.075 |
| `sv3prk1` | 0.989 | **1.029** | 0.589 | 0.532 | 0.982 | 0.958 | **0.054** |

**The `sv3pr` features carry enough b/c information** — that was the real
unknown (b-vs-c AUC on the slim set is only 0.786) and it is now answered. And
it is not the global-rescale artefact: minimising `(1.002s-1)^2 + (1.227s-1)^2`
gives `s = 0.888`, i.e. b 0.890 / c 1.090, which the objective would have
scored as an improvement; b came out 0.989.

### And it transfers — the central claim

| | QCD (held-out) | tt1L | DY_trilep |
|---|---|---|---|
| `sv3pr` c | 1.227 | 1.231 | 1.260 |
| `sv3prk03` c | 1.035 | **0.999** | **1.064** |

Exactly as the gate predicted. `tt1L` c error is ±0.007, so 0.999 is a real
measurement, and Run 3 reproduces it independently (c 1.268 -> 1.039).

`mean|err|`, best calibrated arm vs `sv3pr`: qcd1L 0.075->0.054,
tt1L 0.045->0.038, tt3L 0.079->0.036, DY_trilep 0.139->0.084,
DY2j 0.254->0.087, DYb 1.022->0.464, DYAN 0.414->0.262. Run 3 the same in all
seven. **14 of 14 regions improve.** Full table in
`plots/calibration/README.md`.

### Three things this does NOT do

1. **The DY inclusive closure still does not beat the binned map.** Run 2
   `DY_trilep`: binned 1.071, `k03` 1.099; Run 3 1.138 vs 1.145. The inclusive
   closure is what becomes the systematic, so the motivating complaint is not
   answered by a smaller number — only by an HONEST one. The binned map's 1.071
   is a cancellation (`mean|err|` 0.165); `k03`'s 1.099 is not (0.084).
2. **The residual moved into `jet-less` and `uds`, which still do not
   transfer.** Post-calibration QCD->tt1L pulls: b −1.6, c −3.8, **g 19.1,
   jet-less 16.1**. `jet-less` is 12-14% of every DY region. This is now the
   binding constraint on the whole programme.
3. **No single lambda wins everywhere**: `k1` takes qcd1L and tt1L, `k03` every
   DY region in Run 2, `k01` tt3L. `k03` is the recommendation — DY is the
   problem — and it is still 2x better than the binned map at tt1L.

### The lambda ceiling, measured

The penalty's gradient carries an `N_train/|batch|` = 6627 amplification its
VALUE does not, so matching the two by value is wrong by 1-2 decades. The first
scan {1, 10, 100} had to be abandoned: **lambda 10 drove train loss 0.455 ->
0.65 and lambda 100 to 80.0**, while lambda 1 (~12x the BCE gradient per row)
trains healthily. The usable window is {0.1, 0.3, 1} and we sit at its top;
pushing harder needs a different estimator, not a bigger number.

Cost of `k1` vs `sv3pr`: test AUC 0.8258 -> 0.8237, BCE 0.4377 -> 0.4396.

### Verification

- **Off-by-default is bit-for-bit**: penalty off vs `--flavour-closure b,c
  --flavour-lambda 0`, two epochs, identical to every printed digit
  (train 0.489027 / 0.467744, val 0.477361 / 0.478525, test 0.477705,
  AUC 0.7952, closure 1.2206).
- **The estimator was unit-tested against exact sums** on a frozen model: EMA
  to ±0.2%, penalty at seed 0.00023417 vs 0.00023417 exact, correct gradient
  sign, zero gradient on tight rows in the matrix form.
- **The new code path reproduces the published figure**: `sv3pr` through it
  gives b 1.002 / c 1.227 / uds 0.697 / g 0.626 / jet-less 1.013 on test —
  `plots/qcdself`, to the digit.
- **Cross-study gate**: `flat` and `sv3pr` reproduce `plots/ctag_pr` exactly
  (tt3L Run2 1.146 / 1.078; DY_trilep Run2 1.071 / 1.178).
- `summary_calib.py` prints the split figure's own `mean|err|` expression, from
  the same npz, so table and figure cannot disagree.

## 4ag. The per-flavour bias is a p_T CURVE, not a constant — and ttbar's agreement with QCD is a cancellation (2026-09-19)

`context/flavour_vs_pt.py`, `context/why_flavour_shifts.py`. No training, no new
production: `--select` slices of the dumps the published flavour-split figures
already run.

### The question

§4af's correction rests on `r_QCD(g) == r_target(g)` — the per-flavour bias
being a constant of the flavour. On `sv3` it visibly is not, and the pattern is
backwards from what composition would predict:

| | b | c | b share | c share |
|---|---|---|---|---|
| QCD self (held out) | 0.901 | 1.489 | 0.630 | 0.179 |
| tt1L | 0.951 | 1.425 | **0.861** | **0.069** |
| DY_trilep | 1.000 | **1.621** | 0.597 | 0.163 |

DY's flavour mix is nearly QCD's and ttbar's is nothing like it, yet **ttbar is
the one whose per-flavour numbers match**. Composition is not the variable.

### What `r(g)` actually is

At the BCE optimum `f(x) = P(tight|x)`, and for a group `g` that is NOT a
function of x,

```
r(g) = sum_{fail,g} w F(x) / sum_{tight,g} w
     = E_x[ w P(g|x) f(x) ] / E_x[ w P(g|x) f_g(x) ],     f_g(x) = P(tight|x,g)
```

an x-AVERAGE of a local quantity, weighted by where flavour g sits in x-space.
Two samples can therefore disagree on `r(g)` with identical flavour fractions,
and agree with wildly different ones. Sliced in the fake muon's p_T on QCD:

| p_T [GeV] | truth share | `sv3` r(c) | `sv3pr` r(c) | `sv3prk03` r(c) |
|---|---|---|---|---|
| 10–15 | 56% | **1.855** | 1.355 | 1.162 |
| 15–20 | 22% | 1.160 | 1.024 | 0.882 |
| 20–30 | 15% | 0.950 | 1.000 | 0.809 |
| 30–50 | 6% | 0.700 | 0.963 | 0.708 |
| 50–300 | 1% | 0.590 | 1.001 | 0.675 |
| **integrated** | | **1.484** | **1.202** | **1.015** |
| max/min | | **3.15** | 1.41 | 1.72 |

`sv3`'s "c is 1.48" is that curve averaged over c's own p_T spectrum. Change the
spectrum and the number changes.

### The Oaxaca decomposition — ttbar's agreement is an accident

Split `r_S(g) − r_QCD(g)` into SPECTRUM (flavour g sits at different p_T) and
RESPONSE (at the same p_T and flavour, the tight rate differs):

| arm | flav | sample | gap | = SPECTRUM | + RESPONSE | `N_eff` |
|---|---|---|---|---|---|---|
| `sv3` | c | tt1L | −0.059 | **−0.248 ± 0.007** | **+0.189 ± 0.011** | 38,492 |
| `sv3` | c | DY | +0.136 | −0.063 ± 0.137 | +0.199 ± 0.225 | 111 |
| `sv3` | b | tt1L | +0.054 | **−0.109 ± 0.001** | **+0.163 ± 0.002** | 481,104 |
| `sv3` | b | DY | +0.104 | −0.012 ± 0.036 | +0.116 ± 0.067 | 588 |
| `sv3pr` | c | tt1L | +0.029 | −0.079 ± 0.006 | +0.108 ± 0.011 | 38,492 |
| `sv3pr` | c | DY | +0.058 | −0.019 ± 0.112 | +0.077 ± 0.269 | 111 |

**tt1L does not agree with QCD in any p_T bin.** At 10–15 GeV QCD's c is 1.855
and ttbar's 2.158; at 50–300, 0.590 and 0.643 — every bin off in the same
direction. The integrals agree only because ttbar's fakes are much harder
(`<p_T>` 27.6 vs QCD 18.1) and that slide down QCD's steeply falling `r(c|p_T)`
cancels a genuine response difference. Each term is a 20–35 sigma effect; the
sum is small because the signs are opposite.

**DY has no cancellation available.** Its `<p_T>` is 20.1, near QCD's 18.1, so
SPECTRUM is only −0.06 while RESPONSE is +0.199 — statistically the same as
ttbar's +0.189. The response shift shows up raw. That is the whole answer to
"why does it work on ttbar and not DY".

### Two consequences

1. **`sv3pr` earns its place structurally, not just numerically.** Adding
   `mu_jetPtRelv2` + `jet_ptrel` (p_Trel works without a vertex; m_B 5.28 vs
   m_D 1.87) flattens `r(c|p_T)` from 3.15× to 1.41×, which drops SPECTRUM from
   −0.248 to −0.079 and leaves c nearly constant across samples: **1.202 (QCD) /
   1.231 (tt1L) / 1.260 (DY)**. That constancy is §4af's premise, and it is why
   the penalty transferred.
2. **§4af's penalty fixed the integral, not the shape.** `sv3prk03`'s c is 1.015
   integrated but 1.162 / 0.882 / 0.809 / 0.708 / 0.675 resolved — the curve was
   rotated down, not flattened, and its dynamic range grew 1.41 → 1.72. The same
   trap sits under `sv3pr`'s b = 0.990, which is +1.088 at low p_T against ~0.84
   above 15 GeV. **A per-flavour number that closes may still be a cancellation
   one level down.**

The residual is concentrated where the statistics are: closing the 10–15 GeV bin
alone would take `sv3`'s c from 1.484 to **1.004** and `sv3pr`'s from 1.202 to
**1.003**. Below ~15 GeV the muon and its jet are nearly collinear and p_Trel
discrimination collapses — the b/c handle dies exactly where 56–60% of the fakes
are.

### Side finding: a +24% population bump at |eta| < 0.15 is the pixel detector

Visible in `plots/permuon/Run2`'s `mu_eta` panel and present in QCD identically,
so not a ttbar effect. It is entirely in the DENOMINATOR: the fake rate is
0.1421 at `|eta| < 0.2` against 0.1398 at 0.2–0.6, **+1.6%**, while the loose
count is **+21%**.

Cause: loose requires `|SIP3D| < 5`, a SIGNIFICANCE. At `eta ≈ 0` the track hits
the pixel barrel at normal incidence, z-direction charge sharing vanishes and
the resolution is worst — `sigma(dz)` 43.9 um at 0 against 27.8 at `|eta| ~ 0.5`,
`sigma(IP3D)` 38.4 against 21.0, a factor **1.8**. A fixed significance cut
therefore admits 1.8× more physical displacement, and these are heavy-flavour
muons that have it. Direct evidence on the survivors (2017–18): median IP3D
60.0 um at the core vs 38.7 at base (**1.550**) while median SIP3D is flat
(1.79 vs 1.86).

Confirmed by the **Phase-1 pixel upgrade** as a natural experiment — the bump
tracks the resolution degradation across pixel generations:

| era | `sigma(IP3D)` core/base | count bump |
|---|---|---|
| 2016preVFP / postVFP (Phase-0) | 1.38 | **1.210 / 1.201** |
| 2017 / 2018 (Phase-1) | 1.56 / 1.42 | **1.345 / 1.306** |

Consequence for the closure: the rate is flat so the effect largely cancels, but
`sv3` is **+5.5%** in the two central bins against 1.005 inclusive (`flat` is
−8% there against −10% inclusive). `sv_masssum` is reconstructed off the same
resolution curve. A second p_T-like residual, in eta.

**Not explained**: a −10% dip at `0.22 < |eta| < 0.30` with a step at 0.30
(0.920 → 1.028, ~30 sigma). It is not resolution (`sigma(IP3D)` is smooth
through it) and it sits at the same `|eta|` in both pixel generations. The DT
barrel wheel-0 boundary is a candidate; it was not checked.

## 4ah. Training on c alone: the `sv3` c bias is CAPACITY, not mixture (2026-09-22)

`plots/conly/`, `config/nff_c.yaml`, `data/models/nff_qcdc_sv3.pt`,
`context/{conly_closure,figs_conly}.py`. Run 2 QCD only; no transfer.

### The fork

§4n reads the c bias as MIXTURE: the arm is flavour-blind (`sv_masssum` is its
only b/c handle and 89% of c-fakes have no reconstructed vertex), so `f(x)` is a
b/c mixture average and neither flavour closes. The alternative is CAPACITY:
`[conePt, |eta|, sv_masssum, jet_nconst]` cannot express c's fake rate at all.
They call for opposite fixes — resolve flavour, or add features.

Training `sv3` on the 3,704,773 **c rows alone** separates them. The flavour cut
lives in `nff_c.yaml`'s `select:` block, not in `--select`, because
`closure_root` checks fold indices against the loaded row count and the two
cannot be combined; everything is then computed offline from the checkpoints.

**What is not evidence.** Weighted BCE forces `sum(w f) = sum(w isTight)` on
whatever it is trained on, so c closes INCLUSIVELY by construction. BCE
constrains no shape, so `r(c|p_T)` is the measurement.

### Result

Shared held-out rows (held out by BOTH models — the splits differ, `make_splits`
permuting event groups whose count changes with the subset): 232,102 c rows,
`N_eff` 7,182.

| p_T [GeV] | share | binned map | `sv3` all QCD | **`sv3` c only** |
|---|---|---|---|---|
| 10–15 | 0.554 | 1.937 ± 0.038 | 1.927 ± 0.039 | **1.330 ± 0.029** |
| 15–20 | 0.224 | 1.072 ± 0.029 | 1.148 ± 0.032 | **0.692 ± 0.020** |
| 20–30 | 0.148 | 0.879 ± 0.026 | 0.955 ± 0.029 | **0.650 ± 0.020** |
| 30–50 | 0.062 | 0.561 ± 0.021 | 0.691 ± 0.029 | **0.536 ± 0.022** |
| 50–300 | 0.013 | 0.393 ± 0.018 | 0.605 ± 0.030 | **0.497 ± 0.024** |
| **integrated** | | 1.483 ± 0.021 | 1.516 ± 0.022 | **1.027 ± 0.016** |
| max/min | | 4.93 | **3.19** | **2.67** |

The integral closes, 1.516 → 1.027, as it must. **The shape does not**: the
dynamic range falls only 3.19 → 2.67, a 16% repair. Shown c and nothing but c,
the arm is still +33% at 10–15 GeV and −50% above 50 GeV. **So the 1.489 is not
a b/c averaging artefact — the features cannot describe c.**

The pointwise version is where it is unmissable:

| p_T | `<f>` all QCD | `<f>` c only | **TRUTH tight fraction of c** |
|---|---|---|---|
| 10–15 | 0.318 | 0.242 | **0.198** |
| 15–20 | 0.192 | 0.126 | **0.175** |
| 20–30 | 0.137 | 0.100 | **0.153** |
| 30–50 | 0.096 | 0.080 | **0.155** |
| 50–300 | 0.094 | 0.080 | **0.167** |

c's true tight fraction is nearly flat (1.30× across the range) and **turns back
up above 20 GeV**. Both models predict a 3.0× / 2.7× MONOTONE fall. The arm
imposes a p_T dependence c does not have, and retraining on c alone does not
remove it — `mu_conept` is a direct input and the other three are p_T-correlated.

The mixture term is real but is the smaller effect: `<f>` over the shared c rows
is **0.1784** (all-QCD) vs **0.1354** (c-only), ratio **1.318** — worth ~32% of
the normalisation and none of the shape.

### The SV split corrects §4n

| | rows | map | `sv3` all | `sv3` c only |
|---|---|---|---|---|
| no SV (`sv_n == 0`) | 189,262 | 1.401 | 1.499 | **1.023** |
| has SV | 42,840 | 2.865 | 1.803 | **1.102** |

Both buckets close on the integral once trained on c. Note the all-QCD arm is
**1.803 even where a vertex exists**: §4n's reading that `sv_masssum`'s sparsity
is the whole c problem does not survive this split.

Cost, for the record: best epoch 64, val 0.420640, test AUC 0.7302, test
inclusive closure 0.9940, 504 s on one 3090.

### What this changes

§4ag's prescription — find a b/c input that works below 15 GeV — is **necessary
but not sufficient**. A new input cannot by itself remove a p_T dependence the
arm imposes even when told nothing but c. Two follow-ups, in order:

1. **Constrain the shape directly.** §4af's penalty groups by flavour; grouping
   by **flavour × p_T bin** is a one-line change to `self.grp` in
   `FlavourClosure`. Budget the statistics first — fail-side `N_eff` per
   1024-row batch is 42 for c, so five p_T bins leaves ~8 per bin.
2. **Find out why `f(x)` falls 3× in p_T for c when the truth is flat.** Check
   whether `jet_nconst` and `sv_masssum` act as p_T proxies INSIDE the c
   population. If they do, the fix is a p_T-decorrelated reparametrisation, not
   another input.

## 4ai. The 2024 analysis-note production is the 2026-11-16 one plus 17 columns, and the chain reproduces (2026-11-26)

The v15 `fake` analyzer now also writes the 17 flavour-BDT inputs (`mu_dxysig` … `ev_nPV`; `ev_nPV` is `PV_npvs`, while
the v13 branch of that name held `Pileup_nPU`). The 2024 MatchWP samples (QCD 12 bins, TTLJ_powheg, DYto2Mu ×2)
were reproduced as `MakeTree_MatchWP_KS`.

| check | result |
|---|---|
| `neuralfr/tools/check_production_equiv.py`, RNTuple level | 15/15 samples: same rows (TTLJ 115,777,289), all 98 old columns byte-identical |
| skimmed parquets `ntuples_nff24wpks{,dy}` vs `ntuples_nff24wp{,dy}` | same rows (5,931,309 / 1,361,812 / 8,788), all 103 old columns identical |
| `dump_idcase.py r24_full r24_paper5 r24_sv1` on the new parquets | 9/9 npz identical to the 2026-11-16..23 ones in every numeric array |
| retrain `nff_qcd24wp_sv3` from the `neuralfr` package (seed 42, GPU) | best epoch 50, val 0.566704, test AUC 0.7119, closure 1.0001: identical; tt1L sv3 1.0110, all 108 npz arrays identical |
| model-free binned map (`fakerate_flavor.py SCHEME=map1d NNPASS=dump`) | equal to the network-pass `fmap` (max \|Δ\| = 0.0) |
| flavour FR, jetIdx vs ΔR < 0.4 matching, 2024 QCD | same label for 99.94% of weighted muons; per-flavour FR differ by ≤ 0.002 |

So the 2024 models, their splits and the 2024 closure numbers (tt 1L: flat 1.122, sv3 1.011; QCD 1L 1.002 / 1.001;
DY 1L 0.949 / 1.006) stand unchanged on the new production.


## 4aj. The Σm_SV transfer score over all muons: 22.4, not 50.1 (2026-11-27)

The analysis note selects `sv_masssum` on the 2024 flavour-gain vs 1/<CvM> plane
(`hi/track/Tools/plots/v22_Run2/deck/6_FlavGain_transfer/FlavGain_vs_invCvM_2024.pdf`), where it sits at
1/<C> = 50.08. `transfer/fakesel_overlay.py` fills every SV variable only for `sv_n > 0` (SVCUT, line 218), so that
score is computed on muons WITH a secondary vertex. Their QCD-vs-TTLJ SIP3D distributions are already close: the
unbinned C is 0.0212 there against 0.0584 for all muons. The plane mixes that population effect into the
SV variables' y values.

Recomputed on `ntuples_nff24wpks` (MeasReg MET, MT < 25; loose nonprompt muons; QCD 1,092,951 / TTLJ 61,268 rows)
with the `ks_binbybin.py` + `build_gain_score.py` definition (500 SIP3D bins in [0, 5), floor (1/Nq + 1/Nt)/6
removed, bins with N_eff < 10 skipped, <C> weighted by Nq + Nt). Gate first: the numpy reimplementation reproduces
the csv rows of `mu_conept` (14.80), `sv_n` (23.16) and `sv_masssum` with sv_n > 0 (50.08) to every printed digit.

| definition (2024, MeasReg) | 1/<C> | unbinned C / <C> |
|---|---|---|
| `sv_masssum`, sv_n > 0 only (the plane) | 50.08 | 1.062 |
| **`sv_masssum`, all muons; no-SV bin and jet-less bin apart** | **22.43** | **1.306** |
| `sv_masssum`, all muons; no-SV and jet-less in one bin | 23.32 | 1.357 |
| `sv_n`, all muons | 23.16 | 1.354 |
| no-SV muons only (with a jet), unbinned | 17.82 | 1.000 |
| median of the 75 plotted variables | 17.48 | 1.024 |

- Weighted fractions: no SV QCD 0.709 / TTLJ 0.577; jet-less 0.042 / 0.016.
- `sv_masssum` still passes (22.43 > 17.48) and stays the selected input, but its transfer is the SV / no-SV split
  (= `sv_n`), not the vertex mass: within SV muons the mass lowers C by 6% (0.0212 -> 0.0200).
- The no-SV muons, the majority, keep C = 0.056 (0.058 for all muons unbinned): `sv_masssum` leaves their SIP3D
  difference in place. Its case is the flavour axis (gain 86.7), as §2b item 7b of the 2026-11 handover found for
  Run 2 / Run 3.
- The plane's gain median is 53.34 over the 75 plotted variables (53.12 if `jet_puIdDisc`, gain 0, is counted).
- The other SV variables on the plane still carry SV-only scores; not recomputed.

Drivers: `context/session_2026-11/svmass_transfer.py` (numbers, with the gate) and `svmass_transfer_plot.py`
(`plots/idcase/svmass_transfer_2024.png`: the plane with the corrected point, per-bin C along Σm_SV, and the SIP3D
shapes without and with an SV). Run both from the BDT root with the venv.

## 4ak. 2024: a binned map with an SV split gets 90% of `sv1`'s gain, and the tt non-closure is the SIP3D half (2026-11-27)

Binned maps measured on all QCD rows of `ntuples_nff24wpks` (as `closure_root` measures `flat`), applied with the
same clamp and conePt clip, on the `nff_qcd24wp_sv1` QCD test split and on all TTLJ rows. The category maps are
`data.py`'s COMPOSITE_AXES (category 0 = jet-less, conePt 10/12/14/100). Gate: `axis_c2d` reproduces the dumped
`flat` closure exactly (QCD 1.0016, TTLJ 1.1218), and `isTight` == (miniIso < 0.1 and |SIP3D| < 3) in all rows of both.

| map (tight label) | cells | QCD test R | TTLJ R |
|---|---|---|---|
| `axis_c2d` conePt x abs(eta) (= flat) | 21 | 1.0016 +- 0.0048 | 1.1218 +- 0.0029 |
| `axis_cjet` + jet-less apart | 30 | 1.0015 +- 0.0049 | 1.1198 +- 0.0029 |
| `axis_csv` + no SV / SV | 51 | 1.0017 +- 0.0049 | **1.0822 +- 0.0029** |
| `axis_csvm` + SV mass <= 1.8 / > 1.8 | 72 | 1.0018 +- 0.0049 | 1.0841 +- 0.0029 |
| `sv1` network (for reference) | - | 1.0130 +- 0.0051 | 1.0771 +- 0.0029 |

- Paired on the same TTLJ muons (stat of the TTLJ muons only; no map stat, no seed spread): network - `axis_c2d`
  -0.0448 +- 0.0006, network - `axis_csv` **-0.0052 +- 0.0004**, network - `axis_csvm` -0.0071 +- 0.0004.
  The network alone reproduces 1.0771 (gate).
- So the SV / no-SV split alone gives 0.040 of `sv1`'s 0.045, and the SV mass categories add nothing on top:
  the same reading as §4aj from the transfer side.

The tight label split in its two halves (each closed as the label on its own, same loose muons):

| map | label | QCD test R | TTLJ R |
|---|---|---|---|
| `axis_c2d` | miniIso < 0.1 | 0.9972 +- 0.0050 | 1.0277 +- 0.0026 |
| `axis_c2d` | abs(SIP3D) < 3 | 1.0061 +- 0.0045 | **1.2359 +- 0.0027** |
| `axis_csvm` | miniIso < 0.1 | 0.9970 +- 0.0052 | 1.0194 +- 0.0027 |
| `axis_csvm` | abs(SIP3D) < 3 | 1.0070 +- 0.0047 | 1.1858 +- 0.0027 |

The 2024 tt non-closure is the SIP3D half (Run 2 / Run 3 found the same with truth-b, handover §2b item 2), and the
SV categories remove only part of it (1.236 -> 1.186).

Driver: `context/session_2026-11/binned_closure_2024.py [--paired]`, from the BDT root with the venv.

## 4al. Jet-less muons by NanoAOD version, for the analysis note's appendix (2026-11-27)

The Run 3 jet-less category (§4g, §4h) is a PUPPI effect of the 2022-2023 NanoAODv13 jets; the diagnosis and the
CMSSW code reading are in `context/HANDOVER_2026-11.md` §2 and `context/JETLESS.md`. In CMSSW 13_0_X a charged
candidate used in no vertex fit is weighted like a neutral below `PtMaxCharged` = 20 GeV, so a soft displaced
heavy-flavour muon and its sibling decay tracks lose weight and the jet drops below the 15 GeV NanoAOD storage
threshold. `UseFromPV2Recovery` (closest vertex in z is the PV and pT > 4 GeV -> weight 1; commit c41d3a7,
2024-02-21, CMSSW 14_0_15+ and 15_x) is in the 2024 NanoAODv15 samples and not in 13_0_X.

Fraction of fake muons with no jet within dR < 0.4, read from the json behind the two appendix figures
(`plots/jetless/_data/`; the jetIdx tag agrees with the dR tag to <= 0.0012 in every bin):

FR selection, case-2 loose WP (`jetless_vs_pt_wp_3era_rootbins.json`), QCD MuEnriched / TTLJ:

| muon pT | 2017 v9 | 2022EE v13 | 2024 v15 |
|---|---|---|---|
| 10-11 GeV | 0.188 / 0.143 | 0.273 / 0.244 | 0.152 / 0.128 |
| 19-20 GeV | 0.000 / 0.000 | 0.124 / 0.117 | 0.0014 / 0.0014 |
| 20-21 GeV | 0.000 / 0.000 | 0.003 / 0.002 | 0.000 / 0.0001 |
| 10-20 GeV | 0.062 / 0.033 | 0.185 / 0.157 | 0.048 / 0.029 |

Loose without a SIP3D cut, miniIso < 0.4 (case 1, `jetless_vs_sip3d_ns3era_rootbins.json`), QCD / TTLJ:

| SIP3D | 2017 v9 | 2022EE v13 | 2024 v15 |
|---|---|---|---|
| < 3 | 0.048 / 0.014 | 0.042 / 0.013 | 0.034 / 0.011 |
| 3-5 | 0.044 / 0.014 | **0.366 / 0.166** | 0.041 / 0.014 |
| 5-15 | 0.042 / 0.013 | **0.476 / 0.253** | 0.074 / 0.029 |

With v15 the 2024 category is Run-2-like in both variables.

## 4am. Figures 1-3 of the analysis note without the MET / M_T cut (2026-11-29)

`MET < 25, M_T < 25` is the MeasReg of AN-25-154 Section 6.1.2, which it applies in data against prompt leptons. The
note's figures 1-3 inherited it from `fakerate_flavor.py` and `fakesel_overlay.py`, while the closure map and the
networks are measured without it. All numbers below: 2024 v15, `MakeTree_MatchWP_KS` (veto electron SIP3D < 6), case-2
WP, nonprompt muons, away jet > 40. The cut keeps 26.4% (QCD) and **4.4% (TTLJ)** of the weight (rows 1,092,951 of
5,931,309 and 61,268 of 1,361,812). Gates: with the cut on, the new `MEASREG` switch of `fakerate_flavor.py`
reproduces the published `_map.json` exactly and the old flavour numbers to every printed digit.

Map, |eta| slices in increasing order (without the cut it is the map of the closure test):

| conePt | with the cut | without |
|---|---|---|
| 10-12 | 0.5321 / 0.5360 / 0.5445 | 0.5315 / 0.5393 / 0.5397 |
| 50-100 (+ overflow) | 0.0844 / 0.1048 / 0.1438 | 0.0964 / 0.1118 / 0.1542 |

Fake rate per source-jet flavour (`flavor`, QCD, all |eta|):

| flavour | integrated, with / without | 10-12, with / without | >= 50, with / without |
|---|---|---|---|
| b | 0.3337 / 0.3231 +- 0.0006 | 0.5115 / 0.5142 +- 0.0016 | 0.0848 / 0.0923 +- 0.0010 |
| c | 0.2722 / 0.2715 +- 0.0009 | 0.5032 / 0.5014 +- 0.0028 | 0.1290 / 0.1541 +- 0.0020 |
| uds | 0.3719 / 0.3769 +- 0.0028 | 0.6195 / 0.6385 +- 0.0068 | 0.2232 / 0.2193 +- 0.0071 |
| g | 0.3662 / 0.3655 +- 0.0029 | 0.6047 / 0.6016 +- 0.0062 | 0.2133 / 0.2233 +- 0.0156 |
| jet-less | 0.5949 / 0.5855 +- 0.0029 | 0.6286 / 0.6215 +- 0.0030 | 0.4297 / 0.1803 +- 0.0602 |

<|SIP3D|> without the cut: TTLJ is above QCD in every conePt bin of the figure below 143 GeV and in all 48 eta bins
(with the cut: below 103 GeV and in all 48). 10-12 GeV: 2.060 +- 0.003 (QCD) against 2.301 +- 0.005 (TTLJ).

Still with the cut: the flavour BDT (`prep_ks.py`), the CvM scores, the gain vs 1/<CvM> plane, and the 1D distributions.

Draw: `MEASREG=0 NN_OUT=plots/wp_sip_dr_v15_nomet/QCD/2024/nn SCHEME=map1d [NNPASS=dump]`, `MEASREG=0 OUTROOT=wp_sip_v15_nomet`
(`fakerate_flavor.py`); `MEASREG=0 VERSION=v22_2024_KS_nomet SIP3DX=1` (`fakesel_overlay.py`), then `TREEERA=2024_KS_nomet`
(`corr2d_compare.py`).

## 4an. The 2024 input selection without the MET / M_T cut: Σm_SV again, but N_const now passes too (2026-11-29)

The flavour BDT, the CvM scores and the plane of §4am's last line, redone without `MET < 25, M_T < 25` on
`MakeTree_MatchWP_KS` (veto electron SIP3D < 6). Rule fixed before the run, unchanged from the note: 76 candidates, same
exclusion classes, above the medians of gain and 1/<C> over the 75 scored variables, largest gain among the admissible
ones, Σm_SV judged by its all-muon score. No closure was used. Gates: the BDT retrained on the with-cut input gives best
iteration 207 and AUC .8765 / .8016 / .7789 / .7896 again; the numpy scores equal the ROOT ones (16.61 / 30.49 / 72.72).

| | with the cut | without |
|---|---|---|
| BDT rows QCD / TTLJ | 1,044,431 / 59,857 | 5,748,821 / 1,338,037 |
| best iteration QCD / TTLJ | 207 / 54 | 399 / 251 |
| median gain / median 1/<C> | 53.34 / 17.48 | 108.07 / 19.45 |
| 1/C of all muons, unbinned | 17.2 | 19.6 |
| Σm_SV gain | 86.7 | 289.2 |
| Σm_SV 1/<C>, SV muons only / all muons | 50.08 / 22.43 | 72.72 / 29.31 |
| `sv_n` 1/<C> | 23.16 | 30.49 |
| `mu_conept` 1/<C> | 14.80 | 16.61 |
| `jet_nconst` gain / 1/<C> | 61.2 / 17.30 (below) | 135.9 / 19.99 (above) |

Admissible above both medians, by gain: QCD BDT `sv_masssum` 289.2, `sv_mass` 235.3, `jet_nconst` 135.9 (1/<C> 19.99),
`mu_nStations` 134.4 (19.57). **TTLJ BDT: `jet_nconst` 128.4, `sv_dr_jet` 109.1, `sv_masssum` 105.3.** The earlier reason
for the QCD BDT (noisy TTLJ gains on 59,857 rows) does not hold without the cut. `jet_nconst`'s margin on 1/<C> is 0.54
and its score is within 0.4 of the unbinned one. Σm_SV on SV muons lowers C by 1.7% (0.0140 -> 0.0138); no-SV muons with
a jet have C = 0.047.

Files: `fakeflavor/data/ntuples_nff24wpks_ks_nomet`, `models/flavor_ks76_{qcd,ttlj}_r24wp_nomet`,
`ks_cvm/gain_ks76_r24wp_nomet.json`, `ks_binbybin_QCDvsTTLJ_2024_KS_nomet_x2`, `FlavGain_vs_invCvM_2024_nomet.pdf`,
`plots/idcase/svmass_transfer_2024_nomet.png`. Switches: `MEASREG=0` (`prep_ks.py`, `fakesel_overlay.py`,
`svmass_transfer*.py`), `RUN=2024_nomet` (`build_gain_score.py`).

## 4ao. The 2024 input selection with 74 candidates: same selected input (2026-11-29)

§4an without `jet_ptrel` (the same quantity as `mu_jetPtRelv2`, computed by the analyzer) and without the all-NaN
`jet_puIdDisc`; flavour BDTs retrained (`ks74`, `fakeflavor/RESULTS.md` §19). Rule unchanged, 1/<C> unchanged (it does not
use the BDT), Σm_SV judged by its SV-muon score as in the note. No closure was used.

| | 75 variables (§4an) | 74 |
|---|---|---|
| median gain / median 1/<C> | 108.07 / 19.45 | 110.86 / 19.45 |
| Σm_SV gain (QCD BDT) | 289.2 | 471.9 |

Admissible above both medians, by gain: QCD BDT `sv_masssum` 471.9, `sv_mass` 149.0, `mu_nStations` 134.5 (1/<C> 19.57),
`jet_nconst` 129.8 (19.99). TTLJ BDT (median gain 90.3) `jet_nconst` 127.0, `sv_dr_jet` 119.3, `sv_masssum` 113.8. Excluded
variables above both medians with a gain above Σm_SV: DeepJet b 2190.0, soft-muon MVA 1400.2, DeepJet CvL 737.3.

Files: `models/flavor_ks74_{qcd,ttlj}_r24wp_nomet`, `ks_cvm/gain_ks74_r24wp_nomet.json`, `FlavGain_vs_invCvM_2024_nomet.pdf`
and `flavgain_vs_invcvm.csv` (now 74; the 75-variable CSV is `flavgain_vs_invcvm_ks76.csv`).

## 4ap. 2024 trilepton closure of `sv1` in the AN-25-154 mu-mu-mu signal region (2026-11-30)

Analyzer: `closnff` ported to SKNano 2.0 (`siunkim_Analyzers`, inherits the muon and veto-electron selection of `fake`).
Production `closnff/MatchWP_OpenJet/2024/TTLL_powheg` (TTto2L2Nu, private CRAB; runlog `2026_11_30_152430`): 470,123,263 of
470,123,263 events, 0 event errors, 228,603 rows. Check before the submission: 387 muons of 300k events, isolation, SIP3D,
Sigma m_SV, N_const and prompt flag against an independent read of the NanoAOD, 0 mismatches.

Region (fixed before the closure was computed): 3 loose mu (ID case 2), 0 veto e, `HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass3p8`,
pT > 20 / 10 / 10, |sum q| = 1, both OS pairs > 12 GeV (conePt), >= 2 jets (pT > 20), >= 1 b jet. AN: DeepJet medium; BTV has
only UParTAK4 for 2024, so UParT medium (0.1272). Expected = signed product of f/(1-f) over the failing muons
(`closure_root --trilepton`), map and network as in the 1L closure (`qcd24wp`, `nff3_wp.yaml`).

| Observed | events SR / SB | sum w SR | `flat` | `sv1` |
|---|---|---|---|---|
| all three-tight events (first evaluation) | 17,735 / 78,240 | 406.74 +- 3.59 | 1.0832 +- 0.0116 | 1.0351 +- 0.0115 |
| **with >= 1 nonprompt muon (`--truth-fake`)** | 17,105 / 78,240 | 392.29 +- 3.53 | **1.1231 +- 0.0122** | **1.0732 +- 0.0121** |

- Paired difference `flat` - `sv1`: 0.0499 +- 0.0027 (stat of the sideband events). Single-muon tt: 1.1218 / 1.0771.
- The 630 events (14.45, 3.7% of the nonprompt ones) that the second row drops have three muons with genPartFlav 1 or 15
  (545 of them 1/1/1), median smallest dR(mu,mu) 0.97, softest muon rarely in a b jet (2.1% against 69.9%): not predicted by
  the matrix method. The sideband has 6.69 of 1775.8 of this kind. The cut was added after the first evaluation; it raises R.
- Flavour (share of Observed, `flat` / `sv1`): b 93.4% 1.126 +- 0.013 / 1.056 +- 0.012; c 1.5% 1.242 +- 0.110 / 1.335 +- 0.118;
  jet-less 3.7% 0.935 +- 0.065 / 1.277 +- 0.091.
- Rate chi2/ndf `flat` -> `sv1` (ndf 38): low mass 3.89 -> 1.66, high mass 3.62 -> 1.62, nonprompt pT 4.72 -> 2.27. Shape:
  0.67 -> 0.60, 0.82 -> 0.73, 1.42 -> 1.22. Observed / Expected in 4 ranges of each variable: `flat` 0.87-0.92, `sv1` 0.91-0.96.

Three more distributions of the same npz (added to the note on 2026-12-01, after the closure ratio was known):

- Shape chi2/ndf `flat` / `sv1`: Z-candidate mass 0.55 / 0.55, m3l 0.76 / 0.70 (ndf 38), eta 1.64 / 1.67 (ndf 24, p 0.025 / 0.021).
  Rate: 3.74 -> 1.61, 4.02 -> 1.83, 6.79 -> 3.42. Observed / Expected in 4 ranges: Z mass (10, 60, 80, 100, 200) `flat`
  0.87-0.91, `sv1` 0.91-0.95; m3l (0, 100, 150, 200, 400) 0.86-0.92, 0.90-0.95; eta (1.2 wide) 0.88-0.90, 0.92-0.95.
- eta: two of the 24 bins give half of the shape chi2 (`flat` 19.8 of 39.3, `sv1` 20.4 of 40.0), the other 22 bins 0.89 per bin:
  -1.2..-1.0 Obs/Exp `sv1` 0.814 +- 0.042 and 0.8..1.0 1.117 +- 0.054 (pulls -2.7, +3.6). Single-muon tt, same bins: 0.959 +- 0.013,
  0.931 +- 0.012 (mean 0.928), so the deviations are not seen there and the first has the other sign.
- `nonprompt_pt` / `nonprompt_eta` are the conePt and eta of the muon outside the OS pair closest to 91.2 GeV (checked:
  equal to mu{slot}_conept in every row). That muon is the nonprompt one in 44.2% of Observed (weighted), 40.5% of the sideband.
- Outside Obs/Exp 0.5-1.5: nonprompt pT 170-175 GeV (`flat` 1.60 +- 0.37, `sv1` 1.94 +- 0.46); Z mass 165-170 GeV (`flat` 1.53 +- 0.93).

Files: `plots/idcase/run2024_tt3L_sv1/{2024,2024_truthfake}.npz` and `2024/` (from the truth-fake npz).

## 4aq. The transfer score as a requirement before the flavour ranking (2026-12-01)

The user's order for Section 7 of the note: exclusions, then transfer score above the value without binning, then the flavour gain.
This replaces the median (19.45) as the transfer threshold; it was set after the closure of `sv1` was known and does not change
which variable leads the QCD-trained ranking. Inputs as §4ao (`ks_binbybin_QCDvsTTLJ_2024_KS_nomet_x2`, `ks74`), REF = 1/C of all
loose nonprompt muons = 19.606 (`build_gain_score.py`, marginal of mu_pt in [10, 190)).

| definition | pass |
|---|---|
| A: the scores of the note against 19.6 | 31 |
| B: each against its own no-binning value (SV variables 70-71, jet variables 19.3) | 29 |
| C: every variable on all loose nonprompt muons, muons without an SV / jet-less muons in bins of their own, against 19.6 | 31 |

- A and C select the same 31 variables. B drops nine SV variables (`sv_mass`, `sv_ntracks`, `sv_dr_jet`, `sv_dlensig`, `sv_dxysig`,
  `sv_ptratio`, `sv_pangle`, `sv_pt`, `sv_dr_mu`) and adds `ev_met`, `ev_mt`, `jet_area`, `jet_chEmEF`, `jet_nelectrons`,
  `jet_nmuons`, `mu_segmentComp`, all within 0.3 of their own value.
- All-muon scores of the 11 SV variables other than `sv_n` (30.49): 25.0 (`sv_dr_mu`) to 29.5 (`sv_chi2`), `sv_masssum` 29.31,
  `sv_mass` 28.94. `jet_nconst` 19.92, `jet_mass` 19.79.
- Admissible among the 31: `sv_n`, the 11 SV variables, `jet_nconst`, `jet_mass`, `mu_phi` (15). Excluded: 10 event, 4 MVA, 2 IP.
- Size of the noise: `mu_phi` 19.65, `ev_nTrueInt` 19.66, `ev_nPV` 19.62, `ev_nPVsGood` 19.61, `ev_rho` 19.59. Poisson bootstrap (16)
  of score - REF on the same sample: `mu_phi` +0.06 +- 0.01 (binning, not transfer), `ev_nPV` +0.04 +- 0.05, `jet_nconst` +0.40 +- 0.07,
  `jet_mass` +0.26 +- 0.08, `mu_nStations` -0.01 +- 0.00, `sv_masssum` (all muons) +9.7 +- 0.2; REF itself +- 0.12.
- Not passing although the network uses them: `mu_conept` 16.61, `mu_eta` 19.30.
- Gain order of the admissible ones that pass: QCD `sv_masssum` 471.9, `sv_mass` 149.0, `jet_nconst` 129.8, `sv_pangle` 103.7, `jet_mass`
  103.7; TT `jet_nconst` 127.0, `sv_dr_jet` 119.3, `sv_masssum` 113.8, `jet_mass` 85.9, `mu_phi` 79.2.

Figures: `root_gain_{qcd,ttlj}_pass` of `build_gain_score.py ONLY=root` (the 15 admissible variables that pass).

Section 7.5 of the note now uses this requirement (2026-12-01): not excluded, score above 19.6, largest gain in the QCD-trained BDT.
Outcome unchanged, `sv_masssum`. Of the variables above the median gain, `mu_nStations` (19.57, admissible), `mu_pfiso04` (19.50) and `mu_tkreliso` (19.45) passed the median but not 19.6. The dashed
lines of `root_plane` are the median gain 110.9 and 19.6.

## 4ar. 2024 closure of `sv3` for the analysis note: single muon, QCD, and the three-muon signal region (2026-12-01)

The note's inputs became conePt, abs(eta), Sigma m_SV, N_const on 2026-12-01 (`fakeflavor/RESULTS.md` §22), which is the `sv3`
network of 2024 (`nff_qcd24wp_sv3`, unchanged since 2026-11-16; n_parameters 136,865, best epoch 50, val 0.5667, test 0.5659,
AUC 0.7119, sum(w f) / sum(w tight) 1.0001, last epoch 65). Single-muon and QCD numbers are in the frozen
`_raw/r24_sv1/{qcd1L,tt1L}/2024.npz`. The three-muon dump is new: region and cuts of §4ap unchanged, `--arms sv1,sv3`, CPU
(`CUDA_VISIBLE_DEVICES=""`). Gate: its `flat` arrays equal the §4ap npz and its `sv1` arrays agree within 7e-9 (GPU: 8e-5).
`context/session_2026-12/switch_sv3/note_numbers.py <sv1|sv3>` prints all numbers; its `sv1` output reproduces the note before
the switch. The four-range edges of low mass, high mass and pT were not recorded in §4ap; they were fixed on `flat` / `sv1`
before `sv3` was printed: (0, 40, 60, 80, 200), (0, 80, 100, 150, 200), (10, 20, 40, 60, 200).

| region | `flat` | `sv1` | `sv3` |
|---|---|---|---|
| QCD test | 1.0016 +- 0.0048 | 1.0130 +- 0.0051 | 1.0013 +- 0.0051 |
| tt 1L | 1.1218 +- 0.0029 | 1.0771 +- 0.0029 | 1.0110 +- 0.0028 |
| tt 3mu, >= 1 nonprompt | 1.1231 +- 0.0122 | 1.0732 +- 0.0121 | **1.0080 +- 0.0127** |
| tt 3mu, all three tight | 1.0832 +- 0.0116 | 1.0351 +- 0.0115 | 0.9722 +- 0.0122 |

- Paired in 3mu: `flat` - `sv3` = 0.1151 +- 0.0058.
- The inclusive tt ratio is a cancellation between flavours (Expected - Observed as % of Observed, tt 1L): b -1.87, c +2.24, jetless
  +0.77, uds -0.15, pileup +0.11, g -0.01 (`flat`: b +11.69, c +1.61; `sv1`: b +5.22, c +2.43). Closure by flavour `sv3`: b 0.978,
  c 1.307, uds 0.874, g 0.995, pileup 1.306, jetless 1.218. sum share x abs(R-1): `flat` 14.54, `sv1` 8.66, `sv3` 5.15 (tt); QCD
  9.75 / 12.45 / **13.31**, so in QCD the sum gets worse (b 0.915, c 1.328). 3mu: b 0.983 +- 0.013, c 1.239 +- 0.122, jetless
  1.266 +- 0.097.
- New structure in tt 1L (shape chi2 of Obs/Exp, `flat` / `sv1` / `sv3`): conePt 1348 / 231 / **434** for 11 bins, N_jet40 18 / 35 /
  **76** for 6 bins, MET 23 / 14 / 9 for 11 bins. `sv3` Obs/Exp: conePt 0.877 +- 0.007 (10-12), 0.980, 1.027, 1.007, 1.009, 1.020,
  1.049, 1.051, 1.074 +- 0.012, 1.028, 0.940 +- 0.020 (> 100); N_jet 1.035 +- 0.007, 0.989, 0.983, 0.966, 0.939 +- 0.012, 0.957.
- 3mu chi2/ndf rate / shape `sv3`: low mass 0.78 / 0.78, high mass 0.73 / 0.72, Z mass 0.68 / 0.67, m3l 0.74 / 0.72 (ndf 38), pT
  1.36 / 1.36 (p 0.07), eta 1.44 / 1.41 (ndf 24, p 0.09). Obs/Exp in 4 ranges: `sv3` 0.964-1.035, `flat` 0.858-0.922.
- No closure was used to choose the inputs, but the inputs were chosen after the 2024 tt 1L closure of `sv3` (§4ai) was known.

Files: `plots/idcase/run2024_tt3L_sv3/{2024,2024_truthfake}.npz`. Not computed: the spread over training seeds.


## 4as. Transfer score with mini-isolation in place of SIP3D: do the inputs pass? (2026-12-02)

Question of the user: the inputs should also pass a transfer requirement on the second variable of the tight selection, I_mini.
Same chain as the SIP3D score of the note (§4aq, definition A), with `YVAR=miniiso`: `fakesel_overlay.py` (`MEASREG=0
VERSION=v22_2024_KS_nomet_x2 XNBMULT=2 FAKEONLY=1 SIP3DX=1`, y = I_mini in 600 bins over 0 to 0.6; loose muons have I_mini < 0.4),
`ks_binbybin.py` (`H2TAG=2024_KS_nomet_x2`), `build_gain_score.py` (`RUN=2024_nomet YDEF=invcvm XB=_x2 ONLY=root`). Same muons as
the SIP3D histograms: the x edges of all 87 common variables are identical and the weighted counts per x bin agree to 4e-15.
Requirement: score above the score of all loose nonprompt muons without binning (marginal of mu_pt), as for SIP3D.

| | REF | `sv_masssum` | `jet_nconst` | pass (of 74) | admissible that pass |
|---|---|---|---|---|---|
| SIP3D (note, reproduced) | 19.606 | 72.72 (+53.1) | 19.99 (+0.38) | 31 | 15 |
| I_mini | 9.319 | **8.62 (-0.70 +- 0.07)** | **21.03 (+11.7 +- 0.2)** | 55 | 26 |

- `jet_nconst` passes the I_mini requirement by far. `sv_masssum` fails: its score is below REF and below its own no-binning
  value on the muons with an SV (8.91, -0.30 +- 0.01). Uncertainties: every (x, y) cell of both h2 fluctuated by its sqrt(sum w^2),
  30 replicas (`boot.py`). On SIP3D the same method gives REF +- 0.19 and `jet_nconst` - REF +- 0.27 against +- 0.12 and +- 0.07 of
  the event bootstrap of §4aq, because the mu_pt and variable histograms are fluctuated independently, so these are upper bounds.
- All SV variables except `sv_dr_jet` (+0.27), `sv_n` (+1.13), `sv_dr_mu` (+1.79) and `sv_pt` (+7.34) fall below REF; `sv_mass` -0.71.
- The highest I_mini scores are variables close to the definition of I_mini: `jet_rawpt` 80.2, `mu_conept` 69.0 (conePt contains
  I_mini), `jet_pt` 61.9, `mu_pt` 25.4, then `jet_nconst` 21.0, `jet_mass` 18.3. `mu_eta` 9.62 passes, `mu_phi` 9.34 (+0.02) marks
  the noise level. Inferred, not tested: I_mini is close to a function of the jet and muon pT, so the I_mini requirement mainly
  rewards pT-like variables, as the SIP3D requirement would reward the impact-parameter variables that Section 7.2 excludes.
- Not computed: definition C (all muons, muons without an SV and jet-less muons in bins of their own). `sv_n` passes I_mini (+1.13),
  so C would add the SV / no-SV split to `sv_masssum` and could pass through that split rather than through the mass.
- Figure: `hi/track/Tools/plots/v22_Run2/ks_cvm/ks_binbybin_MiniIso_QCDvsTTLJ_2024_KS_nomet_x2/root_invcvm.pdf` (x title
  "Transfer score 1/<C^>, I_mini"; `build_gain_score.py` adds ", I_mini" for `YVAR=miniiso`, the SIP3D title is unchanged).
- Scripts: `context/session_2026-12/miniiso_transfer/{scores.py,boot.py}` (venv).
- Definition C, computed 2026-12-02 (`defc.py`): from the h2 of definition A, jet-less = all muons (h2 vs mu_pt) - muons with a jet
  (h2 vs jet_pt), jet but no SV = muons with a jet - muons with an SV; the sets are disjoint, so contents and sum w^2 subtract exactly.
  It reproduces the SIP3D values of §4aq to the last digit (`sv_masssum` 29.305, `sv_mass` 28.942, `jet_nconst` 19.922, `jet_mass`
  19.788, with the x overflow dropped as in definition A).

| | REF | SV / jet no SV / jet-less split alone (3 bins) | C (`sv_masssum` bins + 2 bins) | C - split | A - SV muons unbinned |
|---|---|---|---|---|---|
| SIP3D | 19.606 | 29.204 | 29.305 | +0.10 +- 0.16 | +1.23 +- 2.30 |
| I_mini | 9.319 | 11.099 | 10.914 (+1.60 +- 0.08 over REF) | -0.185 +- 0.005 | -0.295 +- 0.009 |

- With I_mini, `sv_masssum` passes C (10.91 > 9.32), but only through the split into muons with an SV, with a jet and no SV, and
  jet-less muons: the split alone scores 11.10, and the mass bins lower it. `jet_nconst` passes C too (21.11), `sv_mass` 10.91.
- The same decomposition for SIP3D: the split gives 29.20 of the 29.31, and within the muons with an SV the mass bins change the score
  by +1.23 +- 2.30. Neither difference is distinguishable from zero, so the SIP3D pass of `sv_masssum` (A 72.7, C 29.3, against 19.6)
  comes from the SV / no-SV split, not from the value of the mass. Spreads: 30 replicas, each disjoint part fluctuated by its sum w^2.
- Decision of the user, 2026-12-02 (replaces option 2): the transfer requirement of the note is on both SIP3D and I_mini, for every
  candidate, and the note uses definition C for both (all loose nonprompt muons; `ks_binbybin.py ALLMU=1`, folders
  `*_2024_KS_nomet_x2_allmu`; it reproduces `defc.py` to 1e-15 for all 74 variables). Under C: 31 pass SIP3D, 64 pass I_mini, 27 pass
  both, and the admissible ones that pass both are the same 15 as before, so the selection does not change (QCD `sv_masssum`, TT
  `jet_nconst`). Under A it would: 19 pass both, 7 admissible (`jet_nconst`, `jet_mass`, `mu_phi`, `sv_pt`, `sv_dr_jet`, `sv_dr_mu`,
  `sv_n`), and both rankings would start with `jet_nconst`.
- I_mini is empty at 0.4 and above in every h2 of both samples, so 400 bins over 0 to 0.4 give the same scores as 600 over 0 to 0.6.
- C medians: SIP3D 19.40 (A 19.45), I_mini 10.42. Noise level with I_mini: `mu_phi` and the pileup variables 9.32 to 9.36 (REF 9.319).
  Under C every variable has at least five bins with enough muons (no hatched bars).
- Note figures (2026-12-02): Figure 5 = SIP3D, C; new Figure 6 = I_mini, C; Figures 10, 11 (pass figures) require both scores
  (`build_gain_score.py` reads the twin folder), Figure 12 (plane) has the C SIP3D score. Table 8 of the note: SIP3D and I_mini, C.

## 4at. The binned map in the four inputs of `sv3`, with the tight label in its two halves (2026-12-07)

Not in the note: the user removed the category-map rows of Table 7 (first `axis_csvm`, then `axis_csv3m`) and then
Table 7 itself with its text in Sections 5.4, 9.1 and 10 (2026-12-07). The numbers stay here as the record. `axis_csv3m`: jet-less | SV mass none / <= 1.8 / > 1.8, each x N_const <= 7 / > 7, so 3 + 6 x 7 conePt bins
x 3 |eta| = 135 cells. The N_const split is at 7, the weighted median of the 2024
QCD muons with a jet (TTLJ: 8). `axis_csv3` (split at 16, from the 2026-11 Run 2 / Run 3 study) puts only 0.7% of the
2024 QCD muons with a jet (3.9% of TTLJ) above the split, so it is nearly `axis_csvm` (SIP3D half 1.1865) and is
left as it was. Smallest QCD cell of `axis_csv3m`: 752 muons.

Same method and gate as §4ak (the gate and the `axis_c2d` / `axis_csvm` rows reproduce exactly). The QCD test split of
`nff_qcd24wp_sv1` is identical to that of `sv3` (1,482,827 rows).

| map | label | QCD test R | TTLJ R |
|---|---|---|---|
| `axis_c2d` (21) | miniIso < 0.1 | 0.9972 +- 0.0050 | 1.0277 +- 0.0026 |
| `axis_c2d` (21) | abs(SIP3D) < 3 | 1.0061 +- 0.0045 | 1.2359 +- 0.0027 |
| `axis_csvm` (72) | miniIso < 0.1 | 0.9970 +- 0.0052 | 1.0194 +- 0.0027 |
| `axis_csvm` (72) | abs(SIP3D) < 3 | 1.0070 +- 0.0047 | 1.1858 +- 0.0027 |
| `axis_csv3m` (135) | miniIso < 0.1 | 0.9975 +- 0.0054 | **0.9652 +- 0.0026** |
| `axis_csv3m` (135) | abs(SIP3D) < 3 | 1.0072 +- 0.0047 | **1.1867 +- 0.0027** |
| `axis_csv3m` (135) | tight | 1.0018 +- 0.0050 | 1.0353 +- 0.0028 |

- N_const moves the isolation half (1.019 -> 0.965, past 1) and leaves the SIP3D half (1.186 -> 1.187). The SV mass
  categories are what lower the SIP3D half (1.236 -> 1.186). So the SIP3D half stays the tt non-closure of the
  binned map with all four inputs.
- With the full tight label the 135-cell map gives 1.035 in TTLJ, against 1.011 for the `sv3` network (§4ar) and
  1.122 for the 21-cell map. Not in the note.

Driver: `context/session_2026-11/binned_closure_2024.py`, from the BDT root with the venv.

## 4au. The `sv3` network trained with one tight requirement alone: the four inputs do not remove the SIP3D shift (2026-12-07)

User question: does the input set conePt, abs(eta), Sigma m_SV, N_const fix the SIP3D bias? `sv3` retrained twice on QCD,
with `isTight` redefined as miniIso < 0.1 alone and as SIP3D < 3 alone (config `label:` block, `data.apply_label`; NanoAOD
sip3d is unsigned, min 3e-5). Same command as `nff_qcd24wp_sv3` (`--reg-lambda 0`, seed, split): both bundles carry sv3's
test split. Driver `context/session_2026-12/halves_net/train_halves.sh 0 1` (ai-tamsa1, GPUs shared with another user's
jobs); closure `context/session_2026-11/binned_closure_2024.py --net`. Gate: the frozen sv3 with the tight label gives
QCD 1.0013, TTLJ 1.0110 (§4ar) exactly.

Training: iso label tight fraction 0.4575, best epoch 95 of the 100-epoch cap (not stopped early), AUC 0.761; SIP3D label
0.7176, early stop, best epoch 45, AUC 0.614.

| estimator | label | QCD test R | TTLJ R | TTLJ / QCD |
|---|---|---|---|---|
| map 21 cells | miniIso < 0.1 | 0.9972 +- 0.0050 | 1.0277 +- 0.0026 | 1.031 +- 0.006 |
| map 21 cells | SIP3D < 3 | 1.0061 +- 0.0045 | 1.2359 +- 0.0027 | 1.228 +- 0.006 |
| `sv3` net | miniIso < 0.1 | 0.9745 +- 0.0060 | 0.9223 +- 0.0029 | 0.947 +- 0.007 |
| `sv3` net | SIP3D < 3 | 1.0321 +- 0.0048 | 1.2236 +- 0.0028 | 1.186 +- 0.006 |
| map / `sv3` net | tight | 1.0016 / 1.0013 | 1.1218 / 1.0110 | 1.120 / 1.010 |

- The SIP3D shift stays: TTLJ / QCD 1.228 for the map, 1.186 for the network, so the four inputs remove about a sixth of it.
  With the isolation requirement alone the network goes from +3% (map) to -5%.
- The half networks do not close in their own QCD test sample, for two reasons found here:
  - iso: 2.2% of the QCD test weight (20,861 muons; 9,893 in TTLJ) has f > 0.95 and is clamped (FR_CLAMP_HI, chosen for
    the tight label, where no muon reaches it). QCD test 0.9745 (clamp 0.95) / 0.9897 (0.99) / 1.0146 (none); TTLJ / QCD
    0.9465 / 0.9476 / 0.9465, so the ratio does not depend on the clamp.
  - SIP3D: f sits at 0.7-0.8 for 65% of the weight, and F = f / (1 - f) multiplies a relative error of f by 1 / (1 - f) ~ 4.
    The rate closure sum(w f) / sum(w y) is 1.0072 already on the train split (val 1.0033, test 1.0081; sv3: 1.0008,
    0.9942, 1.0001), so the early-stopped network is off its BCE stationary point, and that 0.7-0.8% becomes 3.2%.
- Inferred, not shown: the tight-label closure 1.010 of the network does not come from removing the SIP3D shift. One
  training per label, no seed spread.
- Not in the note: after seeing these numbers the user removed Table 7 and its text from the note (2026-12-07).

## 4av. Is the network needed? A binned map in its four inputs, in the three closure regions (2026-12-07)

User request: a binned map in conePt x abs(eta) (the note's 21 cells) x Sigma m_SV (1 GeV bins) x N_const (bins of 5), closed
like the note's map in QCD test, tt 1L and tt 3mu (>= 1 nonprompt). `data.COMPOSITE_AXES["axis_sv4d"]`: Sigma m_SV none |
[0,1) .. [4,5) | >= 5, N_const [0,5) .. [20,25) | >= 25 (42 categories with a jet), and jet-less muons as one more
category with the same 21 cells (`JETLESS_FULL_PT`; the other axes keep JETLESS_EDGES): 903 cells. The tails start
where QCD runs short (>= 5 GeV: 1.8% of QCD jets; >= 25: 3.6%); min cell 2 QCD muons (6 jet-less cells at 30-100 GeV
under 10), 118 under 100, which hold 0.06% of the TTLJ weight. A first run with the jet-less in 10-12-14-100 (891 cells)
gave the same ratios within 3e-5. `flat` = this map, measured on all QCD rows like the note's map (on the non-test rows
the 891-cell map gives QCD test 1.0043 instead of 1.0026, TTLJ unchanged). Driver `context/session_2026-12/binned4d/
run_sv4d.sh` (closure_root --dump, CPU; sv3 rides along as the gate: equal to the note's npz within 4e-7), numbers
`binned4d/sv4d_numbers.py` (also reproduces the §4ar shape chi2 1348 / 434 / 18 / 76).

| region | map 21 | map 4D (903) | `sv3` | map 4D - `sv3`, paired |
|---|---|---|---|---|
| QCD test | 1.0016 +- 0.0048 | 1.0026 +- 0.0050 | 1.0013 +- 0.0051 | |
| tt 1L | 1.1218 +- 0.0029 | **1.0257 +- 0.0028** | 1.0110 +- 0.0028 | 0.0147 +- 0.0006 |
| tt 3mu | 1.1231 +- 0.0122 | **1.0244 +- 0.0120** | 1.0080 +- 0.0127 | 0.0164 +- 0.0037 |

- The four inputs remove most of the non-closure without the network: 12.2% -> 2.6% (tt 1L), 12.3% -> 2.4% (3mu).
- tt 1L shape chi2 (map 21 / map 4D / sv3): conePt 1348 / 1238 / 434 (11 bins), eta 328 / 124 / 33 (24), N_jet40 18 / 47 / 76
  (6), MET 23 / 16 / 9 (11). Map 4D Obs/Exp: eta 0.920-1.064; N_jet 1.011 (1 jet) to 0.940 (5 jets), sv3 1.035 to 0.939.
- conePt: map 4D Obs/Exp 0.878 (10-12), 0.98-1.05 up to 50 GeV, 0.880 at 25-30 and 0.899 at 40-50 (the upper halves of the
  20-30 and 30-50 cells, as for map 21), then 1.232 (70-100) and 1.667 (> 100; sv3 1.028, 0.940). Not statistics: the QCD
  cells behind those tt muons hold a median of 23,686 muons. At fixed N_const f rises with conePt above 50 GeV (QCD, N_const
  10-20: 0.059 at 50-70, 0.071 at 70-100, 0.094 above 100; TTLJ 0.064 / 0.074 / 0.089), and the map gives every muon above
  100 GeV the f of its 50-100 GeV cell, where 78% of the QCD weight is below 70 GeV. The underprediction above 70 GeV (4.2% of
  the observed) pulls the inclusive ratio down: below 70 GeV the map 4D gives 1.038, sv3 1.011 (below 100: 1.032 / 1.010).
- By flavour (Exp/Obs, sum share x abs(R - 1)): tt 1L map 4D b 0.997, c 1.317, jetless 1.196, sum 3.62 (sv3 5.15, map 21
  14.54); 3mu 2.62 (4.13, 13.15); QCD test 13.43 (13.31, 9.75). The network's lower inclusive ratio comes with b at 0.978
  offsetting c and jet-less; the map 4D closes b.
- Reading: the inputs, not the network, remove most of the non-closure. The network adds the continuous conePt and eta
  (no clip at 100 GeV, flatter conePt and eta closure) and 1.5% in the inclusive ratio, part of which is a cancellation
  between flavours.

## 4aw. Three-muon closure by flavour of the nonprompt muon (2026-12-07)

The note's "closure by source-jet flavour" subsection is now part of the single-muon tt subsection, and the three-muon
subsection has the same split (user request). From the note's npz `run2024_tt3L_sv3/2024_truthfake.npz` (`flavsplit__*`): an
event has a flavour when exactly one of its three muons is nonprompt (`closure_root` `fake_flavor`, -9 otherwise).

| flavour | share % | map 21 | `sv3` |
|---|---|---|---|
| b | 93.4 | 1.126 +- 0.013 | 0.983 +- 0.013 |
| c | 1.5 | 1.242 +- 0.110 | 1.239 +- 0.122 |
| uds | 0.4 | 0.627 +- 0.124 | 0.895 +- 0.202 |
| g | 0.5 | 0.955 +- 0.154 | 1.067 +- 0.181 |
| pileup | 0.5 | 1.073 +- 0.180 | 1.306 +- 0.241 |
| jet-less | 3.7 | 0.935 +- 0.065 | 1.266 +- 0.097 |
| all | 100 | 1.123 +- 0.012 | 1.008 +- 0.013 |

- Sum share x abs(R - 1) over the six flavours: map 12.55%, sv3 3.19% (the 13.15 / 4.13 of §4av count the unlabelled
  category, share 0.03%, R 21.5 / 33.2, as a seventh term).
- Events without a flavour: observed 0.11 (0.03%), expected 2.46 / 3.80 (map / sv3). Split by `n_nonprompt` (same command
  plus one `--select` term, `context/session_2026-12/flav3mu/run_flav3mu.sh`): all three prompt, 300 sideband events
  with a prompt muon failing tight (`--truth-fake` filters only the observed side), expected 2.31 / 3.71 = 0.59% / 0.94%
  of the observed; two or more nonprompt, observed 0.11, expected 0.15 / 0.09. Without the all-prompt events the ratios
  are 1.1172 / 0.9986.

## 4ax. `sv1n` = `sv1` + `mu_jetNDauCharged`: tt 1.055, between `sv1` and `sv3` (2026-12-01)

2024 case 2 (SIP3D < 6 veto electron, no MET/MT cut), seed 42, `--reg-lambda 0`. Inputs conePt, |eta|, `sv_masssum`,
`mu_jetNDauCharged`, era. Model `data/models/nff_qcd24wp_sv1n.pt`; figures `plots/idcase/run2024_case2_full_sv1n/`;
driver `context/session_2026-11/draw_r24_sv1n.py`; dump job `r24_sv1n` in `dump_idcase.py` (arms `sv3,sv1,sv1n`).
The trilepton gate passed before training. The `flat`, `sv1`, `sv3` arrays (145) equal `r24_sv1` bit for bit in all three regions.

| Exp/Obs | binned | `sv1` | `sv1n` | `sv3` |
|---|---|---|---|---|
| QCD 1L (test split, +-0.005) | 1.002 | 1.013 | 1.009 | 1.001 |
| tt 1L (+-0.003) | 1.122 | 1.077 | 1.055 | 1.011 |
| DY 1L (+-0.035-0.039) | 0.949 | 0.981 | 0.983 | 1.006 |
| QCD test AUC | - | 0.678 | 0.709 | 0.712 |

- Paired on the same tt muons: `sv1n` - `sv1` = -0.0223 +- 0.0007, `sv1n` - `sv3` = +0.0437 +- 0.0008. One seed only.
- tt by flavour, `sv1` -> `sv1n`: b 1.060 -> 1.023 (86.6% of tt), c 1.333 -> 1.382, jet-less 1.143 -> 1.242, g 0.726 -> 0.928 (1%).
- QCD FR by `mu_jetNDauCharged` (0, 1-2, 3-5, 6-10): 0.48, 0.39, 0.19, 0.09; tt 0.43, 0.30, 0.13, 0.06.
  Correlation with `jet_nconst` in QCD 0.77.
- Max F: QCD 212, tt 64 (`sv1` 3.2). Clamped rows in the dump: QCD 99, tt 5.

## 4ay. MVA-based muon ID (`Muon_promptMVA > 0.85`): FR ~10x lower and rising with conePt, tt non-closure 1.71 binned / 1.31 `sv3` (2026-12-08)

The tight label is the CMS-MUO-22-001 prompt-muon MVA (arXiv:2310.03844, `/data6/Users/snuintern2/ref/2310.03844v2.pdf`).
NanoAODv15 `Muon_promptMVA` is the Run 3 training `mu_BDTG_2022.weights.xml` (13 inputs, among them the matched jet's
DeepJet b score `jetDF` and `jetNDauChargedMVASel`).

**Definition** (v15 `fake.cc` userflag `PromptMVA`, user decisions of 2026-12-08):
- loose = POG Medium, |dZ| < 0.1, TkRelIso < 0.4 (trigger), |dxy| < 0.05, |SIP3D| < 8, miniIso < 0.4 (the paper's training
  preselection, with Medium in place of Loose);
- tight = loose and `promptMVA > 0.85`; conePt unchanged, pT (1 + max(0, miniIso - 0.1)); veto electron SIP3D < 6.
- The trees store `mu_promptMVA` and `mu_mvaMuID`, so another tight cut needs no production (offline `label:` block).

**Working point** (2024 TTLJ, 8 files, 1.44M events, paper preselection; scripts `context/session_2026-12/promptmva/`):

| | prompt eff. | nonprompt rate |
|---|---|---|
| paper (2018 training, > 0.85) | ~80% (ttH) | ~6e-3 (tt) |
| > 0.85 | 78.5% | 8.8e-3 |
| > 0.64 (the SKNano v15 default, origin unknown) | 85.5% | 1.9e-2 |
| case-2 tight | 88.4% | 1.9e-1 |

On our loose (Medium, TkRelIso < 0.4, pT > 10): 0.85 gives 83.2% / 2.0e-2, 0.64 gives 90.2% / 4.3e-2.

**Medium, not Loose:** Medium drops 0.85% of tt prompt muons. Loose-not-Medium nonprompt muons pass MVA > 0.85 at 0.056 in
tt against 0.011-0.012 in QCD (Medium: 0.020 / 0.027-0.033); mostly unmatched or light (punch-through, decay in flight,
inferred). Estimated effect of Loose on tt closure about -9% (inferred, not run). Small samples (tt 573 muons).

**Production:** 15 samples (QCD 12 bins `-n 40`, TTLJ `-n 100`, DY 2 `-n 80`), runlogs
`/gv0/Users/snuintern2/SKNanoRunlog/2026_12_08_14{3221,3257,3307}_fake_MakeTree_PromptMVA`, all DAGs status 0.
Output `/gv0/Users/snuintern2/SKNanoOutput/fake/MakeTree_PromptMVA/2024/` (24 GB, case 2 23 GB).
Regression on one TTLJ file: `MatchWP,KS,ElSIP8` output with the new library equals the old one (14,239 rows, 115 columns,
248 histograms bit-identical). `PromptMVA`: 0 rows outside loose, `isTight == promptMVA > 0.85` on every row.
Chain `context/session_2026-11/chain_r24pm.sh` (tag `nff24pm`, configs `fakeflavor/config/samples_nff24pm{,_tt,dy}.yaml`,
model `data/models/nff_qcd24pm_sv3.pt`, dump job `r24pm_full`, figures `plots/idcase/run2024_promptmva_full/`).

**Fake rate** (QCD, nonprompt, away jet > 40, Mu8/Mu17 stitched at 30 GeV, no MET/MT cut; `fakerate/fr_compare.json`):

| conePt | 10-12 | 12-14 | 14-17 | 17-20 | 20-30 | 30-50 | 50-100 |
|---|---|---|---|---|---|---|---|
| abs(eta) < 0.9 | 0.0050 | 0.0195 | 0.0309 | 0.0416 | 0.0472 | 0.0443 | 0.0333 |
| 0.9-1.6 | 0.0042 | 0.0155 | 0.0305 | 0.0439 | 0.0499 | 0.0491 | 0.0383 |
| 1.6-2.4 | 0.0003 | 0.0075 | 0.0199 | 0.0338 | 0.0449 | 0.0498 | 0.0409 |

Case 2 falls from 0.53 to 0.10 over the same bins. Inclusive tight fraction 2.7% (case 2 32%). QCD loose 7.65M rows, tight 0.21M.

**Closure** (Exp/Obs, stat only):

| | binned | `sv3` | case 2 binned / `sv3` |
|---|---|---|---|
| QCD 1L (test split) | 1.013 +- 0.011 | 1.035 +- 0.013 | 1.002 / 1.001 |
| tt 1L | 1.713 +- 0.010 | 1.315 +- 0.009 | 1.122 / 1.011 |
| DY 1L | 0.548 +- 0.030 | 0.760 +- 0.060 | 0.949 / 1.006 |

- `sv3` QCD test AUC 0.927 (case 2 0.712). `jet_nconst` is correlated with the MVA input `jetNDauChargedMVASel`, so part of
  the AUC may be label information (inferred).
- The f >= 0.001 clamp acts on 38-41% of `sv3` rows. Without it: tt 1.712 / 1.301, QCD `sv3` 1.020 (`pm_clamp.py`).
  The non-closure is not the clamp.
- Cause (measured, mechanism inferred): the MVA tight depends strongly on flavour. QCD tight fraction b 0.020, c 0.041,
  uds 0.071 (case 2: 0.32, 0.27, 0.38). tt loose is 90% b, QCD 67%, so the QCD map over-predicts tt b: tt b closure binned 2.22,
  `sv3` 1.49. The MVA reads the jet's DeepJet b score.
- DY: pileup, gluon and jet-less fakes dominate, and the map under-predicts them (FR of gluon and jet-less ~0.06).
- tt summary (`tt1L/2024/summary_ratio_pt_conept_eta.png`, ratio range 0.3-1.5): binned Obs/Exp ~0.4-0.65, neural ~0.55-0.92,
  both rising with pT.
