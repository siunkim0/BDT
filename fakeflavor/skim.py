"""Phase 1: turn the SKNanoAnalyzer lepton ntuples into training parquet.

Reads /gv0/.../SKNanoOutput/{fake,elecfake}/MakeTree/{era}_{tag}/*.root, applies
the measurement-region selection and the trigger stitch, and writes one parquet
per (sample, era) plus a combined file.

Run from the BDT project root:

    python -m fakeflavor.skim --config fakeflavor/config/samples.yaml
    python -m fakeflavor.skim --config fakeflavor/config/samples_enff.yaml \
        --out fakeflavor/data/ntuples_enff --keep-all-flavors

A data measurement is the same script again — see samples_nffdata.yaml: a
`data:` sample plus `mc:` samples marked `prompt: true`, whose rows are kept
where isPrompt is TRUE and carry weight -scale*w_MC. `scale` is the Z-peak
data/MC ratio per trigger path, which is how the prescale enters.

Both lepton flavours go through this one script. What differs is entirely in the
config: the tree name (`mu` from fake.cc, `el` from elecfake.cc) and the trigger
stitch (two paths at 30 GeV for muons, three at 20 and 35 for electrons). See
DEFAULT_STITCH below.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import uproot

from .features import CLASSES, FEATURE_SETS
from src.utils import get_logger, load_yaml

log = get_logger("fakeflavor.skim")

TREE = "mu"

# Muon default, used when the config carries no `stitch:` block so that
# samples.yaml and samples_nff.yaml keep working byte-identically.
#
# Mu8 covers ptcorr [10, 30), Mu17 covers [30, inf). Same stitch point as
# Tools/fakerate_2d.py — each lepton is therefore assigned to exactly one path
# and appears exactly once in the output. `upto` is the path's upper ptcorr
# edge; the last path omits it and runs to infinity.
DEFAULT_STITCH = {
    "pt_col": "mu_conept",
    "paths": [
        {"name": "Mu8", "pass": "pass_mu8", "weight": "w_mu8", "upto": 30.0},
        {"name": "Mu17", "pass": "pass_mu17", "weight": "w_mu17"},
    ],
}

# The muon stitch point, kept as a name because `fakeflavor.closure` imports it
# to check that the `path` column agrees with conePt. Derived from
# DEFAULT_STITCH rather than written twice, so the two cannot drift apart.
STITCH_PTCORR = DEFAULT_STITCH["paths"][0]["upto"]

# fake::fillTreeRow writes these when the muon has no matched jet.
FLOAT_SENTINEL = -999.0
INT_SENTINEL = -99


# Rows per read. Every cut below is row-wise, so chunking is exactly equivalent
# to reading the file whole — it only bounds the peak memory. Needed since the
# `nff` tag: with the MET/MT cut moved offline, TTLJ_powheg is 310M rows over
# the four eras (134M in 2018 alone), and one `arrays()` call on that is ~56 GB
# before awkward makes a single copy. At 2M rows the peak is ~1 GB per chunk,
# and what survives the cuts is a small fraction of it.
CHUNK_ROWS = 2_000_000


def read_tree(path: Path, tree: str = TREE):
    """Yield (chunk, n_total) over the tree, or (None, 0) if it has no tree."""
    with uproot.open(path) as f:
        if tree not in f:
            log.warning("%s has no tree '%s' — skipping", path, tree)
            yield None, 0
            return
        t = f[tree]
        n = t.num_entries
        for chunk in t.iterate(step_size=CHUNK_ROWS):
            yield chunk, n


def stitch(arr: ak.Array, spec: dict = None) -> ak.Array:
    """Assign each lepton to exactly one trigger path and build `weight`.

    The paths partition the ptcorr axis: each covers [previous `upto`, its own
    `upto`), the last running to infinity. A lepton that fails the path its
    ptcorr assigns it to is DROPPED — it is not moved to another path, because
    that path's efficiency does not cover this ptcorr range and its trigger lumi
    would then be the wrong normalization.

    Muons: Mu8 | Mu17 at 30. Electrons: Ele8 | Ele12 | Ele23 at 20 and 35 —
    the same edges elecfake.cc stitches its histograms on.
    """
    spec = spec or DEFAULT_STITCH
    paths = spec["paths"]
    cp = ak.to_numpy(arr[spec["pt_col"]])

    keep = np.zeros(len(cp), dtype=bool)
    weight = np.zeros(len(cp), dtype=np.float64)
    path = np.full(len(cp), -1, dtype=np.int32)

    lo = -np.inf
    for i, p in enumerate(paths):
        hi = float(p.get("upto", np.inf))
        # Half-open [lo, hi) so the edges belong to exactly one path, matching
        # the histogram binning on both sides.
        own = (cp >= lo) & (cp < hi)
        keep |= own & ak.to_numpy(arr[p["pass"]]).astype(bool)
        weight = np.where(own, ak.to_numpy(arr[p["weight"]]), weight)
        path = np.where(own, i, path)
        lo = hi
    if (path < 0).any():
        # Only reachable if the first path has a lower edge, which it must not.
        raise ValueError("stitch: %d rows fall outside every trigger path"
                         % int((path < 0).sum()))

    arr = arr[keep]
    arr["weight"] = weight[keep]
    arr["path"] = path[keep]
    return arr


def derive(arr: ak.Array) -> ak.Array:
    """Add derived columns and convert jet sentinels to NaN.

    xgboost treats NaN as 'missing' and learns a default direction per split,
    which is the right behaviour for muons with no matched jet (~2-3%). Leaving
    -999 in place would instead put them at the far end of every jet axis and
    let the trees carve out a spurious 'flavor' region for them.
    """
    arr["jet_abseta"] = np.abs(ak.to_numpy(arr["jet_eta"]))

    # sv_* gets the same treatment as jet_*: ~75% of rows have no secondary
    # vertex in the jet cone and carry the sentinel, which is genuinely
    # "missing", not "far away on the SV axis". sv_n and sv_masssum are exempt
    # in practice because they are 0, not sentinel, when there is no SV.
    for field in arr.fields:
        if not (field.startswith("jet_") or field.startswith("sv_")):
            continue
        v = ak.to_numpy(arr[field])
        if v.dtype == bool:
            continue
        v = v.astype(np.float32)
        v[(v == FLOAT_SENTINEL) | (v == INT_SENTINEL)] = np.nan
        arr[field] = v
    return arr


def zpeak_scales(root: Path, era: str, tag: str, spec: dict,
                 data_spec: dict, prompt_specs: dict) -> dict[int, float]:
    """Per trigger path, scale = N_data(Z peak) / N_prompt-MC(Z peak).

    fake.cc fills `{path}/ZEnriched/mll` on data and MC alike (fillZEnriched,
    called for every trigger path that fired), so the normalization comes out of
    the very files the tree is read from — no separate job, and no chance of the
    two being measured on different events.

    Why it is needed: the Mu8/Mu17 triggers are prescaled, MC is normalized to
    the full integrated luminosity, and the prescale is NOT folded into
    GetTriggerLumi. The Z peak is prompt-dominated in both, so their ratio is
    the effective prescaled-lumi ratio for that path. This is the same number,
    from the same histogram, as Tools/fakerate_data_pre.py:44-54.

    Returns {path_index: scale}, indexed as `stitch()` numbers its paths.
    """
    era_dir = root / f"{era}_{tag}"

    def integral(files: list[Path], key: str) -> float:
        total = 0.
        for f in files:
            with uproot.open(f) as h:
                if key not in h:
                    log.warning("  %s has no '%s'", f.name, key)
                    continue
                total += float(h[key].values().sum())
        return total

    scales = {}
    for i, path in enumerate(spec["paths"]):
        key = f"{path['name']}/ZEnriched/mll"
        n_data = integral(sorted(era_dir.glob(data_spec["glob"])), key)
        n_mc = 0.
        for ps in prompt_specs.values():
            n_mc += integral(sorted(era_dir.glob(ps["glob"])), key)
        if n_mc <= 0:
            raise ValueError(f"{era} {path['name']}: no prompt MC in the Z peak "
                             f"({key}) — cannot normalize the subtraction")
        scales[i] = n_data / n_mc
        log.info("[%s] %s: N_data(Z) = %.1f, N_MC(Z) = %.1f, scale = %.5g",
                 era, path["name"], n_data, n_mc, scales[i])
    return scales


SELECT_OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater,
              ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}


def apply_select(arr: ak.Array, sel: dict | None) -> ak.Array:
    """Drop rows failing the config `select:` block.

    The nff ntuples deliberately carry no MET/MT cut so that both the Inclusive
    region (where the official MC map is measured) and MeasReg (where the DATA
    map is measured, and where bkg.cc applies it) are offline choices --
    fake.cc:551-553. neuralff/data.py can make that choice at load time, and for
    the MC arm that is the right place for it.

    The data arm cannot afford to wait: its prompt MC is ttbar-dominated, and
    ttbar has real MET and a real W, so MeasReg keeps only 3.3% of TTLJ and 2.5%
    of TTLL against 25.6% of the data. Carrying the other 97% to the merge step
    means 120M rows over ~117 columns, which is a 254 GB concatenate. Cutting
    here drops that to ~4M rows and changes no measured quantity, because every
    row removed is outside the region being measured.

    Same schema as data.py's block, so a config can state the region once and
    both stages read it the same way.
    """
    if not sel:
        return arr
    mask = np.ones(len(arr), dtype=bool)
    for col, op, val in sel["all"]:
        if op not in SELECT_OPS:
            raise ValueError(f"select: unknown operator {op!r}")
        mask &= SELECT_OPS[op](ak.to_numpy(arr[str(col)]).astype(np.float64),
                               float(val))
    return arr[mask]


def skim_file(path: Path, era: str, sample: str, is_data: bool,
              keep_all_flavors: bool = False, tree: str = TREE,
              spec: dict = None, is_prompt_mc: bool = False,
              scales: dict | None = None,
              select: dict | None = None,
              away: str = "ev_hasAway40") -> ak.Array | None:
    """Skim one ROOT file into the flat awkward array the trainers read.

    `is_prompt_mc` inverts the isPrompt cut and flips the weight sign: such a
    sample is not a fake source but the prompt contamination to be REMOVED from
    data, exactly as Tools/fakerate_data_pre.py subtracts
    `{path}/MeasReg/{wp}/prompt/fake_ptcorr_abseta` from the data histogram.
    Doing it per row instead of per bin is what lets a classifier fit the
    subtracted rate: every weighted sum downstream — binned_fr, the closure,
    the matrix forms — is a ratio of signed sums and needs no other change.
    """
    n_raw = n_central = n_stitch = n_final = 0
    kept = []
    for chunk, _ in read_tree(path, tree):
        if chunk is None or len(chunk) == 0:
            continue
        n_raw += len(chunk)

        # Measurement region: an away jet above the config's threshold (`away:`,
        # default the Central 40 GeV). The ntuple is written with the loosest
        # away-jet cut (20 GeV since D24B), so every away-jet variation is an
        # offline cut on the same rows.
        arr = chunk[ak.to_numpy(chunk[away])]
        n_central += len(arr)

        arr = stitch(arr, spec)
        n_stitch += len(arr)

        if is_prompt_mc:
            # The mirror image: keep ONLY the prompt leptons, because they are
            # what contaminates the data measurement. No flavor cut — a prompt
            # muon has no fake source jet to classify, and `flavor` is
            # meaningless for it.
            arr = arr[ak.to_numpy(arr["isPrompt"])]
            if len(arr):
                # scale[path] = N_data(Z) / N_MC(Z), per trigger path: the MC is
                # normalized to the full lumi while the prescale is not in the
                # trigger lumi, so this ratio is the effective prescaled-lumi
                # ratio. Negative because the row is being subtracted.
                sc = np.asarray([scales[int(i)] for i in
                                 ak.to_numpy(arr["path"])], dtype=np.float64)
                arr["weight"] = -sc * ak.to_numpy(arr["weight"])
        elif not is_data:
            # Fakes only: a prompt lepton's 'source jet' is not a fake source.
            arr = arr[~ak.to_numpy(arr["isPrompt"])]
            if not keep_all_flavors:
                # Keep the four trainable classes; drops pileup (4) and
                # unmatched (-1).
                flav = ak.to_numpy(arr["flavor"])
                arr = arr[np.isin(flav, list(CLASSES))]
        arr = apply_select(arr, select)
        if len(arr) == 0:
            continue
        n_final += len(arr)
        # to_packed: a masked record array is an IndexedArray view that keeps
        # the whole 2M-row chunk alive. Unpacked, WtoMuNu_2J (72 chunks, 4%
        # kept) held 156 GB and was OOM-killed.
        kept.append(ak.to_packed(derive(arr)))

    if not n_final:
        log.info("  %-34s raw=%8d  away=%8d  stitch=%8d  final=%8d",
                 path.name, n_raw, n_central, n_stitch, n_final)
        return None

    arr = kept[0] if len(kept) == 1 else ak.concatenate(kept)
    del kept
    # str() is not redundant: an unquoted 2017 in the YAML arrives as an int,
    # which would make this column int64 for some eras and string for others —
    # ak.concatenate then builds a union type that parquet refuses to write.
    arr["era"] = ak.Array([str(era)] * n_final)
    arr["sample"] = ak.Array([str(sample)] * n_final)

    log.info("  %-34s raw=%8d  away=%8d  stitch=%8d  final=%8d",
             path.name, n_raw, n_central, n_stitch, n_final)
    return arr


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="fakeflavor/config/samples.yaml")
    p.add_argument("--out", default="fakeflavor/data/ntuples")
    p.add_argument("--data", action="store_true",
                   help="also skim the data sample. Required when the config "
                        "declares `prompt: true` samples: the fake rate is then "
                        "measured on data with the prompt contamination "
                        "subtracted, and data + prompt MC are written to one "
                        "data_sub.parquet.")
    p.add_argument("--keep-all-flavors", action="store_true",
                   help="do NOT drop pileup (flavor 4) and jet-unmatched "
                        "(flavor -1) fakes. Required for a fake-RATE "
                        "measurement (neuralff): the official map is measured "
                        "over every gen-fake muon, so dropping ~3.3%% of them "
                        "biases the denominator. The flavor classifier wants "
                        "them gone, hence the default.")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    root = Path(cfg["ntuple_root"])
    tree = str(cfg.get("tree", TREE))
    # NOT `spec` — the sample loop below already binds that name to the per-
    # sample {"glob": ...} block, and shadowing it here silently hands
    # skim_file the wrong dict.
    stitch_spec = cfg.get("stitch") or DEFAULT_STITCH
    log.info("Tree '%s', stitch on %s: %s", tree, stitch_spec["pt_col"],
             " | ".join(f"{p['name']}<{p.get('upto', 'inf')}"
                        for p in stitch_spec["paths"]))
    log.info("Away-jet cut: %s", cfg.get("away", "ev_hasAway40"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = dict(cfg["mc"])
    if args.data:
        groups.update(cfg["data"])
    data_names = set(cfg["data"])
    # A `prompt: true` sample in the mc: block is not a fake source but the
    # prompt contamination subtracted from data. It needs the data alongside it,
    # both to normalize against and because the two are written to one parquet.
    prompt_names = {s for s, sp in cfg["mc"].items() if sp.get("prompt")}
    if prompt_names and not args.data:
        raise SystemExit("config declares prompt-subtraction samples "
                         f"({sorted(prompt_names)}) but --data was not given; "
                         "there is nothing to subtract them from")

    # Z-peak normalization, per era and trigger path. Computed once up front so
    # it is logged in one block and cannot vary file to file.
    scales = {}
    if prompt_names:
        if len(data_names) != 1:
            raise SystemExit("prompt subtraction needs exactly one data sample "
                             f"to normalize against; got {sorted(data_names)}")
        data_spec = cfg["data"][next(iter(data_names))]
        prompt_specs = {s: cfg["mc"][s] for s in prompt_names}
        log.info("Z-peak normalization (data / prompt MC), per trigger path:")
        for era in cfg["eras"]:
            scales[era] = zpeak_scales(root, era, cfg["tag"], stitch_spec,
                                       data_spec, prompt_specs)

    all_mc = []
    sub_writer, sub_n, sub_w = None, 0, [0., 0.]
    for sample, spec in groups.items():
        is_data = sample in data_names
        is_prompt_mc = sample in prompt_names
        parts = []
        for era in cfg["eras"]:
            era_dir = root / f"{era}_{cfg['tag']}"
            files = sorted(era_dir.glob(spec["glob"]))
            if not files:
                log.warning("No files for %s in %s", sample, era_dir)
                continue
            log.info("%s / %s: %d file(s)", sample, era, len(files))
            for f in files:
                a = skim_file(f, era, sample, is_data, args.keep_all_flavors,
                              tree, stitch_spec, is_prompt_mc,
                              scales.get(era), cfg.get("select"),
                              cfg.get("away", "ev_hasAway40"))
                if a is not None:
                    parts.append(a)
        if not parts:
            continue
        merged = ak.concatenate(parts)
        fp = out_dir / f"{sample}.parquet"
        ak.to_parquet(merged, fp)
        log.info("Wrote %s: %d rows", fp, len(merged))
        if prompt_names and (is_data or is_prompt_mc):
            # Streamed, not accumulated: the prompt MC is ttbar-dominated and an
            # in-memory concatenate of every sample was a 254 GB allocation
            # before the select: block existed. One row group per sample.
            tbl = ak.to_arrow_table(merged)
            if sub_writer is None:
                sub_writer = pq.ParquetWriter(out_dir / "data_sub.parquet",
                                              tbl.schema)
            sub_writer.write_table(tbl)
            wv = ak.to_numpy(merged["weight"])
            sub_n += len(wv)
            sub_w[0] += float(wv[wv > 0].sum()); sub_w[1] += float(wv[wv < 0].sum())
        if not is_data and not is_prompt_mc:
            # `train.parquet` is the flavour classifier's input: prompt rows
            # have no fake source jet and carry a negative weight, so they
            # belong in neither it nor report()'s flavour breakdown.
            all_mc.append(merged)
            report(merged, sample)

    if sub_writer is not None:
        sub_writer.close()
        log.info("Wrote %s: %d rows, sum(w) = %.1f (positive %.1f, negative "
                 "%.1f)", out_dir / "data_sub.parquet", sub_n, sub_w[0] + sub_w[1],
                 sub_w[0], sub_w[1])

    if all_mc:
        combined = ak.concatenate(all_mc)
        fp = out_dir / "train.parquet"
        ak.to_parquet(combined, fp)
        log.info("Wrote %s: %d rows", fp, len(combined))
        report(combined, "ALL MC")
        # FEATURE_SETS is the muon flavour-BDT's own list (mu_* names); running
        # it on the electron tree would report every feature as MISSING and say
        # nothing true. The electron arm's inputs are checked by neuralff/data.py
        # instead, which raises on an all-NaN or constant column.
        if tree == TREE:
            check_features(combined)


def report(arr: ak.Array, name: str) -> None:
    """Per-class row counts and effective sample sizes.

    N_eff = (Σw)² / Σw² — the count that matters for a weighted fit. QCD pt-bin
    weights span many orders of magnitude, so raw row counts overstate the
    statistics badly.
    """
    flav = ak.to_numpy(arr["flavor"])
    w = ak.to_numpy(arr["weight"]).astype(np.float64)
    log.info("--- %s: %d rows", name, len(arr))
    for code, label in CLASSES.items():
        m = flav == code
        if not m.any():
            log.info("    %-4s %8d rows   (none)", label, 0)
            continue
        sw, sw2 = w[m].sum(), (w[m] ** 2).sum()
        log.info("    %-4s %8d rows   sum(w)=%.4g   N_eff=%.0f",
                 label, int(m.sum()), sw, sw * sw / max(sw2, 1e-30))


def check_features(arr: ak.Array) -> None:
    """Warn about features that are constant or entirely missing.

    A constant column is dead weight and usually means a branch was never
    filled for this era/sample combination (e.g. jet_qgl and jet_puIdDisc are
    Run 2 only — fine here, but the same check will catch it if Run 3 is added).
    """
    fields = set(arr.fields)
    for feat in FEATURE_SETS["full"]:
        if feat not in fields:
            log.error("Feature %s is MISSING from the skim", feat)
            continue
        v = ak.to_numpy(arr[feat]).astype(np.float64)
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            log.warning("Feature %s is all-NaN", feat)
        elif np.all(finite == finite[0]):
            log.warning("Feature %s is CONSTANT = %g", feat, finite[0])


if __name__ == "__main__":
    main()
