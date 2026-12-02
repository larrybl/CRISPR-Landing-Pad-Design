#!/usr/bin/env python3
"""CEN3 paper computational figures (Figures 1–4).

Run from the cloned repository root:
    python CEN3_Landing_Pad_Paper.py --check-only
    python CEN3_Landing_Pad_Paper.py --reuse-cached

Paths resolve relative to this Python file. Scoring and random search algorithms
remain unchanged from the research implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
import contextlib
import re
import hashlib
import platform
from datetime import datetime, timezone
from itertools import product

import numpy as np

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_GENOME = "SGD_chromosomes.fna"
DEFAULT_STATE_SUFFIX = " Additional Files"
DEFAULT_FIGURES_SUFFIX = " Figures"

# The guide installed in the landing-pad strains.
INSTALLED_GUIDE = "GTAGCAAAAGAGCTGCACCG"
INSTALLED_CONTEXT = "CATGGTAGCAAAAGAGCTGCACCGCGGTCG"
INSTALLED_DOENCH = 0.9902378339167913
INSTALLED_CFD_FWD = 0.09694230623063167
INSTALLED_CFD_BOTH = 0.15686274509803921

# Finnigan & Thorner (2016), mCAL, Figure 1C (page 4).
# The published target DNA strands are shown 5' -> 3' followed by GGG PAM.
MCAL_GUIDES = {
    "mCAL u1 (SEPT9)": ("CGGTGGACTTCGGCTACGTA", "GGG"),
    "mCAL u2 (MMP23A)": ("GCTGTTCGTGTGCGCGTCCT", "GGG"),
}


BASES = "ACGT"
ENC = bytes.maketrans(b"ACGTacgt", bytes([0, 1, 2, 3, 0, 1, 2, 3]))
COMP = str.maketrans("ACGT", "TGCA")
GUIDE_LEN = 20
WINDOW = 23          # 20nt protospacer + NGG
CONTEXT_LEN = 30     # 4nt + 20nt guide + 3nt PAM + 3nt

# Design criteria, §4.2 and §4.3
HDR_LIMIT = 20       # bp from cut to the element being edited
DOENCH_MIN_NATIVE = 0.5
DOENCH_MIN_DESIGN = 0.98
CFD_MAX = 0.20  # relaxed two-strand limit; installed guide scores 0.1569
PUTATIVE_HIT_CFD = 0.023

# CDEIII conserved core. Unique in S288C, so a safe anchor for locating CEN3
# by sequence rather than by coordinate (the genome file is concatenated).
CDEIII_ANCHOR = "TTTCCGAAAGTTAAAAAAGAAATAGT"
# Element offsets relative to the anchor start, matched to the published
# consensus sequences (CDEI RTCACRTG; CDEII AT-rich, 78-86 bp; CDEIII 25 bp
# with the anchor beginning at CDEIII position 10).
OFF_CDEI_START, OFF_CDEI_END = -101, -93
OFF_CDEII_END = -9
OFF_CDEIII_START, OFF_CDEIII_END = -9, 16

# chrIII coordinates of the elements, used only for plotting Figure 4.1.
# Verified two independent ways: by fitting the distance columns of the site
# CSVs, and from the sequence, which places the CDEIII CCG at positions 13-15
# and therefore at chrIII 114,489-114,491.
CDE_COORDS = {"CDEI": (114385, 114392),
              "CDEII": (114393, 114476),
              "CDEIII": (114477, 114501)}
CEN3_COORDS = (114385, 114501)

rc = lambda s: s.translate(COMP)[::-1]


# --------------------------------------------------------------------------- #
# Doench 2014 on-target model (Rule Set 1)
# --------------------------------------------------------------------------- #

DOENCH_PARAMS = [
    (1, 'G', -0.2753771), (2, 'A', -0.3238875), (2, 'C', 0.17212887), (3, 'C', -0.1006662),
    (4, 'C', -0.2018029), (4, 'G', 0.24595663), (5, 'A', 0.03644004), (5, 'C', 0.09837684),
    (6, 'C', -0.7411813), (6, 'G', -0.3932644), (11, 'A', -0.466099), (14, 'A', 0.08537695),
    (14, 'C', -0.013814), (15, 'A', 0.27262051), (15, 'C', -0.1190226), (15, 'T', -0.2859442),
    (16, 'A', 0.09745459), (16, 'G', -0.1755462), (17, 'C', -0.3457955), (17, 'G', -0.6780964),
    (18, 'A', 0.22508903), (18, 'C', -0.5077941), (19, 'G', -0.4173736), (19, 'T', -0.054307),
    (20, 'G', 0.37989937), (20, 'T', -0.0907126), (21, 'C', 0.05782332), (21, 'T', -0.5305673),
    (22, 'T', -0.8770074), (23, 'C', -0.8762358), (23, 'G', 0.27891626), (23, 'T', -0.4031022),
    (24, 'A', -0.0773007), (24, 'C', 0.28793562), (24, 'T', -0.2216372), (27, 'G', -0.6890167),
    (27, 'T', 0.11787758), (28, 'C', -0.1604453), (29, 'G', 0.38634258), (1, 'GT', -0.6257787),
    (4, 'GC', 0.30004332), (5, 'AA', -0.8348362), (5, 'TA', 0.76062777), (6, 'GG', -0.4908167),
    (11, 'GG', -1.5169074), (11, 'TA', 0.7092612), (11, 'TC', 0.49629861), (11, 'TT', -0.5868739),
    (12, 'GG', -0.3345637), (13, 'GA', 0.76384993), (13, 'GC', -0.5370252), (16, 'TG', -0.7981461),
    (18, 'GG', -0.6668087), (18, 'TC', 0.35318325), (19, 'CC', 0.74807209), (19, 'TG', -0.3672668),
    (20, 'AC', 0.56820913), (20, 'CG', 0.32907207), (20, 'GA', -0.8364568), (20, 'GG', -0.7822076),
    (21, 'TC', -1.029693), (22, 'CG', 0.85619782), (22, 'CT', -0.4632077), (23, 'AA', -0.5794924),
    (23, 'AG', 0.64907554), (24, 'AG', -0.0773007), (24, 'CG', 0.28793562), (24, 'TG', -0.2216372),
    (26, 'GT', 0.11787758), (28, 'GG', -0.69774),
]
INTERCEPT, GC_HIGH, GC_LOW = 0.59763615, -0.1665878, -0.2026259


def calc_doench_score(seq: str) -> float:
    """Reference scalar Doench 2014 score for a 30mer context.

    Kept as the ground truth the vectorised path is checked against.
    """
    seq = str(seq)
    score = INTERCEPT
    guide = seq[4:24]
    gc = guide.count("G") + guide.count("C")
    score += abs(10 - gc) * (GC_LOW if gc <= 10 else GC_HIGH)
    for pos, model_seq, weight in DOENCH_PARAMS:
        if seq[pos:pos + len(model_seq)] == model_seq:
            score += weight
    return 1.0 / (1.0 + math.exp(-score))


def _build_doench_terms():
    singles, doubles = [], []
    for pos, model_seq, weight in DOENCH_PARAMS:
        idx = [BASES.index(b) for b in model_seq]
        (singles if len(model_seq) == 1 else doubles).append(
            (pos, idx[0], weight) if len(model_seq) == 1
            else (pos, idx[0], idx[1], weight))
    return singles, doubles


_SINGLES, _DOUBLES = _build_doench_terms()


def calc_doench_vec(arr: np.ndarray) -> np.ndarray:
    """Vectorised Doench 2014 over an (M, 30) uint8 array of encoded contexts.

    Numerically identical to calc_doench_score; this is what makes scanning
    hundreds of millions of candidates tractable.
    """
    score = np.full(arr.shape[0], INTERCEPT, dtype=np.float64)
    guide = arr[:, 4:24]
    gc = ((guide == 1) | (guide == 2)).sum(axis=1)
    score += np.abs(10 - gc) * np.where(gc <= 10, GC_LOW, GC_HIGH)
    for pos, b, w in _SINGLES:
        if pos < arr.shape[1]:
            score += w * (arr[:, pos] == b)
    for pos, b1, b2, w in _DOUBLES:
        if pos + 1 < arr.shape[1]:
            score += w * ((arr[:, pos] == b1) & (arr[:, pos + 1] == b2))
    return 1.0 / (1.0 + np.exp(-score))


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #

def encode(seq: str) -> np.ndarray:
    return np.frombuffer(seq.encode("ascii", "replace").translate(ENC), dtype=np.uint8)


def decode(arr: np.ndarray) -> str:
    return "".join(BASES[i] for i in arr)


def decode_many(arr: np.ndarray) -> list[str]:
    table = np.frombuffer(b"ACGT", dtype=np.uint8)
    return [row.tobytes().decode() for row in table[arr]]


def pack20(arr: np.ndarray) -> np.ndarray:
    packed = np.zeros(arr.shape[0], dtype=np.uint64)
    for i in range(arr.shape[1]):
        packed = (packed << np.uint64(2)) | arr[:, i].astype(np.uint64)
    return packed


def unpack20(packed: np.ndarray, length: int = GUIDE_LEN) -> np.ndarray:
    out = np.empty((packed.shape[0], length), dtype=np.uint8)
    for i in range(length):
        shift = np.uint64(2 * (length - 1 - i))
        out[:, i] = ((packed >> shift) & np.uint64(3)).astype(np.uint8)
    return out


def n_mismatch(a: str, b: str) -> list[int]:
    """1-based mismatch positions. Position 20 is PAM-proximal."""
    return [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]


# --------------------------------------------------------------------------- #
# Stage 0 — genome to protospacer sets
# --------------------------------------------------------------------------- #

def read_genome(path: str, mode: str = "fasta") -> list[str]:
    with open(path) as fh:
        text = fh.read()
    if mode == "legacy":
        parts = text.split("complete sequence")
        if len(parts) < 2:
            raise ValueError("legacy mode: 'complete sequence' not in header")
        return ["".join(parts[1].split()).upper()]
    records, current = [], []
    for line in text.splitlines():
        if line.startswith(">"):
            if current:
                records.append("".join(current).upper())
                current = []
        else:
            current.append(line.strip())
    if current:
        records.append("".join(current).upper())
    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return records


def _protospacers_one_strand(arr: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    if n < WINDOW:
        return np.empty(0, dtype=np.uint64)
    starts = n - WINDOW + 1
    pam_ok = (arr[21:21 + starts] == 2) & (arr[22:22 + starts] == 2)
    bad = np.concatenate(([0], np.cumsum(arr >= 4)))
    clean = (bad[WINDOW:WINDOW + starts] - bad[:starts]) == 0
    idx = np.flatnonzero(pam_ok & clean)
    if idx.size == 0:
        return np.empty(0, dtype=np.uint64)
    guides = np.lib.stride_tricks.sliding_window_view(arr, GUIDE_LEN)[idx]
    return pack20(guides)


def build_protospacer_set(records, strands="fwd", verbose=True) -> np.ndarray:
    chunks = []
    for rec in records:
        arr = encode(rec)
        chunks.append(_protospacers_one_strand(arr))
        if strands == "both":
            rcarr = np.where(arr < 4, 3 - arr.astype(np.int16), 4).astype(np.uint8)[::-1]
            chunks.append(_protospacers_one_strand(np.ascontiguousarray(rcarr)))
    allp = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    uniq = np.unique(allp)
    if verbose:
        print(f"    {strands:<5}: {allp.size:,} sites, {uniq.size:,} unique 20mers")
    return uniq


def build_protospacer_occurrences(records, strands="both") -> np.ndarray:
    """Return every genomic protospacer occurrence, retaining duplicates."""
    chunks = []
    for rec in records:
        arr = encode(rec)
        chunks.append(_protospacers_one_strand(arr))
        if strands == "both":
            rcarr = np.where(arr < 4, 3 - arr.astype(np.int16), 4).astype(np.uint8)[::-1]
            chunks.append(_protospacers_one_strand(np.ascontiguousarray(rcarr)))
    packed = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    return unpack20(packed)


def _scoring_reference_records(args):
    """The SGD chromosome-separated FASTA is the sole scoring reference."""
    records = _fasta_with_headers(args.genome)
    if len(records) < 16:
        raise ValueError('Expected SGD chromosome-separated FASTA with at least 16 records')
    return [sequence for _, sequence in records]


def _reference_cache_tag(args):
    """Reference-specific cache; changing reference never reuses old genome scores."""
    return _sha256(args.genome)[:16]


def get_protospacer_occurrences(args) -> np.ndarray:
    """Load or cache every both-strand genomic NGG protospacer occurrence."""
    cache = os.path.join(args.state, f"protospacer_occurrences.sgd_{_reference_cache_tag(args)}_both.npy")
    if os.path.exists(cache) and not args.force:
        return unpack20(np.load(cache))
    records = _scoring_reference_records(args)
    unpacked = build_protospacer_occurrences(records, "both")
    np.save(cache, pack20(unpacked))
    return unpacked


def get_protospacers(args) -> dict:
    """{'fwd': (N,20) uint8, 'both': (M,20) uint8}, cached under --state."""
    out = {}
    records = None
    for strands in ("fwd", "both"):
        cache = os.path.join(args.state, f"protospacers.sgd_{_reference_cache_tag(args)}.{strands}.npy")
        if os.path.exists(cache) and not args.force:
            out[strands] = np.load(cache)
            continue
        if records is None:
            print(f"[stage 0] reading genome {args.genome}")
            records = _scoring_reference_records(args)
            total = sum(len(r) for r in records)
            print(f"    {len(records)} record(s), {total:,} bp")
            if len(records) == 1 and total > 2_000_000:
                print("    WARNING: single FASTA record. If this concatenates "
                      "chromosomes, a few protospacers span junctions and do "
                      "not exist in the genome. Conservative: this can only "
                      "raise a maximum CFD, never lower it.")
        out[strands] = build_protospacer_set(records, strands)
        np.save(cache, out[strands])
    return {k: unpack20(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# CFD off-target model (Doench 2016)
# --------------------------------------------------------------------------- #

def _load_pickle(path: str):
    with open(path, "rb") as fh:
        try:
            return pickle.load(fh)
        except UnicodeDecodeError:
            fh.seek(0)
            return pickle.load(fh, encoding="latin1")


class CfdScorer:
    """CFD scoring of one guide against an array of genomic protospacers.

    Only NGG sites are retained upstream, so the two PAM nucleotides CFD uses
    are always 'GG'. Hard-coding pam='GG' is correct here, not an approximation.
    """

    def __init__(self, mm_path: str, pam_path: str, chunk: int = 200_000):
        mm = _load_pickle(mm_path)
        pam = _load_pickle(pam_path)
        self.pam_weight = float(pam["GG"])
        self.chunk = chunk
        comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
        w = np.ones((GUIDE_LEN, 4, 4), dtype=np.float64)
        missing = []
        for pos in range(GUIDE_LEN):
            for gi, g in enumerate(BASES):
                g_rna = 'U' if g == 'T' else g
                for oi, o in enumerate(BASES):
                    if g == o:
                        continue
                    key = f"r{g_rna}:d{comp[o]},{pos + 1}"
                    if key in mm:
                        w[pos, gi, oi] = mm[key]
                    else:
                        missing.append(key)
        if missing:
            print(f"    WARNING: {len(missing)} mismatch keys absent "
                  f"(e.g. {missing[:3]}); treated as weight 1.0")
        self.w = w
        self._pos = np.arange(GUIDE_LEN)

    def max_cfd(self, guide: str, off_targets: np.ndarray,
                threshold: float | None = None, exclude_self: bool = False):
        """(max_cfd, worst_off_target). threshold enables early exit.

        exclude_self zeroes perfect matches, required when the guide is itself
        a native genomic protospacer and would otherwise score 1.0 against its
        own locus.
        """
        g = encode(guide)
        if g.size != GUIDE_LEN or g.max() >= 4:
            raise ValueError(f"guide must be 20nt of ACGT, got {guide!r}")
        wg = self.w[self._pos, g]
        row = self._pos[None, :]
        best, best_idx = 0.0, -1
        for start in range(0, off_targets.shape[0], self.chunk):
            block = off_targets[start:start + self.chunk]
            scores = wg[row, block].prod(axis=1) * self.pam_weight
            if exclude_self:
                # Must test sequence identity, not score. Several CFD mismatch
                # weights are exactly 1.0, so a genuine off-target can score
                # the same as a perfect match and would be wrongly discarded.
                scores[(block == g).all(axis=1)] = 0.0
            i = int(scores.argmax())
            if scores[i] > best:
                best, best_idx = float(scores[i]), start + i
            if threshold is not None and best > threshold:
                break
        worst = decode(off_targets[best_idx]) if best_idx >= 0 else None
        return best, worst

    def both(self, guide: str, sets: dict, exclude_self: bool = False) -> dict:
        """True maxima on both strand sets, no early exit."""
        out = {}
        for k in ("fwd", "both"):
            v, w = self.max_cfd(guide, sets[k], None, exclude_self)
            out[f"max_cfd_{k}"] = v
            out[f"worst_{k}"] = w
        return out

    def count_hits(self, guide: str, off_targets: np.ndarray,
                   threshold: float = PUTATIVE_HIT_CFD,
                   exclude_self: bool = False) -> int:
        """Count genomic protospacers with CFD at or above ``threshold``."""
        g = encode(guide)
        if g.size != GUIDE_LEN or g.max() >= 4:
            raise ValueError(f"guide must be 20nt of ACGT, got {guide!r}")
        wg = self.w[self._pos, g]
        row = self._pos[None, :]
        total = 0
        self_removed = False
        for start in range(0, off_targets.shape[0], self.chunk):
            block = off_targets[start:start + self.chunk]
            scores = wg[row, block].prod(axis=1) * self.pam_weight
            count = int(np.count_nonzero(scores >= threshold))
            if exclude_self and not self_removed:
                # Remove only the intended occurrence. An identical sequence
                # elsewhere in the genome remains a genuine putative hit.
                if np.any((block == g).all(axis=1)):
                    count -= 1
                    self_removed = True
            total += max(count, 0)
        return total


def get_scorer(args) -> CfdScorer:
    for p in (args.mm_scores, args.pam_scores):
        if not os.path.exists(p):
            sys.exit(f"ERROR: cannot find {p}. The CFD stage needs the two "
                     f"Doench 2016 tables.")
    return CfdScorer(args.mm_scores, args.pam_scores)


def calc_cfd_reference(guide: str, off_target: str, mm_scores, pam_scores,
                       pam: str = "GG") -> float:
    """Original scalar CFD, retained so the vectorised path can be checked.

    Carried over from the pre-consolidation scripts. Not used in the pipeline;
    `selfcheck` exercises it against CfdScorer so it cannot rot unnoticed.
    """
    score = 1.0
    # The original helper's own complement map. It must include U, because the
    # substitution above has already turned T into U; the module-level rc()
    # translates ACGT only and would raise on a U.
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'U': 'A'}
    off_target = off_target.replace('T', 'U')
    guide = guide.replace('T', 'U')
    for i, sl in enumerate(off_target):
        if guide[i] != sl:
            score *= mm_scores['r' + guide[i] + ':d' + comp[sl] + ',' + str(i + 1)]
    return score * pam_scores[pam]


def cmd_selfcheck(args):
    """Verify the vectorised paths against the scalar references."""
    rng = np.random.default_rng(0)
    ctx = rng.integers(0, 4, size=(2000, CONTEXT_LEN), dtype=np.uint8)
    ctx[:, 24], ctx[:, 25], ctx[:, 26] = 1, 2, 2
    fast = calc_doench_vec(ctx)
    slow = np.array([calc_doench_score(decode(r)) for r in ctx])
    d1 = np.abs(fast - slow).max()
    print(f"  Doench vectorised vs scalar, n=2000 : max |diff| {d1:.3e}  "
          f"{'OK' if d1 < 1e-12 else 'FAIL'}")

    mm = _load_pickle(args.mm_scores)
    pam = _load_pickle(args.pam_scores)
    scorer = CfdScorer(args.mm_scores, args.pam_scores)
    guides = decode_many(rng.integers(0, 4, size=(50, GUIDE_LEN), dtype=np.uint8))
    offs = rng.integers(0, 4, size=(200, GUIDE_LEN), dtype=np.uint8)
    worst = 0.0
    for g in guides:
        v, w = scorer.max_cfd(g, offs, None)
        worst = max(worst, abs(v - calc_cfd_reference(g, w, mm, pam)))
    print(f"  CFD vectorised vs scalar, 50 guides : max |diff| {worst:.3e}  "
          f"{'OK' if worst < 1e-12 else 'FAIL'}")

    ok = abs(calc_doench_score(INSTALLED_CONTEXT) - INSTALLED_DOENCH) < 1e-12
    print(f"  installed guide Doench reproduces   : {'OK' if ok else 'FAIL'}")
    if d1 >= 1e-12 or worst >= 1e-12 or not ok:
        sys.exit("SELFCHECK FAILED")
    print("  all checks passed")


# --------------------------------------------------------------------------- #
# Search stages
# --------------------------------------------------------------------------- #

def stage1_search(n_candidates, threshold, batch, rng, verbose=True):
    """Sample random 30mer contexts (4nt + guide + CGG + 3nt), keep the best.

    Streams in batches; never materialises the full candidate list.
    """
    hits, done, t0 = [], 0, time.time()
    while done < n_candidates:
        m = min(batch, n_candidates - done)
        arr = rng.integers(0, 4, size=(m, CONTEXT_LEN), dtype=np.uint8)
        arr[:, 24], arr[:, 25], arr[:, 26] = 1, 2, 2      # fixed CGG PAM
        scores = calc_doench_vec(arr)
        for i in np.flatnonzero(scores >= threshold):
            hits.append((decode(arr[i]), float(scores[i])))
        done += m
    hits.sort(key=lambda h: h[1], reverse=True)
    if verbose:
        print(f"    stage 1: {len(hits):,}/{n_candidates:,} "
              f"({len(hits)/n_candidates*100:.5f}%) in {time.time()-t0:.0f}s")
    return hits


def stage3_tune(guide: str, pam: str = "CGG", top_n: int = 5):
    """All 4^4 x 4^3 = 16,384 flanking contexts, ranked by Doench.

    Returns (top_results, n_tied_at_optimum, all_scores). The model does not
    weight every flanking position, so the optimum is normally a large tie and
    any tied context may be chosen on cloning grounds instead.
    """
    starts = ["".join(p) for p in product(BASES, repeat=4)]
    ends = ["".join(p) for p in product(BASES, repeat=3)]
    middle = guide + pam
    contexts = [s + middle + e for s in starts for e in ends]
    arr = np.frombuffer("".join(contexts).encode().translate(ENC),
                        dtype=np.uint8).reshape(len(contexts), CONTEXT_LEN)
    scores = calc_doench_vec(arr)
    order = np.argsort(-scores, kind="stable")
    n_tied = int(np.count_nonzero(scores == scores[order[0]]))
    return ([(contexts[i], float(scores[i])) for i in order[:top_n]],
            n_tied, scores)


# --------------------------------------------------------------------------- #
# §4.2 — composition
# --------------------------------------------------------------------------- #

def _gg_overlapping(s: str, lo: int, hi: int) -> int:
    a = np.frombuffer(s.encode(), dtype=np.uint8)
    if a.size < 2:
        return 0
    isg = a == ord("G")
    return int((isg[:-1] & isg[1:])[lo:hi].sum())


def count_ngg(s: str) -> tuple[int, int]:
    """NGG target sites on each strand of s: a GG beginning at index 1..len-2."""
    hi = max(len(s) - 1, 0)
    return _gg_overlapping(s, 1, hi), _gg_overlapping(rc(s), 1, hi)


def at_pct(s: str) -> float:
    return (s.count("A") + s.count("T")) / len(s) * 100


def cmd_composition(args) -> dict:
    g = next(sequence for header, sequence in _fasta_with_headers(args.genome) if "chromosome=III" in header)
    n = g.count(CDEIII_ANCHOR)
    if n != 1:
        sys.exit(f"ERROR: CDEIII anchor found {n} times, expected 1.")
    a = g.find(CDEIII_ANCHOR)
    cdeI = g[a + OFF_CDEI_START:a + OFF_CDEI_END]
    cdeII = g[a + OFF_CDEI_END:a + OFF_CDEII_END]
    cdeIII = g[a + OFF_CDEIII_START:a + OFF_CDEIII_END]
    cen3 = g[a + OFF_CDEI_START:a + OFF_CDEIII_END]
    flank = (g[a + OFF_CDEI_START - args.flank:a + OFF_CDEI_START]
             + g[a + OFF_CDEIII_END:a + OFF_CDEIII_END + args.flank])

    print("=" * 74)
    print("§4.2  CEN3 ELEMENTS")
    print("=" * 74)
    print(f"  CDEI   ({len(cdeI):>3} bp)  {cdeI}     consensus RTCACRTG")
    print(f"  CDEII  ({len(cdeII):>3} bp)  {cdeII}")
    print(f"  CDEIII ({len(cdeIII):>3} bp)  {cdeIII}")
    if not (cdeI[1:6] == "TCACA" and cdeI[7] == "G"):
        print("  WARNING: CDEI does not match RTCACRTG; check the offsets.")

    regions = [("CDEI", cdeI), ("CDEII", cdeII), ("CDEIII", cdeIII),
               ("CEN3 (whole)", cen3), (f"flanks (2x{args.flank})", flank),
               ("genome", g)]
    print(f"\n  {'region':<18}{'length':>12}{'AT %':>9}{'GG|CC dinucs':>16}"
          f"{'NGG fwd':>10}{'NGG rev':>9}{'bp/site':>10}")
    print("  " + "-" * 84)
    res = {}
    for name, s in regions:
        f, r = count_ngg(s)
        dens = (len(s) * 2 / (f + r)) if (f + r) else float("inf")
        print(f"  {name:<18}{len(s):>12,}{at_pct(s):>9.1f}"
              f"{s.count('GG') + s.count('CC'):>16,}{f:>10,}{r:>9,}"
              f"{(f'{dens:,.1f}' if dens != float('inf') else 'none'):>10}")
        res[name] = {"len": len(s), "at": at_pct(s), "ngg_fwd": f, "ngg_rev": r,
                     "gg_cc": s.count("GG") + s.count("CC"),
                     "bp_per_site": None if dens == float("inf") else dens}

    i = cdeIII.find("CCG")
    print("\n" + "=" * 74)
    print("§4.2  THE ONLY PAM IN CEN3")
    print("=" * 74)
    print(f"  NGG motifs in the {len(cen3)} bp centromere: "
          f"{sum(count_ngg(cen3))}")
    print(f"  CDEIII  {cdeIII}")
    print(f"          {' ' * i}^^^  CCG at CDEIII positions {i+1}-{i+3}, "
          f"chrIII {CDE_COORDS['CDEIII'][0]+i:,}-{CDE_COORDS['CDEIII'][0]+i+2:,}")
    print("  Reverse complement CGG. This is the sole NGG motif in CEN3 and it")
    print("  is the conserved CBF3-binding core of CDEIII.")
    print()
    print("  CDEII contains no GG or CC dinucleotide on either strand, so it")
    print("  cannot contain an NGG motif at all. This follows from the AT-")
    print("  richness the Cse4 nucleosome requires: structural, not incidental.")
    print("  The one available PAM cannot be silently mutated to block recutting")
    print("  The available PAM lies within the conserved CDEIII core, and both")
    print("  edited alleles retain CDEIII, so a product edited via this site")
    print("  would retain the same target region.")

    res["_cdeIII_ccg_pos"] = i + 1
    res["_sequences"] = {"CDEI": cdeI, "CDEII": cdeII, "CDEIII": cdeIII}
    save_state(args, "composition.json", res)
    return res


# --------------------------------------------------------------------------- #
# §4.2 — native landscape
# --------------------------------------------------------------------------- #

def build_cen3_landscape(genome: str, flank: int = 1000) -> "pd.DataFrame":
    """Enumerate every NGG target site around CEN3, directly from the genome.

    This removes the dependency on pre-made cen3_pam_sites_*.csv files. Verified
    against them: all 104 sites in a 1 kb flank reproduce exactly, coordinates,
    protospacers and PAMs.

    Coordinate conventions, checked against the original CSVs:
      pam_start is the leftmost chromosome-III coordinate of the PAM, on BOTH
      strands. Cas9 cuts between protospacer positions 17 and 18, so the blunt
      cut midpoint is pam_start - 3.5 on the forward strand and pam_start + 5.5
      on the reverse.
    """
    import pandas as pd
    a = genome.find(CDEIII_ANCHOR)
    if a < 0:
        raise ValueError("CDEIII anchor not found; cannot locate CEN3")
    # chrIII coordinate = genome index + offset. The anchor begins at CDEIII
    # position 10, i.e. chrIII CDEIII_start + 9.
    offset = 0
    if a + 1 != CDE_COORDS["CDEIII"][0] + 9:
        raise ValueError("CEN3 reference sequence/coordinates do not match SGD chromosome III")

    lo = CEN3_COORDS[0] - flank - offset
    hi = CEN3_COORDS[1] + flank - offset
    rows = []
    for i in range(lo - WINDOW, hi + 1):
        w = genome[i:i + WINDOW]
        if len(w) < WINDOW or not set(w) <= set(BASES):
            continue
        if w[21:23] == "GG":
            rows.append((i + offset + 20, "+", w[:20], w[20:23],
                         genome[i - 4:i + WINDOW + 3]))
        v = rc(w)
        if v[21:23] == "GG":
            rows.append((i + offset, "-", v[:20], v[20:23],
                         rc(genome[i - 3:i + WINDOW + 4])))
    df = pd.DataFrame(rows, columns=["pam_start", "strand", "protospacer",
                                     "pam", "context30"])
    df["cut_mid"] = np.where(df.strand == "+", df.pam_start - 3.5,
                             df.pam_start + 5.5)
    # Window rule, recovered from the original cen3_pam_sites CSVs: a site is
    # in scope when its PAM start lies within `flank` of the CEN3 midpoint.
    # This reproduces those files exactly (104 sites at flank = 1000).
    mid = (CEN3_COORDS[0] + CEN3_COORDS[1]) / 2
    df = df[(df.pam_start - mid).abs() <= flank].copy()

    for name, (s, e) in CDE_COORDS.items():
        df[f"dist_{name}"] = np.where(
            (df.cut_mid >= s) & (df.cut_mid <= e), 0,
            np.minimum(np.abs(df.cut_mid - s),
                       np.abs(df.cut_mid - e)).astype(int))
    dists = df[[f"dist_{n}" for n in CDE_COORDS]]
    df["dist_nearest_element"] = dists.min(axis=1).astype(int)
    df["nearest_element"] = [list(CDE_COORDS)[i] for i in dists.values.argmin(1)]
    df["doench2014"] = [calc_doench_score(c) if len(c) == CONTEXT_LEN
                        else float("nan") for c in df.context30]
    return df.sort_values("pam_start").reset_index(drop=True)


def cmd_native(args) -> list[dict]:
    import pandas as pd
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    occurrences = get_protospacer_occurrences(args)

    if args.native_csv:
        frames = [pd.read_csv(p) for p in args.native_csv]
        cols = frames[0].columns
        df = (pd.concat([f[cols] for f in frames])
              .drop_duplicates(subset=["pam_start", "strand"])
              .reset_index(drop=True))
        print(f"[native] {len(df)} unique sites from {len(frames)} CSV file(s)")
    else:
        genome = next(sequence for header, sequence in _fasta_with_headers(args.genome) if "chromosome=III" in header)
        df = build_cen3_landscape(genome, args.flank)
        print(f"[native] {len(df)} sites enumerated from the genome "
              f"(CEN3 ± {args.flank:,} bp); no CSV needed")

    rows = []
    for _, r in df.iterrows():
        guide = str(r.protospacer).upper()
        d = scorer.both(guide, sets, exclude_self=True)
        d["n_putative_hits_both"] = scorer.count_hits(
            guide, occurrences, exclude_self=True)
        rows.append({"pam_start": int(r.pam_start), "strand": r.strand,
                     "protospacer": guide, "pam": r.pam,
                     "cut_mid": float(r.cut_mid),
                     "dist_nearest_element": int(r.dist_nearest_element),
                     "nearest_element": r.nearest_element,
                     "doench2014": float(r.doench2014), **d})
    out = pd.DataFrame(rows)
    out["ok_hdr"] = out.dist_nearest_element <= HDR_LIMIT
    out["ok_on"] = out.doench2014 >= DOENCH_MIN_NATIVE
    out["ok_off"] = out.max_cfd_both <= args.cfd
    out["usable"] = out.ok_hdr & out.ok_on & out.ok_off

    print(f"  fail position (>{HDR_LIMIT} bp)   : "
          f"{(~out.ok_hdr).sum()} of {len(out)}")
    print(f"  fail on-target (<{DOENCH_MIN_NATIVE})    : "
          f"{(~out.ok_on).sum()} of {len(out)}")
    print(f"  fail off-target (>{args.cfd}), both strands: "
          f"{(~out.ok_off).sum()} of {len(out)}")
    print(f"  USABLE                     : {int(out.usable.sum())}")
    print(f"  min max-CFD anywhere in the window: "
          f"fwd {out.max_cfd_fwd.min():.4f}  both {out.max_cfd_both.min():.4f}")
    best = out.loc[out.max_cfd_both.idxmin()]
    print(f"  most specific native site  : {best.protospacer} "
          f"(Doench {best.doench2014:.3f}, both {best.max_cfd_both:.4f})")
    print(f"  installed designed guide   : {INSTALLED_GUIDE} "
          f"(Doench {INSTALLED_DOENCH:.3f}, both {INSTALLED_CFD_BOTH:.4f})")

    inner = out[out.ok_hdr]
    for _, r in inner.iterrows():
        print(f"  site cutting within {HDR_LIMIT} bp: chrIII:{r.pam_start:,} "
              f"{r.strand}  {r.protospacer}+{r.pam}  in {r.nearest_element}  "
              f"Doench {r.doench2014:.3f}  CFD both {r.max_cfd_both:.3f}")

    path = os.path.join(args.state, f"native_rescored_sgd_{_reference_cache_tag(args)}.csv")
    out.to_csv(path, index=False)
    print(f"  -> {path}")
    return out


# --------------------------------------------------------------------------- #
# §4.3 — search, validate, tune, null
# --------------------------------------------------------------------------- #

def _matching_runs(runs, args):
    """Select only runs made with the current strand basis and CFD limit."""
    return [r for r in runs
            if r.get("screened_on", "fwd") == args.strands
            and r.get("cfd") is not None
            and np.isclose(float(r["cfd"]), float(args.cfd))
            and r.get("reference_sha256") == _sha256(args.genome)
            and ((args.top <= 0 and r.get("screened") == r.get("stage1"))
                 or (args.top > 0 and r.get("screened") ==
                     min(args.top, r.get("stage1", args.top))))]


def cmd_search(args) -> dict:
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    occurrences = get_protospacer_occurrences(args)
    store = os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")
    runs = json.load(open(store)) if os.path.exists(store) and not args.force else []
    # Threshold is part of the cache identity. A 0.10 run must never be reused
    # after the declared two-strand limit is changed to 0.20.
    done = {r["seed"] for r in _matching_runs(runs, args)}

    print(f"[search] screening both DNA strands at CFD <= {args.cfd}.")

    for seed in range(args.seed0, args.seed0 + args.runs):
        if seed in done:
            print(f"[search] seed {seed} ({args.strands}, CFD {args.cfd}): "
                  "cached, skipping")
            continue
        t0 = time.time()

        # Stage 1 is independent of the screening basis, so cache it: changing
        # --strands then costs only the CFD screen, not another full scan.
        hpath = os.path.join(args.state, f"hits_seed{seed}.pkl")
        hits = None
        if os.path.exists(hpath) and not args.force:
            blob = pickle.load(open(hpath, "rb"))
            if (blob["n_candidates"] == args.num_sequences
                    and blob["doench"] == args.doench):
                hits = blob["hits"]
                print(f"[search] seed {seed}: reusing {len(hits):,} cached "
                      f"stage-1 hits")
        if hits is None:
            print(f"[search] seed {seed}: {args.num_sequences:,} candidates")
            hits = stage1_search(args.num_sequences, args.doench, args.batch,
                                 np.random.default_rng(seed))
            pickle.dump({"hits": hits, "n_candidates": args.num_sequences,
                         "doench": args.doench}, open(hpath, "wb"))

        survivors = []
        screen_set = sets[args.strands]
        screen_hits = hits if args.top <= 0 else hits[:args.top]
        for i, (context, doench) in enumerate(screen_hits):
            guide = context[4:24]
            v, _ = scorer.max_cfd(guide, screen_set, args.cfd)
            if v <= args.cfd:
                d = scorer.both(guide, sets)
                d["n_putative_hits_both"] = scorer.count_hits(
                    guide, occurrences)
                tuned, n_tied, _ = stage3_tune(guide, top_n=1)
                survivors.append({"rank": i, "guide": guide, "context": context,
                                  "doench": doench, **d,
                                  "tuned_context": tuned[0][0],
                                  "tuned_doench": tuned[0][1],
                                  "tuned_ties": n_tied})
        runs.append({"seed": seed, "n_candidates": args.num_sequences,
                     "stage1": len(hits), "screened": len(screen_hits),
                     "stage2": len(survivors), "best_doench": hits[0][1],
                     "screened_on": args.strands, "cfd": args.cfd,
                      "reference_sha256": _sha256(args.genome),
                     "survivors": survivors, "secs": time.time() - t0})
        runs.sort(key=lambda r: (r.get("screened_on", "fwd"), r["seed"]))
        json.dump(runs, open(store, "w"), indent=1)
        print(f"    stage 2: {len(survivors)} survivors "
              f"[{time.time()-t0:.0f}s total]")

    matching = _matching_runs(runs, args)
    res = summarise_runs(matching, args)
    print_sequences(args)
    return res


def summarise_runs(runs, args) -> dict:
    s1 = np.array([r["stage1"] for r in runs], float)
    s2 = np.array([r["stage2"] for r in runs], float)
    N = runs[0]["n_candidates"]
    allg = [g for r in runs for g in r["survivors"]]
    cb = np.array([g["max_cfd_both"] for g in allg]) if allg else np.array([])

    print("\n" + "=" * 74)
    print(f"§4.3  SEARCH FUNNEL — {len(runs)} independent runs of {N:,}")
    print("=" * 74)
    print(f"  stage 1 (Doench >= {args.doench}): mean {s1.mean():,.0f}  "
          f"SD {s1.std(ddof=1):,.0f}  range {s1.min():,.0f}-{s1.max():,.0f}")
    print(f"          pass rate {s1.mean()/N*100:.5f}% = 1 in {N/s1.mean():,.0f}")
    print(f"  stage 2 (CFD <= {args.cfd}, {runs[0]['screened_on']} strand"
          f"{'s' if runs[0]['screened_on']=='both' else ''}): "
          f"mean {s2.mean():.1f}  SD {s2.std(ddof=1):.1f}  "
          f"range {s2.min():.0f}-{s2.max():.0f}  total {s2.sum():.0f}")
    if s2.mean() > 0:
        print(f"  overall yield: 1 usable guide per {N/s2.mean():,.0f} sampled")
    else:
        print("  overall yield: NO SURVIVORS in any run.")
        print(f"  Nothing passed the uniform both-strand CFD <= {args.cfd} filter.")
    if s2.mean() > 0:
        print("\n  The stage-2 count varies between runs and is quoted as a mean.")
    else:
        print("\n  The stage-2 result was consistently zero across all runs.")
    print("  The stage-1 count varies by about one per cent.")
    if allg:
        print(f"\n  {len(allg)} survivors pooled, two-strand CFD: "
              f"min {cb.min():.4f}  median {np.median(cb):.4f}  max {cb.max():.4f}")
        print(f"  clearing {args.cfd} on BOTH strands: {(cb <= args.cfd).sum()} "
              f"of {len(cb)}")
        print(f"  more specific than the installed guide "
              f"({INSTALLED_CFD_BOTH:.4f}): {(cb < INSTALLED_CFD_BOTH).sum()} "
              f"of {len(cb)}")
    path = os.path.join(args.state, f"survivors_pooled_sgd_{_reference_cache_tag(args)}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "guide", "doench", "max_cfd_fwd", "max_cfd_both",
                    "tuned_doench", "tuned_ties"])
        for r in runs:
            for g in r["survivors"]:
                w.writerow([r["seed"], g["guide"], g["doench"],
                            g["max_cfd_fwd"], g["max_cfd_both"],
                            g["tuned_doench"], g["tuned_ties"]])
    print(f"  -> {path}")
    return {"n_runs": len(runs), "stage1_mean": float(s1.mean()),
            "stage1_min": float(s1.min()), "stage1_max": float(s1.max()),
            "stage2_mean": float(s2.mean()), "stage2_min": float(s2.min()),
            "stage2_max": float(s2.max()), "n_candidates": N}


def cmd_validate(args) -> dict:
    guide = args.target.upper()
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    tuned, n_tied, scores = stage3_tune(guide, top_n=args.top_n)
    np.save(os.path.join(args.state, f"context_scores_sgd_{_reference_cache_tag(args)}.npy"), scores)

    print("=" * 74)
    print(f"§4.3  VALIDATE  {guide} + CGG")
    print("=" * 74)
    print("  best flanking contexts:")
    for ctx, sc in tuned:
        print(f"    {ctx}  {sc:.10f}")
    print(f"    ({n_tied} of 16,384 contexts tie at the optimum)")
    print(f"  across all 16,384: worst {scores.min():.6f}  "
          f"median {np.median(scores):.6f}  best {scores.max():.6f}")

    if guide == INSTALLED_GUIDE:
        got = calc_doench_score(INSTALLED_CONTEXT)
        ok = "OK" if abs(got - INSTALLED_DOENCH) < 1e-12 else "MISMATCH"
        pct = (scores < got).mean() * 100
        print(f"\n  installed context {INSTALLED_CONTEXT}")
        print(f"    recorded Doench {INSTALLED_DOENCH:.16f}")
        print(f"    recomputed      {got:.16f}   [{ok}]")
        print(f"    {pct:.2f}th percentile of the 16,384; "
              f"+{got-np.median(scores):.4f} vs median, "
              f"{scores.max()-got:.4f} below the optimum")

    d = scorer.both(guide, sets)
    print(f"\n  off-target maxima (no early exit):")
    for k in ("fwd", "both"):
        w = d[f"worst_{k}"]
        mm = n_mismatch(guide, w)
        seed = [i for i in mm if i >= 13]
        print(f"    {k:<5} ({sets[k].shape[0]:>7,} protospacers): "
              f"{d[f'max_cfd_{k}']:.10f} vs {w}")
        print(f"          {len(mm)}/20 mismatches at {mm}, "
              f"{len(seed)} in the PAM-proximal seed")
    print(f"  verdict at {args.cfd}: "
          f"fwd {'PASS' if d['max_cfd_fwd'] <= args.cfd else 'FAIL'}, "
          f"both {'PASS' if d['max_cfd_both'] <= args.cfd else 'FAIL'}")
    if guide == INSTALLED_GUIDE:
        print(f"    recorded fwd  {INSTALLED_CFD_FWD:.10f} "
              f"(delta {d['max_cfd_fwd']-INSTALLED_CFD_FWD:+.10f})")
        print(f"    recorded both {INSTALLED_CFD_BOTH:.10f} "
              f"(delta {d['max_cfd_both']-INSTALLED_CFD_BOTH:+.10f})")
    res = {"guide": guide, "n_tied": n_tied, **d,
           "context_min": float(scores.min()),
           "context_median": float(np.median(scores)),
           "context_max": float(scores.max())}
    save_state(args, "validate.json", res)
    return res


def cmd_tune(args):
    for guide in args.target.upper().split(","):
        guide = guide.strip()
        tuned, n_tied, scores = stage3_tune(guide, top_n=args.top_n)
        print(f"\nTUNE  {guide} + CGG")
        for ctx, sc in tuned:
            print(f"  {ctx}  {sc:.10f}")
        print(f"  ({n_tied} of 16,384 tie; worst {scores.min():.6f}, "
              f"median {np.median(scores):.6f})")


def cmd_null(args) -> dict:
    paths = {k: os.path.join(args.state, f"null_sgd_{_reference_cache_tag(args)}_{k}.npy") for k in ("fwd", "both")}
    cached = all(os.path.exists(p) for p in paths.values())
    if cached and not args.force:
        v = {k: np.load(p) for k, p in paths.items()}
        if len(v["fwd"]) == args.null_n:
            print(f"[null] cached (n = {args.null_n:,}), skipping. "
                  f"--force to recompute.")
            return {k: {"median": float(np.median(a))} for k, a in v.items()}

    sets = get_protospacers(args)
    scorer = get_scorer(args)
    rng = np.random.default_rng(args.null_seed)
    arr = rng.integers(0, 4, size=(args.null_n, GUIDE_LEN), dtype=np.uint8)
    guides = decode_many(arr)
    print("=" * 74)
    print(f"§4.3  RANDOM-GUIDE NULL, n = {args.null_n:,}")
    print("=" * 74)
    res = {}
    for k in ("fwd", "both"):
        v = np.array([scorer.max_cfd(g, sets[k], None)[0] for g in guides])
        np.save(os.path.join(args.state, f"null_sgd_{_reference_cache_tag(args)}_{k}.npy"), v)
        sel = INSTALLED_CFD_FWD if k == "fwd" else INSTALLED_CFD_BOTH
        pct = (v < sel).mean() * 100
        print(f"  {k:<5}: median {np.median(v):.4f}  "
              f"IQR {np.percentile(v,25):.4f}-{np.percentile(v,75):.4f}  "
              f"min {v.min():.4f}")
        print(f"         {(v <= args.cfd).mean()*100:.2f}% clear {args.cfd}; "
              f"installed guide {sel:.4f} is at the {pct:.1f}th percentile")
        res[k] = {"median": float(np.median(v)),
                  "pct_clearing": float((v <= args.cfd).mean() * 100),
                  "installed_percentile": float(pct)}
    save_state(args, "null.json", res)
    return res


# --------------------------------------------------------------------------- #
# Published mCAL targets versus the installed synthetic landing pad
# --------------------------------------------------------------------------- #

def cmd_compare_mcal(args):
    """Score mCAL Fig. 1C u1/u2 and our installed target, without new search.

    CFD is evaluated against native reference-genome NGG sites on both strands;
    it is independent of flanking sequence context. Since mCAL Fig. 1C does
    not supply a single definitive 30mer context for each installation, Doench
    is reported as a *hypothetical context optimisation*, not as an experimentally
    realised score for the published constructs.
    """
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    candidates = [("Designed CEN3", INSTALLED_GUIDE, "CGG")]
    candidates += [(name, guide, pam) for name, (guide, pam) in MCAL_GUIDES.items()]
    rows = []
    for name, guide, pam in candidates:
        if len(guide) != 20 or len(pam) != 3 or pam[1:] != "GG":
            raise ValueError(f"Invalid guide/PAM from published comparison: {name}")
        d = scorer.both(guide, sets)
        tuned, ties, scores = stage3_tune(guide, pam=pam, top_n=1)
        is_installed = guide == INSTALLED_GUIDE
        row = {
            "target": name,
            "source": "Bliss thesis installed target" if is_installed else "Finnigan & Thorner 2016, Fig. 1C",
            "protospacer_20nt": guide,
            "PAM": pam,
            "max_CFD_both_strands": d["max_cfd_both"],
            "worst_predicted_genomic_protospacer": d["worst_both"],
            "CFD_threshold": args.cfd,
            "passes_CFD_threshold": d["max_cfd_both"] <= args.cfd,
            "published_installed_context_30nt": INSTALLED_CONTEXT if is_installed else "",
            "installed_context_Doench": calc_doench_score(INSTALLED_CONTEXT) if is_installed else "",
            "hypothetical_max_context_Doench": float(scores.max()),
            "hypothetical_median_context_Doench": float(np.median(scores)),
            "hypothetical_min_context_Doench": float(scores.min()),
            "theoretical_optimal_context_30nt": tuned[0][0],
            "number_contexts_tied_for_optimum": ties,
            "passes_Doench_threshold_with_hypothetical_optimum": float(scores.max()) >= args.doench,
        }
        rows.append(row)

    path = os.path.join(args.outdir, "mcal_published_guide_comparison.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 78)
    print("PUBLISHED mCAL LANDING-PAD GUIDE COMPARISON")
    print("=" * 78)
    print("Published mCAL sequences: Finnigan & Thorner (2016), Figure 1C.")
    print("CFD uses the native reference genome (BOTH strands; worst NGG target).")
    print("mCAL context scores are HYPOTHETICAL, not reported experimental scores.")
    print(f"{'Target':<27} {'PAM':>3} {'CFD max':>10} {'installed D.':>14} {'possible D. max':>15}")
    for r in rows:
        ins = r["installed_context_Doench"]
        ins = f"{ins:.4f}" if isinstance(ins, float) else "n/a"
        print(f'{r["target"]:<27} {r["PAM"]:>3} {r["max_CFD_both_strands"]:10.4f} {ins:>14} {r["hypothetical_max_context_Doench"]:15.4f}')
    print(f"CSV written: {path}")
    make_mcal_figures(args, rows)
    write_mcal_methods(args, rows)

    print("NOTE: Doench scores require 30 nt of context; the program does not")
    print("equate an optimised hypothetical mCAL context to its actual genomic context.")
    return rows



def make_mcal_figures(args, rows):
    """Descriptive, publication-resolution comparisons, without fictitious tests."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["target"] for r in rows]
    x = np.arange(len(rows))
    cfd = [float(r["max_CFD_both_strands"]) for r in rows]
    best = [float(r["hypothetical_max_context_Doench"]) for r in rows]
    med = [float(r["hypothetical_median_context_Doench"]) for r in rows]
    low = [float(r["hypothetical_min_context_Doench"]) for r in rows]
    actual = float(rows[0]["installed_context_Doench"])
    plt.rcParams.update({"font.size": 11, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x, cfd, color=["#42856c", "#9c9ca5", "#9c9ca5"])
    ax.axhline(args.cfd, color="#b14a4a", linestyle="--", label=f"Specified CFD ceiling ({args.cfd:g})")
    ax.set_xticks(x, names)
    ax.set_ylabel("Worst predicted genomic off-target CFD (lower is better)")
    ax.set_ylim(0, max([args.cfd] + cfd)*1.22)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir,"Figure_mCAL_A_genome_wide_CFD.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, (lo, median, hi) in enumerate(zip(low, med, best)):
        ax.plot([i,i], [lo,hi], color="#9c9ca5", linewidth=5, alpha=.75)
        ax.scatter(i, median, color="#424b54", zorder=4, label="Median of theoretical contexts" if i==0 else None)
        ax.scatter(i, hi, facecolor="white", edgecolor="#353d45", zorder=5,
                   label="Maximum of theoretical contexts" if i==0 else None)
    ax.scatter(0, actual, color="#357f68", marker="*", s=180, zorder=6,
               label="Actually installed context (our target)")
    ax.axhline(args.doench, color="#b14a4a", ls="--", label=f"Specified Doench cutoff ({args.doench:g})")
    ax.set_xticks(x, names)
    ax.set_ylim(max(0, min(low)-.05), min(1.01,max(best)+.015))
    ax.set_ylabel("Doench 2014 prediction (higher is better)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir,"Figure_mCAL_B_theoretical_contexts.png"))
    plt.close(fig)
    print("Saved mCAL figure A (CFD) and B (theoretical Doench contexts), PNG, to:",args.outdir)


def write_mcal_methods(args, rows):
    """Document what is measurable and why n=3 guides has no valid significance test."""
    out = os.path.join(args.outdir, "mCAL_comparison_methods_and_limitations.txt")
    with open(out,"w") as f:
        f.write("mCAL published synthetic target comparison\n")
        f.write("Finnigan & Thorner (2016) mCAL, Figure 1C: u1 from SEPT9; u2 from MMP23A.\n")
        f.write("Published protospacers/PAMs are explicitly listed in the CSV.\n")
        f.write("Genome-wide CFD: score each guide against unique NGG-adjacent 20mers on both strands of the supplied S288C FASTA; report maximum.\n")
        f.write("Doench 2014: 30nt context is required. Only the installed 30nt context is known for our guide.\n")
        f.write("For all guides, hypothetical 4nt-upstream and 3nt-downstream contexts (16,384) are enumerated; these are not mCAL's measured or installed on-target contexts.\n")
        f.write(f"Predetermined cutoffs: Doench >= {args.doench}, max CFD <= {args.cfd}. These are model-defined decision criteria, not calibrated biological probabilities.\n")
        f.write("STATISTICAL INTERPRETATION: exactly three purposively selected guide sequences are compared. No biological replicates,\n")
        f.write("no independent experimental cutting-efficiency measurements, and no sampling frame of published targets are supplied.\n")
        f.write("Therefore inferential p-values, bootstrapped confidence intervals, and tests claiming algorithmic superiority would be invalid.\n")
        f.write("Report descriptive score differences and threshold classifications only. Context distributions are exhaustive enumerations, not random replicates.\n")
        f.write("For experimental publication, calculate exact-binomial/Wilson CIs for correctly sequence-verified edits per independent transformation;\n")
        f.write("analyse independent transformation-to-transformation variability; use the fluctuation assay's profile-likelihood intervals,\n")
        f.write("and if testing genotype effects, fit a rate model to independent fluctuation cultures with appropriate multiple-comparison correction.\n")
        f.write("To assess algorithmic generality, compare independent generated candidates against matched random candidate searches under equal computational budgets;\n")
        f.write("do not treat guides, genomic sites, or individual contexts as biological replicates.\n")
    template = os.path.join(args.outdir, "experimental_editing_counts_TEMPLATE.csv")
    if not os.path.exists(template):
        with open(template,"w",newline="") as f:
            f.write("locus,allele,transformation,screened,correct\n")
    print("Saved methods and statistical limitations:",out)
    print("Editing-counts template:",template)



def cmd_editing_stats(args):
    """Summarise observed editing counts with independent-transformation units.

    Required CSV columns: locus, allele, transformation, screened, correct.
    For every transformation, 'correct' means sequence-confirmed exact edit.
    """
    if not args.editing_counts:
        raise SystemExit("Supply --editing-counts FILE.csv with columns locus,allele,transformation,screened,correct. A blank template is in the figure directory after compare-mcal.")
    from statistics import NormalDist
    import pandas as pd
    data = pd.read_csv(args.editing_counts)
    required = {"locus","allele","transformation","screened","correct"}
    if not required.issubset(data.columns):
        raise ValueError("Missing required columns: " + ", ".join(sorted(required-set(data.columns))))
    for c in ("screened","correct"):
        data[c] = pd.to_numeric(data[c], errors="raise")
    if ((data.screened <= 0) | (data.correct < 0) | (data.correct > data.screened) |
        (data.screened % 1 != 0) | (data.correct % 1 != 0)).any():
        raise ValueError("screened and correct must be integer counts, with 0 <= correct <= screened and screened > 0")
    if data.duplicated(["locus","allele","transformation"]).any():
        raise ValueError("One row per independently performed transformation and allele is required")
    z = NormalDist().inv_cdf(0.975)
    def wilson(k,n):
        ph = k/n; den=1+z*z/n
        return ((ph+z*z/(2*n)-z*((ph*(1-ph)/n+z*z/(4*n*n))**.5))/den,
                (ph+z*z/(2*n)+z*((ph*(1-ph)/n+z*z/(4*n*n))**.5))/den)
    results=[]
    for (locus,allele), g in data.groupby(["locus","allele"],sort=True):
        n=int(g.screened.sum()); k=int(g.correct.sum()); lo,hi=wilson(k,n)
        results.append({"locus":locus,"allele":allele,"independent_transformations":len(g),
                        "correct":k,"screened":n,"observed_fraction":k/n,
                        "wilson_95_low_conditional":lo,"wilson_95_high_conditional":hi,
                        "min_transform_fraction":float((g.correct/g.screened).min()),
                        "max_transform_fraction":float((g.correct/g.screened).max()),
                        "caution":"Wilson intervals treat colonies as independent; review between-transformation variation separately."})
    out=os.path.join(args.outdir,"experimental_editing_summary.csv")
    pd.DataFrame(results).to_csv(out,index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print("Saved:",out)
    print("NOTE: no p-values: transformations are the replication units; simple pooled-colony tests can be pseudoreplicated.")
    return results


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style():
    """Apply the shared thesis figure typography."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 29,
        "axes.labelsize": 29,
        "xtick.labelsize": 29,
        "ytick.labelsize": 29,
        "legend.fontsize": 25,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt


def _floating_axes(ax):
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_position(("outward", 5))
    ax.spines["bottom"].set_position(("outward", 5))


def _figure_data(args):
    """Load the common native-site, survivor, and run tables."""
    import pandas as pd
    all_runs = json.load(open(os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")))
    runs = _matching_runs(all_runs, args)
    if not runs:
        sys.exit(f"ERROR: runs.json holds no runs screened on '{args.strands}'.")
    survivors = pd.DataFrame([g for r in runs for g in r["survivors"]])
    native = pd.read_csv(os.path.join(args.state, f"native_rescored_sgd_{_reference_cache_tag(args)}.csv"))
    return runs, survivors, native


def _designed_or_installed(survivors):
    """Return designed survivors or the installed guide for comparison.

    A strict both-strand screen can validly produce zero survivors. Downstream
    descriptive figures must therefore not assume that the pooled dataframe
    has columns. The fallback is labelled as a comparison, never as a pass.
    """
    import pandas as pd
    if not survivors.empty:
        return survivors.copy(), False
    return pd.DataFrame([{
        "guide": INSTALLED_GUIDE,
        "doench": INSTALLED_DOENCH,
        "max_cfd_both": INSTALLED_CFD_BOTH,
    }]), True


def _ensure_hit_counts(args, survivors, native):
    """Backfill hit counts when figures are made from older cached runs."""
    occurrences = scorer = None
    if "n_putative_hits_both" not in native.columns:
        scorer = get_scorer(args)
        occurrences = get_protospacer_occurrences(args)
        native = native.copy()
        native["n_putative_hits_both"] = [
            scorer.count_hits(str(g), occurrences, exclude_self=True)
            for g in native.protospacer]
    if "n_putative_hits_both" not in survivors.columns:
        if occurrences is None:
            scorer = get_scorer(args)
            occurrences = get_protospacer_occurrences(args)
        survivors = survivors.copy()
        survivors["n_putative_hits_both"] = [
            scorer.count_hits(str(g), occurrences)
            for g in survivors.guide]
    return survivors, native


def _top_genome_wide_natural_sites(args, n=100):
    """Return the highest-Doench natural NGG sites across the whole genome.

    Both DNA strands are scanned. Candidate ranking uses predicted cutting
    efficiency only; whole-genome CFD specificity is then calculated for the
    selected guides and displayed on the second axis. Results are cached.
    """
    import pandas as pd
    cache = os.path.join(args.state, f"top_{n}_genome_wide_natural_sgd_{_reference_cache_tag(args)}.csv")
    if os.path.exists(cache) and not args.force:
        cached = pd.read_csv(cache)
        if len(cached) == n:
            return cached

    candidates = []
    for record_index, sequence in enumerate(
            _scoring_reference_records(args)):
        for strand, oriented in (("+", sequence), ("-", rc(sequence))):
            arr = encode(oriented)
            if arr.size < CONTEXT_LEN:
                continue
            contexts = np.lib.stride_tricks.sliding_window_view(
                arr, CONTEXT_LEN)
            valid = ((contexts[:, 25] == 2) & (contexts[:, 26] == 2)
                     & np.all(contexts < 4, axis=1))
            selected = contexts[valid]
            if not len(selected):
                continue
            scores = calc_doench_vec(selected)
            keep = min(max(n * 3, n), len(scores))
            indices = np.argpartition(scores, -keep)[-keep:]
            for context, score in zip(selected[indices], scores[indices]):
                candidates.append({
                    "record": record_index,
                    "strand": strand,
                    "guide": decode(context[4:24]),
                    "doench2014": float(score),
                })

    ranked = (pd.DataFrame(candidates)
              .sort_values("doench2014", ascending=False)
              .drop_duplicates("guide")
              .head(n)
              .reset_index(drop=True))
    if len(ranked) < n:
        raise RuntimeError(f"Only {len(ranked)} unique natural NGG guides were found")

    scorer = get_scorer(args)
    sets = get_protospacers(args)
    cfd = [scorer.both(str(guide), sets, exclude_self=True)
           for guide in ranked.guide]
    ranked["max_cfd_both"] = [result["max_cfd_both"] for result in cfd]
    ranked.to_csv(cache, index=False)
    return ranked







FIGURE_42_PALETTES = {
    # Monotonic lightening through the sequential filters: the complete
    # generated pool is darkest and the final survivor bar is lightest.
    "i":  ("#9B536A", "#B8798C", "#D2A2AF"),
}


def figure_4_4_thesis(args, palette_name="i"):
    """Create thesis Figure 4.4, showing filtering and generated-versus-natural sites.

    Panel A: how many candidates survive each filter.
    Panel B: the 100 naturally occurring sites with the highest predicted cut
             efficiency and the 25 best generated guides on the same axes.
    """
    import pandas as pd
    plt = _style()
    all_runs = json.load(open(os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")))
    runs = _matching_runs(all_runs, args)
    if not runs:
        sys.exit(f"ERROR: runs.json holds no runs screened on '{args.strands}'. "
                 f"Run `search --strands {args.strands} --cfd {args.cfd}` first.")
    if len(runs) != len(all_runs):
        print(f"[figures] using {len(runs)} of {len(all_runs)} runs in "
              f"runs.json (those screened on {args.strands} at CFD <= {args.cfd})")

    s1 = np.array([r["stage1"] for r in runs], float)
    s2 = np.array([r["stage2"] for r in runs], float)
    N = runs[0]["n_candidates"]
    surv = pd.DataFrame([g for r in runs for g in r["survivors"]])
    if surv.empty:
        surv = pd.DataFrame(columns=["guide", "doench", "max_cfd_both"])
    nat = _top_genome_wide_natural_sites(args, n=100)

    # The natural comparison asks about the upper tail of cutting efficiency
    # across all genomic PAM sites, so all 100 preselected sites are shown.
    # Generated guides have already passed both filters; their displayed rank
    # prioritises predicted cutting efficiency and then lower maximum CFD.
    nat_top = nat.sort_values(
        ["doench2014", "max_cfd_both"], ascending=[False, True]).head(100)
    surv_top = surv[surv.guide != INSTALLED_GUIDE].sort_values(
        ["doench", "max_cfd_both"], ascending=[False, True]).head(25)

    fig = plt.figure(figsize=(20.0, 9.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.46)

    # ---- A: filtering process -------------------------------------------- #
    axA = fig.add_subplot(gs[0])
    vals = [N, s1.mean(), max(s2.mean(), 0.3)]
    stage_labels = ["Generated", "High Cut Efficiency", "Low Off-Target"]
    y = np.arange(len(vals))[::-1]
    process_colours = FIGURE_42_PALETTES[palette_name]
    axA.barh(y, vals, height=0.58, color=process_colours,
             edgecolor="black", linewidth=0.6)
    axA.set_xscale("log")
    axA.set_yticks(y, stage_labels, fontsize=29)
    axA.set_xlabel("Number of sequences")
    axA.text(0.0, 1.03, "a", transform=axA.transAxes, fontsize=29,
             fontweight="bold", ha="left", va="bottom")
    # Arrows show that each row is the output passed into the next filter.
    for upper, lower in zip(y[:-1], y[1:]):
        axA.annotate("", xy=(0.02, lower + 0.32), xytext=(0.02, upper - 0.32),
                     xycoords=("axes fraction", "data"),
                     arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.8))
    _floating_axes(axA)
    # ---- B: designed vs natural ------------------------------------------- #
    axB = fig.add_subplot(gs[1])
    marker_size = 200
    natural_colour = "#7A7A7A"
    # Deliberately reuse the final bar colour for every "Top designed" mark.
    designed_colour = process_colours[-1]
    axB.scatter(nat_top.max_cfd_both, nat_top.doench2014, s=marker_size, c=natural_colour,
                edgecolor="0.25", linewidth=0.3, zorder=2,
                label=f"Top naturally occurring (n = {len(nat_top)})")
    axB.scatter(surv_top.max_cfd_both, surv_top.doench, s=marker_size, c=designed_colour,
                edgecolor="black", linewidth=0.4, zorder=3,
                label=f"Top generated (n = {len(surv_top)})")
    all_x = np.r_[nat_top.max_cfd_both.to_numpy(float),
                  surv_top.max_cfd_both.to_numpy(float)]
    all_y = np.r_[nat_top.doench2014.to_numpy(float),
                  surv_top.doench.to_numpy(float)]
    xpad = max(0.015, 0.07 * np.ptp(all_x))
    ypad = max(0.015, 0.12 * np.ptp(all_y))
    axB.set_xlim(max(0, all_x.min() - xpad), min(1, all_x.max() + xpad))
    axB.set_ylim(max(0, all_y.min() - ypad), 1.0)
    axB.set_xlabel("Off-target score (CFD - lower better)")
    axB.set_ylabel("Cut efficiency (Doench - higher better)")
    # Labels are anchored outside the densest point clouds and protected by a
    # white background so text cannot collide visually with the observations.
    designed_label = f"Top generated (n = {len(surv_top)})"
    axB.text(0.97, 0.97, designed_label,
             transform=axB.transAxes, fontsize=25, color=designed_colour,
             ha="right", va="top", fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5))
    axB.text(0.97, 0.05, f"Top naturally occurring (n = {len(nat_top)})",
             transform=axB.transAxes, fontsize=25, color="0.35",
             ha="right", va="bottom", fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5))
    axB.text(0.0, 1.03, "b", transform=axB.transAxes, fontsize=29,
             fontweight="bold", ha="left", va="bottom")
    _floating_axes(axB)

    output_path = os.path.join(
        args.outdir,
        "Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.png",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    # Vector copy for journal submission (G3 prefers vector charts).
    fig.savefig(output_path[:-4] + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] Figure 4.4 — {len(runs)} runs, stage1 {s1.mean():,.0f}, "
          f"stage2 {s2.mean():.1f}, top {len(surv_top)} designed vs "
          f"top {len(nat_top)} natural; CFD scores search the whole genome")
















def print_sequences(args):
    """Final block: the actual sequences, with their scores, ready to order.

    `all` calls both search and figures, so guard against printing twice.
    """
    if getattr(args, "_sequences_printed", False):
        return
    args._sequences_printed = True
    import pandas as pd
    store = os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")
    nat_path = os.path.join(args.state, f"native_rescored_sgd_{_reference_cache_tag(args)}.csv")
    if not os.path.exists(store):
        return
    runs = _matching_runs(json.load(open(store)), args)
    if not runs:
        return
    surv = pd.DataFrame([g for r in runs for g in r["survivors"]])

    print("\n" + "=" * 78)
    print("SEQUENCES")
    print("=" * 78)
    print("  Doench = predicted cutting efficiency, higher is better (max 1).")
    print("  CFD    = worst match anywhere else in the genome, lower is better.")
    print("           all filtering and ranking use the both-strand maximum.\n")

    print("  INSTALLED IN THE LANDING-PAD STRAINS")
    print(f"    protospacer   {INSTALLED_GUIDE} + CGG")
    print(f"    30mer context {INSTALLED_CONTEXT}")
    print(f"    Doench {INSTALLED_DOENCH:.4f}   "
          f"CFD both {INSTALLED_CFD_BOTH:.4f}")

    if not surv.empty:
        surv = surv.sort_values("max_cfd_both").reset_index(drop=True)
        print(f"\n  DESIGNED CANDIDATES FROM THIS RUN "
              f"({len(surv)} from {len(runs)} runs, most specific first)")
        print(f"    {'#':<3}{'protospacer':<24}{'Doench':>8}"
              f"{'CFD both':>10}   {'context to order (30mer)':<32}")
        print("    " + "-" * 87)
        for i, r in surv.iterrows():
            mark = " *" if r.max_cfd_both < INSTALLED_CFD_BOTH else "  "
            ctx = r.get("tuned_context", "")
            if not isinstance(ctx, str) or not ctx:
                # older cached runs did not store it; it is cheap to recover
                ctx = stage3_tune(r.guide, top_n=1)[0][0][0]
            print(f"    {i+1:<3}{r.guide + ' + CGG':<24}{r.doench:>8.4f}"
                  f"{r.max_cfd_both:>10.4f}{mark} "
                  f"{ctx:<32}")
        n_better = int((surv.max_cfd_both < INSTALLED_CFD_BOTH).sum())
        print(f"    * = more specific than the installed guide "
              f"({n_better} of {len(surv)})")

    if os.path.exists(nat_path):
        nat = pd.read_csv(nat_path).sort_values("max_cfd_both").head(3)
        print(f"\n  BEST NATURAL SITES NEAR CEN3, FOR COMPARISON "
              f"(none is usable)")
        print(f"    {'protospacer':<24}{'Doench':>8}{'CFD both':>10}"
              f"   {'why it fails':<40}")
        print("    " + "-" * 84)
        for _, r in nat.iterrows():
            why = []
            if not r.ok_hdr:
                why.append(f"cuts {r.dist_nearest_element} bp away")
            if not r.ok_on:
                why.append("too inefficient")
            if not r.ok_off:
                why.append("off-target too high")
            print(f"    {r.protospacer + ' + ' + str(r.pam):<24}"
                  f"{r.doench2014:>8.4f}{r.max_cfd_both:>10.4f}   "
                  f"{'; '.join(why):<40}")
    print("=" * 78)



# --------------------------------------------------------------------------- #
# Sequence-score maps
# --------------------------------------------------------------------------- #



















def cmd_figures(args):
    """Create only the figure used in the submitted thesis."""
    figure_4_4_thesis(args, palette_name="i")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def find_input(name: str, explicit: str | None, roots: list[str]) -> str | None:
    """Locate an input file without requiring the user to pass a path.

    An explicit --flag always wins. Otherwise look for `name` in each root and
    one level below it, so a layout like
        project/script.py
        project/Yeast_Chr_Seqs/SGD_chromosomes.fna
    resolves with no configuration. Returns None if not found; callers decide
    whether that is fatal.
    """
    if explicit:
        return explicit if os.path.exists(explicit) else None
    import glob
    for root in roots:
        direct = os.path.join(root, name)
        if os.path.exists(direct):
            return direct
        hits = sorted(glob.glob(os.path.join(root, "*", name)))
        if hits:
            return hits[0]
    return None


def resolve_inputs(args) -> None:
    """Resolve required inputs from this script's own Additional Files folder.

    By default the repository layout is:

        CEN3_Landing_Pad_Paper.py
        Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready/
            SGD_chromosomes.fna
            mismatch_score.pkl
            pam_scores.pkl

    Explicit command-line paths override these defaults. The script does not
    search unrelated sibling folders, so a cloned repository behaves
    predictably on another computer.
    """
    state_dir = os.path.abspath(args.state)

    defaults = {
        "genome": os.path.join(state_dir, DEFAULT_GENOME),
        "mm_scores": os.path.join(state_dir, "mismatch_score.pkl"),
        "pam_scores": os.path.join(state_dir, "pam_scores.pkl"),
    }

    requested = {
        "genome": args._genome,
        "mm_scores": args._mm_scores,
        "pam_scores": args._pam_scores,
    }

    missing = []
    found = []

    for attr in ("genome", "mm_scores", "pam_scores"):
        candidate = requested[attr] if requested[attr] else defaults[attr]
        candidate = os.path.abspath(candidate)
        if os.path.exists(candidate):
            setattr(args, attr, candidate)
            found.append((attr, candidate))
        else:
            flag = {
                "genome": "--genome",
                "mm_scores": "--mm-scores",
                "pam_scores": "--pam-scores",
            }[attr]
            missing.append(f"{candidate} ({flag})")

    # Native CEN3 site tables are optional. The script reconstructs them
    # directly from whole_genes.fna when no CSVs are supplied.
    args.native_csv = []
    if args._native_csv:
        missing_csv = [os.path.abspath(p) for p in args._native_csv
                       if not os.path.exists(p)]
        if missing_csv:
            missing.extend(f"{p} (--native-csv)" for p in missing_csv)
        else:
            args.native_csv = [os.path.abspath(p) for p in args._native_csv]
            found.extend(("native CSV", p) for p in args.native_csv)

    print("Inputs")
    print("------")
    for label, path in found:
        print(f"  {label:<32} {path}")
    if not args.native_csv:
        print(f"  {'native CEN3 site table':<32} built directly from chromosome III in SGD_chromosomes.fna")
    for item in missing:
        print(f"  MISSING: {item}")
    print(f"  {'state (cache + results)':<32} {args.state}")
    print(f"  {'figures':<32} {args.outdir}")
    print()

    if missing and args.command != "tune":
        sys.exit(
            "Could not find required input files. Put SGD_chromosomes.fna, "
            "mismatch_score.pkl and pam_scores.pkl in the script-specific "
            "Additional Files directory, or supply explicit command-line paths."
        )


def save_state(args, name, obj):
    with open(os.path.join(args.state, name), "w") as fh:
        json.dump(obj, fh, indent=1)


# Audited published synthetic target inventory. Only true artificial landing-pad
# targets are included; native guides used to INSTALL landing pads are excluded.
# Each source is a precise supporting-data location for independent checking.
LIT_GUIDES = [
("This work", "Installed CEN3", INSTALLED_GUIDE, "CGG", "Thesis Ch4; recorded installed 30-mer", "verified", True),
("Finnigan & Thorner 2016 mCAL", "u1", "CGGTGGACTTCGGCTACGTA", "GGG", "mCAL Fig. 1C p4", "verified", False),
("Finnigan & Thorner 2016 mCAL", "u2", "GCTGTTCGTGTGCGCGTCCT", "GGG", "mCAL Fig. 1C p4", "verified", False),
("Hou et al. 2018 Wicket", "D2", "GATACGTTCTCTATGGAGGA", "AGG", "sb7b00391_si_001.pdf Table S4, Fig. S1 and Fig. S5 (PAM); D2 also listed as CAN1 guide in Table S4", "figure-supported", False),
("Baek et al. 2021 SGM", "sTarget#1", "AAAGCGTCGCGCAATCGAGG", "AGG", "Baek et al. 2021 main text §2.4 p5", "verified", False),
("Baek et al. 2021 SGM", "sTarget#2", "AAAGCGTCGTACATAACAGG", "AGG", "Baek et al. 2021 main text §2.4 p5", "verified", False),
]
BOURGEOIS_GUIDES = ["CTAGATAAGACGTGGCAGAT", "CCACCGCTCAGTAGCGGCTT", "GCCAGTCAGAACACTAGAGG", "ACGCCGTTTTTCACATCTGT", "GATACAACCCATCCGCGCTA", "ACGTGTCATACGAGGTATAG", "ATTGTACCCCAGCGGCGGCG", "TAAGTCCGCGGATAACCATT", "GTAGCCCAACAGGAGCACAT", "TCCCCAATCGTGGAGTGAAG"]
for idx, guide in enumerate(BOURGEOIS_GUIDES, 1):
    LIT_GUIDES.append(("Bourgeois et al. 2018", f"T{idx}", guide, "CGG", "sb8b00339_si_001.pdf Table S6 p26, full 23-nt Cas9 targets (also Table S4 p19-20)", "verified", False))

# Rowe et al. 2020 Supporting Dataset 2 'Plasmids': 'Sequence of Interest'
# records marked 'UnTS'; confirm all PAMs in Supporting Dataset 1 gBlocks
# (X-2 from pMARQ-X2LP-CYC1b entry in Supporting Dataset 2).
ROWE_GUIDES = [
("X-2", "TTGCGTAAGTGGCCCCTAGC"),
("X-3", "CCCCGCAATATATGATTCAC"),
("XI-2", "TTACTGCGATTGTTCCGTGT"),
("XII-5", "AGACCTAGGCTCTCCGAGTA"),
]
for site, guide in ROWE_GUIDES:
    LIT_GUIDES.append(("Rowe et al. 2020", site + " UnTS", guide, "GGG", f"Rowe 2020 Supporting Dataset 1 gBlock {site} landing pad; Dataset 2 corresponding {site} UnTS plasmid record", "verified", False))

# Qi et al. 2021 Supplementary Table S6 (p19) gives the synthetic M1-M8
# guides; their PAMs (AGG) follow the corresponding target in the
# promoter/terminator assembly oligos of Supplementary Table S5 (p16-17).
QI_GUIDES = ["TCGCGTGCGCTCACTCCCGG", "CCTGTGACGATGCAACACAT", "ACCATATGGTCAATCATCCG", "GCTCTCGTGTTGCCATCCGG", "GGTCGCTGTACCAAGTGTGG", "GAATTGACTAGTTAGGTCGG", "GTCGTGCACTTACACATGAG", "TTAAGATGAAGGGTTCGCTG"]
for idx, guide in enumerate(QI_GUIDES, 1):
    LIT_GUIDES.append(("Qi et al. 2021 PCR & Go", f"M{idx}", guide, "AGG", "Qi et al. supplementary DOCX Table S6 p19 (20-nt guide) and Table S5 p16-17 (3-nt AGG PAM in linker assembly)", "verified", False))

# Real installed 30-mers for Rowe, derived from deposited full landing-pad
# construct sequences, not an arbitrary optimised hypothetical context.
# Values can be independently reconstructed from Rowe Supporting Data 1/2.
ROWE_ACTUAL_CONTEXTS = {
    "X-2 UnTS": "ACAATTGCGTAAGTGGCCCCTAGCGGGGCA",
    "X-3 UnTS": "ACAACCCCGCAATATATGATTCACGGGGCA",
    "XI-2 UnTS": "ACAATTACTGCGATTGTTCCGTGTGGGGCA",
    "XII-5 UnTS": "ACAAAGACCTAGGCTCTCCGAGTAGGGGCA",
}
# Original Rowe source workbooks. They are checked in --state by default.
ROWE_GBLOCK_BASENAME = "supp_RA120.013066_158872_2_supp_522129_q9lwmp.xlsx"
ROWE_PLASMID_BASENAME = "supp_RA120.013066_158872_2_supp_522130_q9lymp.xlsx"
ROWE_SOURCE_RECORDS = {
    "X-2 UnTS": ("Plasmids", "pMARQ-X2LP-CYC1b"),
    "X-3 UnTS": ("Oligos_gBlocks", "X-3 LP (gBlock)"),
    "XI-2 UnTS": ("Oligos_gBlocks", "XI-2 LP (gBlock)"),
    "XII-5 UnTS": ("Oligos_gBlocks", "XII-5 LP (gBlock)"),
}



# Verified 110-nt source windows extracted from the original Rowe supplementary workbooks.
# Embedded to make the default PyCharm Run self-contained. If original .xlsx
# files are available, the script re-reads those files instead.
ROWE_EMBEDDED_SOURCE_WINDOWS = {'X-3 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAACCCCGCAATATATGATTCACGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA', 'XI-2 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAATTACTGCGATTGTTCCGTGTGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA', 'XII-5 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAAAGACCTAGGCTCTCCGAGTAGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA', 'X-2 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAATTGCGTAAGTGGCCCCTAGCGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA'}
ROWE_ORIGINAL_WORKBOOK_SHA256 = {'Oligos_gBlocks': '53d9eda46db72da172da786dbce036586cc1830eeaaed04942f9bef11792ddf4', 'Plasmids': '38be921184125b3c062fbf39cd7d062b39b39f20ef54a578aa106b3172f3d1ab'}

def _fasta_with_headers(path):
    records = []
    header, fragments = None, []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith('>'):
                if header is not None:
                    records.append((header, ''.join(fragments).upper()))
                header, fragments = line[1:], []
            elif line:
                fragments.append(line)
    if header is not None:
        records.append((header, ''.join(fragments).upper()))
    if not records:
        raise ValueError('No FASTA records with headers found')
    return records


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def audit_rowe(args):
    """Verify all four Rowe contexts from original workbooks or embedded source windows."""
    paths = {'Oligos_gBlocks': args.rowe_gblocks or os.path.join(args.state, ROWE_GBLOCK_BASENAME),
             'Plasmids': args.rowe_plasmids or os.path.join(args.state, ROWE_PLASMID_BASENAME)}
    by_sheet = {}
    provenance = {}
    for key, path in paths.items():
        if os.path.isfile(path):
            import openpyxl
            book = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = book[key]
            by_sheet[key] = {str(r[0]).strip(): str(r[1] if key == 'Oligos_gBlocks' else r[2]).upper()
                             for r in list(ws.values)[1:] if r[0] is not None}
            book.close()
            provenance[key] = ('original workbook', _sha256(path))
        else:
            by_sheet[key] = {record: ROWE_EMBEDDED_SOURCE_WINDOWS[name]
                             for name,(sheet,record) in ROWE_SOURCE_RECORDS.items() if sheet == key}
            provenance[key] = ('embedded source-derived window', ROWE_ORIGINAL_WORKBOOK_SHA256[key])
            print('  ROWE SOURCE:', os.path.basename(path),
                  'not installed; checking against verified embedded sequence windows.')
    out = []
    for site, guide in ROWE_GUIDES:
        name = site + ' UnTS'
        sheet, record = ROWE_SOURCE_RECORDS[name]
        dna = by_sheet[sheet][record]
        occurrences = [(m.start(), '+', dna) for m in re.finditer('(?=' + guide + ')', dna)]
        minus_dna = rc(dna)
        occurrences += [(m.start(), '-', minus_dna) for m in re.finditer('(?=' + guide + ')', minus_dna)]
        valid = [(i, strand, seq) for i, strand, seq in occurrences
                 if i >= 4 and i + 26 <= len(seq) and seq[i+20:i+23] == 'GGG']
        if len(valid) != 1:
            raise ValueError(f'Rowe {name}: expected one guide+GGG context in {record}, found {len(valid)}')
        i, strand, seq = valid[0]
        extracted = seq[i-4:i+26]
        expected = ROWE_ACTUAL_CONTEXTS[name]
        if extracted != expected:
            raise AssertionError(f'Rowe {name}: original source {extracted}, programmed context {expected}')
        provenance_type, original_sha = provenance[sheet]
        out.append(dict(study='Rowe et al. 2020', target=name,
            workbook=os.path.basename(paths[sheet]), sheet=sheet, source_record=record,
            source_type=provenance_type, strand=strand,
            zero_based_guide_offset=i if provenance_type == 'original workbook' else 'embedded-window-relative',
            guide=guide, pam='GGG', source_30mer=extracted, original_30mer=expected,
            model_score=calc_doench_score(extracted), validation='PASS',
            original_workbook_sha256=original_sha))
    dest = os.path.join(args.outdir, 'rowe_installed_context_audit.csv')
    with open(dest, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
    print('ROWE CONTEXT AUDIT: 4/4 contexts matched deposited sequence records.')
    for a in out:
        print(' ', a['target'], a['source_type'], a['source_30mer'],
              f"Doench={a['model_score']:.8f}", a['validation'])
    return out

def audit_wicket(args):
    """Map all perfect PAM-adjacent guide matches to chromosome coordinates."""
    guide='GATACGTTCTCTATGGAGGA'
    records=_fasta_with_headers(args.genome)
    matches=[]
    for header,seq in records:
        for strand,oriented in (('+',seq),('-',rc(seq))):
            for m in re.finditer('(?='+guide+')',oriented):
                i=m.start()
                if i+23>len(oriented) or oriented[i+21:i+23]!='GG':
                    continue
                start=i+1 if strand=='+' else len(seq)-(i+20)+1
                end=i+20 if strand=='+' else len(seq)-i
                matches.append(dict(reference_record=header,one_based_start=start,one_based_end=end,
                    strand=strand, protospacer=guide,genomic_pam=oriented[i+20:i+23],
                    mismatch_count=0,CFD=1.0,site_role='native exact match; CAN1 attribution requires annotated chromosome reference'))
    out=os.path.join(args.outdir,'wicket_exact_genomic_matches.csv')
    with open(out,'w',newline='',encoding='utf-8') as f:
        fields=['reference_record','one_based_start','one_based_end','strand','protospacer','genomic_pam','mismatch_count','CFD','site_role']
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(matches)
    print(f'WICKET EXACT-MATCH AUDIT: {len(matches)} native NGG matches:')
    for a in matches: print(' ',a)
    if not matches:
        print('  WARNING: CFD 1.0 was NOT verified as a perfect protospacer match; equal-valued mismatch weights or genome input discrepancies may be involved.')
    if len(records)==1 and len(records[0][1])>2_000_000:
        print('  WARNING: FASTA has a single long record. Coordinates are record offsets, NOT chromosome coordinates. Supply chromosome-separated FASTA to assign chromosomes.')
    return matches


def audit_chromosome_junctions(args):
    """Check NGG targets crossing joins IF chromosome-separated FASTA is supplied.

    Without a boundary map, the joined reference alone cannot reveal which
    positions are joins. Never report an ungrounded 'zero junction sites'.
    """
    from pathlib import Path
    csv_path=os.path.join(args.outdir,'chromosome_junction_target_audit.csv')
    json_path=os.path.join(args.outdir,'chromosome_junction_audit_summary.json')
    path=args.chromosome_fasta or os.path.join(args.state,'SGD_chromosomes.fna')
    combined=_fasta_with_headers(args.genome)
    summary={'status':'NOT_VERIFIABLE_NO_CHROMOSOME_BOUNDARIES',
             'combined_reference':args.genome,
             'chromosome_reference':str(path),
             'explanation':'The combined FASTA has no chromosome boundary markers. Obtain chromosome-separated SGD FASTA (file SGD_chromosomes.fna) to locate real joins. No claim of zero artefacts is possible from this input alone.',
             'boundary_spanning_NGG_sites':None,'boundaries_checked':0,
             'matched_combined_sequence':None}
    rows=[]
    if os.path.isfile(path):
        records=_fasta_with_headers(path)
        if len(records)<2:
            summary['status']='NOT_VERIFIABLE_ONLY_ONE_CHROMOSOME_RECORD'
        elif len(combined)!=1:
            summary['status']='COMBINED_REFERENCE_NOT_SINGLE_RECORD'
        else:
            combined_seq=combined[0][1]
            # Recover the original file-concatenation order by exact sequence,
            # independently of the order of the separately supplied FASTA.
            remaining=list(records)
            matched=[]; offset=0
            while remaining:
                hits=[(i,h,seq) for i,(h,seq) in enumerate(remaining) if combined_seq.startswith(seq,offset)]
                if len(hits)!=1:break
                i,h,seq=hits[0]
                matched.append((h,seq));offset+=len(seq);remaining.pop(i)
            remainder=combined_seq[offset:]
            summary['separate_record_count']=len(records)
            summary['chromosome_lengths']=[{'header':h,'bases':len(seq)} for h,seq in records]
            summary['matched_records_in_source_order']=[h for h,_ in matched]
            summary['unplaced_tail_bp']=len(remainder) if not remaining else None
            if remaining:
                summary['status']='REFERENCE_MISMATCH'
                summary['matched_combined_sequence']=False
                summary['explanation']='Not all supplied chromosome sequences can be matched exactly and consecutively to the original FASTA; their boundaries must not be inferred.'
            else:
                summary['status']='VERIFIED_WITH_UNPLACED_TAIL' if remainder else 'VERIFIED'
                summary['matched_combined_sequence']=True
                summary['explanation']='All 17 supplied reference records match the original FASTA exactly in recovered concatenation order. '
                if remainder:
                    summary['explanation']+=f'The combined file also contains {len(remainder)} trailing unplaced bases, retained in the original reference and treated as a separate region for boundary auditing.'
                pieces=matched+([('unplaced_tail',remainder)] if remainder else [])
                pos=0
                for j,(header,seq) in enumerate(pieces[:-1]):
                    pos+=len(seq)
                    for ix in range(max(0,pos-22),min(pos,len(combined_seq)-22)):
                        if not (ix<pos<ix+23):continue
                        window=combined_seq[ix:ix+23]
                        for strand,oriented in (('+',window),('-',_reverse_complement(window))):
                            if len(oriented)==23 and oriented[21:]=='GG':
                                rows.append({'junction':j+1,'left_record':header,'right_record':pieces[j+1][0],
                                             'combined_target_start_1based':ix+1,'combined_target_end_1based':ix+23,
                                             'strand':strand,'protospacer_20nt':oriented[:20],
                                             'pam':oriented[20:23],
                                             'artefact':'23nt PAM-associated target crosses concatenation join'})
                summary['boundaries_checked']=len(pieces)-1
                summary['boundary_spanning_NGG_sites']=len(rows)
                summary['explanation']+=' Boundary-spanning targets are artefacts; cached historical CFD values remain labelled as derived from the concatenated FASTA.'
    with open(csv_path,'w',newline='',encoding='utf-8') as f:
        fields=['junction','left_record','right_record','combined_target_start_1based','combined_target_end_1based','strand','protospacer_20nt','pam','artefact']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    with open(json_path,'w',encoding='utf-8') as f:json.dump(summary,f,indent=2)
    print('CHROMOSOME JUNCTION AUDIT:',summary['status'])
    print(' ',summary['explanation'])
    if summary['status'].startswith('VERIFIED'):
        print(f"  Checked {summary['boundaries_checked']} joins; found {len(rows)} artificial junction-spanning NGG-associated targets.")
        print('  Boundary audit CSV:',csv_path)
    return summary


def audit_reproducibility(args, rowe, wicket, junction=None):
    inputs={'genome_fasta':args.genome,'cfd_mismatch_table':args.mm_scores,'cfd_pam_table':args.pam_scores,
            'rowe_gblocks':args.rowe_gblocks or os.path.join(args.state,ROWE_GBLOCK_BASENAME),
            'rowe_plasmids':args.rowe_plasmids or os.path.join(args.state,ROWE_PLASMID_BASENAME)}
    files={}
    for k,v in inputs.items():
        if os.path.isfile(v):
            files[k]=dict(path=os.path.realpath(v),bytes=os.path.getsize(v),sha256=_sha256(v))
        elif k.startswith('rowe_'):
            source_key='Oligos_gBlocks' if k=='rowe_gblocks' else 'Plasmids'
            files[k]=dict(path=v, status='original file not installed; verified source-derived sequence windows embedded in script',
                          original_workbook_sha256=ROWE_ORIGINAL_WORKBOOK_SHA256[source_key])
        else:
            raise FileNotFoundError(f'Required analysis input unavailable: {v}')
    recs=_fasta_with_headers(args.genome)
    mm=_load_pickle(args.mm_scores);pm=_load_pickle(args.pam_scores)
    info={'generated_utc':datetime.now(timezone.utc).isoformat(), 'script':os.path.basename(__file__),
      'python':sys.version, 'platform':platform.platform(), 'numpy':np.__version__,
      'openpyxl':__import__('openpyxl').__version__,
      'files':files, 'genome_records':[{'header':h,'bases':len(s),'ambiguous':len(s)-sum(s.count(x) for x in BASES)} for h,s in recs],
      'assembly_status':'SGD-supplied S288C chromosome records; accession identifiers provided by original record headers',
      'doench_model':'Doench et al. 2014 Rule Set 1; 30mer: 4nt upstream+20nt target+NGG+3nt downstream; scalar and vectorized internal implementation',
      'doench_term_count':len(DOENCH_PARAMS),
      'cfd_model':'Doench et al. 2016 CFD mismatch_score.pkl and pam_scores.pkl; both strands; only NGG; max across all native genome candidates; PAM weight GG',
      'cfd_mismatch_keys':len(mm),'cfd_pam_keys':len(pm),'cfd_pam_GG_weight':pm.get('GG'),
      'cfd_matching_policy':'No removal of exact genomic matches for literature comparison; Wicket D2 matches native site; synthetic sites inserted into strains are absent from reference genome',
      'genome_limitations':'All searches and off-target scoring use the separately provided SGD chromosome records; mitochondrial genome included when present. No artificial chromosome joins.',
      'design_thresholds':{'minimum_doench':args.doench,'maximum_CFD':args.cfd},
      'rowe_installed_context_verification':'4/4 verified; see rowe_installed_context_audit.csv for original workbook versus embedded source-window provenance',
      'wicket_exact_match_count':len(wicket),
      'chromosome_junction_audit':junction,
      'statistics':'Descriptive across nonrandom published guides; no across-paper inferential tests or biological editing estimates',
      'random_search':{'runs':args.runs,'seed0':args.seed0,'candidates_per_run':args.num_sequences,'batch':args.batch},
      'dependencies_not_locked':'For exact reproducibility, archive environment/requirements and original FASTA source accession.'}
    dest=os.path.join(args.outdir,'computational_methods_and_reproducibility.json')
    with open(dest,'w',encoding='utf-8') as f:json.dump(info,f,indent=2,default=str)
    txt=os.path.join(args.outdir,'computational_methods_and_reproducibility.txt')
    with open(txt,'w',encoding='utf-8') as f:
        for k,v in info.items():f.write(f'{k}: {json.dumps(v,ensure_ascii=False,default=str)}\n')
    print('REPRODUCIBILITY: wrote JSON and TXT with SHA256 checksums, FASTA record headers, model details, software versions and limitations.')
    print('  ASSEMBLY PROVENANCE IS NOT AUTOMATICALLY CERTIFIED from FASTA headers; user must confirm source.')
    return info


def cmd_audit(args):
    print('\n'+ '='*85 +'\nINDEPENDENT SOURCE / GENOME / METHODS AUDIT\n'+'='*85)
    rowe=audit_rowe(args)
    wicket=audit_wicket(args)
    audit_reproducibility(args,rowe,wicket,None)
    print('AUDIT COMPLETE; note any warnings about original genome assembly or coordinates above.')

LIT_EXCLUDED = [
("Malyshava et al. 2026", "2026.07.24.740655v1.full.pdf", "Cell-cycle preprint; no independent validated synthetic 20-nt Cas9 pad target identified"),
("Utomo et al. 2021", "fpls-12-719148.pdf", "Review, not an original guide-design dataset"),
("Hou L31-L67", "sb7b00391_si_001.pdf Table S4", "Native yeast guides to install wickets; not the common synthetic D2 site"),
("Qi MQ1-MQ8 genomic site guides", "Qi supplementary DOCX Table S1 p7", "Native yeast genomic installation targets; distinct from synthetic M1-M8 guide sequences"),
]

# Full published construct windows are embedded so PyCharm Run needs no additional files.
# Source: Bourgeois et al. 2018 Supplementary Table S4, LP1.T8 LP2.T10 LP3.T7 LP4.T9;
# Qi et al. 2021 Supplementary Table S5 promoter-R and terminator-F primers.
# Re-extraction is available when the original PDF/DOCX are in the Additional Files folder.
BOURGEOIS_SOURCE_CONSTRUCTS = {'T8': 'CGAGAACCTCAGTTACTTTTCCTTATGGAGGTCAGGAGAGGGGAACACGGACAAAGCTACGCGCTGCCTTTCAGAAATGATCGAGTCAGCGACCTTTTGCCTTATTCACGCTAGAGGTGGGTGTAATTTTGATTCTGGGCTCACATAAAACTCTCCCCATCGCTCTGGATCTGTAAGAATCGTCACTGGGAACAGTCGTACTAGTTCGGGTAATTGGCGCGTGACTGTCAGCGCAATCCGAGGAATACTCTGAATAAAACAACTTATATAATAAAAATGCTAAGTCCGCGGATAACCATTCGGCCTCTTTATATTACATCAAAATAAGAAAATAATTATAACAGACGCTAACAAGGCGGCCTACATCTCTGTCGCCGATCATATACTGTACGTGATGTGTCCCTCTTCGCGGGTCGAGGCGATACACGGACTTTCGACGTTAATCATATCGTATAAGTAGGTAGACATTGATCATGGTGAACGGTCGAACGTGCATATCACTACAGGACTCACCATGGTATCTTCGTTCAGCTCCAGCGTATGCACATTTGACCTCCAGCCTTGAAGCCGTGTCCATAAACAA', 'T10': 'TGCTCCAAGTGTGTGACTCCTTCATCTGACAACGTGCAACCCCTATCGCCATCGATTGTTTCTGCGGACGGTGTTGTCCTCATAGTTTGGGCATGTTTCCCTTGTAGGTGTGAAACCACTTAGCTTCGCGCCGTAGTCCTAAAGGAAAACCTATGGACTTTGTTTCGGGTAGCACCAGGAATCTGAACCATGTGAATGTGGACGTGGCGCGCGTACACCTTAATCTCCGGTTCATGCTAGGGATGTGGCTGCATGCTACGTTGACACACCTACACTGCTCTCCCCAATCGTGGAGTGAAGCGGGAAGTAGCGAGATGAAGTGTACGACCTGGCCGGAGCCGTTCCGCATCGTCACGTGTTCGTTTACTGTTAATTGGTGGCACATAAGCAATATCGTAGTCCGTCAAATTCAGCCCTGTTATCCCCGGCGTTATGTGTCAAATGGCGTAGAACTGGATTGACTGTTTGACGGTACCTGCTGATCGGTACGGTGACCGAGAATCTGTCGGGCTATGTCACTAATACTTTCCAAACGCCCCGTATCGATGCTGAACGAATCGATGCACACTCACGTCTTTGAAGC', 'T7': 'CGCATAGACATACAAGTGGACAGATGATGGGTACGGGCCTCTAATACATCCAACACTCTACGCCCTCTTCAAGAGCTAGAAGGGCACCCTGCAGTTGGAAAGGGAATTATTTCGTAAGGCGAGCCCATACCGTCATTCATGCGGAAGAGTTAACACGATTGGAAGTAGGAATAGTTTCGAACCACGGTTACTAATCCTAATAACGGAACGCTGTCTGAAGGATGAGTGTCAGCGAGTGTAACTCGATGAGCTACCCAGTAGTCGTACTGGTCGAGACAACATTGTACCCCAGCGGCGGCGCGGCCAGCTCTAATGCACTCAATCCCGAGGCCTGACGCGACATATCAGCTTAGACTAGGGCGGGGGTGTTGACGTTTGGGGTTGAATAAATCTATTGTACTAATCGGCTTCAACGTGCCCCACGGGTGGCACCTCAGGAGGGGCCCACAGCGAGGAAGTAAACTGTTATTCGTCGGCGATGGTGGTAGCTAATTATGTTCCTTGCCACTACAATAGTATCTAAGCCGTGTAATGGGAACATCCACACTTTAGTGAATCGATGTGCAGCTTCAGAATACCATTC', 'T9': 'CAATGGAGCTCGCAATACAGAGTTTACCGCATCTTGCCCTAACTGACAAACTGTGATCGACCACAAGCCAAGCCATTGCCTCTTAGACACGCCGTTACAGTGATTATGAAAACTTTGCGGGGCATGGCTACGACTTGTTCAGCCACGTCCGAGGGCAGAAACCTATCCCCATTTGTATGTTCAGCTATCTTCTACCCATCCCCGGAGGTTAAGTAGGTTGTGAGATGCGGAAGAGGCTCTCGATCATCCCGTGGGACATCAACCTTTCCCTTGATAAAGCGTAGCCCAACAGGAGCACATCGGACCCCGCTCGGGTATGGCAGAGAGAACGCCTTCTGAATTGTGCTATCCTTCGACCTTATCAAAGCTTGCTACCAATAATTAGGATTATTGCCTTGCGACAGACCTCCTACTCACACTGCCTCACATTGAGCTAGTCAGTGAGCGATTAGCTTGACCCGCTCTCTAGGGTCGCGAGTACGTGAGCTAGGGCTCCGGACTGGGCTATATAGTCGAGTCTGATCTCGCCCCGACAACTGCAAACCTCAACTTTTTTAGATAACATGGTTAGCCGAAGTTGCAC'}
QI_SOURCE_PRIMER_PAIRS = {1: ('CCGGGAGTGAGCGCACGCGATATTGTAATATGTGTGTTTGTTTGG', 'TCGCGTGCGCTCACTCCCGGAGGAGCTTTGGACTTCTTCGCC'), 2: ('ATGTGTTGCATCGTCACAGGATCCGTCGAAACTAAGTTC', 'CCTGTGACGATGCAACACATAGGATCATGTAATTAGTTATGTCACGC'), 3: ('CGGATGATTGACCATATGGTTATTATTGTATGTTATAGTATTAGTTGCTTGG', 'ACCATATGGTCAATCATCCGAGGATTGAATTGAATTGAAATCGATAGATC'), 4: ('ATTCCCTCCGGATGGCAACACGAGAGCGGATCCATATTCTGTATATTTTATGGTACGTG', 'CCACAGGATCCGCTCTCGTGTTGCCATCCGGAGGGAATTCGCGCAATGATTGAATAGTC'), 5: ('CCACACTTGGTACAGCGACCTTTGTAATTAAAACTTAGATTAGATTGC', 'GGTCGCTGTACCAAGTGTGGAGGGGAGATTGATAAGACTTTTCTAG'), 6: ('TTCCCTCCGACCTAACTAGTCAATTCGGATCCATTATCTGTTATTTACTTGAATTTTTG', 'ACCATGGATCCGAATTGACTAGTTAGGTCGGAGGGAATTCACAGAAGACGGGAGACACTAG'), 7: ('CTAGACCCGGGCCTCTCATGTGTAAGTGCACGACACTAGTTATTGATATAGTGTTTAAGCG', 'GATTAACTAGTGTCGTGCACTTACACATGAGAGGCCCGGGAAACTTTTATGATATTTTGCAATAT'), 8: ('CCAATGAATTCCCTCAGCGAACCCTTCATCTTAAGGATCCTATTTTATTGTATTGATTGTTGTT', 'TTATTGGATCCTTAAGATGAAGGGTTCGCTGAGGGAATTCTCGAATTTACGTAGCCCAATC')}

_LITERATURE_SOURCE_AUDIT = None

def audit_published_construct_contexts(args):
    """Verify exact guide+PAM and flanks in primary construct/primer sequences.

    Output explicitly distinguishes fully installed constructs, primer-pair
    reconstruction, and targets lacking a sufficient published sequence.
    """
    global _LITERATURE_SOURCE_AUDIT
    if _LITERATURE_SOURCE_AUDIT is not None:
        return _LITERATURE_SOURCE_AUDIT
    import hashlib
    def rc(dna):
        return dna.translate(str.maketrans('ACGT','TGCA'))[::-1]
    def possible_windows(seq, guide, pam):
        ans=[]
        for orientation, oriented in (('+', seq), ('-', rc(seq))):
            for m in re.finditer(re.escape(guide+pam), oriented):
                p=m.start()
                if p>=4 and m.end()+3<=len(oriented):
                    ans.append((orientation,oriented[p-4:m.end()+3],p))
        return ans
    # Re-extract original source sequences when installed, but keep an embedded
    # copy to make the standard Run button self-contained and independently usable.
    published_dir=args.state
    bour=dict(BOURGEOIS_SOURCE_CONSTRUCTS);qi=dict(QI_SOURCE_PRIMER_PAIRS)
    source_names={k:'Bourgeois Table S4 (embedded transcription)' for k in bour}
    pp=os.path.join(published_dir,'sb8b00339_si_001.pdf')
    if os.path.isfile(pp):
        try:
            import subprocess
            x=subprocess.check_output(['pdftotext','-f','19','-l','20','-layout',pp,'-'],text=True)
            for n,k in enumerate(('T8','T10','T7','T9'),1):
                mark='Landing pad '+str(n)+' with '+k
                st=x.index(mark);en=x.find('Landing pad ',st+len(mark)) if n<4 else x.index('NCS from Argenome',st)
                candidate=''.join(re.findall(r'(?<![A-Za-z])[ACGT]{15,}(?![A-Za-z])',x[st:en]))
                if candidate != bour[k]:
                    raise ValueError('PDF does not reproduce embedded sequence '+k)
                source_names[k]='Bourgeois Table S4 (PDF verified)'
        except Exception as exc:
            print('[construct-audit] Bourgeois PDF check unavailable:',exc)
    qq=os.path.join(published_dir,'Qi et al. Expression Chassis-SI-1123020-FBB - clear.docx')
    qi_verified=False
    if os.path.isfile(qq):
        try:
            from docx import Document
            d=Document(qq)
            tbl=next(t for t in d.tables if any('M1-terminator-F' in r.cells[0].text for r in t.rows))
            r={row.cells[0].text.strip():row.cells[-1].text.strip().upper() for row in tbl.rows}
            for i in range(1,9):
                if (r['M%d-promoter-R'%i],r['M%d-terminator-F'%i]) != qi[i]:
                    raise ValueError('Qi primer sequences differ from embedded record M'+str(i))
            qi_verified=True
        except Exception as exc:
            print('[construct-audit] Qi DOCX check unavailable:',exc)
    rows=[]; contexts={}
    for i,guide in enumerate(BOURGEOIS_GUIDES,1):
        name='T'+str(i); seq=bour.get(name)
        matches=possible_windows(seq,guide,'CGG') if seq else []
        if len(matches)==1:
            strand,window,offset=matches[0]
            assert window[4:27] == guide+'CGG' and len(window)==30
            contexts[name]=window
            evidence='full landing-pad construct'; status='verified_actual_context'
        else:
            strand,window,offset='','',None
            evidence='23nt target only; full installed 30nt context not established'
            status='unavailable'
        rows.append(dict(paper='Bourgeois et al. 2018',target=name,protospacer=guide,pam='CGG',
           context_30nt=window,orientation=strand,offset_0based=offset,source='Table S4; '+source_names.get(name,'Table S6 target'),
           evidence=evidence,status=status,actual_context_Doench= float(calc_doench_score(window)) if window else '',
           source_sha256=hashlib.sha256(seq.encode()).hexdigest() if seq else ''))
    for i,guide in enumerate(QI_GUIDES,1):
        name='M'+str(i); promoter_r,terminator_f=qi[i]
        oriented_promoter=rc(promoter_r)
        # Both oligos must overlap the exact published protospacer; the
        # reverse primer provides upstream sequence, forward primer the PAM.
        left=possible_windows(oriented_promoter,guide,'AGG')
        right=possible_windows(terminator_f,guide,'AGG')
        lp=oriented_promoter.find(guide);rp=terminator_f.find(guide)
        assert lp>=4 and rp>=0,(name,'missing guide in primer pair')
        assert terminator_f[rp+20:rp+23]=='AGG',(name,'missing PAM in assembled linker')
        upstream=oriented_promoter[lp-4:lp]
        downstream=terminator_f[rp+23:rp+26]
        assert len(upstream)==4 and len(downstream)==3,(name,'incomplete flanks')
        window=upstream+guide+'AGG'+downstream
        # If both primers contain any of the same downstream or upstream
        # positions, require perfect overlap. This prevents silent misassembly.
        overlap_start=max(-lp,-rp)
        a=oriented_promoter[lp:];b=terminator_f[rp:]
        common=min(len(a),len(b))
        assert a[:min(common,26)] == b[:min(common,26)], (name,'guide/PAM/flank primer overlap disagrees')
        contexts[name]=window
        rows.append(dict(paper='Qi et al. 2021 PCR & Go',target=name,protospacer=guide,pam='AGG',
           context_30nt=window,orientation='+',offset_0based=lp,
           source='Supplementary Table S5 promoter-R reverse-complement + terminator-F'+(' (DOCX verified)' if qi_verified else ' (embedded transcription)'),
           evidence='overlapping promoter-R and terminator-F primer pair; reconstructed linker context',
           status='primer_pair_reconstructed_context',actual_context_Doench=float(calc_doench_score(window)),
           source_sha256=hashlib.sha256((promoter_r+'|'+terminator_f).encode()).hexdigest()))
    output=os.path.join(args.outdir,'bourgeois_qi_installed_context_audit.csv')
    with open(output,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    status_file=os.path.join(args.outdir,'bourgeois_qi_context_audit_methods.txt')
    with open(status_file,'w',encoding='utf-8') as f:
        f.write('Bourgeois: Table S4 full 583nt landing pads, T7-T10. T1-T6 have no full pad sequence established here; actual context NOT AVAILABLE.\n')
        f.write('Qi: Table S5 promoter-R and terminator-F oligos overlap at the synthetic guide and specify the adjacent AGG and 4+3 flanks. Scores are RECONSTRUCTED PRIMER-PAIR CONTEXTS; definitive integrated locus should be checked against a complete deposited construct if later available.\n')
        f.write('All scores are Doench Rule Set 1 model predictions; none measures observed cleavage or HDR.\n')
    print('\nPUBLISHED CONSTRUCT AUDIT: Bourgeois 4 verified full pads; Qi 8 primer-pair reconstructions; Bourgeois T1-T6 unavailable.')
    for r in rows:
        print(' ',r['paper'],r['target'],r['status'],r['context_30nt'] or 'NO VERIFIED CONTEXT',r['actual_context_Doench'])
    print('  ->', output)
    _LITERATURE_SOURCE_AUDIT=(contexts,rows)
    return _LITERATURE_SOURCE_AUDIT

def cmd_compare_literature(args):
    """Compute model-only literature comparisons and audited detailed output."""
    from collections import defaultdict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source_contexts, source_rows = audit_published_construct_contexts(args)
    sets=get_protospacers(args); scorer=get_scorer(args)
    rows=[]
    print('\n'+'='*90+'\nAUDITED PUBLISHED LANDING PAD BENCHMARK (MODEL-ONLY)\n'+'='*90)
    print('Published targets from direct tables/constructs; scores are MODEL PREDICTIONS, not cutting efficiencies.')
    for index,(paper,name,guide,pam,source,status,is_ours) in enumerate(LIT_GUIDES,1):
        assert len(guide)==20 and len(pam)==3 and pam[1:]=='GG',(paper,name,guide,pam)
        pred=scorer.both(guide,sets)
        optimal,ties,values=stage3_tune(guide,pam=pam,top_n=1)
        actual_context = INSTALLED_CONTEXT if is_ours else ROWE_ACTUAL_CONTEXTS.get(name, source_contexts.get(name, ""))
        actual=float(calc_doench_score(actual_context)) if actual_context else None
        r=dict(paper=paper,guide_name=name,source_provenance=source,sequence_validation=status,
             protospacer_20nt=guide,pam=pam,max_CFD_both_strands=float(pred['max_cfd_both']),
             worst_predicted_genomic_protospacer=pred['worst_both'],
             installed_context_Doench=actual,figure_Doench=(float(INSTALLED_DOENCH) if is_ours else float(values.max())),
             figure_Doench_basis=('installed 30-nt context' if is_ours else 'maximum hypothetical 30-nt context'),
             hypothetical_Doench_min=float(values.min()),
             hypothetical_Doench_median=float(np.median(values)),hypothetical_Doench_max=float(values.max()),
             optimal_hypothetical_context=optimal[0][0],actual_context_30nt=actual_context,actual_context_evidence=('installed verified' if is_ours else 'Rowe full construct' if name in ROWE_ACTUAL_CONTEXTS else next((r['status'] for r in source_rows if r['paper']==paper and r['target']==name),'unavailable')),passes_CFD=bool(pred['max_cfd_both']<=args.cfd),
             passes_both_in_best_case=bool(pred['max_cfd_both']<=args.cfd and values.max()>=args.doench))
        rows.append(r)
        print(f"\n[{index:02d}/{len(LIT_GUIDES)}] PAPER: {paper} | GUIDE: {name} | {source}")
        print(f"  {guide}+{pam}, validation {status}; CFD {r['max_CFD_both_strands']:.6f}; "
              f"Doench theoretical median {r['hypothetical_Doench_median']:.6f}, max {r['hypothetical_Doench_max']:.6f}; "
              f"actual {actual if actual is not None else 'NOT AVAILABLE'}")
        print('  CFD pass',r['passes_CFD'],'best-case joint pass',r['passes_both_in_best_case'])
        if paper.startswith('Hou '):
            print('  IMPORTANT: Wicket D2 is ALSO listed as a CAN1 targeting guide in Hou Table S4; a perfect genome match is expected, not proof of a computation error.')
        if paper.startswith('Qi '):
            print('  NOTE: Qi synthetic M-series guide, NOT its genomic MQ-series installation guide.')
    prefix='published_landing_pad_literature'
    with open(os.path.join(args.outdir,prefix+'_comparison.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    with open(os.path.join(args.outdir,prefix+'_exclusions.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['source','file','exclusion_reason']);w.writerows(LIT_EXCLUDED)
    print('\nEXCLUSIONS:')
    for name,src,reason in LIT_EXCLUDED:print(' ',name,'—',reason,'[',src,']')
    grouped=defaultdict(list)
    for r in rows:grouped[r['paper']].append(r)
    print('\nDESCRIPTIVE STATISTICS BY PUBLICATION (NOT INDEPENDENT REPLICATES)')
    summary=[]
    for paper,group in grouped.items():
        row=dict(paper=paper,n=len(group),median_CFD=float(np.median([r['max_CFD_both_strands'] for r in group])),
          median_max_hypothetical_Doench=float(np.median([r['hypothetical_Doench_max'] for r in group])),
          pass_both_bestcase=sum(r['passes_both_in_best_case'] for r in group))
        summary.append(row);print(' ',row)
    with open(os.path.join(args.outdir,prefix+'_by_study.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(summary[0]));w.writeheader();w.writerows(summary)
    report=os.path.join(args.outdir,prefix+'_methods_stats_limitations.txt')
    with open(report,'w',encoding='utf-8') as f:
        f.write('SOURCES: See source_provenance and sequence_validation columns of published_landing_pad_literature_comparison.csv.\n')
        f.write('DESIGN: purpose-selected published synthetic guides, with one installed guide designed by current software.\n')
        f.write('GENOME: native reference FASTA, both strands, all NGG adjacent candidate off-targets, max CFD. Does not score synthetic sites already inserted into engineered strains.\n')
        f.write('Doench: figure_Doench is the recorded installed 30-nt context prediction for This work and the hypothetical maximum of 16384 flank combinations for each published target. figure_Doench_basis states this per row. Hypothetical predictions are NOT measured activity.\n')
        f.write('STATISTICS: per-study descriptive counts/median. NO inferential p-values: nonrandom literature ascertainment, non-independent study guides, no biological replicates or known comparable actual contexts.\n')
        f.write('IMPORTANT NOVELTY: Baek et al. 2021 used random-sequence generator and gRNA design tools to design two synthetic targets: cannot claim first de-novo computational synthetic guide design.\n')
        f.write('SEQUENCE AUDIT: Bourgeois full 23-mers directly from Table S6; Rowe synthetic UnTS from plasmid dataset and PAM from cassette; Qi M-series from Table S6 and PAM from Table S5; Hou D2 from Table S4 and Fig S1/S5.\n')
        f.write('WICKET: D2 is also shown as CAN1-targeting in Hou Table S4. This explains a plausible CFD 1.0; examine the actual maximum-match location before claiming a unique off-target.\n')
        f.write('Other limitations: strain genomes, genome accessibility, Cas9 expression, donors, different guide models and validation endpoints differ. Model scores do NOT measure cleavage or HDR.\n')
    labels=[r['paper'].split(' et al.')[0]+' '+r['guide_name'] for r in rows]
    x=np.arange(len(rows))
    plots=[('A_CFD',[r['max_CFD_both_strands'] for r in rows],args.cfd,'Max predicted off-target CFD (lower is better)'),
           ('B_Doench_best_context',[r['figure_Doench'] for r in rows],args.doench,'Doench prediction: installed for this work; hypothetical maximum for publications (higher is better)')]
    for slug,vals,cutoff,ylab in plots:
        fig,ax=plt.subplots(figsize=(max(11,.64*len(rows)),5.8));ax.scatter(x,vals,s=48)
        ax.axhline(cutoff,linestyle='--',color='gray');ax.set_ylabel(ylab)
        ax.set_xticks(x,labels,rotation=72,ha='right',fontsize=8);fig.tight_layout()
        for ext in ['png']:fig.savefig(os.path.join(args.outdir,prefix+'_Figure_'+slug+'.'+ext),dpi=300)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6))
    for paper,g in grouped.items():ax.scatter([r['max_CFD_both_strands'] for r in g],[r['figure_Doench'] for r in g],s=50,label=paper)
    ax.axvline(args.cfd,color='gray',ls='--');ax.axhline(args.doench,color='gray',ls='--')
    ax.set_xlabel('Maximum CFD (lower better)');ax.set_ylabel('Best hypothetical Doench (higher better)')
    ax.legend(fontsize=8,frameon=False);fig.tight_layout()
    for ext in ['png']:fig.savefig(os.path.join(args.outdir,prefix+'_Figure_C_joint.'+ext),dpi=300)
    plt.close(fig)
    print('\nOutput CSVs, 3 figures (PNG), and methods report saved under',args.outdir)
    print('STATISTICAL CONCLUSION: descriptive comparison only, no valid population p-value.')
    print('Published papers represented:', len(grouped), '| guide records:', len(rows), '| exact sequence/PAM source is given per row.')
    cmd_audit(args)
    return rows


# --------------------------------------------------------------------------- #
# Separate manuscript export. The existing thesis and literature figures remain
# exactly as before; this routine NEVER writes into the original figure folder.
# --------------------------------------------------------------------------- #

def cmd_random_baseline(args):
    """Independent seed, unguided random 30mers with the same fixed CGG PAM.

    This measures *absolute selection yield*, NOT superiority to a different
    algorithm: the full search itself also begins with random sequence draws.
    Zero successes must be reported as zero observed with a Wilson upper bound.
    """
    import pandas as pd
    from math import sqrt
    output = os.path.join(args.publication_dir, 'baseline_random_sequence_summary.csv')
    detail = os.path.join(args.publication_dir, 'baseline_random_sequence_high_doench_hits.csv')
    reference = [_sha256(args.genome), _sha256(args.mm_scores), _sha256(args.pam_scores)]
    key = dict(seed=args.baseline_seed, n=args.baseline_n, doench=args.doench,
               cfd=args.cfd, sha256=reference)
    keyfile = os.path.join(args.publication_dir, 'baseline_run_identity.json')
    if not args.force and os.path.exists(output) and os.path.exists(keyfile):
        try:
            if json.load(open(keyfile)) == key:
                records = pd.read_csv(output).to_dict('records')
                print(f'[baseline] cached independent random baseline ({args.baseline_n:,} sequences)')
                return records
        except Exception:
            pass
    print(f'[baseline] independent uniform random 30-mer sample: {args.baseline_n:,}; seed {args.baseline_seed}')
    candidates = stage1_search(args.baseline_n, args.doench,
                              min(args.batch, 300000),
                              np.random.default_rng(args.baseline_seed), verbose=True)
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    hits = []
    for context, pred in candidates:
        guide = context[4:24]
        cfd, worst = scorer.max_cfd(guide, sets['both'], args.cfd)
        if cfd <= args.cfd:
            cfd, worst = scorer.max_cfd(guide, sets['both'], None)
        hits.append(dict(context_30nt=context, guide=guide, doench=pred,
                         max_CFD_both=cfd, worst_genomic_guide=worst,
                         joint_pass=cfd <= args.cfd))
    pd.DataFrame(hits, columns=['context_30nt','guide','doench','max_CFD_both','worst_genomic_guide','joint_pass']).to_csv(detail, index=False)
    n = args.baseline_n
    successes = sum(bool(x['joint_pass']) for x in hits)
    # Wilson interval (95%) on independent sampled sequences, not biological edits.
    z = 1.959963984540054
    phat = successes/n
    denom = 1+z*z/n
    center = (phat+z*z/(2*n))/denom
    margin = z*sqrt(phat*(1-phat)/n+z*z/(4*n*n))/denom
    summary = [dict(method='Independent random 30mers; CGG fixed; two sequential score filters',
                    sampled=n, high_doench=len(hits), joint_pass=successes,
                    estimated_joint_rate=phat, wilson95_lower=max(0.0,center-margin),
                    wilson95_upper=min(1,center+margin),
                    seed=args.baseline_seed, interpretation='Random-draw yield, not an alternative-algorithm benchmark')]
    pd.DataFrame(summary).to_csv(output,index=False)
    with open(keyfile,'w') as f: json.dump(key,f,indent=2)
    print('[baseline] %s/%s meet BOTH thresholds; Wilson 95%% %.6g–%.6g' % (successes,n,max(0.0,center-margin),min(1,center+margin)))
    print('[baseline] Important: main design also begins with random generation. Baseline quantifies yield, not superiority to another design method.')
    return summary


# CEN3-only manuscript: chromosome-loss analyses are reserved for the separate biological study.
# Native CEN3 PAM landscape is generated below.

def _reverse_complement(dna):
    return dna.translate(str.maketrans('ACGT','TGCA'))[::-1]

_SGD_LEX_ORDER = ('I','II','III','IV','IX','M','V','VI','VII','VIII',
                  'X','XI','XII','XIII','XIV','XV','XVI')
_SGD_LENGTHS = {'I':230218,'II':813184,'III':316620,'IV':1531933,
                'V':576874,'VI':270161,'VII':1090940,'VIII':562643,
                'IX':439888,'X':745751,'XI':666816,'XII':1078177,
                'XIII':924431,'XIV':784333,'XV':1091291,'XVI':948066,'M':85779}

def _sgd_chromosomes(genome_path):
    """Read individual SGD chromosomes directly; no concatenation or tail."""
    result = {}
    for header, sequence in _fasta_with_headers(genome_path):
        match = re.search(r'\[chromosome=([^\]]+)\]', header)
        if match:
            result[match.group(1)] = sequence
    if 'III' not in result:
        raise ValueError('SGD FASTA missing chromosome III')
    if result['III'][114384:114392] != 'GTCACATG':
        raise ValueError('CEN3 anchor mismatch in SGD chromosome III')
    return result


def _pam_window_analysis(chromseq, reference_start, reference_end, strand, element_sizes,
                         off_targets, scorer, locus):
    # Distances and coordinates are in chromosome III orientation.
    oriented=chromseq if strand=='+' else _reverse_complement(chromseq)
    N=len(chromseq)
    start=reference_start if strand=='+' else N-reference_end+1
    end=reference_end if strand=='+' else N-reference_start+1
    center=(start+end)//2
    lo=center-500;hi=lo+1000
    bounds={};k=start
    for element,size in zip(('CDEI','CDEII','CDEIII'),element_sizes):
        bounds[element]=(k,k+size-1);k+=size
    assert k-1==end
    rows=[]
    for p in range(max(5,lo-28),min(len(oriented)-27,hi+2)):
        w=oriented[p-1:p+22]
        if len(w)<23 or any(c not in 'ACGT' for c in w):continue
        for st,guide,pam,pam_start,cut,context in (
            ('+',w[:20],w[20:23],p+20,p+16,oriented[p-5:p+25]),
            ('-',_reverse_complement(w)[:20],_reverse_complement(w)[20:23],p,p+5,_reverse_complement(oriented[p-4:p+26]))):
            if not (lo<=cut<=hi and len(context)==30 and pam[1:]=='GG'):continue
            if len(guide)!=20:continue
            distances={e:max(a-cut,cut-b,0) for e,(a,b) in bounds.items()}
            # The genuine genomic locus is excluded from off-target evaluation.
            cfd,_=scorer.max_cfd(guide,off_targets,threshold=.20,exclude_self=True)
            score=calc_doench_score(context)
            rows.append(dict(locus=locus,cut_oriented=cut,cut_genomic=(cut if strand=='+' else N-cut+1),
                             strand_oriented=st,strand_genomic=(st if strand=='+' else ('-' if st=='+' else '+')),
                             pam_start_oriented=pam_start,protospacer=guide,pam=pam,context30=context,
                             doench=score,max_CFD_lower_bound=cfd,
                             dist_nearest_element=min(distances.values()),
                             pass_distance=min(distances.values())<=20,
                             pass_doench=score>=.5,pass_CFD=cfd<=.2))
    # Suppress duplicated enumeration if the loop geometry finds one twice.
    unique={(r['cut_oriented'],r['strand_oriented']):r for r in rows}
    rows=sorted(unique.values(),key=lambda d:d['cut_oriented'])
    return rows,bounds,(lo,hi),start,end

def _publication_pam_landscape(args, dest):
    """CEN3-only native NGG landscape, using SGD chromosome III."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.patches import Rectangle
    os.makedirs(dest, exist_ok=True)
    chroms = _sgd_chromosomes(args.genome)
    off = get_protospacers(args)['both']
    scorer = get_scorer(args)
    rows, bounds, window, start, end = _pam_window_analysis(
        chroms['III'], 114385, 114501, '+', (8, 84, 25), off, scorer, 'CEN3')
    print(f'[pam] CEN3: {len(rows)} native NGG sites in 1 kb window; '
          f'{sum(r["pass_distance"] and r["pass_doench"] and r["pass_CFD"] for r in rows)} pass all criteria')
    # Recreate the original thesis Fig. 4.3 visual grammar: in-plot CDE
    # leader labels, explicitly named + and - strands, and the CDEIII cut
    # callout. No external CDE legend is added.
    fig = plt.figure(figsize=(11.7, 8.5))
    fig.subplots_adjust(left=.285, right=.965, top=.915, bottom=.105)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.48, 1], hspace=.51)
    ax = fig.add_subplot(gs[0])
    counts = fig.add_subplot(gs[1])
    colors = {'CDEI': '#3d5a80', 'CDEII': '#98c1d9', 'CDEIII': '#ee6c4d'}
    centre = (start + end) // 2
    inventory_bp = window[1] - window[0]
    ax.plot([window[0], window[1]], [0, 0], color='.35', lw=1, zorder=1)
    for element, (left, right) in bounds.items():
        ax.add_patch(Rectangle((left, -.15), right-left+1, .30,
                               facecolor=colors[element], edgecolor='black',
                               lw=.7, zorder=3))
    # Original Figure 4.3 element names are text *inside Panel A*, each
    # connected to its actual CDE segment by a fine leader line.
    label_positions = (('CDEI', centre-130, 'right'),
                       ('CDEII', centre, 'center'),
                       ('CDEIII', centre+145, 'left'))
    for element, xpos, ha in label_positions:
        left, right = bounds[element]
        ax.annotate(element, xy=((left+right)/2, -.15),
                    xytext=(xpos, -.46), ha=ha, va='top', fontsize=11,
                    arrowprops=dict(arrowstyle='-', lw=.7, color='.45'), zorder=6)
    ax.plot([start, end], [.32, .32], color='black', lw=1.2)
    ax.text((start+end)/2, .38, f'CEN3, {end-start+1} bp', ha='center', fontsize=11)
    for r in rows:
        side = 1 if r['strand_oriented'] == '+' else -1
        ax.plot([r['cut_oriented']]*2,
                [side*.15, side*.26],
                color='#c1121f' if r['pass_distance'] else '.35',
                lw=1.6 if r['pass_distance'] else .7, zorder=4)
    # As in the original figure: label the strand rows at the left side.
    ax.text(window[0]-10, .21, '+ strand', fontsize=13,
            ha='right', va='center', color='.35', clip_on=False)
    ax.text(window[0]-10, -.21, '− strand', fontsize=13,
            ha='right', va='center', color='.35', clip_on=False)
    near_cde = [r for r in rows if r['pass_distance']]
    if near_cde:
        hit = min(near_cde, key=lambda r:(r['dist_nearest_element'],r['cut_oriented']))
        hit_y = .27 if hit['strand_oriented']=='+' else -.27
        # Original thesis wording/position, newly calculated SGD scores.
        ax.annotate('Cut site found within CDEIII,\n'
                    f'efficiency {hit["doench"]:.2f}, '
                    f'off-target {hit["max_CFD_lower_bound"]:.2f}',
                    xy=(hit['cut_oriented'], hit_y),
                    xytext=(centre+220, -.84), fontsize=12.5,
                    color='#c1121f', ha='center', va='top', linespacing=1.5,
                    arrowprops=dict(arrowstyle='-', lw=.9, color='#c1121f'), zorder=7)
    ax.set_xlim(window[0]-90, window[1])
    ax.set_ylim(-1.22, .56)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Chromosome III coordinate (bp)', fontsize=17)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.tick_params(axis='x', labelsize=16)
    # Figure 2 uses 29-pt panel letters on a 20-inch-wide canvas.
    # Scale for this 11.7-inch canvas so plain a/b (lowercase, per G3) have the same apparent size
    # when both publication figures are placed at equal manuscript width.
    panel_letter_size = 29 * (11.7 / 20.0)
    ax.set_title('a', loc='left',
                 fontsize=panel_letter_size, weight='normal', pad=14)
    # Same sequential filtering as the original, with current SGD results.
    labels = [f'PAMs within {inventory_bp:,} bp', 'Within 20 bp of CEN',
              'High Cut Efficiency', 'Low Off Target Score']
    vals = [len(rows), sum(r['pass_distance'] for r in rows),
            sum(r['pass_distance'] and r['pass_doench'] for r in rows),
            sum(r['pass_distance'] and r['pass_doench'] and r['pass_CFD'] for r in rows)]
    yy = np.arange(4)[::-1]
    counts.barh(yy, vals, height=.58, color='#7a7a7a', edgecolor='black', lw=.6)
    counts.set_yticks(yy, labels, fontsize=17)
    counts.set_xlim(0, max(vals+[1])*1.18)
    counts.set_xlabel('Number of sites', fontsize=17)
    counts.tick_params(axis='x', labelsize=12)
    # Match the ORIGINAL CEN3 thesis layout: move panel B's plotting area
    # rightwards until the left edge of its full y-tick labels aligns with
    # panel A's plotting left edge. Keep B itself at panel A's left edge.
    # This ensures the entire panel B (including labels) fits underneath A.
    for y,val in zip(yy,vals):
        counts.text(val+max(vals+[1])*.015, y, str(val), va='center', fontsize=12)
    counts.tick_params(axis='y', pad=2)
    fig.canvas.draw()
    pos_a, pos_b = ax.get_position(), counts.get_position()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    label_left = min(
        to_figure.transform(label.get_window_extent(renderer=renderer))[0, 0]
        for label in counts.get_yticklabels()
    )
    shift = pos_a.x0 - label_left
    shifted_left = pos_b.x0 + shift
    if shifted_left >= pos_a.x1:
        raise ValueError('Insufficient room to align panel B with panel A')
    counts.set_position([shifted_left, pos_b.y0,
                         pos_a.x1 - shifted_left, pos_b.height])
    # Place plain A/B at one common figure-coordinate left edge.
    panel_b = counts.get_position()
    fig.text(pos_a.x0, panel_b.y1 + .03 * panel_b.height,
             'b', fontsize=panel_letter_size, fontweight='normal',
             ha='left', va='bottom')
    fig.savefig(os.path.join(dest, 'Figure_01_CEN3_Native_PAM_Landscape.png'),
                dpi=300, bbox_inches='tight')
    # Vector copy for journal submission (G3 prefers vector charts).
    fig.savefig(os.path.join(dest, 'Figure_01_CEN3_Native_PAM_Landscape.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    with open(os.path.join(dest, 'CEN3_Native_PAM_Landscape_Sites.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(dest, 'CEN3_Native_PAM_Landscape_Summary.json'), 'w') as f:
        json.dump({'chromosome':'III','strand':'+','window_pam_cut_count':len(rows),
                   'nearby_cuts':vals[1], 'passed_all':vals[3],
                   'reference_start':start,'reference_end':end}, f, indent=2)
    print('[publication] Figure_01_CEN3_Native_PAM_Landscape (PNG)')

def cmd_publication_figures(args):
    """Write ordered publication panels, source data and captions, never fake outcomes."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    dest=args.publication_dir
    os.makedirs(dest, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
      'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
      'savefig.dpi':300, 'pdf.fonttype':42, 'axes.spines.top':False,
      'axes.spines.right':False})
    def save(fig, stem):
        for ext in ('png',):
            fig.savefig(os.path.join(dest,stem+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
        print('[publication] '+stem+' (PNG)')
    # Supplementary workflow: original concept, CEN3 application only.
    fig,ax=plt.subplots(figsize=(11,3.2));ax.set_xlim(0,11);ax.set_ylim(0,3);ax.axis('off')
    cards=[(0.3,'Problem','AT-rich CEN core\nlimited native NGG'),
           (3.05,'Generate','Random 30-nt sequences\nwith SpCas9 CGG PAM'),
           (5.8,'Filter + tune','Doench ≥ %.2f\nGenome CFD ≤ %.2f' % (args.doench,args.cfd)),
           (8.55,'Demonstrate','Precise CEN3 editing\nPCR + Sanger verification')]
    for x,head,subtitle in cards:
        ax.add_patch(FancyBboxPatch((x,0.6),2.3,1.72,boxstyle='round,pad=0.10',
                        facecolor='#EEF4F7',edgecolor='#456D7B',linewidth=1.1))
        ax.text(x+1.15,1.83,head,ha='center',va='center',fontsize=13,weight='bold')
        ax.text(x+1.15,1.18,subtitle,ha='center',va='center',fontsize=9.5)
        if x<8: ax.annotate('',xy=(x+2.75,1.46),xytext=(x+2.42,1.46),arrowprops=dict(arrowstyle='->',lw=1.5,color='#44616d'))
    save(fig,'Supplementary_Design_Rationale_and_Workflow')
    _publication_pam_landscape(args,dest)

    # Fig 2: retain the EXISTING thesis chart, copied as-is under manuscript order.
    thesis_name='Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.png'
    from shutil import copy2
    thesis_path=os.path.join(args.outdir,thesis_name)
    if os.path.isfile(thesis_path):
        # Retain original thesis PNG bytes, without producing a PDF.
        copy2(thesis_path,os.path.join(dest,'Figure_02_Search_Funnel_and_Native_Comparison.png'))
        print('[publication] Figure_02_Search_Funnel_and_Native_Comparison (original PNG bytes)')
    else:
        print('[publication] WARNING: thesis Figure 4.4 source PNG missing; cannot reproduce Figure 02.')

    # Supplementary random baseline; no misleading p-values.
    baseline=pd.read_csv(os.path.join(dest,'baseline_random_sequence_summary.csv')).iloc[0]
    all_runs=json.load(open(os.path.join(args.state,f'runs.sgd_{_reference_cache_tag(args)}.json')))
    runs=_matching_runs(all_runs,args)
    if not runs: raise ValueError('No eligible cached design runs for publication search plot')
    rates=np.array([r['stage2']/r['n_candidates'] for r in runs],float)
    randrate=float(baseline['estimated_joint_rate'])
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.8),gridspec_kw={'width_ratios':[1.12,1]})
    a,b=axes
    a.bar([0,1],[float(np.mean(rates))*1e6, randrate*1e6],color=['#537C8D','#9DA5AB'],width=.58)
    for k,rate in enumerate(rates): a.scatter([0],[rate*1e6],facecolors='none',edgecolors='black',s=30,zorder=3)
    a.set_xticks([0,1],['Five design runs\n(random generation + filters)','Independent\nrandom-draw baseline'])
    a.set_ylabel('Candidates meeting both filters per million')
    a.set_title('A',loc='left',fontsize=20,fontweight='bold')
    b.bar(['High Doench','Pass both'],[float(baseline['high_doench']),float(baseline['joint_pass'])],color=['#95B9C5','#537C8D'])
    b.set_ylabel('Count in independent baseline')
    b.set_title('B',loc='left',fontsize=20,fontweight='bold')
    b.text(.02,-.28,'Both arms use uniform random sequence generation;\nthis is a yield/reproducibility control, NOT\nan alternative-algorithm comparison.',transform=b.transAxes,fontsize=8,va='top')
    fig.tight_layout(w_pad=3); save(fig,'Supplementary_Independent_Random_Baseline')
    # Main Figure 03: model-only benchmark from output CSV.
    comparison=os.path.join(args.outdir,'published_landing_pad_literature_comparison.csv')
    if not os.path.isfile(comparison):
        opts=[x for x in os.listdir(args.outdir) if 'published' in x.lower() and x.endswith('.csv')]
        print('[publication] available comparison CSVs:',opts)
        raise FileNotFoundError('Expected published landing-pad per-guide CSV missing: '+comparison)
    dat=pd.read_csv(comparison)
    x=dat['max_CFD_both_strands'].to_numpy(float)
    y=dat['figure_Doench'].to_numpy(float)
    fig,ax=plt.subplots(figsize=(8.9,5.5))
    papers=list(dict.fromkeys(dat['paper'].astype(str)))
    pastel_map={
        'This work':'#F4A261',
        'Finnigan & Thorner 2016 mCAL':'#F6BD60',
        'Hou et al. 2018 Wicket':'#84A59D',
        'Baek et al. 2021 SGM':'#F28482',
        'Bourgeois et al. 2018':'#CDB4DB',
        'Rowe et al. 2020':'#B8C0E0',
        'Qi et al. 2021 PCR & Go':'#FFAFCC'
    }
    fallback=['#CDB4DB','#AEC6CF','#FFD6A5','#BDE0FE','#A8DADC','#F6BD60','#F5CAC3']
    for i,paper in enumerate(papers):
        sub=dat[dat['paper']==paper]
        is_work=str(paper).lower()=='this work'
        colour=pastel_map.get(paper,fallback[i % len(fallback)])
        ax.scatter(sub['max_CFD_both_strands'],sub['figure_Doench'],
             label=paper,s=140 if is_work else 78,marker='X' if is_work else 'o',
             edgecolors='black',linewidths=.9,facecolors=colour,color=colour,
             zorder=6 if is_work else 3)
    ax.axvline(args.cfd,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
    ax.axhline(args.doench,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
    ax.set_xlim(0,1.02)
    ax.set_ylim(0,1.03)
    ax.set_xlabel('Maximum native-genome CFD (lower is better)', fontsize=13)
    ax.set_ylabel('Predicted Doench score\n(higher is better)', fontsize=13, labelpad=11)
    # ax.set_title('Computationally predicted properties of published targets',loc='left',fontsize=14)
    ax.tick_params(axis='both', labelsize=12, width=1.2, length=5)
    ax.spines['left'].set_position(('outward', 4))
    ax.spines['bottom'].set_position(('outward', 4))
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    leg=ax.legend(loc='lower right',fontsize=8,frameon=True,ncol=2,borderpad=.6,handletextpad=.6,columnspacing=1.0)
    leg.get_frame().set_facecolor('white')
    leg.get_frame().set_edgecolor('#B0B0B0')
    leg.get_frame().set_linewidth(.8)
    fig.subplots_adjust(left=.24, right=.98, bottom=.17, top=.91)
    save(fig,'Figure_03_Published_Guide_Benchmark')

    # The functional chromosome-loss study is deliberately excluded from this
    # compact CEN3 methods paper; no Figure 05 or Figure 06 is produced.
    manifest = [
        ('Figure 01', 'CEN3 native PAM landscape', 'Chromosome III, natural targeting limitations'),
        ('Supplementary workflow', 'Design rationale and workflow', 'Conceptual schematic; CEN3 only'),
        ('Figure 02', 'Search funnel and genome-wide natural-guide comparison',
         'Preserved thesis Figure 4.4 plotting design, with SGD reference scores'),
        ('Supplementary random baseline', 'Independent random candidate yield',
         'Not a competing algorithm; descriptive reproducibility control'),
        ('Figure 03', 'Published synthetic guide comparison',
         'Model-only comparisons; no experimental editing efficiency inferred')]
    with open(os.path.join(dest, 'FIGURE_ORDER_AND_CAPTIONS.txt'),'w') as f:
        f.write('CEN3 METHODS PAPER — FIGURES AND LIMITATIONS\n\n')
        for no,title,note in manifest:
            f.write(f'{no}: {title}\n  {note}\n\n')
        f.write('PCR/Sanger evidence must be supplied as original experimental data before submission.\n')
        f.write('CEN3 missegregation, temperature-dependent effects, and bet-hedging are reserved for the later biological study.\n')
    print('[publication] Ordered manuscript graphics and figure manifest: '+dest)


def _report_append_data(args):
    """Append machine-readable audits and comparison tables to the single log."""
    import glob
    print('\n'+'='*78)
    print('APPENDIX: COMPLETE MACHINE-READABLE RESULTS AND AUDITS')
    print('='*78)
    for directory in (args.outdir, args.publication_dir):
        for path in sorted(glob.glob(os.path.join(directory, '*'))):
            if not path.endswith(('.csv', '.json', '.txt')):
                continue
            # Avoid duplicating the log, and avoid long redundant candidate dumps.
            if os.path.basename(path).startswith('run_output_'):
                continue
            print(f'\n--- {os.path.basename(path)} ---')
            with open(path, encoding='utf-8', errors='replace') as f:
                print(f.read())




# ===== SMALL-PAPER SEARCH-BUDGET SUMMARY (no additional sequence search) =====
def summarise_search_budget_csv(checkpoint_csv, output_dir):
    """Report selected existing checkpoints; no genome/scoring files or rerun needed.

    Cumulative budgets concatenate five independent 200M runs. Consequently,
    comparisons are descriptive and are NOT independent replicate tests.
    """
    import csv
    from pathlib import Path
    src = Path(checkpoint_csv)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    with src.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Checkpoint CSV is empty: ' + str(src))
    required = ('cumulative_n', 'best_doench_joint', 'lowest_CFD_joint',
                'best_balanced', 'stage1', 'stage2', 'replicate')
    missing = set(required) - set(rows[0])
    if missing:
        raise ValueError('Checkpoint CSV is missing: '+', '.join(sorted(missing)))
    def number(v):
        return float(v) if v not in ('', None, 'None', 'nan') else None
    points = sorted((dict(n=int(r['cumulative_n']),
                          replicates=int(r['replicate']),
                          doench=number(r['best_doench_joint']),
                          cfd=number(r['lowest_CFD_joint']),
                          balanced=number(r['best_balanced']),
                          stage1=int(r['stage1']), stage2=int(r['stage2']))
                     for r in rows), key=lambda r:r['n'])
    if len({r['n'] for r in points}) != len(points):
        raise ValueError('Duplicate cumulative search checkpoints')
    targets = (1_000_000, 10_000_000, 100_000_000, 200_000_000,
               500_000_000, 1_000_000_000)
    selected=[]
    for budget in targets:
        eligible=[r for r in points if r['n']<=budget]
        if eligible:
            chosen=eligible[-1]
            selected.append(dict(requested_budget=budget, actual_checkpoint=chosen['n'],
                                 **{k:chosen[k] for k in ('doench','cfd','balanced','stage1','stage2')}))
    with (dst/'Search_Budget_Key_Checkpoints.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['requested_budget','actual_checkpoint',
             'doench','cfd','balanced','stage1','stage2'])
        writer.writeheader();writer.writerows(selected)
    end=points[-1]
    def fmt(v): return 'not observed' if v is None else f'{v:.4f}'
    def checkpoint(b):
        a=[r for r in points if r['n']<=b]
        return a[-1] if a else None
    at200=checkpoint(200_000_000)
    at1m=checkpoint(1_000_000)
    boundary_note = ('The 200-million checkpoint ends the first independent run; '
                     'the cumulative 1-billion curve then appends four further independent searches. '
                     'These checkpoints are not independent biological or computational replicates.')
    limitations = ('The best Doench score and lowest CFD score may belong to DIFFERENT guides. '
                   'The balanced score, when present, assesses both predictions for the SAME guide; '
                   'it is an arbitrary, model-only normalised geometric mean and not observed editing efficiency. '
                   'CFD is a predicted off-target score, not a measured cleavage rate. '
                   'The final search size reflects a practical computational budget, not a global optimum.')
    summary=[
        'SMALL-PAPER COMPUTATIONAL FINDINGS — FROM SAVED CHECKPOINTS ONLY',
        'Checkpoint source: '+str(src),
        f"Final budget: {end['n']:,} sequences across {end['replicates']} seeded search run(s).",
        f"Final joint passes: {end['stage2']:,}; Doench passes: {end['stage1']:,}.",
        f"Best Doench among joint passers: {fmt(end['doench'])}.",
        f"Lowest maximum native-genome CFD among joint passers: {fmt(end['cfd'])}.",
        f"Best within-guide balanced model score: {fmt(end['balanced'])}.",
        boundary_note, limitations,
    ]
    if at200 and at200['n']==200_000_000:
        summary += [f"At 200M: Doench {fmt(at200['doench'])}; CFD {fmt(at200['cfd'])}; balanced {fmt(at200['balanced'])}."]
        if end['n']>at200['n'] and end['cfd'] is not None and at200['cfd'] is not None:
            summary += [f"Observed fall in best CFD from 200M to final budget: {at200['cfd']-end['cfd']:.4f} (model-score units)."]
    if at1m: summary += [f"First checkpoint at or below 1M: {at1m['n']:,} candidates; joint-pass count {at1m['stage2']:,}."]
    (dst/'Search_Budget_Analysis_For_Paper.txt').write_text('\n\n'.join(summary)+'\n',encoding='utf-8')
    manuscript=(
       'RESULTS (fill the numeric fields from Search_Budget_Key_Checkpoints.csv):\n'
       f"Across five seeded searches, {end['n']:,} candidate 30-nt contexts were evaluated "
       'using a fixed CGG PAM. Candidates were screened for predicted Doench Rule Set 1 '
       'activity (≥0.98) and maximum native-genome CFD score (≤0.20) on both DNA strands. '
       'As the cumulative search budget increased, the highest Doench score among jointly passing '
       'candidates increased, whereas the minimum CFD score decreased (Figure X). '
       'The on-target score showed diminishing improvements at larger budgets, while the lowest '
       'off-target score continued to decrease. The maximum Doench and minimum CFD trajectories '
       'may correspond to different guides; neither represents measured activity. '
       'One billion sequences was a computationally practical stopping point, not an established optimum.\n\n'
       'FIGURE CAPTION:\n'
       'Figure X. Effect of cumulative search budget on predicted guide properties. '
       'Across five independent seeded searches of 200 million candidate contexts each, '
       'the best Doench score (left axis; higher is better) and lowest maximum '
       'both-strand native-genome CFD score (right axis; lower is better) were tracked '
       'among candidates meeting both predefined filters (Doench ≥0.98; CFD ≤0.20). '
       'These trajectories represent separate per-metric optima that need not correspond '
       'to the same guide. Results are computational predictions, not measured cutting '
       'or editing efficiency. The one-billion-candidate limit reflects the search budget.\n\n'
       'DISCUSSION:\n'
       'A larger search budget expanded the set of candidates meeting both model-defined '
       'criteria and improved the best attained predicted specificity. The gains must be '
       'balanced against computational cost. The search does not establish that one '
       'billion sequences are necessary or universally optimal; smaller searches may '
       'already identify guides passing the design thresholds.\n')
    (dst/'Search_Budget_Paste_Into_Manuscript.txt').write_text(manuscript,encoding='utf-8')
    print('[search-budget] Existing checkpoint summary and paste-ready text:',dst)
    return selected


# ===== ADDITIVE SEARCH-SCALE ANALYSIS (original code above preserved) =====
def run_search_scale_added(args):
    #!/usr/bin/env python3
    """ADDITIVE Cas9 search-scale analysis. Run using the green PyCharm Run button.

    Self-contained: uses the Doench/CFD functions in THIS running program.
    The main search and its reference/scoring functions are unchanged.

    Five independent, seeded streams of up to 200 million each. A full fresh
    one-billion-candidate genome-wide CFD analysis is computationally intensive.
    Progress is checkpointed after each sampling checkpoint. Rerun to resume.

    Outputs go exclusively to a Search_Scale_Analysis folder inside the
    publication-figures directory (--publication-dir), which itself defaults to a
    folder beside this script. Nothing is written outside the repository.

    Figures: cumulative filter survivors; best Doench; best specificity; best
    balanced feasible quality; runtime; diminishing returns. CSV, state, and
    scientific report also saved there. Existing figure files are untouched.
    """
    import os, sys, json, math, time, csv
    from pathlib import Path
    import numpy as np

    HERE = Path(__file__).resolve().parent
    # Output goes under the run's publication-figures directory, which the caller
    # sets with --publication-dir and which defaults to a folder beside this
    # script. No absolute developer paths.
    FIG_PARENT = Path(args.publication_dir).resolve()
    OUT = FIG_PARENT / 'Search_Scale_Analysis'
    # To run just a pilot (and assess practical speed), set this to 1_000_000.
    MAX_CANDIDATES = 1_000_000_000
    N_REPLICATES = 5  # the validated five independent 200-million streams; configurable
    PER_REPLICATE = MAX_CANDIDATES // N_REPLICATES
    MAX_BATCH = 2_000_000  # Original thesis maximum, attained at 200M per run
    # At every size checkpoint, the generation batch is ceil(size / 100).
    CHECKPOINTS_LOCAL = sorted(set([1,10,100,1000,10_000,100_000,250_000,500_000,1_000_000] + list(range(2_000_000,200_000_001,2_000_000))))
    # The batch size scales with the current per-run checkpoint; the first tiny
    # checkpoints use at least one candidate per batch. At 200M it reaches 2M.
    # Checkpoint results are observations along a continuous independent run, not extra trials.
    ENABLE_EXTRA_REPLICATES = False  # turn on to add five more full 200m replicates (about two extra hours)
    BATCH_PILOT_CANDIDATES = 2_000_000  # same input candidates per measurement; cached afterwards
    BATCH_REPEATS = 3
    BATCH_COUNTS = [1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000,50000,100000,200000,500000,1000000]
    # A 1m-batch configuration has just 1,000 candidates per batch, which is inefficient but measurable on a pilot.
    # Full billion-run for EVERY batch configuration is intentionally not the default: 19 billion evaluations per replicate.
    FULL_BILLION_BATCH_SWEEP = False
    DOENCH_THRESHOLD = 0.98
    CFD_THRESHOLD = 0.20
    SEEDS = [1,2,3,4,5]
    # Quality is a descriptive, declared balanced utility in the feasible region:
    # geometric mean of (Doench-0.98)/0.02 and (0.20-CFD)/0.20. No biological calibration.

    def locate():
        # Use precisely the same loaded Python module, genome and score tables
        # as cmd_search(), rather than importing another version from disk.
        mod = sys.modules[__name__]
        rdir = Path(args.state).resolve()
        required = (args.genome, args.mm_scores, args.pam_scores)
        missing = [str(path) for path in required if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError('Missing current run inputs: ' + ', '.join(missing))
        if Path(args.genome).name != 'SGD_chromosomes.fna':
            raise ValueError('Search-size sweep requires SGD_chromosomes.fna, matching the thesis analysis.')
        _scoring_reference_records(args)  # reject non-chromosome-separated FASTA
        return mod, rdir, Path(__file__).resolve()

    def quality(d,c):
        return math.sqrt(max(0,(d-DOENCH_THRESHOLD)/(.02))*max(0,(CFD_THRESHOLD-c)/(.20)))

    def best_record():
        return {'n':0,'stage1':0,'stage2':0,'best_doench_stage1':None,'best_doench_joint':None,
                'lowest_CFD_joint':None,'best_balanced':None,'best_balanced_guide':'',
                'best_balanced_doench':None,'best_balanced_CFD':None,
                'elapsed_search_sec':0.0,'elapsed_cfd_sec':0.0}

    def batch_for_search_size(search_size):
        """One hundred batches per standalone per-run search budget (rounded up)."""
        return max(1, min(MAX_BATCH, (int(search_size) + 99) // 100))

    def process_to(mod,score_set,scorer,seed,goal,rec,rng):
        """Original two-stage pipeline within each search-size interval.

        Stage 1 generates/scans 30mers in ceil(goal / 100)-candidate batches,
        and retains and ranks the Doench passers. Only after finishing the
        interval does Stage 2 screen those passers against both-strand CFD.
        Intervals partition a seed's single continuous RNG stream; checkpoint
        boundaries are not independent runs and never reset the RNG.
        """
        start_time=time.perf_counter()
        hits=[]
        n_batches=0
        current_batch = batch_for_search_size(goal)
        while rec['n']<goal:
            m=min(current_batch, goal-rec['n'])
            ctx=rng.integers(0,4,size=(m,mod.CONTEXT_LEN),dtype=np.uint8)
            ctx[:,24]=1;ctx[:,25]=2;ctx[:,26]=2
            scores=mod.calc_doench_vec(ctx)
            prev=rec['best_doench_stage1']
            score_max=float(scores.max())
            rec['best_doench_stage1']=max(score_max,prev if prev is not None else 0)
            kept=np.flatnonzero(scores>=DOENCH_THRESHOLD)
            rec['stage1']+=int(len(kept))
            for j in kept:
                hits.append((mod.decode(ctx[j]),float(scores[j])))
            rec['n']+=m
            n_batches+=1
            del ctx,scores
        # Mirror cmd_search: screen in descending Doench order, after stage 1.
        hits.sort(key=lambda item:item[1],reverse=True)
        for context,d in hits:
            guide=context[4:24]
            ts=time.perf_counter()
            c,_=scorer.max_cfd(guide,score_set,CFD_THRESHOLD)
            rec['elapsed_cfd_sec']+=time.perf_counter()-ts
            if c>CFD_THRESHOLD:
                continue
            rec['stage2']+=1
            rec['best_doench_joint']=max(d,rec['best_doench_joint'] if rec['best_doench_joint'] is not None else 0)
            rec['lowest_CFD_joint']=min(c,rec['lowest_CFD_joint'] if rec['lowest_CFD_joint'] is not None else 1)
            q=quality(d,c)
            if rec['best_balanced'] is None or q>rec['best_balanced']:
                rec['best_balanced']=q
                rec['best_balanced_guide']=guide
                rec['best_balanced_doench']=d
                rec['best_balanced_CFD']=c
        rec['elapsed_search_sec']+=time.perf_counter()-start_time
        return rec

    def fmt(v,precision=5): return 'n/a' if v is None else f'{v:.{precision}f}'

    def knee(rows, metric):
        """First sample size reaching >=95% of final attained optimum and staying there.
        A fixed 95% convention, not a statistically proven global optimum.
        """
        final=rows[-1].get(metric)
        if final is None or final<=0:return None
        for r in rows:
            if r[metric] is not None and r[metric]>=.95*final:return r['cumulative_n']
        return None

    def plot(rows):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
            'font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':11,
            'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
        pale=['#A9BBD3','#E9AFB7','#AED6C1','#C5B4DA','#E8C99C']
        x=np.array([r['cumulative_n'] for r in rows],float)
        def save(stem,fn):
            fig,ax=plt.subplots(figsize=(9.3,5.9));fn(ax)
            ax.set_xscale('symlog',linthresh=100,base=10)
            ax.set_xlim(left=0)
            from matplotlib.ticker import FuncFormatter, FixedLocator
            ticks=[0,1,10,100,1000,10000,100000,1000000,10000000,100000000,1000000000]
            ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if t<=max(x)*1.01]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if v==0 else f'$10^{{{int(round(math.log10(v)))}}}$'))
            ax.set_xlabel('Cumulative randomly generated candidate sequences')
            ax.spines['left'].set_position(('outward',6));ax.spines['bottom'].set_position(('outward',6));ax.grid(False)
            ax.tick_params(width=1.1,length=5)
            fig.subplots_adjust(left=.16,right=.97,bottom=.18,top=.95)
            fig.savefig(OUT/(stem+'.png'),dpi=300,bbox_inches='tight')
            plt.close(fig)
        def survivors(ax):
            ax.plot(x,[r['stage1'] for r in rows],'-',color=pale[1],lw=2.6,label='Pass Doench ≥ 0.98')
            ax.plot(x,[r['stage2'] for r in rows],'-',color=pale[2],lw=2.6,label='Pass Doench + CFD ≤ 0.20')
            ax.set_ylabel('Cumulative passing sequences');ax.legend(frameon=False)
        save('01_Cumulative_Filter_Passes',survivors)
        def metric(stem,key,ylabel,colour):
            def f(ax):
                yy=np.array([r[key] if r[key] is not None else np.nan for r in rows])
                ax.plot(x,yy,'-',color=colour,lw=2.6)
                ax.set_ylabel(ylabel)
            save(stem,f)
        metric('02_Best_On_Target_After_Both_Filters','best_doench_joint','Best passing-guide Doench score',pale[1])
        def off(ax):
            y=[r['lowest_CFD_joint'] if r['lowest_CFD_joint'] is not None else np.nan for r in rows]
            ax.plot(x,y,'-',lw=2.6,color=pale[2]);ax.set_ylabel('Lowest CFD among jointly passing guides')
        save('03_Best_Off_Target_After_Both_Filters',off)
        metric('04_Balanced_Quality','best_balanced','Best balanced model-only quality (0–1)',pale[3])
        def runtime(ax):
            ax.plot(x,[r['elapsed_search_sec']/3600 for r in rows],'-',color=pale[4],lw=2.8)
            ax.set_ylabel('Accumulated wall-clock processing time (hours)')
        save('05_Computation_Time',runtime)
        def diminishing(ax):
            q=np.array([r['best_balanced'] if r['best_balanced'] is not None else np.nan for r in rows])
            ax.plot(x,q,'-',lw=2.5,color=pale[3],label='Best balanced feasible quality')
            if np.isfinite(q[-1]) and q[-1]>0:
                ax.axhline(.95*q[-1],ls='--',lw=1.5,color='.45',label='95% of final attained best')
                cp=knee(rows,'best_balanced')
                if cp:ax.axvline(cp,ls=':',lw=1.3,color='.55',label='First attainment')
            ax.set_ylabel('Best balanced model-only quality (0–1)');ax.legend(frameon=False,loc='lower right')
        save('06_Diminishing_Returns',diminishing)

    def batch_benchmark(mod, rdir, output_dir):
        """Benchmarks chunk-size overhead on an equal fixed workload. Does NOT claim
        to have rerun one billion for each setting. Uses numpy generation and
        Doench screening only, because CFD is per filtered candidate independent
        of generation chunk size. Produces measured AND estimated values.
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from statistics import median
        import csv
        cache_file=rdir/'SEARCH_SCALE_BATCH_BENCHMARK_v2.json'
        identity={'pilot_n':BATCH_PILOT_CANDIDATES,'repeats':BATCH_REPEATS,
                  'batch_counts':BATCH_COUNTS,'numpy':np.__version__,
                  'genome_sha256':mod._sha256(args.genome)}
        if cache_file.exists():
            payload=json.loads(cache_file.read_text())
            if payload.get('identity')==identity:
                data=payload['data'];print('[batch] loaded cached timings from',cache_file)
            else: data=None
        else:data=None
        if data is None:
            data=[]
            for count in BATCH_COUNTS:
                # Requested count is number of processing batches per billion.
                chunk=max(1,math.ceil(1_000_000_000/count))
                timings=[];peaks=[]
                for repeat in range(BATCH_REPEATS):
                    rng=np.random.default_rng(8100+repeat)
                    t0=time.perf_counter();done=0;passed=0
                    while done<BATCH_PILOT_CANDIDATES:
                        m=min(chunk,BATCH_PILOT_CANDIDATES-done)
                        a=rng.integers(0,4,size=(m,30),dtype=np.uint8)
                        a[:,24:27]=[1,2,2]
                        z=mod.calc_doench_vec(a)
                        passed+=int(np.count_nonzero(z>=DOENCH_THRESHOLD))
                        done+=m
                    timings.append(time.perf_counter()-t0)
                    peaks.append(chunk*30/1e6) # input array only; model also allocates temporaries
                data.append({'number_of_batches_per_billion':count,'candidate_batch_size':chunk,
                     'pilot_candidates':BATCH_PILOT_CANDIDATES,'measured_stage1_sec':median(timings),
                     'measured_stage1_min_sec':min(timings),'measured_stage1_max_sec':max(timings),
                     'projected_stage1_hours_per_billion':median(timings)*(1_000_000_000/BATCH_PILOT_CANDIDATES)/3600,
                     'input_array_MB':chunk*30/1e6,
                     'note':'Billion timing is LINEAR PROJECTION of stage-1-only fixed pilot; not an observed billion run. CFD not included.'})
                print(f'[batch] {count:>7,} batches/billion, {chunk:>10,} candidates/batch, pilot {median(timings):.3f}s',flush=True)
            cache_file.write_text(json.dumps({'identity':identity,'data':data},indent=2))
        with (output_dir/'batch_size_benchmark.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        return data

    def combined_plots(rows, batches, state):
        """Figure 07 and 07C: jointly passing score trajectories."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator, LogFormatterMathtext

        x = np.asarray([r['cumulative_n'] for r in rows], dtype=float)
        on = np.asarray([r['best_doench_joint'] if r['best_doench_joint'] is not None
                         else np.nan for r in rows], dtype=float)
        off = np.asarray([r['lowest_CFD_joint'] if r['lowest_CFD_joint'] is not None
                          else np.nan for r in rows], dtype=float)
        bal = np.asarray([r['best_balanced'] if r['best_balanced'] is not None
                          else np.nan for r in rows], dtype=float)
        valid = np.isfinite(on) & np.isfinite(off)
        if not np.any(valid):
            print('[figure 07] No jointly passing guides; skipping quality plot.')
        else:
            # Figure 07: on-target and off-target only, no dotted 200M line.
            fig, left = plt.subplots(figsize=(10.2, 6.2))
            fig.subplots_adjust(left=.15, right=.85, bottom=.18, top=.96)
            right = left.twinx()
            pink, green = '#B85C79', '#3F937F'
            h1, = left.plot(x, on, '-', color=pink, lw=2.6,
                            label='Best on-target (Doench)')
            h2, = right.plot(x, off, '-', color=green, lw=2.6,
                             label='Best off-target (CFD)')
            left.set_ylim(0.97, 1.00)
            right.set_ylim(0.07, 0.20)
            left.set_ylabel('Best on-target (Doench; higher better)')
            right.set_ylabel('Best off-target (CFD; lower better)')
            left.tick_params(axis='y', colors='black')
            right.tick_params(axis='y', colors='black')
            left.spines['left'].set_position(('outward', 6))
            left.spines['bottom'].set_position(('outward', 6))
            left.spines['top'].set_visible(False)
            left.spines['right'].set_visible(False)
            right.spines['top'].set_visible(False)
            right.spines['left'].set_visible(False)
            right.spines['bottom'].set_visible(False)
            right.spines['right'].set_position(('outward', 6))
            left.grid(False)
            right.grid(False)
            left.set_xscale('log', base=10)
            left.set_xlim(1e4, MAX_CANDIDATES)
            left.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
            left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
            left.set_xlabel('Number of candidates searched')
            left.legend([h1,h2], [h1.get_label(),h2.get_label()],
                        loc='upper left', frameon=False)
            fig.savefig(OUT/'07_Search_Budget_On_Target_and_Off_Target.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

            # Figure 07C: add the best overall jointly feasible guide-quality curve.
            fig, left = plt.subplots(figsize=(10.8, 6.2))
            fig.subplots_adjust(left=.15, right=.88, bottom=.18, top=.96)
            right = left.twinx()
            extra = left.twinx()
            extra.spines['right'].set_position(('outward', 52))
            pink, green, dark = '#B85C79', '#3F937F', '#444444'
            h1, = left.plot(x, on, '-', color=pink, lw=2.6,
                            label='Best on-target (Doench)')
            h2, = right.plot(x, off, '-', color=green, lw=2.6,
                             label='Best off-target (CFD)')
            h3, = extra.plot(x, bal, '-', color=dark, lw=2.4,
                             label='Best overall jointly feasible guide')
            left.set_ylim(0.97, 1.00)
            right.set_ylim(0.07, 0.20)
            finite_bal = bal[np.isfinite(bal)]
            if finite_bal.size:
                lo = max(0.0, float(finite_bal.min()) - 0.02)
                hi = min(1.0, float(finite_bal.max()) + 0.02)
                if hi <= lo:
                    hi = min(1.0, lo + 0.1)
                extra.set_ylim(lo, hi)
            else:
                extra.set_ylim(0.0, 1.0)
            left.set_ylabel('Best on-target (Doench; higher better)')
            right.set_ylabel('Best off-target (CFD; lower better)')
            extra.set_ylabel('Best overall jointly feasible guide (balanced quality)')
            for ax in (left, right, extra):
                ax.tick_params(axis='y', colors='black')
                ax.grid(False)
            left.spines['left'].set_position(('outward', 6))
            left.spines['bottom'].set_position(('outward', 6))
            left.spines['top'].set_visible(False)
            left.spines['right'].set_visible(False)
            right.spines['top'].set_visible(False)
            right.spines['left'].set_visible(False)
            right.spines['bottom'].set_visible(False)
            right.spines['right'].set_position(('outward', 6))
            extra.spines['top'].set_visible(False)
            extra.spines['left'].set_visible(False)
            extra.spines['bottom'].set_visible(False)
            left.set_xscale('log', base=10)
            left.set_xlim(1e4, MAX_CANDIDATES)
            left.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
            left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
            left.set_xlabel('Number of candidates searched')
            left.legend([h1,h2,h3],
                        [h1.get_label(),h2.get_label(),h3.get_label()],
                        loc='upper left', frameon=False)
            fig.savefig(OUT/'07C_Search_Budget_With_Best_Overall_Guide.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

        # Keep the separate batch-overhead figure; Figure 07 has no batch panel.
        xx = np.asarray([r['number_of_batches_per_billion'] for r in batches], float)
        yy = np.asarray([r['projected_stage1_hours_per_billion'] for r in batches], float)
        f, z = plt.subplots(figsize=(9.3, 5.7))
        z.plot(xx, yy, color='#B9A8D4', lw=2.4)
        z.set_xscale('symlog', linthresh=1, base=10)
        z.set_xlim(0, 1e6)
        z.set_xlabel('Number of batches per billion')
        z.set_ylabel('Projected stage-1 runtime (hours)')
        z.spines['top'].set_visible(False)
        z.spines['right'].set_visible(False)
        f.tight_layout()
        f.savefig(OUT/'08_Batch_Size_Runtime_Benchmark.png', dpi=300)
        plt.close(f)


    def unfiltered_early_figure(mod, sets, scorer, rdir, hashes):
        """Separate pilot: CFD for EVERY candidate, with NO score threshold.

        Full 1B unfiltered CFD cannot be recovered from the thresholded cache;
        rerunning CFD on every candidate in the billion would be much larger.
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator, LogFormatterMathtext
        n = 100  # deliberately small and explicitly named unfiltered pilot
        seed = 1
        cache = rdir / 'SEARCH_SCALE_UNFILTERED_EARLY_SELF_CONTAINED_v1.json'
        identity = {'n': n, 'seed': seed, 'reference_hashes': hashes,
                    'definition': 'every guide CFD, no Doench or CFD thresholds'}
        payload = None
        if cache.exists():
            try:
                candidate = json.loads(cache.read_text())
                if candidate.get('identity') == identity:
                    payload = candidate
            except (ValueError, OSError):
                pass
        if payload is None:
            rng = np.random.default_rng(seed)
            arr = rng.integers(0, 4, size=(n, 30), dtype=np.uint8)
            arr[:, 24:27] = [1,2,2]
            scores = mod.calc_doench_vec(arr)
            cfd = [float(scorer.max_cfd(mod.decode(arr[j,4:24]),
                                        sets['both'], threshold=None)[0])
                   for j in range(n)]
            payload = {'identity': identity, 'doench': scores.tolist(), 'cfd': cfd}
            cache.write_text(json.dumps(payload, indent=1))
        x = np.arange(1, n+1)
        on = np.maximum.accumulate(np.asarray(payload['doench'], float))
        off = np.minimum.accumulate(np.asarray(payload['cfd'], float))
        fig, left = plt.subplots(figsize=(10.2,6.2))
        fig.subplots_adjust(left=.15, right=.85, bottom=.18, top=.96)
        right = left.twinx()
        h1, = left.step(x, on, where='post', lw=2.6, color='#B85C79',
                        label='Best on-target (Doench)')
        h2, = right.step(x, off, where='post', lw=2.6, color='#3F937F',
                         label='Best off-target (CFD)')
        left.set_ylim(0,1.02); right.set_ylim(0,1.02)
        left.set_ylabel('Best Doench (higher better)')
        right.set_ylabel('Lowest genome-wide CFD (lower better)')
        left.set_xscale('log'); left.set_xlim(1,n)
        left.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        left.set_xlabel('Candidates evaluated (independent unfiltered 100-sequence pilot)')
        left.spines['left'].set_position(('outward',6))
        left.spines['bottom'].set_position(('outward',6))
        for ax in (left,right):
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(False)
            ax.tick_params(axis='y',colors='black')
        right.spines['left'].set_visible(False)
        right.spines['bottom'].set_visible(False)
        left.legend([h1,h2],[h1.get_label(),h2.get_label()],loc='upper left',frameon=False)
        fig.savefig(OUT/'07B_Unfiltered_Early_Search_Pilot.png',dpi=300,bbox_inches='tight')
        plt.close(fig)
        print('[figure 07B] unfiltered pilot 1–100: every candidate fully CFD-scored; NOT an unfiltered billion-sequence analysis.')

    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        mod,rdir,original=locate()
        import hashlib
        hashes={name:mod._sha256(path) for name,path in [('SGD_chromosomes.fna',args.genome),('mismatch_score.pkl',args.mm_scores),('pam_scores.pkl',args.pam_scores)]}
        hkey={'implementation':'same_running_module_two_stage_scaled_batch_v3','reference_hashes':hashes,'doench':DOENCH_THRESHOLD,'cfd':CFD_THRESHOLD,'seeds':SEEDS,'per_replicate':PER_REPLICATE,'batch_rule':'ceil(per_run_checkpoint/100), capped at 2000000', 'checkpoint_policy':'early small; every 2M after 2M; variable 1pct batch','method':'Doench-first then sorted-survivor CFD within each checkpoint interval'}
        # Put durable search checkpoints beside the FASTA and scoring tables.
        checkpoint_file=rdir/'SEARCH_SCALE_RESUME_STATE_SELF_CONTAINED_SCALED_BATCH_TWO_STAGE_v3.json'
        # Only reuse a checkpoint created under the identical scaled-batch method.
        if checkpoint_file.exists():
            state=json.loads(checkpoint_file.read_text())
            if state['identity']!=hkey:raise RuntimeError('Reference or search settings changed. Preserve/rename RESUME_STATE.json before a new experiment.')
        else:
            # Fresh experiment only: old 100,000-candidate batch caches are
            # deliberately NOT loaded as results of the thesis-matched method.
            # Keep them on disk for provenance and comparison.
            state={'identity':hkey,'replicate_records':[],'complete_rows':[],'active':None}
            print('[cache] No scaled-batch checkpoint found; starting a fresh checkpoint-sized/100 sweep.')
            print('[cache] Historical v2 / DENSE_v3 caches will remain untouched.')
        legacy_completed = False
        print('Self-contained Cas9 search-size sweep using the same SGD Doench/CFD scoring functions.')
        print(f'[method] Search-scale batches = ceil(per-run checkpoint / 100), capped at {MAX_BATCH:,} candidates.')
        print('[method] Main-search code still uses the original fixed 2,000,000 maximum batch.')
        print('[method] At each checkpoint: finish Doench scoring first, sort its passing contexts, then run genome-wide CFD.')
        print('Original:',original,'\nReference:',rdir,'\nOutput:',OUT)
        if ENABLE_EXTRA_REPLICATES:
            print('NOTE: enable a separate ten-stream analysis by changing N_REPLICATES and seeds; cached five-stream data remain intact.')
        if MAX_CANDIDATES!=1_000_000_000:print('PILOT SETTING: MAX_CANDIDATES is not one billion; do not label as a billion-sequence analysis.')
        class A:pass
        a=A();a.state=args.state;a.genome=args.genome;a.force=False
        sets=mod.get_protospacers(a)
        scorer=mod.CfdScorer(args.mm_scores,args.pam_scores)
        for idx,seed in enumerate(SEEDS):
            if idx<len(state['replicate_records']):continue
            active=state['active']
            if active is not None:
                assert active['seed']==seed
                rec=active['record'];rng=np.random.default_rng();rng.bit_generator.state=active['rng_state']
            else:rec=best_record();rng=np.random.default_rng(seed)
            milestones=[z for z in CHECKPOINTS_LOCAL if z<=PER_REPLICATE]
            if PER_REPLICATE not in milestones:milestones.append(PER_REPLICATE)
            for end in milestones:
                if rec['n']>=end:continue
                rec=process_to(mod,sets['both'],scorer,seed,end,rec,rng)
                state['active']={'seed':seed,'record':rec,'rng_state':rng.bit_generator.state}
                state['complete_rows'].append({'replicate':idx+1,'local_n':end,'record':dict(rec)})
                if not legacy_completed:
                    checkpoint_file.write_text(json.dumps(state,indent=1))
                print(f'Replicate {idx+1}/{N_REPLICATES}: {end:,} sequences | Doench {rec["stage1"]:,} | joint {rec["stage2"]:,} | best quality {fmt(rec["best_balanced"])}',flush=True)
            state['replicate_records'].append(dict(rec));state['active']=None
            if not legacy_completed:
                checkpoint_file.write_text(json.dumps(state,indent=1))
        # Aggregate checkpoints across 5 * 200m sequentially; each run stays independent.
        rows=[]; offset_n=offset1=offset2=0; offset_seconds=0.0
        across={'best_doench_stage1':None,'best_doench_joint':None,'lowest_CFD_joint':None,'best_balanced':None}
        for i, seed in enumerate(SEEDS):
            rep=[r for r in state['complete_rows'] if r['replicate']==i+1]
            for z in rep:
                r=z['record'];row={'replicate':i+1,'local_n':r['n'],'cumulative_n':offset_n+r['n'],
                    'stage1':offset1+r['stage1'],'stage2':offset2+r['stage2'],
                    'elapsed_search_sec':offset_seconds+r['elapsed_search_sec']}
                for k in across:
                    v=r[k]
                    if v is not None:
                        across[k]=(max if k!='lowest_CFD_joint' else min)(v,across[k]) if across[k] is not None else v
                    row[k]=across[k]
                rows.append(row)
            fin=state['replicate_records'][i]
            offset_n+=fin['n'];offset1+=fin['stage1'];offset2+=fin['stage2'];offset_seconds+=fin['elapsed_search_sec']
        fields=list(rows[0]);csvpath=OUT/'search_scale_checkpoints.csv'
        with csvpath.open('w',newline='') as f:
            w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
        plot(rows)
        summarise_search_budget_csv(csvpath, OUT)
        benchmark=batch_benchmark(mod,rdir,OUT)
        combined_plots(rows,benchmark,state)
        unfiltered_early_figure(mod, sets, scorer, rdir, hashes)
        km=knee(rows,'best_balanced');end=rows[-1];total=end['cumulative_n']
        x=np.array([r['cumulative_n'] for r in rows if r['cumulative_n']>=1000],float)
        y=np.array([r['elapsed_search_sec'] for r in rows if r['cumulative_n']>=1000],float)
        exponent=float(np.polyfit(np.log(x),np.log(y),1)[0]) if len(x)>2 and np.all(y>0) else None
        # Cross-replicate stage counts and reasonable descriptive variability.
        counts=[r['stage2'] for r in state['replicate_records']]
        speed=end['elapsed_search_sec']/total if total else None
        text=[f'CAS9 SEARCH-SIZE AND DIMINISHING-RETURNS ANALYSIS',
          f'Self-contained running script: {original}',f'Genome: {args.genome}',
          'Search: independent random 30mers with fixed CGG PAM; search-size generation batches scale as ceil(current per-run checkpoint / 100), capped at 2 million. Doench Rule Set 1 >=0.98 is evaluated first within each checkpoint interval, then qualifying contexts are genome-wide CFD-screened at <=0.20.',
          f'Candidates sampled: {total:,} in {N_REPLICATES} independent seeded runs of {PER_REPLICATE:,}.',
          f'Doench passes: {end["stage1"]:,}; combined passes: {end["stage2"]:,}; yield: 1 per {total/end["stage2"]:,.0f} candidates.' if end['stage2'] else 'No jointly passing candidates.',
          f'Replicate joint passes: {counts}',
          f'Best Doench among joint passers: {fmt(end["best_doench_joint"])}',
          f'Lowest genome-wide CFD among joint passers: {fmt(end["lowest_CFD_joint"])}',
          f'Best balanced quality among joint passers: {fmt(end["best_balanced"])}',
          f'Time spent: {end["elapsed_search_sec"]/3600:.3f} hours; mean seconds per million: {speed*1e6:.3f}' if speed is not None else 'Runtime unavailable.',
          f'Empirical log-log runtime scaling exponent (includes startup and CFD): {fmt(exponent,3)}',
          f'First checkpoint reaching 95% of best balanced quality found by end of search: {km:,}' if km else 'No quality-plateau checkpoint identified.',
          'IMPORTANT: 95%-of-final is a descriptive, retrospective stopping convention. It DOES NOT prove a global optimum or that one billion is a universal sweet spot.',
          'A million-sequence sample can yield usable sequences; the advantage of more sampling must be tested as improvements in attainable quality, diversity, or probability of finding an acceptable guide.',
          'The balanced score is an explicitly declared descriptive geometric mean of NORMALISED on-target and off-target margins, not biological editing efficiency.',
          'Best Doench and best CFD can belong to DIFFERENT guides. Balanced score is computed within the SAME guide, avoiding artificial pairing of marginal optima.',
          'Runtime exponent is hardware- and cache-dependent; computational complexity of stage 1 is O(N), with the CFD stage scaling with number of candidates passing Doench and genomic target set size.',
          (('Historical cached 100,000-sequence generation batches were used for this figure and its measured runtimes; do not describe these as a 2M-batch timing experiment.' if legacy_completed else 'New 2,000,000-sequence generation batches were used, consistent with the thesis main-search batch setting.') + ' For new runs, each checkpoint interval is generated and Doench-screened first, then its sorted Doench passers are CFD-screened. Historical cached results used a 100k batch and interleaved screening; nested checkpoints are not independent statistical replicates.'),
          'Do not use inferential p-values across nested checkpoints as if they were independent experiments.',
          'The figure and report do not support the assertion that one billion is necessary unless the measured curve demonstrates sustained gains at that scale.',
          'Batch count changes memory usage and Stage 1 Python overhead, not the number of sequences or CFD genomic comparisons.',
          'Batch timings are measured on a fixed pilot workload, with a clearly labelled linear projection to one billion; not billion-length runs for each batch setting.',
          'Figure 07 overlays exact jointly passing Doench and CFD curves from Figures 02/03 (Doench >=0.98 and CFD <=0.20). Figure 07B is a separate 100-candidate threshold-free pilot, not the billion-sequence unfiltered curve.',
          'Outputs are ADDITIONAL; the main analysis and publication figure functions are unchanged.']
        (OUT/'PASTEABLE_FINDINGS_AND_METHODS.txt').write_text('\n\n'.join(text)+'\n')
        (OUT/'summary.json').write_text(json.dumps({'total':total,'joint_pass':end['stage2'],'doench_pass':end['stage1'],
          'quality_95pct_checkpoint':km,'runtime_exponent':exponent,'mean_s_per_candidate':speed,
          'per_replicate_pass_counts':counts,'input_sha256':hashes},indent=2))
        print('\n'.join(text));print('\nSearch-size PNG plots, CSV and report saved to:',OUT)


    main()


def cmd_all(args):
    print('\n########## 0/7 SGD chromosome reference ##########\n')
    records = _fasta_with_headers(args.genome)
    if len(records) < 16 or len({h for h, _ in records}) != len(records):
        raise ValueError('Expected separate SGD chromosome records, no joined genome')
    _sgd_chromosomes(args.genome)
    print(f'SGD reference: {len(records)} independent records; SHA256 {_sha256(args.genome)}')
    print('The program does not read or require whole_genes.fna.')
    print('\n########## 1/7 selfcheck ##########\n')
    cmd_selfcheck(args)
    print('\n########## 2/7 native CEN3 ##########\n')
    cmd_composition(args)
    cmd_native(args)
    print('\n########## 3/7 installed guide ##########\n')
    cmd_validate(args)
    print('\n########## 4/7 fresh reference-specific search and null ##########\n')
    cmd_search(args)
    cmd_null(args)
    cmd_figures(args)
    print('\n########## 5/7 literature and reproducibility audits ##########\n')
    cmd_compare_mcal(args)
    cmd_compare_literature(args)
    print('\n########## 6/7 random baseline and publication figures ##########\n')
    cmd_random_baseline(args)
    cmd_publication_figures(args)
    _report_append_data(args)
    print('\n########## 7/7 ADDITIONAL SEARCH-SCALE AND DIMINISHING-RETURNS ANALYSIS ##########\n')
    run_search_scale_added(args)
    print('\nFINAL SCORING POLICY: separate SGD FASTA chromosome records only.')
    print('CEN3-ONLY METHODS PAPER: no CEN8 analyses, no chromosome-loss data, no Figure 05 or 06.')
    print('OUTPUT POLICY: one complete TXT report + PNG figures; caches internal.')


class ConsoleAndFile:
    """Preserve the COMPLETE run log, but limit thousands of console candidate rows."""
    _candidate = re.compile(r"^\s+\d+\s*[ACGT]{20}\s*\+\s*CGG\s+")

    def __init__(self, console, output, max_candidates=10):
        self.console = console
        self.output = output
        self.max_candidates = max_candidates
        self.n_candidates = 0
        self.pending = ""
        self.notified = False

    def _line(self, line):
        self.output.write(line)
        if self._candidate.match(line):
            self.n_candidates += 1
            if self.n_candidates > self.max_candidates:
                if not self.notified:
                    self.console.write("    [Remaining candidate rows hidden in console; complete list saved in run log.]\n")
                    self.notified = True
                return
        self.console.write(line)

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self._line(line + "\n")
        return len(text)

    def flush(self):
        if self.pending:
            self._line(self.pending)
            self.pending = ""
        self.output.flush()
        self.console.flush()

    def isatty(self):
        return False


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="all",
                   choices=["composition", "native", "search", "validate",
                            "tune", "null", "figures", "selfcheck", "compare-mcal", "compare-literature", "editing-stats", "audit", "random-baseline", "publication-figures", "search-budget-summary", "all"],
                   help="what to run; defaults to `all`, so the script does "
                        "the complete reproduction with no arguments at all")
    p.add_argument("--chromosome-fasta", default=None, help="SGD chromosome-separated reference FASTA to identify artificial chromosome joins; defaults to SGD_chromosomes.fna in state directory")
    p.add_argument("--rowe-gblocks", default=None, help="Rowe original Oligos_gBlocks workbook path; default looked up in --state")
    p.add_argument("--rowe-plasmids", default=None, help="Rowe original Plasmids workbook path; default looked up in --state")
    p.add_argument("--genome", dest="_genome", default=None,
                   help="optional path to SGD_chromosomes.fna; by default the file is read from "
                        "the script-specific Additional Files directory")
    p.add_argument("--genome-mode", choices=["fasta", "legacy"], default="fasta")
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _STEM = os.path.splitext(os.path.basename(__file__))[0]
    # Keep inputs and existing caches in the original FINAL Additional Files directory,
    # regardless of the renamed script. Put ALL newly generated figures/benchmark
    # tables in the dedicated Multi_Compare Figures directory. Both paths remain overrideable.
    _ROOT = os.path.dirname(os.path.abspath(__file__))
    _DEFAULT_STATE = os.path.join(_ROOT, "Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready")
    _DEFAULT_FIGURES = os.path.join(_ROOT, "Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures Github_Ready")
    p.add_argument("--state", default=_DEFAULT_STATE,
                   help="directory for required files, cached intermediates and results")
    p.add_argument("--outdir", default=_DEFAULT_FIGURES,
                   help="directory for figures, benchmark CSVs, reports and run logs")
    p.add_argument("--publication-dir", default=os.path.join(_ROOT, "Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures Github_Ready"),
                   help="separate, ordered manuscript figures; original figure outputs remain unchanged")
    p.add_argument("--baseline-n", type=int, default=200000,
                   help="number of independent unselected random 30mers in baseline")
    p.add_argument("--baseline-seed", type=int, default=20261014)
    p.add_argument("--force", action="store_true",
                   help="recompute rather than reuse cached state")

    p.add_argument("--log-file", default=None,
                   help="full console-output TXT path (default: outdir/run_output_COMMAND.txt)")
    p.add_argument("--console-candidates", type=int, default=10,
                   help="candidate sequences to show in console; all are written to the log")
    p.add_argument("--checkpoint-csv", default=None,
                   help="Existing search_scale_checkpoints.csv for fast search-budget-summary (no search rerun)")
    p.add_argument("--editing-counts", default=None, help="Optional exact-edit count CSV for editing-stats; independent transformations required")
    p.add_argument("--mm-scores", dest="_mm_scores", default=None)
    p.add_argument("--pam-scores", dest="_pam_scores", default=None)
    p.add_argument("--native-csv", dest="_native_csv", nargs="+", default=None)

    p.add_argument("--strands", choices=["both"], default="both",
                   help="off-target screening basis; both strands are required "
                        "for uniform comparison of natural and designed sites")
    p.add_argument("--num-sequences", type=int, default=200_000_000)
    p.add_argument("--batch", type=int, default=2_000_000)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seed0", type=int, default=1)
    p.add_argument("--doench", type=float, default=DOENCH_MIN_DESIGN)
    p.add_argument("--cfd", type=float, default=CFD_MAX)
    p.add_argument("--top", type=int, default=0,
                   help="stage-1 hits to screen; 0 (default) screens all")
    p.add_argument("--top-n", type=int, default=3)
    p.add_argument("--target", default=INSTALLED_GUIDE)
    p.add_argument("--null-n", type=int, default=1000)
    p.add_argument("--null-seed", type=int, default=20260806)
    p.add_argument("--flank", type=int, default=1000)

    args = p.parse_args(argv)
    args.genome = args.mm_scores = args.pam_scores = None
    args.native_csv = []
    os.makedirs(args.state, exist_ok=True)
    # Only the user-facing report and publication PNGs persist. All intermediate
    # result tables are embedded in the report and removed with a scratch directory.
    import tempfile
    import shutil
    permanent_publication_dir = args.publication_dir
    permanent_report_dir = args.outdir
    os.makedirs(permanent_report_dir, exist_ok=True)
    os.makedirs(permanent_publication_dir, exist_ok=True)
    temp_work = tempfile.TemporaryDirectory(prefix='landing_pad_publication_')
    args.outdir = os.path.join(temp_work.name, 'analysis')
    args.publication_dir = os.path.join(temp_work.name, 'publication')
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.publication_dir, exist_ok=True)
    log_path = os.path.abspath(args.log_file or os.path.join(
        permanent_report_dir, "run_output_all.txt"))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8", buffering=1) as logfile:
        tee = ConsoleAndFile(sys.stdout, logfile, max_candidates=max(0, args.console_candidates))
        try:
            with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
                print(f"Run command: {args.command}")
                print(f"Full transcript: {log_path}")
                if args.command == "search-budget-summary":
                    if not args.checkpoint_csv:
                        raise SystemExit("Provide --checkpoint-csv /path/to/search_scale_checkpoints.csv")
                    summarise_search_budget_csv(args.checkpoint_csv, permanent_publication_dir)
                elif args.command == "editing-stats":
                    cmd_editing_stats(args)
                else:
                    resolve_inputs(args)
                    commands = {
                        "composition": cmd_composition, "native": cmd_native,
                        "search": cmd_search, "validate": cmd_validate,
                        "tune": cmd_tune, "null": cmd_null,
                        "figures": cmd_figures, "selfcheck": cmd_selfcheck,
                        "compare-mcal": cmd_compare_mcal, "compare-literature": cmd_compare_literature, "audit": cmd_audit, "random-baseline": cmd_random_baseline, "publication-figures": cmd_publication_figures, "all": cmd_all,
                    }
                    commands[args.command](args)
        finally:
            tee.flush()
    # ADDITIVE OUTPUT POLICY: preserve ALL prior figures; never delete or overwrite obsolete historical outputs.
    import glob
    for pic in glob.glob(os.path.join(args.publication_dir, '*.png')):
        shutil.copy2(pic, os.path.join(permanent_publication_dir, os.path.basename(pic)))
    # The original thesis-style plots are still generated, but archived as PNGs
    # under the same publication figures tree rather than scattered output files.
    supplementary_png = os.path.join(permanent_publication_dir, 'Supplementary_Original_PNGs')
    os.makedirs(supplementary_png, exist_ok=True)
    for pic in glob.glob(os.path.join(args.outdir, '*.png')):
        shutil.copy2(pic, os.path.join(supplementary_png, os.path.basename(pic)))
    temp_work.cleanup()
    print(f"Complete analysis and all supplementary tables: {log_path}")
    print(f"Publication PNG figures: {permanent_publication_dir}")
    return 0





# =============================================================================
# PAPER-ONLY RELEASE ENTRY POINT (does not modify any scoring/search functions)
# =============================================================================
def paper_cli(argv=None):
    """Produce only the computational figures appearing in the CEN3 methods paper.

    Figure 5 is an experimental schematic created externally, not a calculated plot.
    """
    from pathlib import Path
    import argparse
    import tempfile
    import shutil
    import pandas as pd
    parser = argparse.ArgumentParser(description="CEN3 manuscript computational figures")
    parser.add_argument('--state', default=None, help='Directory with SGD FASTA, Doench CFD tables and original cached searches')
    parser.add_argument('--output', default=None, help='Manuscript figures folder')
    parser.add_argument('--checkpoint-csv', default=None, help='Saved search_scale_checkpoints.csv; required for Figure 3')
    parser.add_argument('--reuse-cached', action='store_true', help='Use cached search results; otherwise missing cache triggers the original five-run search')
    parser.add_argument('--check-only', action='store_true', help='Validate files/dependencies without running computations')
    args0=parser.parse_args(argv)
    here=Path(__file__).resolve().parent
    state=Path(args0.state or here/'Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready').resolve()
    output=Path(args0.output or here/'Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures Github_Ready').resolve()
    checkpoint=Path(args0.checkpoint_csv or state/'search_scale_checkpoints.csv').resolve()
    required=[state/'SGD_chromosomes.fna', state/'mismatch_score.pkl', state/'pam_scores.pkl']
    missing=[str(p) for p in required if not p.is_file()]
    print('INPUT DIRECTORY:',state)
    print('OUTPUT DIRECTORY:',output)
    if missing:
        parser.error('Missing required files: '+', '.join(missing))
    if not checkpoint.is_file():
        parser.error('Missing saved search-scale checkpoints: '+str(checkpoint)+'. Copy the original search_scale_checkpoints.csv here. This code will not invent or reconstruct the plotted search history.')
    # These columns are the original unaltered cumulative jointly-passing scores.
    df=pd.read_csv(checkpoint)
    keys={'cumulative_n','best_doench_joint','lowest_CFD_joint','replicate'}
    if not keys.issubset(df.columns):
        parser.error('Checkpoint CSV missing columns: '+', '.join(sorted(keys-set(df.columns))))
    if not (df.cumulative_n.iloc[-1]==1_000_000_000 and df.replicate.iloc[-1]==5):
        parser.error('Figure 3 requires complete 5 x 200 million original checkpoint results')
    if args0.check_only:
        print('CHECK OK: required sources and original Figure 3 checkpoints found.')
        return 0
    # Build original argparse-compatible namespace, without running legacy main().
    class A: pass
    a=A(); a.state=str(state);a.genome=str(required[0]);a.mm_scores=str(required[1]);a.pam_scores=str(required[2])
    a.force=False;a.native_csv=[];a.flank=1000;a.strands='both';a.cfd=0.20;a.doench=0.98
    a.top=0;a.seed0=1;a.runs=5;a.num_sequences=200_000_000;a.batch=2_000_000
    a.target=INSTALLED_GUIDE;a.top_n=3;a.null_n=1000;a.null_seed=20260806
    a._sequences_printed=False
    # Optional source-audit paths expected by legacy audit functions.
    # None means use documented files in the state directory or embedded source windows.
    a.rowe_gblocks=None; a.rowe_plasmids=None; a.chromosome_fasta=None
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cen3_manuscript_work_') as tmp:
        a.outdir=tmp;a.publication_dir=tmp
        # Use the exact same cached design, guide scoring, figure and literature comparison functions.
        _sgd_chromosomes(a.genome)
        cmd_selfcheck(a)
        cmd_composition(a)
        cmd_native(a)
        store=Path(a.state)/f'runs.sgd_{_reference_cache_tag(a)}.json'
        if not store.exists() and args0.reuse_cached:
            parser.error('Missing original search cache: '+str(store))
        cmd_search(a)  # reuses identical seeded cached searches; if missing, runs the original search
        # Match the original cmd_publication_figures Matplotlib settings BEFORE
        # drawing Figure 1. They must not be inherited from other plots.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcdefaults()
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
            'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
            'savefig.dpi':300,'pdf.fonttype':42,'axes.spines.top':False,
            'axes.spines.right':False})
        # Figure 1: exact original plot routine and parameters.
        _publication_pam_landscape(a,tmp)
        shutil.copy2(Path(tmp)/'Figure_01_CEN3_Native_PAM_Landscape.png',output/'Figure_1_Native_CEN3_PAM_Availability_and_Guide_Site_Filtering.png')
        shutil.copy2(Path(tmp)/'Figure_01_CEN3_Native_PAM_Landscape.pdf',output/'Figure_1_Native_CEN3_PAM_Availability_and_Guide_Site_Filtering.pdf')
        # Figure 2: thesis-matched computational plot; original drawing unchanged.
        figure_4_4_thesis(a)
        shutil.copy2(Path(tmp)/'Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.png',output/'Figure_2_Generation_and_Filtering_of_Cas9_Landing_Pad_Targets.png')
        shutil.copy2(Path(tmp)/'Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.pdf',output/'Figure_2_Generation_and_Filtering_of_Cas9_Landing_Pad_Targets.pdf')
        # Figure 3: EXACT original two-axis chart, using original checkpoints without resampling.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator,LogFormatterMathtext
        # CRITICAL: figure_4_4_thesis() globally sets 29-pt fonts. The old
        # run_search_scale_added().combined_plots() used these 13-pt settings.
        # Restore them exactly before plotting Figure 3, or axes are clipped.
        plt.rcdefaults()
        plt.rcParams.update({'font.family':'sans-serif',
            'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
            'font.size':13,'axes.labelsize':14,'xtick.labelsize':12,
            'ytick.labelsize':12,'legend.fontsize':11,'savefig.dpi':300,'pdf.fonttype':42,
            'axes.spines.top':False,'axes.spines.right':False})
        x=df['cumulative_n'].to_numpy(float)
        on=df['best_doench_joint'].to_numpy(float)
        off=df['lowest_CFD_joint'].to_numpy(float)
        fig,left=plt.subplots(figsize=(10.2,6.2))
        fig.subplots_adjust(left=.15,right=.85,bottom=.18,top=.96)
        right=left.twinx();pink,green='#B85C79','#3F937F'
        h1,=left.plot(x,on,'-',color=pink,lw=2.6,label='Best on-target (Doench)')
        h2,=right.plot(x,off,'-',color=green,lw=2.6,label='Best off-target (CFD)')
        left.set_ylim(0.97,1.00);right.set_ylim(0.07,0.20)
        left.set_ylabel('Best on-target (Doench; higher better)')
        right.set_ylabel('Best off-target (CFD; lower better)')
        left.tick_params(axis='y',colors='black');right.tick_params(axis='y',colors='black')
        left.spines['left'].set_position(('outward',6));left.spines['bottom'].set_position(('outward',6))
        for ax in (left,right): ax.spines['top'].set_visible(False)
        left.spines['right'].set_visible(False);right.spines['left'].set_visible(False);right.spines['bottom'].set_visible(False)
        right.spines['right'].set_position(('outward',6));right.spines['right'].set_visible(True);left.grid(False);right.grid(False)
        left.set_xscale('log',base=10);left.set_xlim(1e4,1_000_000_000)
        left.xaxis.set_major_locator(LogLocator(base=10,numticks=7))
        left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        left.set_xlabel('Number of candidates searched')
        left.legend([h1,h2],[h1.get_label(),h2.get_label()],loc='upper left',frameon=False)
        fig.savefig(output/'Figure_3_Effect_of_Search_Size_on_Predicted_Cas9_Landing_Pad_Guide_Quality.png',dpi=300,bbox_inches='tight')
        fig.savefig(output/'Figure_3_Effect_of_Search_Size_on_Predicted_Cas9_Landing_Pad_Guide_Quality.pdf',bbox_inches='tight')
        plt.close(fig)
        # Figure 4 source rows: run same complete literature calculation, which writes
        # unwanted legacy plots ONLY into the disposable temporary folder.
        rows=cmd_compare_literature(a)
        papers=list(dict.fromkeys(r['paper'] for r in rows))
        pastel_map={'This work':'#F4A261','Finnigan & Thorner 2016 mCAL':'#F6BD60',
            'Hou et al. 2018 Wicket':'#84A59D','Baek et al. 2021 SGM':'#F28482',
            'Bourgeois et al. 2018':'#CDB4DB','Rowe et al. 2020':'#B8C0E0',
            'Qi et al. 2021 PCR & Go':'#FFAFCC'}
        fallback=['#CDB4DB','#AEC6CF','#FFD6A5','#BDE0FE','#A8DADC','#F6BD60','#F5CAC3']
        # The original cmd_publication_figures() reset typography and axes
        # settings before drawing the published-guide comparison.
        plt.rcdefaults()
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
            'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
            'savefig.dpi':300,'pdf.fonttype':42,'axes.spines.top':False,
            'axes.spines.right':False})
        fig,ax=plt.subplots(figsize=(8.9,5.5))
        for i,paper in enumerate(papers):
            rr=[r for r in rows if r['paper']==paper];is_work=paper=='This work'
            colour=pastel_map.get(paper,fallback[i%len(fallback)])
            ax.scatter([r['max_CFD_both_strands'] for r in rr],[r['figure_Doench'] for r in rr],
                label=paper,s=140 if is_work else 78,marker='X' if is_work else 'o',
                edgecolors='black',linewidths=.9,facecolors=colour,color=colour,zorder=6 if is_work else 3)
        ax.axvline(a.cfd,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
        ax.axhline(a.doench,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
        ax.set_xlim(0,1.02);ax.set_ylim(0,1.03)
        ax.set_xlabel('Maximum native-genome CFD (lower is better)',fontsize=13)
        ax.set_ylabel('Predicted Doench score\n(higher is better)',fontsize=13,labelpad=11)
        # ax.set_title('Computationally predicted properties of published targets',loc='left',fontsize=14)
        ax.tick_params(axis='both',labelsize=12,width=1.2,length=5)
        ax.spines['left'].set_position(('outward',4));ax.spines['bottom'].set_position(('outward',4))
        ax.spines['left'].set_linewidth(1.2);ax.spines['bottom'].set_linewidth(1.2)
        leg=ax.legend(loc='lower right',fontsize=8,frameon=True,ncol=2,borderpad=.6,handletextpad=.6,columnspacing=1.0)
        leg.get_frame().set_facecolor('white');leg.get_frame().set_edgecolor('#B0B0B0');leg.get_frame().set_linewidth(.8)
        fig.subplots_adjust(left=.24,right=.98,bottom=.17,top=.91)
        fig.savefig(output/'Figure_4_Predicted_Properties_of_Published_Landing_Pad_Designs.png',dpi=300,bbox_inches='tight')
        fig.savefig(output/'Figure_4_Predicted_Properties_of_Published_Landing_Pad_Designs.pdf',bbox_inches='tight')
        plt.close(fig)
        # Preserve machine-readable supporting information, not extra figures.
        shutil.copy2(Path(tmp)/'published_landing_pad_literature_comparison.csv', output/'Figure_4_Source_Data.csv')
        shutil.copy2(checkpoint,output/'Figure_3_Search_Size_Checkpoints.csv')
    print('Created Figures 1–4 and source-data CSVs. Figure 5 is the separately drawn experimental schematic.')
    return 0

if __name__ == "__main__":
    sys.exit(paper_cli())DEFAULT_FIGURES_SUFFIX = " Figures"

# The guide installed in the landing-pad strains.
INSTALLED_GUIDE = "GTAGCAAAAGAGCTGCACCG"
INSTALLED_CONTEXT = "CATGGTAGCAAAAGAGCTGCACCGCGGTCG"
INSTALLED_DOENCH = 0.9902378339167913
INSTALLED_CFD_FWD = 0.09694230623063167
INSTALLED_CFD_BOTH = 0.15686274509803921

# Finnigan & Thorner (2016), mCAL, Figure 1C (page 4).
# The published target DNA strands are shown 5' -> 3' followed by GGG PAM.
MCAL_GUIDES = {
    "mCAL u1 (SEPT9)": ("CGGTGGACTTCGGCTACGTA", "GGG"),
    "mCAL u2 (MMP23A)": ("GCTGTTCGTGTGCGCGTCCT", "GGG"),
}


BASES = "ACGT"
ENC = bytes.maketrans(b"ACGTacgt", bytes([0, 1, 2, 3, 0, 1, 2, 3]))
COMP = str.maketrans("ACGT", "TGCA")
GUIDE_LEN = 20
WINDOW = 23          # 20nt protospacer + NGG
CONTEXT_LEN = 30     # 4nt + 20nt guide + 3nt PAM + 3nt

# Design criteria, §4.2 and §4.3
HDR_LIMIT = 20       # bp from cut to the element being edited
DOENCH_MIN_NATIVE = 0.5
DOENCH_MIN_DESIGN = 0.98
CFD_MAX = 0.20  # relaxed two-strand limit; installed guide scores 0.1569
PUTATIVE_HIT_CFD = 0.023

# CDEIII conserved core. Unique in S288C, so a safe anchor for locating CEN3
# by sequence rather than by coordinate (the genome file is concatenated).
CDEIII_ANCHOR = "TTTCCGAAAGTTAAAAAAGAAATAGT"
# Element offsets relative to the anchor start, matched to the published
# consensus sequences (CDEI RTCACRTG; CDEII AT-rich, 78-86 bp; CDEIII 25 bp
# with the anchor beginning at CDEIII position 10).
OFF_CDEI_START, OFF_CDEI_END = -101, -93
OFF_CDEII_END = -9
OFF_CDEIII_START, OFF_CDEIII_END = -9, 16

# chrIII coordinates of the elements, used only for plotting Figure 4.1.
# Verified two independent ways: by fitting the distance columns of the site
# CSVs, and from the sequence, which places the CDEIII CCG at positions 13-15
# and therefore at chrIII 114,489-114,491.
CDE_COORDS = {"CDEI": (114385, 114392),
              "CDEII": (114393, 114476),
              "CDEIII": (114477, 114501)}
CEN3_COORDS = (114385, 114501)

rc = lambda s: s.translate(COMP)[::-1]


# --------------------------------------------------------------------------- #
# Doench 2014 on-target model (Rule Set 1)
# --------------------------------------------------------------------------- #

DOENCH_PARAMS = [
    (1, 'G', -0.2753771), (2, 'A', -0.3238875), (2, 'C', 0.17212887), (3, 'C', -0.1006662),
    (4, 'C', -0.2018029), (4, 'G', 0.24595663), (5, 'A', 0.03644004), (5, 'C', 0.09837684),
    (6, 'C', -0.7411813), (6, 'G', -0.3932644), (11, 'A', -0.466099), (14, 'A', 0.08537695),
    (14, 'C', -0.013814), (15, 'A', 0.27262051), (15, 'C', -0.1190226), (15, 'T', -0.2859442),
    (16, 'A', 0.09745459), (16, 'G', -0.1755462), (17, 'C', -0.3457955), (17, 'G', -0.6780964),
    (18, 'A', 0.22508903), (18, 'C', -0.5077941), (19, 'G', -0.4173736), (19, 'T', -0.054307),
    (20, 'G', 0.37989937), (20, 'T', -0.0907126), (21, 'C', 0.05782332), (21, 'T', -0.5305673),
    (22, 'T', -0.8770074), (23, 'C', -0.8762358), (23, 'G', 0.27891626), (23, 'T', -0.4031022),
    (24, 'A', -0.0773007), (24, 'C', 0.28793562), (24, 'T', -0.2216372), (27, 'G', -0.6890167),
    (27, 'T', 0.11787758), (28, 'C', -0.1604453), (29, 'G', 0.38634258), (1, 'GT', -0.6257787),
    (4, 'GC', 0.30004332), (5, 'AA', -0.8348362), (5, 'TA', 0.76062777), (6, 'GG', -0.4908167),
    (11, 'GG', -1.5169074), (11, 'TA', 0.7092612), (11, 'TC', 0.49629861), (11, 'TT', -0.5868739),
    (12, 'GG', -0.3345637), (13, 'GA', 0.76384993), (13, 'GC', -0.5370252), (16, 'TG', -0.7981461),
    (18, 'GG', -0.6668087), (18, 'TC', 0.35318325), (19, 'CC', 0.74807209), (19, 'TG', -0.3672668),
    (20, 'AC', 0.56820913), (20, 'CG', 0.32907207), (20, 'GA', -0.8364568), (20, 'GG', -0.7822076),
    (21, 'TC', -1.029693), (22, 'CG', 0.85619782), (22, 'CT', -0.4632077), (23, 'AA', -0.5794924),
    (23, 'AG', 0.64907554), (24, 'AG', -0.0773007), (24, 'CG', 0.28793562), (24, 'TG', -0.2216372),
    (26, 'GT', 0.11787758), (28, 'GG', -0.69774),
]
INTERCEPT, GC_HIGH, GC_LOW = 0.59763615, -0.1665878, -0.2026259


def calc_doench_score(seq: str) -> float:
    """Reference scalar Doench 2014 score for a 30mer context.

    Kept as the ground truth the vectorised path is checked against.
    """
    seq = str(seq)
    score = INTERCEPT
    guide = seq[4:24]
    gc = guide.count("G") + guide.count("C")
    score += abs(10 - gc) * (GC_LOW if gc <= 10 else GC_HIGH)
    for pos, model_seq, weight in DOENCH_PARAMS:
        if seq[pos:pos + len(model_seq)] == model_seq:
            score += weight
    return 1.0 / (1.0 + math.exp(-score))


def _build_doench_terms():
    singles, doubles = [], []
    for pos, model_seq, weight in DOENCH_PARAMS:
        idx = [BASES.index(b) for b in model_seq]
        (singles if len(model_seq) == 1 else doubles).append(
            (pos, idx[0], weight) if len(model_seq) == 1
            else (pos, idx[0], idx[1], weight))
    return singles, doubles


_SINGLES, _DOUBLES = _build_doench_terms()


def calc_doench_vec(arr: np.ndarray) -> np.ndarray:
    """Vectorised Doench 2014 over an (M, 30) uint8 array of encoded contexts.

    Numerically identical to calc_doench_score; this is what makes scanning
    hundreds of millions of candidates tractable.
    """
    score = np.full(arr.shape[0], INTERCEPT, dtype=np.float64)
    guide = arr[:, 4:24]
    gc = ((guide == 1) | (guide == 2)).sum(axis=1)
    score += np.abs(10 - gc) * np.where(gc <= 10, GC_LOW, GC_HIGH)
    for pos, b, w in _SINGLES:
        if pos < arr.shape[1]:
            score += w * (arr[:, pos] == b)
    for pos, b1, b2, w in _DOUBLES:
        if pos + 1 < arr.shape[1]:
            score += w * ((arr[:, pos] == b1) & (arr[:, pos + 1] == b2))
    return 1.0 / (1.0 + np.exp(-score))


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #

def encode(seq: str) -> np.ndarray:
    return np.frombuffer(seq.encode("ascii", "replace").translate(ENC), dtype=np.uint8)


def decode(arr: np.ndarray) -> str:
    return "".join(BASES[i] for i in arr)


def decode_many(arr: np.ndarray) -> list[str]:
    table = np.frombuffer(b"ACGT", dtype=np.uint8)
    return [row.tobytes().decode() for row in table[arr]]


def pack20(arr: np.ndarray) -> np.ndarray:
    packed = np.zeros(arr.shape[0], dtype=np.uint64)
    for i in range(arr.shape[1]):
        packed = (packed << np.uint64(2)) | arr[:, i].astype(np.uint64)
    return packed


def unpack20(packed: np.ndarray, length: int = GUIDE_LEN) -> np.ndarray:
    out = np.empty((packed.shape[0], length), dtype=np.uint8)
    for i in range(length):
        shift = np.uint64(2 * (length - 1 - i))
        out[:, i] = ((packed >> shift) & np.uint64(3)).astype(np.uint8)
    return out


def n_mismatch(a: str, b: str) -> list[int]:
    """1-based mismatch positions. Position 20 is PAM-proximal."""
    return [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]


# --------------------------------------------------------------------------- #
# Stage 0 — genome to protospacer sets
# --------------------------------------------------------------------------- #

def read_genome(path: str, mode: str = "fasta") -> list[str]:
    with open(path) as fh:
        text = fh.read()
    if mode == "legacy":
        parts = text.split("complete sequence")
        if len(parts) < 2:
            raise ValueError("legacy mode: 'complete sequence' not in header")
        return ["".join(parts[1].split()).upper()]
    records, current = [], []
    for line in text.splitlines():
        if line.startswith(">"):
            if current:
                records.append("".join(current).upper())
                current = []
        else:
            current.append(line.strip())
    if current:
        records.append("".join(current).upper())
    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return records


def _protospacers_one_strand(arr: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    if n < WINDOW:
        return np.empty(0, dtype=np.uint64)
    starts = n - WINDOW + 1
    pam_ok = (arr[21:21 + starts] == 2) & (arr[22:22 + starts] == 2)
    bad = np.concatenate(([0], np.cumsum(arr >= 4)))
    clean = (bad[WINDOW:WINDOW + starts] - bad[:starts]) == 0
    idx = np.flatnonzero(pam_ok & clean)
    if idx.size == 0:
        return np.empty(0, dtype=np.uint64)
    guides = np.lib.stride_tricks.sliding_window_view(arr, GUIDE_LEN)[idx]
    return pack20(guides)


def build_protospacer_set(records, strands="fwd", verbose=True) -> np.ndarray:
    chunks = []
    for rec in records:
        arr = encode(rec)
        chunks.append(_protospacers_one_strand(arr))
        if strands == "both":
            rcarr = np.where(arr < 4, 3 - arr.astype(np.int16), 4).astype(np.uint8)[::-1]
            chunks.append(_protospacers_one_strand(np.ascontiguousarray(rcarr)))
    allp = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    uniq = np.unique(allp)
    if verbose:
        print(f"    {strands:<5}: {allp.size:,} sites, {uniq.size:,} unique 20mers")
    return uniq


def build_protospacer_occurrences(records, strands="both") -> np.ndarray:
    """Return every genomic protospacer occurrence, retaining duplicates."""
    chunks = []
    for rec in records:
        arr = encode(rec)
        chunks.append(_protospacers_one_strand(arr))
        if strands == "both":
            rcarr = np.where(arr < 4, 3 - arr.astype(np.int16), 4).astype(np.uint8)[::-1]
            chunks.append(_protospacers_one_strand(np.ascontiguousarray(rcarr)))
    packed = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    return unpack20(packed)


def _scoring_reference_records(args):
    """The SGD chromosome-separated FASTA is the sole scoring reference."""
    records = _fasta_with_headers(args.genome)
    if len(records) < 16:
        raise ValueError('Expected SGD chromosome-separated FASTA with at least 16 records')
    return [sequence for _, sequence in records]


def _reference_cache_tag(args):
    """Reference-specific cache; changing reference never reuses old genome scores."""
    return _sha256(args.genome)[:16]


def get_protospacer_occurrences(args) -> np.ndarray:
    """Load or cache every both-strand genomic NGG protospacer occurrence."""
    cache = os.path.join(args.state, f"protospacer_occurrences.sgd_{_reference_cache_tag(args)}_both.npy")
    if os.path.exists(cache) and not args.force:
        return unpack20(np.load(cache))
    records = _scoring_reference_records(args)
    unpacked = build_protospacer_occurrences(records, "both")
    np.save(cache, pack20(unpacked))
    return unpacked


def get_protospacers(args) -> dict:
    """{'fwd': (N,20) uint8, 'both': (M,20) uint8}, cached under --state."""
    out = {}
    records = None
    for strands in ("fwd", "both"):
        cache = os.path.join(args.state, f"protospacers.sgd_{_reference_cache_tag(args)}.{strands}.npy")
        if os.path.exists(cache) and not args.force:
            out[strands] = np.load(cache)
            continue
        if records is None:
            print(f"[stage 0] reading genome {args.genome}")
            records = _scoring_reference_records(args)
            total = sum(len(r) for r in records)
            print(f"    {len(records)} record(s), {total:,} bp")
            if len(records) == 1 and total > 2_000_000:
                print("    WARNING: single FASTA record. If this concatenates "
                      "chromosomes, a few protospacers span junctions and do "
                      "not exist in the genome. Conservative: this can only "
                      "raise a maximum CFD, never lower it.")
        out[strands] = build_protospacer_set(records, strands)
        np.save(cache, out[strands])
    return {k: unpack20(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# CFD off-target model (Doench 2016)
# --------------------------------------------------------------------------- #

def _load_pickle(path: str):
    with open(path, "rb") as fh:
        try:
            return pickle.load(fh)
        except UnicodeDecodeError:
            fh.seek(0)
            return pickle.load(fh, encoding="latin1")


class CfdScorer:
    """CFD scoring of one guide against an array of genomic protospacers.

    Only NGG sites are retained upstream, so the two PAM nucleotides CFD uses
    are always 'GG'. Hard-coding pam='GG' is correct here, not an approximation.
    """

    def __init__(self, mm_path: str, pam_path: str, chunk: int = 200_000):
        mm = _load_pickle(mm_path)
        pam = _load_pickle(pam_path)
        self.pam_weight = float(pam["GG"])
        self.chunk = chunk
        comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
        w = np.ones((GUIDE_LEN, 4, 4), dtype=np.float64)
        missing = []
        for pos in range(GUIDE_LEN):
            for gi, g in enumerate(BASES):
                g_rna = 'U' if g == 'T' else g
                for oi, o in enumerate(BASES):
                    if g == o:
                        continue
                    key = f"r{g_rna}:d{comp[o]},{pos + 1}"
                    if key in mm:
                        w[pos, gi, oi] = mm[key]
                    else:
                        missing.append(key)
        if missing:
            print(f"    WARNING: {len(missing)} mismatch keys absent "
                  f"(e.g. {missing[:3]}); treated as weight 1.0")
        self.w = w
        self._pos = np.arange(GUIDE_LEN)

    def max_cfd(self, guide: str, off_targets: np.ndarray,
                threshold: float | None = None, exclude_self: bool = False):
        """(max_cfd, worst_off_target). threshold enables early exit.

        exclude_self zeroes perfect matches, required when the guide is itself
        a native genomic protospacer and would otherwise score 1.0 against its
        own locus.
        """
        g = encode(guide)
        if g.size != GUIDE_LEN or g.max() >= 4:
            raise ValueError(f"guide must be 20nt of ACGT, got {guide!r}")
        wg = self.w[self._pos, g]
        row = self._pos[None, :]
        best, best_idx = 0.0, -1
        for start in range(0, off_targets.shape[0], self.chunk):
            block = off_targets[start:start + self.chunk]
            scores = wg[row, block].prod(axis=1) * self.pam_weight
            if exclude_self:
                # Must test sequence identity, not score. Several CFD mismatch
                # weights are exactly 1.0, so a genuine off-target can score
                # the same as a perfect match and would be wrongly discarded.
                scores[(block == g).all(axis=1)] = 0.0
            i = int(scores.argmax())
            if scores[i] > best:
                best, best_idx = float(scores[i]), start + i
            if threshold is not None and best > threshold:
                break
        worst = decode(off_targets[best_idx]) if best_idx >= 0 else None
        return best, worst

    def both(self, guide: str, sets: dict, exclude_self: bool = False) -> dict:
        """True maxima on both strand sets, no early exit."""
        out = {}
        for k in ("fwd", "both"):
            v, w = self.max_cfd(guide, sets[k], None, exclude_self)
            out[f"max_cfd_{k}"] = v
            out[f"worst_{k}"] = w
        return out

    def count_hits(self, guide: str, off_targets: np.ndarray,
                   threshold: float = PUTATIVE_HIT_CFD,
                   exclude_self: bool = False) -> int:
        """Count genomic protospacers with CFD at or above ``threshold``."""
        g = encode(guide)
        if g.size != GUIDE_LEN or g.max() >= 4:
            raise ValueError(f"guide must be 20nt of ACGT, got {guide!r}")
        wg = self.w[self._pos, g]
        row = self._pos[None, :]
        total = 0
        self_removed = False
        for start in range(0, off_targets.shape[0], self.chunk):
            block = off_targets[start:start + self.chunk]
            scores = wg[row, block].prod(axis=1) * self.pam_weight
            count = int(np.count_nonzero(scores >= threshold))
            if exclude_self and not self_removed:
                # Remove only the intended occurrence. An identical sequence
                # elsewhere in the genome remains a genuine putative hit.
                if np.any((block == g).all(axis=1)):
                    count -= 1
                    self_removed = True
            total += max(count, 0)
        return total


def get_scorer(args) -> CfdScorer:
    for p in (args.mm_scores, args.pam_scores):
        if not os.path.exists(p):
            sys.exit(f"ERROR: cannot find {p}. The CFD stage needs the two "
                     f"Doench 2016 tables.")
    return CfdScorer(args.mm_scores, args.pam_scores)


def calc_cfd_reference(guide: str, off_target: str, mm_scores, pam_scores,
                       pam: str = "GG") -> float:
    """Original scalar CFD, retained so the vectorised path can be checked.

    Carried over from the pre-consolidation scripts. Not used in the pipeline;
    `selfcheck` exercises it against CfdScorer so it cannot rot unnoticed.
    """
    score = 1.0
    # The original helper's own complement map. It must include U, because the
    # substitution above has already turned T into U; the module-level rc()
    # translates ACGT only and would raise on a U.
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'U': 'A'}
    off_target = off_target.replace('T', 'U')
    guide = guide.replace('T', 'U')
    for i, sl in enumerate(off_target):
        if guide[i] != sl:
            score *= mm_scores['r' + guide[i] + ':d' + comp[sl] + ',' + str(i + 1)]
    return score * pam_scores[pam]


def cmd_selfcheck(args):
    """Verify the vectorised paths against the scalar references."""
    rng = np.random.default_rng(0)
    ctx = rng.integers(0, 4, size=(2000, CONTEXT_LEN), dtype=np.uint8)
    ctx[:, 24], ctx[:, 25], ctx[:, 26] = 1, 2, 2
    fast = calc_doench_vec(ctx)
    slow = np.array([calc_doench_score(decode(r)) for r in ctx])
    d1 = np.abs(fast - slow).max()
    print(f"  Doench vectorised vs scalar, n=2000 : max |diff| {d1:.3e}  "
          f"{'OK' if d1 < 1e-12 else 'FAIL'}")

    mm = _load_pickle(args.mm_scores)
    pam = _load_pickle(args.pam_scores)
    scorer = CfdScorer(args.mm_scores, args.pam_scores)
    guides = decode_many(rng.integers(0, 4, size=(50, GUIDE_LEN), dtype=np.uint8))
    offs = rng.integers(0, 4, size=(200, GUIDE_LEN), dtype=np.uint8)
    worst = 0.0
    for g in guides:
        v, w = scorer.max_cfd(g, offs, None)
        worst = max(worst, abs(v - calc_cfd_reference(g, w, mm, pam)))
    print(f"  CFD vectorised vs scalar, 50 guides : max |diff| {worst:.3e}  "
          f"{'OK' if worst < 1e-12 else 'FAIL'}")

    ok = abs(calc_doench_score(INSTALLED_CONTEXT) - INSTALLED_DOENCH) < 1e-12
    print(f"  installed guide Doench reproduces   : {'OK' if ok else 'FAIL'}")
    if d1 >= 1e-12 or worst >= 1e-12 or not ok:
        sys.exit("SELFCHECK FAILED")
    print("  all checks passed")


# --------------------------------------------------------------------------- #
# Search stages
# --------------------------------------------------------------------------- #

def stage1_search(n_candidates, threshold, batch, rng, verbose=True):
    """Sample random 30mer contexts (4nt + guide + CGG + 3nt), keep the best.

    Streams in batches; never materialises the full candidate list.
    """
    hits, done, t0 = [], 0, time.time()
    while done < n_candidates:
        m = min(batch, n_candidates - done)
        arr = rng.integers(0, 4, size=(m, CONTEXT_LEN), dtype=np.uint8)
        arr[:, 24], arr[:, 25], arr[:, 26] = 1, 2, 2      # fixed CGG PAM
        scores = calc_doench_vec(arr)
        for i in np.flatnonzero(scores >= threshold):
            hits.append((decode(arr[i]), float(scores[i])))
        done += m
    hits.sort(key=lambda h: h[1], reverse=True)
    if verbose:
        print(f"    stage 1: {len(hits):,}/{n_candidates:,} "
              f"({len(hits)/n_candidates*100:.5f}%) in {time.time()-t0:.0f}s")
    return hits


def stage3_tune(guide: str, pam: str = "CGG", top_n: int = 5):
    """All 4^4 x 4^3 = 16,384 flanking contexts, ranked by Doench.

    Returns (top_results, n_tied_at_optimum, all_scores). The model does not
    weight every flanking position, so the optimum is normally a large tie and
    any tied context may be chosen on cloning grounds instead.
    """
    starts = ["".join(p) for p in product(BASES, repeat=4)]
    ends = ["".join(p) for p in product(BASES, repeat=3)]
    middle = guide + pam
    contexts = [s + middle + e for s in starts for e in ends]
    arr = np.frombuffer("".join(contexts).encode().translate(ENC),
                        dtype=np.uint8).reshape(len(contexts), CONTEXT_LEN)
    scores = calc_doench_vec(arr)
    order = np.argsort(-scores, kind="stable")
    n_tied = int(np.count_nonzero(scores == scores[order[0]]))
    return ([(contexts[i], float(scores[i])) for i in order[:top_n]],
            n_tied, scores)


# --------------------------------------------------------------------------- #
# §4.2 — composition
# --------------------------------------------------------------------------- #

def _gg_overlapping(s: str, lo: int, hi: int) -> int:
    a = np.frombuffer(s.encode(), dtype=np.uint8)
    if a.size < 2:
        return 0
    isg = a == ord("G")
    return int((isg[:-1] & isg[1:])[lo:hi].sum())


def count_ngg(s: str) -> tuple[int, int]:
    """NGG target sites on each strand of s: a GG beginning at index 1..len-2."""
    hi = max(len(s) - 1, 0)
    return _gg_overlapping(s, 1, hi), _gg_overlapping(rc(s), 1, hi)


def at_pct(s: str) -> float:
    return (s.count("A") + s.count("T")) / len(s) * 100


def cmd_composition(args) -> dict:
    g = next(sequence for header, sequence in _fasta_with_headers(args.genome) if "chromosome=III" in header)
    n = g.count(CDEIII_ANCHOR)
    if n != 1:
        sys.exit(f"ERROR: CDEIII anchor found {n} times, expected 1.")
    a = g.find(CDEIII_ANCHOR)
    cdeI = g[a + OFF_CDEI_START:a + OFF_CDEI_END]
    cdeII = g[a + OFF_CDEI_END:a + OFF_CDEII_END]
    cdeIII = g[a + OFF_CDEIII_START:a + OFF_CDEIII_END]
    cen3 = g[a + OFF_CDEI_START:a + OFF_CDEIII_END]
    flank = (g[a + OFF_CDEI_START - args.flank:a + OFF_CDEI_START]
             + g[a + OFF_CDEIII_END:a + OFF_CDEIII_END + args.flank])

    print("=" * 74)
    print("§4.2  CEN3 ELEMENTS")
    print("=" * 74)
    print(f"  CDEI   ({len(cdeI):>3} bp)  {cdeI}     consensus RTCACRTG")
    print(f"  CDEII  ({len(cdeII):>3} bp)  {cdeII}")
    print(f"  CDEIII ({len(cdeIII):>3} bp)  {cdeIII}")
    if not (cdeI[1:6] == "TCACA" and cdeI[7] == "G"):
        print("  WARNING: CDEI does not match RTCACRTG; check the offsets.")

    regions = [("CDEI", cdeI), ("CDEII", cdeII), ("CDEIII", cdeIII),
               ("CEN3 (whole)", cen3), (f"flanks (2x{args.flank})", flank),
               ("genome", g)]
    print(f"\n  {'region':<18}{'length':>12}{'AT %':>9}{'GG|CC dinucs':>16}"
          f"{'NGG fwd':>10}{'NGG rev':>9}{'bp/site':>10}")
    print("  " + "-" * 84)
    res = {}
    for name, s in regions:
        f, r = count_ngg(s)
        dens = (len(s) * 2 / (f + r)) if (f + r) else float("inf")
        print(f"  {name:<18}{len(s):>12,}{at_pct(s):>9.1f}"
              f"{s.count('GG') + s.count('CC'):>16,}{f:>10,}{r:>9,}"
              f"{(f'{dens:,.1f}' if dens != float('inf') else 'none'):>10}")
        res[name] = {"len": len(s), "at": at_pct(s), "ngg_fwd": f, "ngg_rev": r,
                     "gg_cc": s.count("GG") + s.count("CC"),
                     "bp_per_site": None if dens == float("inf") else dens}

    i = cdeIII.find("CCG")
    print("\n" + "=" * 74)
    print("§4.2  THE ONLY PAM IN CEN3")
    print("=" * 74)
    print(f"  NGG motifs in the {len(cen3)} bp centromere: "
          f"{sum(count_ngg(cen3))}")
    print(f"  CDEIII  {cdeIII}")
    print(f"          {' ' * i}^^^  CCG at CDEIII positions {i+1}-{i+3}, "
          f"chrIII {CDE_COORDS['CDEIII'][0]+i:,}-{CDE_COORDS['CDEIII'][0]+i+2:,}")
    print("  Reverse complement CGG. This is the sole NGG motif in CEN3 and it")
    print("  is the conserved CBF3-binding core of CDEIII.")
    print()
    print("  CDEII contains no GG or CC dinucleotide on either strand, so it")
    print("  cannot contain an NGG motif at all. This follows from the AT-")
    print("  richness the Cse4 nucleosome requires: structural, not incidental.")
    print("  The one available PAM cannot be silently mutated to block recutting")
    print("  The available PAM lies within the conserved CDEIII core, and both")
    print("  edited alleles retain CDEIII, so a product edited via this site")
    print("  would retain the same target region.")

    res["_cdeIII_ccg_pos"] = i + 1
    res["_sequences"] = {"CDEI": cdeI, "CDEII": cdeII, "CDEIII": cdeIII}
    save_state(args, "composition.json", res)
    return res


# --------------------------------------------------------------------------- #
# §4.2 — native landscape
# --------------------------------------------------------------------------- #

def build_cen3_landscape(genome: str, flank: int = 1000) -> "pd.DataFrame":
    """Enumerate every NGG target site around CEN3, directly from the genome.

    This removes the dependency on pre-made cen3_pam_sites_*.csv files. Verified
    against them: all 104 sites in a 1 kb flank reproduce exactly, coordinates,
    protospacers and PAMs.

    Coordinate conventions, checked against the original CSVs:
      pam_start is the leftmost chromosome-III coordinate of the PAM, on BOTH
      strands. Cas9 cuts between protospacer positions 17 and 18, so the blunt
      cut midpoint is pam_start - 3.5 on the forward strand and pam_start + 5.5
      on the reverse.
    """
    import pandas as pd
    a = genome.find(CDEIII_ANCHOR)
    if a < 0:
        raise ValueError("CDEIII anchor not found; cannot locate CEN3")
    # chrIII coordinate = genome index + offset. The anchor begins at CDEIII
    # position 10, i.e. chrIII CDEIII_start + 9.
    offset = 0
    if a + 1 != CDE_COORDS["CDEIII"][0] + 9:
        raise ValueError("CEN3 reference sequence/coordinates do not match SGD chromosome III")

    lo = CEN3_COORDS[0] - flank - offset
    hi = CEN3_COORDS[1] + flank - offset
    rows = []
    for i in range(lo - WINDOW, hi + 1):
        w = genome[i:i + WINDOW]
        if len(w) < WINDOW or not set(w) <= set(BASES):
            continue
        if w[21:23] == "GG":
            rows.append((i + offset + 20, "+", w[:20], w[20:23],
                         genome[i - 4:i + WINDOW + 3]))
        v = rc(w)
        if v[21:23] == "GG":
            rows.append((i + offset, "-", v[:20], v[20:23],
                         rc(genome[i - 3:i + WINDOW + 4])))
    df = pd.DataFrame(rows, columns=["pam_start", "strand", "protospacer",
                                     "pam", "context30"])
    df["cut_mid"] = np.where(df.strand == "+", df.pam_start - 3.5,
                             df.pam_start + 5.5)
    # Window rule, recovered from the original cen3_pam_sites CSVs: a site is
    # in scope when its PAM start lies within `flank` of the CEN3 midpoint.
    # This reproduces those files exactly (104 sites at flank = 1000).
    mid = (CEN3_COORDS[0] + CEN3_COORDS[1]) / 2
    df = df[(df.pam_start - mid).abs() <= flank].copy()

    for name, (s, e) in CDE_COORDS.items():
        df[f"dist_{name}"] = np.where(
            (df.cut_mid >= s) & (df.cut_mid <= e), 0,
            np.minimum(np.abs(df.cut_mid - s),
                       np.abs(df.cut_mid - e)).astype(int))
    dists = df[[f"dist_{n}" for n in CDE_COORDS]]
    df["dist_nearest_element"] = dists.min(axis=1).astype(int)
    df["nearest_element"] = [list(CDE_COORDS)[i] for i in dists.values.argmin(1)]
    df["doench2014"] = [calc_doench_score(c) if len(c) == CONTEXT_LEN
                        else float("nan") for c in df.context30]
    return df.sort_values("pam_start").reset_index(drop=True)


def cmd_native(args) -> list[dict]:
    import pandas as pd
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    occurrences = get_protospacer_occurrences(args)

    if args.native_csv:
        frames = [pd.read_csv(p) for p in args.native_csv]
        cols = frames[0].columns
        df = (pd.concat([f[cols] for f in frames])
              .drop_duplicates(subset=["pam_start", "strand"])
              .reset_index(drop=True))
        print(f"[native] {len(df)} unique sites from {len(frames)} CSV file(s)")
    else:
        genome = next(sequence for header, sequence in _fasta_with_headers(args.genome) if "chromosome=III" in header)
        df = build_cen3_landscape(genome, args.flank)
        print(f"[native] {len(df)} sites enumerated from the genome "
              f"(CEN3 ± {args.flank:,} bp); no CSV needed")

    rows = []
    for _, r in df.iterrows():
        guide = str(r.protospacer).upper()
        d = scorer.both(guide, sets, exclude_self=True)
        d["n_putative_hits_both"] = scorer.count_hits(
            guide, occurrences, exclude_self=True)
        rows.append({"pam_start": int(r.pam_start), "strand": r.strand,
                     "protospacer": guide, "pam": r.pam,
                     "cut_mid": float(r.cut_mid),
                     "dist_nearest_element": int(r.dist_nearest_element),
                     "nearest_element": r.nearest_element,
                     "doench2014": float(r.doench2014), **d})
    out = pd.DataFrame(rows)
    out["ok_hdr"] = out.dist_nearest_element <= HDR_LIMIT
    out["ok_on"] = out.doench2014 >= DOENCH_MIN_NATIVE
    out["ok_off"] = out.max_cfd_both <= args.cfd
    out["usable"] = out.ok_hdr & out.ok_on & out.ok_off

    print(f"  fail position (>{HDR_LIMIT} bp)   : "
          f"{(~out.ok_hdr).sum()} of {len(out)}")
    print(f"  fail on-target (<{DOENCH_MIN_NATIVE})    : "
          f"{(~out.ok_on).sum()} of {len(out)}")
    print(f"  fail off-target (>{args.cfd}), both strands: "
          f"{(~out.ok_off).sum()} of {len(out)}")
    print(f"  USABLE                     : {int(out.usable.sum())}")
    print(f"  min max-CFD anywhere in the window: "
          f"fwd {out.max_cfd_fwd.min():.4f}  both {out.max_cfd_both.min():.4f}")
    best = out.loc[out.max_cfd_both.idxmin()]
    print(f"  most specific native site  : {best.protospacer} "
          f"(Doench {best.doench2014:.3f}, both {best.max_cfd_both:.4f})")
    print(f"  installed designed guide   : {INSTALLED_GUIDE} "
          f"(Doench {INSTALLED_DOENCH:.3f}, both {INSTALLED_CFD_BOTH:.4f})")

    inner = out[out.ok_hdr]
    for _, r in inner.iterrows():
        print(f"  site cutting within {HDR_LIMIT} bp: chrIII:{r.pam_start:,} "
              f"{r.strand}  {r.protospacer}+{r.pam}  in {r.nearest_element}  "
              f"Doench {r.doench2014:.3f}  CFD both {r.max_cfd_both:.3f}")

    path = os.path.join(args.state, f"native_rescored_sgd_{_reference_cache_tag(args)}.csv")
    out.to_csv(path, index=False)
    print(f"  -> {path}")
    return out


# --------------------------------------------------------------------------- #
# §4.3 — search, validate, tune, null
# --------------------------------------------------------------------------- #

def _matching_runs(runs, args):
    """Select only runs made with the current strand basis and CFD limit."""
    return [r for r in runs
            if r.get("screened_on", "fwd") == args.strands
            and r.get("cfd") is not None
            and np.isclose(float(r["cfd"]), float(args.cfd))
            and r.get("reference_sha256") == _sha256(args.genome)
            and ((args.top <= 0 and r.get("screened") == r.get("stage1"))
                 or (args.top > 0 and r.get("screened") ==
                     min(args.top, r.get("stage1", args.top))))]


def cmd_search(args) -> dict:
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    occurrences = get_protospacer_occurrences(args)
    store = os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")
    runs = json.load(open(store)) if os.path.exists(store) and not args.force else []
    # Threshold is part of the cache identity. A 0.10 run must never be reused
    # after the declared two-strand limit is changed to 0.20.
    done = {r["seed"] for r in _matching_runs(runs, args)}

    print(f"[search] screening both DNA strands at CFD <= {args.cfd}.")

    for seed in range(args.seed0, args.seed0 + args.runs):
        if seed in done:
            print(f"[search] seed {seed} ({args.strands}, CFD {args.cfd}): "
                  "cached, skipping")
            continue
        t0 = time.time()

        # Stage 1 is independent of the screening basis, so cache it: changing
        # --strands then costs only the CFD screen, not another full scan.
        hpath = os.path.join(args.state, f"hits_seed{seed}.pkl")
        hits = None
        if os.path.exists(hpath) and not args.force:
            blob = pickle.load(open(hpath, "rb"))
            if (blob["n_candidates"] == args.num_sequences
                    and blob["doench"] == args.doench):
                hits = blob["hits"]
                print(f"[search] seed {seed}: reusing {len(hits):,} cached "
                      f"stage-1 hits")
        if hits is None:
            print(f"[search] seed {seed}: {args.num_sequences:,} candidates")
            hits = stage1_search(args.num_sequences, args.doench, args.batch,
                                 np.random.default_rng(seed))
            pickle.dump({"hits": hits, "n_candidates": args.num_sequences,
                         "doench": args.doench}, open(hpath, "wb"))

        survivors = []
        screen_set = sets[args.strands]
        screen_hits = hits if args.top <= 0 else hits[:args.top]
        for i, (context, doench) in enumerate(screen_hits):
            guide = context[4:24]
            v, _ = scorer.max_cfd(guide, screen_set, args.cfd)
            if v <= args.cfd:
                d = scorer.both(guide, sets)
                d["n_putative_hits_both"] = scorer.count_hits(
                    guide, occurrences)
                tuned, n_tied, _ = stage3_tune(guide, top_n=1)
                survivors.append({"rank": i, "guide": guide, "context": context,
                                  "doench": doench, **d,
                                  "tuned_context": tuned[0][0],
                                  "tuned_doench": tuned[0][1],
                                  "tuned_ties": n_tied})
        runs.append({"seed": seed, "n_candidates": args.num_sequences,
                     "stage1": len(hits), "screened": len(screen_hits),
                     "stage2": len(survivors), "best_doench": hits[0][1],
                     "screened_on": args.strands, "cfd": args.cfd,
                      "reference_sha256": _sha256(args.genome),
                     "survivors": survivors, "secs": time.time() - t0})
        runs.sort(key=lambda r: (r.get("screened_on", "fwd"), r["seed"]))
        json.dump(runs, open(store, "w"), indent=1)
        print(f"    stage 2: {len(survivors)} survivors "
              f"[{time.time()-t0:.0f}s total]")

    matching = _matching_runs(runs, args)
    res = summarise_runs(matching, args)
    print_sequences(args)
    return res


def summarise_runs(runs, args) -> dict:
    s1 = np.array([r["stage1"] for r in runs], float)
    s2 = np.array([r["stage2"] for r in runs], float)
    N = runs[0]["n_candidates"]
    allg = [g for r in runs for g in r["survivors"]]
    cb = np.array([g["max_cfd_both"] for g in allg]) if allg else np.array([])

    print("\n" + "=" * 74)
    print(f"§4.3  SEARCH FUNNEL — {len(runs)} independent runs of {N:,}")
    print("=" * 74)
    print(f"  stage 1 (Doench >= {args.doench}): mean {s1.mean():,.0f}  "
          f"SD {s1.std(ddof=1):,.0f}  range {s1.min():,.0f}-{s1.max():,.0f}")
    print(f"          pass rate {s1.mean()/N*100:.5f}% = 1 in {N/s1.mean():,.0f}")
    print(f"  stage 2 (CFD <= {args.cfd}, {runs[0]['screened_on']} strand"
          f"{'s' if runs[0]['screened_on']=='both' else ''}): "
          f"mean {s2.mean():.1f}  SD {s2.std(ddof=1):.1f}  "
          f"range {s2.min():.0f}-{s2.max():.0f}  total {s2.sum():.0f}")
    if s2.mean() > 0:
        print(f"  overall yield: 1 usable guide per {N/s2.mean():,.0f} sampled")
    else:
        print("  overall yield: NO SURVIVORS in any run.")
        print(f"  Nothing passed the uniform both-strand CFD <= {args.cfd} filter.")
    if s2.mean() > 0:
        print("\n  The stage-2 count varies between runs and is quoted as a mean.")
    else:
        print("\n  The stage-2 result was consistently zero across all runs.")
    print("  The stage-1 count varies by about one per cent.")
    if allg:
        print(f"\n  {len(allg)} survivors pooled, two-strand CFD: "
              f"min {cb.min():.4f}  median {np.median(cb):.4f}  max {cb.max():.4f}")
        print(f"  clearing {args.cfd} on BOTH strands: {(cb <= args.cfd).sum()} "
              f"of {len(cb)}")
        print(f"  more specific than the installed guide "
              f"({INSTALLED_CFD_BOTH:.4f}): {(cb < INSTALLED_CFD_BOTH).sum()} "
              f"of {len(cb)}")
    path = os.path.join(args.state, f"survivors_pooled_sgd_{_reference_cache_tag(args)}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "guide", "doench", "max_cfd_fwd", "max_cfd_both",
                    "tuned_doench", "tuned_ties"])
        for r in runs:
            for g in r["survivors"]:
                w.writerow([r["seed"], g["guide"], g["doench"],
                            g["max_cfd_fwd"], g["max_cfd_both"],
                            g["tuned_doench"], g["tuned_ties"]])
    print(f"  -> {path}")
    return {"n_runs": len(runs), "stage1_mean": float(s1.mean()),
            "stage1_min": float(s1.min()), "stage1_max": float(s1.max()),
            "stage2_mean": float(s2.mean()), "stage2_min": float(s2.min()),
            "stage2_max": float(s2.max()), "n_candidates": N}


def cmd_validate(args) -> dict:
    guide = args.target.upper()
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    tuned, n_tied, scores = stage3_tune(guide, top_n=args.top_n)
    np.save(os.path.join(args.state, f"context_scores_sgd_{_reference_cache_tag(args)}.npy"), scores)

    print("=" * 74)
    print(f"§4.3  VALIDATE  {guide} + CGG")
    print("=" * 74)
    print("  best flanking contexts:")
    for ctx, sc in tuned:
        print(f"    {ctx}  {sc:.10f}")
    print(f"    ({n_tied} of 16,384 contexts tie at the optimum)")
    print(f"  across all 16,384: worst {scores.min():.6f}  "
          f"median {np.median(scores):.6f}  best {scores.max():.6f}")

    if guide == INSTALLED_GUIDE:
        got = calc_doench_score(INSTALLED_CONTEXT)
        ok = "OK" if abs(got - INSTALLED_DOENCH) < 1e-12 else "MISMATCH"
        pct = (scores < got).mean() * 100
        print(f"\n  installed context {INSTALLED_CONTEXT}")
        print(f"    recorded Doench {INSTALLED_DOENCH:.16f}")
        print(f"    recomputed      {got:.16f}   [{ok}]")
        print(f"    {pct:.2f}th percentile of the 16,384; "
              f"+{got-np.median(scores):.4f} vs median, "
              f"{scores.max()-got:.4f} below the optimum")

    d = scorer.both(guide, sets)
    print(f"\n  off-target maxima (no early exit):")
    for k in ("fwd", "both"):
        w = d[f"worst_{k}"]
        mm = n_mismatch(guide, w)
        seed = [i for i in mm if i >= 13]
        print(f"    {k:<5} ({sets[k].shape[0]:>7,} protospacers): "
              f"{d[f'max_cfd_{k}']:.10f} vs {w}")
        print(f"          {len(mm)}/20 mismatches at {mm}, "
              f"{len(seed)} in the PAM-proximal seed")
    print(f"  verdict at {args.cfd}: "
          f"fwd {'PASS' if d['max_cfd_fwd'] <= args.cfd else 'FAIL'}, "
          f"both {'PASS' if d['max_cfd_both'] <= args.cfd else 'FAIL'}")
    if guide == INSTALLED_GUIDE:
        print(f"    recorded fwd  {INSTALLED_CFD_FWD:.10f} "
              f"(delta {d['max_cfd_fwd']-INSTALLED_CFD_FWD:+.10f})")
        print(f"    recorded both {INSTALLED_CFD_BOTH:.10f} "
              f"(delta {d['max_cfd_both']-INSTALLED_CFD_BOTH:+.10f})")
    res = {"guide": guide, "n_tied": n_tied, **d,
           "context_min": float(scores.min()),
           "context_median": float(np.median(scores)),
           "context_max": float(scores.max())}
    save_state(args, "validate.json", res)
    return res


def cmd_tune(args):
    for guide in args.target.upper().split(","):
        guide = guide.strip()
        tuned, n_tied, scores = stage3_tune(guide, top_n=args.top_n)
        print(f"\nTUNE  {guide} + CGG")
        for ctx, sc in tuned:
            print(f"  {ctx}  {sc:.10f}")
        print(f"  ({n_tied} of 16,384 tie; worst {scores.min():.6f}, "
              f"median {np.median(scores):.6f})")


def cmd_null(args) -> dict:
    paths = {k: os.path.join(args.state, f"null_sgd_{_reference_cache_tag(args)}_{k}.npy") for k in ("fwd", "both")}
    cached = all(os.path.exists(p) for p in paths.values())
    if cached and not args.force:
        v = {k: np.load(p) for k, p in paths.items()}
        if len(v["fwd"]) == args.null_n:
            print(f"[null] cached (n = {args.null_n:,}), skipping. "
                  f"--force to recompute.")
            return {k: {"median": float(np.median(a))} for k, a in v.items()}

    sets = get_protospacers(args)
    scorer = get_scorer(args)
    rng = np.random.default_rng(args.null_seed)
    arr = rng.integers(0, 4, size=(args.null_n, GUIDE_LEN), dtype=np.uint8)
    guides = decode_many(arr)
    print("=" * 74)
    print(f"§4.3  RANDOM-GUIDE NULL, n = {args.null_n:,}")
    print("=" * 74)
    res = {}
    for k in ("fwd", "both"):
        v = np.array([scorer.max_cfd(g, sets[k], None)[0] for g in guides])
        np.save(os.path.join(args.state, f"null_sgd_{_reference_cache_tag(args)}_{k}.npy"), v)
        sel = INSTALLED_CFD_FWD if k == "fwd" else INSTALLED_CFD_BOTH
        pct = (v < sel).mean() * 100
        print(f"  {k:<5}: median {np.median(v):.4f}  "
              f"IQR {np.percentile(v,25):.4f}-{np.percentile(v,75):.4f}  "
              f"min {v.min():.4f}")
        print(f"         {(v <= args.cfd).mean()*100:.2f}% clear {args.cfd}; "
              f"installed guide {sel:.4f} is at the {pct:.1f}th percentile")
        res[k] = {"median": float(np.median(v)),
                  "pct_clearing": float((v <= args.cfd).mean() * 100),
                  "installed_percentile": float(pct)}
    save_state(args, "null.json", res)
    return res


# --------------------------------------------------------------------------- #
# Published mCAL targets versus the installed synthetic landing pad
# --------------------------------------------------------------------------- #

def cmd_compare_mcal(args):
    """Score mCAL Fig. 1C u1/u2 and our installed target, without new search.

    CFD is evaluated against native reference-genome NGG sites on both strands;
    it is independent of flanking sequence context. Since mCAL Fig. 1C does
    not supply a single definitive 30mer context for each installation, Doench
    is reported as a *hypothetical context optimisation*, not as an experimentally
    realised score for the published constructs.
    """
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    candidates = [("Designed CEN3", INSTALLED_GUIDE, "CGG")]
    candidates += [(name, guide, pam) for name, (guide, pam) in MCAL_GUIDES.items()]
    rows = []
    for name, guide, pam in candidates:
        if len(guide) != 20 or len(pam) != 3 or pam[1:] != "GG":
            raise ValueError(f"Invalid guide/PAM from published comparison: {name}")
        d = scorer.both(guide, sets)
        tuned, ties, scores = stage3_tune(guide, pam=pam, top_n=1)
        is_installed = guide == INSTALLED_GUIDE
        row = {
            "target": name,
            "source": "Bliss thesis installed target" if is_installed else "Finnigan & Thorner 2016, Fig. 1C",
            "protospacer_20nt": guide,
            "PAM": pam,
            "max_CFD_both_strands": d["max_cfd_both"],
            "worst_predicted_genomic_protospacer": d["worst_both"],
            "CFD_threshold": args.cfd,
            "passes_CFD_threshold": d["max_cfd_both"] <= args.cfd,
            "published_installed_context_30nt": INSTALLED_CONTEXT if is_installed else "",
            "installed_context_Doench": calc_doench_score(INSTALLED_CONTEXT) if is_installed else "",
            "hypothetical_max_context_Doench": float(scores.max()),
            "hypothetical_median_context_Doench": float(np.median(scores)),
            "hypothetical_min_context_Doench": float(scores.min()),
            "theoretical_optimal_context_30nt": tuned[0][0],
            "number_contexts_tied_for_optimum": ties,
            "passes_Doench_threshold_with_hypothetical_optimum": float(scores.max()) >= args.doench,
        }
        rows.append(row)

    path = os.path.join(args.outdir, "mcal_published_guide_comparison.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 78)
    print("PUBLISHED mCAL LANDING-PAD GUIDE COMPARISON")
    print("=" * 78)
    print("Published mCAL sequences: Finnigan & Thorner (2016), Figure 1C.")
    print("CFD uses the native reference genome (BOTH strands; worst NGG target).")
    print("mCAL context scores are HYPOTHETICAL, not reported experimental scores.")
    print(f"{'Target':<27} {'PAM':>3} {'CFD max':>10} {'installed D.':>14} {'possible D. max':>15}")
    for r in rows:
        ins = r["installed_context_Doench"]
        ins = f"{ins:.4f}" if isinstance(ins, float) else "n/a"
        print(f'{r["target"]:<27} {r["PAM"]:>3} {r["max_CFD_both_strands"]:10.4f} {ins:>14} {r["hypothetical_max_context_Doench"]:15.4f}')
    print(f"CSV written: {path}")
    make_mcal_figures(args, rows)
    write_mcal_methods(args, rows)

    print("NOTE: Doench scores require 30 nt of context; the program does not")
    print("equate an optimised hypothetical mCAL context to its actual genomic context.")
    return rows



def make_mcal_figures(args, rows):
    """Descriptive, publication-resolution comparisons, without fictitious tests."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["target"] for r in rows]
    x = np.arange(len(rows))
    cfd = [float(r["max_CFD_both_strands"]) for r in rows]
    best = [float(r["hypothetical_max_context_Doench"]) for r in rows]
    med = [float(r["hypothetical_median_context_Doench"]) for r in rows]
    low = [float(r["hypothetical_min_context_Doench"]) for r in rows]
    actual = float(rows[0]["installed_context_Doench"])
    plt.rcParams.update({"font.size": 11, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x, cfd, color=["#42856c", "#9c9ca5", "#9c9ca5"])
    ax.axhline(args.cfd, color="#b14a4a", linestyle="--", label=f"Specified CFD ceiling ({args.cfd:g})")
    ax.set_xticks(x, names)
    ax.set_ylabel("Worst predicted genomic off-target CFD (lower is better)")
    ax.set_ylim(0, max([args.cfd] + cfd)*1.22)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir,"Figure_mCAL_A_genome_wide_CFD.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, (lo, median, hi) in enumerate(zip(low, med, best)):
        ax.plot([i,i], [lo,hi], color="#9c9ca5", linewidth=5, alpha=.75)
        ax.scatter(i, median, color="#424b54", zorder=4, label="Median of theoretical contexts" if i==0 else None)
        ax.scatter(i, hi, facecolor="white", edgecolor="#353d45", zorder=5,
                   label="Maximum of theoretical contexts" if i==0 else None)
    ax.scatter(0, actual, color="#357f68", marker="*", s=180, zorder=6,
               label="Actually installed context (our target)")
    ax.axhline(args.doench, color="#b14a4a", ls="--", label=f"Specified Doench cutoff ({args.doench:g})")
    ax.set_xticks(x, names)
    ax.set_ylim(max(0, min(low)-.05), min(1.01,max(best)+.015))
    ax.set_ylabel("Doench 2014 prediction (higher is better)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir,"Figure_mCAL_B_theoretical_contexts.png"))
    plt.close(fig)
    print("Saved mCAL figure A (CFD) and B (theoretical Doench contexts), PNG, to:",args.outdir)


def write_mcal_methods(args, rows):
    """Document what is measurable and why n=3 guides has no valid significance test."""
    out = os.path.join(args.outdir, "mCAL_comparison_methods_and_limitations.txt")
    with open(out,"w") as f:
        f.write("mCAL published synthetic target comparison\n")
        f.write("Finnigan & Thorner (2016) mCAL, Figure 1C: u1 from SEPT9; u2 from MMP23A.\n")
        f.write("Published protospacers/PAMs are explicitly listed in the CSV.\n")
        f.write("Genome-wide CFD: score each guide against unique NGG-adjacent 20mers on both strands of the supplied S288C FASTA; report maximum.\n")
        f.write("Doench 2014: 30nt context is required. Only the installed 30nt context is known for our guide.\n")
        f.write("For all guides, hypothetical 4nt-upstream and 3nt-downstream contexts (16,384) are enumerated; these are not mCAL's measured or installed on-target contexts.\n")
        f.write(f"Predetermined cutoffs: Doench >= {args.doench}, max CFD <= {args.cfd}. These are model-defined decision criteria, not calibrated biological probabilities.\n")
        f.write("STATISTICAL INTERPRETATION: exactly three purposively selected guide sequences are compared. No biological replicates,\n")
        f.write("no independent experimental cutting-efficiency measurements, and no sampling frame of published targets are supplied.\n")
        f.write("Therefore inferential p-values, bootstrapped confidence intervals, and tests claiming algorithmic superiority would be invalid.\n")
        f.write("Report descriptive score differences and threshold classifications only. Context distributions are exhaustive enumerations, not random replicates.\n")
        f.write("For experimental publication, calculate exact-binomial/Wilson CIs for correctly sequence-verified edits per independent transformation;\n")
        f.write("analyse independent transformation-to-transformation variability; use the fluctuation assay's profile-likelihood intervals,\n")
        f.write("and if testing genotype effects, fit a rate model to independent fluctuation cultures with appropriate multiple-comparison correction.\n")
        f.write("To assess algorithmic generality, compare independent generated candidates against matched random candidate searches under equal computational budgets;\n")
        f.write("do not treat guides, genomic sites, or individual contexts as biological replicates.\n")
    template = os.path.join(args.outdir, "experimental_editing_counts_TEMPLATE.csv")
    if not os.path.exists(template):
        with open(template,"w",newline="") as f:
            f.write("locus,allele,transformation,screened,correct\n")
    print("Saved methods and statistical limitations:",out)
    print("Editing-counts template:",template)



def cmd_editing_stats(args):
    """Summarise observed editing counts with independent-transformation units.

    Required CSV columns: locus, allele, transformation, screened, correct.
    For every transformation, 'correct' means sequence-confirmed exact edit.
    """
    if not args.editing_counts:
        raise SystemExit("Supply --editing-counts FILE.csv with columns locus,allele,transformation,screened,correct. A blank template is in the figure directory after compare-mcal.")
    from statistics import NormalDist
    import pandas as pd
    data = pd.read_csv(args.editing_counts)
    required = {"locus","allele","transformation","screened","correct"}
    if not required.issubset(data.columns):
        raise ValueError("Missing required columns: " + ", ".join(sorted(required-set(data.columns))))
    for c in ("screened","correct"):
        data[c] = pd.to_numeric(data[c], errors="raise")
    if ((data.screened <= 0) | (data.correct < 0) | (data.correct > data.screened) |
        (data.screened % 1 != 0) | (data.correct % 1 != 0)).any():
        raise ValueError("screened and correct must be integer counts, with 0 <= correct <= screened and screened > 0")
    if data.duplicated(["locus","allele","transformation"]).any():
        raise ValueError("One row per independently performed transformation and allele is required")
    z = NormalDist().inv_cdf(0.975)
    def wilson(k,n):
        ph = k/n; den=1+z*z/n
        return ((ph+z*z/(2*n)-z*((ph*(1-ph)/n+z*z/(4*n*n))**.5))/den,
                (ph+z*z/(2*n)+z*((ph*(1-ph)/n+z*z/(4*n*n))**.5))/den)
    results=[]
    for (locus,allele), g in data.groupby(["locus","allele"],sort=True):
        n=int(g.screened.sum()); k=int(g.correct.sum()); lo,hi=wilson(k,n)
        results.append({"locus":locus,"allele":allele,"independent_transformations":len(g),
                        "correct":k,"screened":n,"observed_fraction":k/n,
                        "wilson_95_low_conditional":lo,"wilson_95_high_conditional":hi,
                        "min_transform_fraction":float((g.correct/g.screened).min()),
                        "max_transform_fraction":float((g.correct/g.screened).max()),
                        "caution":"Wilson intervals treat colonies as independent; review between-transformation variation separately."})
    out=os.path.join(args.outdir,"experimental_editing_summary.csv")
    pd.DataFrame(results).to_csv(out,index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print("Saved:",out)
    print("NOTE: no p-values: transformations are the replication units; simple pooled-colony tests can be pseudoreplicated.")
    return results


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style():
    """Apply the shared thesis figure typography."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 29,
        "axes.labelsize": 29,
        "xtick.labelsize": 29,
        "ytick.labelsize": 29,
        "legend.fontsize": 25,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt


def _floating_axes(ax):
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_position(("outward", 5))
    ax.spines["bottom"].set_position(("outward", 5))


def _figure_data(args):
    """Load the common native-site, survivor, and run tables."""
    import pandas as pd
    all_runs = json.load(open(os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")))
    runs = _matching_runs(all_runs, args)
    if not runs:
        sys.exit(f"ERROR: runs.json holds no runs screened on '{args.strands}'.")
    survivors = pd.DataFrame([g for r in runs for g in r["survivors"]])
    native = pd.read_csv(os.path.join(args.state, f"native_rescored_sgd_{_reference_cache_tag(args)}.csv"))
    return runs, survivors, native


def _designed_or_installed(survivors):
    """Return designed survivors or the installed guide for comparison.

    A strict both-strand screen can validly produce zero survivors. Downstream
    descriptive figures must therefore not assume that the pooled dataframe
    has columns. The fallback is labelled as a comparison, never as a pass.
    """
    import pandas as pd
    if not survivors.empty:
        return survivors.copy(), False
    return pd.DataFrame([{
        "guide": INSTALLED_GUIDE,
        "doench": INSTALLED_DOENCH,
        "max_cfd_both": INSTALLED_CFD_BOTH,
    }]), True


def _ensure_hit_counts(args, survivors, native):
    """Backfill hit counts when figures are made from older cached runs."""
    occurrences = scorer = None
    if "n_putative_hits_both" not in native.columns:
        scorer = get_scorer(args)
        occurrences = get_protospacer_occurrences(args)
        native = native.copy()
        native["n_putative_hits_both"] = [
            scorer.count_hits(str(g), occurrences, exclude_self=True)
            for g in native.protospacer]
    if "n_putative_hits_both" not in survivors.columns:
        if occurrences is None:
            scorer = get_scorer(args)
            occurrences = get_protospacer_occurrences(args)
        survivors = survivors.copy()
        survivors["n_putative_hits_both"] = [
            scorer.count_hits(str(g), occurrences)
            for g in survivors.guide]
    return survivors, native


def _top_genome_wide_natural_sites(args, n=100):
    """Return the highest-Doench natural NGG sites across the whole genome.

    Both DNA strands are scanned. Candidate ranking uses predicted cutting
    efficiency only; whole-genome CFD specificity is then calculated for the
    selected guides and displayed on the second axis. Results are cached.
    """
    import pandas as pd
    cache = os.path.join(args.state, f"top_{n}_genome_wide_natural_sgd_{_reference_cache_tag(args)}.csv")
    if os.path.exists(cache) and not args.force:
        cached = pd.read_csv(cache)
        if len(cached) == n:
            return cached

    candidates = []
    for record_index, sequence in enumerate(
            _scoring_reference_records(args)):
        for strand, oriented in (("+", sequence), ("-", rc(sequence))):
            arr = encode(oriented)
            if arr.size < CONTEXT_LEN:
                continue
            contexts = np.lib.stride_tricks.sliding_window_view(
                arr, CONTEXT_LEN)
            valid = ((contexts[:, 25] == 2) & (contexts[:, 26] == 2)
                     & np.all(contexts < 4, axis=1))
            selected = contexts[valid]
            if not len(selected):
                continue
            scores = calc_doench_vec(selected)
            keep = min(max(n * 3, n), len(scores))
            indices = np.argpartition(scores, -keep)[-keep:]
            for context, score in zip(selected[indices], scores[indices]):
                candidates.append({
                    "record": record_index,
                    "strand": strand,
                    "guide": decode(context[4:24]),
                    "doench2014": float(score),
                })

    ranked = (pd.DataFrame(candidates)
              .sort_values("doench2014", ascending=False)
              .drop_duplicates("guide")
              .head(n)
              .reset_index(drop=True))
    if len(ranked) < n:
        raise RuntimeError(f"Only {len(ranked)} unique natural NGG guides were found")

    scorer = get_scorer(args)
    sets = get_protospacers(args)
    cfd = [scorer.both(str(guide), sets, exclude_self=True)
           for guide in ranked.guide]
    ranked["max_cfd_both"] = [result["max_cfd_both"] for result in cfd]
    ranked.to_csv(cache, index=False)
    return ranked







FIGURE_42_PALETTES = {
    # Monotonic lightening through the sequential filters: the complete
    # generated pool is darkest and the final survivor bar is lightest.
    "i":  ("#9B536A", "#B8798C", "#D2A2AF"),
}


def figure_4_4_thesis(args, palette_name="i"):
    """Create thesis Figure 4.4, showing filtering and generated-versus-natural sites.

    Panel A: how many candidates survive each filter.
    Panel B: the 100 naturally occurring sites with the highest predicted cut
             efficiency and the 25 best generated guides on the same axes.
    """
    import pandas as pd
    plt = _style()
    all_runs = json.load(open(os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")))
    runs = _matching_runs(all_runs, args)
    if not runs:
        sys.exit(f"ERROR: runs.json holds no runs screened on '{args.strands}'. "
                 f"Run `search --strands {args.strands} --cfd {args.cfd}` first.")
    if len(runs) != len(all_runs):
        print(f"[figures] using {len(runs)} of {len(all_runs)} runs in "
              f"runs.json (those screened on {args.strands} at CFD <= {args.cfd})")

    s1 = np.array([r["stage1"] for r in runs], float)
    s2 = np.array([r["stage2"] for r in runs], float)
    N = runs[0]["n_candidates"]
    surv = pd.DataFrame([g for r in runs for g in r["survivors"]])
    if surv.empty:
        surv = pd.DataFrame(columns=["guide", "doench", "max_cfd_both"])
    nat = _top_genome_wide_natural_sites(args, n=100)

    # The natural comparison asks about the upper tail of cutting efficiency
    # across all genomic PAM sites, so all 100 preselected sites are shown.
    # Generated guides have already passed both filters; their displayed rank
    # prioritises predicted cutting efficiency and then lower maximum CFD.
    nat_top = nat.sort_values(
        ["doench2014", "max_cfd_both"], ascending=[False, True]).head(100)
    surv_top = surv[surv.guide != INSTALLED_GUIDE].sort_values(
        ["doench", "max_cfd_both"], ascending=[False, True]).head(25)

    fig = plt.figure(figsize=(20.0, 9.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.46)

    # ---- A: filtering process -------------------------------------------- #
    axA = fig.add_subplot(gs[0])
    vals = [N, s1.mean(), max(s2.mean(), 0.3)]
    stage_labels = ["Generated", "High Cut Efficiency", "Low Off-Target"]
    y = np.arange(len(vals))[::-1]
    process_colours = FIGURE_42_PALETTES[palette_name]
    axA.barh(y, vals, height=0.58, color=process_colours,
             edgecolor="black", linewidth=0.6)
    axA.set_xscale("log")
    axA.set_yticks(y, stage_labels, fontsize=29)
    axA.set_xlabel("Number of sequences")
    axA.text(0.0, 1.03, "a", transform=axA.transAxes, fontsize=29,
             fontweight="bold", ha="left", va="bottom")
    # Arrows show that each row is the output passed into the next filter.
    for upper, lower in zip(y[:-1], y[1:]):
        axA.annotate("", xy=(0.02, lower + 0.32), xytext=(0.02, upper - 0.32),
                     xycoords=("axes fraction", "data"),
                     arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.8))
    _floating_axes(axA)
    # ---- B: designed vs natural ------------------------------------------- #
    axB = fig.add_subplot(gs[1])
    marker_size = 200
    natural_colour = "#7A7A7A"
    # Deliberately reuse the final bar colour for every "Top designed" mark.
    designed_colour = process_colours[-1]
    axB.scatter(nat_top.max_cfd_both, nat_top.doench2014, s=marker_size, c=natural_colour,
                edgecolor="0.25", linewidth=0.3, zorder=2,
                label=f"Top naturally occurring (n = {len(nat_top)})")
    axB.scatter(surv_top.max_cfd_both, surv_top.doench, s=marker_size, c=designed_colour,
                edgecolor="black", linewidth=0.4, zorder=3,
                label=f"Top generated (n = {len(surv_top)})")
    all_x = np.r_[nat_top.max_cfd_both.to_numpy(float),
                  surv_top.max_cfd_both.to_numpy(float)]
    all_y = np.r_[nat_top.doench2014.to_numpy(float),
                  surv_top.doench.to_numpy(float)]
    xpad = max(0.015, 0.07 * np.ptp(all_x))
    ypad = max(0.015, 0.12 * np.ptp(all_y))
    axB.set_xlim(max(0, all_x.min() - xpad), min(1, all_x.max() + xpad))
    axB.set_ylim(max(0, all_y.min() - ypad), 1.0)
    axB.set_xlabel("Off-target score (CFD - lower better)")
    axB.set_ylabel("Cut efficiency (Doench - higher better)")
    # Labels are anchored outside the densest point clouds and protected by a
    # white background so text cannot collide visually with the observations.
    designed_label = f"Top generated (n = {len(surv_top)})"
    axB.text(0.97, 0.97, designed_label,
             transform=axB.transAxes, fontsize=25, color=designed_colour,
             ha="right", va="top", fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5))
    axB.text(0.97, 0.05, f"Top naturally occurring (n = {len(nat_top)})",
             transform=axB.transAxes, fontsize=25, color="0.35",
             ha="right", va="bottom", fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5))
    axB.text(0.0, 1.03, "b", transform=axB.transAxes, fontsize=29,
             fontweight="bold", ha="left", va="bottom")
    _floating_axes(axB)

    output_path = os.path.join(
        args.outdir,
        "Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.png",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    # Vector copy for journal submission (G3 prefers vector charts).
    fig.savefig(output_path[:-4] + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] Figure 4.4 — {len(runs)} runs, stage1 {s1.mean():,.0f}, "
          f"stage2 {s2.mean():.1f}, top {len(surv_top)} designed vs "
          f"top {len(nat_top)} natural; CFD scores search the whole genome")
















def print_sequences(args):
    """Final block: the actual sequences, with their scores, ready to order.

    `all` calls both search and figures, so guard against printing twice.
    """
    if getattr(args, "_sequences_printed", False):
        return
    args._sequences_printed = True
    import pandas as pd
    store = os.path.join(args.state, f"runs.sgd_{_reference_cache_tag(args)}.json")
    nat_path = os.path.join(args.state, f"native_rescored_sgd_{_reference_cache_tag(args)}.csv")
    if not os.path.exists(store):
        return
    runs = _matching_runs(json.load(open(store)), args)
    if not runs:
        return
    surv = pd.DataFrame([g for r in runs for g in r["survivors"]])

    print("\n" + "=" * 78)
    print("SEQUENCES")
    print("=" * 78)
    print("  Doench = predicted cutting efficiency, higher is better (max 1).")
    print("  CFD    = worst match anywhere else in the genome, lower is better.")
    print("           all filtering and ranking use the both-strand maximum.\n")

    print("  INSTALLED IN THE LANDING-PAD STRAINS")
    print(f"    protospacer   {INSTALLED_GUIDE} + CGG")
    print(f"    30mer context {INSTALLED_CONTEXT}")
    print(f"    Doench {INSTALLED_DOENCH:.4f}   "
          f"CFD both {INSTALLED_CFD_BOTH:.4f}")

    if not surv.empty:
        surv = surv.sort_values("max_cfd_both").reset_index(drop=True)
        print(f"\n  DESIGNED CANDIDATES FROM THIS RUN "
              f"({len(surv)} from {len(runs)} runs, most specific first)")
        print(f"    {'#':<3}{'protospacer':<24}{'Doench':>8}"
              f"{'CFD both':>10}   {'context to order (30mer)':<32}")
        print("    " + "-" * 87)
        for i, r in surv.iterrows():
            mark = " *" if r.max_cfd_both < INSTALLED_CFD_BOTH else "  "
            ctx = r.get("tuned_context", "")
            if not isinstance(ctx, str) or not ctx:
                # older cached runs did not store it; it is cheap to recover
                ctx = stage3_tune(r.guide, top_n=1)[0][0][0]
            print(f"    {i+1:<3}{r.guide + ' + CGG':<24}{r.doench:>8.4f}"
                  f"{r.max_cfd_both:>10.4f}{mark} "
                  f"{ctx:<32}")
        n_better = int((surv.max_cfd_both < INSTALLED_CFD_BOTH).sum())
        print(f"    * = more specific than the installed guide "
              f"({n_better} of {len(surv)})")

    if os.path.exists(nat_path):
        nat = pd.read_csv(nat_path).sort_values("max_cfd_both").head(3)
        print(f"\n  BEST NATURAL SITES NEAR CEN3, FOR COMPARISON "
              f"(none is usable)")
        print(f"    {'protospacer':<24}{'Doench':>8}{'CFD both':>10}"
              f"   {'why it fails':<40}")
        print("    " + "-" * 84)
        for _, r in nat.iterrows():
            why = []
            if not r.ok_hdr:
                why.append(f"cuts {r.dist_nearest_element} bp away")
            if not r.ok_on:
                why.append("too inefficient")
            if not r.ok_off:
                why.append("off-target too high")
            print(f"    {r.protospacer + ' + ' + str(r.pam):<24}"
                  f"{r.doench2014:>8.4f}{r.max_cfd_both:>10.4f}   "
                  f"{'; '.join(why):<40}")
    print("=" * 78)



# --------------------------------------------------------------------------- #
# Sequence-score maps
# --------------------------------------------------------------------------- #



















def cmd_figures(args):
    """Create only the figure used in the submitted thesis."""
    figure_4_4_thesis(args, palette_name="i")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def find_input(name: str, explicit: str | None, roots: list[str]) -> str | None:
    """Locate an input file without requiring the user to pass a path.

    An explicit --flag always wins. Otherwise look for `name` in each root and
    one level below it, so a layout like
        project/script.py
        project/Yeast_Chr_Seqs/SGD_chromosomes.fna
    resolves with no configuration. Returns None if not found; callers decide
    whether that is fatal.
    """
    if explicit:
        return explicit if os.path.exists(explicit) else None
    import glob
    for root in roots:
        direct = os.path.join(root, name)
        if os.path.exists(direct):
            return direct
        hits = sorted(glob.glob(os.path.join(root, "*", name)))
        if hits:
            return hits[0]
    return None


def resolve_inputs(args) -> None:
    """Resolve required inputs from this script's own Additional Files folder.

    By default the repository layout is:

        Synthetic_Cut_Site_Generator_FINAL.py
        Synthetic_Cut_Site_Generator_FINAL Additional Files/
            SGD_chromosomes.fna
            mismatch_score.pkl
            pam_scores.pkl

    Explicit command-line paths override these defaults. The script does not
    search unrelated sibling folders, so a cloned repository behaves
    predictably on another computer.
    """
    state_dir = os.path.abspath(args.state)

    defaults = {
        "genome": os.path.join(state_dir, DEFAULT_GENOME),
        "mm_scores": os.path.join(state_dir, "mismatch_score.pkl"),
        "pam_scores": os.path.join(state_dir, "pam_scores.pkl"),
    }

    requested = {
        "genome": args._genome,
        "mm_scores": args._mm_scores,
        "pam_scores": args._pam_scores,
    }

    missing = []
    found = []

    for attr in ("genome", "mm_scores", "pam_scores"):
        candidate = requested[attr] if requested[attr] else defaults[attr]
        candidate = os.path.abspath(candidate)
        if os.path.exists(candidate):
            setattr(args, attr, candidate)
            found.append((attr, candidate))
        else:
            flag = {
                "genome": "--genome",
                "mm_scores": "--mm-scores",
                "pam_scores": "--pam-scores",
            }[attr]
            missing.append(f"{candidate} ({flag})")

    # Native CEN3 site tables are optional. The script reconstructs them
    # directly from whole_genes.fna when no CSVs are supplied.
    args.native_csv = []
    if args._native_csv:
        missing_csv = [os.path.abspath(p) for p in args._native_csv
                       if not os.path.exists(p)]
        if missing_csv:
            missing.extend(f"{p} (--native-csv)" for p in missing_csv)
        else:
            args.native_csv = [os.path.abspath(p) for p in args._native_csv]
            found.extend(("native CSV", p) for p in args.native_csv)

    print("Inputs")
    print("------")
    for label, path in found:
        print(f"  {label:<32} {path}")
    if not args.native_csv:
        print(f"  {'native CEN3 site table':<32} built directly from chromosome III in SGD_chromosomes.fna")
    for item in missing:
        print(f"  MISSING: {item}")
    print(f"  {'state (cache + results)':<32} {args.state}")
    print(f"  {'figures':<32} {args.outdir}")
    print()

    if missing and args.command != "tune":
        sys.exit(
            "Could not find required input files. Put SGD_chromosomes.fna, "
            "mismatch_score.pkl and pam_scores.pkl in the script-specific "
            "Additional Files directory, or supply explicit command-line paths."
        )


def save_state(args, name, obj):
    with open(os.path.join(args.state, name), "w") as fh:
        json.dump(obj, fh, indent=1)


# Audited published synthetic target inventory. Only true artificial landing-pad
# targets are included; native guides used to INSTALL landing pads are excluded.
# Each source is a precise supporting-data location for independent checking.
LIT_GUIDES = [
("This work", "Installed CEN3", INSTALLED_GUIDE, "CGG", "Thesis Ch4; recorded installed 30-mer", "verified", True),
("Finnigan & Thorner 2016 mCAL", "u1", "CGGTGGACTTCGGCTACGTA", "GGG", "mCAL Fig. 1C p4", "verified", False),
("Finnigan & Thorner 2016 mCAL", "u2", "GCTGTTCGTGTGCGCGTCCT", "GGG", "mCAL Fig. 1C p4", "verified", False),
("Hou et al. 2018 Wicket", "D2", "GATACGTTCTCTATGGAGGA", "AGG", "sb7b00391_si_001.pdf Table S4, Fig. S1 and Fig. S5 (PAM); D2 also listed as CAN1 guide in Table S4", "figure-supported", False),
("Baek et al. 2021 SGM", "sTarget#1", "AAAGCGTCGCGCAATCGAGG", "AGG", "Baek et al. 2021 main text §2.4 p5", "verified", False),
("Baek et al. 2021 SGM", "sTarget#2", "AAAGCGTCGTACATAACAGG", "AGG", "Baek et al. 2021 main text §2.4 p5", "verified", False),
]
BOURGEOIS_GUIDES = ["CTAGATAAGACGTGGCAGAT", "CCACCGCTCAGTAGCGGCTT", "GCCAGTCAGAACACTAGAGG", "ACGCCGTTTTTCACATCTGT", "GATACAACCCATCCGCGCTA", "ACGTGTCATACGAGGTATAG", "ATTGTACCCCAGCGGCGGCG", "TAAGTCCGCGGATAACCATT", "GTAGCCCAACAGGAGCACAT", "TCCCCAATCGTGGAGTGAAG"]
for idx, guide in enumerate(BOURGEOIS_GUIDES, 1):
    LIT_GUIDES.append(("Bourgeois et al. 2018", f"T{idx}", guide, "CGG", "sb8b00339_si_001.pdf Table S6 p26, full 23-nt Cas9 targets (also Table S4 p19-20)", "verified", False))

# Rowe et al. 2020 Supporting Dataset 2 'Plasmids': 'Sequence of Interest'
# records marked 'UnTS'; confirm all PAMs in Supporting Dataset 1 gBlocks
# (X-2 from pMARQ-X2LP-CYC1b entry in Supporting Dataset 2).
ROWE_GUIDES = [
("X-2", "TTGCGTAAGTGGCCCCTAGC"),
("X-3", "CCCCGCAATATATGATTCAC"),
("XI-2", "TTACTGCGATTGTTCCGTGT"),
("XII-5", "AGACCTAGGCTCTCCGAGTA"),
]
for site, guide in ROWE_GUIDES:
    LIT_GUIDES.append(("Rowe et al. 2020", site + " UnTS", guide, "GGG", f"Rowe 2020 Supporting Dataset 1 gBlock {site} landing pad; Dataset 2 corresponding {site} UnTS plasmid record", "verified", False))

# Qi et al. 2021 Supplementary Table S6 (p19) gives the synthetic M1-M8
# guides; their PAMs (AGG) follow the corresponding target in the
# promoter/terminator assembly oligos of Supplementary Table S5 (p16-17).
QI_GUIDES = ["TCGCGTGCGCTCACTCCCGG", "CCTGTGACGATGCAACACAT", "ACCATATGGTCAATCATCCG", "GCTCTCGTGTTGCCATCCGG", "GGTCGCTGTACCAAGTGTGG", "GAATTGACTAGTTAGGTCGG", "GTCGTGCACTTACACATGAG", "TTAAGATGAAGGGTTCGCTG"]
for idx, guide in enumerate(QI_GUIDES, 1):
    LIT_GUIDES.append(("Qi et al. 2021 PCR & Go", f"M{idx}", guide, "AGG", "Qi et al. supplementary DOCX Table S6 p19 (20-nt guide) and Table S5 p16-17 (3-nt AGG PAM in linker assembly)", "verified", False))

# Real installed 30-mers for Rowe, derived from deposited full landing-pad
# construct sequences, not an arbitrary optimised hypothetical context.
# Values can be independently reconstructed from Rowe Supporting Data 1/2.
ROWE_ACTUAL_CONTEXTS = {
    "X-2 UnTS": "ACAATTGCGTAAGTGGCCCCTAGCGGGGCA",
    "X-3 UnTS": "ACAACCCCGCAATATATGATTCACGGGGCA",
    "XI-2 UnTS": "ACAATTACTGCGATTGTTCCGTGTGGGGCA",
    "XII-5 UnTS": "ACAAAGACCTAGGCTCTCCGAGTAGGGGCA",
}
# Original Rowe source workbooks. They are checked in --state by default.
ROWE_GBLOCK_BASENAME = "supp_RA120.013066_158872_2_supp_522129_q9lwmp.xlsx"
ROWE_PLASMID_BASENAME = "supp_RA120.013066_158872_2_supp_522130_q9lymp.xlsx"
ROWE_SOURCE_RECORDS = {
    "X-2 UnTS": ("Plasmids", "pMARQ-X2LP-CYC1b"),
    "X-3 UnTS": ("Oligos_gBlocks", "X-3 LP (gBlock)"),
    "XI-2 UnTS": ("Oligos_gBlocks", "XI-2 LP (gBlock)"),
    "XII-5 UnTS": ("Oligos_gBlocks", "XII-5 LP (gBlock)"),
}



# Verified 110-nt source windows extracted from the original Rowe supplementary workbooks.
# Embedded to make the default PyCharm Run self-contained. If original .xlsx
# files are available, the script re-reads those files instead.
ROWE_EMBEDDED_SOURCE_WINDOWS = {'X-3 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAACCCCGCAATATATGATTCACGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA', 'XI-2 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAATTACTGCGATTGTTCCGTGTGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA', 'XII-5 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAAAGACCTAGGCTCTCCGAGTAGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA', 'X-2 UnTS': 'GAAAGAAAGCATAGCAATCTAATCTAAGTTTTAATTACAATTGCGTAAGTGGCCCCTAGCGGGGCAGTGGTAATTAGTTATGTCACGCTTACATTCACGCCCTCCTCCCA'}
ROWE_ORIGINAL_WORKBOOK_SHA256 = {'Oligos_gBlocks': '53d9eda46db72da172da786dbce036586cc1830eeaaed04942f9bef11792ddf4', 'Plasmids': '38be921184125b3c062fbf39cd7d062b39b39f20ef54a578aa106b3172f3d1ab'}

def _fasta_with_headers(path):
    records = []
    header, fragments = None, []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith('>'):
                if header is not None:
                    records.append((header, ''.join(fragments).upper()))
                header, fragments = line[1:], []
            elif line:
                fragments.append(line)
    if header is not None:
        records.append((header, ''.join(fragments).upper()))
    if not records:
        raise ValueError('No FASTA records with headers found')
    return records


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def audit_rowe(args):
    """Verify all four Rowe contexts from original workbooks or embedded source windows."""
    paths = {'Oligos_gBlocks': args.rowe_gblocks or os.path.join(args.state, ROWE_GBLOCK_BASENAME),
             'Plasmids': args.rowe_plasmids or os.path.join(args.state, ROWE_PLASMID_BASENAME)}
    by_sheet = {}
    provenance = {}
    for key, path in paths.items():
        if os.path.isfile(path):
            import openpyxl
            book = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = book[key]
            by_sheet[key] = {str(r[0]).strip(): str(r[1] if key == 'Oligos_gBlocks' else r[2]).upper()
                             for r in list(ws.values)[1:] if r[0] is not None}
            book.close()
            provenance[key] = ('original workbook', _sha256(path))
        else:
            by_sheet[key] = {record: ROWE_EMBEDDED_SOURCE_WINDOWS[name]
                             for name,(sheet,record) in ROWE_SOURCE_RECORDS.items() if sheet == key}
            provenance[key] = ('embedded source-derived window', ROWE_ORIGINAL_WORKBOOK_SHA256[key])
            print('  ROWE SOURCE:', os.path.basename(path),
                  'not installed; checking against verified embedded sequence windows.')
    out = []
    for site, guide in ROWE_GUIDES:
        name = site + ' UnTS'
        sheet, record = ROWE_SOURCE_RECORDS[name]
        dna = by_sheet[sheet][record]
        occurrences = [(m.start(), '+', dna) for m in re.finditer('(?=' + guide + ')', dna)]
        minus_dna = rc(dna)
        occurrences += [(m.start(), '-', minus_dna) for m in re.finditer('(?=' + guide + ')', minus_dna)]
        valid = [(i, strand, seq) for i, strand, seq in occurrences
                 if i >= 4 and i + 26 <= len(seq) and seq[i+20:i+23] == 'GGG']
        if len(valid) != 1:
            raise ValueError(f'Rowe {name}: expected one guide+GGG context in {record}, found {len(valid)}')
        i, strand, seq = valid[0]
        extracted = seq[i-4:i+26]
        expected = ROWE_ACTUAL_CONTEXTS[name]
        if extracted != expected:
            raise AssertionError(f'Rowe {name}: original source {extracted}, programmed context {expected}')
        provenance_type, original_sha = provenance[sheet]
        out.append(dict(study='Rowe et al. 2020', target=name,
            workbook=os.path.basename(paths[sheet]), sheet=sheet, source_record=record,
            source_type=provenance_type, strand=strand,
            zero_based_guide_offset=i if provenance_type == 'original workbook' else 'embedded-window-relative',
            guide=guide, pam='GGG', source_30mer=extracted, original_30mer=expected,
            model_score=calc_doench_score(extracted), validation='PASS',
            original_workbook_sha256=original_sha))
    dest = os.path.join(args.outdir, 'rowe_installed_context_audit.csv')
    with open(dest, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
    print('ROWE CONTEXT AUDIT: 4/4 contexts matched deposited sequence records.')
    for a in out:
        print(' ', a['target'], a['source_type'], a['source_30mer'],
              f"Doench={a['model_score']:.8f}", a['validation'])
    return out

def audit_wicket(args):
    """Map all perfect PAM-adjacent guide matches to chromosome coordinates."""
    guide='GATACGTTCTCTATGGAGGA'
    records=_fasta_with_headers(args.genome)
    matches=[]
    for header,seq in records:
        for strand,oriented in (('+',seq),('-',rc(seq))):
            for m in re.finditer('(?='+guide+')',oriented):
                i=m.start()
                if i+23>len(oriented) or oriented[i+21:i+23]!='GG':
                    continue
                start=i+1 if strand=='+' else len(seq)-(i+20)+1
                end=i+20 if strand=='+' else len(seq)-i
                matches.append(dict(reference_record=header,one_based_start=start,one_based_end=end,
                    strand=strand, protospacer=guide,genomic_pam=oriented[i+20:i+23],
                    mismatch_count=0,CFD=1.0,site_role='native exact match; CAN1 attribution requires annotated chromosome reference'))
    out=os.path.join(args.outdir,'wicket_exact_genomic_matches.csv')
    with open(out,'w',newline='',encoding='utf-8') as f:
        fields=['reference_record','one_based_start','one_based_end','strand','protospacer','genomic_pam','mismatch_count','CFD','site_role']
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(matches)
    print(f'WICKET EXACT-MATCH AUDIT: {len(matches)} native NGG matches:')
    for a in matches: print(' ',a)
    if not matches:
        print('  WARNING: CFD 1.0 was NOT verified as a perfect protospacer match; equal-valued mismatch weights or genome input discrepancies may be involved.')
    if len(records)==1 and len(records[0][1])>2_000_000:
        print('  WARNING: FASTA has a single long record. Coordinates are record offsets, NOT chromosome coordinates. Supply chromosome-separated FASTA to assign chromosomes.')
    return matches


def audit_chromosome_junctions(args):
    """Check NGG targets crossing joins IF chromosome-separated FASTA is supplied.

    Without a boundary map, the joined reference alone cannot reveal which
    positions are joins. Never report an ungrounded 'zero junction sites'.
    """
    from pathlib import Path
    csv_path=os.path.join(args.outdir,'chromosome_junction_target_audit.csv')
    json_path=os.path.join(args.outdir,'chromosome_junction_audit_summary.json')
    path=args.chromosome_fasta or os.path.join(args.state,'SGD_chromosomes.fna')
    combined=_fasta_with_headers(args.genome)
    summary={'status':'NOT_VERIFIABLE_NO_CHROMOSOME_BOUNDARIES',
             'combined_reference':args.genome,
             'chromosome_reference':str(path),
             'explanation':'The combined FASTA has no chromosome boundary markers. Obtain chromosome-separated SGD FASTA (file SGD_chromosomes.fna) to locate real joins. No claim of zero artefacts is possible from this input alone.',
             'boundary_spanning_NGG_sites':None,'boundaries_checked':0,
             'matched_combined_sequence':None}
    rows=[]
    if os.path.isfile(path):
        records=_fasta_with_headers(path)
        if len(records)<2:
            summary['status']='NOT_VERIFIABLE_ONLY_ONE_CHROMOSOME_RECORD'
        elif len(combined)!=1:
            summary['status']='COMBINED_REFERENCE_NOT_SINGLE_RECORD'
        else:
            combined_seq=combined[0][1]
            # Recover the original file-concatenation order by exact sequence,
            # independently of the order of the separately supplied FASTA.
            remaining=list(records)
            matched=[]; offset=0
            while remaining:
                hits=[(i,h,seq) for i,(h,seq) in enumerate(remaining) if combined_seq.startswith(seq,offset)]
                if len(hits)!=1:break
                i,h,seq=hits[0]
                matched.append((h,seq));offset+=len(seq);remaining.pop(i)
            remainder=combined_seq[offset:]
            summary['separate_record_count']=len(records)
            summary['chromosome_lengths']=[{'header':h,'bases':len(seq)} for h,seq in records]
            summary['matched_records_in_source_order']=[h for h,_ in matched]
            summary['unplaced_tail_bp']=len(remainder) if not remaining else None
            if remaining:
                summary['status']='REFERENCE_MISMATCH'
                summary['matched_combined_sequence']=False
                summary['explanation']='Not all supplied chromosome sequences can be matched exactly and consecutively to the original FASTA; their boundaries must not be inferred.'
            else:
                summary['status']='VERIFIED_WITH_UNPLACED_TAIL' if remainder else 'VERIFIED'
                summary['matched_combined_sequence']=True
                summary['explanation']='All 17 supplied reference records match the original FASTA exactly in recovered concatenation order. '
                if remainder:
                    summary['explanation']+=f'The combined file also contains {len(remainder)} trailing unplaced bases, retained in the original reference and treated as a separate region for boundary auditing.'
                pieces=matched+([('unplaced_tail',remainder)] if remainder else [])
                pos=0
                for j,(header,seq) in enumerate(pieces[:-1]):
                    pos+=len(seq)
                    for ix in range(max(0,pos-22),min(pos,len(combined_seq)-22)):
                        if not (ix<pos<ix+23):continue
                        window=combined_seq[ix:ix+23]
                        for strand,oriented in (('+',window),('-',_reverse_complement(window))):
                            if len(oriented)==23 and oriented[21:]=='GG':
                                rows.append({'junction':j+1,'left_record':header,'right_record':pieces[j+1][0],
                                             'combined_target_start_1based':ix+1,'combined_target_end_1based':ix+23,
                                             'strand':strand,'protospacer_20nt':oriented[:20],
                                             'pam':oriented[20:23],
                                             'artefact':'23nt PAM-associated target crosses concatenation join'})
                summary['boundaries_checked']=len(pieces)-1
                summary['boundary_spanning_NGG_sites']=len(rows)
                summary['explanation']+=' Boundary-spanning targets are artefacts; cached historical CFD values remain labelled as derived from the concatenated FASTA.'
    with open(csv_path,'w',newline='',encoding='utf-8') as f:
        fields=['junction','left_record','right_record','combined_target_start_1based','combined_target_end_1based','strand','protospacer_20nt','pam','artefact']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    with open(json_path,'w',encoding='utf-8') as f:json.dump(summary,f,indent=2)
    print('CHROMOSOME JUNCTION AUDIT:',summary['status'])
    print(' ',summary['explanation'])
    if summary['status'].startswith('VERIFIED'):
        print(f"  Checked {summary['boundaries_checked']} joins; found {len(rows)} artificial junction-spanning NGG-associated targets.")
        print('  Boundary audit CSV:',csv_path)
    return summary


def audit_reproducibility(args, rowe, wicket, junction=None):
    inputs={'genome_fasta':args.genome,'cfd_mismatch_table':args.mm_scores,'cfd_pam_table':args.pam_scores,
            'rowe_gblocks':args.rowe_gblocks or os.path.join(args.state,ROWE_GBLOCK_BASENAME),
            'rowe_plasmids':args.rowe_plasmids or os.path.join(args.state,ROWE_PLASMID_BASENAME)}
    files={}
    for k,v in inputs.items():
        if os.path.isfile(v):
            files[k]=dict(path=os.path.realpath(v),bytes=os.path.getsize(v),sha256=_sha256(v))
        elif k.startswith('rowe_'):
            source_key='Oligos_gBlocks' if k=='rowe_gblocks' else 'Plasmids'
            files[k]=dict(path=v, status='original file not installed; verified source-derived sequence windows embedded in script',
                          original_workbook_sha256=ROWE_ORIGINAL_WORKBOOK_SHA256[source_key])
        else:
            raise FileNotFoundError(f'Required analysis input unavailable: {v}')
    recs=_fasta_with_headers(args.genome)
    mm=_load_pickle(args.mm_scores);pm=_load_pickle(args.pam_scores)
    info={'generated_utc':datetime.now(timezone.utc).isoformat(), 'script':os.path.basename(__file__),
      'python':sys.version, 'platform':platform.platform(), 'numpy':np.__version__,
      'openpyxl':__import__('openpyxl').__version__,
      'files':files, 'genome_records':[{'header':h,'bases':len(s),'ambiguous':len(s)-sum(s.count(x) for x in BASES)} for h,s in recs],
      'assembly_status':'SGD-supplied S288C chromosome records; accession identifiers provided by original record headers',
      'doench_model':'Doench et al. 2014 Rule Set 1; 30mer: 4nt upstream+20nt target+NGG+3nt downstream; scalar and vectorized internal implementation',
      'doench_term_count':len(DOENCH_PARAMS),
      'cfd_model':'Doench et al. 2016 CFD mismatch_score.pkl and pam_scores.pkl; both strands; only NGG; max across all native genome candidates; PAM weight GG',
      'cfd_mismatch_keys':len(mm),'cfd_pam_keys':len(pm),'cfd_pam_GG_weight':pm.get('GG'),
      'cfd_matching_policy':'No removal of exact genomic matches for literature comparison; Wicket D2 matches native site; synthetic sites inserted into strains are absent from reference genome',
      'genome_limitations':'All searches and off-target scoring use the separately provided SGD chromosome records; mitochondrial genome included when present. No artificial chromosome joins.',
      'design_thresholds':{'minimum_doench':args.doench,'maximum_CFD':args.cfd},
      'rowe_installed_context_verification':'4/4 verified; see rowe_installed_context_audit.csv for original workbook versus embedded source-window provenance',
      'wicket_exact_match_count':len(wicket),
      'chromosome_junction_audit':junction,
      'statistics':'Descriptive across nonrandom published guides; no across-paper inferential tests or biological editing estimates',
      'random_search':{'runs':args.runs,'seed0':args.seed0,'candidates_per_run':args.num_sequences,'batch':args.batch},
      'dependencies_not_locked':'For exact reproducibility, archive environment/requirements and original FASTA source accession.'}
    dest=os.path.join(args.outdir,'computational_methods_and_reproducibility.json')
    with open(dest,'w',encoding='utf-8') as f:json.dump(info,f,indent=2,default=str)
    txt=os.path.join(args.outdir,'computational_methods_and_reproducibility.txt')
    with open(txt,'w',encoding='utf-8') as f:
        for k,v in info.items():f.write(f'{k}: {json.dumps(v,ensure_ascii=False,default=str)}\n')
    print('REPRODUCIBILITY: wrote JSON and TXT with SHA256 checksums, FASTA record headers, model details, software versions and limitations.')
    print('  ASSEMBLY PROVENANCE IS NOT AUTOMATICALLY CERTIFIED from FASTA headers; user must confirm source.')
    return info


def cmd_audit(args):
    print('\n'+ '='*85 +'\nINDEPENDENT SOURCE / GENOME / METHODS AUDIT\n'+'='*85)
    rowe=audit_rowe(args)
    wicket=audit_wicket(args)
    audit_reproducibility(args,rowe,wicket,None)
    print('AUDIT COMPLETE; note any warnings about original genome assembly or coordinates above.')

LIT_EXCLUDED = [
("Malyshava et al. 2026", "2026.07.24.740655v1.full.pdf", "Cell-cycle preprint; no independent validated synthetic 20-nt Cas9 pad target identified"),
("Utomo et al. 2021", "fpls-12-719148.pdf", "Review, not an original guide-design dataset"),
("Hou L31-L67", "sb7b00391_si_001.pdf Table S4", "Native yeast guides to install wickets; not the common synthetic D2 site"),
("Qi MQ1-MQ8 genomic site guides", "Qi supplementary DOCX Table S1 p7", "Native yeast genomic installation targets; distinct from synthetic M1-M8 guide sequences"),
]

# Full published construct windows are embedded so PyCharm Run needs no additional files.
# Source: Bourgeois et al. 2018 Supplementary Table S4, LP1.T8 LP2.T10 LP3.T7 LP4.T9;
# Qi et al. 2021 Supplementary Table S5 promoter-R and terminator-F primers.
# Re-extraction is available when the original PDF/DOCX are in the Additional Files folder.
BOURGEOIS_SOURCE_CONSTRUCTS = {'T8': 'CGAGAACCTCAGTTACTTTTCCTTATGGAGGTCAGGAGAGGGGAACACGGACAAAGCTACGCGCTGCCTTTCAGAAATGATCGAGTCAGCGACCTTTTGCCTTATTCACGCTAGAGGTGGGTGTAATTTTGATTCTGGGCTCACATAAAACTCTCCCCATCGCTCTGGATCTGTAAGAATCGTCACTGGGAACAGTCGTACTAGTTCGGGTAATTGGCGCGTGACTGTCAGCGCAATCCGAGGAATACTCTGAATAAAACAACTTATATAATAAAAATGCTAAGTCCGCGGATAACCATTCGGCCTCTTTATATTACATCAAAATAAGAAAATAATTATAACAGACGCTAACAAGGCGGCCTACATCTCTGTCGCCGATCATATACTGTACGTGATGTGTCCCTCTTCGCGGGTCGAGGCGATACACGGACTTTCGACGTTAATCATATCGTATAAGTAGGTAGACATTGATCATGGTGAACGGTCGAACGTGCATATCACTACAGGACTCACCATGGTATCTTCGTTCAGCTCCAGCGTATGCACATTTGACCTCCAGCCTTGAAGCCGTGTCCATAAACAA', 'T10': 'TGCTCCAAGTGTGTGACTCCTTCATCTGACAACGTGCAACCCCTATCGCCATCGATTGTTTCTGCGGACGGTGTTGTCCTCATAGTTTGGGCATGTTTCCCTTGTAGGTGTGAAACCACTTAGCTTCGCGCCGTAGTCCTAAAGGAAAACCTATGGACTTTGTTTCGGGTAGCACCAGGAATCTGAACCATGTGAATGTGGACGTGGCGCGCGTACACCTTAATCTCCGGTTCATGCTAGGGATGTGGCTGCATGCTACGTTGACACACCTACACTGCTCTCCCCAATCGTGGAGTGAAGCGGGAAGTAGCGAGATGAAGTGTACGACCTGGCCGGAGCCGTTCCGCATCGTCACGTGTTCGTTTACTGTTAATTGGTGGCACATAAGCAATATCGTAGTCCGTCAAATTCAGCCCTGTTATCCCCGGCGTTATGTGTCAAATGGCGTAGAACTGGATTGACTGTTTGACGGTACCTGCTGATCGGTACGGTGACCGAGAATCTGTCGGGCTATGTCACTAATACTTTCCAAACGCCCCGTATCGATGCTGAACGAATCGATGCACACTCACGTCTTTGAAGC', 'T7': 'CGCATAGACATACAAGTGGACAGATGATGGGTACGGGCCTCTAATACATCCAACACTCTACGCCCTCTTCAAGAGCTAGAAGGGCACCCTGCAGTTGGAAAGGGAATTATTTCGTAAGGCGAGCCCATACCGTCATTCATGCGGAAGAGTTAACACGATTGGAAGTAGGAATAGTTTCGAACCACGGTTACTAATCCTAATAACGGAACGCTGTCTGAAGGATGAGTGTCAGCGAGTGTAACTCGATGAGCTACCCAGTAGTCGTACTGGTCGAGACAACATTGTACCCCAGCGGCGGCGCGGCCAGCTCTAATGCACTCAATCCCGAGGCCTGACGCGACATATCAGCTTAGACTAGGGCGGGGGTGTTGACGTTTGGGGTTGAATAAATCTATTGTACTAATCGGCTTCAACGTGCCCCACGGGTGGCACCTCAGGAGGGGCCCACAGCGAGGAAGTAAACTGTTATTCGTCGGCGATGGTGGTAGCTAATTATGTTCCTTGCCACTACAATAGTATCTAAGCCGTGTAATGGGAACATCCACACTTTAGTGAATCGATGTGCAGCTTCAGAATACCATTC', 'T9': 'CAATGGAGCTCGCAATACAGAGTTTACCGCATCTTGCCCTAACTGACAAACTGTGATCGACCACAAGCCAAGCCATTGCCTCTTAGACACGCCGTTACAGTGATTATGAAAACTTTGCGGGGCATGGCTACGACTTGTTCAGCCACGTCCGAGGGCAGAAACCTATCCCCATTTGTATGTTCAGCTATCTTCTACCCATCCCCGGAGGTTAAGTAGGTTGTGAGATGCGGAAGAGGCTCTCGATCATCCCGTGGGACATCAACCTTTCCCTTGATAAAGCGTAGCCCAACAGGAGCACATCGGACCCCGCTCGGGTATGGCAGAGAGAACGCCTTCTGAATTGTGCTATCCTTCGACCTTATCAAAGCTTGCTACCAATAATTAGGATTATTGCCTTGCGACAGACCTCCTACTCACACTGCCTCACATTGAGCTAGTCAGTGAGCGATTAGCTTGACCCGCTCTCTAGGGTCGCGAGTACGTGAGCTAGGGCTCCGGACTGGGCTATATAGTCGAGTCTGATCTCGCCCCGACAACTGCAAACCTCAACTTTTTTAGATAACATGGTTAGCCGAAGTTGCAC'}
QI_SOURCE_PRIMER_PAIRS = {1: ('CCGGGAGTGAGCGCACGCGATATTGTAATATGTGTGTTTGTTTGG', 'TCGCGTGCGCTCACTCCCGGAGGAGCTTTGGACTTCTTCGCC'), 2: ('ATGTGTTGCATCGTCACAGGATCCGTCGAAACTAAGTTC', 'CCTGTGACGATGCAACACATAGGATCATGTAATTAGTTATGTCACGC'), 3: ('CGGATGATTGACCATATGGTTATTATTGTATGTTATAGTATTAGTTGCTTGG', 'ACCATATGGTCAATCATCCGAGGATTGAATTGAATTGAAATCGATAGATC'), 4: ('ATTCCCTCCGGATGGCAACACGAGAGCGGATCCATATTCTGTATATTTTATGGTACGTG', 'CCACAGGATCCGCTCTCGTGTTGCCATCCGGAGGGAATTCGCGCAATGATTGAATAGTC'), 5: ('CCACACTTGGTACAGCGACCTTTGTAATTAAAACTTAGATTAGATTGC', 'GGTCGCTGTACCAAGTGTGGAGGGGAGATTGATAAGACTTTTCTAG'), 6: ('TTCCCTCCGACCTAACTAGTCAATTCGGATCCATTATCTGTTATTTACTTGAATTTTTG', 'ACCATGGATCCGAATTGACTAGTTAGGTCGGAGGGAATTCACAGAAGACGGGAGACACTAG'), 7: ('CTAGACCCGGGCCTCTCATGTGTAAGTGCACGACACTAGTTATTGATATAGTGTTTAAGCG', 'GATTAACTAGTGTCGTGCACTTACACATGAGAGGCCCGGGAAACTTTTATGATATTTTGCAATAT'), 8: ('CCAATGAATTCCCTCAGCGAACCCTTCATCTTAAGGATCCTATTTTATTGTATTGATTGTTGTT', 'TTATTGGATCCTTAAGATGAAGGGTTCGCTGAGGGAATTCTCGAATTTACGTAGCCCAATC')}

_LITERATURE_SOURCE_AUDIT = None

def audit_published_construct_contexts(args):
    """Verify exact guide+PAM and flanks in primary construct/primer sequences.

    Output explicitly distinguishes fully installed constructs, primer-pair
    reconstruction, and targets lacking a sufficient published sequence.
    """
    global _LITERATURE_SOURCE_AUDIT
    if _LITERATURE_SOURCE_AUDIT is not None:
        return _LITERATURE_SOURCE_AUDIT
    import hashlib
    def rc(dna):
        return dna.translate(str.maketrans('ACGT','TGCA'))[::-1]
    def possible_windows(seq, guide, pam):
        ans=[]
        for orientation, oriented in (('+', seq), ('-', rc(seq))):
            for m in re.finditer(re.escape(guide+pam), oriented):
                p=m.start()
                if p>=4 and m.end()+3<=len(oriented):
                    ans.append((orientation,oriented[p-4:m.end()+3],p))
        return ans
    # Re-extract original source sequences when installed, but keep an embedded
    # copy to make the standard Run button self-contained and independently usable.
    published_dir=args.state
    bour=dict(BOURGEOIS_SOURCE_CONSTRUCTS);qi=dict(QI_SOURCE_PRIMER_PAIRS)
    source_names={k:'Bourgeois Table S4 (embedded transcription)' for k in bour}
    pp=os.path.join(published_dir,'sb8b00339_si_001.pdf')
    if os.path.isfile(pp):
        try:
            import subprocess
            x=subprocess.check_output(['pdftotext','-f','19','-l','20','-layout',pp,'-'],text=True)
            for n,k in enumerate(('T8','T10','T7','T9'),1):
                mark='Landing pad '+str(n)+' with '+k
                st=x.index(mark);en=x.find('Landing pad ',st+len(mark)) if n<4 else x.index('NCS from Argenome',st)
                candidate=''.join(re.findall(r'(?<![A-Za-z])[ACGT]{15,}(?![A-Za-z])',x[st:en]))
                if candidate != bour[k]:
                    raise ValueError('PDF does not reproduce embedded sequence '+k)
                source_names[k]='Bourgeois Table S4 (PDF verified)'
        except Exception as exc:
            print('[construct-audit] Bourgeois PDF check unavailable:',exc)
    qq=os.path.join(published_dir,'Qi et al. Expression Chassis-SI-1123020-FBB - clear.docx')
    qi_verified=False
    if os.path.isfile(qq):
        try:
            from docx import Document
            d=Document(qq)
            tbl=next(t for t in d.tables if any('M1-terminator-F' in r.cells[0].text for r in t.rows))
            r={row.cells[0].text.strip():row.cells[-1].text.strip().upper() for row in tbl.rows}
            for i in range(1,9):
                if (r['M%d-promoter-R'%i],r['M%d-terminator-F'%i]) != qi[i]:
                    raise ValueError('Qi primer sequences differ from embedded record M'+str(i))
            qi_verified=True
        except Exception as exc:
            print('[construct-audit] Qi DOCX check unavailable:',exc)
    rows=[]; contexts={}
    for i,guide in enumerate(BOURGEOIS_GUIDES,1):
        name='T'+str(i); seq=bour.get(name)
        matches=possible_windows(seq,guide,'CGG') if seq else []
        if len(matches)==1:
            strand,window,offset=matches[0]
            assert window[4:27] == guide+'CGG' and len(window)==30
            contexts[name]=window
            evidence='full landing-pad construct'; status='verified_actual_context'
        else:
            strand,window,offset='','',None
            evidence='23nt target only; full installed 30nt context not established'
            status='unavailable'
        rows.append(dict(paper='Bourgeois et al. 2018',target=name,protospacer=guide,pam='CGG',
           context_30nt=window,orientation=strand,offset_0based=offset,source='Table S4; '+source_names.get(name,'Table S6 target'),
           evidence=evidence,status=status,actual_context_Doench= float(calc_doench_score(window)) if window else '',
           source_sha256=hashlib.sha256(seq.encode()).hexdigest() if seq else ''))
    for i,guide in enumerate(QI_GUIDES,1):
        name='M'+str(i); promoter_r,terminator_f=qi[i]
        oriented_promoter=rc(promoter_r)
        # Both oligos must overlap the exact published protospacer; the
        # reverse primer provides upstream sequence, forward primer the PAM.
        left=possible_windows(oriented_promoter,guide,'AGG')
        right=possible_windows(terminator_f,guide,'AGG')
        lp=oriented_promoter.find(guide);rp=terminator_f.find(guide)
        assert lp>=4 and rp>=0,(name,'missing guide in primer pair')
        assert terminator_f[rp+20:rp+23]=='AGG',(name,'missing PAM in assembled linker')
        upstream=oriented_promoter[lp-4:lp]
        downstream=terminator_f[rp+23:rp+26]
        assert len(upstream)==4 and len(downstream)==3,(name,'incomplete flanks')
        window=upstream+guide+'AGG'+downstream
        # If both primers contain any of the same downstream or upstream
        # positions, require perfect overlap. This prevents silent misassembly.
        overlap_start=max(-lp,-rp)
        a=oriented_promoter[lp:];b=terminator_f[rp:]
        common=min(len(a),len(b))
        assert a[:min(common,26)] == b[:min(common,26)], (name,'guide/PAM/flank primer overlap disagrees')
        contexts[name]=window
        rows.append(dict(paper='Qi et al. 2021 PCR & Go',target=name,protospacer=guide,pam='AGG',
           context_30nt=window,orientation='+',offset_0based=lp,
           source='Supplementary Table S5 promoter-R reverse-complement + terminator-F'+(' (DOCX verified)' if qi_verified else ' (embedded transcription)'),
           evidence='overlapping promoter-R and terminator-F primer pair; reconstructed linker context',
           status='primer_pair_reconstructed_context',actual_context_Doench=float(calc_doench_score(window)),
           source_sha256=hashlib.sha256((promoter_r+'|'+terminator_f).encode()).hexdigest()))
    output=os.path.join(args.outdir,'bourgeois_qi_installed_context_audit.csv')
    with open(output,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    status_file=os.path.join(args.outdir,'bourgeois_qi_context_audit_methods.txt')
    with open(status_file,'w',encoding='utf-8') as f:
        f.write('Bourgeois: Table S4 full 583nt landing pads, T7-T10. T1-T6 have no full pad sequence established here; actual context NOT AVAILABLE.\n')
        f.write('Qi: Table S5 promoter-R and terminator-F oligos overlap at the synthetic guide and specify the adjacent AGG and 4+3 flanks. Scores are RECONSTRUCTED PRIMER-PAIR CONTEXTS; definitive integrated locus should be checked against a complete deposited construct if later available.\n')
        f.write('All scores are Doench Rule Set 1 model predictions; none measures observed cleavage or HDR.\n')
    print('\nPUBLISHED CONSTRUCT AUDIT: Bourgeois 4 verified full pads; Qi 8 primer-pair reconstructions; Bourgeois T1-T6 unavailable.')
    for r in rows:
        print(' ',r['paper'],r['target'],r['status'],r['context_30nt'] or 'NO VERIFIED CONTEXT',r['actual_context_Doench'])
    print('  ->', output)
    _LITERATURE_SOURCE_AUDIT=(contexts,rows)
    return _LITERATURE_SOURCE_AUDIT

def cmd_compare_literature(args):
    """Compute model-only literature comparisons and audited detailed output."""
    from collections import defaultdict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source_contexts, source_rows = audit_published_construct_contexts(args)
    sets=get_protospacers(args); scorer=get_scorer(args)
    rows=[]
    print('\n'+'='*90+'\nAUDITED PUBLISHED LANDING PAD BENCHMARK (MODEL-ONLY)\n'+'='*90)
    print('Published targets from direct tables/constructs; scores are MODEL PREDICTIONS, not cutting efficiencies.')
    for index,(paper,name,guide,pam,source,status,is_ours) in enumerate(LIT_GUIDES,1):
        assert len(guide)==20 and len(pam)==3 and pam[1:]=='GG',(paper,name,guide,pam)
        pred=scorer.both(guide,sets)
        optimal,ties,values=stage3_tune(guide,pam=pam,top_n=1)
        actual_context = INSTALLED_CONTEXT if is_ours else ROWE_ACTUAL_CONTEXTS.get(name, source_contexts.get(name, ""))
        actual=float(calc_doench_score(actual_context)) if actual_context else None
        r=dict(paper=paper,guide_name=name,source_provenance=source,sequence_validation=status,
             protospacer_20nt=guide,pam=pam,max_CFD_both_strands=float(pred['max_cfd_both']),
             worst_predicted_genomic_protospacer=pred['worst_both'],
             installed_context_Doench=actual,figure_Doench=(float(INSTALLED_DOENCH) if is_ours else float(values.max())),
             figure_Doench_basis=('installed 30-nt context' if is_ours else 'maximum hypothetical 30-nt context'),
             hypothetical_Doench_min=float(values.min()),
             hypothetical_Doench_median=float(np.median(values)),hypothetical_Doench_max=float(values.max()),
             optimal_hypothetical_context=optimal[0][0],actual_context_30nt=actual_context,actual_context_evidence=('installed verified' if is_ours else 'Rowe full construct' if name in ROWE_ACTUAL_CONTEXTS else next((r['status'] for r in source_rows if r['paper']==paper and r['target']==name),'unavailable')),passes_CFD=bool(pred['max_cfd_both']<=args.cfd),
             passes_both_in_best_case=bool(pred['max_cfd_both']<=args.cfd and values.max()>=args.doench))
        rows.append(r)
        print(f"\n[{index:02d}/{len(LIT_GUIDES)}] PAPER: {paper} | GUIDE: {name} | {source}")
        print(f"  {guide}+{pam}, validation {status}; CFD {r['max_CFD_both_strands']:.6f}; "
              f"Doench theoretical median {r['hypothetical_Doench_median']:.6f}, max {r['hypothetical_Doench_max']:.6f}; "
              f"actual {actual if actual is not None else 'NOT AVAILABLE'}")
        print('  CFD pass',r['passes_CFD'],'best-case joint pass',r['passes_both_in_best_case'])
        if paper.startswith('Hou '):
            print('  IMPORTANT: Wicket D2 is ALSO listed as a CAN1 targeting guide in Hou Table S4; a perfect genome match is expected, not proof of a computation error.')
        if paper.startswith('Qi '):
            print('  NOTE: Qi synthetic M-series guide, NOT its genomic MQ-series installation guide.')
    prefix='published_landing_pad_literature'
    with open(os.path.join(args.outdir,prefix+'_comparison.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    with open(os.path.join(args.outdir,prefix+'_exclusions.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['source','file','exclusion_reason']);w.writerows(LIT_EXCLUDED)
    print('\nEXCLUSIONS:')
    for name,src,reason in LIT_EXCLUDED:print(' ',name,'—',reason,'[',src,']')
    grouped=defaultdict(list)
    for r in rows:grouped[r['paper']].append(r)
    print('\nDESCRIPTIVE STATISTICS BY PUBLICATION (NOT INDEPENDENT REPLICATES)')
    summary=[]
    for paper,group in grouped.items():
        row=dict(paper=paper,n=len(group),median_CFD=float(np.median([r['max_CFD_both_strands'] for r in group])),
          median_max_hypothetical_Doench=float(np.median([r['hypothetical_Doench_max'] for r in group])),
          pass_both_bestcase=sum(r['passes_both_in_best_case'] for r in group))
        summary.append(row);print(' ',row)
    with open(os.path.join(args.outdir,prefix+'_by_study.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(summary[0]));w.writeheader();w.writerows(summary)
    report=os.path.join(args.outdir,prefix+'_methods_stats_limitations.txt')
    with open(report,'w',encoding='utf-8') as f:
        f.write('SOURCES: See source_provenance and sequence_validation columns of published_landing_pad_literature_comparison.csv.\n')
        f.write('DESIGN: purpose-selected published synthetic guides, with one installed guide designed by current software.\n')
        f.write('GENOME: native reference FASTA, both strands, all NGG adjacent candidate off-targets, max CFD. Does not score synthetic sites already inserted into engineered strains.\n')
        f.write('Doench: figure_Doench is the recorded installed 30-nt context prediction for This work and the hypothetical maximum of 16384 flank combinations for each published target. figure_Doench_basis states this per row. Hypothetical predictions are NOT measured activity.\n')
        f.write('STATISTICS: per-study descriptive counts/median. NO inferential p-values: nonrandom literature ascertainment, non-independent study guides, no biological replicates or known comparable actual contexts.\n')
        f.write('IMPORTANT NOVELTY: Baek et al. 2021 used random-sequence generator and gRNA design tools to design two synthetic targets: cannot claim first de-novo computational synthetic guide design.\n')
        f.write('SEQUENCE AUDIT: Bourgeois full 23-mers directly from Table S6; Rowe synthetic UnTS from plasmid dataset and PAM from cassette; Qi M-series from Table S6 and PAM from Table S5; Hou D2 from Table S4 and Fig S1/S5.\n')
        f.write('WICKET: D2 is also shown as CAN1-targeting in Hou Table S4. This explains a plausible CFD 1.0; examine the actual maximum-match location before claiming a unique off-target.\n')
        f.write('Other limitations: strain genomes, genome accessibility, Cas9 expression, donors, different guide models and validation endpoints differ. Model scores do NOT measure cleavage or HDR.\n')
    labels=[r['paper'].split(' et al.')[0]+' '+r['guide_name'] for r in rows]
    x=np.arange(len(rows))
    plots=[('A_CFD',[r['max_CFD_both_strands'] for r in rows],args.cfd,'Max predicted off-target CFD (lower is better)'),
           ('B_Doench_best_context',[r['figure_Doench'] for r in rows],args.doench,'Doench prediction: installed for this work; hypothetical maximum for publications (higher is better)')]
    for slug,vals,cutoff,ylab in plots:
        fig,ax=plt.subplots(figsize=(max(11,.64*len(rows)),5.8));ax.scatter(x,vals,s=48)
        ax.axhline(cutoff,linestyle='--',color='gray');ax.set_ylabel(ylab)
        ax.set_xticks(x,labels,rotation=72,ha='right',fontsize=8);fig.tight_layout()
        for ext in ['png']:fig.savefig(os.path.join(args.outdir,prefix+'_Figure_'+slug+'.'+ext),dpi=300)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6))
    for paper,g in grouped.items():ax.scatter([r['max_CFD_both_strands'] for r in g],[r['figure_Doench'] for r in g],s=50,label=paper)
    ax.axvline(args.cfd,color='gray',ls='--');ax.axhline(args.doench,color='gray',ls='--')
    ax.set_xlabel('Maximum CFD (lower better)');ax.set_ylabel('Best hypothetical Doench (higher better)')
    ax.legend(fontsize=8,frameon=False);fig.tight_layout()
    for ext in ['png']:fig.savefig(os.path.join(args.outdir,prefix+'_Figure_C_joint.'+ext),dpi=300)
    plt.close(fig)
    print('\nOutput CSVs, 3 figures (PNG), and methods report saved under',args.outdir)
    print('STATISTICAL CONCLUSION: descriptive comparison only, no valid population p-value.')
    print('Published papers represented:', len(grouped), '| guide records:', len(rows), '| exact sequence/PAM source is given per row.')
    cmd_audit(args)
    return rows


# --------------------------------------------------------------------------- #
# Separate manuscript export. The existing thesis and literature figures remain
# exactly as before; this routine NEVER writes into the original figure folder.
# --------------------------------------------------------------------------- #

def cmd_random_baseline(args):
    """Independent seed, unguided random 30mers with the same fixed CGG PAM.

    This measures *absolute selection yield*, NOT superiority to a different
    algorithm: the full search itself also begins with random sequence draws.
    Zero successes must be reported as zero observed with a Wilson upper bound.
    """
    import pandas as pd
    from math import sqrt
    output = os.path.join(args.publication_dir, 'baseline_random_sequence_summary.csv')
    detail = os.path.join(args.publication_dir, 'baseline_random_sequence_high_doench_hits.csv')
    reference = [_sha256(args.genome), _sha256(args.mm_scores), _sha256(args.pam_scores)]
    key = dict(seed=args.baseline_seed, n=args.baseline_n, doench=args.doench,
               cfd=args.cfd, sha256=reference)
    keyfile = os.path.join(args.publication_dir, 'baseline_run_identity.json')
    if not args.force and os.path.exists(output) and os.path.exists(keyfile):
        try:
            if json.load(open(keyfile)) == key:
                records = pd.read_csv(output).to_dict('records')
                print(f'[baseline] cached independent random baseline ({args.baseline_n:,} sequences)')
                return records
        except Exception:
            pass
    print(f'[baseline] independent uniform random 30-mer sample: {args.baseline_n:,}; seed {args.baseline_seed}')
    candidates = stage1_search(args.baseline_n, args.doench,
                              min(args.batch, 300000),
                              np.random.default_rng(args.baseline_seed), verbose=True)
    sets = get_protospacers(args)
    scorer = get_scorer(args)
    hits = []
    for context, pred in candidates:
        guide = context[4:24]
        cfd, worst = scorer.max_cfd(guide, sets['both'], args.cfd)
        if cfd <= args.cfd:
            cfd, worst = scorer.max_cfd(guide, sets['both'], None)
        hits.append(dict(context_30nt=context, guide=guide, doench=pred,
                         max_CFD_both=cfd, worst_genomic_guide=worst,
                         joint_pass=cfd <= args.cfd))
    pd.DataFrame(hits, columns=['context_30nt','guide','doench','max_CFD_both','worst_genomic_guide','joint_pass']).to_csv(detail, index=False)
    n = args.baseline_n
    successes = sum(bool(x['joint_pass']) for x in hits)
    # Wilson interval (95%) on independent sampled sequences, not biological edits.
    z = 1.959963984540054
    phat = successes/n
    denom = 1+z*z/n
    center = (phat+z*z/(2*n))/denom
    margin = z*sqrt(phat*(1-phat)/n+z*z/(4*n*n))/denom
    summary = [dict(method='Independent random 30mers; CGG fixed; two sequential score filters',
                    sampled=n, high_doench=len(hits), joint_pass=successes,
                    estimated_joint_rate=phat, wilson95_lower=max(0.0,center-margin),
                    wilson95_upper=min(1,center+margin),
                    seed=args.baseline_seed, interpretation='Random-draw yield, not an alternative-algorithm benchmark')]
    pd.DataFrame(summary).to_csv(output,index=False)
    with open(keyfile,'w') as f: json.dump(key,f,indent=2)
    print('[baseline] %s/%s meet BOTH thresholds; Wilson 95%% %.6g–%.6g' % (successes,n,max(0.0,center-margin),min(1,center+margin)))
    print('[baseline] Important: main design also begins with random generation. Baseline quantifies yield, not superiority to another design method.')
    return summary


# CEN3-only manuscript: chromosome-loss analyses are reserved for the separate biological study.
# Native CEN3 PAM landscape is generated below.

def _reverse_complement(dna):
    return dna.translate(str.maketrans('ACGT','TGCA'))[::-1]

_SGD_LEX_ORDER = ('I','II','III','IV','IX','M','V','VI','VII','VIII',
                  'X','XI','XII','XIII','XIV','XV','XVI')
_SGD_LENGTHS = {'I':230218,'II':813184,'III':316620,'IV':1531933,
                'V':576874,'VI':270161,'VII':1090940,'VIII':562643,
                'IX':439888,'X':745751,'XI':666816,'XII':1078177,
                'XIII':924431,'XIV':784333,'XV':1091291,'XVI':948066,'M':85779}

def _sgd_chromosomes(genome_path):
    """Read individual SGD chromosomes directly; no concatenation or tail."""
    result = {}
    for header, sequence in _fasta_with_headers(genome_path):
        match = re.search(r'\[chromosome=([^\]]+)\]', header)
        if match:
            result[match.group(1)] = sequence
    if 'III' not in result:
        raise ValueError('SGD FASTA missing chromosome III')
    if result['III'][114384:114392] != 'GTCACATG':
        raise ValueError('CEN3 anchor mismatch in SGD chromosome III')
    return result


def _pam_window_analysis(chromseq, reference_start, reference_end, strand, element_sizes,
                         off_targets, scorer, locus):
    # Distances and coordinates are in chromosome III orientation.
    oriented=chromseq if strand=='+' else _reverse_complement(chromseq)
    N=len(chromseq)
    start=reference_start if strand=='+' else N-reference_end+1
    end=reference_end if strand=='+' else N-reference_start+1
    center=(start+end)//2
    lo=center-500;hi=lo+1000
    bounds={};k=start
    for element,size in zip(('CDEI','CDEII','CDEIII'),element_sizes):
        bounds[element]=(k,k+size-1);k+=size
    assert k-1==end
    rows=[]
    for p in range(max(5,lo-28),min(len(oriented)-27,hi+2)):
        w=oriented[p-1:p+22]
        if len(w)<23 or any(c not in 'ACGT' for c in w):continue
        for st,guide,pam,pam_start,cut,context in (
            ('+',w[:20],w[20:23],p+20,p+16,oriented[p-5:p+25]),
            ('-',_reverse_complement(w)[:20],_reverse_complement(w)[20:23],p,p+5,_reverse_complement(oriented[p-4:p+26]))):
            if not (lo<=cut<=hi and len(context)==30 and pam[1:]=='GG'):continue
            if len(guide)!=20:continue
            distances={e:max(a-cut,cut-b,0) for e,(a,b) in bounds.items()}
            # The genuine genomic locus is excluded from off-target evaluation.
            cfd,_=scorer.max_cfd(guide,off_targets,threshold=.20,exclude_self=True)
            score=calc_doench_score(context)
            rows.append(dict(locus=locus,cut_oriented=cut,cut_genomic=(cut if strand=='+' else N-cut+1),
                             strand_oriented=st,strand_genomic=(st if strand=='+' else ('-' if st=='+' else '+')),
                             pam_start_oriented=pam_start,protospacer=guide,pam=pam,context30=context,
                             doench=score,max_CFD_lower_bound=cfd,
                             dist_nearest_element=min(distances.values()),
                             pass_distance=min(distances.values())<=20,
                             pass_doench=score>=.5,pass_CFD=cfd<=.2))
    # Suppress duplicated enumeration if the loop geometry finds one twice.
    unique={(r['cut_oriented'],r['strand_oriented']):r for r in rows}
    rows=sorted(unique.values(),key=lambda d:d['cut_oriented'])
    return rows,bounds,(lo,hi),start,end

def _publication_pam_landscape(args, dest):
    """CEN3-only native NGG landscape, using SGD chromosome III."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.patches import Rectangle
    os.makedirs(dest, exist_ok=True)
    chroms = _sgd_chromosomes(args.genome)
    off = get_protospacers(args)['both']
    scorer = get_scorer(args)
    rows, bounds, window, start, end = _pam_window_analysis(
        chroms['III'], 114385, 114501, '+', (8, 84, 25), off, scorer, 'CEN3')
    print(f'[pam] CEN3: {len(rows)} native NGG sites in 1 kb window; '
          f'{sum(r["pass_distance"] and r["pass_doench"] and r["pass_CFD"] for r in rows)} pass all criteria')
    # Recreate the original thesis Fig. 4.3 visual grammar: in-plot CDE
    # leader labels, explicitly named + and - strands, and the CDEIII cut
    # callout. No external CDE legend is added.
    fig = plt.figure(figsize=(11.7, 8.5))
    fig.subplots_adjust(left=.285, right=.965, top=.915, bottom=.105)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.48, 1], hspace=.51)
    ax = fig.add_subplot(gs[0])
    counts = fig.add_subplot(gs[1])
    colors = {'CDEI': '#3d5a80', 'CDEII': '#98c1d9', 'CDEIII': '#ee6c4d'}
    centre = (start + end) // 2
    inventory_bp = window[1] - window[0]
    ax.plot([window[0], window[1]], [0, 0], color='.35', lw=1, zorder=1)
    for element, (left, right) in bounds.items():
        ax.add_patch(Rectangle((left, -.15), right-left+1, .30,
                               facecolor=colors[element], edgecolor='black',
                               lw=.7, zorder=3))
    # Original Figure 4.3 element names are text *inside Panel A*, each
    # connected to its actual CDE segment by a fine leader line.
    label_positions = (('CDEI', centre-130, 'right'),
                       ('CDEII', centre, 'center'),
                       ('CDEIII', centre+145, 'left'))
    for element, xpos, ha in label_positions:
        left, right = bounds[element]
        ax.annotate(element, xy=((left+right)/2, -.15),
                    xytext=(xpos, -.46), ha=ha, va='top', fontsize=11,
                    arrowprops=dict(arrowstyle='-', lw=.7, color='.45'), zorder=6)
    ax.plot([start, end], [.32, .32], color='black', lw=1.2)
    ax.text((start+end)/2, .38, f'CEN3, {end-start+1} bp', ha='center', fontsize=11)
    for r in rows:
        side = 1 if r['strand_oriented'] == '+' else -1
        ax.plot([r['cut_oriented']]*2,
                [side*.15, side*.26],
                color='#c1121f' if r['pass_distance'] else '.35',
                lw=1.6 if r['pass_distance'] else .7, zorder=4)
    # As in the original figure: label the strand rows at the left side.
    ax.text(window[0]-10, .21, '+ strand', fontsize=13,
            ha='right', va='center', color='.35', clip_on=False)
    ax.text(window[0]-10, -.21, '− strand', fontsize=13,
            ha='right', va='center', color='.35', clip_on=False)
    near_cde = [r for r in rows if r['pass_distance']]
    if near_cde:
        hit = min(near_cde, key=lambda r:(r['dist_nearest_element'],r['cut_oriented']))
        hit_y = .27 if hit['strand_oriented']=='+' else -.27
        # Original thesis wording/position, newly calculated SGD scores.
        ax.annotate('Cut site found within CDEIII,\n'
                    f'efficiency {hit["doench"]:.2f}, '
                    f'off-target {hit["max_CFD_lower_bound"]:.2f}',
                    xy=(hit['cut_oriented'], hit_y),
                    xytext=(centre+220, -.84), fontsize=12.5,
                    color='#c1121f', ha='center', va='top', linespacing=1.5,
                    arrowprops=dict(arrowstyle='-', lw=.9, color='#c1121f'), zorder=7)
    ax.set_xlim(window[0]-90, window[1])
    ax.set_ylim(-1.22, .56)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Chromosome III coordinate (bp)', fontsize=17)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.tick_params(axis='x', labelsize=16)
    # Figure 2 uses 29-pt panel letters on a 20-inch-wide canvas.
    # Scale for this 11.7-inch canvas so plain a/b (lowercase, per G3) have the same apparent size
    # when both publication figures are placed at equal manuscript width.
    panel_letter_size = 29 * (11.7 / 20.0)
    ax.set_title('a', loc='left',
                 fontsize=panel_letter_size, weight='normal', pad=14)
    # Same sequential filtering as the original, with current SGD results.
    labels = [f'PAMs within {inventory_bp:,} bp', 'Within 20 bp of CEN',
              'High Cut Efficiency', 'Low Off Target Score']
    vals = [len(rows), sum(r['pass_distance'] for r in rows),
            sum(r['pass_distance'] and r['pass_doench'] for r in rows),
            sum(r['pass_distance'] and r['pass_doench'] and r['pass_CFD'] for r in rows)]
    yy = np.arange(4)[::-1]
    counts.barh(yy, vals, height=.58, color='#7a7a7a', edgecolor='black', lw=.6)
    counts.set_yticks(yy, labels, fontsize=17)
    counts.set_xlim(0, max(vals+[1])*1.18)
    counts.set_xlabel('Number of sites', fontsize=17)
    counts.tick_params(axis='x', labelsize=12)
    # Match the ORIGINAL CEN3 thesis layout: move panel B's plotting area
    # rightwards until the left edge of its full y-tick labels aligns with
    # panel A's plotting left edge. Keep B itself at panel A's left edge.
    # This ensures the entire panel B (including labels) fits underneath A.
    for y,val in zip(yy,vals):
        counts.text(val+max(vals+[1])*.015, y, str(val), va='center', fontsize=12)
    counts.tick_params(axis='y', pad=2)
    fig.canvas.draw()
    pos_a, pos_b = ax.get_position(), counts.get_position()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    label_left = min(
        to_figure.transform(label.get_window_extent(renderer=renderer))[0, 0]
        for label in counts.get_yticklabels()
    )
    shift = pos_a.x0 - label_left
    shifted_left = pos_b.x0 + shift
    if shifted_left >= pos_a.x1:
        raise ValueError('Insufficient room to align panel B with panel A')
    counts.set_position([shifted_left, pos_b.y0,
                         pos_a.x1 - shifted_left, pos_b.height])
    # Place plain A/B at one common figure-coordinate left edge.
    panel_b = counts.get_position()
    fig.text(pos_a.x0, panel_b.y1 + .03 * panel_b.height,
             'b', fontsize=panel_letter_size, fontweight='normal',
             ha='left', va='bottom')
    fig.savefig(os.path.join(dest, 'Figure_01_CEN3_Native_PAM_Landscape.png'),
                dpi=300, bbox_inches='tight')
    # Vector copy for journal submission (G3 prefers vector charts).
    fig.savefig(os.path.join(dest, 'Figure_01_CEN3_Native_PAM_Landscape.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    with open(os.path.join(dest, 'CEN3_Native_PAM_Landscape_Sites.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(dest, 'CEN3_Native_PAM_Landscape_Summary.json'), 'w') as f:
        json.dump({'chromosome':'III','strand':'+','window_pam_cut_count':len(rows),
                   'nearby_cuts':vals[1], 'passed_all':vals[3],
                   'reference_start':start,'reference_end':end}, f, indent=2)
    print('[publication] Figure_01_CEN3_Native_PAM_Landscape (PNG)')

def cmd_publication_figures(args):
    """Write ordered publication panels, source data and captions, never fake outcomes."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    dest=args.publication_dir
    os.makedirs(dest, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
      'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
      'savefig.dpi':300, 'pdf.fonttype':42, 'axes.spines.top':False,
      'axes.spines.right':False})
    def save(fig, stem):
        for ext in ('png',):
            fig.savefig(os.path.join(dest,stem+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
        print('[publication] '+stem+' (PNG)')
    # Supplementary workflow: original concept, CEN3 application only.
    fig,ax=plt.subplots(figsize=(11,3.2));ax.set_xlim(0,11);ax.set_ylim(0,3);ax.axis('off')
    cards=[(0.3,'Problem','AT-rich CEN core\nlimited native NGG'),
           (3.05,'Generate','Random 30-nt sequences\nwith SpCas9 CGG PAM'),
           (5.8,'Filter + tune','Doench ≥ %.2f\nGenome CFD ≤ %.2f' % (args.doench,args.cfd)),
           (8.55,'Demonstrate','Precise CEN3 editing\nPCR + Sanger verification')]
    for x,head,subtitle in cards:
        ax.add_patch(FancyBboxPatch((x,0.6),2.3,1.72,boxstyle='round,pad=0.10',
                        facecolor='#EEF4F7',edgecolor='#456D7B',linewidth=1.1))
        ax.text(x+1.15,1.83,head,ha='center',va='center',fontsize=13,weight='bold')
        ax.text(x+1.15,1.18,subtitle,ha='center',va='center',fontsize=9.5)
        if x<8: ax.annotate('',xy=(x+2.75,1.46),xytext=(x+2.42,1.46),arrowprops=dict(arrowstyle='->',lw=1.5,color='#44616d'))
    save(fig,'Supplementary_Design_Rationale_and_Workflow')
    _publication_pam_landscape(args,dest)

    # Fig 2: retain the EXISTING thesis chart, copied as-is under manuscript order.
    thesis_name='Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.png'
    from shutil import copy2
    thesis_path=os.path.join(args.outdir,thesis_name)
    if os.path.isfile(thesis_path):
        # Retain original thesis PNG bytes, without producing a PDF.
        copy2(thesis_path,os.path.join(dest,'Figure_02_Search_Funnel_and_Native_Comparison.png'))
        print('[publication] Figure_02_Search_Funnel_and_Native_Comparison (original PNG bytes)')
    else:
        print('[publication] WARNING: thesis Figure 4.4 source PNG missing; cannot reproduce Figure 02.')

    # Supplementary random baseline; no misleading p-values.
    baseline=pd.read_csv(os.path.join(dest,'baseline_random_sequence_summary.csv')).iloc[0]
    all_runs=json.load(open(os.path.join(args.state,f'runs.sgd_{_reference_cache_tag(args)}.json')))
    runs=_matching_runs(all_runs,args)
    if not runs: raise ValueError('No eligible cached design runs for publication search plot')
    rates=np.array([r['stage2']/r['n_candidates'] for r in runs],float)
    randrate=float(baseline['estimated_joint_rate'])
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.8),gridspec_kw={'width_ratios':[1.12,1]})
    a,b=axes
    a.bar([0,1],[float(np.mean(rates))*1e6, randrate*1e6],color=['#537C8D','#9DA5AB'],width=.58)
    for k,rate in enumerate(rates): a.scatter([0],[rate*1e6],facecolors='none',edgecolors='black',s=30,zorder=3)
    a.set_xticks([0,1],['Five design runs\n(random generation + filters)','Independent\nrandom-draw baseline'])
    a.set_ylabel('Candidates meeting both filters per million')
    a.set_title('A',loc='left',fontsize=20,fontweight='bold')
    b.bar(['High Doench','Pass both'],[float(baseline['high_doench']),float(baseline['joint_pass'])],color=['#95B9C5','#537C8D'])
    b.set_ylabel('Count in independent baseline')
    b.set_title('B',loc='left',fontsize=20,fontweight='bold')
    b.text(.02,-.28,'Both arms use uniform random sequence generation;\nthis is a yield/reproducibility control, NOT\nan alternative-algorithm comparison.',transform=b.transAxes,fontsize=8,va='top')
    fig.tight_layout(w_pad=3); save(fig,'Supplementary_Independent_Random_Baseline')
    # Main Figure 03: model-only benchmark from output CSV.
    comparison=os.path.join(args.outdir,'published_landing_pad_literature_comparison.csv')
    if not os.path.isfile(comparison):
        opts=[x for x in os.listdir(args.outdir) if 'published' in x.lower() and x.endswith('.csv')]
        print('[publication] available comparison CSVs:',opts)
        raise FileNotFoundError('Expected published landing-pad per-guide CSV missing: '+comparison)
    dat=pd.read_csv(comparison)
    x=dat['max_CFD_both_strands'].to_numpy(float)
    y=dat['figure_Doench'].to_numpy(float)
    fig,ax=plt.subplots(figsize=(8.9,5.5))
    papers=list(dict.fromkeys(dat['paper'].astype(str)))
    pastel_map={
        'This work':'#F4A261',
        'Finnigan & Thorner 2016 mCAL':'#F6BD60',
        'Hou et al. 2018 Wicket':'#84A59D',
        'Baek et al. 2021 SGM':'#F28482',
        'Bourgeois et al. 2018':'#CDB4DB',
        'Rowe et al. 2020':'#B8C0E0',
        'Qi et al. 2021 PCR & Go':'#FFAFCC'
    }
    fallback=['#CDB4DB','#AEC6CF','#FFD6A5','#BDE0FE','#A8DADC','#F6BD60','#F5CAC3']
    for i,paper in enumerate(papers):
        sub=dat[dat['paper']==paper]
        is_work=str(paper).lower()=='this work'
        colour=pastel_map.get(paper,fallback[i % len(fallback)])
        ax.scatter(sub['max_CFD_both_strands'],sub['figure_Doench'],
             label=paper,s=140 if is_work else 78,marker='X' if is_work else 'o',
             edgecolors='black',linewidths=.9,facecolors=colour,color=colour,
             zorder=6 if is_work else 3)
    ax.axvline(args.cfd,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
    ax.axhline(args.doench,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
    ax.set_xlim(0,1.02)
    ax.set_ylim(0,1.03)
    ax.set_xlabel('Maximum native-genome CFD (lower is better)', fontsize=13)
    ax.set_ylabel('Predicted Doench score\n(higher is better)', fontsize=13, labelpad=11)
    # ax.set_title('Computationally predicted properties of published targets',loc='left',fontsize=14)
    ax.tick_params(axis='both', labelsize=12, width=1.2, length=5)
    ax.spines['left'].set_position(('outward', 4))
    ax.spines['bottom'].set_position(('outward', 4))
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    leg=ax.legend(loc='lower right',fontsize=8,frameon=True,ncol=2,borderpad=.6,handletextpad=.6,columnspacing=1.0)
    leg.get_frame().set_facecolor('white')
    leg.get_frame().set_edgecolor('#B0B0B0')
    leg.get_frame().set_linewidth(.8)
    fig.subplots_adjust(left=.24, right=.98, bottom=.17, top=.91)
    save(fig,'Figure_03_Published_Guide_Benchmark')

    # The functional chromosome-loss study is deliberately excluded from this
    # compact CEN3 methods paper; no Figure 05 or Figure 06 is produced.
    manifest = [
        ('Figure 01', 'CEN3 native PAM landscape', 'Chromosome III, natural targeting limitations'),
        ('Supplementary workflow', 'Design rationale and workflow', 'Conceptual schematic; CEN3 only'),
        ('Figure 02', 'Search funnel and genome-wide natural-guide comparison',
         'Preserved thesis Figure 4.4 plotting design, with SGD reference scores'),
        ('Supplementary random baseline', 'Independent random candidate yield',
         'Not a competing algorithm; descriptive reproducibility control'),
        ('Figure 03', 'Published synthetic guide comparison',
         'Model-only comparisons; no experimental editing efficiency inferred')]
    with open(os.path.join(dest, 'FIGURE_ORDER_AND_CAPTIONS.txt'),'w') as f:
        f.write('CEN3 METHODS PAPER — FIGURES AND LIMITATIONS\n\n')
        for no,title,note in manifest:
            f.write(f'{no}: {title}\n  {note}\n\n')
        f.write('PCR/Sanger evidence must be supplied as original experimental data before submission.\n')
        f.write('CEN3 missegregation, temperature-dependent effects, and bet-hedging are reserved for the later biological study.\n')
    print('[publication] Ordered manuscript graphics and figure manifest: '+dest)


def _report_append_data(args):
    """Append machine-readable audits and comparison tables to the single log."""
    import glob
    print('\n'+'='*78)
    print('APPENDIX: COMPLETE MACHINE-READABLE RESULTS AND AUDITS')
    print('='*78)
    for directory in (args.outdir, args.publication_dir):
        for path in sorted(glob.glob(os.path.join(directory, '*'))):
            if not path.endswith(('.csv', '.json', '.txt')):
                continue
            # Avoid duplicating the log, and avoid long redundant candidate dumps.
            if os.path.basename(path).startswith('run_output_'):
                continue
            print(f'\n--- {os.path.basename(path)} ---')
            with open(path, encoding='utf-8', errors='replace') as f:
                print(f.read())




# ===== SMALL-PAPER SEARCH-BUDGET SUMMARY (no additional sequence search) =====
def summarise_search_budget_csv(checkpoint_csv, output_dir):
    """Report selected existing checkpoints; no genome/scoring files or rerun needed.

    Cumulative budgets concatenate five independent 200M runs. Consequently,
    comparisons are descriptive and are NOT independent replicate tests.
    """
    import csv
    from pathlib import Path
    src = Path(checkpoint_csv)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    with src.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Checkpoint CSV is empty: ' + str(src))
    required = ('cumulative_n', 'best_doench_joint', 'lowest_CFD_joint',
                'best_balanced', 'stage1', 'stage2', 'replicate')
    missing = set(required) - set(rows[0])
    if missing:
        raise ValueError('Checkpoint CSV is missing: '+', '.join(sorted(missing)))
    def number(v):
        return float(v) if v not in ('', None, 'None', 'nan') else None
    points = sorted((dict(n=int(r['cumulative_n']),
                          replicates=int(r['replicate']),
                          doench=number(r['best_doench_joint']),
                          cfd=number(r['lowest_CFD_joint']),
                          balanced=number(r['best_balanced']),
                          stage1=int(r['stage1']), stage2=int(r['stage2']))
                     for r in rows), key=lambda r:r['n'])
    if len({r['n'] for r in points}) != len(points):
        raise ValueError('Duplicate cumulative search checkpoints')
    targets = (1_000_000, 10_000_000, 100_000_000, 200_000_000,
               500_000_000, 1_000_000_000)
    selected=[]
    for budget in targets:
        eligible=[r for r in points if r['n']<=budget]
        if eligible:
            chosen=eligible[-1]
            selected.append(dict(requested_budget=budget, actual_checkpoint=chosen['n'],
                                 **{k:chosen[k] for k in ('doench','cfd','balanced','stage1','stage2')}))
    with (dst/'Search_Budget_Key_Checkpoints.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['requested_budget','actual_checkpoint',
             'doench','cfd','balanced','stage1','stage2'])
        writer.writeheader();writer.writerows(selected)
    end=points[-1]
    def fmt(v): return 'not observed' if v is None else f'{v:.4f}'
    def checkpoint(b):
        a=[r for r in points if r['n']<=b]
        return a[-1] if a else None
    at200=checkpoint(200_000_000)
    at1m=checkpoint(1_000_000)
    boundary_note = ('The 200-million checkpoint ends the first independent run; '
                     'the cumulative 1-billion curve then appends four further independent searches. '
                     'These checkpoints are not independent biological or computational replicates.')
    limitations = ('The best Doench score and lowest CFD score may belong to DIFFERENT guides. '
                   'The balanced score, when present, assesses both predictions for the SAME guide; '
                   'it is an arbitrary, model-only normalised geometric mean and not observed editing efficiency. '
                   'CFD is a predicted off-target score, not a measured cleavage rate. '
                   'The final search size reflects a practical computational budget, not a global optimum.')
    summary=[
        'SMALL-PAPER COMPUTATIONAL FINDINGS — FROM SAVED CHECKPOINTS ONLY',
        'Checkpoint source: '+str(src),
        f"Final budget: {end['n']:,} sequences across {end['replicates']} seeded search run(s).",
        f"Final joint passes: {end['stage2']:,}; Doench passes: {end['stage1']:,}.",
        f"Best Doench among joint passers: {fmt(end['doench'])}.",
        f"Lowest maximum native-genome CFD among joint passers: {fmt(end['cfd'])}.",
        f"Best within-guide balanced model score: {fmt(end['balanced'])}.",
        boundary_note, limitations,
    ]
    if at200 and at200['n']==200_000_000:
        summary += [f"At 200M: Doench {fmt(at200['doench'])}; CFD {fmt(at200['cfd'])}; balanced {fmt(at200['balanced'])}."]
        if end['n']>at200['n'] and end['cfd'] is not None and at200['cfd'] is not None:
            summary += [f"Observed fall in best CFD from 200M to final budget: {at200['cfd']-end['cfd']:.4f} (model-score units)."]
    if at1m: summary += [f"First checkpoint at or below 1M: {at1m['n']:,} candidates; joint-pass count {at1m['stage2']:,}."]
    (dst/'Search_Budget_Analysis_For_Paper.txt').write_text('\n\n'.join(summary)+'\n',encoding='utf-8')
    manuscript=(
       'RESULTS (fill the numeric fields from Search_Budget_Key_Checkpoints.csv):\n'
       f"Across five seeded searches, {end['n']:,} candidate 30-nt contexts were evaluated "
       'using a fixed CGG PAM. Candidates were screened for predicted Doench Rule Set 1 '
       'activity (≥0.98) and maximum native-genome CFD score (≤0.20) on both DNA strands. '
       'As the cumulative search budget increased, the highest Doench score among jointly passing '
       'candidates increased, whereas the minimum CFD score decreased (Figure X). '
       'The on-target score showed diminishing improvements at larger budgets, while the lowest '
       'off-target score continued to decrease. The maximum Doench and minimum CFD trajectories '
       'may correspond to different guides; neither represents measured activity. '
       'One billion sequences was a computationally practical stopping point, not an established optimum.\n\n'
       'FIGURE CAPTION:\n'
       'Figure X. Effect of cumulative search budget on predicted guide properties. '
       'Across five independent seeded searches of 200 million candidate contexts each, '
       'the best Doench score (left axis; higher is better) and lowest maximum '
       'both-strand native-genome CFD score (right axis; lower is better) were tracked '
       'among candidates meeting both predefined filters (Doench ≥0.98; CFD ≤0.20). '
       'These trajectories represent separate per-metric optima that need not correspond '
       'to the same guide. Results are computational predictions, not measured cutting '
       'or editing efficiency. The one-billion-candidate limit reflects the search budget.\n\n'
       'DISCUSSION:\n'
       'A larger search budget expanded the set of candidates meeting both model-defined '
       'criteria and improved the best attained predicted specificity. The gains must be '
       'balanced against computational cost. The search does not establish that one '
       'billion sequences are necessary or universally optimal; smaller searches may '
       'already identify guides passing the design thresholds.\n')
    (dst/'Search_Budget_Paste_Into_Manuscript.txt').write_text(manuscript,encoding='utf-8')
    print('[search-budget] Existing checkpoint summary and paste-ready text:',dst)
    return selected


# ===== ADDITIVE SEARCH-SCALE ANALYSIS (original code above preserved) =====
def run_search_scale_added(args):
    #!/usr/bin/env python3
    """ADDITIVE Cas9 search-scale analysis. Run using the green PyCharm Run button.

    Self-contained: uses the Doench/CFD functions in THIS running program.
    The main search and its reference/scoring functions are unchanged.

    Five independent, seeded streams of up to 200 million each. A full fresh
    one-billion-candidate genome-wide CFD analysis is computationally intensive.
    Progress is checkpointed after each sampling checkpoint. Rerun to resume.

    Outputs go exclusively to:
    /Users/macbook/Documents/PycharmProjects/BetHedging/Paper_Small_CRISPR_Files/
    Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures/
    Search_Scale_Analysis/

    Figures: cumulative filter survivors; best Doench; best specificity; best
    balanced feasible quality; runtime; diminishing returns. CSV, state, and
    scientific report also saved there. Existing figure files are untouched.
    """
    import os, sys, json, math, time, csv
    from pathlib import Path
    import numpy as np

    HERE = Path(__file__).resolve().parent
    MAC_OLD_ROOT = Path('/Users/macbook/Documents/PycharmProjects/BetHedging/Paper_betting-on-error-main_Thesis/Bet_Hedging_Files_Github_Ready/Synthetic_Cut_Site_Generator_Github_Ready')
    FIG_PARENT = Path('/Users/macbook/Documents/PycharmProjects/BetHedging/Paper_Small_CRISPR_Files/Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures')
    OUT = (FIG_PARENT if FIG_PARENT.parent.is_dir() else HERE / 'Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures') / 'Search_Scale_Analysis'
    # To run just a pilot (and assess practical speed), set this to 1_000_000.
    MAX_CANDIDATES = 1_000_000_000
    N_REPLICATES = 5  # the validated five independent 200-million streams; configurable
    PER_REPLICATE = MAX_CANDIDATES // N_REPLICATES
    MAX_BATCH = 2_000_000  # Original thesis maximum, attained at 200M per run
    # At every size checkpoint, the generation batch is ceil(size / 100).
    CHECKPOINTS_LOCAL = sorted(set([1,10,100,1000,10_000,100_000,250_000,500_000,1_000_000] + list(range(2_000_000,200_000_001,2_000_000))))
    # The batch size scales with the current per-run checkpoint; the first tiny
    # checkpoints use at least one candidate per batch. At 200M it reaches 2M.
    # Checkpoint results are observations along a continuous independent run, not extra trials.
    ENABLE_EXTRA_REPLICATES = False  # turn on to add five more full 200m replicates (about two extra hours)
    BATCH_PILOT_CANDIDATES = 2_000_000  # same input candidates per measurement; cached afterwards
    BATCH_REPEATS = 3
    BATCH_COUNTS = [1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000,50000,100000,200000,500000,1000000]
    # A 1m-batch configuration has just 1,000 candidates per batch, which is inefficient but measurable on a pilot.
    # Full billion-run for EVERY batch configuration is intentionally not the default: 19 billion evaluations per replicate.
    FULL_BILLION_BATCH_SWEEP = False
    DOENCH_THRESHOLD = 0.98
    CFD_THRESHOLD = 0.20
    SEEDS = [1,2,3,4,5]
    # Quality is a descriptive, declared balanced utility in the feasible region:
    # geometric mean of (Doench-0.98)/0.02 and (0.20-CFD)/0.20. No biological calibration.

    def locate():
        # Use precisely the same loaded Python module, genome and score tables
        # as cmd_search(), rather than importing another version from disk.
        mod = sys.modules[__name__]
        rdir = Path(args.state).resolve()
        required = (args.genome, args.mm_scores, args.pam_scores)
        missing = [str(path) for path in required if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError('Missing current run inputs: ' + ', '.join(missing))
        if Path(args.genome).name != 'SGD_chromosomes.fna':
            raise ValueError('Search-size sweep requires SGD_chromosomes.fna, matching the thesis analysis.')
        _scoring_reference_records(args)  # reject non-chromosome-separated FASTA
        return mod, rdir, Path(__file__).resolve()

    def quality(d,c):
        return math.sqrt(max(0,(d-DOENCH_THRESHOLD)/(.02))*max(0,(CFD_THRESHOLD-c)/(.20)))

    def best_record():
        return {'n':0,'stage1':0,'stage2':0,'best_doench_stage1':None,'best_doench_joint':None,
                'lowest_CFD_joint':None,'best_balanced':None,'best_balanced_guide':'',
                'best_balanced_doench':None,'best_balanced_CFD':None,
                'elapsed_search_sec':0.0,'elapsed_cfd_sec':0.0}

    def batch_for_search_size(search_size):
        """One hundred batches per standalone per-run search budget (rounded up)."""
        return max(1, min(MAX_BATCH, (int(search_size) + 99) // 100))

    def process_to(mod,score_set,scorer,seed,goal,rec,rng):
        """Original two-stage pipeline within each search-size interval.

        Stage 1 generates/scans 30mers in ceil(goal / 100)-candidate batches,
        and retains and ranks the Doench passers. Only after finishing the
        interval does Stage 2 screen those passers against both-strand CFD.
        Intervals partition a seed's single continuous RNG stream; checkpoint
        boundaries are not independent runs and never reset the RNG.
        """
        start_time=time.perf_counter()
        hits=[]
        n_batches=0
        current_batch = batch_for_search_size(goal)
        while rec['n']<goal:
            m=min(current_batch, goal-rec['n'])
            ctx=rng.integers(0,4,size=(m,mod.CONTEXT_LEN),dtype=np.uint8)
            ctx[:,24]=1;ctx[:,25]=2;ctx[:,26]=2
            scores=mod.calc_doench_vec(ctx)
            prev=rec['best_doench_stage1']
            score_max=float(scores.max())
            rec['best_doench_stage1']=max(score_max,prev if prev is not None else 0)
            kept=np.flatnonzero(scores>=DOENCH_THRESHOLD)
            rec['stage1']+=int(len(kept))
            for j in kept:
                hits.append((mod.decode(ctx[j]),float(scores[j])))
            rec['n']+=m
            n_batches+=1
            del ctx,scores
        # Mirror cmd_search: screen in descending Doench order, after stage 1.
        hits.sort(key=lambda item:item[1],reverse=True)
        for context,d in hits:
            guide=context[4:24]
            ts=time.perf_counter()
            c,_=scorer.max_cfd(guide,score_set,CFD_THRESHOLD)
            rec['elapsed_cfd_sec']+=time.perf_counter()-ts
            if c>CFD_THRESHOLD:
                continue
            rec['stage2']+=1
            rec['best_doench_joint']=max(d,rec['best_doench_joint'] if rec['best_doench_joint'] is not None else 0)
            rec['lowest_CFD_joint']=min(c,rec['lowest_CFD_joint'] if rec['lowest_CFD_joint'] is not None else 1)
            q=quality(d,c)
            if rec['best_balanced'] is None or q>rec['best_balanced']:
                rec['best_balanced']=q
                rec['best_balanced_guide']=guide
                rec['best_balanced_doench']=d
                rec['best_balanced_CFD']=c
        rec['elapsed_search_sec']+=time.perf_counter()-start_time
        return rec

    def fmt(v,precision=5): return 'n/a' if v is None else f'{v:.{precision}f}'

    def knee(rows, metric):
        """First sample size reaching >=95% of final attained optimum and staying there.
        A fixed 95% convention, not a statistically proven global optimum.
        """
        final=rows[-1].get(metric)
        if final is None or final<=0:return None
        for r in rows:
            if r[metric] is not None and r[metric]>=.95*final:return r['cumulative_n']
        return None

    def plot(rows):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
            'font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':11,
            'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
        pale=['#A9BBD3','#E9AFB7','#AED6C1','#C5B4DA','#E8C99C']
        x=np.array([r['cumulative_n'] for r in rows],float)
        def save(stem,fn):
            fig,ax=plt.subplots(figsize=(9.3,5.9));fn(ax)
            ax.set_xscale('symlog',linthresh=100,base=10)
            ax.set_xlim(left=0)
            from matplotlib.ticker import FuncFormatter, FixedLocator
            ticks=[0,1,10,100,1000,10000,100000,1000000,10000000,100000000,1000000000]
            ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if t<=max(x)*1.01]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if v==0 else f'$10^{{{int(round(math.log10(v)))}}}$'))
            ax.set_xlabel('Cumulative randomly generated candidate sequences')
            ax.spines['left'].set_position(('outward',6));ax.spines['bottom'].set_position(('outward',6));ax.grid(False)
            ax.tick_params(width=1.1,length=5)
            fig.subplots_adjust(left=.16,right=.97,bottom=.18,top=.95)
            fig.savefig(OUT/(stem+'.png'),dpi=300,bbox_inches='tight')
            plt.close(fig)
        def survivors(ax):
            ax.plot(x,[r['stage1'] for r in rows],'-',color=pale[1],lw=2.6,label='Pass Doench ≥ 0.98')
            ax.plot(x,[r['stage2'] for r in rows],'-',color=pale[2],lw=2.6,label='Pass Doench + CFD ≤ 0.20')
            ax.set_ylabel('Cumulative passing sequences');ax.legend(frameon=False)
        save('01_Cumulative_Filter_Passes',survivors)
        def metric(stem,key,ylabel,colour):
            def f(ax):
                yy=np.array([r[key] if r[key] is not None else np.nan for r in rows])
                ax.plot(x,yy,'-',color=colour,lw=2.6)
                ax.set_ylabel(ylabel)
            save(stem,f)
        metric('02_Best_On_Target_After_Both_Filters','best_doench_joint','Best passing-guide Doench score',pale[1])
        def off(ax):
            y=[r['lowest_CFD_joint'] if r['lowest_CFD_joint'] is not None else np.nan for r in rows]
            ax.plot(x,y,'-',lw=2.6,color=pale[2]);ax.set_ylabel('Lowest CFD among jointly passing guides')
        save('03_Best_Off_Target_After_Both_Filters',off)
        metric('04_Balanced_Quality','best_balanced','Best balanced model-only quality (0–1)',pale[3])
        def runtime(ax):
            ax.plot(x,[r['elapsed_search_sec']/3600 for r in rows],'-',color=pale[4],lw=2.8)
            ax.set_ylabel('Accumulated wall-clock processing time (hours)')
        save('05_Computation_Time',runtime)
        def diminishing(ax):
            q=np.array([r['best_balanced'] if r['best_balanced'] is not None else np.nan for r in rows])
            ax.plot(x,q,'-',lw=2.5,color=pale[3],label='Best balanced feasible quality')
            if np.isfinite(q[-1]) and q[-1]>0:
                ax.axhline(.95*q[-1],ls='--',lw=1.5,color='.45',label='95% of final attained best')
                cp=knee(rows,'best_balanced')
                if cp:ax.axvline(cp,ls=':',lw=1.3,color='.55',label='First attainment')
            ax.set_ylabel('Best balanced model-only quality (0–1)');ax.legend(frameon=False,loc='lower right')
        save('06_Diminishing_Returns',diminishing)

    def batch_benchmark(mod, rdir, output_dir):
        """Benchmarks chunk-size overhead on an equal fixed workload. Does NOT claim
        to have rerun one billion for each setting. Uses numpy generation and
        Doench screening only, because CFD is per filtered candidate independent
        of generation chunk size. Produces measured AND estimated values.
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from statistics import median
        import csv
        cache_file=rdir/'SEARCH_SCALE_BATCH_BENCHMARK_v2.json'
        identity={'pilot_n':BATCH_PILOT_CANDIDATES,'repeats':BATCH_REPEATS,
                  'batch_counts':BATCH_COUNTS,'numpy':np.__version__,
                  'genome_sha256':mod._sha256(args.genome)}
        if cache_file.exists():
            payload=json.loads(cache_file.read_text())
            if payload.get('identity')==identity:
                data=payload['data'];print('[batch] loaded cached timings from',cache_file)
            else: data=None
        else:data=None
        if data is None:
            data=[]
            for count in BATCH_COUNTS:
                # Requested count is number of processing batches per billion.
                chunk=max(1,math.ceil(1_000_000_000/count))
                timings=[];peaks=[]
                for repeat in range(BATCH_REPEATS):
                    rng=np.random.default_rng(8100+repeat)
                    t0=time.perf_counter();done=0;passed=0
                    while done<BATCH_PILOT_CANDIDATES:
                        m=min(chunk,BATCH_PILOT_CANDIDATES-done)
                        a=rng.integers(0,4,size=(m,30),dtype=np.uint8)
                        a[:,24:27]=[1,2,2]
                        z=mod.calc_doench_vec(a)
                        passed+=int(np.count_nonzero(z>=DOENCH_THRESHOLD))
                        done+=m
                    timings.append(time.perf_counter()-t0)
                    peaks.append(chunk*30/1e6) # input array only; model also allocates temporaries
                data.append({'number_of_batches_per_billion':count,'candidate_batch_size':chunk,
                     'pilot_candidates':BATCH_PILOT_CANDIDATES,'measured_stage1_sec':median(timings),
                     'measured_stage1_min_sec':min(timings),'measured_stage1_max_sec':max(timings),
                     'projected_stage1_hours_per_billion':median(timings)*(1_000_000_000/BATCH_PILOT_CANDIDATES)/3600,
                     'input_array_MB':chunk*30/1e6,
                     'note':'Billion timing is LINEAR PROJECTION of stage-1-only fixed pilot; not an observed billion run. CFD not included.'})
                print(f'[batch] {count:>7,} batches/billion, {chunk:>10,} candidates/batch, pilot {median(timings):.3f}s',flush=True)
            cache_file.write_text(json.dumps({'identity':identity,'data':data},indent=2))
        with (output_dir/'batch_size_benchmark.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        return data

    def combined_plots(rows, batches, state):
        """Figure 07 and 07C: jointly passing score trajectories."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator, LogFormatterMathtext

        x = np.asarray([r['cumulative_n'] for r in rows], dtype=float)
        on = np.asarray([r['best_doench_joint'] if r['best_doench_joint'] is not None
                         else np.nan for r in rows], dtype=float)
        off = np.asarray([r['lowest_CFD_joint'] if r['lowest_CFD_joint'] is not None
                          else np.nan for r in rows], dtype=float)
        bal = np.asarray([r['best_balanced'] if r['best_balanced'] is not None
                          else np.nan for r in rows], dtype=float)
        valid = np.isfinite(on) & np.isfinite(off)
        if not np.any(valid):
            print('[figure 07] No jointly passing guides; skipping quality plot.')
        else:
            # Figure 07: on-target and off-target only, no dotted 200M line.
            fig, left = plt.subplots(figsize=(10.2, 6.2))
            fig.subplots_adjust(left=.15, right=.85, bottom=.18, top=.96)
            right = left.twinx()
            pink, green = '#B85C79', '#3F937F'
            h1, = left.plot(x, on, '-', color=pink, lw=2.6,
                            label='Best on-target (Doench)')
            h2, = right.plot(x, off, '-', color=green, lw=2.6,
                             label='Best off-target (CFD)')
            left.set_ylim(0.97, 1.00)
            right.set_ylim(0.07, 0.20)
            left.set_ylabel('Best on-target (Doench; higher better)')
            right.set_ylabel('Best off-target (CFD; lower better)')
            left.tick_params(axis='y', colors='black')
            right.tick_params(axis='y', colors='black')
            left.spines['left'].set_position(('outward', 6))
            left.spines['bottom'].set_position(('outward', 6))
            left.spines['top'].set_visible(False)
            left.spines['right'].set_visible(False)
            right.spines['top'].set_visible(False)
            right.spines['left'].set_visible(False)
            right.spines['bottom'].set_visible(False)
            right.spines['right'].set_position(('outward', 6))
            left.grid(False)
            right.grid(False)
            left.set_xscale('log', base=10)
            left.set_xlim(1e4, MAX_CANDIDATES)
            left.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
            left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
            left.set_xlabel('Number of candidates searched')
            left.legend([h1,h2], [h1.get_label(),h2.get_label()],
                        loc='upper left', frameon=False)
            fig.savefig(OUT/'07_Search_Budget_On_Target_and_Off_Target.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

            # Figure 07C: add the best overall jointly feasible guide-quality curve.
            fig, left = plt.subplots(figsize=(10.8, 6.2))
            fig.subplots_adjust(left=.15, right=.88, bottom=.18, top=.96)
            right = left.twinx()
            extra = left.twinx()
            extra.spines['right'].set_position(('outward', 52))
            pink, green, dark = '#B85C79', '#3F937F', '#444444'
            h1, = left.plot(x, on, '-', color=pink, lw=2.6,
                            label='Best on-target (Doench)')
            h2, = right.plot(x, off, '-', color=green, lw=2.6,
                             label='Best off-target (CFD)')
            h3, = extra.plot(x, bal, '-', color=dark, lw=2.4,
                             label='Best overall jointly feasible guide')
            left.set_ylim(0.97, 1.00)
            right.set_ylim(0.07, 0.20)
            finite_bal = bal[np.isfinite(bal)]
            if finite_bal.size:
                lo = max(0.0, float(finite_bal.min()) - 0.02)
                hi = min(1.0, float(finite_bal.max()) + 0.02)
                if hi <= lo:
                    hi = min(1.0, lo + 0.1)
                extra.set_ylim(lo, hi)
            else:
                extra.set_ylim(0.0, 1.0)
            left.set_ylabel('Best on-target (Doench; higher better)')
            right.set_ylabel('Best off-target (CFD; lower better)')
            extra.set_ylabel('Best overall jointly feasible guide (balanced quality)')
            for ax in (left, right, extra):
                ax.tick_params(axis='y', colors='black')
                ax.grid(False)
            left.spines['left'].set_position(('outward', 6))
            left.spines['bottom'].set_position(('outward', 6))
            left.spines['top'].set_visible(False)
            left.spines['right'].set_visible(False)
            right.spines['top'].set_visible(False)
            right.spines['left'].set_visible(False)
            right.spines['bottom'].set_visible(False)
            right.spines['right'].set_position(('outward', 6))
            extra.spines['top'].set_visible(False)
            extra.spines['left'].set_visible(False)
            extra.spines['bottom'].set_visible(False)
            left.set_xscale('log', base=10)
            left.set_xlim(1e4, MAX_CANDIDATES)
            left.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
            left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
            left.set_xlabel('Number of candidates searched')
            left.legend([h1,h2,h3],
                        [h1.get_label(),h2.get_label(),h3.get_label()],
                        loc='upper left', frameon=False)
            fig.savefig(OUT/'07C_Search_Budget_With_Best_Overall_Guide.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

        # Keep the separate batch-overhead figure; Figure 07 has no batch panel.
        xx = np.asarray([r['number_of_batches_per_billion'] for r in batches], float)
        yy = np.asarray([r['projected_stage1_hours_per_billion'] for r in batches], float)
        f, z = plt.subplots(figsize=(9.3, 5.7))
        z.plot(xx, yy, color='#B9A8D4', lw=2.4)
        z.set_xscale('symlog', linthresh=1, base=10)
        z.set_xlim(0, 1e6)
        z.set_xlabel('Number of batches per billion')
        z.set_ylabel('Projected stage-1 runtime (hours)')
        z.spines['top'].set_visible(False)
        z.spines['right'].set_visible(False)
        f.tight_layout()
        f.savefig(OUT/'08_Batch_Size_Runtime_Benchmark.png', dpi=300)
        plt.close(f)


    def unfiltered_early_figure(mod, sets, scorer, rdir, hashes):
        """Separate pilot: CFD for EVERY candidate, with NO score threshold.

        Full 1B unfiltered CFD cannot be recovered from the thresholded cache;
        rerunning CFD on every candidate in the billion would be much larger.
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator, LogFormatterMathtext
        n = 100  # deliberately small and explicitly named unfiltered pilot
        seed = 1
        cache = rdir / 'SEARCH_SCALE_UNFILTERED_EARLY_SELF_CONTAINED_v1.json'
        identity = {'n': n, 'seed': seed, 'reference_hashes': hashes,
                    'definition': 'every guide CFD, no Doench or CFD thresholds'}
        payload = None
        if cache.exists():
            try:
                candidate = json.loads(cache.read_text())
                if candidate.get('identity') == identity:
                    payload = candidate
            except (ValueError, OSError):
                pass
        if payload is None:
            rng = np.random.default_rng(seed)
            arr = rng.integers(0, 4, size=(n, 30), dtype=np.uint8)
            arr[:, 24:27] = [1,2,2]
            scores = mod.calc_doench_vec(arr)
            cfd = [float(scorer.max_cfd(mod.decode(arr[j,4:24]),
                                        sets['both'], threshold=None)[0])
                   for j in range(n)]
            payload = {'identity': identity, 'doench': scores.tolist(), 'cfd': cfd}
            cache.write_text(json.dumps(payload, indent=1))
        x = np.arange(1, n+1)
        on = np.maximum.accumulate(np.asarray(payload['doench'], float))
        off = np.minimum.accumulate(np.asarray(payload['cfd'], float))
        fig, left = plt.subplots(figsize=(10.2,6.2))
        fig.subplots_adjust(left=.15, right=.85, bottom=.18, top=.96)
        right = left.twinx()
        h1, = left.step(x, on, where='post', lw=2.6, color='#B85C79',
                        label='Best on-target (Doench)')
        h2, = right.step(x, off, where='post', lw=2.6, color='#3F937F',
                         label='Best off-target (CFD)')
        left.set_ylim(0,1.02); right.set_ylim(0,1.02)
        left.set_ylabel('Best Doench (higher better)')
        right.set_ylabel('Lowest genome-wide CFD (lower better)')
        left.set_xscale('log'); left.set_xlim(1,n)
        left.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        left.set_xlabel('Candidates evaluated (independent unfiltered 100-sequence pilot)')
        left.spines['left'].set_position(('outward',6))
        left.spines['bottom'].set_position(('outward',6))
        for ax in (left,right):
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(False)
            ax.tick_params(axis='y',colors='black')
        right.spines['left'].set_visible(False)
        right.spines['bottom'].set_visible(False)
        left.legend([h1,h2],[h1.get_label(),h2.get_label()],loc='upper left',frameon=False)
        fig.savefig(OUT/'07B_Unfiltered_Early_Search_Pilot.png',dpi=300,bbox_inches='tight')
        plt.close(fig)
        print('[figure 07B] unfiltered pilot 1–100: every candidate fully CFD-scored; NOT an unfiltered billion-sequence analysis.')

    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        mod,rdir,original=locate()
        import hashlib
        hashes={name:mod._sha256(path) for name,path in [('SGD_chromosomes.fna',args.genome),('mismatch_score.pkl',args.mm_scores),('pam_scores.pkl',args.pam_scores)]}
        hkey={'implementation':'same_running_module_two_stage_scaled_batch_v3','reference_hashes':hashes,'doench':DOENCH_THRESHOLD,'cfd':CFD_THRESHOLD,'seeds':SEEDS,'per_replicate':PER_REPLICATE,'batch_rule':'ceil(per_run_checkpoint/100), capped at 2000000', 'checkpoint_policy':'early small; every 2M after 2M; variable 1pct batch','method':'Doench-first then sorted-survivor CFD within each checkpoint interval'}
        # Put durable search checkpoints beside the FASTA and scoring tables.
        checkpoint_file=rdir/'SEARCH_SCALE_RESUME_STATE_SELF_CONTAINED_SCALED_BATCH_TWO_STAGE_v3.json'
        # Only reuse a checkpoint created under the identical scaled-batch method.
        if checkpoint_file.exists():
            state=json.loads(checkpoint_file.read_text())
            if state['identity']!=hkey:raise RuntimeError('Reference or search settings changed. Preserve/rename RESUME_STATE.json before a new experiment.')
        else:
            # Fresh experiment only: old 100,000-candidate batch caches are
            # deliberately NOT loaded as results of the thesis-matched method.
            # Keep them on disk for provenance and comparison.
            state={'identity':hkey,'replicate_records':[],'complete_rows':[],'active':None}
            print('[cache] No scaled-batch checkpoint found; starting a fresh checkpoint-sized/100 sweep.')
            print('[cache] Historical v2 / DENSE_v3 caches will remain untouched.')
        legacy_completed = False
        print('Self-contained Cas9 search-size sweep using the same SGD Doench/CFD scoring functions.')
        print(f'[method] Search-scale batches = ceil(per-run checkpoint / 100), capped at {MAX_BATCH:,} candidates.')
        print('[method] Main-search code still uses the original fixed 2,000,000 maximum batch.')
        print('[method] At each checkpoint: finish Doench scoring first, sort its passing contexts, then run genome-wide CFD.')
        print('Original:',original,'\nReference:',rdir,'\nOutput:',OUT)
        if ENABLE_EXTRA_REPLICATES:
            print('NOTE: enable a separate ten-stream analysis by changing N_REPLICATES and seeds; cached five-stream data remain intact.')
        if MAX_CANDIDATES!=1_000_000_000:print('PILOT SETTING: MAX_CANDIDATES is not one billion; do not label as a billion-sequence analysis.')
        class A:pass
        a=A();a.state=args.state;a.genome=args.genome;a.force=False
        sets=mod.get_protospacers(a)
        scorer=mod.CfdScorer(args.mm_scores,args.pam_scores)
        for idx,seed in enumerate(SEEDS):
            if idx<len(state['replicate_records']):continue
            active=state['active']
            if active is not None:
                assert active['seed']==seed
                rec=active['record'];rng=np.random.default_rng();rng.bit_generator.state=active['rng_state']
            else:rec=best_record();rng=np.random.default_rng(seed)
            milestones=[z for z in CHECKPOINTS_LOCAL if z<=PER_REPLICATE]
            if PER_REPLICATE not in milestones:milestones.append(PER_REPLICATE)
            for end in milestones:
                if rec['n']>=end:continue
                rec=process_to(mod,sets['both'],scorer,seed,end,rec,rng)
                state['active']={'seed':seed,'record':rec,'rng_state':rng.bit_generator.state}
                state['complete_rows'].append({'replicate':idx+1,'local_n':end,'record':dict(rec)})
                if not legacy_completed:
                    checkpoint_file.write_text(json.dumps(state,indent=1))
                print(f'Replicate {idx+1}/{N_REPLICATES}: {end:,} sequences | Doench {rec["stage1"]:,} | joint {rec["stage2"]:,} | best quality {fmt(rec["best_balanced"])}',flush=True)
            state['replicate_records'].append(dict(rec));state['active']=None
            if not legacy_completed:
                checkpoint_file.write_text(json.dumps(state,indent=1))
        # Aggregate checkpoints across 5 * 200m sequentially; each run stays independent.
        rows=[]; offset_n=offset1=offset2=0; offset_seconds=0.0
        across={'best_doench_stage1':None,'best_doench_joint':None,'lowest_CFD_joint':None,'best_balanced':None}
        for i, seed in enumerate(SEEDS):
            rep=[r for r in state['complete_rows'] if r['replicate']==i+1]
            for z in rep:
                r=z['record'];row={'replicate':i+1,'local_n':r['n'],'cumulative_n':offset_n+r['n'],
                    'stage1':offset1+r['stage1'],'stage2':offset2+r['stage2'],
                    'elapsed_search_sec':offset_seconds+r['elapsed_search_sec']}
                for k in across:
                    v=r[k]
                    if v is not None:
                        across[k]=(max if k!='lowest_CFD_joint' else min)(v,across[k]) if across[k] is not None else v
                    row[k]=across[k]
                rows.append(row)
            fin=state['replicate_records'][i]
            offset_n+=fin['n'];offset1+=fin['stage1'];offset2+=fin['stage2'];offset_seconds+=fin['elapsed_search_sec']
        fields=list(rows[0]);csvpath=OUT/'search_scale_checkpoints.csv'
        with csvpath.open('w',newline='') as f:
            w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
        plot(rows)
        summarise_search_budget_csv(csvpath, OUT)
        benchmark=batch_benchmark(mod,rdir,OUT)
        combined_plots(rows,benchmark,state)
        unfiltered_early_figure(mod, sets, scorer, rdir, hashes)
        km=knee(rows,'best_balanced');end=rows[-1];total=end['cumulative_n']
        x=np.array([r['cumulative_n'] for r in rows if r['cumulative_n']>=1000],float)
        y=np.array([r['elapsed_search_sec'] for r in rows if r['cumulative_n']>=1000],float)
        exponent=float(np.polyfit(np.log(x),np.log(y),1)[0]) if len(x)>2 and np.all(y>0) else None
        # Cross-replicate stage counts and reasonable descriptive variability.
        counts=[r['stage2'] for r in state['replicate_records']]
        speed=end['elapsed_search_sec']/total if total else None
        text=[f'CAS9 SEARCH-SIZE AND DIMINISHING-RETURNS ANALYSIS',
          f'Self-contained running script: {original}',f'Genome: {args.genome}',
          'Search: independent random 30mers with fixed CGG PAM; search-size generation batches scale as ceil(current per-run checkpoint / 100), capped at 2 million. Doench Rule Set 1 >=0.98 is evaluated first within each checkpoint interval, then qualifying contexts are genome-wide CFD-screened at <=0.20.',
          f'Candidates sampled: {total:,} in {N_REPLICATES} independent seeded runs of {PER_REPLICATE:,}.',
          f'Doench passes: {end["stage1"]:,}; combined passes: {end["stage2"]:,}; yield: 1 per {total/end["stage2"]:,.0f} candidates.' if end['stage2'] else 'No jointly passing candidates.',
          f'Replicate joint passes: {counts}',
          f'Best Doench among joint passers: {fmt(end["best_doench_joint"])}',
          f'Lowest genome-wide CFD among joint passers: {fmt(end["lowest_CFD_joint"])}',
          f'Best balanced quality among joint passers: {fmt(end["best_balanced"])}',
          f'Time spent: {end["elapsed_search_sec"]/3600:.3f} hours; mean seconds per million: {speed*1e6:.3f}' if speed is not None else 'Runtime unavailable.',
          f'Empirical log-log runtime scaling exponent (includes startup and CFD): {fmt(exponent,3)}',
          f'First checkpoint reaching 95% of best balanced quality found by end of search: {km:,}' if km else 'No quality-plateau checkpoint identified.',
          'IMPORTANT: 95%-of-final is a descriptive, retrospective stopping convention. It DOES NOT prove a global optimum or that one billion is a universal sweet spot.',
          'A million-sequence sample can yield usable sequences; the advantage of more sampling must be tested as improvements in attainable quality, diversity, or probability of finding an acceptable guide.',
          'The balanced score is an explicitly declared descriptive geometric mean of NORMALISED on-target and off-target margins, not biological editing efficiency.',
          'Best Doench and best CFD can belong to DIFFERENT guides. Balanced score is computed within the SAME guide, avoiding artificial pairing of marginal optima.',
          'Runtime exponent is hardware- and cache-dependent; computational complexity of stage 1 is O(N), with the CFD stage scaling with number of candidates passing Doench and genomic target set size.',
          (('Historical cached 100,000-sequence generation batches were used for this figure and its measured runtimes; do not describe these as a 2M-batch timing experiment.' if legacy_completed else 'New 2,000,000-sequence generation batches were used, consistent with the thesis main-search batch setting.') + ' For new runs, each checkpoint interval is generated and Doench-screened first, then its sorted Doench passers are CFD-screened. Historical cached results used a 100k batch and interleaved screening; nested checkpoints are not independent statistical replicates.'),
          'Do not use inferential p-values across nested checkpoints as if they were independent experiments.',
          'The figure and report do not support the assertion that one billion is necessary unless the measured curve demonstrates sustained gains at that scale.',
          'Batch count changes memory usage and Stage 1 Python overhead, not the number of sequences or CFD genomic comparisons.',
          'Batch timings are measured on a fixed pilot workload, with a clearly labelled linear projection to one billion; not billion-length runs for each batch setting.',
          'Figure 07 overlays exact jointly passing Doench and CFD curves from Figures 02/03 (Doench >=0.98 and CFD <=0.20). Figure 07B is a separate 100-candidate threshold-free pilot, not the billion-sequence unfiltered curve.',
          'Outputs are ADDITIONAL; the main analysis and publication figure functions are unchanged.']
        (OUT/'PASTEABLE_FINDINGS_AND_METHODS.txt').write_text('\n\n'.join(text)+'\n')
        (OUT/'summary.json').write_text(json.dumps({'total':total,'joint_pass':end['stage2'],'doench_pass':end['stage1'],
          'quality_95pct_checkpoint':km,'runtime_exponent':exponent,'mean_s_per_candidate':speed,
          'per_replicate_pass_counts':counts,'input_sha256':hashes},indent=2))
        print('\n'.join(text));print('\nSearch-size PNG plots, CSV and report saved to:',OUT)


    main()


def cmd_all(args):
    print('\n########## 0/7 SGD chromosome reference ##########\n')
    records = _fasta_with_headers(args.genome)
    if len(records) < 16 or len({h for h, _ in records}) != len(records):
        raise ValueError('Expected separate SGD chromosome records, no joined genome')
    _sgd_chromosomes(args.genome)
    print(f'SGD reference: {len(records)} independent records; SHA256 {_sha256(args.genome)}')
    print('The program does not read or require whole_genes.fna.')
    print('\n########## 1/7 selfcheck ##########\n')
    cmd_selfcheck(args)
    print('\n########## 2/7 native CEN3 ##########\n')
    cmd_composition(args)
    cmd_native(args)
    print('\n########## 3/7 installed guide ##########\n')
    cmd_validate(args)
    print('\n########## 4/7 fresh reference-specific search and null ##########\n')
    cmd_search(args)
    cmd_null(args)
    cmd_figures(args)
    print('\n########## 5/7 literature and reproducibility audits ##########\n')
    cmd_compare_mcal(args)
    cmd_compare_literature(args)
    print('\n########## 6/7 random baseline and publication figures ##########\n')
    cmd_random_baseline(args)
    cmd_publication_figures(args)
    _report_append_data(args)
    print('\n########## 7/7 ADDITIONAL SEARCH-SCALE AND DIMINISHING-RETURNS ANALYSIS ##########\n')
    run_search_scale_added(args)
    print('\nFINAL SCORING POLICY: separate SGD FASTA chromosome records only.')
    print('CEN3-ONLY METHODS PAPER: no CEN8 analyses, no chromosome-loss data, no Figure 05 or 06.')
    print('OUTPUT POLICY: one complete TXT report + PNG figures; caches internal.')


class ConsoleAndFile:
    """Preserve the COMPLETE run log, but limit thousands of console candidate rows."""
    _candidate = re.compile(r"^\s+\d+\s*[ACGT]{20}\s*\+\s*CGG\s+")

    def __init__(self, console, output, max_candidates=10):
        self.console = console
        self.output = output
        self.max_candidates = max_candidates
        self.n_candidates = 0
        self.pending = ""
        self.notified = False

    def _line(self, line):
        self.output.write(line)
        if self._candidate.match(line):
            self.n_candidates += 1
            if self.n_candidates > self.max_candidates:
                if not self.notified:
                    self.console.write("    [Remaining candidate rows hidden in console; complete list saved in run log.]\n")
                    self.notified = True
                return
        self.console.write(line)

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self._line(line + "\n")
        return len(text)

    def flush(self):
        if self.pending:
            self._line(self.pending)
            self.pending = ""
        self.output.flush()
        self.console.flush()

    def isatty(self):
        return False


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="all",
                   choices=["composition", "native", "search", "validate",
                            "tune", "null", "figures", "selfcheck", "compare-mcal", "compare-literature", "editing-stats", "audit", "random-baseline", "publication-figures", "search-budget-summary", "all"],
                   help="what to run; defaults to `all`, so the script does "
                        "the complete reproduction with no arguments at all")
    p.add_argument("--chromosome-fasta", default=None, help="SGD chromosome-separated reference FASTA to identify artificial chromosome joins; defaults to SGD_chromosomes.fna in state directory")
    p.add_argument("--rowe-gblocks", default=None, help="Rowe original Oligos_gBlocks workbook path; default looked up in --state")
    p.add_argument("--rowe-plasmids", default=None, help="Rowe original Plasmids workbook path; default looked up in --state")
    p.add_argument("--genome", dest="_genome", default=None,
                   help="optional path to SGD_chromosomes.fna; by default the file is read from "
                        "the script-specific Additional Files directory")
    p.add_argument("--genome-mode", choices=["fasta", "legacy"], default="fasta")
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _STEM = os.path.splitext(os.path.basename(__file__))[0]
    # Keep inputs and existing caches in the original FINAL Additional Files directory,
    # regardless of the renamed script. Put ALL newly generated figures/benchmark
    # tables in the dedicated Multi_Compare Figures directory. Both paths remain overrideable.
    _ROOT = os.path.dirname(os.path.abspath(__file__))
    _DEFAULT_STATE = os.path.join(_ROOT, "Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready")
    _DEFAULT_FIGURES = os.path.join(_ROOT, "Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures Github_Ready")
    p.add_argument("--state", default=_DEFAULT_STATE,
                   help="directory for required files, cached intermediates and results")
    p.add_argument("--outdir", default=_DEFAULT_FIGURES,
                   help="directory for figures, benchmark CSVs, reports and run logs")
    p.add_argument("--publication-dir", default=os.path.join(_ROOT, "Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures Github_Ready"),
                   help="separate, ordered manuscript figures; original figure outputs remain unchanged")
    p.add_argument("--baseline-n", type=int, default=200000,
                   help="number of independent unselected random 30mers in baseline")
    p.add_argument("--baseline-seed", type=int, default=20261014)
    p.add_argument("--force", action="store_true",
                   help="recompute rather than reuse cached state")

    p.add_argument("--log-file", default=None,
                   help="full console-output TXT path (default: outdir/run_output_COMMAND.txt)")
    p.add_argument("--console-candidates", type=int, default=10,
                   help="candidate sequences to show in console; all are written to the log")
    p.add_argument("--checkpoint-csv", default=None,
                   help="Existing search_scale_checkpoints.csv for fast search-budget-summary (no search rerun)")
    p.add_argument("--editing-counts", default=None, help="Optional exact-edit count CSV for editing-stats; independent transformations required")
    p.add_argument("--mm-scores", dest="_mm_scores", default=None)
    p.add_argument("--pam-scores", dest="_pam_scores", default=None)
    p.add_argument("--native-csv", dest="_native_csv", nargs="+", default=None)

    p.add_argument("--strands", choices=["both"], default="both",
                   help="off-target screening basis; both strands are required "
                        "for uniform comparison of natural and designed sites")
    p.add_argument("--num-sequences", type=int, default=200_000_000)
    p.add_argument("--batch", type=int, default=2_000_000)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seed0", type=int, default=1)
    p.add_argument("--doench", type=float, default=DOENCH_MIN_DESIGN)
    p.add_argument("--cfd", type=float, default=CFD_MAX)
    p.add_argument("--top", type=int, default=0,
                   help="stage-1 hits to screen; 0 (default) screens all")
    p.add_argument("--top-n", type=int, default=3)
    p.add_argument("--target", default=INSTALLED_GUIDE)
    p.add_argument("--null-n", type=int, default=1000)
    p.add_argument("--null-seed", type=int, default=20260806)
    p.add_argument("--flank", type=int, default=1000)

    args = p.parse_args(argv)
    args.genome = args.mm_scores = args.pam_scores = None
    args.native_csv = []
    os.makedirs(args.state, exist_ok=True)
    # Only the user-facing report and publication PNGs persist. All intermediate
    # result tables are embedded in the report and removed with a scratch directory.
    import tempfile
    import shutil
    permanent_publication_dir = args.publication_dir
    permanent_report_dir = args.outdir
    os.makedirs(permanent_report_dir, exist_ok=True)
    os.makedirs(permanent_publication_dir, exist_ok=True)
    temp_work = tempfile.TemporaryDirectory(prefix='landing_pad_publication_')
    args.outdir = os.path.join(temp_work.name, 'analysis')
    args.publication_dir = os.path.join(temp_work.name, 'publication')
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.publication_dir, exist_ok=True)
    log_path = os.path.abspath(args.log_file or os.path.join(
        permanent_report_dir, "run_output_all.txt"))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8", buffering=1) as logfile:
        tee = ConsoleAndFile(sys.stdout, logfile, max_candidates=max(0, args.console_candidates))
        try:
            with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
                print(f"Run command: {args.command}")
                print(f"Full transcript: {log_path}")
                if args.command == "search-budget-summary":
                    if not args.checkpoint_csv:
                        raise SystemExit("Provide --checkpoint-csv /path/to/search_scale_checkpoints.csv")
                    summarise_search_budget_csv(args.checkpoint_csv, permanent_publication_dir)
                elif args.command == "editing-stats":
                    cmd_editing_stats(args)
                else:
                    resolve_inputs(args)
                    commands = {
                        "composition": cmd_composition, "native": cmd_native,
                        "search": cmd_search, "validate": cmd_validate,
                        "tune": cmd_tune, "null": cmd_null,
                        "figures": cmd_figures, "selfcheck": cmd_selfcheck,
                        "compare-mcal": cmd_compare_mcal, "compare-literature": cmd_compare_literature, "audit": cmd_audit, "random-baseline": cmd_random_baseline, "publication-figures": cmd_publication_figures, "all": cmd_all,
                    }
                    commands[args.command](args)
        finally:
            tee.flush()
    # ADDITIVE OUTPUT POLICY: preserve ALL prior figures; never delete or overwrite obsolete historical outputs.
    import glob
    for pic in glob.glob(os.path.join(args.publication_dir, '*.png')):
        shutil.copy2(pic, os.path.join(permanent_publication_dir, os.path.basename(pic)))
    # The original thesis-style plots are still generated, but archived as PNGs
    # under the same publication figures tree rather than scattered output files.
    supplementary_png = os.path.join(permanent_publication_dir, 'Supplementary_Original_PNGs')
    os.makedirs(supplementary_png, exist_ok=True)
    for pic in glob.glob(os.path.join(args.outdir, '*.png')):
        shutil.copy2(pic, os.path.join(supplementary_png, os.path.basename(pic)))
    temp_work.cleanup()
    print(f"Complete analysis and all supplementary tables: {log_path}")
    print(f"Publication PNG figures: {permanent_publication_dir}")
    return 0





# =============================================================================
# PAPER-ONLY RELEASE ENTRY POINT (does not modify any scoring/search functions)
# =============================================================================
def paper_cli(argv=None):
    """Produce only the computational figures appearing in the CEN3 methods paper.

    Figure 5 is an experimental schematic created externally, not a calculated plot.
    """
    from pathlib import Path
    import argparse
    import tempfile
    import shutil
    import pandas as pd
    parser = argparse.ArgumentParser(description="CEN3 manuscript computational figures")
    parser.add_argument('--state', default=None, help='Directory with SGD FASTA, Doench CFD tables and original cached searches')
    parser.add_argument('--output', default=None, help='Manuscript figures folder')
    parser.add_argument('--checkpoint-csv', default=None, help='Saved search_scale_checkpoints.csv; required for Figure 3')
    parser.add_argument('--reuse-cached', action='store_true', help='Use cached search results; otherwise missing cache triggers the original five-run search')
    parser.add_argument('--check-only', action='store_true', help='Validate files/dependencies without running computations')
    args0=parser.parse_args(argv)
    here=Path(__file__).resolve().parent
    state=Path(args0.state or here/'Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready').resolve()
    output=Path(args0.output or here/'Synthetic_Cut_Site_Generator_Multi_Compare Publication Figures Github_Ready').resolve()
    checkpoint=Path(args0.checkpoint_csv or state/'search_scale_checkpoints.csv').resolve()
    required=[state/'SGD_chromosomes.fna', state/'mismatch_score.pkl', state/'pam_scores.pkl']
    missing=[str(p) for p in required if not p.is_file()]
    print('INPUT DIRECTORY:',state)
    print('OUTPUT DIRECTORY:',output)
    if missing:
        parser.error('Missing required files: '+', '.join(missing))
    if not checkpoint.is_file():
        parser.error('Missing saved search-scale checkpoints: '+str(checkpoint)+'. Copy the original search_scale_checkpoints.csv here. This code will not invent or reconstruct the plotted search history.')
    # These columns are the original unaltered cumulative jointly-passing scores.
    df=pd.read_csv(checkpoint)
    keys={'cumulative_n','best_doench_joint','lowest_CFD_joint','replicate'}
    if not keys.issubset(df.columns):
        parser.error('Checkpoint CSV missing columns: '+', '.join(sorted(keys-set(df.columns))))
    if not (df.cumulative_n.iloc[-1]==1_000_000_000 and df.replicate.iloc[-1]==5):
        parser.error('Figure 3 requires complete 5 x 200 million original checkpoint results')
    if args0.check_only:
        print('CHECK OK: required sources and original Figure 3 checkpoints found.')
        return 0
    # Build original argparse-compatible namespace, without running legacy main().
    class A: pass
    a=A(); a.state=str(state);a.genome=str(required[0]);a.mm_scores=str(required[1]);a.pam_scores=str(required[2])
    a.force=False;a.native_csv=[];a.flank=1000;a.strands='both';a.cfd=0.20;a.doench=0.98
    a.top=0;a.seed0=1;a.runs=5;a.num_sequences=200_000_000;a.batch=2_000_000
    a.target=INSTALLED_GUIDE;a.top_n=3;a.null_n=1000;a.null_seed=20260806
    a._sequences_printed=False
    # Optional source-audit paths expected by legacy audit functions.
    # None means use documented files in the state directory or embedded source windows.
    a.rowe_gblocks=None; a.rowe_plasmids=None; a.chromosome_fasta=None
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cen3_manuscript_work_') as tmp:
        a.outdir=tmp;a.publication_dir=tmp
        # Use the exact same cached design, guide scoring, figure and literature comparison functions.
        _sgd_chromosomes(a.genome)
        cmd_selfcheck(a)
        cmd_composition(a)
        cmd_native(a)
        store=Path(a.state)/f'runs.sgd_{_reference_cache_tag(a)}.json'
        if not store.exists() and args0.reuse_cached:
            parser.error('Missing original search cache: '+str(store))
        cmd_search(a)  # reuses identical seeded cached searches; if missing, runs the original search
        # Match the original cmd_publication_figures Matplotlib settings BEFORE
        # drawing Figure 1. They must not be inherited from other plots.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcdefaults()
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
            'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
            'savefig.dpi':300,'pdf.fonttype':42,'axes.spines.top':False,
            'axes.spines.right':False})
        # Figure 1: exact original plot routine and parameters.
        _publication_pam_landscape(a,tmp)
        shutil.copy2(Path(tmp)/'Figure_01_CEN3_Native_PAM_Landscape.png',output/'Figure_1_Native_CEN3_PAM_Availability_and_Guide_Site_Filtering.png')
        shutil.copy2(Path(tmp)/'Figure_01_CEN3_Native_PAM_Landscape.pdf',output/'Figure_1_Native_CEN3_PAM_Availability_and_Guide_Site_Filtering.pdf')
        # Figure 2: thesis-matched computational plot; original drawing unchanged.
        figure_4_4_thesis(a)
        shutil.copy2(Path(tmp)/'Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.png',output/'Figure_2_Generation_and_Filtering_of_Cas9_Landing_Pad_Targets.png')
        shutil.copy2(Path(tmp)/'Figure_4.4_Computational_Generation_and_Filtering_of_Synthetic_Cas9_Landing-Pad_Targets.pdf',output/'Figure_2_Generation_and_Filtering_of_Cas9_Landing_Pad_Targets.pdf')
        # Figure 3: EXACT original two-axis chart, using original checkpoints without resampling.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator,LogFormatterMathtext
        # CRITICAL: figure_4_4_thesis() globally sets 29-pt fonts. The old
        # run_search_scale_added().combined_plots() used these 13-pt settings.
        # Restore them exactly before plotting Figure 3, or axes are clipped.
        plt.rcdefaults()
        plt.rcParams.update({'font.family':'sans-serif',
            'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
            'font.size':13,'axes.labelsize':14,'xtick.labelsize':12,
            'ytick.labelsize':12,'legend.fontsize':11,'savefig.dpi':300,'pdf.fonttype':42,
            'axes.spines.top':False,'axes.spines.right':False})
        x=df['cumulative_n'].to_numpy(float)
        on=df['best_doench_joint'].to_numpy(float)
        off=df['lowest_CFD_joint'].to_numpy(float)
        fig,left=plt.subplots(figsize=(10.2,6.2))
        fig.subplots_adjust(left=.15,right=.85,bottom=.18,top=.96)
        right=left.twinx();pink,green='#B85C79','#3F937F'
        h1,=left.plot(x,on,'-',color=pink,lw=2.6,label='Best on-target (Doench)')
        h2,=right.plot(x,off,'-',color=green,lw=2.6,label='Best off-target (CFD)')
        left.set_ylim(0.97,1.00);right.set_ylim(0.07,0.20)
        left.set_ylabel('Best on-target (Doench; higher better)')
        right.set_ylabel('Best off-target (CFD; lower better)')
        left.tick_params(axis='y',colors='black');right.tick_params(axis='y',colors='black')
        left.spines['left'].set_position(('outward',6));left.spines['bottom'].set_position(('outward',6))
        for ax in (left,right): ax.spines['top'].set_visible(False)
        left.spines['right'].set_visible(False);right.spines['left'].set_visible(False);right.spines['bottom'].set_visible(False)
        right.spines['right'].set_position(('outward',6));right.spines['right'].set_visible(True);left.grid(False);right.grid(False)
        left.set_xscale('log',base=10);left.set_xlim(1e4,1_000_000_000)
        left.xaxis.set_major_locator(LogLocator(base=10,numticks=7))
        left.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        left.set_xlabel('Number of candidates searched')
        left.legend([h1,h2],[h1.get_label(),h2.get_label()],loc='upper left',frameon=False)
        fig.savefig(output/'Figure_3_Effect_of_Search_Size_on_Predicted_Cas9_Landing_Pad_Guide_Quality.png',dpi=300,bbox_inches='tight')
        fig.savefig(output/'Figure_3_Effect_of_Search_Size_on_Predicted_Cas9_Landing_Pad_Guide_Quality.pdf',bbox_inches='tight')
        plt.close(fig)
        # Figure 4 source rows: run same complete literature calculation, which writes
        # unwanted legacy plots ONLY into the disposable temporary folder.
        rows=cmd_compare_literature(a)
        papers=list(dict.fromkeys(r['paper'] for r in rows))
        pastel_map={'This work':'#F4A261','Finnigan & Thorner 2016 mCAL':'#F6BD60',
            'Hou et al. 2018 Wicket':'#84A59D','Baek et al. 2021 SGM':'#F28482',
            'Bourgeois et al. 2018':'#CDB4DB','Rowe et al. 2020':'#B8C0E0',
            'Qi et al. 2021 PCR & Go':'#FFAFCC'}
        fallback=['#CDB4DB','#AEC6CF','#FFD6A5','#BDE0FE','#A8DADC','#F6BD60','#F5CAC3']
        # The original cmd_publication_figures() reset typography and axes
        # settings before drawing the published-guide comparison.
        plt.rcdefaults()
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
            'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
            'savefig.dpi':300,'pdf.fonttype':42,'axes.spines.top':False,
            'axes.spines.right':False})
        fig,ax=plt.subplots(figsize=(8.9,5.5))
        for i,paper in enumerate(papers):
            rr=[r for r in rows if r['paper']==paper];is_work=paper=='This work'
            colour=pastel_map.get(paper,fallback[i%len(fallback)])
            ax.scatter([r['max_CFD_both_strands'] for r in rr],[r['figure_Doench'] for r in rr],
                label=paper,s=140 if is_work else 78,marker='X' if is_work else 'o',
                edgecolors='black',linewidths=.9,facecolors=colour,color=colour,zorder=6 if is_work else 3)
        ax.axvline(a.cfd,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
        ax.axhline(a.doench,ls='--',lw=1.4,color='#7F7F7F',zorder=1)
        ax.set_xlim(0,1.02);ax.set_ylim(0,1.03)
        ax.set_xlabel('Maximum native-genome CFD (lower is better)',fontsize=13)
        ax.set_ylabel('Predicted Doench score\n(higher is better)',fontsize=13,labelpad=11)
        # ax.set_title('Computationally predicted properties of published targets',loc='left',fontsize=14)
        ax.tick_params(axis='both',labelsize=12,width=1.2,length=5)
        ax.spines['left'].set_position(('outward',4));ax.spines['bottom'].set_position(('outward',4))
        ax.spines['left'].set_linewidth(1.2);ax.spines['bottom'].set_linewidth(1.2)
        leg=ax.legend(loc='lower right',fontsize=8,frameon=True,ncol=2,borderpad=.6,handletextpad=.6,columnspacing=1.0)
        leg.get_frame().set_facecolor('white');leg.get_frame().set_edgecolor('#B0B0B0');leg.get_frame().set_linewidth(.8)
        fig.subplots_adjust(left=.24,right=.98,bottom=.17,top=.91)
        fig.savefig(output/'Figure_4_Predicted_Properties_of_Published_Landing_Pad_Designs.png',dpi=300,bbox_inches='tight')
        fig.savefig(output/'Figure_4_Predicted_Properties_of_Published_Landing_Pad_Designs.pdf',bbox_inches='tight')
        plt.close(fig)
        # Preserve machine-readable supporting information, not extra figures.
        shutil.copy2(Path(tmp)/'published_landing_pad_literature_comparison.csv', output/'Figure_4_Source_Data.csv')
        shutil.copy2(checkpoint,output/'Figure_3_Search_Size_Checkpoints.csv')
    print('Created Figures 1–4 and source-data CSVs. Figure 5 is the separately drawn experimental schematic.')
    return 0

if __name__ == "__main__":
    sys.exit(paper_cli())
