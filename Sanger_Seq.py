#!/usr/bin/env python3
"""
Sanger (.ab1/.seq) verification of CEN3 edits.

  35 = CEN3-WT (landing-pad control)   36 = CEN3-cdeII-del   38 = CEN3-cdeI,II-del
  a / b = two independent colonies; CENAmplifyFw / CENAmplifyRv = forward / reverse read

Usage:   python3 Sanger_Seq.py [folder_with_ab1_files] [--genome SGD_chromosomes.fna]
         Paths default to folders beside this script, so a cloned repository works unchanged.
Needs:   pip install biopython numpy matplotlib
Output:  printed report (paste it back) + ./sanger_analysis_output/ (report.txt, consensus FASTA,
         per-read QC CSV, chromatogram PNGs for the supplement)
"""
import csv, io, os, re, sys, statistics
from collections import Counter
from pathlib import Path

try:
    import numpy as np
    from Bio import Align, SeqIO
except ImportError:
    sys.exit("Missing packages. Run:  pip install biopython numpy matplotlib")

# ----------------------------------------------------------------------------- CONFIG
# All paths resolve relative to this file, so a cloned repository runs with no
# configuration whatever the Additional Files folder is called. Both the read
# folder and the genome can still be overridden on the command line.
HERE = Path(__file__).resolve().parent


def _first_existing(*candidates):
    for c in candidates:
        if c is not None and Path(c).exists():
            return Path(c)
    return None


def _ab1_folder():
    """Locate the folder holding the .ab1/.seq reads.

    Tries the documented folder names, then any sibling folder whose name looks
    like a Sanger Additional Files directory, then falls back to the repository
    root beside this script: main() searches recursively, so reads are found
    wherever they sit under it.
    """
    named = _first_existing(
        HERE / "Sanger_Seq Additional Files Github Ready",
        HERE / "Sanger_Seq Additional Files Github_Ready",
        HERE / "Sanger_Seq Additional Files",
    )
    if named is not None:
        return named
    for d in sorted(HERE.glob("*Sanger*Additional*")):
        if d.is_dir():
            return d
    for d in sorted(HERE.glob("*")):
        if d.is_dir() and any(d.rglob("*.ab1")):
            return d
    return HERE


def _genome_file():
    """The SGD chromosome FASTA, wherever it already lives in the repository.

    It is normally the single copy in the main script's Additional Files folder,
    so it does not need duplicating here. Section 8's genome check is optional
    and is skipped cleanly if the file cannot be found.
    """
    found = _first_existing(
        HERE / "Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready" / "SGD_chromosomes.fna",
        HERE / "Synthetic_Cut_Site_Generator_FINAL Additional Files" / "SGD_chromosomes.fna",
    )
    if found is not None:
        return str(found)
    hits = sorted(HERE.glob("*/SGD_chromosomes.fna")) or sorted(HERE.rglob("SGD_chromosomes.fna"))
    return str(hits[0]) if hits else str(HERE / "SGD_chromosomes.fna")


DEFAULT_DIR = str(_ab1_folder())
DEFAULT_GENOME = _genome_file()
OUT_DIR = HERE / "sanger_analysis_output"

SAMPLES = {"35": "CEN3-WT (landing-pad control)", "36": "CEN3-cdeIIdel", "38": "CEN3-cdeI,IIdel"}
COLONIES = ["a", "b"]
EXPECTED_PCR_BP = {"35": 428, "36": 304, "38": 294}            # from the paper's gel

PRIMER_FW = "AGTCTGTGCTCCTTCCTTCG"                              # CEN3_Amplify_Fw
PRIMER_RV = "AAGGAGGGTATTCTGGGCCT"                              # CEN3_Amplify_Rv
PROTOSPACER = "GTAGCAAAAGAGCTGCACCG"                            # landing-pad protospacer (CGG PAM)
CDEI_MOTIF = "GTCACATG"                                         # CDEI Cbf1 site (RTCACRTG)
DONORS = {                                                      # Supplementary Table S4 (Fw oligo; Rv is its reverse complement)
    "36": ("GGTATGGTGCACTCTCAGTACAATCTCGACCGCGGGTCACATGATTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACAATCATGTGACCCGCGGTCGAGATTGTACTGAGAGTGCACCATACC"),
    "38": ("GAAAAGCTGTGGTATGGTGCACTCTCAGTACAATCTCGACCGCGGTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACACCGCGGTCGAGATTGTACTGAGAGTGCACCATACCACAGCTTTTC"),
}
MIN_Q = 20            # base quality threshold for "good" bases
MIXED_RATIO = 0.25    # secondary / primary peak height that counts as a mixed (heterogeneous) peak
JUNCTION_HALF_WIDTH = 25   # bp either side of the edit junction examined for quality / mixed peaks

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
rc = lambda s: s.translate(COMP)[::-1]

# ----------------------------------------------------------------------------- output helper
_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); _buf.write(s + "\n")
def H(title):
    P("\n" + "=" * 100); P(title); P("=" * 100)

# ----------------------------------------------------------------------------- alignment helpers
def make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1, mode="global", end_gaps=True):
    a = Align.PairwiseAligner()
    a.mode = mode
    a.match_score, a.mismatch_score = match, mismatch
    a.open_internal_gap_score, a.extend_internal_gap_score = gap_open, gap_ext
    if mode == "global" and end_gaps:
        a.end_gap_score = 0                     # semi-global: overhanging ends are free
    a.wildcard = "N"
    return a

def build_columns(aln, la, lb):
    cols, ia, ib = [], 0, 0
    A, B = aln.aligned
    for (as_, ae), (bs, be) in zip(A, B):
        while ia < as_: cols.append((ia, None)); ia += 1
        while ib < bs: cols.append((None, ib)); ib += 1
        for k in range(ae - as_): cols.append((as_ + k, bs + k))
        ia, ib = ae, be
    while ia < la: cols.append((ia, None)); ia += 1
    while ib < lb: cols.append((None, ib)); ib += 1
    return cols

def diff(ref, qry, gap_open=-5, gap_ext=-0.1):
    """Semi-global alignment of qry vs ref. Returns mismatches, deletions (in qry vs ref), insertions, identity."""
    al = make_aligner(match=1, mismatch=-2, gap_open=gap_open, gap_ext=gap_ext)
    aln = al.align(ref, qry)[0]
    A, B = aln.aligned
    mism, dels, ins, aligned_cols, same = [], [], [], 0, 0
    for (as_, ae), (bs, be) in zip(A, B):
        for k in range(ae - as_):
            aligned_cols += 1
            if ref[as_ + k] == qry[bs + k]: same += 1
            else: mism.append((as_ + k, qry[bs + k], ref[as_ + k]))     # (ref idx, qry base, ref base)
    for i in range(len(A) - 1):
        rg = A[i + 1][0] - A[i][1]; qg = B[i + 1][0] - B[i][1]
        if rg > 0: dels.append((int(A[i][1]), int(A[i + 1][0]), ref[A[i][1]:A[i + 1][0]], int(B[i][1])))
        if qg > 0: ins.append((int(B[i][1]), int(B[i + 1][0]), qry[B[i][1]:B[i + 1][0]]))
    return dict(mism=mism, dels=dels, ins=ins, cols=aligned_cols, identity=(same / aligned_cols if aligned_cols else 0),
                ref_span=(int(A[0][0]), int(A[-1][1])) if len(A) else (0, 0),
                qry_span=(int(B[0][0]), int(B[-1][1])) if len(B) else (0, 0))

# ----------------------------------------------------------------------------- read loading / QC
def mott_trim(qual, cutoff=0.05):
    best = cur = 0.0; bs = be = cs = 0
    for i, q in enumerate(qual):
        cur += cutoff - 10 ** (-q / 10)
        if cur <= 0: cur, cs = 0.0, i + 1
        elif cur > best: best, bs, be = cur, cs, i + 1
    return bs, be

class Read:
    pass

def load_read(path):
    r = Read()
    r.path = Path(path)
    m = re.match(r"^(\d+)([a-z])_CENAmplify(Fw|Rv)_([A-H]\d\d)\.ab1$", r.path.name)
    r.sample, r.colony, r.dir, r.well = m.groups() if m else (None, None, None, None)
    rec = SeqIO.read(str(path), "abi")
    r.seq_orig = str(rec.seq).upper()
    r.qual_orig = list(rec.letter_annotations["phred_quality"])
    raw = rec.annotations.get("abif_raw", {})
    r.has_trace = all(k in raw for k in ("PLOC2", "FWO_1", "DATA9", "DATA10", "DATA11", "DATA12"))
    n = len(r.seq_orig)
    r.ratio_orig = np.full(n, np.nan)
    if r.has_trace:
        fwo = raw["FWO_1"]; fwo = fwo.decode() if isinstance(fwo, bytes) else str(fwo)
        r.fwo = fwo
        r.chan = {fwo[k]: np.asarray(raw[f"DATA{9 + k}"], dtype=float) for k in range(4)}
        r.ploc = np.asarray(raw["PLOC2"], dtype=int)
        if len(r.ploc) < n: r.has_trace = False
        else:
            for i in range(n):
                b = r.seq_orig[i]
                if b not in r.chan: continue
                lo, hi = max(0, r.ploc[i] - 2), r.ploc[i] + 3
                h = {k: v[lo:hi].max() for k, v in r.chan.items()}
                top = h[b]
                if top > 0: r.ratio_orig[i] = max(v for k, v in h.items() if k != b) / top
    # orient everything to the amplicon + strand (reverse reads are reverse-complemented)
    if r.dir == "Rv":
        r.seq, r.qual, r.ratio = rc(r.seq_orig), r.qual_orig[::-1], r.ratio_orig[::-1]
    else:
        r.seq, r.qual, r.ratio = r.seq_orig, r.qual_orig, r.ratio_orig
    r.ts, r.te = mott_trim(r.qual)
    r.seqfile = r.path.with_suffix(".seq")
    return r

def orient_to_orig(r, i):
    return i if r.dir != "Rv" else len(r.seq_orig) - 1 - i

def seqfile_check(r):
    if not r.seqfile.exists(): return "MISSING .seq"
    txt = "".join(l.strip() for l in r.seqfile.read_text(errors="ignore").splitlines() if not l.startswith(">"))
    txt = re.sub(r"[^ACGTNacgtn]", "", txt).upper()
    if txt == r.seq_orig: return "identical to ab1"
    if txt and txt in r.seq_orig: return "substring of ab1 (trimmed)"
    if txt and r.seq_orig in txt: return "ab1 is substring of .seq"
    d = diff(r.seq_orig, txt) if txt else None
    return f"differs (identity {d['identity']:.3f} over {d['cols']} bp)" if d else "empty .seq"

def read_stats(r):
    q = r.qual[r.ts:r.te]
    s = dict(sample=r.sample, colony=r.colony, dir=r.dir, well=r.well, file=r.path.name, raw_len=len(r.seq),
             trim_start=r.ts + 1, trim_end=r.te, trim_len=r.te - r.ts,
             mean_q=round(statistics.mean(q), 1) if q else 0,
             pct_q20=round(100 * sum(x >= 20 for x in q) / len(q), 1) if q else 0,
             pct_q30=round(100 * sum(x >= 30 for x in q) / len(q), 1) if q else 0,
             n_calls=r.seq[r.ts:r.te].count("N"),
             mixed_peaks=int(np.nansum(r.ratio[r.ts:r.te] >= MIXED_RATIO)) if r.has_trace else "NA",
             seq_file=seqfile_check(r))
    return s

# ----------------------------------------------------------------------------- consensus
def merge_pair(fw, rv):
    """Merge the trimmed forward read and trimmed (reverse-complemented) reverse read into a colony consensus."""
    A, QA = fw.seq[fw.ts:fw.te], fw.qual[fw.ts:fw.te]
    B, QB = rv.seq[rv.ts:rv.te], rv.qual[rv.ts:rv.te]
    if not A or not B:        # one read failed quality trimming entirely: use the other alone
        only, Q, src_fw = (A, QA, True) if A else (B, QB, False)
        n = len(only)
        return dict(seq=only, srcA=list(range(fw.ts, fw.ts + n)) if src_fw else [None] * n,
                    srcB=[None] * n if src_fw else list(range(rv.ts, rv.ts + n)), conflicts=[], overlap=0, agree=0,
                    internal_gaps=0, nA=len(A), nB=len(B), double_frac=0.0)
    aln = make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1).align(A, B)[0]
    cols = build_columns(aln, len(A), len(B))
    seq, srcA, srcB, conflicts, both, agree = [], [], [], [], 0, 0
    for (i, j) in cols:
        if i is not None and j is not None:
            both += 1
            if A[i] == B[j]: base = A[i]; agree += 1
            else:
                conflicts.append(dict(cons_idx=len(seq), fw=(A[i], QA[i]), rv=(B[j], QB[j])))
                base = (A[i] if QA[i] > QB[j] else B[j]) if abs(QA[i] - QB[j]) >= 10 else "N"
        elif i is not None: base = A[i]
        else: base = B[j]
        seq.append(base)
        srcA.append(None if i is None else i + fw.ts)       # index in oriented full read
        srcB.append(None if j is None else j + rv.ts)
    idx_both = [k for k, (i, j) in enumerate(cols) if i is not None and j is not None]
    internal_gaps = 0
    if idx_both:
        internal_gaps = sum(1 for k in range(idx_both[0], idx_both[-1] + 1) if cols[k][0] is None or cols[k][1] is None)
    return dict(seq="".join(seq), srcA=srcA, srcB=srcB, conflicts=conflicts, overlap=both, agree=agree,
                internal_gaps=internal_gaps, nA=len(A), nB=len(B), double_frac=(both / len(seq) if seq else 0))

def window_stats(read, src, center, half=JUNCTION_HALF_WIDTH):
    idxs = [src[k] for k in range(max(0, center - half), min(len(src), center + half + 1)) if src[k] is not None]
    if not idxs: return dict(n=0, minq=None, mixed=None)
    mixed = int(sum(read.ratio[i] >= MIXED_RATIO for i in idxs if not np.isnan(read.ratio[i]))) if read.has_trace else None
    return dict(n=len(idxs), minq=min(read.qual[i] for i in idxs), mixed=mixed)

# ----------------------------------------------------------------------------- genome check (optional)
def read_fasta_records(path):
    recs, name, buf = {}, None, []
    for line in open(path):
        if line.startswith(">"):
            if name: recs[name] = "".join(buf).upper()
            name, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if name: recs[name] = "".join(buf).upper()
    return recs

def genome_blocks(cons, genome):
    """Seed with exact 20-mers, then local-align to the best window. Returns (chrom, strand, blocks) or None."""
    hits = Counter()
    for strand, q in (("+", cons), ("-", rc(cons))):
        for off in range(0, max(1, len(q) - 20), 4):
            k = q[off:off + 20]
            if "N" in k: continue
            for chrom, s in genome.items():
                p = s.find(k)
                while p != -1 and hits[(chrom, strand, p - off)] < 50:
                    hits[(chrom, strand, p - off)] += 1
                    p = s.find(k, p + 1)
    if not hits: return None
    (chrom, strand, diag), _ = max(hits.items(), key=lambda kv: kv[1])
    q = cons if strand == "+" else rc(cons)
    lo = max(0, diag - 300); hi = min(len(genome[chrom]), diag + len(q) + 300)
    window = genome[chrom][lo:hi]
    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.2, mode="local")
    aln = al.align(window, q)[0]
    blocks = []
    for (gs, ge), (qs, qe) in zip(*aln.aligned):
        mm = sum(window[gs + k] != q[qs + k] for k in range(ge - gs))
        blocks.append((int(qs) + 1, int(qe), int(gs) + lo + 1, int(ge) + lo, int(ge - gs), mm))
    return chrom, strand, blocks

# ----------------------------------------------------------------------------- plotting
def plot_sample_traces(sample, entries, outpath):
    """entries: list of (label, read, center_oriented_idx). Saves one stacked PNG per sample (supplement figure)."""
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    colors = {"A": "#2ca02c", "C": "#1f77b4", "G": "#222222", "T": "#d62728"}
    entries = [e for e in entries if e[1].has_trace and e[2] is not None]
    if not entries: return False
    fig, axes = plt.subplots(len(entries), 1, figsize=(11, 2.3 * len(entries)))
    axes = np.atleast_1d(axes)
    for ax, (label, r, c) in zip(axes, entries):
        co = orient_to_orig(r, c)
        lo, hi = max(0, co - 30), min(len(r.seq_orig) - 1, co + 30)
        x0, x1 = r.ploc[lo] - 6, r.ploc[hi] + 6
        xs = np.arange(x0, x1)
        for b, v in r.chan.items():
            ax.plot(xs, v[x0:x1], color=colors.get(b, "grey"), lw=0.9)
        top = max(r.chan[b][x0:x1].max() for b in r.chan)
        for i in range(lo, hi + 1):
            ax.text(r.ploc[i], top * 1.04, r.seq_orig[i], ha="center", va="bottom", fontsize=6.5,
                    color=colors.get(r.seq_orig[i], "grey"), fontweight="bold" if i == co else "normal")
        ax.axvline(r.ploc[co], color="grey", ls=":", lw=0.8)
        ax.set_title(f"{label}  ({'reverse read, shown 5'+chr(39)+'->3'+chr(39)+' in read direction' if r.dir=='Rv' else 'forward read'})", fontsize=8, loc="left")
        ax.set_yticks([]); ax.set_xticks([]); ax.set_ylim(0, top * 1.25)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    fig.suptitle(f"{SAMPLES[sample]}: chromatograms around the edit junction (dotted line)", fontsize=10)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)
    return True

# ----------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    genome_path = DEFAULT_GENOME
    if "--genome" in sys.argv:
        genome_path = sys.argv[sys.argv.index("--genome") + 1]
        args = [a for a in args if a != genome_path]
    root = Path(args[0]) if args else Path(DEFAULT_DIR)
    if not root.exists(): sys.exit(f"Folder not found: {root}")
    files = sorted(root.rglob("*.ab1"))
    if not files and root.parent.exists(): files = sorted(root.parent.rglob("*.ab1"))
    OUT_DIR.mkdir(exist_ok=True); (OUT_DIR / "chromatograms").mkdir(exist_ok=True)

    H("0. RUN INFO")
    import Bio
    P(f"folder: {root}\nab1 files found: {len(files)}   python {sys.version.split()[0]}   biopython {Bio.__version__}")

    # ---- inventory
    H("1. FILE INVENTORY (expect 3 samples x 2 colonies x 2 directions = 12 ab1 + 12 seq)")
    reads = {}
    for f in files:
        try: r = load_read(f)
        except Exception as e: P(f"  !! could not read {f.name}: {e}"); continue
        if r.sample is None: P(f"  !! unrecognised filename pattern: {f.name}"); continue
        reads[(r.sample, r.colony, r.dir)] = r
    missing = [(s, c, d) for s in SAMPLES for c in COLONIES for d in ("Fw", "Rv") if (s, c, d) not in reads]
    P(f"loaded {len(reads)} reads;  missing: {missing if missing else 'none'}")

    # ---- per-read QC
    H("2. PER-READ QUALITY (Mott trimming, error cutoff 0.05; mixed peak = 2nd peak >= %.0f%% of called peak)" % (MIXED_RATIO * 100))
    rows = [read_stats(r) for r in reads.values()]
    rows.sort(key=lambda x: (x["sample"], x["colony"], x["dir"]))
    P(f"{'file':38s}{'raw':>5s}{'trim':>11s}{'len':>5s}{'meanQ':>7s}{'%Q20':>6s}{'%Q30':>6s}{'N':>3s}{'mixed':>6s}  .seq")
    for s in rows:
        P(f"{s['file']:38s}{s['raw_len']:>5}{str(s['trim_start'])+'-'+str(s['trim_end']):>11s}{s['trim_len']:>5}{s['mean_q']:>7}"
          f"{s['pct_q20']:>6}{s['pct_q30']:>6}{s['n_calls']:>3}{str(s['mixed_peaks']):>6}  {s['seq_file']}")
    with open(OUT_DIR / "per_read_QC.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # ---- colony consensus
    H("3. COLONY CONSENSUS (forward read + reverse-complemented reverse read, merged)")
    cons = {}
    for s in SAMPLES:
        for c in COLONIES:
            fw, rv = reads.get((s, c, "Fw")), reads.get((s, c, "Rv"))
            if not (fw and rv): P(f"{s}{c}: cannot merge (missing read)"); continue
            m = merge_pair(fw, rv); m["fw"], m["rv"] = fw, rv
            cons[(s, c)] = m
            ident = 100 * m["agree"] / m["overlap"] if m["overlap"] else 0
            P(f"{s}{c} ({SAMPLES[s]}): consensus {len(m['seq'])} bp | fw {m['nA']} bp + rv {m['nB']} bp trimmed | "
              f"overlap {m['overlap']} bp ({100*m['double_frac']:.0f}% double-covered) | identity in overlap {ident:.2f}% | "
              f"conflicts {len(m['conflicts'])} | indels in overlap {m['internal_gaps']}")
            for cf in m["conflicts"][:8]:
                P(f"     conflict at consensus pos {cf['cons_idx']+1}: fw {cf['fw'][0]} (Q{cf['fw'][1]}) vs rv {cf['rv'][0]} (Q{cf['rv'][1]})")
            if m["overlap"] < 50 or ident < 95:
                P("     !! poor overlap between forward and reverse reads: check orientation / file naming")

    # ---- sequence landmarks
    H("4. LANDMARKS IN EACH CONSENSUS (+/- strand counts)")
    P(f"{'colony':8s}{'len':>5s}  {'protospacer(+/-)':>17s}  {'CDEI motif(+/-)':>16s}  primer-Fw  primer-Rv(rc)  expected-by-paper PCR (bp)")
    for (s, c), m in cons.items():
        q = m["seq"]
        P(f"{s+c:8s}{len(q):>5}  {q.count(PROTOSPACER):>8}/{q.count(rc(PROTOSPACER)):<8}  {q.count(CDEI_MOTIF):>7}/{q.count(rc(CDEI_MOTIF)):<8}"
          f"  {str(PRIMER_FW in q):9s}  {str(rc(PRIMER_RV) in q):12s}  {EXPECTED_PCR_BP[s]}")
    P("interpretation: protospacer present in 35 (landing pads intact), absent in 36/38 (target sites destroyed, no re-cutting);")
    P("CDEI motif present in 35 and 36 (CDEI retained), absent in 38 (CDEI deleted). Reads start after the primers, so primer sites are usually not in the consensus.")

    # ---- agreement between colonies and with WT
    H("5. COLONY a vs b, AND EDITED vs WT-LANDING-PAD (size of deletion, mismatches)")
    wt = cons.get(("35", "a"))
    junction = {}
    for s in SAMPLES:
        a, b = cons.get((s, "a")), cons.get((s, "b"))
        if a and b:
            d = diff(a["seq"], b["seq"])
            P(f"{s}a vs {s}b: {d['cols']} aligned bp, identity {100*d['identity']:.2f}%, mismatches {len(d['mism'])}, "
              f"indels {len(d['dels'])+len(d['ins'])}  (lengths {len(a['seq'])} vs {len(b['seq'])})")
            for mm in d["mism"][:6]: P(f"     mismatch at {s}a pos {mm[0]+1}: {s}a={mm[2]} {s}b={mm[1]}")
    if wt:
        for s in ("36", "38"):
            for c in COLONIES:
                m = cons.get((s, c))
                if not m: continue
                d = diff(wt["seq"], m["seq"])
                bigdel = [x for x in d["dels"] if x[1] - x[0] >= 20]
                exp = EXPECTED_PCR_BP["35"] - EXPECTED_PCR_BP[s]
                P(f"\n{s}{c} vs 35a: identity over aligned bp {100*d['identity']:.2f}% ({d['cols']} bp), mismatches {len(d['mism'])}, "
                  f"deletions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['dels']]}, insertions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['ins']]}")
                P(f"   length difference 35a - {s}{c} = {len(wt['seq'])-len(m['seq'])} bp  (paper gel implies {exp} bp)")
                for x in bigdel:
                    P(f"   deleted WT sequence (35a pos {x[0]+1}-{x[1]}, {x[1]-x[0]} bp): {x[2]}")
                    junction[(s, c)] = x[3]          # junction index in the edited consensus
                for mm in d["mism"][:10]: P(f"   mismatch at 35a pos {mm[0]+1}: edited={mm[1]} WT={mm[2]}")
                if not bigdel: P("   !! no deletion >= 20 bp found relative to WT")

    # ---- donor check
    H("6. DONOR (repair template, Table S4) vs CONSENSUS: is the intended edit present exactly?")
    for s, (fwo, rvo) in DONORS.items():
        P(f"{s} donor: Fw oligo {len(fwo)} nt; Rv oligo is reverse complement of Fw: {rc(rvo) == fwo}")
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: continue
            q = m["seq"]
            if fwo in q: P(f"   {s}{c}: donor found EXACTLY (forward) at consensus pos {q.index(fwo)+1}-{q.index(fwo)+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            elif rc(fwo) in q: P(f"   {s}{c}: donor found EXACTLY (reverse-complement) at consensus pos {q.index(rc(fwo))+1}-{q.index(rc(fwo))+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            else:
                best = None
                for strand, d in (("+", fwo), ("-", rc(fwo))):
                    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.5, mode="local")
                    aln = al.align(q, d)[0]
                    if best is None or aln.score > best[0].score: best = (aln, strand, d)
                aln, strand, d = best
                cov = sum(int(e - s_) for s_, e in aln.aligned[1])
                P(f"   {s}{c}: donor NOT exact. best local alignment ({strand}) covers {cov}/{len(fwo)} nt; score {aln.score}")
                dd = diff(q, d)
                for mm in dd["mism"][:10]: P(f"        mismatch donor pos {mm[0]+1}: donor={mm[1]} consensus={mm[2]}")
                P("        (if the donor extends beyond the read coverage the missing ends are not errors; inspect the chromatogram)")

    # ---- junction quality
    H(f"7. QUALITY AND MIXED PEAKS +/-{JUNCTION_HALF_WIDTH} bp AROUND THE EDIT JUNCTION (WT: around CDEI motif)")
    P(f"{'colony':8s}{'read':5s}{'bases':>6s}{'minQ':>6s}{'mixed peaks':>12s}")
    plot_entries = {s: [] for s in SAMPLES}
    for (s, c), m in cons.items():
        if s == "35":
            k = m["seq"].find(CDEI_MOTIF); center = k if k >= 0 else len(m["seq"]) // 2
        else:
            center = junction.get((s, c))
        if center is None: P(f"{s}{c}: junction not located"); continue
        for tag, rd, src in (("Fw", m["fw"], m["srcA"]), ("Rv", m["rv"], m["srcB"])):
            ws = window_stats(rd, src, center)
            P(f"{s+c:8s}{tag:5s}{ws['n']:>6}{str(ws['minq']):>6}{str(ws['mixed']):>12}")
            ci = next((src[k] for k in sorted(range(len(src)), key=lambda t: abs(t - center)) if src[k] is not None), None)
            plot_entries[s].append((f"{s}{c} {tag}  {rd.path.name}", rd, ci))
    for s in SAMPLES:
        if plot_entries[s] and plot_sample_traces(s, plot_entries[s], OUT_DIR / "chromatograms" / f"sample{s}_junction_chromatograms.png"):
            P(f"saved chromatogram figure: {OUT_DIR/'chromatograms'/('sample'+s+'_junction_chromatograms.png')}")

    # ---- genome
    H("8. CONSENSUS vs S288C REFERENCE (optional: shows the native CEN3 flanks are intact and where the landing-pad inserts sit)")
    if Path(genome_path).exists():
        genome = read_fasta_records(genome_path)
        P(f"reference: {genome_path} ({len(genome)} records)")
        for (s, c), m in cons.items():
            res = genome_blocks(m["seq"], genome)
            if not res: P(f"{s}{c}: no seed match in reference"); continue
            chrom, strand, blocks = res
            P(f"{s}{c}: maps to '{chrom[:60]}' ({'same' if strand=='+' else 'reverse'} strand as consensus)")
            P("     consensus bp      reference bp        len  mismatches")
            for b in blocks: P(f"     {b[0]:>5}-{b[1]:<8}   {b[2]:>7}-{b[3]:<9} {b[4]:>5}  {b[5]}")
    else:
        P(f"reference not found at {genome_path}; skip (use --genome path/to/S288C.fasta)")

    # ---- outputs
    with open(OUT_DIR / "consensus_sequences.fasta", "w") as fh:
        for (s, c), m in cons.items():
            fh.write(f">{s}{c}_{SAMPLES[s].replace(' ', '_')}_consensus_{len(m['seq'])}bp\n{m['seq']}\n")
    H("9. CONSENSUS SEQUENCES (+ strand of the diagnostic amplicon)")
    for (s, c), m in cons.items(): P(f">{s}{c} {SAMPLES[s]} ({len(m['seq'])} bp)\n{m['seq']}")

    H("10. PASS / CHECK SUMMARY")
    allpass = True
    for s in SAMPLES:
        notes, ok = [], True
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: ok = False; notes.append(f"{c}: missing"); continue
            if m["overlap"] < 50 or m["agree"] / max(1, m["overlap"]) < 0.99: ok = False; notes.append(f"{c}: fw/rv disagree")
            if s in DONORS:
                fwo = DONORS[s][0]
                if not (fwo in m["seq"] or rc(fwo) in m["seq"]): ok = False; notes.append(f"{c}: donor not exact")
                if m["seq"].count(PROTOSPACER) or m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: protospacer still present")
            else:
                if not m["seq"].count(PROTOSPACER) + m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: landing-pad protospacer absent")
        P(f"{s} {SAMPLES[s]}: {'PASS' if ok else 'CHECK'}  {'; '.join(notes)}")
        allpass &= ok
    P("overall:", "all samples pass the automated checks (still eyeball the chromatogram PNGs)" if allpass else "at least one sample needs attention, see sections above")

    (OUT_DIR / "report.txt").write_text(_buf.getvalue())
    print(f"\nSaved to {OUT_DIR}: report.txt, consensus_sequences.fasta, per_read_QC.csv, chromatograms/*.png")
    print("Paste the printed report (or report.txt) back to finalise the Methods/Results text.")

if __name__ == "__main__":
    main()

def _ab1_folder():
    """Locate the folder holding the .ab1/.seq reads.

    Tries the documented folder names, then any sibling folder whose name looks
    like a Sanger Additional Files directory, then falls back to the repository
    root beside this script: main() searches recursively, so reads are found
    wherever they sit under it.
    """
    named = _first_existing(
        HERE / "Sanger_Seq Additional Files Github Ready",
        HERE / "Sanger_Seq Additional Files Github_Ready",
        HERE / "Sanger_Seq Additional Files",
    )
    if named is not None:
        return named
    for d in sorted(HERE.glob("*Sanger*Additional*")):
        if d.is_dir():
            return d
    for d in sorted(HERE.glob("*")):
        if d.is_dir() and any(d.rglob("*.ab1")):
            return d
    return HERE


def _genome_file():
    """The SGD chromosome FASTA, wherever it already lives in the repository.

    It is normally the single copy in the main script's Additional Files folder,
    so it does not need duplicating here. Section 8's genome check is optional
    and is skipped cleanly if the file cannot be found.
    """
    found = _first_existing(
        HERE / "Synthetic_Cut_Site_Generator_FINAL Additional Files Github_Ready" / "SGD_chromosomes.fna",
        HERE / "Synthetic_Cut_Site_Generator_FINAL Additional Files" / "SGD_chromosomes.fna",
    )
    if found is not None:
        return str(found)
    hits = sorted(HERE.glob("*/SGD_chromosomes.fna")) or sorted(HERE.rglob("SGD_chromosomes.fna"))
    return str(hits[0]) if hits else str(HERE / "SGD_chromosomes.fna")


DEFAULT_DIR = str(_ab1_folder())
DEFAULT_GENOME = _genome_file()
OUT_DIR = HERE / "sanger_analysis_output"

SAMPLES = {"35": "CEN3-WT (landing-pad control)", "36": "CEN3-cdeIIdel", "38": "CEN3-cdeI,IIdel"}
COLONIES = ["a", "b"]
EXPECTED_PCR_BP = {"35": 428, "36": 304, "38": 294}            # from the paper's gel

PRIMER_FW = "AGTCTGTGCTCCTTCCTTCG"                              # CEN3_Amplify_Fw
PRIMER_RV = "AAGGAGGGTATTCTGGGCCT"                              # CEN3_Amplify_Rv
PROTOSPACER = "GTAGCAAAAGAGCTGCACCG"                            # landing-pad protospacer (CGG PAM)
CDEI_MOTIF = "GTCACATG"                                         # CDEI Cbf1 site (RTCACRTG)
DONORS = {                                                      # Supplementary Table S4 (Fw oligo; Rv is its reverse complement)
    "36": ("GGTATGGTGCACTCTCAGTACAATCTCGACCGCGGGTCACATGATTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACAATCATGTGACCCGCGGTCGAGATTGTACTGAGAGTGCACCATACC"),
    "38": ("GAAAAGCTGTGGTATGGTGCACTCTCAGTACAATCTCGACCGCGGTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACACCGCGGTCGAGATTGTACTGAGAGTGCACCATACCACAGCTTTTC"),
}
MIN_Q = 20            # base quality threshold for "good" bases
MIXED_RATIO = 0.25    # secondary / primary peak height that counts as a mixed (heterogeneous) peak
JUNCTION_HALF_WIDTH = 25   # bp either side of the edit junction examined for quality / mixed peaks

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
rc = lambda s: s.translate(COMP)[::-1]

# ----------------------------------------------------------------------------- output helper
_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); _buf.write(s + "\n")
def H(title):
    P("\n" + "=" * 100); P(title); P("=" * 100)

# ----------------------------------------------------------------------------- alignment helpers
def make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1, mode="global", end_gaps=True):
    a = Align.PairwiseAligner()
    a.mode = mode
    a.match_score, a.mismatch_score = match, mismatch
    a.open_internal_gap_score, a.extend_internal_gap_score = gap_open, gap_ext
    if mode == "global" and end_gaps:
        a.end_gap_score = 0                     # semi-global: overhanging ends are free
    a.wildcard = "N"
    return a

def build_columns(aln, la, lb):
    cols, ia, ib = [], 0, 0
    A, B = aln.aligned
    for (as_, ae), (bs, be) in zip(A, B):
        while ia < as_: cols.append((ia, None)); ia += 1
        while ib < bs: cols.append((None, ib)); ib += 1
        for k in range(ae - as_): cols.append((as_ + k, bs + k))
        ia, ib = ae, be
    while ia < la: cols.append((ia, None)); ia += 1
    while ib < lb: cols.append((None, ib)); ib += 1
    return cols

def diff(ref, qry, gap_open=-5, gap_ext=-0.1):
    """Semi-global alignment of qry vs ref. Returns mismatches, deletions (in qry vs ref), insertions, identity."""
    al = make_aligner(match=1, mismatch=-2, gap_open=gap_open, gap_ext=gap_ext)
    aln = al.align(ref, qry)[0]
    A, B = aln.aligned
    mism, dels, ins, aligned_cols, same = [], [], [], 0, 0
    for (as_, ae), (bs, be) in zip(A, B):
        for k in range(ae - as_):
            aligned_cols += 1
            if ref[as_ + k] == qry[bs + k]: same += 1
            else: mism.append((as_ + k, qry[bs + k], ref[as_ + k]))     # (ref idx, qry base, ref base)
    for i in range(len(A) - 1):
        rg = A[i + 1][0] - A[i][1]; qg = B[i + 1][0] - B[i][1]
        if rg > 0: dels.append((int(A[i][1]), int(A[i + 1][0]), ref[A[i][1]:A[i + 1][0]], int(B[i][1])))
        if qg > 0: ins.append((int(B[i][1]), int(B[i + 1][0]), qry[B[i][1]:B[i + 1][0]]))
    return dict(mism=mism, dels=dels, ins=ins, cols=aligned_cols, identity=(same / aligned_cols if aligned_cols else 0),
                ref_span=(int(A[0][0]), int(A[-1][1])) if len(A) else (0, 0),
                qry_span=(int(B[0][0]), int(B[-1][1])) if len(B) else (0, 0))

# ----------------------------------------------------------------------------- read loading / QC
def mott_trim(qual, cutoff=0.05):
    best = cur = 0.0; bs = be = cs = 0
    for i, q in enumerate(qual):
        cur += cutoff - 10 ** (-q / 10)
        if cur <= 0: cur, cs = 0.0, i + 1
        elif cur > best: best, bs, be = cur, cs, i + 1
    return bs, be

class Read:
    pass

def load_read(path):
    r = Read()
    r.path = Path(path)
    m = re.match(r"^(\d+)([a-z])_CENAmplify(Fw|Rv)_([A-H]\d\d)\.ab1$", r.path.name)
    r.sample, r.colony, r.dir, r.well = m.groups() if m else (None, None, None, None)
    rec = SeqIO.read(str(path), "abi")
    r.seq_orig = str(rec.seq).upper()
    r.qual_orig = list(rec.letter_annotations["phred_quality"])
    raw = rec.annotations.get("abif_raw", {})
    r.has_trace = all(k in raw for k in ("PLOC2", "FWO_1", "DATA9", "DATA10", "DATA11", "DATA12"))
    n = len(r.seq_orig)
    r.ratio_orig = np.full(n, np.nan)
    if r.has_trace:
        fwo = raw["FWO_1"]; fwo = fwo.decode() if isinstance(fwo, bytes) else str(fwo)
        r.fwo = fwo
        r.chan = {fwo[k]: np.asarray(raw[f"DATA{9 + k}"], dtype=float) for k in range(4)}
        r.ploc = np.asarray(raw["PLOC2"], dtype=int)
        if len(r.ploc) < n: r.has_trace = False
        else:
            for i in range(n):
                b = r.seq_orig[i]
                if b not in r.chan: continue
                lo, hi = max(0, r.ploc[i] - 2), r.ploc[i] + 3
                h = {k: v[lo:hi].max() for k, v in r.chan.items()}
                top = h[b]
                if top > 0: r.ratio_orig[i] = max(v for k, v in h.items() if k != b) / top
    # orient everything to the amplicon + strand (reverse reads are reverse-complemented)
    if r.dir == "Rv":
        r.seq, r.qual, r.ratio = rc(r.seq_orig), r.qual_orig[::-1], r.ratio_orig[::-1]
    else:
        r.seq, r.qual, r.ratio = r.seq_orig, r.qual_orig, r.ratio_orig
    r.ts, r.te = mott_trim(r.qual)
    r.seqfile = r.path.with_suffix(".seq")
    return r

def orient_to_orig(r, i):
    return i if r.dir != "Rv" else len(r.seq_orig) - 1 - i

def seqfile_check(r):
    if not r.seqfile.exists(): return "MISSING .seq"
    txt = "".join(l.strip() for l in r.seqfile.read_text(errors="ignore").splitlines() if not l.startswith(">"))
    txt = re.sub(r"[^ACGTNacgtn]", "", txt).upper()
    if txt == r.seq_orig: return "identical to ab1"
    if txt and txt in r.seq_orig: return "substring of ab1 (trimmed)"
    if txt and r.seq_orig in txt: return "ab1 is substring of .seq"
    d = diff(r.seq_orig, txt) if txt else None
    return f"differs (identity {d['identity']:.3f} over {d['cols']} bp)" if d else "empty .seq"

def read_stats(r):
    q = r.qual[r.ts:r.te]
    s = dict(sample=r.sample, colony=r.colony, dir=r.dir, well=r.well, file=r.path.name, raw_len=len(r.seq),
             trim_start=r.ts + 1, trim_end=r.te, trim_len=r.te - r.ts,
             mean_q=round(statistics.mean(q), 1) if q else 0,
             pct_q20=round(100 * sum(x >= 20 for x in q) / len(q), 1) if q else 0,
             pct_q30=round(100 * sum(x >= 30 for x in q) / len(q), 1) if q else 0,
             n_calls=r.seq[r.ts:r.te].count("N"),
             mixed_peaks=int(np.nansum(r.ratio[r.ts:r.te] >= MIXED_RATIO)) if r.has_trace else "NA",
             seq_file=seqfile_check(r))
    return s

# ----------------------------------------------------------------------------- consensus
def merge_pair(fw, rv):
    """Merge the trimmed forward read and trimmed (reverse-complemented) reverse read into a colony consensus."""
    A, QA = fw.seq[fw.ts:fw.te], fw.qual[fw.ts:fw.te]
    B, QB = rv.seq[rv.ts:rv.te], rv.qual[rv.ts:rv.te]
    if not A or not B:        # one read failed quality trimming entirely: use the other alone
        only, Q, src_fw = (A, QA, True) if A else (B, QB, False)
        n = len(only)
        return dict(seq=only, srcA=list(range(fw.ts, fw.ts + n)) if src_fw else [None] * n,
                    srcB=[None] * n if src_fw else list(range(rv.ts, rv.ts + n)), conflicts=[], overlap=0, agree=0,
                    internal_gaps=0, nA=len(A), nB=len(B), double_frac=0.0)
    aln = make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1).align(A, B)[0]
    cols = build_columns(aln, len(A), len(B))
    seq, srcA, srcB, conflicts, both, agree = [], [], [], [], 0, 0
    for (i, j) in cols:
        if i is not None and j is not None:
            both += 1
            if A[i] == B[j]: base = A[i]; agree += 1
            else:
                conflicts.append(dict(cons_idx=len(seq), fw=(A[i], QA[i]), rv=(B[j], QB[j])))
                base = (A[i] if QA[i] > QB[j] else B[j]) if abs(QA[i] - QB[j]) >= 10 else "N"
        elif i is not None: base = A[i]
        else: base = B[j]
        seq.append(base)
        srcA.append(None if i is None else i + fw.ts)       # index in oriented full read
        srcB.append(None if j is None else j + rv.ts)
    idx_both = [k for k, (i, j) in enumerate(cols) if i is not None and j is not None]
    internal_gaps = 0
    if idx_both:
        internal_gaps = sum(1 for k in range(idx_both[0], idx_both[-1] + 1) if cols[k][0] is None or cols[k][1] is None)
    return dict(seq="".join(seq), srcA=srcA, srcB=srcB, conflicts=conflicts, overlap=both, agree=agree,
                internal_gaps=internal_gaps, nA=len(A), nB=len(B), double_frac=(both / len(seq) if seq else 0))

def window_stats(read, src, center, half=JUNCTION_HALF_WIDTH):
    idxs = [src[k] for k in range(max(0, center - half), min(len(src), center + half + 1)) if src[k] is not None]
    if not idxs: return dict(n=0, minq=None, mixed=None)
    mixed = int(sum(read.ratio[i] >= MIXED_RATIO for i in idxs if not np.isnan(read.ratio[i]))) if read.has_trace else None
    return dict(n=len(idxs), minq=min(read.qual[i] for i in idxs), mixed=mixed)

# ----------------------------------------------------------------------------- genome check (optional)
def read_fasta_records(path):
    recs, name, buf = {}, None, []
    for line in open(path):
        if line.startswith(">"):
            if name: recs[name] = "".join(buf).upper()
            name, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if name: recs[name] = "".join(buf).upper()
    return recs

def genome_blocks(cons, genome):
    """Seed with exact 20-mers, then local-align to the best window. Returns (chrom, strand, blocks) or None."""
    hits = Counter()
    for strand, q in (("+", cons), ("-", rc(cons))):
        for off in range(0, max(1, len(q) - 20), 4):
            k = q[off:off + 20]
            if "N" in k: continue
            for chrom, s in genome.items():
                p = s.find(k)
                while p != -1 and hits[(chrom, strand, p - off)] < 50:
                    hits[(chrom, strand, p - off)] += 1
                    p = s.find(k, p + 1)
    if not hits: return None
    (chrom, strand, diag), _ = max(hits.items(), key=lambda kv: kv[1])
    q = cons if strand == "+" else rc(cons)
    lo = max(0, diag - 300); hi = min(len(genome[chrom]), diag + len(q) + 300)
    window = genome[chrom][lo:hi]
    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.2, mode="local")
    aln = al.align(window, q)[0]
    blocks = []
    for (gs, ge), (qs, qe) in zip(*aln.aligned):
        mm = sum(window[gs + k] != q[qs + k] for k in range(ge - gs))
        blocks.append((int(qs) + 1, int(qe), int(gs) + lo + 1, int(ge) + lo, int(ge - gs), mm))
    return chrom, strand, blocks

# ----------------------------------------------------------------------------- plotting
def plot_sample_traces(sample, entries, outpath):
    """entries: list of (label, read, center_oriented_idx). Saves one stacked PNG per sample (supplement figure)."""
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    colors = {"A": "#2ca02c", "C": "#1f77b4", "G": "#222222", "T": "#d62728"}
    entries = [e for e in entries if e[1].has_trace and e[2] is not None]
    if not entries: return False
    fig, axes = plt.subplots(len(entries), 1, figsize=(11, 2.3 * len(entries)))
    axes = np.atleast_1d(axes)
    for ax, (label, r, c) in zip(axes, entries):
        co = orient_to_orig(r, c)
        lo, hi = max(0, co - 30), min(len(r.seq_orig) - 1, co + 30)
        x0, x1 = r.ploc[lo] - 6, r.ploc[hi] + 6
        xs = np.arange(x0, x1)
        for b, v in r.chan.items():
            ax.plot(xs, v[x0:x1], color=colors.get(b, "grey"), lw=0.9)
        top = max(r.chan[b][x0:x1].max() for b in r.chan)
        for i in range(lo, hi + 1):
            ax.text(r.ploc[i], top * 1.04, r.seq_orig[i], ha="center", va="bottom", fontsize=6.5,
                    color=colors.get(r.seq_orig[i], "grey"), fontweight="bold" if i == co else "normal")
        ax.axvline(r.ploc[co], color="grey", ls=":", lw=0.8)
        ax.set_title(f"{label}  ({'reverse read, shown 5'+chr(39)+'->3'+chr(39)+' in read direction' if r.dir=='Rv' else 'forward read'})", fontsize=8, loc="left")
        ax.set_yticks([]); ax.set_xticks([]); ax.set_ylim(0, top * 1.25)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    fig.suptitle(f"{SAMPLES[sample]}: chromatograms around the edit junction (dotted line)", fontsize=10)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)
    return True

# ----------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    genome_path = DEFAULT_GENOME
    if "--genome" in sys.argv:
        genome_path = sys.argv[sys.argv.index("--genome") + 1]
        args = [a for a in args if a != genome_path]
    root = Path(args[0]) if args else Path(DEFAULT_DIR)
    if not root.exists(): sys.exit(f"Folder not found: {root}")
    files = sorted(root.rglob("*.ab1"))
    if not files and root.parent.exists(): files = sorted(root.parent.rglob("*.ab1"))
    OUT_DIR.mkdir(exist_ok=True); (OUT_DIR / "chromatograms").mkdir(exist_ok=True)

    H("0. RUN INFO")
    import Bio
    P(f"folder: {root}\nab1 files found: {len(files)}   python {sys.version.split()[0]}   biopython {Bio.__version__}")

    # ---- inventory
    H("1. FILE INVENTORY (expect 3 samples x 2 colonies x 2 directions = 12 ab1 + 12 seq)")
    reads = {}
    for f in files:
        try: r = load_read(f)
        except Exception as e: P(f"  !! could not read {f.name}: {e}"); continue
        if r.sample is None: P(f"  !! unrecognised filename pattern: {f.name}"); continue
        reads[(r.sample, r.colony, r.dir)] = r
    missing = [(s, c, d) for s in SAMPLES for c in COLONIES for d in ("Fw", "Rv") if (s, c, d) not in reads]
    P(f"loaded {len(reads)} reads;  missing: {missing if missing else 'none'}")

    # ---- per-read QC
    H("2. PER-READ QUALITY (Mott trimming, error cutoff 0.05; mixed peak = 2nd peak >= %.0f%% of called peak)" % (MIXED_RATIO * 100))
    rows = [read_stats(r) for r in reads.values()]
    rows.sort(key=lambda x: (x["sample"], x["colony"], x["dir"]))
    P(f"{'file':38s}{'raw':>5s}{'trim':>11s}{'len':>5s}{'meanQ':>7s}{'%Q20':>6s}{'%Q30':>6s}{'N':>3s}{'mixed':>6s}  .seq")
    for s in rows:
        P(f"{s['file']:38s}{s['raw_len']:>5}{str(s['trim_start'])+'-'+str(s['trim_end']):>11s}{s['trim_len']:>5}{s['mean_q']:>7}"
          f"{s['pct_q20']:>6}{s['pct_q30']:>6}{s['n_calls']:>3}{str(s['mixed_peaks']):>6}  {s['seq_file']}")
    with open(OUT_DIR / "per_read_QC.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # ---- colony consensus
    H("3. COLONY CONSENSUS (forward read + reverse-complemented reverse read, merged)")
    cons = {}
    for s in SAMPLES:
        for c in COLONIES:
            fw, rv = reads.get((s, c, "Fw")), reads.get((s, c, "Rv"))
            if not (fw and rv): P(f"{s}{c}: cannot merge (missing read)"); continue
            m = merge_pair(fw, rv); m["fw"], m["rv"] = fw, rv
            cons[(s, c)] = m
            ident = 100 * m["agree"] / m["overlap"] if m["overlap"] else 0
            P(f"{s}{c} ({SAMPLES[s]}): consensus {len(m['seq'])} bp | fw {m['nA']} bp + rv {m['nB']} bp trimmed | "
              f"overlap {m['overlap']} bp ({100*m['double_frac']:.0f}% double-covered) | identity in overlap {ident:.2f}% | "
              f"conflicts {len(m['conflicts'])} | indels in overlap {m['internal_gaps']}")
            for cf in m["conflicts"][:8]:
                P(f"     conflict at consensus pos {cf['cons_idx']+1}: fw {cf['fw'][0]} (Q{cf['fw'][1]}) vs rv {cf['rv'][0]} (Q{cf['rv'][1]})")
            if m["overlap"] < 50 or ident < 95:
                P("     !! poor overlap between forward and reverse reads: check orientation / file naming")

    # ---- sequence landmarks
    H("4. LANDMARKS IN EACH CONSENSUS (+/- strand counts)")
    P(f"{'colony':8s}{'len':>5s}  {'protospacer(+/-)':>17s}  {'CDEI motif(+/-)':>16s}  primer-Fw  primer-Rv(rc)  expected-by-paper PCR (bp)")
    for (s, c), m in cons.items():
        q = m["seq"]
        P(f"{s+c:8s}{len(q):>5}  {q.count(PROTOSPACER):>8}/{q.count(rc(PROTOSPACER)):<8}  {q.count(CDEI_MOTIF):>7}/{q.count(rc(CDEI_MOTIF)):<8}"
          f"  {str(PRIMER_FW in q):9s}  {str(rc(PRIMER_RV) in q):12s}  {EXPECTED_PCR_BP[s]}")
    P("interpretation: protospacer present in 35 (landing pads intact), absent in 36/38 (target sites destroyed, no re-cutting);")
    P("CDEI motif present in 35 and 36 (CDEI retained), absent in 38 (CDEI deleted). Reads start after the primers, so primer sites are usually not in the consensus.")

    # ---- agreement between colonies and with WT
    H("5. COLONY a vs b, AND EDITED vs WT-LANDING-PAD (size of deletion, mismatches)")
    wt = cons.get(("35", "a"))
    junction = {}
    for s in SAMPLES:
        a, b = cons.get((s, "a")), cons.get((s, "b"))
        if a and b:
            d = diff(a["seq"], b["seq"])
            P(f"{s}a vs {s}b: {d['cols']} aligned bp, identity {100*d['identity']:.2f}%, mismatches {len(d['mism'])}, "
              f"indels {len(d['dels'])+len(d['ins'])}  (lengths {len(a['seq'])} vs {len(b['seq'])})")
            for mm in d["mism"][:6]: P(f"     mismatch at {s}a pos {mm[0]+1}: {s}a={mm[2]} {s}b={mm[1]}")
    if wt:
        for s in ("36", "38"):
            for c in COLONIES:
                m = cons.get((s, c))
                if not m: continue
                d = diff(wt["seq"], m["seq"])
                bigdel = [x for x in d["dels"] if x[1] - x[0] >= 20]
                exp = EXPECTED_PCR_BP["35"] - EXPECTED_PCR_BP[s]
                P(f"\n{s}{c} vs 35a: identity over aligned bp {100*d['identity']:.2f}% ({d['cols']} bp), mismatches {len(d['mism'])}, "
                  f"deletions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['dels']]}, insertions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['ins']]}")
                P(f"   length difference 35a - {s}{c} = {len(wt['seq'])-len(m['seq'])} bp  (paper gel implies {exp} bp)")
                for x in bigdel:
                    P(f"   deleted WT sequence (35a pos {x[0]+1}-{x[1]}, {x[1]-x[0]} bp): {x[2]}")
                    junction[(s, c)] = x[3]          # junction index in the edited consensus
                for mm in d["mism"][:10]: P(f"   mismatch at 35a pos {mm[0]+1}: edited={mm[1]} WT={mm[2]}")
                if not bigdel: P("   !! no deletion >= 20 bp found relative to WT")

    # ---- donor check
    H("6. DONOR (repair template, Table S4) vs CONSENSUS: is the intended edit present exactly?")
    for s, (fwo, rvo) in DONORS.items():
        P(f"{s} donor: Fw oligo {len(fwo)} nt; Rv oligo is reverse complement of Fw: {rc(rvo) == fwo}")
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: continue
            q = m["seq"]
            if fwo in q: P(f"   {s}{c}: donor found EXACTLY (forward) at consensus pos {q.index(fwo)+1}-{q.index(fwo)+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            elif rc(fwo) in q: P(f"   {s}{c}: donor found EXACTLY (reverse-complement) at consensus pos {q.index(rc(fwo))+1}-{q.index(rc(fwo))+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            else:
                best = None
                for strand, d in (("+", fwo), ("-", rc(fwo))):
                    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.5, mode="local")
                    aln = al.align(q, d)[0]
                    if best is None or aln.score > best[0].score: best = (aln, strand, d)
                aln, strand, d = best
                cov = sum(int(e - s_) for s_, e in aln.aligned[1])
                P(f"   {s}{c}: donor NOT exact. best local alignment ({strand}) covers {cov}/{len(fwo)} nt; score {aln.score}")
                dd = diff(q, d)
                for mm in dd["mism"][:10]: P(f"        mismatch donor pos {mm[0]+1}: donor={mm[1]} consensus={mm[2]}")
                P("        (if the donor extends beyond the read coverage the missing ends are not errors; inspect the chromatogram)")

    # ---- junction quality
    H(f"7. QUALITY AND MIXED PEAKS +/-{JUNCTION_HALF_WIDTH} bp AROUND THE EDIT JUNCTION (WT: around CDEI motif)")
    P(f"{'colony':8s}{'read':5s}{'bases':>6s}{'minQ':>6s}{'mixed peaks':>12s}")
    plot_entries = {s: [] for s in SAMPLES}
    for (s, c), m in cons.items():
        if s == "35":
            k = m["seq"].find(CDEI_MOTIF); center = k if k >= 0 else len(m["seq"]) // 2
        else:
            center = junction.get((s, c))
        if center is None: P(f"{s}{c}: junction not located"); continue
        for tag, rd, src in (("Fw", m["fw"], m["srcA"]), ("Rv", m["rv"], m["srcB"])):
            ws = window_stats(rd, src, center)
            P(f"{s+c:8s}{tag:5s}{ws['n']:>6}{str(ws['minq']):>6}{str(ws['mixed']):>12}")
            ci = next((src[k] for k in sorted(range(len(src)), key=lambda t: abs(t - center)) if src[k] is not None), None)
            plot_entries[s].append((f"{s}{c} {tag}  {rd.path.name}", rd, ci))
    for s in SAMPLES:
        if plot_entries[s] and plot_sample_traces(s, plot_entries[s], OUT_DIR / "chromatograms" / f"sample{s}_junction_chromatograms.png"):
            P(f"saved chromatogram figure: {OUT_DIR/'chromatograms'/('sample'+s+'_junction_chromatograms.png')}")

    # ---- genome
    H("8. CONSENSUS vs S288C REFERENCE (optional: shows the native CEN3 flanks are intact and where the landing-pad inserts sit)")
    if Path(genome_path).exists():
        genome = read_fasta_records(genome_path)
        P(f"reference: {genome_path} ({len(genome)} records)")
        for (s, c), m in cons.items():
            res = genome_blocks(m["seq"], genome)
            if not res: P(f"{s}{c}: no seed match in reference"); continue
            chrom, strand, blocks = res
            P(f"{s}{c}: maps to '{chrom[:60]}' ({'same' if strand=='+' else 'reverse'} strand as consensus)")
            P("     consensus bp      reference bp        len  mismatches")
            for b in blocks: P(f"     {b[0]:>5}-{b[1]:<8}   {b[2]:>7}-{b[3]:<9} {b[4]:>5}  {b[5]}")
    else:
        P(f"reference not found at {genome_path}; skip (use --genome path/to/S288C.fasta)")

    # ---- outputs
    with open(OUT_DIR / "consensus_sequences.fasta", "w") as fh:
        for (s, c), m in cons.items():
            fh.write(f">{s}{c}_{SAMPLES[s].replace(' ', '_')}_consensus_{len(m['seq'])}bp\n{m['seq']}\n")
    H("9. CONSENSUS SEQUENCES (+ strand of the diagnostic amplicon)")
    for (s, c), m in cons.items(): P(f">{s}{c} {SAMPLES[s]} ({len(m['seq'])} bp)\n{m['seq']}")

    H("10. PASS / CHECK SUMMARY")
    allpass = True
    for s in SAMPLES:
        notes, ok = [], True
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: ok = False; notes.append(f"{c}: missing"); continue
            if m["overlap"] < 50 or m["agree"] / max(1, m["overlap"]) < 0.99: ok = False; notes.append(f"{c}: fw/rv disagree")
            if s in DONORS:
                fwo = DONORS[s][0]
                if not (fwo in m["seq"] or rc(fwo) in m["seq"]): ok = False; notes.append(f"{c}: donor not exact")
                if m["seq"].count(PROTOSPACER) or m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: protospacer still present")
            else:
                if not m["seq"].count(PROTOSPACER) + m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: landing-pad protospacer absent")
        P(f"{s} {SAMPLES[s]}: {'PASS' if ok else 'CHECK'}  {'; '.join(notes)}")
        allpass &= ok
    P("overall:", "all samples pass the automated checks (still eyeball the chromatogram PNGs)" if allpass else "at least one sample needs attention, see sections above")

    (OUT_DIR / "report.txt").write_text(_buf.getvalue())
    print(f"\nSaved to {OUT_DIR}: report.txt, consensus_sequences.fasta, per_read_QC.csv, chromatograms/*.png")
    print("Paste the printed report (or report.txt) back to finalise the Methods/Results text.")

if __name__ == "__main__":
    main()
EXPECTED_PCR_BP = {"35": 428, "36": 304, "38": 294}            # from the paper's gel

PRIMER_FW = "AGTCTGTGCTCCTTCCTTCG"                              # CEN3_Amplify_Fw
PRIMER_RV = "AAGGAGGGTATTCTGGGCCT"                              # CEN3_Amplify_Rv
PROTOSPACER = "GTAGCAAAAGAGCTGCACCG"                            # landing-pad protospacer (CGG PAM)
CDEI_MOTIF = "GTCACATG"                                         # CDEI Cbf1 site (RTCACRTG)
DONORS = {                                                      # Supplementary Table S4 (Fw oligo; Rv is its reverse complement)
    "36": ("GGTATGGTGCACTCTCAGTACAATCTCGACCGCGGGTCACATGATTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACAATCATGTGACCCGCGGTCGAGATTGTACTGAGAGTGCACCATACC"),
    "38": ("GAAAAGCTGTGGTATGGTGCACTCTCAGTACAATCTCGACCGCGGTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACACCGCGGTCGAGATTGTACTGAGAGTGCACCATACCACAGCTTTTC"),
}
MIN_Q = 20            # base quality threshold for "good" bases
MIXED_RATIO = 0.25    # secondary / primary peak height that counts as a mixed (heterogeneous) peak
JUNCTION_HALF_WIDTH = 25   # bp either side of the edit junction examined for quality / mixed peaks

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
rc = lambda s: s.translate(COMP)[::-1]

# ----------------------------------------------------------------------------- output helper
_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); _buf.write(s + "\n")
def H(title):
    P("\n" + "=" * 100); P(title); P("=" * 100)

# ----------------------------------------------------------------------------- alignment helpers
def make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1, mode="global", end_gaps=True):
    a = Align.PairwiseAligner()
    a.mode = mode
    a.match_score, a.mismatch_score = match, mismatch
    a.open_internal_gap_score, a.extend_internal_gap_score = gap_open, gap_ext
    if mode == "global" and end_gaps:
        a.end_gap_score = 0                     # semi-global: overhanging ends are free
    a.wildcard = "N"
    return a

def build_columns(aln, la, lb):
    cols, ia, ib = [], 0, 0
    A, B = aln.aligned
    for (as_, ae), (bs, be) in zip(A, B):
        while ia < as_: cols.append((ia, None)); ia += 1
        while ib < bs: cols.append((None, ib)); ib += 1
        for k in range(ae - as_): cols.append((as_ + k, bs + k))
        ia, ib = ae, be
    while ia < la: cols.append((ia, None)); ia += 1
    while ib < lb: cols.append((None, ib)); ib += 1
    return cols

def diff(ref, qry, gap_open=-5, gap_ext=-0.1):
    """Semi-global alignment of qry vs ref. Returns mismatches, deletions (in qry vs ref), insertions, identity."""
    al = make_aligner(match=1, mismatch=-2, gap_open=gap_open, gap_ext=gap_ext)
    aln = al.align(ref, qry)[0]
    A, B = aln.aligned
    mism, dels, ins, aligned_cols, same = [], [], [], 0, 0
    for (as_, ae), (bs, be) in zip(A, B):
        for k in range(ae - as_):
            aligned_cols += 1
            if ref[as_ + k] == qry[bs + k]: same += 1
            else: mism.append((as_ + k, qry[bs + k], ref[as_ + k]))     # (ref idx, qry base, ref base)
    for i in range(len(A) - 1):
        rg = A[i + 1][0] - A[i][1]; qg = B[i + 1][0] - B[i][1]
        if rg > 0: dels.append((int(A[i][1]), int(A[i + 1][0]), ref[A[i][1]:A[i + 1][0]], int(B[i][1])))
        if qg > 0: ins.append((int(B[i][1]), int(B[i + 1][0]), qry[B[i][1]:B[i + 1][0]]))
    return dict(mism=mism, dels=dels, ins=ins, cols=aligned_cols, identity=(same / aligned_cols if aligned_cols else 0),
                ref_span=(int(A[0][0]), int(A[-1][1])) if len(A) else (0, 0),
                qry_span=(int(B[0][0]), int(B[-1][1])) if len(B) else (0, 0))

# ----------------------------------------------------------------------------- read loading / QC
def mott_trim(qual, cutoff=0.05):
    best = cur = 0.0; bs = be = cs = 0
    for i, q in enumerate(qual):
        cur += cutoff - 10 ** (-q / 10)
        if cur <= 0: cur, cs = 0.0, i + 1
        elif cur > best: best, bs, be = cur, cs, i + 1
    return bs, be

class Read:
    pass

def load_read(path):
    r = Read()
    r.path = Path(path)
    m = re.match(r"^(\d+)([a-z])_CENAmplify(Fw|Rv)_([A-H]\d\d)\.ab1$", r.path.name)
    r.sample, r.colony, r.dir, r.well = m.groups() if m else (None, None, None, None)
    rec = SeqIO.read(str(path), "abi")
    r.seq_orig = str(rec.seq).upper()
    r.qual_orig = list(rec.letter_annotations["phred_quality"])
    raw = rec.annotations.get("abif_raw", {})
    r.has_trace = all(k in raw for k in ("PLOC2", "FWO_1", "DATA9", "DATA10", "DATA11", "DATA12"))
    n = len(r.seq_orig)
    r.ratio_orig = np.full(n, np.nan)
    if r.has_trace:
        fwo = raw["FWO_1"]; fwo = fwo.decode() if isinstance(fwo, bytes) else str(fwo)
        r.fwo = fwo
        r.chan = {fwo[k]: np.asarray(raw[f"DATA{9 + k}"], dtype=float) for k in range(4)}
        r.ploc = np.asarray(raw["PLOC2"], dtype=int)
        if len(r.ploc) < n: r.has_trace = False
        else:
            for i in range(n):
                b = r.seq_orig[i]
                if b not in r.chan: continue
                lo, hi = max(0, r.ploc[i] - 2), r.ploc[i] + 3
                h = {k: v[lo:hi].max() for k, v in r.chan.items()}
                top = h[b]
                if top > 0: r.ratio_orig[i] = max(v for k, v in h.items() if k != b) / top
    # orient everything to the amplicon + strand (reverse reads are reverse-complemented)
    if r.dir == "Rv":
        r.seq, r.qual, r.ratio = rc(r.seq_orig), r.qual_orig[::-1], r.ratio_orig[::-1]
    else:
        r.seq, r.qual, r.ratio = r.seq_orig, r.qual_orig, r.ratio_orig
    r.ts, r.te = mott_trim(r.qual)
    r.seqfile = r.path.with_suffix(".seq")
    return r

def orient_to_orig(r, i):
    return i if r.dir != "Rv" else len(r.seq_orig) - 1 - i

def seqfile_check(r):
    if not r.seqfile.exists(): return "MISSING .seq"
    txt = "".join(l.strip() for l in r.seqfile.read_text(errors="ignore").splitlines() if not l.startswith(">"))
    txt = re.sub(r"[^ACGTNacgtn]", "", txt).upper()
    if txt == r.seq_orig: return "identical to ab1"
    if txt and txt in r.seq_orig: return "substring of ab1 (trimmed)"
    if txt and r.seq_orig in txt: return "ab1 is substring of .seq"
    d = diff(r.seq_orig, txt) if txt else None
    return f"differs (identity {d['identity']:.3f} over {d['cols']} bp)" if d else "empty .seq"

def read_stats(r):
    q = r.qual[r.ts:r.te]
    s = dict(sample=r.sample, colony=r.colony, dir=r.dir, well=r.well, file=r.path.name, raw_len=len(r.seq),
             trim_start=r.ts + 1, trim_end=r.te, trim_len=r.te - r.ts,
             mean_q=round(statistics.mean(q), 1) if q else 0,
             pct_q20=round(100 * sum(x >= 20 for x in q) / len(q), 1) if q else 0,
             pct_q30=round(100 * sum(x >= 30 for x in q) / len(q), 1) if q else 0,
             n_calls=r.seq[r.ts:r.te].count("N"),
             mixed_peaks=int(np.nansum(r.ratio[r.ts:r.te] >= MIXED_RATIO)) if r.has_trace else "NA",
             seq_file=seqfile_check(r))
    return s

# ----------------------------------------------------------------------------- consensus
def merge_pair(fw, rv):
    """Merge the trimmed forward read and trimmed (reverse-complemented) reverse read into a colony consensus."""
    A, QA = fw.seq[fw.ts:fw.te], fw.qual[fw.ts:fw.te]
    B, QB = rv.seq[rv.ts:rv.te], rv.qual[rv.ts:rv.te]
    if not A or not B:        # one read failed quality trimming entirely: use the other alone
        only, Q, src_fw = (A, QA, True) if A else (B, QB, False)
        n = len(only)
        return dict(seq=only, srcA=list(range(fw.ts, fw.ts + n)) if src_fw else [None] * n,
                    srcB=[None] * n if src_fw else list(range(rv.ts, rv.ts + n)), conflicts=[], overlap=0, agree=0,
                    internal_gaps=0, nA=len(A), nB=len(B), double_frac=0.0)
    aln = make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1).align(A, B)[0]
    cols = build_columns(aln, len(A), len(B))
    seq, srcA, srcB, conflicts, both, agree = [], [], [], [], 0, 0
    for (i, j) in cols:
        if i is not None and j is not None:
            both += 1
            if A[i] == B[j]: base = A[i]; agree += 1
            else:
                conflicts.append(dict(cons_idx=len(seq), fw=(A[i], QA[i]), rv=(B[j], QB[j])))
                base = (A[i] if QA[i] > QB[j] else B[j]) if abs(QA[i] - QB[j]) >= 10 else "N"
        elif i is not None: base = A[i]
        else: base = B[j]
        seq.append(base)
        srcA.append(None if i is None else i + fw.ts)       # index in oriented full read
        srcB.append(None if j is None else j + rv.ts)
    idx_both = [k for k, (i, j) in enumerate(cols) if i is not None and j is not None]
    internal_gaps = 0
    if idx_both:
        internal_gaps = sum(1 for k in range(idx_both[0], idx_both[-1] + 1) if cols[k][0] is None or cols[k][1] is None)
    return dict(seq="".join(seq), srcA=srcA, srcB=srcB, conflicts=conflicts, overlap=both, agree=agree,
                internal_gaps=internal_gaps, nA=len(A), nB=len(B), double_frac=(both / len(seq) if seq else 0))

def window_stats(read, src, center, half=JUNCTION_HALF_WIDTH):
    idxs = [src[k] for k in range(max(0, center - half), min(len(src), center + half + 1)) if src[k] is not None]
    if not idxs: return dict(n=0, minq=None, mixed=None)
    mixed = int(sum(read.ratio[i] >= MIXED_RATIO for i in idxs if not np.isnan(read.ratio[i]))) if read.has_trace else None
    return dict(n=len(idxs), minq=min(read.qual[i] for i in idxs), mixed=mixed)

# ----------------------------------------------------------------------------- genome check (optional)
def read_fasta_records(path):
    recs, name, buf = {}, None, []
    for line in open(path):
        if line.startswith(">"):
            if name: recs[name] = "".join(buf).upper()
            name, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if name: recs[name] = "".join(buf).upper()
    return recs

def genome_blocks(cons, genome):
    """Seed with exact 20-mers, then local-align to the best window. Returns (chrom, strand, blocks) or None."""
    hits = Counter()
    for strand, q in (("+", cons), ("-", rc(cons))):
        for off in range(0, max(1, len(q) - 20), 4):
            k = q[off:off + 20]
            if "N" in k: continue
            for chrom, s in genome.items():
                p = s.find(k)
                while p != -1 and hits[(chrom, strand, p - off)] < 50:
                    hits[(chrom, strand, p - off)] += 1
                    p = s.find(k, p + 1)
    if not hits: return None
    (chrom, strand, diag), _ = max(hits.items(), key=lambda kv: kv[1])
    q = cons if strand == "+" else rc(cons)
    lo = max(0, diag - 300); hi = min(len(genome[chrom]), diag + len(q) + 300)
    window = genome[chrom][lo:hi]
    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.2, mode="local")
    aln = al.align(window, q)[0]
    blocks = []
    for (gs, ge), (qs, qe) in zip(*aln.aligned):
        mm = sum(window[gs + k] != q[qs + k] for k in range(ge - gs))
        blocks.append((int(qs) + 1, int(qe), int(gs) + lo + 1, int(ge) + lo, int(ge - gs), mm))
    return chrom, strand, blocks

# ----------------------------------------------------------------------------- plotting
def plot_sample_traces(sample, entries, outpath):
    """entries: list of (label, read, center_oriented_idx). Saves one stacked PNG per sample (supplement figure)."""
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    colors = {"A": "#2ca02c", "C": "#1f77b4", "G": "#222222", "T": "#d62728"}
    entries = [e for e in entries if e[1].has_trace and e[2] is not None]
    if not entries: return False
    fig, axes = plt.subplots(len(entries), 1, figsize=(11, 2.3 * len(entries)))
    axes = np.atleast_1d(axes)
    for ax, (label, r, c) in zip(axes, entries):
        co = orient_to_orig(r, c)
        lo, hi = max(0, co - 30), min(len(r.seq_orig) - 1, co + 30)
        x0, x1 = r.ploc[lo] - 6, r.ploc[hi] + 6
        xs = np.arange(x0, x1)
        for b, v in r.chan.items():
            ax.plot(xs, v[x0:x1], color=colors.get(b, "grey"), lw=0.9)
        top = max(r.chan[b][x0:x1].max() for b in r.chan)
        for i in range(lo, hi + 1):
            ax.text(r.ploc[i], top * 1.04, r.seq_orig[i], ha="center", va="bottom", fontsize=6.5,
                    color=colors.get(r.seq_orig[i], "grey"), fontweight="bold" if i == co else "normal")
        ax.axvline(r.ploc[co], color="grey", ls=":", lw=0.8)
        ax.set_title(f"{label}  ({'reverse read, shown 5'+chr(39)+'->3'+chr(39)+' in read direction' if r.dir=='Rv' else 'forward read'})", fontsize=8, loc="left")
        ax.set_yticks([]); ax.set_xticks([]); ax.set_ylim(0, top * 1.25)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    fig.suptitle(f"{SAMPLES[sample]}: chromatograms around the edit junction (dotted line)", fontsize=10)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)
    return True

# ----------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    genome_path = DEFAULT_GENOME
    if "--genome" in sys.argv:
        genome_path = sys.argv[sys.argv.index("--genome") + 1]
        args = [a for a in args if a != genome_path]
    root = Path(args[0]) if args else Path(DEFAULT_DIR)
    if not root.exists(): sys.exit(f"Folder not found: {root}")
    files = sorted(root.rglob("*.ab1"))
    if not files and root.parent.exists(): files = sorted(root.parent.rglob("*.ab1"))
    OUT_DIR.mkdir(exist_ok=True); (OUT_DIR / "chromatograms").mkdir(exist_ok=True)

    H("0. RUN INFO")
    import Bio
    P(f"folder: {root}\nab1 files found: {len(files)}   python {sys.version.split()[0]}   biopython {Bio.__version__}")

    # ---- inventory
    H("1. FILE INVENTORY (expect 3 samples x 2 colonies x 2 directions = 12 ab1 + 12 seq)")
    reads = {}
    for f in files:
        try: r = load_read(f)
        except Exception as e: P(f"  !! could not read {f.name}: {e}"); continue
        if r.sample is None: P(f"  !! unrecognised filename pattern: {f.name}"); continue
        reads[(r.sample, r.colony, r.dir)] = r
    missing = [(s, c, d) for s in SAMPLES for c in COLONIES for d in ("Fw", "Rv") if (s, c, d) not in reads]
    P(f"loaded {len(reads)} reads;  missing: {missing if missing else 'none'}")

    # ---- per-read QC
    H("2. PER-READ QUALITY (Mott trimming, error cutoff 0.05; mixed peak = 2nd peak >= %.0f%% of called peak)" % (MIXED_RATIO * 100))
    rows = [read_stats(r) for r in reads.values()]
    rows.sort(key=lambda x: (x["sample"], x["colony"], x["dir"]))
    P(f"{'file':38s}{'raw':>5s}{'trim':>11s}{'len':>5s}{'meanQ':>7s}{'%Q20':>6s}{'%Q30':>6s}{'N':>3s}{'mixed':>6s}  .seq")
    for s in rows:
        P(f"{s['file']:38s}{s['raw_len']:>5}{str(s['trim_start'])+'-'+str(s['trim_end']):>11s}{s['trim_len']:>5}{s['mean_q']:>7}"
          f"{s['pct_q20']:>6}{s['pct_q30']:>6}{s['n_calls']:>3}{str(s['mixed_peaks']):>6}  {s['seq_file']}")
    with open(OUT_DIR / "per_read_QC.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # ---- colony consensus
    H("3. COLONY CONSENSUS (forward read + reverse-complemented reverse read, merged)")
    cons = {}
    for s in SAMPLES:
        for c in COLONIES:
            fw, rv = reads.get((s, c, "Fw")), reads.get((s, c, "Rv"))
            if not (fw and rv): P(f"{s}{c}: cannot merge (missing read)"); continue
            m = merge_pair(fw, rv); m["fw"], m["rv"] = fw, rv
            cons[(s, c)] = m
            ident = 100 * m["agree"] / m["overlap"] if m["overlap"] else 0
            P(f"{s}{c} ({SAMPLES[s]}): consensus {len(m['seq'])} bp | fw {m['nA']} bp + rv {m['nB']} bp trimmed | "
              f"overlap {m['overlap']} bp ({100*m['double_frac']:.0f}% double-covered) | identity in overlap {ident:.2f}% | "
              f"conflicts {len(m['conflicts'])} | indels in overlap {m['internal_gaps']}")
            for cf in m["conflicts"][:8]:
                P(f"     conflict at consensus pos {cf['cons_idx']+1}: fw {cf['fw'][0]} (Q{cf['fw'][1]}) vs rv {cf['rv'][0]} (Q{cf['rv'][1]})")
            if m["overlap"] < 50 or ident < 95:
                P("     !! poor overlap between forward and reverse reads: check orientation / file naming")

    # ---- sequence landmarks
    H("4. LANDMARKS IN EACH CONSENSUS (+/- strand counts)")
    P(f"{'colony':8s}{'len':>5s}  {'protospacer(+/-)':>17s}  {'CDEI motif(+/-)':>16s}  primer-Fw  primer-Rv(rc)  expected-by-paper PCR (bp)")
    for (s, c), m in cons.items():
        q = m["seq"]
        P(f"{s+c:8s}{len(q):>5}  {q.count(PROTOSPACER):>8}/{q.count(rc(PROTOSPACER)):<8}  {q.count(CDEI_MOTIF):>7}/{q.count(rc(CDEI_MOTIF)):<8}"
          f"  {str(PRIMER_FW in q):9s}  {str(rc(PRIMER_RV) in q):12s}  {EXPECTED_PCR_BP[s]}")
    P("interpretation: protospacer present in 35 (landing pads intact), absent in 36/38 (target sites destroyed, no re-cutting);")
    P("CDEI motif present in 35 and 36 (CDEI retained), absent in 38 (CDEI deleted). Reads start after the primers, so primer sites are usually not in the consensus.")

    # ---- agreement between colonies and with WT
    H("5. COLONY a vs b, AND EDITED vs WT-LANDING-PAD (size of deletion, mismatches)")
    wt = cons.get(("35", "a"))
    junction = {}
    for s in SAMPLES:
        a, b = cons.get((s, "a")), cons.get((s, "b"))
        if a and b:
            d = diff(a["seq"], b["seq"])
            P(f"{s}a vs {s}b: {d['cols']} aligned bp, identity {100*d['identity']:.2f}%, mismatches {len(d['mism'])}, "
              f"indels {len(d['dels'])+len(d['ins'])}  (lengths {len(a['seq'])} vs {len(b['seq'])})")
            for mm in d["mism"][:6]: P(f"     mismatch at {s}a pos {mm[0]+1}: {s}a={mm[2]} {s}b={mm[1]}")
    if wt:
        for s in ("36", "38"):
            for c in COLONIES:
                m = cons.get((s, c))
                if not m: continue
                d = diff(wt["seq"], m["seq"])
                bigdel = [x for x in d["dels"] if x[1] - x[0] >= 20]
                exp = EXPECTED_PCR_BP["35"] - EXPECTED_PCR_BP[s]
                P(f"\n{s}{c} vs 35a: identity over aligned bp {100*d['identity']:.2f}% ({d['cols']} bp), mismatches {len(d['mism'])}, "
                  f"deletions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['dels']]}, insertions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['ins']]}")
                P(f"   length difference 35a - {s}{c} = {len(wt['seq'])-len(m['seq'])} bp  (paper gel implies {exp} bp)")
                for x in bigdel:
                    P(f"   deleted WT sequence (35a pos {x[0]+1}-{x[1]}, {x[1]-x[0]} bp): {x[2]}")
                    junction[(s, c)] = x[3]          # junction index in the edited consensus
                for mm in d["mism"][:10]: P(f"   mismatch at 35a pos {mm[0]+1}: edited={mm[1]} WT={mm[2]}")
                if not bigdel: P("   !! no deletion >= 20 bp found relative to WT")

    # ---- donor check
    H("6. DONOR (repair template, Table S4) vs CONSENSUS: is the intended edit present exactly?")
    for s, (fwo, rvo) in DONORS.items():
        P(f"{s} donor: Fw oligo {len(fwo)} nt; Rv oligo is reverse complement of Fw: {rc(rvo) == fwo}")
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: continue
            q = m["seq"]
            if fwo in q: P(f"   {s}{c}: donor found EXACTLY (forward) at consensus pos {q.index(fwo)+1}-{q.index(fwo)+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            elif rc(fwo) in q: P(f"   {s}{c}: donor found EXACTLY (reverse-complement) at consensus pos {q.index(rc(fwo))+1}-{q.index(rc(fwo))+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            else:
                best = None
                for strand, d in (("+", fwo), ("-", rc(fwo))):
                    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.5, mode="local")
                    aln = al.align(q, d)[0]
                    if best is None or aln.score > best[0].score: best = (aln, strand, d)
                aln, strand, d = best
                cov = sum(int(e - s_) for s_, e in aln.aligned[1])
                P(f"   {s}{c}: donor NOT exact. best local alignment ({strand}) covers {cov}/{len(fwo)} nt; score {aln.score}")
                dd = diff(q, d)
                for mm in dd["mism"][:10]: P(f"        mismatch donor pos {mm[0]+1}: donor={mm[1]} consensus={mm[2]}")
                P("        (if the donor extends beyond the read coverage the missing ends are not errors; inspect the chromatogram)")

    # ---- junction quality
    H(f"7. QUALITY AND MIXED PEAKS +/-{JUNCTION_HALF_WIDTH} bp AROUND THE EDIT JUNCTION (WT: around CDEI motif)")
    P(f"{'colony':8s}{'read':5s}{'bases':>6s}{'minQ':>6s}{'mixed peaks':>12s}")
    plot_entries = {s: [] for s in SAMPLES}
    for (s, c), m in cons.items():
        if s == "35":
            k = m["seq"].find(CDEI_MOTIF); center = k if k >= 0 else len(m["seq"]) // 2
        else:
            center = junction.get((s, c))
        if center is None: P(f"{s}{c}: junction not located"); continue
        for tag, rd, src in (("Fw", m["fw"], m["srcA"]), ("Rv", m["rv"], m["srcB"])):
            ws = window_stats(rd, src, center)
            P(f"{s+c:8s}{tag:5s}{ws['n']:>6}{str(ws['minq']):>6}{str(ws['mixed']):>12}")
            ci = next((src[k] for k in sorted(range(len(src)), key=lambda t: abs(t - center)) if src[k] is not None), None)
            plot_entries[s].append((f"{s}{c} {tag}  {rd.path.name}", rd, ci))
    for s in SAMPLES:
        if plot_entries[s] and plot_sample_traces(s, plot_entries[s], OUT_DIR / "chromatograms" / f"sample{s}_junction_chromatograms.png"):
            P(f"saved chromatogram figure: {OUT_DIR/'chromatograms'/('sample'+s+'_junction_chromatograms.png')}")

    # ---- genome
    H("8. CONSENSUS vs S288C REFERENCE (optional: shows the native CEN3 flanks are intact and where the landing-pad inserts sit)")
    if Path(genome_path).exists():
        genome = read_fasta_records(genome_path)
        P(f"reference: {genome_path} ({len(genome)} records)")
        for (s, c), m in cons.items():
            res = genome_blocks(m["seq"], genome)
            if not res: P(f"{s}{c}: no seed match in reference"); continue
            chrom, strand, blocks = res
            P(f"{s}{c}: maps to '{chrom[:60]}' ({'same' if strand=='+' else 'reverse'} strand as consensus)")
            P("     consensus bp      reference bp        len  mismatches")
            for b in blocks: P(f"     {b[0]:>5}-{b[1]:<8}   {b[2]:>7}-{b[3]:<9} {b[4]:>5}  {b[5]}")
    else:
        P(f"reference not found at {genome_path}; skip (use --genome path/to/S288C.fasta)")

    # ---- outputs
    with open(OUT_DIR / "consensus_sequences.fasta", "w") as fh:
        for (s, c), m in cons.items():
            fh.write(f">{s}{c}_{SAMPLES[s].replace(' ', '_')}_consensus_{len(m['seq'])}bp\n{m['seq']}\n")
    H("9. CONSENSUS SEQUENCES (+ strand of the diagnostic amplicon)")
    for (s, c), m in cons.items(): P(f">{s}{c} {SAMPLES[s]} ({len(m['seq'])} bp)\n{m['seq']}")

    H("10. PASS / CHECK SUMMARY")
    allpass = True
    for s in SAMPLES:
        notes, ok = [], True
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: ok = False; notes.append(f"{c}: missing"); continue
            if m["overlap"] < 50 or m["agree"] / max(1, m["overlap"]) < 0.99: ok = False; notes.append(f"{c}: fw/rv disagree")
            if s in DONORS:
                fwo = DONORS[s][0]
                if not (fwo in m["seq"] or rc(fwo) in m["seq"]): ok = False; notes.append(f"{c}: donor not exact")
                if m["seq"].count(PROTOSPACER) or m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: protospacer still present")
            else:
                if not m["seq"].count(PROTOSPACER) + m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: landing-pad protospacer absent")
        P(f"{s} {SAMPLES[s]}: {'PASS' if ok else 'CHECK'}  {'; '.join(notes)}")
        allpass &= ok
    P("overall:", "all samples pass the automated checks (still eyeball the chromatogram PNGs)" if allpass else "at least one sample needs attention, see sections above")

    (OUT_DIR / "report.txt").write_text(_buf.getvalue())
    print(f"\nSaved to {OUT_DIR}: report.txt, consensus_sequences.fasta, per_read_QC.csv, chromatograms/*.png")
    print("Paste the printed report (or report.txt) back to finalise the Methods/Results text.")

if __name__ == "__main__":
    main()
    "36": ("GGTATGGTGCACTCTCAGTACAATCTCGACCGCGGGTCACATGATTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACAATCATGTGACCCGCGGTCGAGATTGTACTGAGAGTGCACCATACC"),
    "38": ("GAAAAGCTGTGGTATGGTGCACTCTCAGTACAATCTCGACCGCGGTGTATTTGATTTCCGAAAGTTAAAACCGCGGTCGCGACGGATCCCCGGGTTAATT",
           "AATTAACCCGGGGATCCGTCGCGACCGCGGTTTTAACTTTCGGAAATCAAATACACCGCGGTCGAGATTGTACTGAGAGTGCACCATACCACAGCTTTTC"),
}
MIN_Q = 20            # base quality threshold for "good" bases
MIXED_RATIO = 0.25    # secondary / primary peak height that counts as a mixed (heterogeneous) peak
JUNCTION_HALF_WIDTH = 25   # bp either side of the edit junction examined for quality / mixed peaks

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
rc = lambda s: s.translate(COMP)[::-1]

# ----------------------------------------------------------------------------- output helper
_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); _buf.write(s + "\n")
def H(title):
    P("\n" + "=" * 100); P(title); P("=" * 100)

# ----------------------------------------------------------------------------- alignment helpers
def make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1, mode="global", end_gaps=True):
    a = Align.PairwiseAligner()
    a.mode = mode
    a.match_score, a.mismatch_score = match, mismatch
    a.open_internal_gap_score, a.extend_internal_gap_score = gap_open, gap_ext
    if mode == "global" and end_gaps:
        a.end_gap_score = 0                     # semi-global: overhanging ends are free
    a.wildcard = "N"
    return a

def build_columns(aln, la, lb):
    cols, ia, ib = [], 0, 0
    A, B = aln.aligned
    for (as_, ae), (bs, be) in zip(A, B):
        while ia < as_: cols.append((ia, None)); ia += 1
        while ib < bs: cols.append((None, ib)); ib += 1
        for k in range(ae - as_): cols.append((as_ + k, bs + k))
        ia, ib = ae, be
    while ia < la: cols.append((ia, None)); ia += 1
    while ib < lb: cols.append((None, ib)); ib += 1
    return cols

def diff(ref, qry, gap_open=-5, gap_ext=-0.1):
    """Semi-global alignment of qry vs ref. Returns mismatches, deletions (in qry vs ref), insertions, identity."""
    al = make_aligner(match=1, mismatch=-2, gap_open=gap_open, gap_ext=gap_ext)
    aln = al.align(ref, qry)[0]
    A, B = aln.aligned
    mism, dels, ins, aligned_cols, same = [], [], [], 0, 0
    for (as_, ae), (bs, be) in zip(A, B):
        for k in range(ae - as_):
            aligned_cols += 1
            if ref[as_ + k] == qry[bs + k]: same += 1
            else: mism.append((as_ + k, qry[bs + k], ref[as_ + k]))     # (ref idx, qry base, ref base)
    for i in range(len(A) - 1):
        rg = A[i + 1][0] - A[i][1]; qg = B[i + 1][0] - B[i][1]
        if rg > 0: dels.append((int(A[i][1]), int(A[i + 1][0]), ref[A[i][1]:A[i + 1][0]], int(B[i][1])))
        if qg > 0: ins.append((int(B[i][1]), int(B[i + 1][0]), qry[B[i][1]:B[i + 1][0]]))
    return dict(mism=mism, dels=dels, ins=ins, cols=aligned_cols, identity=(same / aligned_cols if aligned_cols else 0),
                ref_span=(int(A[0][0]), int(A[-1][1])) if len(A) else (0, 0),
                qry_span=(int(B[0][0]), int(B[-1][1])) if len(B) else (0, 0))

# ----------------------------------------------------------------------------- read loading / QC
def mott_trim(qual, cutoff=0.05):
    best = cur = 0.0; bs = be = cs = 0
    for i, q in enumerate(qual):
        cur += cutoff - 10 ** (-q / 10)
        if cur <= 0: cur, cs = 0.0, i + 1
        elif cur > best: best, bs, be = cur, cs, i + 1
    return bs, be

class Read:
    pass

def load_read(path):
    r = Read()
    r.path = Path(path)
    m = re.match(r"^(\d+)([a-z])_CENAmplify(Fw|Rv)_([A-H]\d\d)\.ab1$", r.path.name)
    r.sample, r.colony, r.dir, r.well = m.groups() if m else (None, None, None, None)
    rec = SeqIO.read(str(path), "abi")
    r.seq_orig = str(rec.seq).upper()
    r.qual_orig = list(rec.letter_annotations["phred_quality"])
    raw = rec.annotations.get("abif_raw", {})
    r.has_trace = all(k in raw for k in ("PLOC2", "FWO_1", "DATA9", "DATA10", "DATA11", "DATA12"))
    n = len(r.seq_orig)
    r.ratio_orig = np.full(n, np.nan)
    if r.has_trace:
        fwo = raw["FWO_1"]; fwo = fwo.decode() if isinstance(fwo, bytes) else str(fwo)
        r.fwo = fwo
        r.chan = {fwo[k]: np.asarray(raw[f"DATA{9 + k}"], dtype=float) for k in range(4)}
        r.ploc = np.asarray(raw["PLOC2"], dtype=int)
        if len(r.ploc) < n: r.has_trace = False
        else:
            for i in range(n):
                b = r.seq_orig[i]
                if b not in r.chan: continue
                lo, hi = max(0, r.ploc[i] - 2), r.ploc[i] + 3
                h = {k: v[lo:hi].max() for k, v in r.chan.items()}
                top = h[b]
                if top > 0: r.ratio_orig[i] = max(v for k, v in h.items() if k != b) / top
    # orient everything to the amplicon + strand (reverse reads are reverse-complemented)
    if r.dir == "Rv":
        r.seq, r.qual, r.ratio = rc(r.seq_orig), r.qual_orig[::-1], r.ratio_orig[::-1]
    else:
        r.seq, r.qual, r.ratio = r.seq_orig, r.qual_orig, r.ratio_orig
    r.ts, r.te = mott_trim(r.qual)
    r.seqfile = r.path.with_suffix(".seq")
    return r

def orient_to_orig(r, i):
    return i if r.dir != "Rv" else len(r.seq_orig) - 1 - i

def seqfile_check(r):
    if not r.seqfile.exists(): return "MISSING .seq"
    txt = "".join(l.strip() for l in r.seqfile.read_text(errors="ignore").splitlines() if not l.startswith(">"))
    txt = re.sub(r"[^ACGTNacgtn]", "", txt).upper()
    if txt == r.seq_orig: return "identical to ab1"
    if txt and txt in r.seq_orig: return "substring of ab1 (trimmed)"
    if txt and r.seq_orig in txt: return "ab1 is substring of .seq"
    d = diff(r.seq_orig, txt) if txt else None
    return f"differs (identity {d['identity']:.3f} over {d['cols']} bp)" if d else "empty .seq"

def read_stats(r):
    q = r.qual[r.ts:r.te]
    s = dict(sample=r.sample, colony=r.colony, dir=r.dir, well=r.well, file=r.path.name, raw_len=len(r.seq),
             trim_start=r.ts + 1, trim_end=r.te, trim_len=r.te - r.ts,
             mean_q=round(statistics.mean(q), 1) if q else 0,
             pct_q20=round(100 * sum(x >= 20 for x in q) / len(q), 1) if q else 0,
             pct_q30=round(100 * sum(x >= 30 for x in q) / len(q), 1) if q else 0,
             n_calls=r.seq[r.ts:r.te].count("N"),
             mixed_peaks=int(np.nansum(r.ratio[r.ts:r.te] >= MIXED_RATIO)) if r.has_trace else "NA",
             seq_file=seqfile_check(r))
    return s

# ----------------------------------------------------------------------------- consensus
def merge_pair(fw, rv):
    """Merge the trimmed forward read and trimmed (reverse-complemented) reverse read into a colony consensus."""
    A, QA = fw.seq[fw.ts:fw.te], fw.qual[fw.ts:fw.te]
    B, QB = rv.seq[rv.ts:rv.te], rv.qual[rv.ts:rv.te]
    if not A or not B:        # one read failed quality trimming entirely: use the other alone
        only, Q, src_fw = (A, QA, True) if A else (B, QB, False)
        n = len(only)
        return dict(seq=only, srcA=list(range(fw.ts, fw.ts + n)) if src_fw else [None] * n,
                    srcB=[None] * n if src_fw else list(range(rv.ts, rv.ts + n)), conflicts=[], overlap=0, agree=0,
                    internal_gaps=0, nA=len(A), nB=len(B), double_frac=0.0)
    aln = make_aligner(match=2, mismatch=-3, gap_open=-6, gap_ext=-1).align(A, B)[0]
    cols = build_columns(aln, len(A), len(B))
    seq, srcA, srcB, conflicts, both, agree = [], [], [], [], 0, 0
    for (i, j) in cols:
        if i is not None and j is not None:
            both += 1
            if A[i] == B[j]: base = A[i]; agree += 1
            else:
                conflicts.append(dict(cons_idx=len(seq), fw=(A[i], QA[i]), rv=(B[j], QB[j])))
                base = (A[i] if QA[i] > QB[j] else B[j]) if abs(QA[i] - QB[j]) >= 10 else "N"
        elif i is not None: base = A[i]
        else: base = B[j]
        seq.append(base)
        srcA.append(None if i is None else i + fw.ts)       # index in oriented full read
        srcB.append(None if j is None else j + rv.ts)
    idx_both = [k for k, (i, j) in enumerate(cols) if i is not None and j is not None]
    internal_gaps = 0
    if idx_both:
        internal_gaps = sum(1 for k in range(idx_both[0], idx_both[-1] + 1) if cols[k][0] is None or cols[k][1] is None)
    return dict(seq="".join(seq), srcA=srcA, srcB=srcB, conflicts=conflicts, overlap=both, agree=agree,
                internal_gaps=internal_gaps, nA=len(A), nB=len(B), double_frac=(both / len(seq) if seq else 0))

def window_stats(read, src, center, half=JUNCTION_HALF_WIDTH):
    idxs = [src[k] for k in range(max(0, center - half), min(len(src), center + half + 1)) if src[k] is not None]
    if not idxs: return dict(n=0, minq=None, mixed=None)
    mixed = int(sum(read.ratio[i] >= MIXED_RATIO for i in idxs if not np.isnan(read.ratio[i]))) if read.has_trace else None
    return dict(n=len(idxs), minq=min(read.qual[i] for i in idxs), mixed=mixed)

# ----------------------------------------------------------------------------- genome check (optional)
def read_fasta_records(path):
    recs, name, buf = {}, None, []
    for line in open(path):
        if line.startswith(">"):
            if name: recs[name] = "".join(buf).upper()
            name, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if name: recs[name] = "".join(buf).upper()
    return recs

def genome_blocks(cons, genome):
    """Seed with exact 20-mers, then local-align to the best window. Returns (chrom, strand, blocks) or None."""
    hits = Counter()
    for strand, q in (("+", cons), ("-", rc(cons))):
        for off in range(0, max(1, len(q) - 20), 4):
            k = q[off:off + 20]
            if "N" in k: continue
            for chrom, s in genome.items():
                p = s.find(k)
                while p != -1 and hits[(chrom, strand, p - off)] < 50:
                    hits[(chrom, strand, p - off)] += 1
                    p = s.find(k, p + 1)
    if not hits: return None
    (chrom, strand, diag), _ = max(hits.items(), key=lambda kv: kv[1])
    q = cons if strand == "+" else rc(cons)
    lo = max(0, diag - 300); hi = min(len(genome[chrom]), diag + len(q) + 300)
    window = genome[chrom][lo:hi]
    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.2, mode="local")
    aln = al.align(window, q)[0]
    blocks = []
    for (gs, ge), (qs, qe) in zip(*aln.aligned):
        mm = sum(window[gs + k] != q[qs + k] for k in range(ge - gs))
        blocks.append((int(qs) + 1, int(qe), int(gs) + lo + 1, int(ge) + lo, int(ge - gs), mm))
    return chrom, strand, blocks

# ----------------------------------------------------------------------------- plotting
def plot_sample_traces(sample, entries, outpath):
    """entries: list of (label, read, center_oriented_idx). Saves one stacked PNG per sample (supplement figure)."""
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    colors = {"A": "#2ca02c", "C": "#1f77b4", "G": "#222222", "T": "#d62728"}
    entries = [e for e in entries if e[1].has_trace and e[2] is not None]
    if not entries: return False
    fig, axes = plt.subplots(len(entries), 1, figsize=(11, 2.3 * len(entries)))
    axes = np.atleast_1d(axes)
    for ax, (label, r, c) in zip(axes, entries):
        co = orient_to_orig(r, c)
        lo, hi = max(0, co - 30), min(len(r.seq_orig) - 1, co + 30)
        x0, x1 = r.ploc[lo] - 6, r.ploc[hi] + 6
        xs = np.arange(x0, x1)
        for b, v in r.chan.items():
            ax.plot(xs, v[x0:x1], color=colors.get(b, "grey"), lw=0.9)
        top = max(r.chan[b][x0:x1].max() for b in r.chan)
        for i in range(lo, hi + 1):
            ax.text(r.ploc[i], top * 1.04, r.seq_orig[i], ha="center", va="bottom", fontsize=6.5,
                    color=colors.get(r.seq_orig[i], "grey"), fontweight="bold" if i == co else "normal")
        ax.axvline(r.ploc[co], color="grey", ls=":", lw=0.8)
        ax.set_title(f"{label}  ({'reverse read, shown 5'+chr(39)+'->3'+chr(39)+' in read direction' if r.dir=='Rv' else 'forward read'})", fontsize=8, loc="left")
        ax.set_yticks([]); ax.set_xticks([]); ax.set_ylim(0, top * 1.25)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    fig.suptitle(f"{SAMPLES[sample]}: chromatograms around the edit junction (dotted line)", fontsize=10)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)
    return True

# ----------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    genome_path = DEFAULT_GENOME
    if "--genome" in sys.argv:
        genome_path = sys.argv[sys.argv.index("--genome") + 1]
        args = [a for a in args if a != genome_path]
    root = Path(args[0]) if args else Path(DEFAULT_DIR)
    if not root.exists(): sys.exit(f"Folder not found: {root}")
    files = sorted(root.rglob("*.ab1"))
    if not files and root.parent.exists(): files = sorted(root.parent.rglob("*.ab1"))
    OUT_DIR.mkdir(exist_ok=True); (OUT_DIR / "chromatograms").mkdir(exist_ok=True)

    H("0. RUN INFO")
    import Bio
    P(f"folder: {root}\nab1 files found: {len(files)}   python {sys.version.split()[0]}   biopython {Bio.__version__}")

    # ---- inventory
    H("1. FILE INVENTORY (expect 3 samples x 2 colonies x 2 directions = 12 ab1 + 12 seq)")
    reads = {}
    for f in files:
        try: r = load_read(f)
        except Exception as e: P(f"  !! could not read {f.name}: {e}"); continue
        if r.sample is None: P(f"  !! unrecognised filename pattern: {f.name}"); continue
        reads[(r.sample, r.colony, r.dir)] = r
    missing = [(s, c, d) for s in SAMPLES for c in COLONIES for d in ("Fw", "Rv") if (s, c, d) not in reads]
    P(f"loaded {len(reads)} reads;  missing: {missing if missing else 'none'}")

    # ---- per-read QC
    H("2. PER-READ QUALITY (Mott trimming, error cutoff 0.05; mixed peak = 2nd peak >= %.0f%% of called peak)" % (MIXED_RATIO * 100))
    rows = [read_stats(r) for r in reads.values()]
    rows.sort(key=lambda x: (x["sample"], x["colony"], x["dir"]))
    P(f"{'file':38s}{'raw':>5s}{'trim':>11s}{'len':>5s}{'meanQ':>7s}{'%Q20':>6s}{'%Q30':>6s}{'N':>3s}{'mixed':>6s}  .seq")
    for s in rows:
        P(f"{s['file']:38s}{s['raw_len']:>5}{str(s['trim_start'])+'-'+str(s['trim_end']):>11s}{s['trim_len']:>5}{s['mean_q']:>7}"
          f"{s['pct_q20']:>6}{s['pct_q30']:>6}{s['n_calls']:>3}{str(s['mixed_peaks']):>6}  {s['seq_file']}")
    with open(OUT_DIR / "per_read_QC.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # ---- colony consensus
    H("3. COLONY CONSENSUS (forward read + reverse-complemented reverse read, merged)")
    cons = {}
    for s in SAMPLES:
        for c in COLONIES:
            fw, rv = reads.get((s, c, "Fw")), reads.get((s, c, "Rv"))
            if not (fw and rv): P(f"{s}{c}: cannot merge (missing read)"); continue
            m = merge_pair(fw, rv); m["fw"], m["rv"] = fw, rv
            cons[(s, c)] = m
            ident = 100 * m["agree"] / m["overlap"] if m["overlap"] else 0
            P(f"{s}{c} ({SAMPLES[s]}): consensus {len(m['seq'])} bp | fw {m['nA']} bp + rv {m['nB']} bp trimmed | "
              f"overlap {m['overlap']} bp ({100*m['double_frac']:.0f}% double-covered) | identity in overlap {ident:.2f}% | "
              f"conflicts {len(m['conflicts'])} | indels in overlap {m['internal_gaps']}")
            for cf in m["conflicts"][:8]:
                P(f"     conflict at consensus pos {cf['cons_idx']+1}: fw {cf['fw'][0]} (Q{cf['fw'][1]}) vs rv {cf['rv'][0]} (Q{cf['rv'][1]})")
            if m["overlap"] < 50 or ident < 95:
                P("     !! poor overlap between forward and reverse reads: check orientation / file naming")

    # ---- sequence landmarks
    H("4. LANDMARKS IN EACH CONSENSUS (+/- strand counts)")
    P(f"{'colony':8s}{'len':>5s}  {'protospacer(+/-)':>17s}  {'CDEI motif(+/-)':>16s}  primer-Fw  primer-Rv(rc)  expected-by-paper PCR (bp)")
    for (s, c), m in cons.items():
        q = m["seq"]
        P(f"{s+c:8s}{len(q):>5}  {q.count(PROTOSPACER):>8}/{q.count(rc(PROTOSPACER)):<8}  {q.count(CDEI_MOTIF):>7}/{q.count(rc(CDEI_MOTIF)):<8}"
          f"  {str(PRIMER_FW in q):9s}  {str(rc(PRIMER_RV) in q):12s}  {EXPECTED_PCR_BP[s]}")
    P("interpretation: protospacer present in 35 (landing pads intact), absent in 36/38 (target sites destroyed, no re-cutting);")
    P("CDEI motif present in 35 and 36 (CDEI retained), absent in 38 (CDEI deleted). Reads start after the primers, so primer sites are usually not in the consensus.")

    # ---- agreement between colonies and with WT
    H("5. COLONY a vs b, AND EDITED vs WT-LANDING-PAD (size of deletion, mismatches)")
    wt = cons.get(("35", "a"))
    junction = {}
    for s in SAMPLES:
        a, b = cons.get((s, "a")), cons.get((s, "b"))
        if a and b:
            d = diff(a["seq"], b["seq"])
            P(f"{s}a vs {s}b: {d['cols']} aligned bp, identity {100*d['identity']:.2f}%, mismatches {len(d['mism'])}, "
              f"indels {len(d['dels'])+len(d['ins'])}  (lengths {len(a['seq'])} vs {len(b['seq'])})")
            for mm in d["mism"][:6]: P(f"     mismatch at {s}a pos {mm[0]+1}: {s}a={mm[2]} {s}b={mm[1]}")
    if wt:
        for s in ("36", "38"):
            for c in COLONIES:
                m = cons.get((s, c))
                if not m: continue
                d = diff(wt["seq"], m["seq"])
                bigdel = [x for x in d["dels"] if x[1] - x[0] >= 20]
                exp = EXPECTED_PCR_BP["35"] - EXPECTED_PCR_BP[s]
                P(f"\n{s}{c} vs 35a: identity over aligned bp {100*d['identity']:.2f}% ({d['cols']} bp), mismatches {len(d['mism'])}, "
                  f"deletions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['dels']]}, insertions {[(x[0]+1, x[1], x[1]-x[0]) for x in d['ins']]}")
                P(f"   length difference 35a - {s}{c} = {len(wt['seq'])-len(m['seq'])} bp  (paper gel implies {exp} bp)")
                for x in bigdel:
                    P(f"   deleted WT sequence (35a pos {x[0]+1}-{x[1]}, {x[1]-x[0]} bp): {x[2]}")
                    junction[(s, c)] = x[3]          # junction index in the edited consensus
                for mm in d["mism"][:10]: P(f"   mismatch at 35a pos {mm[0]+1}: edited={mm[1]} WT={mm[2]}")
                if not bigdel: P("   !! no deletion >= 20 bp found relative to WT")

    # ---- donor check
    H("6. DONOR (repair template, Table S4) vs CONSENSUS: is the intended edit present exactly?")
    for s, (fwo, rvo) in DONORS.items():
        P(f"{s} donor: Fw oligo {len(fwo)} nt; Rv oligo is reverse complement of Fw: {rc(rvo) == fwo}")
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: continue
            q = m["seq"]
            if fwo in q: P(f"   {s}{c}: donor found EXACTLY (forward) at consensus pos {q.index(fwo)+1}-{q.index(fwo)+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            elif rc(fwo) in q: P(f"   {s}{c}: donor found EXACTLY (reverse-complement) at consensus pos {q.index(rc(fwo))+1}-{q.index(rc(fwo))+len(fwo)}  -> 100% identity over {len(fwo)} nt")
            else:
                best = None
                for strand, d in (("+", fwo), ("-", rc(fwo))):
                    al = make_aligner(match=1, mismatch=-2, gap_open=-4, gap_ext=-0.5, mode="local")
                    aln = al.align(q, d)[0]
                    if best is None or aln.score > best[0].score: best = (aln, strand, d)
                aln, strand, d = best
                cov = sum(int(e - s_) for s_, e in aln.aligned[1])
                P(f"   {s}{c}: donor NOT exact. best local alignment ({strand}) covers {cov}/{len(fwo)} nt; score {aln.score}")
                dd = diff(q, d)
                for mm in dd["mism"][:10]: P(f"        mismatch donor pos {mm[0]+1}: donor={mm[1]} consensus={mm[2]}")
                P("        (if the donor extends beyond the read coverage the missing ends are not errors; inspect the chromatogram)")

    # ---- junction quality
    H(f"7. QUALITY AND MIXED PEAKS +/-{JUNCTION_HALF_WIDTH} bp AROUND THE EDIT JUNCTION (WT: around CDEI motif)")
    P(f"{'colony':8s}{'read':5s}{'bases':>6s}{'minQ':>6s}{'mixed peaks':>12s}")
    plot_entries = {s: [] for s in SAMPLES}
    for (s, c), m in cons.items():
        if s == "35":
            k = m["seq"].find(CDEI_MOTIF); center = k if k >= 0 else len(m["seq"]) // 2
        else:
            center = junction.get((s, c))
        if center is None: P(f"{s}{c}: junction not located"); continue
        for tag, rd, src in (("Fw", m["fw"], m["srcA"]), ("Rv", m["rv"], m["srcB"])):
            ws = window_stats(rd, src, center)
            P(f"{s+c:8s}{tag:5s}{ws['n']:>6}{str(ws['minq']):>6}{str(ws['mixed']):>12}")
            ci = next((src[k] for k in sorted(range(len(src)), key=lambda t: abs(t - center)) if src[k] is not None), None)
            plot_entries[s].append((f"{s}{c} {tag}  {rd.path.name}", rd, ci))
    for s in SAMPLES:
        if plot_entries[s] and plot_sample_traces(s, plot_entries[s], OUT_DIR / "chromatograms" / f"sample{s}_junction_chromatograms.png"):
            P(f"saved chromatogram figure: {OUT_DIR/'chromatograms'/('sample'+s+'_junction_chromatograms.png')}")

    # ---- genome
    H("8. CONSENSUS vs S288C REFERENCE (optional: shows the native CEN3 flanks are intact and where the landing-pad inserts sit)")
    if Path(genome_path).exists():
        genome = read_fasta_records(genome_path)
        P(f"reference: {genome_path} ({len(genome)} records)")
        for (s, c), m in cons.items():
            res = genome_blocks(m["seq"], genome)
            if not res: P(f"{s}{c}: no seed match in reference"); continue
            chrom, strand, blocks = res
            P(f"{s}{c}: maps to '{chrom[:60]}' ({'same' if strand=='+' else 'reverse'} strand as consensus)")
            P("     consensus bp      reference bp        len  mismatches")
            for b in blocks: P(f"     {b[0]:>5}-{b[1]:<8}   {b[2]:>7}-{b[3]:<9} {b[4]:>5}  {b[5]}")
    else:
        P(f"reference not found at {genome_path}; skip (use --genome path/to/S288C.fasta)")

    # ---- outputs
    with open(OUT_DIR / "consensus_sequences.fasta", "w") as fh:
        for (s, c), m in cons.items():
            fh.write(f">{s}{c}_{SAMPLES[s].replace(' ', '_')}_consensus_{len(m['seq'])}bp\n{m['seq']}\n")
    H("9. CONSENSUS SEQUENCES (+ strand of the diagnostic amplicon)")
    for (s, c), m in cons.items(): P(f">{s}{c} {SAMPLES[s]} ({len(m['seq'])} bp)\n{m['seq']}")

    H("10. PASS / CHECK SUMMARY")
    allpass = True
    for s in SAMPLES:
        notes, ok = [], True
        for c in COLONIES:
            m = cons.get((s, c))
            if not m: ok = False; notes.append(f"{c}: missing"); continue
            if m["overlap"] < 50 or m["agree"] / max(1, m["overlap"]) < 0.99: ok = False; notes.append(f"{c}: fw/rv disagree")
            if s in DONORS:
                fwo = DONORS[s][0]
                if not (fwo in m["seq"] or rc(fwo) in m["seq"]): ok = False; notes.append(f"{c}: donor not exact")
                if m["seq"].count(PROTOSPACER) or m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: protospacer still present")
            else:
                if not m["seq"].count(PROTOSPACER) + m["seq"].count(rc(PROTOSPACER)): ok = False; notes.append(f"{c}: landing-pad protospacer absent")
        P(f"{s} {SAMPLES[s]}: {'PASS' if ok else 'CHECK'}  {'; '.join(notes)}")
        allpass &= ok
    P("overall:", "all samples pass the automated checks (still eyeball the chromatogram PNGs)" if allpass else "at least one sample needs attention, see sections above")

    (OUT_DIR / "report.txt").write_text(_buf.getvalue())
    print(f"\nSaved to {OUT_DIR}: report.txt, consensus_sequences.fasta, per_read_QC.csv, chromatograms/*.png")
    print("Paste the printed report (or report.txt) back to finalise the Methods/Results text.")

if __name__ == "__main__":
    main()
