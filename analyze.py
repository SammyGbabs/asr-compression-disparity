"""
Analysis for the quantization-disparity grid.
python analyze.py --res results --out analysis

Outputs
  summary.csv      per (backend, model, quant, lang): N, WER, CER, CER_nodiac, halluc, empty, weight_mb, RTF
  deltas.csv       per config vs its full-precision baseline: dWER, dCER (+95% paired-bootstrap CI), relative dCER
  fig_heatmap_*.png  dCER by language x quant, per model
  fig_pareto.png     CER vs weight memory, one panel per language (the "compress big vs train small" question)
  fig_hours.png      relative degradation vs Whisper training hours (fill HOURS below from the Whisper paper)
"""
import argparse, glob, json, os, re, unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

BASELINE = {"ct2": "float16", "hf": "fp16"}
# Whisper training hours per language: copy from Radford et al. (2022), Appendix E. Leave None if unsure.
HOURS = {"en_us": None, "fr_fr": None, "af_za": None, "sw_ke": None, "ha_ng": None,
         "yo_ng": None, "so_so": None, "sn_zw": None, "am_et": None, "ln_cd": None}

try:
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    _norm = BasicTextNormalizer()  # keeps diacritics by default (matters for Yoruba tone marks)
except Exception:
    _norm = None


def norm(s):
    if _norm is not None:
        s = _norm(s)
    else:
        s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(s.split())


def strip_diac(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def looped(words, n=3, k=4):
    """True if any n-gram repeats >= k times (Whisper-style repetition loop)."""
    if len(words) < n * k:
        return False
    c = defaultdict(int)
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n]); c[g] += 1
        if c[g] >= k:
            return True
    return False


def utt_stats(ref, hyp):
    r, h = norm(ref), norm(hyp)
    rw, hw = r.split(), h.split()
    rd, hd = strip_diac(r), strip_diac(h)
    return {
        "we": Levenshtein.distance(rw, hw), "wn": len(rw),
        "ce": Levenshtein.distance(r, h), "cn": len(r),
        "cde": Levenshtein.distance(rd, hd), "cdn": len(rd),
        "halluc": int(len(hw) > 2 * max(len(rw), 1) + 5 or looped(hw)),
        "empty": int(len(hw) == 0),
    }


def load(res):
    rows = []
    for f in glob.glob(os.path.join(res, "*.jsonl")):
        backend, model, quant, lang = os.path.basename(f)[:-6].split("__")
        for line in open(f):
            d = json.loads(line)
            if not norm(d["ref"]):
                continue
            rows.append({"backend": backend, "model": model, "quant": quant, "lang": lang,
                         "id": d["id"], **utt_stats(d["ref"], d["hyp"])})
    meta = {}
    for f in glob.glob(os.path.join(res, "*__meta.json")):
        m = json.load(open(f)); meta[(m["backend"], m["model"], m["quant"])] = m
    return pd.DataFrame(rows), meta


def boot_delta(a, b, num, den, B=1000, seed=0):
    """Paired bootstrap CI for corpus-level rate(b) - rate(a); a, b aligned by utterance."""
    rng = np.random.default_rng(seed)
    n = len(a); idx = rng.integers(0, n, size=(B, n))
    ra = a[num].values[idx].sum(1) / a[den].values[idx].sum(1)
    rb = b[num].values[idx].sum(1) / b[den].values[idx].sum(1)
    d = rb - ra
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df, meta = load(a.res)
    if df.empty:
        print("no results"); return
    keys = ["backend", "model", "quant", "lang"]
    g = df.groupby(keys)
    S = g.agg(N=("id", "size"), we=("we", "sum"), wn=("wn", "sum"), ce=("ce", "sum"), cn=("cn", "sum"),
              cde=("cde", "sum"), cdn=("cdn", "sum"), halluc=("halluc", "mean"), empty=("empty", "mean")).reset_index()
    S["WER"] = 100 * S.we / S.wn
    S["CER"] = 100 * S.ce / S.cn
    S["CER_nodiac"] = 100 * S.cde / S.cdn
    S["halluc"] *= 100; S["empty"] *= 100
    S["weight_mb"] = [meta.get((b, m, q), {}).get("weight_mb", np.nan) for b, m, q in zip(S.backend, S.model, S.quant)]
    S["rtf"] = [meta.get((b, m, q), {}).get("rtf", {}).get(l, np.nan) for b, m, q, l in zip(S.backend, S.model, S.quant, S.lang)]
    S.drop(columns=["we", "wn", "ce", "cn", "cde", "cdn"]).round(3).to_csv(f"{a.out}/summary.csv", index=False)

    # deltas vs full-precision baseline of the same model, same utterances
    D = []
    for (b, m, q, l), grp in g:
        base_q = BASELINE[b]
        if q == base_q or (b, m, base_q, l) not in g.groups:
            continue
        base = g.get_group((b, m, base_q, l)).set_index("id")
        cur = grp.set_index("id")
        ids = base.index.intersection(cur.index)
        x, y = base.loc[ids], cur.loc[ids]
        wer0, wer1 = x.we.sum() / x.wn.sum(), y.we.sum() / y.wn.sum()
        cer0, cer1 = x.ce.sum() / x.cn.sum(), y.ce.sum() / y.cn.sum()
        wlo, whi = boot_delta(x, y, "we", "wn")
        clo, chi = boot_delta(x, y, "ce", "cn")
        D.append({"backend": b, "model": m, "quant": q, "lang": l, "N": len(ids),
                  "CER_base": 100 * cer0, "dCER": 100 * (cer1 - cer0), "dCER_lo": 100 * clo, "dCER_hi": 100 * chi,
                  "relCER": 100 * (cer1 - cer0) / max(cer0, 1e-9),
                  "WER_base": 100 * wer0, "dWER": 100 * (wer1 - wer0), "dWER_lo": 100 * wlo, "dWER_hi": 100 * whi,
                  "hours": HOURS.get(l)})
    D = pd.DataFrame(D)
    D.round(3).to_csv(f"{a.out}/deltas.csv", index=False)
    print(S.drop(columns=["we", "wn", "ce", "cn", "cde", "cdn"], errors="ignore").round(2).to_string(index=False))
    if not D.empty:
        print("\n", D.round(2).to_string(index=False))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # heatmaps
    for (b, m), grp in D.groupby(["backend", "model"]) if not D.empty else []:
        P = grp.pivot(index="lang", columns="quant", values="dCER")
        fig, ax = plt.subplots(figsize=(1.2 + 1.1 * P.shape[1], 0.5 + 0.4 * P.shape[0]))
        v = np.nanmax(np.abs(P.values)) or 1
        im = ax.imshow(P.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(P.shape[1]), P.columns, rotation=30); ax.set_yticks(range(P.shape[0]), P.index)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                if not np.isnan(P.values[i, j]):
                    ax.text(j, i, f"{P.values[i, j]:+.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, label="ΔCER (pts) vs full precision"); ax.set_title(f"{b} whisper-{m}")
        fig.tight_layout(); fig.savefig(f"{a.out}/fig_heatmap_{b}_{m}.png", dpi=200); plt.close(fig)
    # pareto: CER vs memory per language
    langs = sorted(S.lang.unique()); nc = min(5, len(langs)); nr = int(np.ceil(len(langs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.8 * nr), squeeze=False)
    for ax, l in zip(axes.flat, langs):
        sub = S[S.lang == l]
        for q, s in sub.groupby(["backend", "quant"]):
            ax.scatter(s.weight_mb, s.CER, s=18, label="/".join(q))
            for _, r in s.iterrows():
                ax.annotate(r.model, (r.weight_mb, r.CER), fontsize=6)
        ax.set_xscale("log"); ax.set_title(l); ax.set_xlabel("weights (MB)"); ax.set_ylabel("CER %")
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[len(langs):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_pareto.png", dpi=200); plt.close(fig)
    # pruning: CER vs sparsity per language, and each language's breaking point
    P = S[(S.backend == "hf") & (S.quant.str.startswith("prune") | (S.quant == "fp16"))].copy()
    if P.quant.str.startswith("prune").any():
        P["sparsity"] = P.quant.map(lambda q: 0 if q == "fp16" else int(q[5:]))
        rows = []
        for m, pm in P.groupby("model"):
            fig, ax = plt.subplots(figsize=(5, 3.6))
            for l, pl in pm.groupby("lang"):
                pl = pl.sort_values("sparsity")
                ax.plot(pl.sparsity, pl.CER, marker="o", ms=3, label=l)
                base = pl[pl.sparsity == 0].CER
                if len(base):
                    b = base.iloc[0]
                    broke = pl[(pl.sparsity > 0) & (pl.CER > b * (1 + a.break_rel / 100))]
                    rows.append({"model": m, "lang": l, "CER_dense": b,
                                 "breaking_sparsity": broke.sparsity.min() if len(broke) else None})
            ax.set_xlabel("sparsity (%)"); ax.set_ylabel("CER %"); ax.set_title(f"whisper-{m} pruning")
            ax.legend(fontsize=6, ncol=2); fig.tight_layout()
            fig.savefig(f"{a.out}/fig_sparsity_{m}.png", dpi=200); plt.close(fig)
        pd.DataFrame(rows).to_csv(f"{a.out}/breaking_points.csv", index=False)
        print("\nBreaking points (first sparsity with CER > dense x (1 + break_rel%)):\n", pd.DataFrame(rows).to_string(index=False))
    # degradation vs training hours
    if not D.empty and D.hours.notna().any():
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        for (b, m, q), s in D[D.hours.notna()].groupby(["backend", "model", "quant"]):
            ax.scatter(s.hours, s.relCER, s=14, label=f"{m}/{q}")
        ax.set_xscale("log"); ax.set_xlabel("Whisper training hours"); ax.set_ylabel("relative ΔCER (%)")
        ax.legend(fontsize=5); fig.tight_layout(); fig.savefig(f"{a.out}/fig_hours.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--res", default="results")
    p.add_argument("--out", default="analysis")
    p.add_argument("--break_rel", type=float, default=25, help="relative CER rise (%%) that counts as 'broken'")
    main(p.parse_args())