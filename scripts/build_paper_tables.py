#!/usr/bin/env python3
"""Render the paper tables and figure sources from the handoff manifests (CPU, no model).

Every table is written twice under ``artifacts/tables/``: ``<name>.md`` for
reading and ``<name>.tex`` to paste into the paper. A table whose manifest is
missing is skipped, so the script can be re-run as results arrive.

    python scripts/build_paper_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "artifacts" / "manifests"
OUT = ROOT / "artifacts" / "tables"
PAPER_FIGURES = ROOT / "paper" / "figures"
DIRS = (
    ("qwen3_8b_base_to_llama31_8b", "Qwen→Llama"),
    ("llama31_8b_to_qwen3_8b_base", "Llama→Qwen"),
)
DATASETS = (("fineweb_dev_full", "FineWeb-Edu dev"), ("wikitext2_full", "WikiText-2"))


def _load(name: str) -> Any | None:
    p = MAN / name
    return json.loads(p.read_text()) if p.exists() else None


def _f(x: float | None, nd: int = 2) -> str:
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def _ci(x: list[float] | None, nd: int = 2) -> str:
    return "" if not x else f" [{x[0]:.{nd}f}, {x[1]:.{nd}f}]"


def write(name: str, title: str, headers: list[str], rows: list[list[str]], note: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    md = [f"**{title}**", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if note:
        md += ["", note]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")

    def esc(s: str) -> str:
        for a, b in (
            ("→", r"$\to$"),
            ("–", "--"),
            ("%", r"\%"),
            ("_", r"\_"),
            ("−", "$-$"),
            ("Δ", r"$\Delta$"),
        ):
            s = s.replace(a, b)
        return s

    tex = [
        r"\begin{table}[t]\centering\small",
        r"\begin{tabular}{" + "l" * len(headers) + "}",
        r"\toprule",
        " & ".join(esc(h) for h in headers) + r" \\",
        r"\midrule",
        *[" & ".join(esc(c) for c in r) + r" \\" for r in rows],
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{" + esc(title + (" " + note if note else "")) + "}",
        r"\label{tab:" + name.replace("_", "-") + "}",
        r"\end{table}",
    ]
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print(f"wrote {name}")


def one_token() -> None:
    rows = []
    for fname, split in (
        ("handoff_eval_fineweb_dev_cut_full.json", "dev"),
        ("handoff_eval_fineweb_test_cut_full.json", "test"),
    ):
        s = _load(fname)
        if not s:
            continue
        for key, label in DIRS:
            t = s["directions"][key]["real"]["by_window"]["1-1"]
            st, mt = t["kvport_stored"], t["kvport"]
            rows.append(
                [
                    label,
                    split,
                    str(mt["n"]),
                    _f(t["nll_cold"]),
                    _f(t["nll_native"]),
                    _f(st["nll"]),
                    _f(st["recovery_pooled"]) + _ci(st["recovery_pooled_ci95"]),
                    _f(mt["nll"]),
                    _f(mt["recovery_pooled"]) + _ci(mt["recovery_pooled_ci95"]),
                    _f(mt["recovery_mean_of_ratios"]),
                    _f(mt["recovery_median_of_ratios"]),
                ]
            )
    if rows:
        write(
            "one_token",
            "One-token probe at a 1022-token prefix: stored-capture geometry vs matched "
            "source coverage",
            [
                "Direction",
                "split",
                "n",
                "cold",
                "re-prefill",
                "KVPort stored (NLL)",
                "recovery stored",
                "KVPort matched (NLL)",
                "recovery matched",
                "mean of ratios",
                "median of ratios",
            ],
            rows,
            "NLL in nats. Recovery is pooled (ratio of means) with a 95% document bootstrap. "
            "Stored = source cache cropped to 1024 tokens, the earlier evaluation geometry; matched = "
            "source cache covers the receiver prefix.",
        )


def continuation() -> None:
    for tag, ds in DATASETS:
        s = _load(f"handoff_eval_{tag}.json")
        if not s:
            continue
        for ref, ref_label in (("real", "real document text"), ("greedy", "native greedy text")):
            rows = []
            for key, label in DIRS:
                d = s["directions"][key][ref]
                for w, t in d["by_window"].items():
                    k = t["kvport"]
                    st = t.get("kvport_stored")
                    rows.append(
                        [
                            label,
                            w,
                            str(k["n"]),
                            _f(t["nll_native"]),
                            _f(k["nll"]),
                            _f(t["nll_cold"]),
                            _f(k["recovery_pooled"]) + _ci(k["recovery_pooled_ci95"]),
                            _f(k["dnll_vs_native"]) + _ci(k["dnll_vs_native_ci95"]),
                            _f(k["frac_docs_worse_than_cold"]),
                            _f(st["recovery_pooled"]) if st else "–",
                        ]
                    )
            write(
                f"continuation_{ref}_{tag}",
                f"Teacher-forced NLL by token window after the handoff, scored on {ref_label} "
                f"({ds})",
                [
                    "Direction",
                    "tokens",
                    "n",
                    "native",
                    "KVPort",
                    "cold",
                    "recovery",
                    "ΔNLL vs native",
                    "worse than cold",
                    "recovery (stored)",
                ],
                rows,
                "Windows are disjoint; window 1 is the one-token probe. KVPort uses matched "
                "source coverage; the last column is the stored-capture geometry.",
            )
        rows = []
        for key, label in DIRS:
            d = s["directions"][key]["greedy"]["by_horizon"]
            for h, t in d.items():
                if h == "1":
                    continue
                rows.append(
                    [
                        label,
                        h,
                        _f(t["nll_native"]),
                        _f(t["kvport"]["nll"]),
                        _f(t["nll_cold"]),
                        _f(t["kvport"]["recovery_pooled"])
                        + _ci(t["kvport"]["recovery_pooled_ci95"]),
                        _f(t["kvport_stored"]["recovery_pooled"])
                        + _ci(t["kvport_stored"]["recovery_pooled_ci95"]),
                    ]
                )
        write(
            f"continuation_cumulative_{tag}",
            f"Cumulative recovery over the first h tokens of the native greedy continuation ({ds})",
            [
                "Direction",
                "h",
                "native",
                "KVPort",
                "cold",
                "recovery (matched)",
                "recovery (stored)",
            ],
            rows,
            "Cumulative over the horizon, pooled over documents.",
        )


def overlap() -> None:
    rows = []
    for tag, ds in DATASETS:
        s = _load(f"handoff_eval_{tag}.json")
        if not s:
            continue
        for key, label in DIRS:
            ov = s["directions"][key]["overlap"]
            for arm in ("kvport", "cold"):
                fr = ov["free_run"][arm]
                rows.append(
                    [
                        ds,
                        label,
                        f"{arm} (free-run)",
                        _f(fr["mean"], 1),
                        _f(fr["median"], 0),
                        f"{_f(fr['p25'], 0)}–{_f(fr['p75'], 0)}",
                        _f(fr["survival"].get("8")),
                        _f(fr["survival"].get("16")),
                        _f(fr["match_at"].get("16")),
                        _f(fr["match_at"].get("64")),
                    ]
                )
            for arm in ("native", "selfcache", "kvport", "kvport_stored", "cold"):
                tfm = ov["teacher_forced_margin"].get(arm)
                tf = ov["teacher_forced"].get(arm)
                if not tfm:
                    continue
                rows.append(
                    [
                        ds,
                        label,
                        f"{arm} (teacher-forced)",
                        f"{_f(tf['mean'], 1)} / {_f(tfm['mean'], 1)}",
                        f"{_f(tf['median'], 0)} / {_f(tfm['median'], 0)}",
                        f"{_f(tfm['p25'], 0)}–{_f(tfm['p75'], 0)}",
                        _f(tfm["survival"].get("8")),
                        _f(tfm["survival"].get("16")),
                        "",
                        "",
                    ]
                )
    if rows:
        write(
            "overlap",
            "Tokens matching the native-prefill greedy continuation before the first divergence",
            [
                "Dataset",
                "Direction",
                "arm",
                "mean",
                "median",
                "IQR",
                "≥8 tokens",
                "≥16 tokens",
                "match@16",
                "match@64",
            ],
            rows,
            "Free-run rows compare two greedy decodes. Teacher-forced rows feed the native "
            "continuation and report raw / margin-aware lengths (a miss where native's own "
            "top-2 logit margin is below 1.0 is skipped); IQR and survival are margin-aware. "
            "The native row is the numerical noise ceiling.",
        )


def similarity() -> None:
    rows = []
    for tag, ds in DATASETS:
        s = _load(f"handoff_similarity_{tag}.json")
        if not s:
            continue
        for key, label in DIRS:
            for h, st in s["directions"][key].items():
                c = st.get("cosine") or st["rouge_l"]
                gt = c["vs_ground_truth"]
                rl = st["rouge_l"]["vs_ground_truth"]
                rows.append(
                    [
                        ds,
                        label,
                        h,
                        str(st["n"]),
                        _f(gt["native"]["mean"], 3),
                        _f(gt["kvport"]["mean"], 3),
                        _f(gt["cold"]["mean"], 3),
                        _f(c["vs_ground_truth_shuffled_floor"]["mean"], 3),
                        _f(c["delta_vs_native_on_ground_truth"]["kvport"]["mean"], 3)
                        + _ci(c["delta_vs_native_on_ground_truth"]["kvport"]["ci95"], 3),
                        _f(c["vs_native"]["kvport"]["mean"], 3),
                        _f(c["vs_native"]["cold"]["mean"], 3),
                        f"{_f(rl['native']['mean'], 3)} / {_f(rl['kvport']['mean'], 3)} / "
                        f"{_f(rl['cold']['mean'], 3)}",
                    ]
                )
    if rows:
        write(
            "similarity",
            "Semantic similarity of the free-run continuation to the ground-truth text and to "
            "native",
            [
                "Dataset",
                "Direction",
                "tokens",
                "n",
                "native↔truth",
                "KVPort↔truth",
                "cold↔truth",
                "shuffled floor",
                "Δ KVPort−native",
                "KVPort↔native",
                "cold↔native",
                "ROUGE-L n/K/c",
            ],
            rows,
            "Cosine of BAAI/bge-m3 embeddings unless noted. The shuffled floor pairs each native "
            "continuation with another document's ground truth. Δ is paired with a 95% bootstrap.",
        )


def attribution() -> None:
    arms = (
        ("selfcache", "native K, native V"),
        ("k_only", "mapped K, native V"),
        ("v_only", "native K, mapped V"),
        ("kvport", "mapped K, mapped V"),
        ("bos_native", "mapped, native BOS row"),
        ("rope_srcpos", "RoPE at source index"),
        ("rope_srcfreq", "RoPE with source schedule"),
        ("rope_none", "no RoPE re-application"),
    )
    for fname, tag, ds in (
        ("handoff_eval_fineweb_dev_cut_full.json", "dev_cut", "FineWeb-Edu dev, one-token probe"),
        (
            "handoff_eval_fineweb_test_cut_full.json",
            "test_cut",
            "FineWeb-Edu test, one-token probe",
        ),
        ("handoff_eval_fineweb_dev_full.json", "dev_full", "FineWeb-Edu dev"),
        ("handoff_eval_wikitext2_full.json", "wikitext2", "WikiText-2"),
    ):
        s = _load(fname)
        if not s:
            continue
        windows = list(s["directions"][DIRS[0][0]]["real"]["by_window"])[:3]
        rows = []
        for arm, desc in arms:
            row = [desc]
            for key, _ in DIRS:
                for w in windows:
                    t = s["directions"][key]["real"]["by_window"][w].get(arm)
                    row.append(_f(t["recovery_pooled"]) if t else "–")
            rows.append(row)
        write(
            f"attribution_{tag}",
            f"Recovery on real text when one part of the transplant is replaced ({ds})",
            ["cache"] + [f"{lab} {w}" for _, lab in DIRS for w in windows],
            rows,
            "Columns are token windows after the handoff. Rows 1–4 are the K/V 2×2; "
            "the last three ablate the RoPE correction on the full transplant.",
        )


def latency() -> None:
    s = _load("handoff_latency_full.json")
    if not s:
        return
    n = 0
    rows, qrows = [], []
    for key, label in DIRS:
        for past, e in s["directions"][key].items():
            st = e["stages_ms"]
            other = sum(v for k, v in st.items() if k not in ("map_ms", "bootstrap_ms"))
            n = e["n"]
            rows.append(
                [
                    label,
                    str(int(past) + 1),
                    _f(other, 1),
                    _f(st["map_ms"], 1),
                    _f(st["bootstrap_ms"], 1),
                    _f(e["ttft_ms"], 1),
                    _f(e["cold_ms"], 1),
                    _f(e["speedup"]) + "×",
                    _f(e["cold_sdpa_last_ms"], 1),
                    _f(e["speedup_vs_cold_sdpa_last"]) + "×",
                ]
            )
            q1, q16 = e["quality_nll1"], e["quality_nll16"]
            qrows.append(
                [
                    label,
                    str(int(past) + 1),
                    f"{_f(q1['nll_native'])} / {_f(q1['nll'])} / {_f(q1['nll_cold'])}",
                    _f(q1["recovery_pooled"]) + _ci(q1["recovery_pooled_ci95"]),
                    f"{_f(q16['nll_native'])} / {_f(q16['nll'])} / {_f(q16['nll_cold'])}",
                    _f(q16["recovery_pooled"]) + _ci(q16["recovery_pooled_ci95"]),
                    _f(q16["dnll_vs_native"]) + _ci(q16["dnll_vs_native_ci95"]),
                ]
            )
    write(
        "latency",
        f"Handoff latency at matched context length (H100, median of {n} contexts)",
        [
            "Direction",
            "tokens",
            "other",
            "map",
            "boot.",
            "TTFT",
            "cold, eager",
            "speedup",
            "cold, SDPA",
            "speedup",
        ],
        rows,
        "Times in ms; TTFT is the sum of the stages (other = strip, transport, RoPE, inject). "
        "Cold is a measured receiver prefill of the same tokens: eager attention with logits "
        "at every position, and SDPA attention with last-position logits only. "
        "The source cache is assumed to exist already.",
    )
    write(
        "latency_quality",
        f"Quality of the timed handoff at each length ({n} contexts, real next tokens)",
        [
            "Direction",
            "tokens",
            "NLL@1 native / KVPort / cold",
            "recovery@1",
            "NLL@16 native / KVPort / cold",
            "recovery@16",
            "ΔNLL@16 vs native",
        ],
        qrows,
        "Same handoffs as the latency table (bf16 map). The maps were fit on positions below "
        "1024. Contexts are built so that no document boundary falls near a scored window.",
    )


def hellaswag() -> None:
    s = _load("handoff_hellaswag_full.json")
    if not s:
        return
    rows = []
    for key, label in DIRS:
        e = s["directions"][key]
        rows.append(
            [
                label,
                str(e["n"]),
                _f(e["acc_norm_native"], 3) + _ci(e["acc_norm_native_ci95"], 3),
                _f(e["acc_norm_kvport"], 3) + _ci(e["acc_norm_kvport_ci95"], 3),
                _f(e["acc_norm_cold"], 3) + _ci(e["acc_norm_cold_ci95"], 3),
                _f(e["delta_kvport_minus_native"], 3) + _ci(e["delta_kvport_minus_native_ci95"], 3),
                _f(e["retention_kvport"], 3),
                _f(e["recovery_kvport"]),
                _f(e["agree_with_native_kvport"], 3) + " / " + _f(e["agree_with_native_cold"], 3),
            ]
        )
    write(
        "hellaswag",
        "HellaSwag validation accuracy (acc_norm) of the receiver by context cache",
        [
            "Direction",
            "n",
            "native prefill",
            "KVPort",
            "no context",
            "KVPort − native",
            "retention",
            "gap recovered",
            "same choice as native (KVPort / none)",
        ],
        rows,
        "The cache holds the context minus its last token; each ending is scored as a "
        "continuation and normalised by its length. 95% item bootstrap. Contexts are short "
        f"(median {_f(s['directions'][DIRS[0][0]]['n_ctx_median'], 0)} tokens).",
    )


def boundaries() -> None:
    rows = []
    for fname, geo in (
        ("tokenizer_boundary_stats_matched_dev.json", "matched"),
        ("tokenizer_boundary_stats_stored_dev.json", "stored"),
    ):
        s = _load(fname)
        if not s:
            continue
        for key, label in DIRS:
            d = s["directions"][key]
            u = d["uncovered_tail"]
            rows.append(
                [
                    geo,
                    label,
                    f"{100 * d['exact_endpoint_rate']:.2f}%",
                    _f(d["mean_byte_lag"], 3),
                    _f(d["max_byte_lag"], 0),
                    f"{100 * d['repeated_source_rate']:.2f}%",
                    f"{100 * d['source_dropped_rate']:.2f}%",
                    f"{100 * u['frac_docs']:.0f}%",
                    f"{_f(u['median_rows'], 0)} / {_f(u['mean_rows'], 1)} / {u['max_rows']}",
                ]
            )
    if rows:
        write(
            "boundaries",
            "Tokenizer-boundary statistics on the 100 dev documents, by evaluation geometry",
            [
                "geometry",
                "Direction",
                "exact endpoint",
                "mean lag (bytes)",
                "max lag",
                "repeated source",
                "source never used",
                "docs with uncovered tail",
                "uncovered rows med / mean / max",
            ],
            rows,
            "Stored = calibration captures (both grids cropped to 1024 tokens). Matched = source cut at "
            "the receiver prefix's last byte.",
        )
    s = _load("tokenizer_boundary_stats_stress.json")
    if s:
        rows = []
        for sl, d in s["slices"].items():
            for key, label in DIRS:
                r = d["directions"][key]
                src = key.split("_to_")[0]
                rows.append(
                    [
                        sl,
                        label,
                        str(d["span_errors"]),
                        f"{100 * r['exact_endpoint_rate']:.1f}%",
                        _f(r["max_byte_lag"], 0),
                        f"{100 * r['repeated_source_rate']:.1f}%",
                        f"{100 * d['overlapping_span_rate'][src]:.1f}%",
                        _f(r["tokens_per_doc_source"], 0)
                        + " / "
                        + _f(r["tokens_per_doc_target"], 0),
                    ]
                )
        write(
            "boundaries_stress",
            "Endpoint transport on the stress slices with the real tokenizers (100 prompts per "
            "slice)",
            [
                "slice",
                "Direction",
                "span errors",
                "exact endpoint",
                "max lag (bytes)",
                "repeated source",
                "source tokens sharing bytes",
                "tokens src / tgt",
            ],
            rows,
        )


def coverage_sweep() -> None:
    s = _load("tokenizer_boundary_stats_stored_dev.json")
    if not s:
        return
    rows = []
    for key, label in DIRS:
        for p, v in s["directions"][key].get("length_sweep_by_coverage", {}).items():
            rows.append(
                [
                    label,
                    p,
                    str(v["n_uncovered"]),
                    _f(v["recovery_all"]),
                    _f(v["recovery_covered_docs"]),
                    _f(v["recovery_uncovered_docs"]),
                    _f(v["frac_worse_than_cold_uncovered"]),
                ]
            )
    write(
        "coverage_sweep",
        "Prefix-length sweep split by whether the stored source cache covers the prefix",
        [
            "Direction",
            "prefix",
            "docs uncovered (of 100)",
            "recovery, all",
            "recovery, covered docs",
            "recovery, uncovered docs",
            "uncovered docs worse than cold",
        ],
        rows,
        "Per-document NLLs come from a prefix-length sweep on stored captures; coverage is computed on "
        "CPU from the tokenizers alone.",
    )


def stress() -> None:
    parts = _load("handoff_eval_stress_full_parts.json")
    if not parts:
        return
    rows = []
    for key, label in DIRS:
        blob = next(p["directions"][key] for p in parts if key in p["directions"])
        slices: dict[str, list] = {}
        for r in blob["rows"]:
            slices.setdefault(r["slice"], []).append(r)

        def mean(rs: list, arm: str, w: int) -> float:
            vals = [r["tf"]["real"][arm]["win_nll"][w] for r in rs]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else float("nan")

        for sl, rs in [*slices.items(), ("all slices", blob["rows"])]:
            cells = [label, sl, str(len(rs)), _f(sorted(r["past"] for r in rs)[len(rs) // 2], 0)]
            for w in (0, 1):
                nat, kv, cold = (mean(rs, a, w) for a in ("native", "kvport", "cold"))
                rec = (kv - cold) / (nat - cold) if abs(nat - cold) > 1e-6 else None
                cells += [f"{_f(nat)} / {_f(kv)} / {_f(cold)}", _f(rec)]
            rows.append(cells)
    write(
        "stress",
        "KVPort on the constructed stress prompts (matched coverage, real tokenizers, GPU)",
        [
            "Direction",
            "slice",
            "n",
            "prefix (median)",
            "NLL token 1: native / KVPort / cold",
            "recovery",
            "NLL tokens 2–8: native / KVPort / cold",
            "recovery",
        ],
        rows,
        "The last eight tokens of each prompt are scored. The prompts are short, synthetic and "
        "repetitive, so native prefill predicts most of them almost perfectly.",
    )


COVERAGE_FIG = r"""% recovery vs transplanted prefix length (stored captures, 100 dev docs),
% split by whether the stored 1024-token source cache covers the prefix
% needs: \usepackage{pgfplots}\pgfplotsset{compat=1.18}
\begin{tikzpicture}
\begin{axis}[
  width=0.66\linewidth, height=4.2cm,
  xlabel={transplanted prefix length (receiver tokens)},
  ylabel={suffix-NLL\\recovery}, ylabel style={align=center},
  legend style={draw=none, font=\footnotesize, at={(1.03,0.5)}, anchor=west},
  legend columns=1, legend cell align=left, ymin=-0.1, ymax=1.08, xmin=0, xmax=1040,
]
\addplot[mark=*, thick, blue!70!black] coordinates {@Q_ALL@};
\addlegendentry{Qwen$\rightarrow$Llama, all documents}
\addplot[mark=o, thick, dashed, blue!70!black] coordinates {@Q_COV@};
\addlegendentry{Qwen$\rightarrow$Llama, source covers prefix}
\addplot[mark=x, only marks, thick, blue!70!black] coordinates {@Q_UNC@};
\addlegendentry{Qwen$\rightarrow$Llama, source truncated}
\addplot[mark=square*, thick, red!75!black] coordinates {@L_ALL@};
\addlegendentry{Llama$\rightarrow$Qwen}
\end{axis}
\end{tikzpicture}
"""


def figure_coverage_sweep() -> None:
    """pgfplots source for the length sweep split by source coverage. Not in the paper."""
    s = _load("tokenizer_boundary_stats_stored_dev.json")
    if not s:
        return
    q2l = s["directions"][DIRS[0][0]]["length_sweep_by_coverage"]
    l2q = s["directions"][DIRS[1][0]]["length_sweep_by_coverage"]

    def coords(sweep: dict, key: str) -> str:
        pts = [(p, v[key]) for p, v in sweep.items() if v[key] is not None]
        return " ".join(f"({p},{y:.3f})" for p, y in pts)

    tex = (
        COVERAGE_FIG.replace("@Q_ALL@", coords(q2l, "recovery_all"))
        .replace("@Q_COV@", coords(q2l, "recovery_covered_docs"))
        .replace("@Q_UNC@", coords(q2l, "recovery_uncovered_docs"))
        .replace("@L_ALL@", coords(l2q, "recovery_all"))
    )
    fig = OUT.parent / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    (fig / "fig_coverage_sweep.tex").write_text(tex)
    print("wrote fig_coverage_sweep")


MULTITOKEN_FIG = r"""% (a) KVPort's excess NLL over native prefill by token window, teacher-forced on the real text;
% (b) bge-m3 cosine of the free-run continuation to the real one (FineWeb-Edu dev).
% Error bars: 95% bootstrap CI over documents (KVPort only).
% Generated by scripts/build_paper_tables.py (figure_multitoken); do not edit by hand.
% needs: \usepackage{pgfplots}\usepgfplotslibrary{groupplots}\pgfplotsset{compat=1.18}
\definecolor{colQL}{HTML}{1B9E77}\definecolor{colLQ}{HTML}{D95F02}\definecolor{colAccent}{HTML}{7570B3}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.7cm},
  width=0.5\linewidth, height=3.7cm,
  tick label style={font=\footnotesize}, label style={font=\footnotesize},
  title style={font=\footnotesize\bfseries, yshift=-4pt},
  error bars/error bar style={thin}, error bars/error mark options={rotate=90, mark size=1.5pt, thin},
]
\nextgroupplot[
  title={(a) Teacher-forced: excess NLL over native},
  ymin=0, ymax=1.4, ytick={0,0.5,1},
  xtick={1,...,6}, xticklabels={1,2--16,17--32,33--64,65--128,129--256},
  x tick label style={rotate=30, anchor=north east, inner sep=1pt},
  xlabel={tokens after the handoff}, ylabel={nats per token},
  legend to name=multitokenlegend, legend columns=4,
  legend style={draw=none, font=\footnotesize, /tikz/every even column/.append style={column sep=8pt}},
]
\addlegendimage{colQL, thick}\addlegendentry{Qwen$\rightarrow$Llama}
\addlegendimage{colLQ, thick}\addlegendentry{Llama$\rightarrow$Qwen}
\addlegendimage{black, thick, mark=*, mark size=1.5pt}\addlegendentry{KVPort}
\addlegendimage{black, thick, densely dashed}\addlegendentry{native prefill}
\addplot[colQL, thick, mark=*, mark size=1.5pt, error bars/.cd, y dir=both, y explicit] coordinates {@Q_KV@};
\addplot[colLQ, thick, mark=square*, mark size=1.4pt, error bars/.cd, y dir=both, y explicit] coordinates {@L_KV@};
\nextgroupplot[
  title={(b) Free-running: similarity to the true text},
  xmode=log, log basis x=2, xtick={16,32,64,128,256}, xticklabels={16,32,64,128,256},
  ymin=0.45, ymax=0.75, ytick={0.5,0.6,0.7}, xlabel={generated tokens}, ylabel={cosine (bge-m3)},
]
\addplot[colQL, thick, densely dashed] coordinates {@Q_NAT@};
\addplot[colQL, thick, mark=*, mark size=1.5pt, error bars/.cd, y dir=both, y explicit] coordinates {@Q_SKV@};
\addplot[colLQ, thick, densely dashed] coordinates {@L_NAT@};
\addplot[colLQ, thick, mark=square*, mark size=1.4pt, error bars/.cd, y dir=both, y explicit] coordinates {@L_SKV@};
\end{groupplot}
\node[anchor=south] at ($(group c1r1.north)!0.5!(group c2r1.north) + (0,0.35)$) {\pgfplotslegendfromname{multitokenlegend}};
\end{tikzpicture}
"""


def _with_ci(x: Any, mean: float, ci: list[float]) -> str:
    return f"({x},{mean:.3f}) += (0,{ci[1] - mean:.3f}) -= (0,{mean - ci[0]:.3f})"


def figure_multitoken() -> None:
    """pgfplots source for the multi-token figure (FineWeb-Edu dev, matched coverage)."""
    ev = _load("handoff_eval_fineweb_dev_full.json")
    sim = _load("handoff_similarity_fineweb_dev_full.json")
    if not ev or not sim:
        return
    sub: dict[str, str] = {}
    for (key, _), tag in zip(DIRS, ("Q", "L"), strict=True):
        win = ev["directions"][key]["real"]["by_window"]
        sub[f"@{tag}_KV@"] = " ".join(
            _with_ci(x, t["kvport"]["dnll_vs_native"], t["kvport"]["dnll_vs_native_ci95"])
            for x, t in enumerate(win.values(), start=1)
        )
        s = sim["directions"][key]
        sub[f"@{tag}_NAT@"] = " ".join(
            f"({h},{st['cosine']['vs_ground_truth']['native']['mean']:.3f})" for h, st in s.items()
        )
        sub[f"@{tag}_SKV@"] = " ".join(
            _with_ci(
                h,
                st["cosine"]["vs_ground_truth"]["kvport"]["mean"],
                st["cosine"]["vs_ground_truth"]["kvport"]["ci95"],
            )
            for h, st in s.items()
        )
    tex = MULTITOKEN_FIG
    for k, v in sub.items():
        tex = tex.replace(k, v)
    fig = PAPER_FIGURES
    fig.mkdir(parents=True, exist_ok=True)
    (fig / "fig_multitoken.tex").write_text(tex)
    print("wrote fig_multitoken")


LATENCY_FIG = r"""% (a) time to first token of the handoff vs a cold SDPA prefill (last-position logits);
% (b) handoff stages for Qwen->Llama. H100, median of the timed contexts.
% Generated by scripts/build_paper_tables.py (figure_latency); do not edit by hand.
% needs: \usepackage{pgfplots}\usepgfplotslibrary{groupplots}\pgfplotsset{compat=1.18}
\definecolor{colQL}{HTML}{1B9E77}\definecolor{colLQ}{HTML}{D95F02}\definecolor{colAccent}{HTML}{7570B3}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.7cm},
  width=0.5\linewidth, height=3.7cm,
  tick label style={font=\footnotesize}, label style={font=\footnotesize},
  title style={font=\footnotesize\bfseries, yshift=-4pt},
]
\nextgroupplot[
  title={(a) Time to first token},
  xmin=300, xmax=4300, xtick={512,1024,2048,3072,4096},
  x tick label style={/pgf/number format/1000 sep={}},
  ymin=0, ymax=@YMAX_A@, xlabel={context tokens}, ylabel={ms},
  legend to name=latencylegend, legend columns=4,
  legend style={draw=none, font=\footnotesize, /tikz/every even column/.append style={column sep=8pt}},
]
\addlegendimage{colQL, thick}\addlegendentry{Qwen$\rightarrow$Llama}
\addlegendimage{colLQ, thick}\addlegendentry{Llama$\rightarrow$Qwen}
\addlegendimage{black, thick, mark=*, mark size=1.5pt}\addlegendentry{KVPort handoff}
\addlegendimage{black, thick, densely dashed}\addlegendentry{prefill (SDPA)}
\addplot[colQL, thick, mark=*, mark size=1.5pt] coordinates {@Q_TTFT@};
\addplot[colQL, thick, densely dashed] coordinates {@Q_SDPA@};
\addplot[colLQ, thick, mark=square*, mark size=1.4pt] coordinates {@L_TTFT@};
\addplot[colLQ, thick, densely dashed] coordinates {@L_SDPA@};
\nextgroupplot[
  title={(b) Handoff stages, Qwen$\rightarrow$Llama},
  ybar stacked, bar width=9pt, symbolic x coords={@XS@}, xtick=data,
  ymin=0, ymax=@YMAX_B@, xlabel={context tokens}, ylabel={ms},
  legend cell align=left, reverse legend,
  legend style={draw=none, fill=none, font=\scriptsize, at={(0.03,0.97)}, anchor=north west, row sep=-2pt},
]
\addplot[fill=colAccent!20, draw=colAccent!60!black] coordinates {@Q_OTHER@};
\addplot[fill=colAccent, draw=colAccent!60!black] coordinates {@Q_MAP@};
\addplot[fill=colAccent!50, draw=colAccent!60!black] coordinates {@Q_BOOT@};
\legend{other, ridge map, bootstrap}
\end{groupplot}
\node[anchor=south] at ($(group c1r1.north)!0.5!(group c2r1.north) + (0,0.35)$) {\pgfplotslegendfromname{latencylegend}};
\end{tikzpicture}
"""


def figure_latency() -> None:
    """pgfplots source for the latency figure (handoff vs SDPA prefill, and stage breakdown)."""
    s = _load("handoff_latency_full.json")
    if not s:
        return
    sub: dict[str, str] = {}
    peak_a = peak_b = 0.0
    for (key, _), tag in zip(DIRS, ("Q", "L"), strict=True):
        rows = [(int(past) + 1, e) for past, e in s["directions"][key].items()]
        sub[f"@{tag}_TTFT@"] = " ".join(f"({n},{e['ttft_ms']:.1f})" for n, e in rows)
        sub[f"@{tag}_SDPA@"] = " ".join(f"({n},{e['cold_sdpa_last_ms']:.1f})" for n, e in rows)
        peak_a = max(peak_a, *(max(e["ttft_ms"], e["cold_sdpa_last_ms"]) for _, e in rows))
        if tag == "Q":
            sub["@XS@"] = ",".join(str(n) for n, _ in rows)
            for name, part in (("OTHER", None), ("MAP", "map_ms"), ("BOOT", "bootstrap_ms")):
                vals = []
                for n, e in rows:
                    st = e["stages_ms"]
                    v = (
                        st[part]
                        if part
                        else sum(x for k, x in st.items() if k not in ("map_ms", "bootstrap_ms"))
                    )
                    vals.append(f"({n},{v:.1f})")
                sub[f"@Q_{name}@"] = " ".join(vals)
            peak_b = max(e["ttft_ms"] for _, e in rows)
    sub["@YMAX_A@"] = f"{peak_a * 1.08:.0f}"
    sub["@YMAX_B@"] = f"{peak_b * 1.6:.0f}"
    tex = LATENCY_FIG
    for k, v in sub.items():
        tex = tex.replace(k, v)
    fig = PAPER_FIGURES
    fig.mkdir(parents=True, exist_ok=True)
    (fig / "fig_latency.tex").write_text(tex)
    print("wrote fig_latency")


def main() -> int:
    for fn in (
        one_token,
        continuation,
        overlap,
        similarity,
        attribution,
        hellaswag,
        stress,
        latency,
        boundaries,
        coverage_sweep,
        figure_coverage_sweep,
        figure_multitoken,
        figure_latency,
    ):
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
