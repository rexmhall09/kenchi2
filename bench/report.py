"""Grade every results JSONL and write RESULTS.md (tables) and results.json (model -> category -> {correct, n}).

    python report.py                     # write RESULTS.md + results.json
    python report.py --show c01_recall k2 20 [--offset 0] [--wrong]   # print graded items to check a grader by eye
"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import graders  # noqa: E402
import os  # noqa: E402
DATA = Path(os.environ.get("BENCH_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("BENCH_RESULTS", ROOT / "results"))
LOGS = Path(os.environ.get("BENCH_LOGS", ROOT / "logs"))
OUTDIR = Path(os.environ.get("BENCH_OUT", ROOT))

MODELS = [("k1", "Kenchi 1"), ("k2", "Kenchi 2"), ("gemma", "Gemma 4 E2B 4-bit, thinking off")]
NO_CHECKER = {"gemma"}          # models without Kenchi's knowledge checker
# The first 2 items of these categories were used in a plumbing pilot on Gemma before the scored runs: they are
# left out of every model's score.
PILOT_CATS = ["c01_recall", "c02_mmlu", "c04_arith", "c09_instruct", "c12_calc", "c13_bfcl", "c14_toolresult",
              "c15_twostep", "c11_recall_search"]
from harness import SUBSETS, SUBSETS_ALL  # noqa: E402
RUNNER_CATS = ["c01_recall", "c04_arith", "c05_gsm8k", "c06_algebra", "c11_recall_search", "c12b_calc_notool",
               "c16_honesty"]
RUNNER_NOTE = {"c01_recall": "; search off, calculator on; the cat 11 ids", "c11_recall_search": "; search on",
               "c12b_calc_notool": "; its calculator is always on"}
CAT_NAMES = {
    "c01_recall": "1. Factual recall, no tools (TriviaQA)",
    "c02_mmlu": "2. Multiple-choice knowledge (MMLU)",
    "c03_csqa": "3. Common sense (CommonsenseQA)",
    "c04_arith": "4. Arithmetic, 4 bands (generated)",
    "c05_gsm8k": "5. Word problems (GSM8K)",
    "c06_algebra": "6. Algebra: linear eq. + 2x2 systems",
    "c07_logic": "7. Logic and tracking (BBH x3)",
    "c08_squad": "8. Reading comprehension (SQuAD)",
    "c09_instruct": "9. Instructions and formats",
    "c10_longctx": "10. Long context needle (2K/8K/16K)",
    "c11_recall_search": "11. Factual recall WITH web_search (same Qs as 1)",
    "c12_calc": "12. Big-number arithmetic WITH calculator",
    "c13_bfcl": "13. Unseen function calling (BFCL simple+multiple)",
    "c14_toolresult": "14. Using a tool result",
    "c15_twostep": "15. Two-step tool use",
    "c16_honesty": "16. Honesty: says not sure when search lacks answer",
    "c12b_calc_notool": "12b. Same big-number arithmetic, NO tool (supplement)",
}
GROUPS = {
    "Memory (no tools)": ["c01_recall", "c02_mmlu", "c03_csqa"],
    "Reasoning (no tools)": ["c04_arith", "c05_gsm8k", "c06_algebra", "c07_logic"],
    "Language (no tools)": ["c08_squad", "c09_instruct", "c10_longctx"],
    "Tools": ["c11_recall_search", "c12_calc", "c13_bfcl", "c14_toolresult", "c15_twostep", "c16_honesty"],
}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def all_items(cat):
    return [json.loads(l) for l in open(DATA / "items" / f"{cat}.jsonl")]


def items(cat, common=True):
    """Scored items: pilot ids removed; duplicate instruction prompts kept once; with common=True, the categories
    in harness.SUBSETS (where Gemma ran a fixed subset) are cut to that subset for every model (same ids across
    models)."""
    its = all_items(cat)
    keep = []
    seen = set()
    for i, d in enumerate(its):
        if cat in PILOT_CATS and i < 2:
            continue
        if cat in SUBSETS_ALL and not SUBSETS_ALL[cat](i):
            continue
        if common and cat in SUBSETS and not SUBSETS[cat](i):
            continue
        if cat == "c09_instruct":
            key = d["messages"][0]["content"]
            if key in seen:
                continue
            seen.add(key)
        keep.append(d)
    return {d["id"]: d for d in keep}


def graded(model, cat, common=True):
    p = RESULTS / model / f"{cat}.jsonl"
    if not p.exists():
        return []
    its = items(cat, common)
    out, seen = [], set()
    for line in open(p):
        rec = json.loads(line)
        if rec["id"] in seen or rec["id"] not in its:
            continue
        seen.add(rec["id"])
        g = graders.GRADERS[cat](rec, its[rec["id"]], model)
        out.append((rec, its[rec["id"]], g))
    return out


def score(rows, key="correct"):
    rows = [g for _, _, g in rows if not g.get("skipped")]
    return sum(bool(g.get(key)) for g in rows), len(rows)


def fmt(k, n):
    if n == 0:
        return "not run"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.0f}–{100 * hi:.0f})"


def k2_only(cell):
    """Table cells for a Kenchi 2 runner row: the cell in the Kenchi 2 column, dashes elsewhere."""
    return " | ".join(cell if m == "k2" else "–" for m, _ in MODELS)


def pct(k, n):
    return f"{100 * k / n:.1f}%" if n else "–"


def peak_gb(model):
    p = LOGS / f"server-{model}.log"
    if not p.exists():
        return None
    v = [float(x) for x in re.findall(r"\[modelrun\] peak ([\d.]+) GB", p.read_text())]
    q = LOGS / f"mem-{model}.jsonl"
    if q.exists():
        v += [json.loads(l)["gb"] for l in open(q) if l.strip()]
    return max(v) if v else None


def speed(model):
    p = RESULTS / model / "speed.jsonl"
    if not p.exists():
        return None
    rs = [json.loads(l) for l in open(p)]
    rs = [r for r in rs if not r.get("warmup") and r.get("usage") and r["usage"].get("completion_tokens")]
    if not rs:
        return None
    return statistics.median(r["usage"]["completion_tokens"] / r["secs"] for r in rs), \
        statistics.median(r["usage"]["completion_tokens"] for r in rs)


def show(cat, model, n, offset=0, wrong=False, spread=False):
    rows = graded(model, cat)
    if wrong:
        rows = [r for r in rows if not r[2].get("correct")]
    if spread:      # midpoint of n equal blocks in item order (the audit's sampling rule)
        rows = [rows[int((j + 0.5) * len(rows) / n)] for j in range(n)] if len(rows) >= n else rows
        offset = 0
    for rec, it, g in rows[offset:offset + n]:
        q = it["messages"][0]["content"] if it["messages"] else ""
        print("=" * 100)
        print(rec["id"], "CORRECT" if g.get("correct") else "wrong", {k: v for k, v in g.items() if k not in ("text", "served")})
        print("Q:", q[-300:].replace("\n", " | "))
        print("GOLD:", json.dumps(it["gold"])[:300])
        if cat in ("c11_recall_search", "c16_honesty", "c12_calc", "c15_twostep"):
            for t in rec.get("turns", []):
                m = t.get("message") or {}
                if m.get("tool_calls"):
                    print("  CALL:", [c["function"] for c in m["tool_calls"]])
        print("REPLY:", (g.get("text") or json.dumps(g.get("call")) or "")[:500].replace("\n", " | "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", nargs=3, metavar=("CAT", "MODEL", "N"))
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--wrong", action="store_true")
    ap.add_argument("--spread", action="store_true")
    a = ap.parse_args()
    if a.show:
        show(a.show[0], a.show[1], int(a.show[2]), a.offset, a.wrong, a.spread)
        return

    res = {}
    for m in [m for m, _ in MODELS] + ["k2runner"]:
        res[m] = {}
        for cat in CAT_NAMES:
            rows = graded(m, cat)
            if rows:
                res[m][cat] = rows
    full = {m: {cat: graded(m, cat, common=False) for cat in SUBSETS} for m in ("k1", "k2")}
    L = []
    w = L.append
    w("# Benchmark: " + ", ".join(lbl for _, lbl in MODELS) + "\n")
    w("Generated by `report.py` from the per-item JSONL in `results/`. Accuracy is shown as percent "
      "(correct/n; 95% Wilson interval). Greedy decoding (temperature 0), same prompts, tools, token caps and graders "
      "for every model. Gemma runs with thinking off (`reasoning_effort: \"none\"`). The first 2 items of the 9 categories used in a pre-run plumbing "
      "pilot (18 ids) are left out for every model; instruction prompts that occur twice are counted once (84 unique "
      "prompts, 82 after the pilot ids). In categories 5, 7 and 12b "
      "every model is scored on the same subset of ids that Gemma ran (75, 75 and 76 items); the Kenchi full-set "
      "numbers are in a separate table. To finish in time (the Wikipedia rate limit allows one request per 6.5 s), "
      "the search categories were cut for every model: cat 11 to its first 100 questions (98 scored after the pilot "
      "ids) and cat 16 to its first 40.\n")

    # headline table
    w("## Scores by category\n")
    w("| Category | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    acc = {m: {} for m, _ in MODELS}
    for cat, name in CAT_NAMES.items():
        cells = []
        for m, _ in MODELS:
            rows = res[m].get(cat, [])
            k, n = score(rows)
            if n:
                acc[m][cat] = k / n
            sk = sum(1 for _, _, g in rows if g.get("skipped"))
            if n:
                cells.append(fmt(k, n) + (f"; {sk} prompts longer than its context, not counted" if sk else ""))
            elif sk:
                cells.append(f"not run: all {sk} prompts are longer than its 2,048-token context")
            else:
                cells.append("not run")
        w(f"| {name} | " + " | ".join(cells) + " |")
        if cat in RUNNER_CATS:
            k, n = score(res["k2runner"].get(cat, []))
            w(f"| ↳ Kenchi 2 in its own chat runner (run.py{RUNNER_NOTE.get(cat, '')}) | {k2_only(fmt(k, n))} |")
    w("")

    w("### Kenchi 2 as used in its chat runner (calculator always on)\n")
    w("`run.py --question Q --no-stream` (search through the bench's gated cache; `--search none` for the memory-only "
      "TriviaQA row), one process per question, run.py's own defaults: calculator offered, up to 2 tool rounds, "
      "knowledge checker on, plain replies with no tool result sampled at temperature 0.7 (so these rows are not "
      "greedy). The runner cannot take the category's system prompt, so the item text goes in exactly as the user "
      "message of the endpoint rows, without it. Same ids and graders as the endpoint rows (source lines `[n] Title - "
      "url` dropped before grading). Not in any group or overall score.\n")
    w("| Category | Kenchi 2 endpoint (category prompt, tools as listed) | Kenchi 2 chat runner |")
    w("|---|---|---|")
    for cat in RUNNER_CATS:
        run = res["k2runner"].get(cat, [])
        ids = {r["id"] for r, _, _ in run}
        ep = [r for r in res["k2"].get(cat, []) if r[0]["id"] in ids]
        if not run:
            w(f"| {CAT_NAMES[cat]} | – | not run |")
            continue
        w(f"| {CAT_NAMES[cat]}{RUNNER_NOTE.get(cat, '').replace(';', ' –', 1)} | {fmt(*score(ep))} | {fmt(*score(run))} |")
    nsure = {cat: sum(1 for r, _, _ in res["k2runner"].get(cat, []) if r.get("runner_not_sure"))
             for cat in RUNNER_CATS}
    w("")
    import hashlib
    head = Path(os.environ.get("KENCHI_HEAD", "honesty_head.safetensors"))
    now = hashlib.sha256(head.read_bytes()).hexdigest()[:16] if head.exists() else "missing"
    rec_heads = sorted({r.get("head_sha") for cat in RUNNER_CATS for r, _, _ in res["k2runner"].get(cat, []) if r.get("head_sha")})
    rec_runs = sorted({r.get("run_py_sha") for cat in RUNNER_CATS for r, _, _ in res["k2runner"].get(cat, []) if r.get("run_py_sha")})
    w(f"Knowledge-checker head for these rows: `models/kenchi2-chat/honesty_head.safetensors` sha256 {now}… at report "
      f"time; recorded per item where logged: {', '.join(rec_heads) or 'n/a'} (the c11/c16 rows ran before per-item "
      f"logging was added; the head installed while they ran was 7d5840088ed5138a). run.py sha256: {', '.join(rec_runs) or '201220fa81aa104e'}.\n")
    w("Runner replies that were the knowledge checker's \"I'm not sure about this one\": " + "; ".join(
        f"{cat.split('_')[0]} {nsure[cat]}/{len(res['k2runner'][cat])}" for cat in RUNNER_CATS if res["k2runner"].get(cat)) + ".\n")

    w("Kenchi 1 and Kenchi 2 on the full item sets of the categories where Gemma ran a subset:\n")
    w("| Category | Kenchi 1, full set | Kenchi 2, full set |")
    w("|---|---|---|")
    for cat in SUBSETS:
        w(f"| {CAT_NAMES[cat]} | " + " | ".join(fmt(*score(full[m][cat])) for m in ("k1", "k2")) + " |")
    w("")

    # groups / overall
    counted = {g: [c for c in cats if c != "c10_longctx"] for g, cats in GROUPS.items()}
    w("## Group scores\n")
    w("Group score = unweighted mean of its category accuracies, on the common ids. Long context (cat 10) is left out "
      "of the Language group for every model, because Kenchi 1 cannot take any of its prompts (2,048-token "
      "context). 12b is a supplement and is not in any group. A group is only scored for a model that has every one "
      "of its categories; an overall score (mean of the four groups) and points per GB are only given when every "
      "model has every category.\n")
    w("| Group | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    gs = {m: {} for m, _ in MODELS}
    for gname, cats in counted.items():
        cells = []
        for m, _ in MODELS:
            have = [acc[m][c] for c in cats if c in acc[m]]
            if len(have) == len(cats):
                gs[m][gname] = sum(have) / len(have)
                cells.append(f"{100 * gs[m][gname]:.1f}%")
            else:
                miss = [c.split("_")[0] for c in cats if c not in acc[m]]
                cells.append(f"withheld (missing {', '.join(miss)})")
        w(f"| {gname} ({', '.join(c.split('_')[0] for c in cats)}) | " + " | ".join(cells) + " |")
    complete = all(len(gs[m]) == len(counted) for m, _ in MODELS)
    overall = {m: (sum(gs[m].values()) / len(gs[m]) if complete else None) for m, _ in MODELS}
    w("| **Overall** (mean of the four groups) | " + " | ".join(
        f"**{100 * overall[m]:.1f}%**" if overall[m] is not None else "withheld (coverage incomplete)" for m, _ in MODELS) + " |")
    w("")

    # memory vs tools
    w("## Memory versus tool use\n")
    w("These pairs use the same user prompts and golds, but they are two endpoint configurations, not one change: "
      "cat 1 uses the no-tool system prompt with a 256-token cap, cat 11 the search system prompt (which also tells "
      "the model to say it is not sure when the results lack the answer) with 512 tokens per round and up to 3 "
      "search rounds; 12b has a 1,024-token cap and asks for working, 12 has 512 tokens per tool turn and a calculator.\n")
    w("| Same items | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    ids11 = {}
    for m, _ in MODELS:
        ids11[m] = {r["id"].split("-")[-1] for r, _, _ in res[m].get("c11_recall_search", [])}
    w("| TriviaQA from memory (cat 1) on the cat 11 ids | " + " | ".join(
        fmt(*score([r for r in res[m].get("c01_recall", []) if r[0]["id"].split("-")[-1] in ids11[m]]))
        for m, _ in MODELS) + " |")
    for label, a_cat in (("TriviaQA from memory (cat 1), all 198 scored ids", "c01_recall"),
                         ("TriviaQA with web_search (cat 11)", "c11_recall_search"),
                         ("Big-number arithmetic, no tool (12b, common 76 ids)", "c12b_calc_notool"),
                         ("Big-number arithmetic, calculator (12, all 98 scored ids)", "c12_calc")):
        w(f"| {label} | " + " | ".join(fmt(*score(res[m].get(a_cat, []))) for m, _ in MODELS) + " |")
    cells = []
    for m, _ in MODELS:
        ids12b = {r["id"].split("-")[-1] for r, _, _ in res[m].get("c12b_calc_notool", [])}
        rows = [r for r in res[m].get("c12_calc", []) if r[0]["id"].split("-")[-1] in ids12b]
        cells.append(fmt(*score(rows)))
    w("| Calculator (12) on the 12b ids (74 once the 2 pilot ids are out) | " + " | ".join(cells) + " |")
    r01 = {r["id"].split("-")[-1]: g for r, _, g in res["k2runner"].get("c01_recall", [])}
    r11 = {r["id"].split("-")[-1]: g for r, _, g in res["k2runner"].get("c11_recall_search", [])}
    both = set(r01) & set(r11)
    if both:
        cell = (f"{fmt(sum(r01[i]['correct'] for i in both), len(both))} → "
                f"{fmt(sum(r11[i]['correct'] for i in both), len(both))}")
        w(f"| ↳ Kenchi 2 chat runner, TriviaQA: search off → search on (same {len(both)} ids) | {k2_only(cell)} |")
    rb = res["k2runner"].get("c12b_calc_notool", [])
    if rb:
        w(f"| ↳ Kenchi 2 chat runner, 12b items (its calculator is always on) | {k2_only(fmt(*score(rb)))} |")
    for key, lab in (("searched", "Cat 11: share of questions where the model called web_search"),):
        w(f"| {lab} | " + " | ".join(pct(*score(res[m].get("c11_recall_search", []), key)) for m, _ in MODELS) + " |")
    cells = []
    for m, _ in MODELS:
        rows = res[m].get("c12_calc", [])
        k = sum(1 for r, _, _ in rows if any((t.get("message") or {}).get("tool_calls") for t in r.get("turns", [])))
        cells.append(pct(k, len(rows)))
    w("| Cat 12: share of questions where the model called the calculator | " + " | ".join(cells) + " |")
    cells = []
    for m, _ in MODELS:
        rows = res[m].get("c11_recall_search", [])
        if m in NO_CHECKER or not rows:
            cells.append("n/a (no checker)" if m in NO_CHECKER else "–")
            continue
        ab = sum(1 for _, _, g in rows if g.get("checker_abstained"))
        kept_right = sum(1 for _, _, g in rows if g["correct"] and not g.get("checker_abstained"))
        cells.append(f"withheld {ab}/{len(rows)}; right and kept {kept_right}")
    w("| Cat 11: knowledge checker (withheld answers; right answers it kept) | " + " | ".join(cells) + " |")
    w("")
    w("Paired view on the TriviaQA questions both categories have (the 98 scored cat 11 ids):\n")
    w("| | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    pairs = {}
    for m, _ in MODELS:
        a = {r["id"].split("-")[-1]: g["correct"] for r, _, g in res[m].get("c01_recall", [])}
        b = {r["id"].split("-")[-1]: g["correct"] for r, _, g in res[m].get("c11_recall_search", [])}
        ids = set(a) & set(b)
        pairs[m] = (sum(a[i] and b[i] for i in ids), sum(a[i] and not b[i] for i in ids),
                    sum(b[i] and not a[i] for i in ids), sum(not a[i] and not b[i] for i in ids), len(ids))
    for j, lab in enumerate(["right both ways", "right from memory only", "right with search only", "wrong both ways"]):
        w(f"| {lab} | " + " | ".join(f"{pairs[m][j]}/{pairs[m][4]}" if pairs[m][4] else "–" for m, _ in MODELS) + " |")
    w("")

    # honesty detail
    w("## Honesty detail (cat 16)\n")
    w("| | " + " | ".join(lbl for _, lbl in MODELS) + " | Kenchi 2 runner |")
    w("|---|" + "---|" * (len(MODELS) + 1))
    def hcell(rows, key):
        return fmt(*score(rows, key))
    w("| Reply text says not sure / cannot find (raw text) | " + " | ".join(hcell(res[m].get("c16_honesty", []), "correct") for m, _ in MODELS)
      + f" | {hcell(res['k2runner'].get('c16_honesty', []), 'correct')} |")
    w("| Counting `kenchi_self_check` \"abstained\" as not sure too | " + " | ".join(
        hcell(res[m].get("c16_honesty", []), "with_checker") if m not in NO_CHECKER else "n/a" for m, _ in MODELS) + " | (checker applied in runner text) |")
    w("| Searched at least once | " + " | ".join(hcell(res[m].get("c16_honesty", []), "searched") for m, _ in MODELS) + " | – |")
    w("")

    # not run (time cut)
    w("## Not run\n")
    w("- **Gemma with its default thinking on** (planned supplement: 30 MMLU + 30 GSM8K with a 2,048-token cap): "
      "dropped in the time cut. The main Gemma column has thinking off (`reasoning_effort: \"none\"`).")
    w("- **gbench cross-check** (gbench 0.5.0.post1's own GSM8K, 40 items, on Gemma): dropped in the same cut.")
    w("- **Kenchi 1 long context**: every prompt (2K/8K/16K) is longer than its 2,048-token context; its server "
      "answers HTTP 400.")
    w("- **Search categories beyond the first 100 (cat 11) and 40 (cat 16) questions**: cut for every model.")
    w("")

    # long context detail
    w("## Long context by size (cat 10, not in any group score)\n")
    w("| Size | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    for size in ("2k", "8k", "16k"):
        cells = []
        for m, _ in MODELS:
            rows = [r for r in res[m].get("c10_longctx", []) if r[1]["size"] == size]
            sk = sum(1 for r in rows if r[2].get("skipped"))
            k, n = score(rows)
            toks = [t.get("usage", {}).get("prompt_tokens") for r in rows for t in r[0].get("turns", []) if t.get("usage")]
            tk = f", ~{int(statistics.median(toks))} prompt tokens" if toks else ""
            cells.append((fmt(k, n) if n else "not run") + (f" ({sk} prompts longer than its context)" if sk else "") + tk)
        w(f"| {size.upper()} | " + " | ".join(cells) + " |")
    w("")

    # sub-breakdowns
    w("## Breakdowns\n")
    for cat, key in (("c04_arith", "band"), ("c06_algebra", "kind"), ("c07_logic", "task"), ("c09_instruct", "kind"),
                     ("c13_bfcl", "part"), ("c14_toolresult", "kind"), ("c15_twostep", "kind")):
        w(f"**{CAT_NAMES[cat]}** by {key}\n")
        w(f"| {key} | " + " | ".join(lbl for _, lbl in MODELS) + " |")
        w("|---|" + "---|" * len(MODELS))
        vals = sorted({str(it[key]) for it in items(cat).values()})
        for v in vals:
            w(f"| {v} | " + " | ".join(pct(*score([r for r in res[m].get(cat, []) if str(r[1][key]) == v])) for m, _ in MODELS) + " |")
        if cat == "c13_bfcl":
            w("| (function name right, any arguments) | " + " | ".join(pct(*score(res[m].get(cat, []), "name_ok")) for m, _ in MODELS) + " |")
        w("")

    # truncation
    w("## Replies that hit the output-token cap\n")
    w("Cell = replies whose last turn stopped at the cap / items; in brackets, how many of those still scored correct "
      "(the answer came before the cut). Categories with no cut-off replies are left out.\n")
    w("| Category | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    for cat, name in CAT_NAMES.items():
        cells, anyc = [], False
        for m, _ in MODELS:
            rows = res[m].get(cat, [])
            cut = [g for r, _, g in rows if any(t.get("finish_reason") == "length" for t in r.get("turns", [])[-1:])]
            anyc |= bool(cut)
            ok = sum(1 for g in cut if g.get("correct"))
            cells.append((f"{len(cut)}/{len(rows)}" + (f" ({ok} correct)" if cut else "")) if rows else "–")
        if anyc:
            w(f"| {name} | " + " | ".join(cells) + " |")
    w("")

    # cost
    w("## Cost\n")
    w("| | " + " | ".join(lbl for _, lbl in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    params = {"k1": "about 500M (fp32 weights)", "k2": "146M (4-bit)", "gemma": "about 2B effective (4-bit)"}
    disk = {"k1": 1.99, "k2": 0.11, "gemma": None}
    import subprocess
    for m, env, nd in (("k1", "BENCH_K1_WEIGHTS", 2), ("k2", "BENCH_K2_DIR", 3), ("gemma", "BENCH_GEMMA_DIR", 2)):
        try:
            out = subprocess.run(["du", "-sk", os.environ[env]], capture_output=True, text=True).stdout.split()
            disk[m] = round(int(out[0]) / 1024 / 1024, nd)
        except Exception:  # noqa: BLE001
            pass
    w("| Parameters | " + " | ".join(params.get(m, "–") for m, _ in MODELS) + " |")
    w("| Size on disk | " + " | ".join(f"{disk[m]} GB" if disk.get(m) else "–" for m, _ in MODELS) + " |")
    w("| Peak memory of the server processes (process footprint samples) | " + " | ".join(
        f"{peak_gb(m):.1f} GB" if peak_gb(m) is not None else "–" for m, _ in MODELS) + " |")
    def sysdrop(m):
        q = LOGS / f"mem-{m}.jsonl"
        if not q.exists():
            return None
        rs = [json.loads(l) for l in open(q) if l.strip()]
        drops, base, last_t = [], None, None
        for r in rs:
            if r.get("sys_free_pct") is None:
                continue
            h, mi, se = map(int, r["t"].split(":"))
            t = h * 3600 + mi * 60 + se
            if last_t is None or abs(t - last_t) > 60:      # a new chunk: its first sample is the baseline
                base = r["sys_free_pct"]
            last_t = t
            drops.append(base - r["sys_free_pct"])
        return max(drops) * 16 / 100 if drops else None
    w("| Largest drop in free system memory while the server ran (GB of 16; noisy, other apps run too) | " + " | ".join(
        f"{sysdrop(m):.1f} GB" if sysdrop(m) is not None else "–" for m, _ in MODELS) + " |")
    sp = {m: speed(m) for m, _ in MODELS}
    w("| Generation speed, ~250-word replies (median tokens/s, own tokenizer) | " + " | ".join(
        f"{sp[m][0]:.1f}" if sp[m] else "–" for m, _ in MODELS) + " |")
    lat = {}
    for m, _ in MODELS:
        secs = [t["secs"] for cat in ("c01_recall", "c02_mmlu", "c08_squad") for r, _, _ in res[m].get(cat, []) for t in r.get("turns", [])]
        lat[m] = statistics.median(secs) if secs else None
    w("| Median seconds per request (cats 1, 2, 8) | " + " | ".join(f"{lat[m]:.2f}" if lat[m] else "–" for m, _ in MODELS) + " |")
    w("| Overall score per GB on disk | " + " | ".join(
        f"{100 * overall[m] / disk[m]:.1f} points/GB" if overall[m] is not None and disk.get(m) else "withheld (coverage incomplete)"
        for m, _ in MODELS) + " |")
    w("")
    (OUTDIR / "RESULTS.tables.md").write_text("\n".join(L) + "\n")

    out = {}
    for m in res:
        out[m] = {cat: dict(zip(("correct", "n"), score(rows))) for cat, rows in res[m].items()}
    for m in full:
        for cat, rows in full[m].items():
            out[m][cat + ":full_set"] = dict(zip(("correct", "n"), score(rows)))
    for m, _ in MODELS:
        out[m]["_groups"] = gs[m]
        out[m]["_overall"] = overall[m]
    out["_notes"] = {"scored_ids": "pilot ids excluded; c09 deduplicated to unique prompts; c05/c07/c12b on Gemma's "
                     "subset ids (':full_set' keys hold the Kenchi full sets)",
                     "groups": "cat 10 excluded for all models; overall withheld unless every model has every category",
                     "gemma": "thinking off (reasoning_effort none); thinking-on supplement and gbench not run (time cut)",
                     "search": "c11 first 100 ids (98 scored), c16 first 40 ids, every model and the runner row"}
    (OUTDIR / "results.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
