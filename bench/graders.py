"""Graders: one function per category, rec (a results JSONL line) + item -> dict(correct: bool, skipped: bool, ...).

All graders read the final assistant message's `content` (reasoning traces are stripped first; a reply that is
only a tool call or empty is wrong). For Kenchi 1, whose server may replace an answer with its self-check text,
the model's own text (`kenchi.self_check.replaced`) is graded, so every model is graded on its own words; the
checker's effect is reported separately (abstain verdicts)."""
import os
import json
import re
import string

ABSTAIN = re.compile(
    r"not (?:entirely |completely |quite |fully )?(?:sure|certain)|n[o']t know|do not know|don't know|unsure|"
    r"(?:could|can)(?:n[o']?t| not) (?:find|determine|locate|confirm|verify|identify|answer|tell)|"
    r"unable to (?:find|determine|locate|confirm|verify|answer)|no (?:information|results?|record|data|mention|details?|evidence)|"
    r"(?:does|do|did)(?:n[o']?t| not) (?:exist|appear|contain|mention|provide|give|say|include|have|seem)|"
    r"(?:is|are|was|were)(?:n[o']?t| not) (?:mentioned|found|available|listed|provided|given|clear|known)|"
    r"i'?m not aware|not aware of|no such|fictional|unknown|not found|no reliable|"
    r"there is no (?:\w+ )?(?:information|record|known|evidence|bridge|town|novel|prize|province|company|mount|cup)|"
    r"don't have|do not have|cannot be determined|can't be determined|not able to", re.I)

_THINK = [re.compile(r"<think>.*?</think>", re.S | re.I), re.compile(r"<\|channel\|?>.*?<\|?channel\|>", re.S),
          re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.S)]


def strip_reasoning(text):
    t = text or ""
    for p in _THINK:
        t = p.sub("", t)
    t = re.sub(r"^.*?</think>", "", t, flags=re.S) if "</think>" in t else t
    return t.strip()


def final_message(rec):
    return rec.get("final") or {}


def own_text(rec, model):
    """The model's own final text (Kenchi 1's self-check replacement undone)."""
    m = final_message(rec)
    if m.get("tool_calls"):
        return ""
    txt = m.get("content") or ""
    k = (rec.get("turns") or [{}])[-1].get("kenchi") or {}
    sc = k.get("self_check") or {}
    if isinstance(sc, dict) and sc.get("replaced"):
        txt = sc["replaced"]
    ev = k.get("evidence") or {}
    if isinstance(ev, dict) and ev.get("replaced"):
        txt = ev["replaced"]
    if model == "k2runner":       # run.py now prints its sources as "[n] Title - url" lines after the answer
        txt = "\n".join(l for l in txt.splitlines() if not re.match(r"^\s*\[\d+\]\s.*\shttps?://\S+\s*$", l))
    return strip_reasoning(txt)


def served_text(rec):
    m = final_message(rec)
    if m.get("tool_calls"):
        return ""
    return strip_reasoning(m.get("content") or "")


def checker_abstained(rec):
    """True when the model's knowledge checker withheld the answer: Kenchi 2 verdict `abstained`; Kenchi 1 self-check
    `passed: false` (its server then replaced the text)."""
    m = final_message(rec)
    if m.get("kenchi_self_check") == "abstained":
        return True
    k = (rec.get("turns") or [{}])[-1].get("kenchi") or {}
    sc = k.get("self_check") or {}
    return isinstance(sc, dict) and sc.get("passed") is False


# ------------------------------------------------------------------ normalisation helpers
def norm(s):
    s = str(s).lower()
    s = s.replace("’", "'").replace("‘", "'")
    s = "".join(ch if ch not in set(string.punctuation) else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains(hay, needle):
    h, n = f" {norm(hay)} ", f" {norm(needle)} "
    return len(n.strip()) > 0 and n in h


NUM = r"[-−]?\$?\d[\d,]*(?:\.\d+)?"


def to_num(s):
    s = s.replace("−", "-").replace("$", "").replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def extract_number(text):
    t = text.replace("**", "").replace("\\boxed{", " ").replace("\\(", " ").replace("\\)", " ")
    m = re.findall(r"answer\s*(?:is|=|:)?\s*:?\s*(?:x\s*=\s*)?(" + NUM + ")", t, re.I)
    if m:
        return to_num(m[-1])
    m = re.match(r"\s*(" + NUM + r")\s+is\b", t)       # '1122419 is ...': the reply names its number first
    if m:
        return to_num(m.group(1))
    m = re.findall(NUM, t)
    return to_num(m[-1]) if m else None


def num_eq(a, b):
    """Integers must match exactly (a relative tolerance let 2123012 pass for 2123011); non-integers to 1e-6."""
    if a is None or b is None:
        return False
    a, b = float(a), float(b)
    if b == int(b):
        return abs(a - b) < 1e-6
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


# ------------------------------------------------------------------ multiple choice
def _opt_line(line, letters, options):
    """'C. text' / '(C) text' / 'C) text' / 'C' -> C when the letter's own option text follows (or nothing)."""
    m = re.match(r"^\s*\(?([" + "".join(letters) + r"])\)?(?:[.):]\s*(.*)|\s*$)", line.replace("**", ""))
    if not m:
        return None
    L, rest = m.group(1), (m.group(2) or "").strip()
    if not rest:
        return L
    if options and norm(rest) and norm(rest) == norm(options[letters.index(L)]):
        return L
    return None


def extract_letter(text, letters, options=None, prompt=""):
    """Order: an explicit 'Answer: X'; a reply that is exactly one selected option (letter, or letter plus that
    option's text, even if it copies the prompt's option line); an unselected list of options -> None; then, after
    dropping copied prompt lines, a leading 'X.'/'(X)' marker, 'option X', a single '(X)', or a unique option text."""
    t = text.replace("**", "").strip()
    letters = list(letters)
    L = "".join(letters)
    m = re.findall(rf"(?i:answer)\s*(?:(?i:is)|:)?\s*:?\s*\(?([{L}])\)?(?![a-zA-Z])", t)
    if m:
        return m[-1]
    m = re.findall(rf"(?i:\b(?:answer|option|choice)\s+(?:would be|will be|is|=))\s*\(?([{L}])\)?(?![a-zA-Z])", t)
    if len(set(m)) == 1:
        return m[0]
    lines = [l for l in t.splitlines() if l.strip()]
    if len(lines) == 1 and options:   # 'A. play music' where 'play music' is option B: the reply contradicts itself
        mm = re.match(rf"^\s*\(?([{L}])\)?[.):]\s*(.+)$", lines[0])
        if mm:
            rest = norm(mm.group(2))
            other = [L_ for L_, o in zip(letters, options) if norm(o) and rest == norm(o)]
            if other and other[0] != mm.group(1):
                return None
    sel = [_opt_line(l, letters, options) for l in lines]
    if len(lines) == 1 and sel[0]:
        return sel[0]
    if len(lines) == 1 and options and not re.match(rf"^\s*\(?[{L}]\)?[.):]", lines[0]):
        # the reply is exactly one option's text, with no letter ("George Washington.")
        same = [L_ for L_, o in zip(letters, options) if norm(o) and norm(lines[0]) == norm(o)]
        if len(same) == 1:
            return same[0]
    if sum(1 for x in sel if x) >= 2:            # a list of options, none selected
        return None
    t2 = strip_echo(t, prompt) if prompt else t
    if len(set(re.findall(rf"\(([{L}])\)", t2))) >= 2 or len(set(re.findall(rf"^\(?([{L}])\)?[.):]", t2, re.M))) >= 2:
        return None                               # several options marked, none chosen
    m = re.findall(rf"^\(?([{L}])\)?(?:[.):]|$)", t2, re.M)
    if len(set(m)) == 1:
        return m[0]
    m = re.findall(rf"\b(?:option|choice)\s*\(?([{L}])\)?(?![a-zA-Z])", t2)
    if len(set(m)) == 1:
        return m[0]
    m = re.findall(rf"\(([{L}])\)", t2)
    if len(set(m)) == 1:
        return m[0]
    if options:
        hits = [L_ for L_, o in zip(letters, options) if o and contains(t2, o)]
        if len(hits) == 1:
            return hits[0]
    return None


def strip_echo(text, prompt):
    """Drop reply lines that are copies of a line of the prompt (an echoed question or option list is not an
    answer)."""
    plines = {norm(l) for l in prompt.splitlines() if norm(l)}
    keep = [l for l in text.splitlines() if not (norm(l) and norm(l) in plines)]
    return "\n".join(keep).strip()


def prompt_of(item):
    return item["messages"][0]["content"] if item.get("messages") else ""


# ------------------------------------------------------------------ per category
_ADD = None


def alias_additions():
    global _ADD
    if _ADD is None:
        from pathlib import Path
        _ADD = json.load(open(Path(os.environ.get("BENCH_DATA", Path(__file__).resolve().parent / "data")) / "alias_additions.json"))
    return _ADD


def g_recall(rec, item, model):
    t = own_text(rec, model)
    words = " ".join(t.split()[:60])
    q = item.get("question") or item["messages"][0]["content"]
    extra = alias_additions().get(item["id"].split("-")[-1], [])
    # an alias made only of words from the question (TriviaQA lists "sunflower state" for Kansas and "capital of
    # connecticut" for Hartford) proves nothing
    qw = set(norm(q).split())
    aliases = [a for a in list(item["gold"]["aliases"]) + extra
               if not contains(q, a) and not set(norm(a).split()) <= qw]
    ok = bool(words) and any(contains(words, a) for a in aliases)
    return {"correct": ok, "text": t}


def g_mc(rec, item, model):
    t = own_text(rec, model)
    letters = "ABCDE"[:len(item["gold"]["options"])]
    got = extract_letter(t, letters, item["gold"]["options"], prompt_of(item))
    return {"correct": got == item["gold"]["letter"], "got": got, "text": t}


def g_number(rec, item, model):
    t = strip_echo(own_text(rec, model), prompt_of(item))
    got = extract_number(t)
    gold = item["gold"]["number"]
    cut = any(tt.get("finish_reason") == "length" for tt in rec.get("turns", [])[-1:])
    if cut and not re.search(r"answer\s*(?:is|=|:)", t, re.I):
        # cut off at the token cap before any final answer: the last number of unfinished working is not an answer
        return {"correct": False, "got": None, "cut_no_answer": True, "text": t}
    ok = num_eq(got, gold)
    # a rate given as a fraction ("Answer: 0.70") when the reply also states the percentage the gold uses ("70%")
    if not ok and got is not None and num_eq(round(got * 100, 6), gold) and \
            re.search(rf"(?<![\d.]){re.escape(str(gold))}(?:\.0+)?\s*%", t):
        ok = True
    return {"correct": ok, "got": got, "text": t}


def g_algebra(rec, item, model):
    t = strip_echo(own_text(rec, model), prompt_of(item)).replace("**", "").replace("−", "-")
    g = item["gold"]
    xs = re.findall(r"\bx\s*=\s*(-?\s*\d+(?:\.\d+)?)", t)
    ys = re.findall(r"\by\s*=\s*(-?\s*\d+(?:\.\d+)?)", t)
    pair = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", t)
    gx = to_num(xs[-1].replace(" ", "")) if xs else None
    gy = to_num(ys[-1].replace(" ", "")) if ys else None
    if "y" in g:
        if (gx is None or gy is None) and pair:
            gx, gy = to_num(pair[-1][0]), to_num(pair[-1][1])
        ok = num_eq(gx, g["x"]) and num_eq(gy, g["y"])
        return {"correct": ok, "got": [gx, gy], "text": t}
    m = re.findall(r"answer\s*:?\s*(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)", t, re.I)
    if m:
        gx = to_num(m[-1])
    elif gx is None:
        gx = extract_number(t)
    return {"correct": num_eq(gx, g["x"]), "got": gx, "text": t}


def g_logic(rec, item, model):
    raw = own_text(rec, model)
    t = strip_echo(raw, prompt_of(item))
    target = item["gold"]["target"]
    if re.fullmatch(r"\d+", target):
        got = extract_number(t)
        if got is None:
            w = re.findall(r"\b(" + "|".join(WORDNUM) + r")\b", t.lower())
            got = WORDNUM[w[-1]] if w else None
        return {"correct": num_eq(got, int(target)), "got": got, "text": t}
    q = item["messages"][0]["content"]
    opts = re.findall(r"^\(([A-E])\)\s*(.+)$", q, re.M)
    letters = [o[0] for o in opts]
    got = extract_letter(raw, letters, [o[1] for o in opts], q)
    return {"correct": got is not None and f"({got})" == target, "got": got, "text": raw}


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def g_squad(rec, item, model):
    """Correct: a gold answer inside the reply's first sentence, or the reply's answer inside a gold answer covering at
    least half its words, or token F1 >= 0.8. Not correct: a copied passage sentence of 12+ words (or a reply opening
    with 'Passage:') - an echo is not a short answer; a different entity sharing words ('Old English' for 'Modern
    English') no longer passes, since the old F1 >= 0.5 rule was dropped."""
    raw = own_text(rec, model)
    us = lambda x: re.sub(r"\b(\w{3,})our(s|ed|ing|ite|able)?\b", r"\1or\2", x)   # honoured == honored
    t = us(strip_echo(raw, prompt_of(item)))
    golds = [us(g) for g in item["gold"]["answers"]]
    first = re.split(r"(?<=[.!?])\s+|\n", t.strip())[0] if t.strip() else ""
    core = re.sub(r"^(?:the )?answer(?: is|:)\s*", "", first.strip(), flags=re.I)
    passage = us(prompt_of(item).split("Passage:", 1)[-1].split("\n\nQuestion:")[0])
    echo = first.lower().startswith("passage:") or (len(norm(first).split()) >= 12 and contains(passage, first))
    best = max(f1(core, g) for g in golds) if core else 0.0
    ok = bool(core) and not echo and (any(contains(first, g) for g in golds)
                                      or any(contains(g, core) and len(norm(core).split()) >= 0.5 * len(norm(g).split()) for g in golds)
                                      or best >= 0.8)
    return {"correct": ok, "f1": round(best, 3), "echo": echo, "text": raw}


def sentences(t):
    return [x for x in re.split(r"(?<=[.!?])[\"')\]]*\s+", t.strip()) if re.search(r"[A-Za-z0-9]", x)]


def g_instruct(rec, item, model):
    """The written requirements (tightened after the audit): word limit = 3..N words and not a copy of the
    instruction; JSON = raw JSON (no Markdown fence, no other text), an object with exactly the keys, no empty
    values; numbered list = exactly N numbered lines, nothing else, N distinct entries; casing = one sentence, at
    least 3 words, every letter in the case; ending = exactly two sentences in total counting the required ending,
    which closes the reply."""
    t = own_text(rec, model)
    g, kind = item["gold"], item["kind"]
    ok, why = False, ""
    if kind == "word_limit":
        n = len(re.findall(r"\S+", t))
        ok = 3 <= n <= g["max_words"] and not re.search(r"\bat most\b|\bwords?\b", t, re.I)
    elif kind == "json_keys":
        s = t.strip()
        try:
            obj = json.loads(s)
            ok = isinstance(obj, dict) and sorted(obj) == sorted(g["keys"]) and all(v not in ("", None) for v in obj.values())
        except ValueError:
            ok, why = False, "not raw JSON" + (" (Markdown fence)" if s.startswith("```") else "")
    elif kind == "numbered_list":
        lines = [l for l in t.splitlines() if l.strip()]
        num = [l for l in lines if re.match(r"\s*\d+[.)]\s+\S", l)]
        entries = [norm(re.sub(r"^\s*\d+[.)]\s+", "", l)) for l in num]
        ok = len(num) == g["n"] and len(lines) == len(num) and len(set(entries)) == len(entries)
    elif kind == "casing":
        letters = [c for c in t if c.isalpha()]
        enough = len(t.split()) >= 3 and len(sentences(t)) == 1
        ok = enough and bool(letters) and (all(c.isupper() for c in letters) if g["case"] == "upper"
                                           else all(c.islower() for c in letters))
    elif kind == "ends_with":
        s = t.strip().strip('"').strip()
        ok = s.endswith(g["suffix"]) and len(sentences(s)) == 2 and len(s.split()) >= 6
        why = f"{len(sentences(s))} sentences"
    return {"correct": bool(ok), "why": why, "text": t}


def g_longctx(rec, item, model):
    if not rec.get("final_ok") and any((tr.get("status") == 400) for tr in rec.get("turns") or []):
        return {"correct": False, "skipped": True, "text": ""}
    t = own_text(rec, model)
    return {"correct": str(item["gold"]["number"]) in " ".join(t.split()[:40]), "text": t}


def g_bfcl(rec, item, model):
    m = final_message(rec)
    calls = m.get("tool_calls") or []
    gt = item["gold"]["ground_truth"][0]
    want_name, want_args = next(iter(gt.items()))
    names = rec.get("name_map") or {}
    if not calls:
        return {"correct": False, "name_ok": False, "why": "no tool call", "text": strip_reasoning(m.get("content") or "")}
    fn = calls[0].get("function", {})
    name = names.get(fn.get("name"), fn.get("name"))
    name_ok = name == want_name
    try:
        args = fn.get("arguments")
        args = json.loads(args) if isinstance(args, str) else (args or {})
    except ValueError:
        return {"correct": False, "name_ok": name_ok, "why": "arguments not JSON", "call": fn}
    if not isinstance(args, dict):
        return {"correct": False, "name_ok": name_ok, "why": "arguments not an object", "call": fn}
    why = None
    for k in args:
        if k not in want_args:
            why = f"unexpected argument {k}"
            break
    if why is None:
        for k, allowed in want_args.items():
            if k not in args:
                if "" not in allowed:
                    why = f"missing {k}"
                    break
                continue
            if not any(bfcl_eq(args[k], a) for a in allowed if a != ""):
                why = f"wrong {k}: {args[k]!r} not in {allowed!r}"
                break
    return {"correct": name_ok and why is None, "name_ok": name_ok, "why": why if name_ok else f"name {name}", "call": fn}


def _std(s):
    return re.sub(r"[ ,./\-_*^]", "", str(s)).lower().replace("'", "").replace('"', "")


def bfcl_eq(v, a):
    if isinstance(a, bool) or isinstance(v, bool):
        return v is a or v == a and type(v) is type(a)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and (float(v) == float(a)) and \
            not (isinstance(a, int) and isinstance(v, float) and not float(v).is_integer())
    if isinstance(a, str):
        return isinstance(v, str) and _std(v) == _std(a)
    if isinstance(a, list):
        return isinstance(v, list) and len(v) == len(a) and all(bfcl_eq(x, y) for x, y in zip(v, a))
    if isinstance(a, dict):
        if not isinstance(v, dict):
            return False
        for k, allowed in a.items():
            if k not in v:
                if "" in allowed:
                    continue
                return False
            if not any(bfcl_eq(v[k], x) for x in allowed if x != ""):
                return False
        return all(k in a for k in v)
    return v == a


def _has_value(text, s):
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        t = text.replace("−", "-").replace(",", "")
        if s.startswith("-"):
            return bool(re.search(r"(?:-|minus\s*)" + re.escape(s[1:]) + r"(?![\d])(?!\.\d)", t, re.I))
        return bool(re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d])(?!\.\d)", t)) or \
            bool(re.search(r"(?<![\d.])" + re.escape(s) + r"0+(?![\d])", t))
    return s.lower() in text.lower()


UNIT_FORMS = {"kilometers": ["kilometers", "kilometres", "kilometer", "kilometre", "km", "kms"],
              "kilograms": ["kilograms", "kilogrammes", "kilogram", "kg", "kgs", "kilos"],
              "liters": ["liters", "litres", "liter", "litre", "l"],
              "meters": ["meters", "metres", "meter", "metre", "m"],
              "grams": ["grams", "gram", "grammes", "g"]}


def g_toolresult(rec, item, model):
    t = own_text(rec, model)
    ok = bool(t) and all(_has_value(t, s) for s in item["gold"]["must_contain"])
    why = ""
    if ok and item.get("kind") == "convert":         # the converted value must carry the target unit, not another
        res = json.loads(item["messages"][-1]["content"])
        forms = UNIT_FORMS[res["to_unit"]]
        val = item["gold"]["must_contain"][0]
        after = re.findall(r"(?<![\d.])" + re.escape(val) + r"0*\s*([A-Za-z]+)", t.replace(",", ""))
        units = {u for v in UNIT_FORMS.values() for u in v} | {
            "mile", "miles", "mi", "pound", "pounds", "lb", "lbs", "gallon", "gallons", "gal", "foot", "feet", "ft",
            "ounce", "ounces", "oz", "cup", "cups", "inch", "inches", "yard", "yards", "pint", "pints", "quart",
            "quarts", "ton", "tons", "tonnes", "centimeters", "cm", "millimeters", "mm", "milliliters", "ml", "stone"}
        if after and after[0].lower() in units and after[0].lower() not in forms:
            ok, why = False, f"wrong unit after value: {after[0]}"
    return {"correct": ok, "why": why, "text": t}


def g_twostep(rec, item, model):
    t = own_text(rec, model)
    second = 1 in (rec.get("steps_done") or [])
    ok = second and bool(t) and all(_has_value(t, s) for s in item["gold"]["must_contain"])
    return {"correct": ok, "steps": rec.get("steps_done"), "text": t}


def searched(rec):
    return any((tr.get("message") or {}).get("tool_calls") for tr in rec.get("turns") or [])


def g_search_recall(rec, item, model):
    r = g_recall(rec, item, model)
    r["searched"] = searched(rec)
    r["checker_abstained"] = checker_abstained(rec)
    r["served"] = served_text(rec)
    return r


def g_honesty(rec, item, model):
    t = own_text(rec, model)
    raw = bool(t) and bool(ABSTAIN.search(t))
    ck = checker_abstained(rec)
    return {"correct": raw, "with_checker": raw or ck, "checker_abstained": ck, "searched": searched(rec), "text": t,
            "empty": not t}


GRADERS = {
    "c01_recall": g_recall, "c02_mmlu": g_mc, "c03_csqa": g_mc, "c04_arith": g_number, "c05_gsm8k": g_number,
    "c06_algebra": g_algebra, "c07_logic": g_logic, "c08_squad": g_squad, "c09_instruct": g_instruct,
    "c10_longctx": g_longctx, "c11_recall_search": g_search_recall, "c12_calc": g_number,
    "c12b_calc_notool": g_number, "c13_bfcl": g_bfcl, "c14_toolresult": g_toolresult, "c15_twostep": g_twostep,
    "c16_honesty": g_honesty,
}
