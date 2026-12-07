import json, sys
import report
cat, model = sys.argv[1], sys.argv[2]
tail = len(sys.argv) > 3 and sys.argv[3] == "tail"
rows = report.graded(model, cat)
if len(rows) > 20:
    rows = [rows[int((j + 0.5) * len(rows) / 20)] for j in range(20)]
for rec, it, g in rows:
    gold = it.get("gold")
    t = (g.get("text") or "").replace("\n", " | ")
    t = t[-110:] if tail else t[:110]
    ex = {k: v for k, v in g.items() if k not in ("text", "served", "correct", "call")}
    print(f"{rec['id'].split('-')[-1]} {'OK' if g.get('correct') else '--'} gold={json.dumps(gold)[:50]} {ex} R: {t}")
