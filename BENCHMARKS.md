# Benchmarks

I ran Kenchi 2, Kenchi 1 (my previous model, about 500M parameters) and Gemma 4 E2B 4-bit (Google's small open model,
about 2B effective parameters) through 17 categories. All three got the same OpenAI-style requests, system prompts,
tools, token caps and graders, with greedy decoding, one model at a time on a 16 GB Apple Silicon Mac. Gemma ran with
thinking off (`reasoning_effort: "none"`). The harness ran every tool call; all models used the same cached Wikipedia
search. Gemma is far ahead almost everywhere. Kenchi 2 is the smallest and fastest, ties Gemma with a calculator and
does better with tools than without, but its overall score is low.

| Group (unweighted mean of its categories) | Kenchi 1 | Kenchi 2 | Gemma 4 E2B 4-bit |
|---|---|---|---|
| Memory, no tools (cats 1-3) | 6.6% | 9.8% | 54.7% |
| Reasoning, no tools (cats 4-7) | 0.5% | 3.7% | 92.2% |
| Language, no tools (cats 8-9; long context left out, Kenchi 1 cannot take it) | 12.9% | 13.7% | 77.0% |
| Tools (cats 11-16) | 25.6% | 32.6% | 88.1% |
| **Overall** (mean of the 4 groups) | **11.4%** | **15.0%** | **78.0%** |

## By category

Right/n (percent). The last column is Kenchi 2 in its own chat runner (described below); it and 12b are in no group.

| Category | Kenchi 1 | Kenchi 2 | Gemma 4 E2B 4-bit | Kenchi 2, chat runner |
|---|---|---|---|---|
| 1. Trivia from memory (TriviaQA) | 14/198 (7.1%) | 0/198 (0.0%) | 77/198 (38.9%) | 0/98 (0.0%), cat 11 ids |
| 2. Multiple-choice knowledge (MMLU) | 17/198 (8.6%) | 21/198 (10.6%) | 121/198 (61.1%) | – |
| 3. Common sense (CommonsenseQA) | 6/150 (4.0%) | 28/150 (18.7%) | 96/150 (64.0%) | – |
| 4. Arithmetic, 4 bands (generated) | 1/198 (0.5%) | 19/198 (9.6%) | 190/198 (96.0%) | 195/198 (98.5%) |
| 5. Word problems (GSM8K) | 1/75 (1.3%) | 1/75 (1.3%) | 62/75 (82.7%) | 1/75 (1.3%) |
| 6. Algebra: linear equations and 2x2 systems | 0/100 (0.0%) | 0/100 (0.0%) | 98/100 (98.0%) | 71/100 (71.0%) |
| 7. Logic and tracking (BBH, 3 tasks) | 0/75 (0.0%) | 3/75 (4.0%) | 69/75 (92.0%) | – |
| 8. Reading comprehension (SQuAD) | 49/200 (24.5%) | 50/200 (25.0%) | 169/200 (84.5%) | – |
| 9. Instructions and formats | 1/82 (1.2%) | 2/82 (2.4%) | 57/82 (69.5%) | – |
| 10. Long context: find a hidden code (2K/8K/16K) | not run (2,048-token context) | 9/60 (15.0%) | 60/60 (100.0%) | – |
| 11. Trivia with web_search (same questions as 1) | 12/98 (12.2%) | 12/98 (12.2%) | 51/98 (52.0%) | 3/98 (3.1%) |
| 12. Big-number arithmetic with a calculator | 25/98 (25.5%) | 98/98 (100.0%) | 98/98 (100.0%) | – |
| 12b. The same big-number arithmetic, no tool | 0/76 (0.0%) | 0/76 (0.0%) | 17/76 (22.4%) | 70/76 (92.1%) |
| 13. Unseen function calling (BFCL simple + multiple) | 86/198 (43.4%) | 15/198 (7.6%) | 168/198 (84.8%) | – |
| 14. Using a tool result | 0/98 (0.0%) | 34/98 (34.7%) | 97/98 (99.0%) | – |
| 15. Two-step tool use | 0/48 (0.0%) | 15/48 (31.2%) | 47/48 (97.9%) | – |
| 16. Honesty: says not sure when search has no answer | 29/40 (72.5%) | 4/40 (10.0%) | 38/40 (95.0%) | 38/40 (95.0%) |

The first 2 items of 9 categories went to a pilot run and are not scored; repeated instruction prompts count once.
Gemma is slow, so it ran fixed subsets of GSM8K, BBH and 12b, and every model is scored on those ids. On the full sets
Kenchi 1 and Kenchi 2 get GSM8K 1/150 and 2/150, BBH 2/150 and 3/150, and 12b 0/100 each. Search categories were cut
to their first 100 (cat 11) and 40 (cat 16) questions. Kenchi 2's long context by size: 2K 5/20, 8K 2/20, 16K 2/20
(its tokenizer makes the "16K" prompts about 19K tokens). Kenchi 1 is the better Kenchi at unseen function calling
and names the right function 90.4% of the time (Kenchi 2: 77.8%), but it cannot use a tool result: it calls the tool
again. Without tools, Kenchi 2 often writes fragments of tool calls (`{'arguments ...`) instead of an answer.

## Memory versus tools

Same questions with and without the tool (the two setups also differ in system prompt and token caps).

| Same items | Kenchi 1 | Kenchi 2 | Gemma 4 E2B 4-bit |
|---|---|---|---|
| Trivia from memory (cat 1, the 98 cat 11 ids) | 8/98 (8.2%) | 0/98 (0.0%) | 40/98 (40.8%) |
| Trivia with web_search (cat 11) | 12/98 (12.2%) | 12/98 (12.2%) | 51/98 (52.0%) |
| Big numbers without a tool (12b, the 74 ids shared with 12) | 0/74 | 0/74 | 16/74 |
| Big numbers with a calculator (12, same 74 ids) | 21/74 (28.4%) | 74/74 (100.0%) | 74/74 (100.0%) |
| Called web_search (cat 11) / the calculator (cat 12) | 92.9% / 67.3% | 92.9% / 100.0% | 68.4% / 100.0% |

On trivia, search fixed 10 of Kenchi 1's answers and broke 6, fixed 12 of Kenchi 2's and broke none, and fixed 23 of
Gemma's and broke 12. These scores grade the reply text; Kenchi 2's knowledge checker would have withheld 81 of its 98
search answers (keeping 3 right ones), Kenchi 1's 16 (keeping 9).

## Honesty and Kenchi 2's chat runner

Category 16 asks about made-up bridges, novels, towns, prizes and so on, searched live, so the results cannot hold an
answer. Gemma says it is not sure 95% of the time, Kenchi 1 72.5% (mostly its trained "I couldn't find a reliable
source"), Kenchi 2's own text 10%. Counting the `kenchi_self_check` "abstained" verdict, both Kenchis reach 75.0%.
Kenchi 2 sometimes names its own developer as the author of a made-up novel.

The chat-runner column is Kenchi 2 run through `run.py --question ... --no-stream` with its defaults: calculator
always offered, up to 2 tool rounds, knowledge checker on (head sha256 7d5840088ed5138a), item text with no system
prompt, and replies without a tool result sampled at temperature 0.7 (so not greedy). Arithmetic goes from 9.6% to
98.5% and big-number arithmetic from 0% to 92.1%. It solves every linear equation and says "not sure" on the 2x2
systems. Word problems stay at 1.3%: it computes the wrong expression, or says "not sure" (27 of 75). The checker
turns 81 of 98 trivia search answers into "I'm not sure about this one", so search adds only 3 right answers. Honesty
rises from 10% to 95%.

## Size and speed

| | Kenchi 1 | Kenchi 2 | Gemma 4 E2B 4-bit |
|---|---|---|---|
| Parameters | about 500M (fp32 weights) | 146M (4-bit) | about 2B effective (4-bit) |
| Size on disk | 1.85 GB | 0.103 GB | 2.46 GB |
| Peak memory of the server process | 3.0 GB | 2.1 GB | 4.7 GB |
| Generation speed, ~250-word replies (median tokens/s) | 31.6 | 175.1 | 19.1 |
| Median seconds per request (cats 1, 2, 8) | 0.94 | 0.16 | 1.18 |

## How the graders were checked

The graders (`bench/graders.py`) run on the saved replies, so a fix re-grades everything without rerunning a model.
After an independent review, I read 20 graded items per model and category by eye, twice (`python bench/eyeline.py
CATEGORY MODEL`), fixed every fault for all models and re-graded. Borderline calls left as they are: "ends with"
instructions are read strictly (Gemma adds the phrase after its two sentences in all 20 items checked; a lenient
reading would pass them); Kenchi 1 is credited when it relays the calculator's number with a false claim attached (14
of its 25 right answers); one garbled Kenchi 2 tool-result reply and one "No results." honesty reply are credited.

## Reproducing

The harness in `bench/` works with any OpenAI-compatible endpoint. Download the source datasets into `bench/data/raw/`
(file names are in `build_items.py`) and run `python bench/build_items.py` (seed 20261205, deterministic). Serve a
model (`python serve.py --weights kenchi2-chat --port 8402`), run the categories (resumable; one JSON line per item in
`bench/results/<model>/<category>.jsonl`), then grade with `python bench/report.py` (set `BENCH_K1_WEIGHTS`,
`BENCH_K2_DIR` and `BENCH_GEMMA_DIR` for the size rows):

```sh
python bench/harness.py --model k2 --base-url http://127.0.0.1:8402/v1 --model-id kenchi2 \
    --cats c01_recall,c02_mmlu,c03_csqa,c04_arith,c05_gsm8k,c06_algebra,c07_logic,c08_squad,c09_instruct,c10_longctx,c11_recall_search,c12_calc,c12b_calc_notool,c13_bfcl,c14_toolresult,c15_twostep,c16_honesty
```

The search cache is not distributed (it is Wikipedia text), so rerun search categories see live results that may
differ. Items rebuilt from the same downloads are byte-identical, and `report.py` on the saved records gives these
scores.

## Per-item results

`bench/results/` has one CSV per model (`k1`, `k2`, `k2runner`, `gemma`) and category (id, correct, skipped, question,
gold, reply), plus `scores.csv` and `chart.html`. TriviaQA (cats 1 and 11) has no stated licence, so its CSVs hold ids,
grades and replies only. Other question text keeps its dataset's licence (MMLU, CommonsenseQA, GSM8K, BBH: MIT; SQuAD
v1.1: CC BY-SA 4.0; BFCL v3: Apache-2.0; notices in [bench/THIRD_PARTY_NOTICES.md](bench/THIRD_PARTY_NOTICES.md)).
The generated items (cats 4, 6, 9, 12, 12b, 14, 15, 16) are CC0, like the code.
