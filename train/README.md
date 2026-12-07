# Training code and environments

Code that trains a Kenchi 2 model, and the environments that generate its fine-tuning episodes. No training data
is included: every step that needs text reads files you supply, in the formats below. Run everything from the
repository root, for example `python -m train.sft_data ...`.

Extra requirements for training (on top of `requirements.txt`): `sentencepiece`, `zstandard`, `jsonschema`,
`spacy` with `en_core_web_sm` (redaction), and a CUDA GPU for pretraining at full size. The fine-tuning,
evaluation and knowledge-checker steps also run on CPU or Apple MPS, slowly.

Make sure you have the right to use any text you train on, and keep whatever notices its licence requires.

## 1. Pretraining

| Step | Command | Input | Output |
|---|---|---|---|
| Redact and split | `python -m train.typed_corpus_build --raw RAW --out CORPUS --common-words train/common_words_v4.txt --sources NAME ...` | `RAW/NAME/*.jsonl[.gz]`, see below | redacted segments, fingerprints, counts |
| Deduplicate | `python -m train.typed_corpus_pack dedup --corpus CORPUS` | the corpus folder | drop list |
| Tokenizer | `python -m train.typed_corpus_pack tokenizer --corpus CORPUS --out TOK` | train split sample | `TOK/tokenizer.model` (16,384 pieces) |
| Pack | `python -m train.typed_corpus_pack pack --corpus CORPUS --tokenizer TOK/tokenizer.model --out PACKED` | the corpus | `PACKED/<stage>-<width>/` row files + loss mask |
| Pretrain | `python -m train.trainer_v4 pretrain --manifest MANIFEST.json` | packed folders | FP32 checkpoints (4-bit QAT) |
| Export | `python -m train.trainer_v4 export CKPT.pt --out MODEL --tokenizer TOK/tokenizer.model` | a checkpoint | packed 4-bit model folder |

Corpus record (one JSON object per line):

```json
{"id": "unique id within the source", "text": "the document",
 "group": "optional work key; a whole group lands in one split",
 "license": "optional licence string, filtered with --license-allow REGEX",
 "title": "optional", "url": "optional"}
```

`typed_redact.py` replaces names, numbers, dates, citations and URLs with typed placeholders (or invented
natural values for a fixed share of documents). Placeholders are masked out of the loss on first mention, so the
model learns to copy facts from context. `common_words_v4.txt` is the lexicon the redactor uses to tell ordinary
words from names.

The pretraining manifest is JSON with `"version": 4`, a `phase`, a `model` architecture block (the released
`config.json` lists Kenchi 2's), optimiser settings and one or more `stages`, each pointing at a packed folder.
`load_manifest` in `trainer_v4.py` documents every key, and `tests/test_trainer_v4.py` builds a minimal one.
`python -m train.trainer_v4 synth` writes random packed data for a smoke run.

## 2. Fine-tuning episodes (environments)

Each episode is a whole conversation in OpenAI message form with a short reasoning trace per assistant turn.
Tools, tool results and graders are simulated offline, and every answer is checked to be a verbatim span of the
evidence it cites.

| Generator | Command | Needs |
|---|---|---|
| Search, reading, chat, identity, calculator, clarification, harness variety | `python -m train.sft_data --out DATA [--reading R.jsonl] [--multihop M.jsonl] [--retrieval Q.jsonl] [--v6]` | your question-answer files (optional each) |
| Arithmetic and algebra | `python -m train.sft_math --out MATH [--chat CHAT.jsonl]` | nothing |
| Generic tool use (simulated APIs, schemas, errors, follow-ups) | `python -m train.sft_tools_generic --out TOOLS --model TOK/tokenizer.model [--direct-file DIRECT.jsonl]` | nothing |
| RL search environment (frozen BM25 index) | `python -m train.sft_rl_env build --out ENV --retrieval Q.jsonl` | a retrieval file |

Each generator writes `train.jsonl` and `heldout.jsonl`. Held-out episodes carry their tool environment and a grade
spec; `train.sft_eval --oracle --model none --items heldout.jsonl` replays the gold answers through the grader as a
consistency check. The generic-tool held-out file has its own grade spec (expected calls and reply values) and no
grader is included for it.

`train/sft_harness.py` samples the system prompt, tool list, tool names, schema shapes and result layout, so
the model sees many harnesses; held-out harness families never appear in train.
`train/templates/phrasings.json` holds the hand-written system prompts, tool specs, identity answers and short
reasoning lines. Set `KENCHI_TEMPLATES` to use your own folder; optional extra files there
(`conversation.json`, `chat-v6.jsonl`, `writing-v6.jsonl`, `writing-*.jsonl`, `python-*.jsonl`) add chat,
writing and code episodes, and their families are skipped when the files are absent.

Input formats (JSONL, one object per line):

* reading (`--reading` or `$KENCHI_READING`): one article per line,
  `{"title", "split"?, "paragraphs": [{"text", "questions": [{"id", "question", "answers": [{"text", "start"}], "impossible"}]}]}`.
  Answers must be verbatim spans of the paragraph.
* multi-hop (`--multihop` or `$KENCHI_MULTIHOP`):
  `{"id", "question", "answer", "type": "bridge"|"comparison", "split"?, "supporting": [{"title", "sentences", "support"}] (two), "distractors": [{"title", "sentences"}]}`.
* retrieval (`--retrieval` or `$KENCHI_RETRIEVAL`):
  `{"id", "question", "answers": [...], "positives": [{"title", "text"}], "negatives": [{"title", "text", "intro"?}], "split"?}`.

Full field descriptions are in the docstrings of `sft_sources.py` and `sft_retrieval.py`. Splits are by article
title, so no held-out article is ever used as train evidence. Search results are shown as
`[n] Title - URL`; set `KENCHI_RESULT_URL` to change the URL base.

## 3. Fine-tuning, RL and evaluation

| Step | Command |
|---|---|
| Encode episodes | `python -m train.sft_encode encode --episodes DATA/train.jsonl --tokenizer TOK/tokenizer.model --out ENC/train` (`merge` joins several encoded parts) |
| Supervised fine-tuning | `python -m train.sft_run --data ENC/train --tokenizer TOK/tokenizer.model --init BASE --out RUN` |
| Held-out eval | `python -m train.sft_eval --model RUN/packed --items DATA/heldout.jsonl --out EVAL` |
| RL (RLOO or RFT, exact KL) | `python -m train.sft_rl --init RUN/packed --pool ENV/train-episodes.jsonl --heldout DATA/heldout.jsonl --out RL` |
| Batched RL eval and ship rule | `python -m train.sft_rl_eval run ...`, `make-direct ...`, `compare ...` |

Only assistant turns flagged `train` are supervised. `--init` takes a pretraining checkpoint, a packed model
folder, or `scratch:<json config>` for a dry run.

## 4. Knowledge checker

```
python -m train.honesty_head_v6 fit --model RUN/packed --env ENV [--heldout DATA/heldout.jsonl] [--exclude TRAINED.txt]
```

Labels come from the model's own greedy answers in the search environment (supported and correct, or not). The
head reads the final hidden state plus text checks the runtime can compute, and is written next to the model
(`honesty_head.safetensors`, `honesty_head.json`). It only works with the exact weights it was fitted on, so refit
it after any change to the weights.

## Tests

`python -m pytest -q tests` from the repository root runs the unit tests for these steps on tiny shapes, with no
data or downloads.
