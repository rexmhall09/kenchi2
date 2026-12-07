# Kenchi 2

[Code on GitHub](https://github.com/rexmhall09/kenchi2) · [Chat model on Hugging Face](https://huggingface.co/rexmhall09/kenchi2) · [Base model](https://huggingface.co/rexmhall09/kenchi2-base)

Kenchi 2 is a small language model I made. It has 146 million parameters and is 110 MB on disk. The goal is a
model that looks facts up with tools instead of remembering them, and that says when it isn't sure.

To get there, the base model was pretrained on text with the facts taken out (names, dates, numbers and so on) but
the language left in. The chat model was then fine-tuned to use tools: web search, a calculator, or any tool a
program gives it. A separate small head checks its answers and replaces the ones it doesn't trust with "I'm not
sure about this one." plus the sources.

It is small and has a lot of limitations. It beats Kenchi 1 overall while being about 18 times smaller and 5 times
faster. A 4-bit Gemma 4 E2B is much better at almost everything, but Kenchi 2 is about 24 times smaller and 9 times
faster than it.

Made by Rex Hall using a variety of AI agents and systems.

## Run it

On a Mac with Apple Silicon (Python 3.10 or later):

```sh
git clone https://github.com/rexmhall09/kenchi2 && cd kenchi2
pip install -r requirements.txt mlx huggingface_hub
hf download rexmhall09/kenchi2 --local-dir kenchi2-chat && ./chat.sh kenchi2-chat
```

On Linux or Windows, leave out `mlx` and it runs with PyTorch (slower).

This opens a chat in the terminal. It searches English Wikipedia, so it needs the internet. In the chat, `/loops N`
changes the loop count (1 to 10), `/new` starts over and Ctrl-D quits. Useful options:

- `--verbose` shows tool calls, results and the checker's score
- `--show-thinking` shows the model's short reasoning
- `--system "..."` sets a system prompt
- `--search none` or `--no-calc` turns a tool off
- `--no-self-check` turns the checker off, `--self-check-threshold 0.5` makes it say "not sure" more often

## Use it from other programs

`python serve.py --weights kenchi2-chat --port 8000` runs a server that speaks the OpenAI chat format
(`http://127.0.0.1:8000/v1`). It uses MLX if installed and PyTorch otherwise.

Give the model tools in the normal `tools` field. The server returns its tool calls and your program runs them and
sends back the results, so any tools work. The model was tested on tool formats it never saw in training.

If a request declares no tools, the model often writes a broken tool call instead of an answer. Declare the tools
you have. `--own-tools calc,search` makes the server offer its own calculator and Wikipedia search when a request
has no tools. The checker's verdict comes back in `kenchi_self_check` and `kenchi_self_check_p`, and
`--self-check` makes the server apply it to the text.

It also loads with Hugging Face Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained("rexmhall09/kenchi2", trust_remote_code=True)
tok = AutoTokenizer.from_pretrained("rexmhall09/kenchi2", trust_remote_code=True)
msg = m.chat(tok, [{"role": "user", "content": "What is 1234 * 5678?"}],
             tools=[{"type": "function", "function": {"name": "calculator", "description": "Evaluate arithmetic.",
                     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                                    "required": ["expression"]}}}])
print(msg)   # content, tool_calls, reasoning_content
```

`model.chat` does one turn. It doesn't run tools or the checker, so use `chat.sh` or `serve.py` for those. The base
model is plain text completion; see its model card.

## How it works

**Architecture.** A decoder-only transformer where the middle is reused in a loop: 2 prelude blocks, 4 shared core
blocks run twice by default (1 to 10 at run time), then 2 coda blocks. Width 1,152, grouped-query attention (18
query heads, 3 key/value heads), rotary positions and a 32,768-token context. A copy head lets it copy a name or
number exactly from a tool result. Weights are 4-bit, and the tokenizer has 16,384 pieces.

**Fact redaction.** The pretraining text has names of people, organisations, places, events and works, plus dates,
numbers, money, citations and URLs, replaced with typed placeholders like `<|PER|><|id_003|>`. Each name word keeps
its ID for later mentions in the same document, so "Elizabeth Bennet ... Miss Bennet ... Elizabeth" keeps its links
while the names are gone. 15% of documents get invented names and values instead, so the model also sees normal
looking text. The first mention of each placeholder is left out of the loss, so the model learns to copy facts from
context and never to guess them. The code is `train/typed_redact.py`, `train/typed_corpus_build.py` and
`train/typed_corpus_pack.py`.

**Knowledge checker.** On its own the model almost never says it's unsure. A small separate head scores each answer
it gives after a tool result, and below a threshold the chat shows "I'm not sure about this one." and the links. It
ships with the chat model (`honesty_head.*`) and only works at 2 loops.

On held-out everyday questions ("who painted the Mona Lisa"), the model was right on 36 of 121. The checker showed
32 answers, 23 of them right. On 189 hard questions the model was right on 18, and the checker showed only 4.

## Results

Same questions, tools and graders for every model, through an OpenAI-style server. Full numbers are in
[BENCHMARKS.md](BENCHMARKS.md).

| | Kenchi 1 | Kenchi 2 | Gemma 4 E2B 4-bit |
|---|---|---|---|
| Memory, no tools | 6.6% | 9.8% | 54.7% |
| Reasoning, no tools | 0.5% | 3.7% | 92.2% |
| Language, no tools | 12.9% | 13.7% | 77.0% |
| Tools | 25.6% | 32.6% | 88.1% |
| **Overall** | **11.4%** | **15.0%** | **78.0%** |
| Size on disk | 1.85 GB | 0.10 GB | 2.46 GB |
| Speed (tokens/s) | 32 | 175 | 19 |

- Calculator: 98 of 98 big-number problems right, the same as Gemma (Kenchi 1: 25).
- Using a tool result: 34 of 98 (Kenchi 1: 0, Gemma: 97). Two-step tool use: 15 of 48 (Kenchi 1: 0, Gemma: 47).
- Trivia with search: 12 of 98, the same as Kenchi 1 (Gemma: 51). From memory Kenchi 2 gets 0 of 198, which is the
  point of the redaction.
- Saying "not sure" when search has no answer: 38 of 40 in its own chat with the checker on, the same as Gemma, but
  4 of 40 through the plain server without it (Kenchi 1: 29).
- Calling functions it never saw (BFCL) got worse: 15 of 198 (Kenchi 1: 86, Gemma: 168).
- Without tools it is close to zero on math and trivia.

## Limitations

- Search answers are right about a third of the time on everyday questions and about 1 in 10 on hard ones. It often
  quotes the wrong sentence from the right page.
- Follow-ups with "he" or "she" usually search the wrong page.
- Finding a fact past 8,000 tokens works about 1 time in 10.
- Exact calls to tools it never saw work about half the time.
- Redaction removes named facts, not all knowledge, so it can still be confidently wrong.
- A source link doesn't mean it read the source right. Open the link.
- English only.

## Training

The training code and environments are in `train/`: redaction, tokenizer, pretraining, the tool-use and math episode
generators, fine-tuning, RL, evaluation and the checker fit. [train/README.md](train/README.md) shows how to run them
on your own data. No training data is included.

Tests: `python -m pytest tests`.

## License

Everything in this repository is [CC0](LICENSE), so anyone can do anything with it. The base model weights are also
CC0. The chat model weights are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) because some of its
fine-tuning data is share-alike: use them for anything, with credit, and share changed weights under the same
license. The model cards and [bench/THIRD_PARTY_NOTICES.md](bench/THIRD_PARTY_NOTICES.md) have the third-party
notices.
