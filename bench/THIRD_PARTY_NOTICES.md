# Third-party notices for the benchmark items

The per-item CSVs in `bench/results/` contain question and answer text from the datasets below. That text is not
covered by this repository's CC0 dedication; it stays under its own licence. TriviaQA items are listed by id only,
with no question or answer text.

| Categories | Dataset | Licence |
|---|---|---|
| 2 | MMLU (Hendrycks et al., 2021) | MIT |
| 3 | CommonsenseQA (Talmor et al., 2019) | MIT |
| 5 | GSM8K (Cobbe et al., 2021) | MIT |
| 7 | BIG-Bench Hard (Suzgun et al., 2022) | MIT |
| 8, 10 | SQuAD v1.1 (Rajpurkar et al., 2016) | CC BY-SA 4.0 |
| 13 | Berkeley Function Calling Leaderboard v3 (Gorilla project) | Apache License 2.0 |

## SQuAD v1.1

Questions, answers and paragraphs from SQuAD v1.1 by Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev and Percy
Liang (<https://rajpurkar.github.io/SQuAD-explorer/>), built on English Wikipedia articles, licensed under CC BY-SA
4.0 (<https://creativecommons.org/licenses/by-sa/4.0/>). In the long-context category the paragraphs were
concatenated and a generated sentence was inserted; long prompts are shortened to their final question in the CSVs.

## Berkeley Function Calling Leaderboard v3

Items from the Berkeley Function Calling Leaderboard (Gorilla project, UC Berkeley,
<https://github.com/ShishirPatil/gorilla>), licensed under the Apache License 2.0; a copy is in
[LICENSE-Apache-2.0.txt](LICENSE-Apache-2.0.txt). The items were reformatted into OpenAI-style tool requests.

## MIT-licensed datasets

MMLU: Copyright (c) 2020 Dan Hendrycks.
GSM8K: Copyright (c) 2021 OpenAI.
BIG-Bench Hard: Copyright (c) 2022 suzgunmirac.
CommonsenseQA (Alon Talmor, Jonathan Herzig, Nicholas Lourie and Jonathan Berant): released under the MIT License
as stated on its dataset card (<https://huggingface.co/datasets/tau/commonsense_qa>); no copyright line is published.

Each of the above is provided under the following licence:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
> to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of
> the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
> THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
> CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
> IN THE SOFTWARE.
