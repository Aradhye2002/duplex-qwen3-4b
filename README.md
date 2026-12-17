# Duplex-Qwen3-4B

**A full-duplex language model that listens while it speaks.**

📄 [Technical report](report/Duplex-Qwen3-4B-Technical-Report.pdf) · 🤗 [Model](https://huggingface.co/aradhye/duplex-qwen3-4b) · 💬 [Conversations](https://huggingface.co/datasets/aradhye/duplex-conversations) · 🧮 [Training frames](https://huggingface.co/datasets/aradhye/duplex-frames)

Duplex-Qwen3-4B is built from `Qwen/Qwen3-4B-Instruct-2507` and runs on an **80 ms clock**. In every frame it
reads one token from the other speaker, whose words arrive as they are heard, and writes one token of its own,
either a word piece or silence. It can therefore start before the other side has finished, keep talking through a
"mm-hmm", stop when it is interrupted, wait through a pause in an unfinished sentence, and settle a simultaneous
start with a few words ("Sorry, go ahead.").

Every training conversation was used from both sides, so the same checkpoint plays **the assistant or the user**.
The role is set by the system prompt. Two copies can talk to each other in **self-play**.

Its input and output are token streams on a speech-rate clock, so it is designed as the conversational core of an
**open-source full-duplex speech-to-speech model**. A streaming recogniser or a speech encoder can feed its input
channel, and its time-aligned output can drive a streaming synthesiser or serve as the text stream of an audio
decoder. The [technical report](report/Duplex-Qwen3-4B-Technical-Report.pdf) describes both options; neither is
part of this release.

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (frozen) |
| Trained | LoRA adapters (132.1 M parameters), a user token table (389.0 M) and 18 K new parameters |
| Clock | 80 ms per frame (12.5 Hz), one token in and one token out per frame |
| Training data | 4,237 synthetic conversations (65.8 h) and 1,000 synthetic collisions, each in both roles |
| Language | English |
| License | Apache 2.0 |

## Highlights

- **Controllable openings.** A line at the end of the system prompt sets who speaks first. Told to speak first,
  the model starts within 1 s in 99–100% of held-out openings. Told to wait, it never does.
- **Collisions settled in self-play.** With no opener line, two copies sometimes start at once, as people do. 12 of
  14 such collisions settle to one speaker, 9 of them with a spoken backoff, after a median overlap of 0.48 s.
- **Backoffs have a reason.** Of 60 backoff phrases in about 70 minutes of self-play, 36 came within 3 s of an
  overlap and 14 answered the other side's backoff. Backchannels over the model's speech do not trigger one.
- **Spoken timing rules.** Asked to say "next" whenever the user is done, the assistant does so 0.4–1.1 s after each
  of the user's next four utterances, and never while the user is speaking.

## Quick start

`inference.py` runs the model frame by frame. It downloads the weights from
[Hugging Face](https://huggingface.co/aradhye/duplex-qwen3-4b) and needs a GPU with about 10 GB of memory. With
`--record`, the prompts come from a record of the
[training frames](https://huggingface.co/datasets/aradhye/duplex-frames), which the script downloads (85 MB).

```bash
pip install -r requirements.txt

# Self-play: two copies on the two prompts of a held-out conversation (records m04176_r0 and m04176_r0_u)
python inference.py selfplay --record m04176_r0

# The same prompts without their opener lines, so neither copy is told who speaks first
python inference.py selfplay --record m04176_r0 --no-opener --seed 1

# Your own prompts, for one minute
python inference.py selfplay --assistant-prompt "You are Milo, ..." --user-prompt "You are Priya, ..." --seconds 60

# Replay: the model plays the assistant side of a recorded conversation and hears the user as recorded
python inference.py replay --record m11392_r0 --json m11392.json
```

The script prints a transcript with start and end times for both sides. `--json` also saves the prompts and both
token channels, frame by frame. `--timing-temperature` sets the temperature of the PAD / EPAD / WORD choice (1.0
by default; 0 is greedy), and `--delay` sets how many frames pass before one copy hears the other (2, or 160 ms).
In replay the recording does not react to what the model says, so the transcript shows what the model would say
at each moment, not a real conversation.

## How it works

Each frame's input is the sum of two embeddings: the other speaker's token, looked up in a trained copy `U` of the
embedding table, and the model's own previous token, looked up in the frozen table `E` (or in three new vectors for
PAD, EPAD and START):

```
e_t = U[x_t] + A[y_{t-1}],     A[y] = E[y] for words,  s_y for y in {PAD, EPAD, START}
```

The output head is **factored**. A new three-way type head decides between PAD (silence or nothing new), EPAD (a
word follows in the next frame) and WORD. The base model's own vocabulary head, tied to `E` and kept frozen, picks
the word piece on WORD frames only:

```
P(PAD) = π_PAD,   P(EPAD) = π_EPAD,   P(w) = π_WORD · softmax(E h_t)_w,   π = softmax(W h_t + b)
```

The [model card](https://huggingface.co/aradhye/duplex-qwen3-4b) has the weight layout, a minimal frame loop,
the training settings and the evaluation tables. The [technical report](report/Duplex-Qwen3-4B-Technical-Report.pdf)
describes the data pipeline, the model, the results and transcripts of self-play.

## Repository

| Path | Contents |
|---|---|
| `inference.py` | the frame loop, with self-play and replay modes |
| `requirements.txt` | Python dependencies |
| `report/Duplex-Qwen3-4B-Technical-Report.pdf` | the technical report |
| `report/` | LaTeX source of the report (`latexmk -pdf main.tex`, pdfLaTeX, TeX Live 2025) |
| `LICENSE` | Apache License 2.0 |

The weights are on [Hugging Face](https://huggingface.co/aradhye/duplex-qwen3-4b), and so are the
[conversations](https://huggingface.co/datasets/aradhye/duplex-conversations) and the
[training frames](https://huggingface.co/datasets/aradhye/duplex-frames).

## Limitations

- **Synthetic data.** Every training conversation was written by an LLM and timed with TTS speech. The timing
  distributions come from real telephone calls, but the language is scripted, and the voices used for timing are
  clones of read speech.
- **Synthetic evaluation.** There is no human evaluation and no standard full-duplex benchmark, because those take
  speech in and out. Self-play can hide errors that a person would expose, since both copies share their training.
- **Knowledge and instruction following** outside the turn-taking cases have not been benchmarked. The adapters
  change the hidden states the frozen vocabulary head reads. Facts in the training conversations were checked only
  by an LLM judge. The safety behaviour of the adapted model has not been evaluated.
- **Words, not sounds.** The other speaker's words arrive only when each word ends, so the model cannot react to
  the first syllable of an interruption, and it hears no prosody, laughter or breathing.
- **Known failure modes.** Conversations may not end at the goodbye and can restart the opening; politeness loops
  ("Sorry, go on." / "No, you go ahead.") can last tens of seconds; the model sometimes repeats itself or echoes
  the other side; rules can be applied beyond their scope; words can be garbled when both sides talk at once.
- **Scope.** English only, one model size, one training run. Conversations longer than four minutes are untested.
  The assistant's timing (a 200–600 ms reply, a 4–6 s wait after an unfinished sentence) reflects design choices
  for an assistant rather than measurements of people.

This is a research model for studying turn-taking and for building full-duplex speech systems. It is not a
finished assistant.

## License

The code in this repository and the model weights are released under the [Apache License 2.0](LICENSE), the
license of the base model. The two datasets are released under CC BY 4.0.

## Data provenance

The scripts were written and judged by commercial LLMs, and the voices used to time them were cloned from
LibriSpeech. The base model and the TTS, recognition and alignment models are released under Apache 2.0. All
speakers are fictional; system prompts contain invented personal details such as names, towns and pets. No audio
is released.

## Citation

```bibtex
@techreport{duplexqwen3_2026,
  title       = {Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks},
  year        = {2026},
  month       = dec,
  type        = {Technical Report},
  url         = {https://huggingface.co/aradhye/duplex-qwen3-4b/blob/main/Duplex-Qwen3-4B-Technical-Report.pdf}
}
```
