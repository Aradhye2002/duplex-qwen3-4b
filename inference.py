#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run Duplex-Qwen3-4B frame by frame, one frame every 80 ms of conversation.

Two modes:

  selfplay  Two copies of the model talk to each other, one with an assistant prompt and one with a
            user prompt. Each copy hears the other's words two frames (160 ms) after they are written.
  replay    The model plays one side of a recorded conversation from the training frames and hears
            the other side as it was recorded. The recording does not react to what the model says.

Examples:

  python inference.py selfplay --record m04176_r0
  python inference.py selfplay --record m04176_r0 --no-opener --seed 1
  python inference.py selfplay --assistant-prompt "You are Milo, ..." --user-prompt "You are Priya, ..."
  python inference.py replay --record m11392_r0 --json m11392.json

`--record` takes an id from the training frames (https://huggingface.co/datasets/aradhye/duplex-frames);
in selfplay the assistant-role record and its user-role counterpart (id ending in `_u`) give the two prompts.

Needs torch, transformers (4.51 or later, below 5.40), peft and huggingface_hub. The weights take about
10 GB of GPU memory: the base model in bfloat16, the adapters and the user table in float32.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = "aradhye/duplex-qwen3-4b"
BASE = "Qwen/Qwen3-4B-Instruct-2507"
FRAMES_REPO, FRAMES_FILE = "aradhye/duplex-frames", "data/frames.jsonl"
FRAME_S = 0.08

# The model's own channel: a token id, or one of these (PAD and EPAD as in the frames dataset).
PAD, EPAD, START = -1, -2, -3  # rows 0, 1, 2 of agent_special
T_PAD, T_EPAD, T_WORD = 0, 1, 2  # type-head order


class Duplex:
    """The frozen base model with the LoRA adapters, plus the new pieces in duplex.pt."""

    def __init__(self, repo: str, base: str, device: str):
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = repo if os.path.isdir(repo) else snapshot_download(repo)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(base)
        lm = AutoModelForCausalLM.from_pretrained(base).to(self.device, self.dtype)
        lm = PeftModel.from_pretrained(lm, os.path.join(path, "adapter")).get_base_model().eval()
        self.body, self.lm_head = lm.model, lm.lm_head
        self.E = lm.get_input_embeddings().weight  # frozen, tied to lm_head
        state = torch.load(os.path.join(path, "duplex.pt"), map_location="cpu", weights_only=True)
        self.io = {k: v.to(self.device) for k, v in state.items()}

    def autocast(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def prefix_ids(self, system_prompt: str) -> list[int]:
        """The ChatML system turn (left out when the prompt is empty), then the assistant header."""
        ids = []
        if system_prompt:
            ids += self.tok.encode(f"<|im_start|>system\n{system_prompt}<|im_end|>\n", add_special_tokens=False)
        return ids + self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)


class Speaker:
    """One copy of the model with its own KV cache. Call step() once per frame."""

    @torch.no_grad()
    def __init__(self, m: Duplex, system_prompt: str, generator: torch.Generator, timing_temperature: float):
        self.m, self.generator, self.temperature = m, generator, timing_temperature
        ids = torch.tensor(m.prefix_ids(system_prompt), device=m.device)
        with m.autocast():  # on the prompt, only the model's own channel carries tokens
            self.past = m.body(inputs_embeds=m.E[ids][None], use_cache=True).past_key_values
        self.prev = START

    @torch.no_grad()
    def step(self, heard: int | None) -> int:
        """`heard`: the other side's token arriving in this frame, or None. Returns a token id, PAD or EPAD."""
        m, io = self.m, self.m.io
        own = io["agent_special.weight"][-self.prev - 1] if self.prev < 0 else m.E[self.prev].float()
        other = io["user_pad"] if heard is None else io["user_table.weight"][heard]
        with m.autocast():
            out = m.body(inputs_embeds=(own + other).to(m.dtype)[None, None],
                         past_key_values=self.past, use_cache=True)
            h = out.last_hidden_state[0, -1]
            kind = F.linear(h.float(), io["type_head.weight"], io["type_head.bias"]).float()
            # EPAD grammar: no word straight after PAD or START, and EPAD is always followed by a word.
            if self.prev in (PAD, START):
                kind[T_WORD] = float("-inf")
            if self.prev == EPAD:
                kind[T_PAD] = kind[T_EPAD] = float("-inf")
            if self.temperature > 0:  # timing is sampled, the word is greedy
                probs = (kind / self.temperature).softmax(-1).cpu()
                choice = torch.multinomial(probs, 1, generator=self.generator).item()
            else:
                choice = kind.argmax().item()
            word = m.lm_head(h).argmax().item() if choice == T_WORD else None
        self.past = out.past_key_values
        self.prev = word if choice == T_WORD else (PAD if choice == T_PAD else EPAD)
        return self.prev


def self_play(m, prompts, n_frames, delay, generator, temperature, progress):
    a = Speaker(m, prompts["assistant"], generator, temperature)
    b = Speaker(m, prompts["user"], generator, temperature)
    out = {"assistant": [], "user": []}

    def heard(channel: list[int], j: int) -> int | None:
        return channel[j] if j >= 0 and channel[j] >= 0 else None

    for k in range(n_frames):
        heard_a, heard_b = heard(out["user"], k - delay), heard(out["assistant"], k - delay)
        out["assistant"].append(a.step(heard_a))
        out["user"].append(b.step(heard_b))
        progress(k + 1, n_frames)
    return out


def replay(m, record, n_frames, generator, temperature, progress):
    speaker = Speaker(m, record["system_prompt"], generator, temperature)
    recorded = record["user"]  # the input channel: a token id, or -1 when no new token arrives
    out = []
    for k in range(n_frames):
        x = recorded[k] if k < len(recorded) else -1
        out.append(speaker.step(None if x < 0 else x))
        progress(k + 1, n_frames)
    return {"model": out, "input": recorded[:n_frames]}


def utterances(tokens: list[int], tok, gap_s: float) -> list[tuple[float, float, str]]:
    """Runs of word tokens with no silence longer than `gap_s`, as (start s, end s, text)."""
    runs, run, last = [], [], -1
    for k, t in enumerate(tokens):
        if t < 0:
            continue
        if run and (k - last - 1) * FRAME_S > gap_s:
            runs.append(run)
            run = []
        run.append((k, t))
        last = k
    if run:
        runs.append(run)
    return [(r[0][0] * FRAME_S, (r[-1][0] + 1) * FRAME_S, tok.decode([t for _, t in r]).strip()) for r in runs]


def transcript(channels: dict[str, list[int]], labels: dict[str, str], tok, gap_s: float) -> list[dict]:
    lines = []
    for name, tokens in channels.items():
        for start, end, text in utterances(tokens, tok, gap_s):
            lines.append({"speaker": labels[name], "start": round(start, 2), "end": round(end, 2), "text": text})
    return sorted(lines, key=lambda line: (line["start"], line["speaker"]))


def find_records(path: str | None, ids: set[str]) -> dict[str, dict]:
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(FRAMES_REPO, FRAMES_FILE, repo_type="dataset")
    found = {}
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if record["id"] in ids:
                found[record["id"]] = record
    missing = ids - found.keys()
    if missing:
        sys.exit(f"not in {path}: {', '.join(sorted(missing))}")
    return found


def without_opener(record: dict) -> str:
    """The record's system prompt with its opener line (and the blank line before it) removed."""
    prompt, line = record["system_prompt"], record["opener_line"]
    return prompt[: -len(line)].rstrip("\n") if line and prompt.endswith(line) else prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["selfplay", "replay"])
    parser.add_argument("--record", help="a record id from the training frames, e.g. m04176_r0")
    parser.add_argument("--assistant-prompt", help="selfplay: system prompt of the assistant copy")
    parser.add_argument("--user-prompt", help="selfplay: system prompt of the user copy")
    parser.add_argument("--no-opener", action="store_true", help="remove the opener lines from the records' prompts")
    parser.add_argument("--seconds", type=float, help="length to generate (selfplay: 120; replay: the recording)")
    parser.add_argument("--delay", type=int, default=2, help="selfplay: frames before a copy hears the other (2)")
    parser.add_argument("--timing-temperature", type=float, default=1.0, help="temperature of PAD/EPAD/WORD (1.0)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gap", type=float, default=0.7, help="transcript: silence (s) that starts a new line (0.7)")
    parser.add_argument("--repo", default=REPO, help="model repository id or a local copy of it")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--frames", help="local copy of frames.jsonl (default: download it)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json", help="also write the prompts, both channels and the transcript here")
    args = parser.parse_args()

    # Prompts first, so that mistakes show up before the model loads.
    if args.mode == "selfplay":
        if args.record:
            base_id = args.record[:-2] if args.record.endswith("_u") else args.record
            records = find_records(args.frames, {base_id, base_id + "_u"})
            assistant, user = records[base_id], records[base_id + "_u"]
            if (assistant["role"], user["role"]) != ("assistant", "user"):
                sys.exit(f"{base_id} and {base_id}_u are not an assistant/user pair")
            take = without_opener if args.no_opener else (lambda r: r["system_prompt"])
            prompts = {"assistant": take(assistant), "user": take(user)}
        elif args.assistant_prompt is not None and args.user_prompt is not None:
            prompts = {"assistant": args.assistant_prompt, "user": args.user_prompt}
        else:
            sys.exit("selfplay needs --record, or both --assistant-prompt and --user-prompt")
        n_frames = round((args.seconds or 120.0) / FRAME_S)
    else:
        if not args.record:
            sys.exit("replay needs --record")
        record = find_records(args.frames, {args.record})[args.record]
        if args.no_opener:
            record = dict(record, system_prompt=without_opener(record))
        prompts = {record["role"]: record["system_prompt"]}
        n_frames = record["n_frames"] if args.seconds is None else round(args.seconds / FRAME_S)

    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    print(f"loading {args.repo} on {args.device} ...", file=sys.stderr)
    m = Duplex(args.repo, args.base, args.device)

    began = time.time()

    def progress(k: int, n: int) -> None:
        if k % 125 == 0 or k == n:
            print(f"\r  {k * FRAME_S:6.1f} s of {n * FRAME_S:.1f} s", end="", file=sys.stderr, flush=True)

    if args.mode == "selfplay":
        channels = self_play(m, prompts, n_frames, args.delay, generator, args.timing_temperature, progress)
        labels = {"assistant": "A", "user": "B"}
        print("\nA: assistant copy, B: user copy", file=sys.stderr)
    else:
        channels = replay(m, record, n_frames, generator, args.timing_temperature, progress)
        labels = {"model": "model", "input": "heard"}
        print(f"\nmodel: {record['role']} side of {record['id']}; heard: the recorded other side, "
              "timed as it arrives", file=sys.stderr)
    elapsed = time.time() - began
    print(f"{n_frames * FRAME_S:.1f} s of conversation in {elapsed:.1f} s\n", file=sys.stderr)

    lines = transcript(channels, labels, m.tok, args.gap)
    width = max([len(line["speaker"]) for line in lines] + [1])
    for line in lines:
        print(f"{line['start']:7.2f}-{line['end']:<7.2f} {line['speaker']:<{width}}  {line['text']}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"mode": args.mode, "record": args.record, "seed": args.seed,
                       "timing_temperature": args.timing_temperature, "frame_s": FRAME_S,
                       "prompts": prompts, "channels": channels, "transcript": lines}, f, indent=1)


if __name__ == "__main__":
    main()
