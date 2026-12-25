# Chat CLI of the sealed Qwen4-35B-A3B-FP8 RNGD engine (TASK-104). Start it with handoff/serving/task103/chat.sh (env, preflight, code root).
#   one shot:      bash chat.sh --prompt "TEXT" [--max-new-tokens 256] [--temperature 0.7 --top-p 0.95 --seed 1]
#   conversation:  bash chat.sh                (REPL; every turn re-renders the whole history with the chat template, resets the request state (U22) and prefills it all)
"""TASK-104 chat CLI on engine.py (engine numerics untouched: Engine.start_request / prefill / decode exactly as run_model.py `greedy` calls them).

Text in: Qwen4 tokenizer-compat of the snapshot (tokenizers + Jinja chat template; the reference tokenizer needs tiktoken / xgrammar, absent from the sealed env, and the env is not changed; the compat README
states the same rendered text, ids differ only when user text contains control-token strings) `apply_chat_template` of the full history, reasoning effort `--reasoning-effort` (default off: the generation prompt already holds the
empty think block, so the answer starts at once; with high/low/xhigh the model thinks first and the thinking is streamed too).
Text out: every generated token is detokenized at once and streamed to stdout (incomplete UTF-8 sequences are held back until complete). stdout carries ONLY the generated text;
engine phase lines, the load progress and one stats line per turn (prefill s, decode tok/s) go to stderr / are suppressed (`--verbose` shows the engine phase lines on stderr).
Stop: generation_config eos ids (<|im_end|> 248046, <|endoftext|> 248044), `--max-new-tokens`, Ctrl-C (turn dropped from the history).
Limit: prompt tokens + `--max-new-tokens` > 4608 (numerics certification and compile-cache shapes, state.CERTIFIED_MAX_TOKENS) -> warning, request refused (REPL: use /reset).
Cache: shared compile cache with ensure=True (a miss fails); `--allow-compile` lets a miss compile.
Sampling: `--temperature 0` (default) = greedy, the first index of torch.topk(logits, 64) as in run_model.py; > 0 = host softmax(logits / T) restricted to the tokenizer vocabulary, optional `--top-p`, `--seed`.
Verification aid `--token-ids-file PATH[#NAME[:LEN]]`: raw prompt ids instead of text (no template; PATH = JSON list of ints, or inputs_*.json with #NAME[:LEN] = first LEN ids of sequence NAME);
one generation, then the generated ids and their ids_sha256 (judge.py ids_sha: 8 byte little endian signed) go to stderr, comparable with `npu_tokens_sha256` of a run_model.py greedy record.
REPL commands: /reset (forget history), /exit (or EOF).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as eng  # noqa: E402  (file next to this one; engine.py loads state.py by file path)

S = eng.S
TASK_DIR = "/root/ksh/handoff/serving/task103"
SNAPSHOT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
TOPK = 64  # greedy pick = first index of topk(logits, 64), same call as run_model.py run_greedy


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompt", default=None, help="one shot: generate for this text and exit (without it: REPL)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-p", type=float, default=1.0, help="nucleus filter for --temperature > 0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--token-ids-file", default=None, help="verification aid: PATH[#NAME[:LEN]] raw prompt ids, one generation (see the module docstring)")
    ap.add_argument("--allow-compile", action="store_true", help="compile cache misses instead of failing (default: cache ensure=True)")
    ap.add_argument("--verbose", action="store_true", help="engine phase lines on stderr")
    ap.add_argument("--code-root", default=eng.CODE_ROOT_DEFAULT)
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--cache-dir", default="/root/ksh/cache/t103/fc/shared")
    ap.add_argument("--failure-dir", default=f"{TASK_DIR}/out/compile_failures/p5_engine")
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", default="", help="TASK-105: comma list of prompt lengths prefilled with eos ids + 2 decode steps right after the load, so every program is "
                    "loaded before the first turn (e.g. 100,300,2100,4200 covers P256/P1024/P2048 chunk 0, sparse chunks, dense and sparse decode); each turn resets the state")
    a = ap.parse_args(argv)
    if a.max_new_tokens < 1:
        ap.error("--max-new-tokens must be >= 1")
    if a.temperature < 0:
        ap.error("--temperature must be >= 0")
    if not (0 < a.top_p <= 1):
        ap.error("--top-p must be in (0, 1]")
    if a.token_ids_file and a.prompt is not None:
        ap.error("--token-ids-file and --prompt are exclusive")
    return a


def ids_sha(ids) -> str:
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def read_token_ids(spec: str) -> list[int]:
    path, _, sel = spec.partition("#")
    name, _, ln = sel.partition(":")
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        ids = [int(i) for i in doc]
    else:
        if not name:
            raise SystemExit(f"{path} holds named sequences: use PATH#NAME[:LEN]")
        seq = next((s for s in doc["sequences"] if s["name"] == name), None)
        if seq is None:
            raise SystemExit(f"sequence {name} not in {path}")
        ids = [int(i) for i in seq["ids"]]
        if len(ids) != seq["length"] or ids_sha_unsigned(ids) != seq["ids_sha256"]:
            raise SystemExit(f"sequence {name}: ids differ from the recorded length / sha256 ({path})")
    if ln:
        if not (1 <= int(ln) <= len(ids)):
            raise SystemExit(f"LEN {ln} outside [1, {len(ids)}]")
        ids = ids[: int(ln)]
    if not ids:
        raise SystemExit("empty token id list")
    return ids


def ids_sha_unsigned(ids) -> str:
    """inputs_*.json ids_sha256: 8 byte little endian per id (same bytes as ids_sha for non-negative ids)."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little") for i in ids)).hexdigest()


class Stream:
    """Streams detokenized text; bytes of an incomplete UTF-8 sequence (decoded as U+FFFD at the end) are held back until the next token completes them."""

    def __init__(self, tok, out):
        self.tok, self.out, self.pend = tok, out, []

    def push(self, i: int) -> None:
        self.pend.append(i)
        txt = self.tok.decode(self.pend)
        if txt.endswith("\ufffd"):
            return
        self.out.write(txt)
        self.out.flush()
        self.pend = []

    def finish(self) -> None:
        if self.pend:
            self.out.write(self.tok.decode(self.pend))
            self.out.flush()
            self.pend = []


class Sampler:
    def __init__(self, torch, temperature: float, top_p: float, seed: int, n_valid: int):
        self.torch, self.temp, self.top_p, self.n_valid = torch, temperature, top_p, n_valid
        self.gen = torch.Generator().manual_seed(seed)

    def pick(self, lg) -> int:
        torch = self.torch
        if self.temp <= 0:
            return int(torch.topk(lg, TOPK)[1][0])
        x = lg[: self.n_valid].float() / self.temp  # ids >= tokenizer vocabulary are padding rows of the lm_head
        p = torch.softmax(x, 0)
        if self.top_p < 1.0:
            sp, si = torch.sort(p, descending=True)
            keep = (torch.cumsum(sp, 0) - sp) < self.top_p  # the first token is always kept
            sp = sp * keep
            return int(si[torch.multinomial(sp / sp.sum(), 1, generator=self.gen)])
        return int(torch.multinomial(p, 1, generator=self.gen))


class Chat:
    def __init__(self, a, tok, e, torch, sampler: Sampler, stop: set[int], out):
        self.a, self.tok, self.e, self.torch, self.sampler, self.stop, self.out = a, tok, e, torch, sampler, stop, out
        self.think_o = tok.convert_tokens_to_ids("<think>")
        self.think_c = tok.convert_tokens_to_ids("</think>")
        self.turn = 0

    def generate(self, prompt: list[int]) -> tuple[list[int], str]:
        """One request: U22 reset, prefill the whole prompt, stream tokens. Returns (generated ids without the stop token, stop reason). Prints the stats line."""
        a, e, sampler = self.a, self.e, self.sampler
        self.turn += 1
        stream = Stream(self.tok, self.out)
        toks: list[int] = []
        t_dec, n_dec, reason = 0.0, 0, "length"
        e.start_request()
        t0 = time.perf_counter()
        lg = e.prefill(prompt)
        t_pre = time.perf_counter() - t0
        pos = len(prompt)
        try:
            while True:
                tid = sampler.pick(lg)
                if tid in self.stop:
                    reason = "stop"
                    break
                toks.append(tid)
                stream.push(tid)
                if len(toks) >= a.max_new_tokens:
                    break
                t1 = time.perf_counter()
                lg = e.decode(tid, pos)
                t_dec += time.perf_counter() - t1
                pos += 1
                n_dec += 1
        except KeyboardInterrupt:
            reason = "interrupted"
        stream.finish()
        self.out.write("\n")
        self.out.flush()
        rate = f"{n_dec / t_dec:.2f} tok/s" if n_dec else "n/a"
        log(f"[turn {self.turn}] prompt {len(prompt)} tok | prefill {t_pre:.2f} s ({len(prompt) / t_pre:.0f} tok/s) | generated {len(toks)} tok, decode {n_dec} steps in {t_dec:.2f} s = {rate} | end: {reason}")
        return toks, reason

    def assistant_message(self, prompt: list[int], toks: list[int]) -> dict:
        """History entry of a finished reply. The generation prompt ends with the prefilled <think> (+ </think> when thinking is off); the reply body = that prefill + generated ids."""
        pre = [self.think_o, self.think_c] if prompt[-1] == self.think_c else [self.think_o]
        body = pre + toks
        if self.think_c in body[1:]:
            k = body.index(self.think_c)
            return {"role": "assistant", "reasoning_content": self.tok.decode(body[1:k]), "content": self.tok.decode(body[k + 1:])}
        return {"role": "assistant", "reasoning_content": self.tok.decode(body[1:]), "content": ""}  # cut off while thinking

    def render(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, reasoning_effort=self.a.reasoning_effort, preserve_thinking=True)
        return self.tok.encode(text, add_special_tokens=False)

    def over_limit(self, n_prompt: int) -> bool:
        if n_prompt + self.a.max_new_tokens > S.CERTIFIED_MAX_TOKENS:
            log(f"WARNING: prompt {n_prompt} tok + --max-new-tokens {self.a.max_new_tokens} = {n_prompt + self.a.max_new_tokens} > {S.CERTIFIED_MAX_TOKENS} "
                f"(certified range and compile-cache shapes); request refused")
            return True
        return False

    def one_shot(self, text: str) -> int:
        prompt = self.render([{"role": "user", "content": text}])
        if self.over_limit(len(prompt)):
            return 2
        self.generate(prompt)
        return 0

    def repl(self, readline_out) -> int:
        messages: list[dict] = []
        interactive = sys.stdin.isatty()
        log("chat ready. /reset forgets the conversation, /exit (or Ctrl-D) ends.")
        while True:
            quiet, sys.stdout = sys.stdout, readline_out  # input() only edits lines when stdout is the real console
            try:
                line = input("You> " if interactive else "")
            except EOFError:
                return 0
            except KeyboardInterrupt:
                print(file=sys.stderr)
                return 0
            finally:
                sys.stdout = quiet
            line = line.strip()
            if not line:
                continue
            if line == "/exit":
                return 0
            if line == "/reset":
                messages = []
                log("history cleared")
                continue
            messages.append({"role": "user", "content": line})
            prompt = self.render(messages)
            if self.over_limit(len(prompt)):
                messages.pop()
                continue
            toks, reason = self.generate(prompt)
            if reason == "interrupted":
                messages.pop()
                continue
            messages.append(self.assistant_message(prompt, toks))


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        log(f"SETUP ERROR: FURIOSA_TORCH_PROFILE={os.environ.get('FURIOSA_TORCH_PROFILE')!r}, must be 'warn' before the furiosa import (KN-013); use chat.sh")
        return 2
    if not a.verbose:
        warnings.filterwarnings("ignore", category=FutureWarning)  # tcl deprecation notices of the kernel builds, dozens of lines per run
    prompt_ids = read_token_ids(a.token_ids_file) if a.token_ids_file else None
    real_out = sys.stdout
    sys.stdout = sys.stderr if a.verbose else open(os.devnull, "w")  # Runtime.phase prints one JSON line per phase to stdout; stdout stays clean for the reply
    rt = eng.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=not a.allow_compile, failure_dir=a.failure_dir, threads=a.threads, log_path=None)
    e = None
    rc = 1
    try:
        # importing transformers before Runtime made Runtime's "furiosa imported before the profile check" guard fire (job t104_chat_smoke2), so the tokenizer is loaded after Runtime and before the 40 layer load
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(os.path.join(a.snapshot, "tokenizer-compat"), clean_up_tokenization_spaces=False)
        with open(os.path.join(a.snapshot, "generation_config.json"), encoding="utf-8") as f:
            stop = {int(i) for i in (lambda v: v if isinstance(v, list) else [v])(json.load(f)["eos_token_id"])}
        stop.add(tok.convert_tokens_to_ids("<|im_end|>"))
        e = eng.Engine(rt, list(range(S.NUM_LAYERS)), a.sdk_layout, a.snapshot)
        log("loading 40 layers ...")
        t0 = time.perf_counter()
        e.load()
        log(f"loaded in {time.perf_counter() - t0:.1f} s (rss peak {rt.rss_gib()} GiB)")
        for n in [int(x) for x in a.warmup.split(",") if x.strip()]:
            if n + 2 > S.CERTIFIED_MAX_TOKENS:
                log(f"warmup length {n} skipped: over the certified {S.CERTIFIED_MAX_TOKENS} tokens")
                continue
            t1 = time.perf_counter()
            e.start_request()
            lg = e.prefill([S.EOS] * n)
            w_tok = int(rt.torch.argmax(lg))
            for p in (n, n + 1):
                w_tok = int(rt.torch.argmax(e.decode(w_tok, p)))
            log(f"warmup prefill {n} + 2 decode: {time.perf_counter() - t1:.1f} s")
        chat = Chat(a, tok, e, rt.torch, Sampler(rt.torch, a.temperature, a.top_p, a.seed, len(tok)), stop, real_out)
        if prompt_ids is not None:
            if chat.over_limit(len(prompt_ids)):
                return 2
            toks, _ = chat.generate(prompt_ids)
            log(f"[ids] tokens {toks}")
            log(f"[ids] ids_sha256 {ids_sha(toks)}")
            rc = 0
        elif a.prompt is not None:
            rc = chat.one_shot(a.prompt)
        else:
            rc = chat.repl(real_out)
    finally:
        sys.stdout = real_out
        if e is not None:
            e.close()
        rt.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
