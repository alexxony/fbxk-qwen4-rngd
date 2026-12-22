"""fbxk OpenAI-style HTTP API (TASK-112) on the stdlib http.server (ThreadingHTTPServer: one thread per connection). No engine call here: handler
threads tokenize, call EngineHost.submit / cancel and read their own request's event queue.

Routes: GET /health (200 ready after the warm-up | 503), GET /v1/models, POST /v1/chat/completions, POST /v1/completions.
Request fields: messages (chat) | prompt (completions: text, or a list of token ids = raw prompt ids), max_tokens (default min(512, context limit - prompt tokens), set
in EngineHost.submit; max_completion_tokens is the same field), temperature (default 0 = greedy, chat.py's default and the path the engine is certified on; > 0 = sampling.RowSampler), top_p,
seed (random when absent), stop (string or list of strings, searched in the answer text), stream (SSE "data: {...}" chunks, then "data: [DONE]"),
stream_options.include_usage, reasoning_effort (chat template: off | low | high | xhigh; default = the server's --reasoning-effort).
Extensions for token-level checks (not OpenAI fields): return_token_ids (choices[0].token_ids = the engine's token ids), ignore_eos (no model stop id).
Not supported -> 400: n != 1, tools, logprobs, echo, a response_format other than text, non-text message parts.

Model stop ids (generation_config eos ids + <|im_end|>) end the request in the engine (finish_reason stop); the stop token is not part of the text, as in
chat.py. Stop strings are searched in the text here; a hit cancels the engine request and gives finish_reason stop (the text ends before the stop string).
Engine finish reasons: stop -> stop; length, position_cap -> length; cancelled (server stop) -> stop with "fbxk_finish_reason": "cancelled";
timeout -> 504; error -> 500 (stream: an error event, then [DONE]). t_arr of a request = perf_counter_ns when its POST was received.
Chat reasoning split = chat.py assistant_message: the generation prompt ends with the prefilled <think> (+ </think> when the effort is off); tokens
before the first generated </think> id are reasoning_content, the rest is content; a reply cut off while thinking has content "".
Text = chat.py Stream: every token is decoded at once; ids of an incomplete UTF-8 sequence (decode ends with U+FFFD) are held until complete. The
non-stream body is the concatenation of the same pieces, so stream and non-stream give the same text.
Limits: prompt tokens + max_tokens > the certified length (backend.limit: 32,768 / 16,384 from a matching --cert-verdict, else the engine's
state.CERTIFIED_MAX_TOKENS 4,608; backends.cert_limit) -> 400, never truncated; more than rows + --max-queue
requests open -> 429. Client gone (write error, or the socket closed while waiting) -> EngineHost.cancel: the row is freed.
"""
from __future__ import annotations

import json
import math
import queue
import random
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine_host import HostError, NotReady, OverLimit, QueueFull

MAX_BODY = 16 << 20  # request body bytes
MAX_STOP = 8  # stop strings per request
POLL_S = 0.2  # how often a waiting handler looks whether its client is gone
FINISH = {"stop": "stop", "length": "length", "position_cap": "length", "cancelled": "stop"}  # engine finish_reason -> OpenAI
UNSUPPORTED = (("n", (None, 1)), ("best_of", (None, 1)), ("tools", (None, [])), ("logprobs", (None, False, 0)), ("echo", (None, False)))


class ApiError(Exception):
    def __init__(self, status: int, message: str, etype: str = "invalid_request_error", code: str | None = None):
        super().__init__(message)
        self.status, self.message, self.etype, self.code = status, message, etype, code


class ClientGone(Exception):
    pass


class TextOut:
    """Token ids -> text pieces [("reasoning" | "content", text)] of one request: chat.py Stream hold-back, the </think> split, the stop strings."""

    def __init__(self, codec, think: bool, stop_ids, stop_strs):
        self.codec, self.think, self.stop_ids, self.stop_strs = codec, think, stop_ids, tuple(stop_strs)
        self.pend: list = []  # ids of an incomplete UTF-8 sequence
        self.held = ""  # answer text that may be the start of a stop string
        self.stopped = False  # a stop string was found
        self.token_ids: list = []

    def push(self, tok: int) -> list:
        self.token_ids.append(tok)
        if tok in self.stop_ids:  # the engine ends the request on this token; it is not text (chat.py generate)
            return []
        if self.think and tok == self.codec.think_close:
            out = self._flush_pend()
            self.think = False
            return out
        self.pend.append(tok)
        txt = self.codec.decode(self.pend)
        if txt.endswith("�"):
            return []
        self.pend = []
        return self._emit(txt)

    def end(self) -> list:
        out = self._flush_pend()
        if self.held and not self.stopped:
            out.append(("content", self.held))
            self.held = ""
        return out

    def _flush_pend(self) -> list:
        if not self.pend:
            return []
        txt, self.pend = self.codec.decode(self.pend), []
        return self._emit(txt)

    def _emit(self, txt: str) -> list:
        if not txt or self.stopped:
            return []
        if self.think:
            return [("reasoning", txt)]
        if not self.stop_strs:
            return [("content", txt)]
        buf = self.held + txt
        hit = min((i for i in (buf.find(s) for s in self.stop_strs) if i >= 0), default=-1)
        if hit >= 0:
            self.stopped, self.held = True, ""
            return [("content", buf[:hit])] if hit else []
        keep = 0  # longest tail of buf that is the start of a stop string
        for s in self.stop_strs:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:]
        return [("content", buf[: len(buf) - keep])] if len(buf) > keep else []


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _num(body: dict, key: str, default: float) -> float:
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ApiError(400, f"{key} must be a number")
    return float(v)


def _messages(body: dict) -> list:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ApiError(400, "messages must be a non-empty list")
    out = []
    for m in msgs:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ApiError(400, "every message needs a role")
        c = m.get("content")
        if isinstance(c, list):  # OpenAI content parts: text parts only
            if not all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in c):
                raise ApiError(400, "only text content parts are supported")
            c = "".join(p["text"] for p in c)
        if c is None:
            c = ""
        if not isinstance(c, str):
            raise ApiError(400, "message content must be a string or a list of text parts")
        msg = {"role": m["role"], "content": c}
        if isinstance(m.get("reasoning_content"), str):  # an earlier assistant turn (the template is rendered with preserve_thinking)
            msg["reasoning_content"] = m["reasoning_content"]
        out.append(msg)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fbxk"
    timeout = 120  # idle keep-alive connections and stuck writes end after this

    # ------------------------------------------------------------------ plumbing
    def log_message(self, fmt, *args):  # noqa: A003
        if self.server.verbose:
            print(f"[fbxk] {self.address_string()} {fmt % args}", file=sys.stderr, flush=True)

    def _json(self, status: int, obj: dict, headers: tuple = ()) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _error(self, e: ApiError) -> None:
        self.close_connection = True  # the request body may be unread
        self._json(e.status, {"error": {"message": e.message, "type": e.etype, "param": None, "code": e.code}},
                   (("Connection", "close"),) + ((("Retry-After", "1"),) if e.status == 429 else ()))

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(411, "Content-Length required") from None
        if n < 0 or n > MAX_BODY:
            raise ApiError(413, f"request body over {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ApiError(400, "request body is not valid JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "request body must be a JSON object")
        return body

    def _client_gone(self) -> bool:
        """True when the client closed its side (EOF readable on the socket). A client that half-closes after sending its request looks the same."""
        try:
            if hasattr(select, "poll"):
                p = select.poll()
                p.register(self.connection, select.POLLIN)
                if not p.poll(0):
                    return False
            elif not select.select([self.connection], [], [], 0)[0]:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _events(self, job):
        """This request's events up to and including 'done'. Raises ClientGone when the client went away while waiting."""
        checked = time.monotonic()
        while True:
            try:
                ev = job.events.get(timeout=POLL_S)
            except queue.Empty:
                ev = None
            now = time.monotonic()
            if now - checked >= POLL_S:
                checked = now
                if self._client_gone():
                    raise ClientGone
            if ev is not None:
                yield ev
                if ev.kind == "done":
                    return

    # ------------------------------------------------------------------ routes
    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        srv = self.server
        if path == "/health":
            st = srv.host.stats()
            ok = st["state"] == "ready"
            self._json(200 if ok else 503, {"status": st.pop("state"), "model": srv.model_name, "error": srv.host.error, **st})
        elif path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": srv.model_name, "object": "model", "created": srv.created, "owned_by": "fbxk"}]})
        else:
            self._error(ApiError(404, f"no route GET {path}", code="not_found"))

    def do_POST(self):  # noqa: N802
        t_arr = time.perf_counter_ns()  # the scheduler clock (s2_scheduler.py:74) at receipt: never in the future
        path = self.path.split("?", 1)[0].rstrip("/")
        try:
            if path not in ("/v1/chat/completions", "/v1/completions"):
                raise ApiError(404, f"no route POST {path}", code="not_found")
            body = self._body()
            with self.server.busy:  # counted so a shutdown can let the answers finish
                self.server.inflight += 1
            try:
                self._generate(path == "/v1/chat/completions", body, t_arr)
            finally:
                with self.server.busy:
                    self.server.inflight -= 1
        except ApiError as e:
            self._error(e)

    # ------------------------------------------------------------------ generation
    def _prepare(self, chat: bool, body: dict, t_arr: int):
        """Validate, tokenize and submit: (job, TextOut, stream, usage_chunk, return_ids). Raises ApiError with nothing submitted."""
        srv = self.server
        host, be = srv.host, srv.host.backend
        if host.state != "ready":
            raise ApiError(503, f"engine {host.state}", "server_error", "not_ready")
        codec = be.codec
        for key, allowed in UNSUPPORTED:
            if body.get(key) not in allowed:
                raise ApiError(400, f"{key} is not supported")
        rf = body.get("response_format")
        if rf is not None and not (isinstance(rf, dict) and rf.get("type") == "text"):
            raise ApiError(400, "response_format other than text is not supported")
        max_tokens = body.get("max_completion_tokens") if body.get("max_tokens") is None else body.get("max_tokens")
        if max_tokens is not None and (not _is_int(max_tokens) or max_tokens < 1):
            raise ApiError(400, "max_tokens must be an integer >= 1")
        temperature, top_p = _num(body, "temperature", 0.0), _num(body, "top_p", 1.0)
        if temperature < 0 or not 0 < top_p <= 1:
            raise ApiError(400, "temperature must be >= 0 and top_p in (0, 1]")
        seed = body.get("seed")
        if seed is None:
            seed = random.getrandbits(31)
        elif not _is_int(seed) or not 0 <= seed < 2**63:
            raise ApiError(400, "seed must be an integer in [0, 2^63)")
        stop = body.get("stop")
        stop = [] if stop is None else [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or len(stop) > MAX_STOP or not all(isinstance(s, str) and s for s in stop):
            raise ApiError(400, f"stop must be a non-empty string or a list of up to {MAX_STOP} of them")
        think = False
        if chat:
            effort = body.get("reasoning_effort", srv.reasoning_effort)
            if effort not in codec.efforts:
                raise ApiError(400, f"reasoning_effort must be one of {', '.join(codec.efforts)}")
            msgs = _messages(body)
            try:
                ids = codec.render_chat(msgs, effort)
            except Exception as ex:  # noqa: BLE001 - the chat template refuses the messages (role order, ...)
                raise ApiError(400, f"chat template: {type(ex).__name__}: {str(ex)[:300]}") from None
            think = bool(ids) and ids[-1] != codec.think_close  # chat.py assistant_message: the prompt ends with <think> unless thinking is off
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
                prompt = prompt[0]
            if isinstance(prompt, str):
                ids = codec.encode(prompt)
            elif isinstance(prompt, list) and prompt and all(_is_int(i) and 0 <= i < codec.n_valid for i in prompt):
                ids = prompt  # raw prompt token ids
            else:
                raise ApiError(400, "prompt must be a string or a list of token ids (one prompt per request)")
        if not ids:
            raise ApiError(400, "empty prompt")
        stop_ids = frozenset() if body.get("ignore_eos") is True else codec.stop_ids
        try:
            picker = be.make_picker(temperature, top_p, seed)
        except ValueError as ex:
            raise ApiError(400, str(ex)) from None
        try:
            job = host.submit(ids, max_tokens, stop_ids, picker, t_arr)
        except OverLimit as ex:
            raise ApiError(400, str(ex), code="context_length_exceeded") from None
        except QueueFull as ex:
            raise ApiError(429, f"server queue is full: {ex}", "rate_limit_error", "queue_full") from None
        except NotReady as ex:
            raise ApiError(503, str(ex), "server_error", "not_ready") from None
        except HostError as ex:
            raise ApiError(500, str(ex), "server_error") from None
        so = body.get("stream_options")
        return (job, TextOut(codec, think, stop_ids, stop), body.get("stream") is True, isinstance(so, dict) and so.get("include_usage") is True,
                body.get("return_token_ids") is True)

    def _generate(self, chat: bool, body: dict, t_arr: int) -> None:
        job, out, stream, usage_chunk, ret_ids = self._prepare(chat, body, t_arr)
        srv = self.server
        base = {"id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex, "object": "chat.completion" if chat else "text_completion",
                "created": int(time.time()), "model": srv.model_name}
        n_prompt = len(job.request.ids)
        text = {"reasoning": [], "content": []}
        state = {"started": False, "sent_ids": 0}
        ext: dict = {}  # fbxk extension fields of the final choice ("fbxk_finish_reason": "cancelled")

        def choice(delta: dict, finish) -> dict:
            ch = {"index": 0, "delta": delta} if chat else {"index": 0, "text": delta.get("content", "")}
            if ret_ids:
                ch["token_ids"], state["sent_ids"] = out.token_ids[state["sent_ids"]:], len(out.token_ids)
            return {**ch, "logprobs": None, "finish_reason": finish, **ext}

        def sse(obj) -> None:
            self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")) + b"\n\n")
            self.wfile.flush()

        def chunk(delta: dict, finish=None) -> None:
            sse({**base, "object": "chat.completion.chunk" if chat else "text_completion", "choices": [choice(delta, finish)]})

        def emit(pieces: list) -> None:
            for kind, txt in pieces:
                text[kind].append(txt)
            if not stream:
                return
            for kind, txt in pieces:
                chunk({"reasoning_content" if kind == "reasoning" else "content": txt})
            if ret_ids and not pieces and state["sent_ids"] < len(out.token_ids):  # held-back ids still go out with their token
                chunk({})

        def usage(n_out: int) -> dict:
            return {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}

        finish = failure = None
        n_out, ended = 0, False
        try:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")  # no Content-Length: the body ends with the connection
                self.end_headers()
                self.close_connection = True
                state["started"] = True
                if chat:
                    chunk({"role": "assistant", "content": ""})
            for ev in self._events(job):
                if ev.kind == "token":
                    emit(out.push(ev.token))
                    if out.stopped:  # stop string: the engine request is no longer needed
                        srv.host.cancel(job)
                        finish, n_out = "stop", len(out.token_ids)
                        break
                else:
                    ended = True
                    emit(out.end())
                    n_out = ev.usage["completion_tokens"]
                    if out.stopped:
                        finish = "stop"
                    elif ev.finish_reason in FINISH:
                        finish = FINISH[ev.finish_reason]
                        if ev.finish_reason == "cancelled":
                            ext["fbxk_finish_reason"] = "cancelled"
                    else:
                        failure = (ev.finish_reason, ev.error or ev.finish_reason)
            if failure is not None:
                err = ApiError(504 if failure[0] == "timeout" else 500, f"engine {failure[0]}: {failure[1]}", "server_error",
                               failure[0])
                if not stream:
                    raise err
                sse({"error": {"message": err.message, "type": err.etype, "param": None, "code": err.code}})
                sse(b"[DONE]")
                return
            if stream:
                chunk({}, finish)
                if usage_chunk:
                    sse({**base, "object": "chat.completion.chunk" if chat else "text_completion", "choices": [], "usage": usage(n_out)})
                sse(b"[DONE]")
                return
            if chat:
                msg = {"role": "assistant", "content": "".join(text["content"]), "reasoning_content": "".join(text["reasoning"]) or None}
                ch = {"index": 0, "message": msg}
            else:
                ch = {"index": 0, "text": "".join(text["content"])}
            if ret_ids:
                ch["token_ids"] = list(out.token_ids)
            self._json(200, {**base, "choices": [{**ch, "logprobs": None, "finish_reason": finish, **ext}], "usage": usage(n_out)})
        except (ClientGone, OSError):  # client went away (also a write timeout)
            self.close_connection = True
        finally:
            if not ended:  # no done event read: the engine request may still hold a row (cancel is a no-op for an ended one)
                srv.host.cancel(job)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, addr, host, model_name: str = "fbxk", reasoning_effort: str = "off", verbose: bool = False):
        super().__init__(addr, Handler)
        self.host, self.model_name, self.reasoning_effort, self.verbose, self.created = host, model_name, reasoning_effort, verbose, int(time.time())
        self.busy, self.inflight = threading.Lock(), 0  # generation requests being answered

    def drain(self, timeout: float = 2.0) -> bool:
        """After EngineHost.run() returned: wait until the handlers of the ended requests have written their last event."""
        end = time.monotonic() + timeout
        while self.inflight and time.monotonic() < end:
            time.sleep(0.01)
        return not self.inflight

    def handle_error(self, request, client_address):  # a client that vanished mid-request is not worth a traceback
        if self.verbose or not isinstance(sys.exc_info()[1], (OSError, ClientGone)):
            super().handle_error(request, client_address)
