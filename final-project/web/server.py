"""SymCode Lab: a local web demo that streams every method side by side.

The methods themselves are not reimplemented here. The server calls the same
functions, prompts, executor and grader as ``run_ollama_benchmark.py`` and only
swaps in an LLM client that streams, so the demo shows the benchmark pipeline.

Generated Python runs on this machine and is not sandboxed: keep the default
127.0.0.1 binding unless the host is disposable.
"""

import errno
import json
import mimetypes
import os
import queue
import random
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import requests

WEB = Path(__file__).resolve().parent
PROJECT = WEB.parent
ENV_FILE = PROJECT.parent / ".env"
STATIC = WEB / "static"
FONTS = PROJECT / "slide-report" / "fonts"
sys.path.insert(0, str(PROJECT))

import run_ollama_benchmark as bench  # noqa: E402
from method.ollama_model import OllamaRunner  # noqa: E402

# Generated scripts inherit this process's environment, so the key must not be in it.
_ENV_KEY = os.environ.pop("OLLAMA_API_KEY", "")

METHODS = [
    {"id": "CoT", "desc": "Suy luận từng bước bằng lời", "group": "Prose"},
    {"id": "Decomposition", "desc": "Chia thành các bài toán con", "group": "Prose"},
    {"id": "SymCode", "desc": "Sinh code SymPy, chạy, tự sửa lỗi", "group": "Code"},
    {"id": "PlanOnly", "desc": "Lập kế hoạch → SymCode", "group": "Code"},
    {"id": "SymPlanner", "desc": "Trích xuất → Kế hoạch → SymCode", "group": "Code"},
    {"id": "SymCode-NoVerify", "desc": "Ablation: bỏ bước kiểm chứng", "group": "Mở rộng"},
    {"id": "SymCode-NoSymPy", "desc": "Ablation: chỉ dùng Python số", "group": "Mở rộng"},
    {"id": "SymCode-Geo", "desc": "Hình học → tọa độ, kiểm từng giả thiết", "group": "Mở rộng"},
]
METHOD_IDS = {m["id"] for m in METHODS}
PROSE = {"CoT", "Decomposition"}
DATASETS = {
    "aime25": "AIME 2025",
    "aime24": "AIME 2024",
    "math500": "MATH-500",
    "olympiadbench200": "OlympiadBench-200",
    "scibench_physics": "SciBench Physics",
}
THINK = {"low": "low", "medium": "medium", "high": "high", "true": True, "false": False}


def setting(name: str, default: str = "") -> str:
    """Environment first, then .env. Re-read each time, so editing .env needs no restart."""
    value = _ENV_KEY if name == "OLLAMA_API_KEY" else os.environ.get(name, "")
    if value.strip():
        return value.strip()
    try:
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return default
    for line in lines:
        key, sep, val = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name and val.strip():
            return val.strip().strip("'\"")
    return default


def base_url() -> str:
    return setting("OLLAMA_BASE_URL", "https://ollama.com").rstrip("/")


def auth_headers() -> Dict[str, str]:
    key = setting("OLLAMA_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


# ------------------------------------------------------------ running a method

class Cancelled(Exception):
    pass


class StreamingRunner(OllamaRunner):
    """``OllamaRunner`` whose ``chat`` reports each token through ``emit``."""

    def __init__(self, stages: List[str], emit: Callable[..., None], cancel: threading.Event, **kwargs):
        super().__init__(**kwargs)
        self.stages, self.emit, self.cancel = stages, emit, cancel
        self.calls = self.tokens = 0

    def _pause(self, seconds: float) -> None:
        if self.cancel.wait(seconds):
            raise Cancelled()

    def chat(self, messages, max_new_tokens_override=None) -> Dict[str, Any]:
        # Calls past the known stages are self-debug turns.
        kind = self.stages[self.calls] if self.calls < len(self.stages) else "debug"
        self.calls += 1
        prompt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = (prompt + "\n\n" if prompt else "") + messages[-1]["content"]
        failures = 0
        while True:
            if self.cancel.is_set():
                raise Cancelled()
            # Also resets the card when a broken stream is retried.
            self.emit("stage", n=self.calls, kind=kind, prompt=prompt)
            try:
                return self._stream(messages, max_new_tokens_override)
            except _Busy as exc:
                self.emit("wait", text="Ollama đang bận (giới hạn số request đồng thời), chờ tới lượt…")
                print(f"[WAIT] {exc}", flush=True)
                self._pause(random.uniform(6, 14))
            except (_Retry, requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError) as exc:
                failures += 1
                if failures > 3:
                    raise RuntimeError(f"Không gọi được Ollama: {exc}") from exc
                self.emit("wait", text=f"Mất kết nối tới Ollama, thử lại lần {failures}/3…")
                print(f"[WARN] {exc}", flush=True)
                self._pause(3 * 2 ** failures)

    def _stream(self, messages, limit) -> Dict[str, Any]:
        options: Dict[str, Any] = {"num_predict": int(limit or self.max_new_tokens)}
        payload = {"model": self.model_id, "messages": messages, "stream": True,
                   "options": options, "think": self.think}
        started = time.time()
        content, thinking, last = [], [], None
        with self.session.post(f"{self.host}/api/chat", json=payload, headers=self._headers(),
                               stream=True, timeout=(15, 300)) as resp:
            if resp.status_code != 200:
                body = resp.text[:300]
                if resp.status_code == 429 and "concurrent" in body:
                    raise _Busy(body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise _Retry(f"HTTP {resp.status_code}: {body}")
                hint = {401: "API key không hợp lệ, kiểm tra lại OLLAMA_API_KEY trong .env. ",
                        403: "API key không có quyền dùng model này. ",
                        404: f"Không tìm thấy model {self.model_id}. "}.get(resp.status_code, "")
                raise RuntimeError(f"{hint}(HTTP {resp.status_code}: {body})")
            for line in resp.iter_lines():
                if self.cancel.is_set():
                    raise Cancelled()
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise _Retry(str(data["error"]))
                msg = data.get("message") or {}
                if msg.get("thinking"):
                    thinking.append(msg["thinking"])
                    self.emit("think", d=msg["thinking"])
                if msg.get("content"):
                    content.append(msg["content"])
                    self.emit("text", d=msg["content"])
                if data.get("done"):
                    last = data
                    break
        if last is None:
            raise _Retry("stream kết thúc giữa chừng")
        tokens = int(last.get("eval_count") or 0)
        self.tokens += tokens
        self.emit("stage_end", tokens=tokens, seconds=round(time.time() - started, 1),
                  reason=last.get("done_reason"))
        return {"content": "".join(content), "thinking": "".join(thinking), "eval_count": tokens,
                "prompt_eval_count": int(last.get("prompt_eval_count") or 0),
                "done_reason": last.get("done_reason"),
                "total_duration_s": (last.get("total_duration") or 0) / 1e9}


class _Busy(Exception):
    pass


class _Retry(Exception):
    pass


_current = threading.local()
_run_python = bench.run_python


def _traced_run_python(code: str, timeout: int = 30, python: Optional[str] = None) -> Dict[str, Any]:
    """The benchmark's executor, reporting to whichever lane runs in this thread."""
    _current.emit("exec_start", code=code)
    started = time.time()
    result = _run_python(code, timeout=timeout, python=python)
    _current.emit("exec", status=result["status"], stdout=result["stdout"], stderr=result["stderr"],
                  answer=result["answer"], seconds=round(time.time() - started, 2))
    return result


bench.run_python = _traced_run_python


def grade_all(predictions: List[Optional[str]], item: Dict[str, Any]) -> List[Optional[bool]]:
    """True/False per prediction, or None when there is no reference answer or grading broke."""
    if not item["answer"]:
        return [None] * len(predictions)
    try:
        proc = subprocess.run([sys.executable, str(WEB / "grade_worker.py")], text=True,
                              input=json.dumps({"item": item, "predictions": predictions}),
                              capture_output=True, timeout=120)
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, IndexError, ValueError) as exc:
        print(f"[WARN] grading failed: {exc!r}", flush=True)
        return [None] * len(predictions)


def run_lane(method: str, item: Dict[str, Any], cfg: Dict[str, Any],
             put: Callable[[Dict[str, Any]], None], cancel: threading.Event) -> None:
    def emit(event: str, **data) -> None:
        put({"m": method, "t": event, **data})

    if cancel.is_set():
        return
    _current.emit = emit
    started = time.time()
    stages = {"SymPlanner": ["extract", "plan", "code"], "PlanOnly": ["plan", "code"]}.get(
        method, ["solve"] if method in PROSE else ["code"])
    llm = StreamingRunner(stages, emit, cancel, model_id=cfg["model"], host=base_url(),
                          api_key=setting("OLLAMA_API_KEY"), think=cfg["think"])
    retries, timeout = cfg["retries"], 30
    emit("start")
    try:
        if method in PROSE:
            rec = bench.run_prose(method, item, llm)
        elif method == "SymPlanner":
            rec = bench.run_symplanner(item, llm, retries, timeout)
        elif method == "PlanOnly":
            rec = bench.run_planonly(item, llm, retries, timeout)
        elif method == "SymCode-Geo":
            rec = bench.run_symcode_geo(item, llm, retries, timeout)
        else:
            rec = bench.run_symcode(item, llm, retries if method == "SymCode" else 0, timeout, method=method)
        seconds = round(time.time() - started, 1)
        first = rec.get("first_predicted")
        correct, first_correct = grade_all([rec["predicted"], first], item)
        emit("done", answer=rec["predicted"], correct=correct, seconds=seconds,
             tokens=rec["output_tokens"], calls=rec["calls"], status=rec.get("exec_status"),
             debugged=rec.get("debug_activated", False), first=first, first_correct=first_correct)
    except Cancelled:
        pass
    except Exception as exc:  # shown in the lane; the other lanes keep running
        print(f"[ERROR] {method}: {exc!r}", flush=True)
        emit("error", text=str(exc), seconds=round(time.time() - started, 1), tokens=llm.tokens)


# ------------------------------------------------------------ requests

def parse_run(body: Dict[str, Any]) -> tuple:
    """Validate a run request; raises ValueError with a message for the user."""
    methods = [m for m in dict.fromkeys(body.get("methods") or []) if m in METHOD_IDS]
    if not methods:
        raise ValueError("Chọn ít nhất một method.")
    dataset = body.get("dataset")
    if dataset:
        if dataset not in DATASETS:
            raise ValueError("Dataset không tồn tại.")
        item = next((i for i in bench.load_items(dataset, None) if i["id"] == str(body.get("id"))), None)
        if item is None:
            raise ValueError("Không tìm thấy bài toán trong dataset.")
    else:
        question = str(body.get("question") or "").strip()
        if not question:
            raise ValueError("Nhập đề bài trước đã.")
        item = {"id": "custom", "question": question, "answer": str(body.get("answer") or "").strip(),
                "subject": None, "raw": {}}
    if base_url() == "https://ollama.com" and not setting("OLLAMA_API_KEY"):
        raise ValueError("Chưa có OLLAMA_API_KEY. Thêm key vào file .env rồi bấm Chạy lại.")
    cfg = {"model": str(body.get("model") or setting("MODEL", "gpt-oss:20b")).strip(),
           "think": THINK.get(str(body.get("think")), "high"),
           "retries": min(5, max(0, int(body.get("retries", 2)))),
           "parallel": bool(body.get("parallel", True))}
    return methods, item, cfg


class Handler(BaseHTTPRequestHandler):
    server_version = "SymCodeLab"

    def log_message(self, *args) -> None:
        pass

    def _send(self, data: bytes, ctype: str, status: int = 200, cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def _file(self, root: Path, rel: str) -> None:
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = {".woff2": "font/woff2", ".ttf": "font/ttf", ".js": "text/javascript"}.get(
            path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        self._send(path.read_bytes(), ctype)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/config":
            self._json({"has_key": bool(setting("OLLAMA_API_KEY")), "host": base_url(),
                        "cloud": base_url() == "https://ollama.com",
                        "model": setting("MODEL", "gpt-oss:20b"), "methods": METHODS, "datasets": DATASETS,
                        "picks": json.loads((WEB / "demo_picks.json").read_text(encoding="utf-8"))})
        elif url.path == "/api/models":
            try:
                resp = requests.get(f"{base_url()}/api/tags", headers=auth_headers(), timeout=10)
                resp.raise_for_status()
                self._json(sorted(m["name"] for m in resp.json().get("models", [])))
            except (requests.RequestException, ValueError, KeyError):
                self._json([])  # only feeds the autocomplete; the name can still be typed
        elif url.path == "/api/problems":
            name = parse_qs(url.query).get("dataset", [""])[0]
            if name not in DATASETS:
                return self._json({"error": "unknown dataset"}, 404)
            self._json([{"id": i["id"], "question": i["question"], "answer": i["answer"],
                         "subject": i["subject"]} for i in bench.load_items(name, None)])
        elif url.path.startswith("/fonts/"):
            self._file(FONTS, url.path[len("/fonts/"):])
        else:
            self._file(STATIC, url.path.lstrip("/") or "index.html")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            return self._json({"error": "not found"}, 404)
        # A JSON content type forces a CORS preflight, so other sites cannot start runs.
        if self.headers.get_content_type() != "application/json":
            return self._json({"error": "application/json required"}, 415)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 200_000:
                raise ValueError("Đề bài quá dài.")
            methods, item, cfg = parse_run(json.loads(self.rfile.read(length)))
        except (ValueError, TypeError, AttributeError) as exc:
            return self._json({"error": str(exc)}, 400)
        self._stream_run(methods, item, cfg)

    def _stream_run(self, methods, item, cfg) -> None:
        """One NDJSON stream carrying every lane; a dropped connection cancels them all."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        cancel = threading.Event()
        pool = ThreadPoolExecutor(max_workers=len(methods) if cfg["parallel"] else 1)
        futures = [pool.submit(run_lane, m, item, cfg, events.put, cancel) for m in methods]

        def finish() -> None:
            for f in futures:
                f.exception()
            events.put(None)

        threading.Thread(target=finish, daemon=True).start()
        try:
            open_ = True
            while open_:
                batch = []
                try:
                    batch.append(events.get(timeout=3))
                    while True:
                        batch.append(events.get_nowait())
                except queue.Empty:
                    batch = batch or [{"t": "ping"}]
                if batch[-1] is None:
                    batch[-1], open_ = {"t": "end"}, False
                self.wfile.write("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in batch).encode())
                self.wfile.flush()
        except OSError:
            pass
        finally:
            cancel.set()
            pool.shutdown(wait=False, cancel_futures=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def main() -> None:
    host, port = setting("HOST", "127.0.0.1"), int(setting("PORT", "8222"))
    for candidate in range(port, port + 20):
        try:
            server = Server((host, candidate), Handler)
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    else:
        sys.exit(f"Các cổng {port}-{port + 19} đều đang bận, đổi PORT trong .env.")
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{server.server_port}"
    print(f"\n  SymCode Lab  →  {url}\n  Ctrl+C để dừng.\n", flush=True)
    if not setting("OLLAMA_API_KEY") and base_url() == "https://ollama.com":
        print("  [!] Chưa có OLLAMA_API_KEY, thêm vào .env (không cần khởi động lại).\n", flush=True)
    if "--no-open" not in sys.argv:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Đã dừng.")
    # Do not wait for lanes blocked on the network.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
