"""手填对局的本地界面。不启动游戏。

模型无状态：每次 ask 只看当前公开局面。页面把每一步写入 journal.jsonl，
关掉之后再打开，从上次停下的那一步继续。断点里没有模型分数。

    python3 tools/manual_ui.py
    python3 tools/manual_ui.py --resume 断点.json
    python3 tools/manual_ui.py --self-check
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.manual import load_weights  # noqa: E402
from sts2rl.manual_checkpoint import (  # noqa: E402
    Journal, check_resume, describe, dumps_state, import_state, keeps_checkpoint, load_state, place_label,
)
from sts2rl.manual_combat import HELP as COMBAT_HELP  # noqa: E402
from sts2rl.manual_run import HELP, HandRun  # noqa: E402

PAGE = Path(__file__).with_name("manual_ui.html")
LIMIT = 2_000_000


class App:
    """一份会话加一本日志。模型挂在会话上，不写进日志。"""

    def __init__(self, vocab, model, device: str, journal: Journal):
        self.vocab = vocab
        self.model = model
        self.device = device
        self.journal = journal
        self.run = HandRun(vocab, model, device)
        self.tip = 0
        self.lock = threading.Lock()

    def open(self) -> None:
        with self.lock:
            self.journal.load()
            self.tip = 0
            self.run = HandRun(self.vocab, self.model, self.device)
            if not self.journal.entries:
                return
            saved = self._read_tip()
            entry = next((e for e in self.journal.entries if e["seq"] == saved), None)
            if entry is None:
                entry = self.journal.entries[-1]
            import_state(self.run, entry["state"])
            self.tip = entry["seq"]

    def session(self) -> dict:
        with self.lock:
            return self._session()

    def command(self, line: str) -> dict:
        with self.lock:
            archived = None
            if self.journal.entries and self.tip < self.journal.entries[-1]["seq"]:
                archived = self.journal.truncate_after(self.tip)
                self._persist_tip()
            try:
                text = self.run.command(line)
            except (ValueError, IndexError) as exc:
                body = self._session()
                body.update(ok=False, error=str(exc), text="")
                return body
            if keeps_checkpoint(line):
                entry = self.journal.append(line.strip(), self.run, text)
                self.tip = entry["seq"]
                self._persist_tip()
            body = self._session()
            body.update(ok=True, error="", text=text, archived=None if archived is None else str(archived))
            return body

    def resume(self, seq: int) -> dict:
        with self.lock:
            entry = next((e for e in self.journal.entries if e["seq"] == seq), None)
            if entry is None:
                raise ValueError(f"没有第 {seq} 步")
            import_state(self.run, entry["state"])
            self.tip = seq
            self._persist_tip()
            return self._session()

    def import_text(self, text: str) -> dict:
        with self.lock:
            self.journal.archive_all()
            self._clear_tip()
            self.run = HandRun(self.vocab, self.model, self.device)
            load_state(self.run, text)
            entry = self.journal.append("导入断点", self.run, "")
            self.tip = entry["seq"]
            self._persist_tip()
            return self._session()

    def new_run(self) -> dict:
        with self.lock:
            self.journal.archive_all()
            self._clear_tip()
            self.run = HandRun(self.vocab, self.model, self.device)
            self.tip = 0
            return self._session()

    def export_text(self) -> str:
        with self.lock:
            return json.dumps(json.loads(dumps_state(self.run)), ensure_ascii=False, indent=2) + "\n"

    def _session(self) -> dict:
        history = []
        for entry in self.journal.entries:
            history.append({
                "seq": entry["seq"],
                "command": entry["command"],
                "at": entry["at"],
                "reply": entry.get("reply") or "",
                "place": place_label(entry["state"]),
                "current": entry["seq"] == self.tip,
            })
        return {
            "model": "权重" if self.model is not None else "假模型",
            "device": self.device,
            "pending": self._pending(),
            "tip": self.tip,
            "checkpoint": str(self.journal.path),
            "help": HELP,
            "combat_help": COMBAT_HELP,
            "view": describe(self.run),
            "history": history,
        }

    def _pending(self) -> bool:
        if self.run.pending is not None:
            return True
        combat = self.run.combat
        return combat is not None and combat._last is not None

    def _tip_path(self) -> Path:
        return self.journal.path.with_name(self.journal.path.name + ".tip")

    def _read_tip(self) -> int:
        path = self._tip_path()
        if not path.exists():
            return 0
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except ValueError:
            return 0

    def _persist_tip(self) -> None:
        if self.tip <= 0:
            self._clear_tip()
            return
        path = self._tip_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(self.tip), encoding="utf-8")

    def _clear_tip(self) -> None:
        self._tip_path().unlink(missing_ok=True)


def serve(app: App, host: str, port: int, html: bytes):
    handler = _handler(app, html, quiet=False)
    httpd = ThreadingHTTPServer((host, port), handler)
    print(f"手填对局  http://{host}:{httpd.server_address[1]}")
    print(f"断点      {app.journal.path}")
    if app.tip:
        print(f"已从第 {app.tip} 步继续。模型无状态，下一步 ask 会重新计算。")
    else:
        print("还没有断点。先 start，或打开一份已有的断点。")
    httpd.serve_forever()


def self_check(vocab: list[str]) -> None:
    """断点往返，再在本地起一次页面：问过、导出、装回、接受被拒绝、回到更早的一步。"""
    import tempfile

    check_resume(vocab)
    html = PAGE.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        app = App(vocab, None, "cpu", Journal(Path(tmp) / "journal.jsonl"))
        app.open()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(app, html, quiet=True))
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_address[1]
            _http_check(vocab, port, app)
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
            httpd.server_close()


def _http_check(vocab: list[str], port: int, app: App) -> None:
    base = f"http://127.0.0.1:{port}"
    page = urlopen(base + "/", timeout=5).read().decode("utf-8")
    if "手填对局" not in page or "无状态" not in page:
        raise AssertionError("页面没有把无状态和断点写出来")
    opened = _post(base + "/api/command", {"line": "start 故障机器人"})
    if not opened["ok"] or opened["view"]["phase"] != "neow":
        raise AssertionError("界面开局应停在涅奥")
    _post(base + "/api/command", {"line": "neow LEAFY_POULTICE NEOWS_BONES POMANDER"})
    asked = _post(base + "/api/command", {"line": "ask"})
    if not asked["pending"] or "模型选择" not in asked["text"]:
        raise AssertionError("问过之后页面应拿着这一次的建议")
    exported = urlopen(base + "/api/export", timeout=5).read().decode("utf-8")
    if "scores" in exported or "logits" in exported or "pending" in exported:
        raise AssertionError("下载的断点不应带模型分数")
    restarted = App(vocab, None, "cpu", app.journal)
    restarted.open()
    if restarted.tip != asked["tip"] or restarted._pending():
        raise AssertionError("重新打开应停在问过的那一步，并且建议已经不在内存里")
    if dumps_state(restarted.run) != dumps_state(app.run):
        raise AssertionError("重新打开的账面应和问过之后的账面相同")
    imported = App(vocab, None, "cpu", Journal(app.journal.path.parent / "imported.jsonl"))
    imported.import_text(exported)
    if imported.run.phase != "neow" or imported._pending() or not imported.run.neow:
        raise AssertionError("导入断点应恢复公开局面，不恢复上一次的建议")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(restarted, PAGE.read_bytes(), quiet=True))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        other = f"http://127.0.0.1:{httpd.server_address[1]}"
        session = json.loads(urlopen(other + "/api/session", timeout=5).read().decode("utf-8"))
        if session["pending"]:
            raise AssertionError("装回断点后页面不应把上一次的建议当成还能接受")
        refused = _post(other + "/api/command", {"line": "ok"})
        if refused["ok"] or "还没有问过" not in refused["error"]:
            raise AssertionError(f"装回之后接受应被拒绝，得到 {refused}")
        again = _post(other + "/api/command", {"line": "ask"})
        if again["text"] != asked["text"]:
            raise AssertionError("同一份局面再问，应得到同一个建议")
        earlier = _post(other + "/api/resume", {"seq": 1})
        if earlier["view"]["phase"] != "neow" or earlier["view"]["offers"]["neow"]:
            raise AssertionError("回到开局那一步时，涅奥的三件遗物还没填")
        moved = _post(other + "/api/command", {"line": "neow ANCHOR NEOWS_BONES BAG_OF_PREPARATION"})
        if not moved["ok"] or "ANCHOR" not in moved["view"]["offers"]["neow"]:
            raise AssertionError("从更早的一步应能继续填，不必从头再开一局")
        if any(item["command"].startswith("ask") for item in moved["history"]):
            raise AssertionError("从更早的一步继续后，后面的旧记录不应还留在当前日志里")
        archived = list(Path(moved["checkpoint"]).parent.joinpath("archive").glob("tail-*.jsonl"))
        if not archived:
            raise AssertionError("被替换的后续记录应归档")
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def _post(url: str, payload: dict) -> dict:
    body = _send(url, payload)
    if "view" not in body:
        raise AssertionError(f"界面没有返回局面：{body}")
    return body


def _send(url: str, payload: dict) -> dict:
    req = Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
    with urlopen(req, timeout=10) as res:
        return json.loads(res.read().decode("utf-8"))


def _handler(app: App, html: bytes, quiet: bool):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._bytes(200, "text/html; charset=utf-8", html)
            elif path == "/api/session":
                self._json(200, app.session())
            elif path == "/api/export":
                data = app.export_text().encode("utf-8")
                self._bytes(200, "application/json; charset=utf-8", data, 'attachment; filename="hand-run.json"')
            else:
                self._json(404, {"ok": False, "error": "没有这个地址"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                raw = self._read()
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
                return
            try:
                if path == "/api/command":
                    body = json.loads(raw or "{}")
                    self._json(200, app.command(str(body.get("line", ""))))
                elif path == "/api/resume":
                    body = json.loads(raw or "{}")
                    self._json(200, app.resume(int(body["seq"])))
                elif path == "/api/import":
                    self._json(200, app.import_text(raw))
                elif path == "/api/new":
                    self._json(200, app.new_run())
                else:
                    self._json(404, {"ok": False, "error": "没有这个地址"})
            except (ValueError, IndexError, json.JSONDecodeError, KeyError) as exc:
                self._json(400, {"ok": False, "error": str(exc)})

        def log_message(self, fmt, *args):
            if not quiet:
                super().log_message(fmt, *args)

        def _read(self) -> str:
            length = int(self.headers.get("Content-Length", "0"))
            if length > LIMIT:
                raise ValueError("断点文件太大")
            return self.rfile.read(length).decode("utf-8")

        def _json(self, status: int, payload: dict):
            self._bytes(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))

        def _bytes(self, status: int, content_type: str, data: bytes, disposition: str | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if disposition:
                self.send_header("Content-Disposition", disposition)
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="手填对局的本地界面，断点续传公开局面")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--dir", default="manual-checkpoints", help="断点日志所在目录")
    ap.add_argument("--resume", help="打开一份局面 JSON 或另一本 jsonl 日志的最后一步")
    ap.add_argument("--fresh", action="store_true", help="把现有日志归档，从空白开局进入")
    ap.add_argument("--weights", help="权重路径。不给就用假模型")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    vocab = Catalog().vocab
    if args.self_check:
        self_check(vocab)
        print("自检通过：断点只含公开局面；重新打开后要再问一次，回到更早的一步可以接着填")
        return
    journal = Journal(Path(args.dir) / "journal.jsonl")
    app = App(vocab, load_weights(args.weights, args.device), args.device, journal)
    app.open()
    if args.fresh:
        app.new_run()
    if args.resume:
        resume = Path(args.resume).resolve()
        if resume != journal.path.resolve():
            app.import_text(resume.read_text(encoding="utf-8"))
    html = PAGE.read_bytes()
    serve(app, args.host, args.port, html)


if __name__ == "__main__":
    main()
