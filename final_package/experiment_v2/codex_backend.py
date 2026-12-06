"""Run model calls through the local Codex CLI (ChatGPT login) instead of an API key.

Each call: `codex exec` in an empty temp dir, read-only sandbox, strict JSON output schema,
with an isolated CODEX_HOME (no plugins / MCP / skills) to keep per-call overhead small.
Responses are cached by request hash exactly like run_demo.call.
"""
import glob
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

CODEX_HOME = os.environ.get("EXP_CODEX_HOME", str(Path.home() / ".codex_exp"))
BACKEND = "codex-exec-v2-plaininstr"
BASE_INSTRUCTIONS = str(Path(__file__).resolve().parent / "base_instructions.txt").replace("\\", "/")
LEAN_FLAGS = ["-c", f'model_instructions_file="{BASE_INSTRUCTIONS}"',
              "-c", "features.shell_tool=false", "-c", "features.unified_exec=false", "-c", "features.view_image=false",
              "-c", "features.skill_search=false", "-c", "features.tool_suggest=false", "-c", "features.sleep_tool=false"]
_print_lock = threading.Lock()
LIMIT_MARKERS = ("usage limit", "rate limit", "429", "too many requests", "quota")


def find_codex():
    if os.environ.get("CODEX_EXE"):
        return os.environ["CODEX_EXE"]
    paths = glob.glob(os.path.join(os.environ["LOCALAPPDATA"], "OpenAI", "Codex", "bin", "*", "codex.exe"))
    return max(paths, key=os.path.getmtime)


CODEX = find_codex()


def log(msg, path=None):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    with _print_lock:
        print(line, flush=True)
        if path:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def run_codex(prompt, schema, model, effort, timeout=900):
    work = Path(tempfile.gettempdir()) / "codex_exp_wd"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as td:
        schema_path = Path(td) / "schema.json"
        out_path = Path(td) / "out.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        cmd = [CODEX, "exec", "--skip-git-repo-check", "--ephemeral", "--json", "-s", "read-only", "-C", td,
               "-m", model, "-c", f'model_reasoning_effort="{effort}"', *LEAN_FLAGS,
               "--output-schema", str(schema_path), "-o", str(out_path), "-"]
        env = dict(os.environ, CODEX_HOME=CODEX_HOME)
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=env, timeout=timeout)
        usage = {}
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and isinstance(event.get("usage"), dict):
                usage = event["usage"]
        text = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else ""
        if proc.returncode != 0 or not text:
            raise RuntimeError(f"codex exit {proc.returncode}: {(proc.stderr + proc.stdout)[-1500:]}")
        return json.loads(text), usage


class CodexCaller:
    def __init__(self, run_path, model, effort, log_path=None, max_attempts=40):
        self.run_path = Path(run_path)
        self.model = model
        self.effort = effort
        self.log_path = log_path
        self.max_attempts = max_attempts
        self.tokens = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "calls": 0}
        self.lock = threading.Lock()

    def key(self, stage, condition, task_id, prompt, model, effort):
        return hashlib.sha256(json.dumps({"backend": BACKEND, "stage": stage, "condition": condition,
                                          "task_id": task_id, "model": model, "effort": effort,
                                          "prompt": prompt}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def __call__(self, client, stage, condition, task_id, prompt, schema, model=None, effort=None):
        model = model or self.model
        effort = effort or self.effort
        key = self.key(stage, condition, task_id, prompt, model, effort)
        record_path = self.run_path / "calls" / key[:2] / f"{key}.json"
        if record_path.exists():
            return json.loads(record_path.read_text(encoding="utf-8"))
        delay = 20
        for attempt in range(1, self.max_attempts + 1):
            try:
                t0 = time.time()
                result, usage = run_codex(prompt, schema, model, effort)
                break
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                limited = any(marker in msg.lower() for marker in LIMIT_MARKERS)
                log(f"call failed stage={stage} attempt={attempt} limited={limited}: {msg[-300:]!r}", self.log_path)
                if attempt == self.max_attempts:
                    raise
                time.sleep(min(900, delay * (3 if limited else 1)))
                delay = min(900, delay * 2)
        record = {"stage": stage, "condition": condition, "task_id": task_id, "key": key, "result": result,
                  "usage": usage, "model": model, "reasoning_effort": effort, "backend": BACKEND,
                  "seconds": round(time.time() - t0, 2), "finished_at": datetime.now(timezone.utc).isoformat()}
        record_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = record_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, record_path)
        with self.lock:
            self.tokens["calls"] += 1
            for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
                self.tokens[name] += int(usage.get(name, 0) or 0)
        return record
