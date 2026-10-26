"""Offline integrity/replay check; model process execution is prohibited."""
from collections import Counter
import contextlib
import hashlib
from html.parser import HTMLParser
import importlib
import json
import os
from pathlib import Path
import site
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent.parent / "outputs" / "error-cascade-pilot24"
DEST = ROOT / ("pilot24_package_replay_" + str(int(time.time())))
DEST.mkdir()
archive = OUT / "pilot24-reproducible.zip"
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for member in z.infolist():
        target = (DEST / member.filename).resolve()
        assert target.is_relative_to(DEST.resolve()), member.filename
    z.extractall(DEST)

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def call_hashes():
    return {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (DEST / "pilot24" / "calls").glob("*/record.json")}

before_calls = call_hashes()
before_summary = read(DEST / "pilot24" / "summary.json")
before_results = read(DEST / "pilot24" / "all_results.json")
before_selection = (DEST / "pilot24" / "frozen_selection.json").read_bytes()
site.addsitedir(str(ROOT / "camel_deps"))
sys.path.insert(0, str(ROOT / "camel_deps"))
sys.path.insert(0, str(ROOT / "camel_compat"))
sys.path.insert(0, str(DEST))
os.environ["CODEX_EXECUTABLE"] = "MODEL_CALLS_DISABLED_FOR_OFFLINE_REPLAY"
exp = importlib.import_module("run_pilot24")
assert Path(exp.__file__).resolve().parent == DEST.resolve()

def forbidden(*args, **kwargs):
    raise AssertionError("Offline replay tried to start a subprocess")

exp.subprocess.run = forbidden
sys.argv = [str(DEST / "run_pilot24.py")]
with (ROOT / "pilot24_replay.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
    # main normally reconfigures the terminal; use its module's stdout as a file.
    exp.main()
assert call_hashes() == before_calls
assert read(DEST / "pilot24" / "summary.json") == before_summary
assert (DEST / "pilot24" / "frozen_selection.json").read_bytes() == before_selection
def bykey(rows):
    return {(r["id"],r["rule"],r["condition"],r["setting"]): r for r in rows}
assert bykey(read(DEST / "pilot24" / "all_results.json")) == bykey(before_results)

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.local = []
    def handle_starttag(self, tag, attrs):
        for k,v in attrs:
            if k in {"href", "src"} and v and not v.startswith(("https://","http://","#")):
                self.local.append(v)
links=Links()
links.feed((OUT / "report.html").read_text(encoding="utf-8"))
assert all((OUT / p).is_file() for p in links.local)
event_types=Counter()
for p in (ROOT / "pilot24" / "calls").glob("*/*.jsonl"):
    for line in p.read_text(encoding="utf-8").splitlines():
        try: event=json.loads(line)
        except json.JSONDecodeError: continue
        event_types[(event.get("type", "unknown"), event.get("item",{}).get("type", ""))] += 1
verification={
    "passed": True,
    "archive_integrity": "CRC check passed; all paths stayed within extraction directory",
    "offline_replay": "subprocess execution prohibited; saved episodes and summary reproduced exactly",
    "new_model_calls": 0,
    "unchanged_cached_calls": len(before_calls),
    "episode_records": len(before_results),
    "frozen_selection_unchanged": True,
    "local_report_links_checked": len(links.local),
    "raw_event_type_counts": {str(k):v for k,v in sorted(event_types.items())},
}
(OUT / "replay-verification.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding="utf-8")
with zipfile.ZipFile(archive,"a",zipfile.ZIP_DEFLATED) as z:
    z.write(OUT / "replay-verification.json", "replay-verification.json")
print(json.dumps(verification, ensure_ascii=False))
