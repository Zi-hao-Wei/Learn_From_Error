"""One tiny call to confirm the Claude Code flags work on this machine before the real run."""
import json, os, shutil, subprocess, sys
model = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
cli = os.environ.get("CLAUDE_EXECUTABLE", shutil.which("claude") or "claude")
if os.environ.get("ANTHROPIC_API_KEY"):
    print("NOTE: ANTHROPIC_API_KEY is set in this shell; the runner removes it so calls use your Pro login.")
schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}
args = [cli, "-p", "--model", model, "--effort", "low", "--output-format", "json", "--json-schema", json.dumps(schema),
        "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]
env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
os.makedirs("agent_workspace", exist_ok=True)
p = subprocess.run(args, input="Return JSON with answer set to the word OK.", text=True, capture_output=True, timeout=240, cwd="agent_workspace", env=env)
print("return code:", p.returncode)
if p.stderr.strip(): print("stderr:", p.stderr.strip()[:800])
try:
    out = json.loads(p.stdout)
except Exception:
    print("stdout (not JSON):", p.stdout[:800]); sys.exit(1)
print("is_error:", out.get("is_error"), "| num_turns:", out.get("num_turns"))
print("structured_output:", out.get("structured_output"), "| result:", str(out.get("result"))[:200])
print("usage:", json.dumps(out.get("usage"))[:400])
print("model reported:", list((out.get("modelUsage") or {}).keys()))
