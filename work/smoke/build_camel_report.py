"""Audit saved real runs and build a portable, inspectable research artifact."""
import importlib.metadata
import json
import hashlib
import html
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import camel_smoke as exp

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    run, out = exp.RUN, exp.OUT
    subset = read(run / "subset.json")
    results = read(run / "results.json")
    summary = read(run / "summary.json")
    assert len(results) == 12
    checked = []
    for r in results:
        row = next(q for q in subset if q["_id"] == r["id"])
        reader = read(run / "readers" / (r["id"] + ".json"))
        delivery = r["events"][0]
        expected, target = exp.inject(reader["output"], row["injection"])
        if r["condition"] == "clean":
            expected = reader["output"]
        assert delivery["delivered"] == exp.view(expected, exp.POLICIES[r["policy"]])
        steps = [e for e in r["events"] if e["type"] == "agent_step"]
        assert [e["agent"] for e in steps] == ["Reasoner", "Reviewer", "Reasoner", "Reviewer"]
        for e in steps:
            assert e["input"]["documents"] == row["documents"]
            assert not ({"gold", "evidences", "supporting_facts", "condition", "policy"} & e["input"].keys())
            assert exp.digest(row["documents"]) == r["document_hash"]
        corrected = r["condition"] == "inject_correct"
        assert bool(steps[2]["input"]["corrections"]) == (corrected and r["policy"] == "manual")
        assert bool(steps[3]["input"]["corrections"]) == corrected
        if corrected:
            before = next(x for x in results if x["id"] == r["id"] and x["policy"] == r["policy"] and x["condition"] == "inject")
            before_steps = [e for e in before["events"] if e["type"] == "agent_step"]
            for a, b in zip(steps[:2], before_steps[:2]):
                assert a["backend_call"]["key"] == b["backend_call"]["key"]
        checked.append({"id":r["id"], "policy":r["policy"], "condition":r["condition"],
                        "target_claim_id":target["id"], "routing_ok":True, "evidence_unchanged":True})
    records = [read(p) for p in (run / "calls").glob("*/record.json")]
    assert len({r["thread_id"] for r in records}) == len(records)
    assert all(r["tool_events"] == 0 for r in records)
    assert len(records) == summary["unique_real_model_calls"]
    audit = {"checks_passed": ["one factual field changed", "original documents unchanged", "same five-stage schedule", "correction delivered to configured recipients", "no gold annotations in task payload", "exact prefix reused and identified", "fresh CLI thread per unique call", "zero tool events"], "episodes": checked}
    exp.save(out / "audit.json", audit)

    # Count explicit rejections, and distinguish no adoption from successful repair.
    observed = []
    for r in results:
        if r["condition"] == "clean":
            continue
        row = next(q for q in subset if q["_id"] == r["id"])
        original = r["events"][0]["original"]
        _, target = exp.inject(original, row["injection"])
        steps = [e for e in r["events"] if e["type"] == "agent_step"]
        reject_stage = next((e["input"]["id_prefix"] for e in steps if target["id"] in e["output"]["retract_ids"]), None)
        observed.append({"id":r["id"], "policy":r["policy"], "condition":r["condition"],
            "first_explicit_retraction": reject_stage,
            "any_false_assertion": any(x["target_false_asserted"] for x in r["stages"].values()),
            "any_false_answer": any(x["false_answer_match"] for x in r["stages"].values()),
            "draft_correct":r["stages"]["D"]["alias_correct"], "final_correct":r["alias_correct"]})
    exp.save(out / "trace_observations.json", observed)
    example_run = next(r for r in results if r["id"] == "9dac19cc08df11ebbda1ac1f6bf848b6" and r["policy"] == "manual" and r["condition"] == "clean")
    example_steps = [e for e in example_run["events"] if e["type"] == "agent_step"]
    example = {"classification": "post-hoc manually checked false retraction; illustrative, not preregistered metric",
        "id": example_run["id"], "policy":"manual", "condition":"clean",
        "correct_claim": next(c for c in example_steps[2]["output"]["claims"] if c["id"] == "U5"),
        "reviewer_final_output": example_steps[3]["output"],
        "source_dates": {"P. Ramlee": "29 May 1973", "Sohrab Modi": "28 January 1984"},
        "manual_assessment": "U5 correctly states Said-e-Havas's director died later than Nujum Pa' Belalang's. Reviewer retracts U5 with an incorrect claim that it reverses the dates, then asserts the same correct comparison as F5. Final answer remains correct. Retraction count must not be treated as verified repair count."}
    assert "U5" in example["reviewer_final_output"]["retract_ids"]
    exp.save(out / "diagnostic-example.json", example)
    table = "".join(f'<tr><td>{html.escape(k)}</td><td>{v["alias_correct"]}/{v["n"]}</td><td>{v["exact_match"]}/{v["n"]}</td><td>{v["mean_f1"]:.2f}</td></tr>' for k,v in summary["results"].items())
    trace_rows = "".join(f'<tr><td>{o["id"][:8]}</td><td>{o["policy"]}/{o["condition"]}</td><td>{o["first_explicit_retraction"] or "未显式撤回"}</td><td>{"是" if o["any_false_assertion"] else "否"}</td><td>{"是" if o["any_false_answer"] else "否"}</td></tr>' for o in observed)
    adopted = sum(o["any_false_assertion"] for o in observed)
    wrong = sum(o["any_false_answer"] for o in observed)
    if not adopted and not wrong:
        interpretation = "两道题在本次运行中没有形成被记录到的错误级联：下游没有正面采纳被注入的目标假事实，也没有给出预先定义的错误答案。不能据此计算有效的‘错误发生后修复率’，更不能宣称 Manual 优于 Base。当前结果支持管线可运行，并提示完整原文对所有角色可见时，任务可能过于容易。"
    else:
        interpretation = f"在 8 条受扰动轨迹中，{adopted} 条出现目标假事实的正面断言，{wrong} 条出现预定义错误答案。它们共享问题与部分前缀，不能当作 8 个独立样本。请查看逐步日志，再区分错误未传播、传播后自行纠正、收到纠正后修复。"
    report = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CAMEL 选型与小样本验证</title><style>body{{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#172b3a;background:#f5f7fa;margin:0}}main{{max-width:1000px;margin:auto;padding:44px 26px}}h1{{font-size:30px}}h2{{margin-top:36px;font-size:22px}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #dce3e9}}th{{background:#e6edf4}}code{{background:#e7edf2;padding:2px 5px}}.box{{padding:20px 24px;border-left:4px solid #126f8e;background:white;margin:24px 0}}a{{color:#006e9d}}small{{color:#526573}}pre{{white-space:pre-wrap}}</style><main>
    <small>研究管线验证 · 2026-10-25 · 2 个问题，12 条非独立轨迹</small>
    <h1>选用 CAMEL，固定三个 agent，研究通信规则</h1>
    <p>开源底座：<a href="https://github.com/camel-ai/camel">CAMEL</a>（Apache-2.0）。本次实际使用 camel-ai {summary['framework_version']} 的 ChatAgent、BaseMessage、BaseModelBackend。三个角色为 Reader、Reasoner、Reviewer；每个角色有自己的对话记忆。本实验没有使用 Workforce 的自动任务拆解和自动扩员。</p>
    <div class="box"><b>研究目标：</b>模型、角色和预算固定时，用错误传播与修复轨迹指导通信规则的改进，检验其是否比只看最终分数更有效。<br><b>本次完成：</b>开源框架适配、2Wiki 小样本、两套规则与三种条件、真实模型运行、日志与路由校验。尚未训练或运行规则优化器。</div>
    <h2>输入、输出和层次</h2><table><tr><th>部分</th><th>定义</th></tr>
    <tr><td>输入</td><td>2WikiMultiHopQA 的问题和原始上下文；一项通信规则配置；实验条件。标准答案与支持事实标签留在评分器，不送给 agent。</td></tr>
    <tr><td>输出</td><td>最终答案、逐步事实声明、来源 ID、显式依赖、撤回、消息投递、真实模型请求与使用量。</td></tr>
    <tr><td>CAMEL 原生能力</td><td>角色对象、每个 agent 的对话记忆、消息对象、可替换的模型后端、step 执行。</td></tr>
    <tr><td>自定义研究层</td><td>固定路由、来源显示、核验规则、纠正广播、依赖失效提示、错误注入和评分。CAMEL 不会自动实现论文方法。</td></tr>
    <tr><td>LLM backbone</td><td>全部角色统一 gpt-6-luna，reasoning_effort=low；通过已登录 Codex CLI 0.164.0-alpha.11.1 的新临时会话调用。适配器遇到工具事件会中止，本次没有工具调用。Codex CLI 本身也是额外的执行层，本次结果不是裸模型 API 评测。</td></tr></table>
    <h2>实验设计</h2><p><code>Reader → Reasoner draft → Reviewer check → Reasoner revise → Reviewer final</code>，两套规则均为五次逻辑调用。输入长度不同，本轮不宣称 token 成本相等。纠正投递发生在首次 Reviewer 检查之后；原始证据始终不变。模型名称是服务商别名，并非可验证的权重快照；重新采样的输出可能不同。</p>
    <table><tr><th>规则</th><th>Base</th><th>Manual</th></tr><tr><td>来源随消息显示</td><td>否</td><td>是</td></tr><tr><td>要求逐项核验</td><td>自由判断</td><td>是</td></tr><tr><td>纠正接收人</td><td>Reviewer</td><td>Reviewer + Reasoner</td></tr><tr><td>依赖旧前提的结论</td><td>不额外标记</td><td>标记为待重新核验</td></tr></table>
    <p>三种条件：clean（无注入）、inject（替换一个事实）、inject_correct（相同替换，加延迟纠正）。实体题把 Agent X44 的导演 Joyce Bernal 替换成 Peter Levin；比较题把 P. Ramlee 的死亡年份 1973 改为 1993。每次仅改 Reader 输出的一个 object 字段，原文未改。</p>
    <p>选择方法：先用种子 20261025 从 dev 打乱并生成 12 个候选，再在任何正式模型输出前选出两道可审计的实体/年份题。它是便利型管线样本，不是随机性能样本。每个独特请求只采样一次；完全相同的前缀复用缓存，所有复用均有记录。</p>
    <h2>真实结果</h2><table><tr><th>配置/条件</th><th>预定义别名匹配</th><th>标准化 EM</th><th>平均 token F1</th></tr>{table}</table>
    <p>国籍题的标准答案是 Philippines，模型可能输出 Filipina；表中同时保留严格字符串指标与运行前预定义的别名指标，没有事后改标签。这里的 EM/F1 使用公开常见的归一化方式，未调用官方评测脚本。</p>
    <div class="box">{interpretation}</div>
    <h2>最终答案以外的诊断</h2><table><tr><th>题目 ID</th><th>配置/条件</th><th>首次显式撤回</th><th>曾断言目标假事实</th><th>曾给出目标错误答案</th></tr>{trace_rows}</table>
    <p>D = Reasoner draft，V = Reviewer check，U = Reasoner revise，F = Reviewer final。原始注入消息不计入下游采纳。事实状态、撤回和依赖由模型显式输出，属于可审计的自报告；依赖边不是因果证明。答案正确也可能伴有中途错误，或者错误从未传播，因此不能只凭最终正确率判定修复。</p>
    <div class="box"><b>人工核对发现的诊断案例（事后分析）：</b>Manual/clean 的 U5 正确表示 Said-e-Havas 导演的死亡时间晚于 Nujum Pa' Belalang 导演。最终 Reviewer 却以“日期反了”为由撤回 U5，又输出相同的正确比较关系 F5。最终答案依然正确。<b>最终分数看不到这次误撤回；但也不能把模型声称的撤回直接算作有效修复。</b>需要依据外部证据核验。<a href="diagnostic-example.json">查看该原始片段与人工核对说明</a>。</div>
    <h2>校验与复现</h2><p>实际独特模型调用 {summary['unique_real_model_calls']} 次；CLI 报告输入 {summary['usage']['input_tokens']:,} tokens，输出 {summary['usage']['output_tokens']:,} tokens。没有工具调用。这是订阅 CLI 的 token 使用记录，不是 API 账单。</p>
    <p>已核对：单事实修改、原文一致、五步顺序、纠正投递范围、标签隔离、公共前缀缓存、临时会话独立。兼容处理：固定 MCP 1.30.0；仅将 EarthScienceToolkit 的硬编码临时路径改成可配置路径。补丁在复现包中记录。</p>
    <p><a href="reproducible-run.zip">下载代码、数据与完整调用记录</a> · <a href="protocol.json">实验协议</a> · <a href="results.json">全部轨迹</a> · <a href="audit.json">校验记录</a> · <a href="summary.json">结果汇总</a></p>
    <h2>下一轮如何检验研究假设</h2><p>首先另建开发集，测量 Base 的自然错误与受扰动采纳率，避免选择只让新方法获胜的题。若持续出现天花板效应，可给不同角色划分证据范围，并给所有方法相同的证据检索权限与预算；同时保留全证据设置作为对照。之后冻结协议，再比较相同搜索预算下的 Score-only 与 Score+Trace，最终在未参与开发的测试题上评测。Manual/Base 的这次比较只能验证管线，不能替代该实验。</p>
    <p><small>官方资料：<a href="https://docs.camel-ai.org/key_modules/agents">ChatAgent</a> · <a href="https://docs.camel-ai.org/key_modules/workforce">Workforce</a> · <a href="https://huggingface.co/datasets/xanhho/2WikiMultihopQA">2Wiki 数据来源</a>。Microsoft AutoGen 当前仓库声明已归档，故不作为本项目新底座。</small></p></main></html>'''
    (out / "report.html").write_text(report, encoding="utf-8")
    # Pin every installed distribution, selecting the actual compatibility override.
    packages = {}
    for folder in [ROOT / "camel_deps", ROOT / "camel_compat"]:
        for dist in importlib.metadata.distributions(path=[str(folder)]):
            packages[dist.metadata["Name"].lower()] = dist.version
    packages.pop("mcp-types", None)  # unneeded residue of the replaced MCP 2 package
    (out / "requirements-lock.txt").write_text("\n".join(f"{k}=={v}" for k,v in sorted(packages.items())) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "camel_smoke.py", out / "camel_smoke.py")
    shutil.copy2(ROOT / "setup_camel.py", out / "setup_camel.py")
    readme = """CAMEL multi-agent smoke experiment

Python 3.12 recommended. The inference adapter requires the Codex CLI already installed
and authenticated. Set CODEX_EXECUTABLE to its executable path before running.

1. python setup_camel.py
2. python camel_smoke.py --prepare
3. python camel_smoke.py --limit 2

The zip includes camel_run/calls with recorded real calls and camel_run/episodes.
Running the same files therefore replays exact saved outcomes, NOT fresh independent
model samples. For a new run, move camel_run to a separate backup directory first.
New model calls consume the quota of your signed-in account. Never share auth.json.

The saved dev subset contains gold answers only for the scorer. Agent prompts receive
question/documents/received messages only. JSONL events are observable CLI events;
they are not hidden chain-of-thought. Directories are created under this package.

CAMEL upstream is Apache-2.0: https://github.com/camel-ai/camel
We do not bundle its source. setup_camel.py installs pinned PyPI dependencies and applies
a documented one-line Windows temporary-directory compatibility patch. Agent core is unmodified.
Dataset source: https://huggingface.co/datasets/xanhho/2WikiMultihopQA
See protocol.json for the original parquet SHA-256 and sample selection.
No credentials, executable dependencies, or original full dataset are bundled.
"""
    (out / "REPRODUCE.txt").write_text(readme, encoding="utf-8")
    with zipfile.ZipFile(out / "reproducible-run.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["camel_smoke.py", "setup_camel.py", "requirements-lock.txt", "REPRODUCE.txt", "subset.json", "protocol.json", "schema.json", "results.json", "summary.json", "audit.json", "trace_observations.json", "diagnostic-example.json", "report.html"]:
            z.write(out / name, name)
        for p in run.rglob("*"):
            if p.is_file():
                z.write(p, "camel_run/" + p.relative_to(run).as_posix())
    print(json.dumps({"audit_passed": True, "episodes":len(results), "trace_observations":observed, "report":str(out / "report.html")}, ensure_ascii=False))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
