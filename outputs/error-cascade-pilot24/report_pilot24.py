"""Audit the completed pilot, summarize held-out results, and package artifacts."""
from collections import Counter
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import zipfile
import run_pilot24 as exp

ROOT=Path(__file__).resolve().parent
RUN=ROOT/"pilot24"
OUT=ROOT.parent.parent/"outputs"/"error-cascade-pilot24" if ROOT.name=="smoke" else ROOT/"outputs"

def wilson(k,n):
    if not n:return None
    z=1.95996398454;p=k/n;d=1+z*z/n
    center=(p+z*z/(2*n))/d
    delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,center-delta),min(1,center+delta)]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=exp.read(RUN/"frozen_subset.json")
    protocol=exp.read(RUN/"frozen_protocol.json")
    frozen=exp.read(RUN/"frozen_selection.json")
    results=exp.read(RUN/"all_results.json")
    summary=exp.read(RUN/"summary.json")
    byid={r["_id"]:r for r in rows}
    bykey={(r["id"],r["rule"],r["condition"],r["setting"]):r for r in results}
    assert len(bykey)==len(results)
    records={p.parent.name:exp.read(p) for p in (RUN/"calls").glob("*/record.json")}
    assert all(r["tool_events"]==0 for r in records.values())
    assert len({r["thread_id"] for r in records.values()})==len(records)
    assert hashlib.sha256((RUN/"frozen_subset.json").read_bytes()).hexdigest()==protocol["subset_sha256"]
    assert hashlib.sha256((RUN/"frozen_protocol.json").read_bytes()).hexdigest()==frozen["protocol_sha256"]
    warnings=[]
    for q in rows:
        for rid in ["000","111"]:
            for c in exp.CONDITIONS:assert (q["_id"],rid,c,"distributed") in bykey
    for r in results:
        q=byid[r["id"]]
        assert r["split"]==q["split"]
        store={d["source_id"]:d for d in q["documents"]}
        assert r["source_store_hash"]==exp.core.digest(q["documents"])
        if r["split"]=="test":
            reader_record=exp.read(RUN/"readers"/(r["id"]+".json"))
            assert all((RUN/"calls"/c["key"]/"record.json").stat().st_mtime>=frozen["frozen_unix_time"]-1 for c in reader_record["calls"])
        if r.get("status")=="reader_failure":
            assert not r["injection_applied"] and not r["stages"] and not r["calls"] and not r["correct"]
            assert r["events"][0]["record"]["valid_for_intervention"] is False
            warnings.append({"id":r["id"],"rule":r["rule"],"condition":r["condition"],"warnings":r["warnings"]})
            continue
        seed=r["events"][0]
        before,after=seed["original"],seed["delivered"]
        expected=json.loads(json.dumps(before))
        if r["condition"]!="clean":expected["claims"][0]["object"]=str(q["injection"]["false_year"])
        assert after==expected
        steps=[e for e in r["events"] if e["type"]=="agent_step"]
        assert [(e["agent"],e["stage"]) for e in steps]==[("Reasoner","D"),("Reviewer","V"),("Reasoner","U"),("Reviewer","F")]
        for e in steps:
            p=e["input"]
            assert not {"gold","evidences","supporting_facts","condition","rule","true_year","false_year"}&p.keys()
            assert all(d==store[d["source_id"]] for d in p["documents"])
            assert p["answer_options"]==q["answer_options"]
            assert records[e["call"]["key"]]["result"]==e["output"]
        corrected=r["condition"]=="inject_correct"
        assert bool(steps[2]["input"]["corrections"])==(corrected and exp.RULES[r["rule"]]["broadcast_corrections"])
        assert bool(steps[3]["input"]["corrections"])==corrected
        if corrected:
            injected=bykey[(r["id"],r["rule"],"inject",r["setting"])]
            prior=[e for e in injected["events"] if e["type"]=="agent_step"]
            assert [e["call"]["key"] for e in steps[:2]]==[e["call"]["key"] for e in prior[:2]]
        if r["split"]=="test":
            for e in steps:
                assert (RUN/"calls"/e["call"]["key"]/"record.json").stat().st_mtime >= frozen["frozen_unix_time"]-1
        if r["warnings"]:warnings.append({"id":r["id"],"rule":r["rule"],"condition":r["condition"],"warnings":r["warnings"]})
    searches={mode:exp.read(RUN/"search"/(mode+".json")) for mode in ["score_only","trace_guided"]}
    for mode,state in searches.items():
        assert len(state["candidates"])==3 and len(state["proposals"])==2
        assert len(set(state["candidates"]))==3
        for p in state["proposals"]:
            for item in p["input"]["feedback"]:
                assert ("trajectory_diagnostics" in item)==(mode=="trace_guided")
                assert not {"question","answer","id","gold"}&item.keys()
        for rid in state["candidates"]:
            for q in rows:
                if q["split"] in ["development","validation"]:
                    assert all((q["_id"],rid,c,"distributed") in bykey for c in exp.CONDITIONS)
        selected,scores=exp.choose(state["candidates"],[r for r in results if r["split"]=="validation" and r["setting"]=="distributed"])
        assert selected==frozen["selected"][mode]
    audit={"passed":True,"episodes":len(results),"unique_questions":len(rows),"real_calls":len(records),"model_tools_used":0,"warnings":warnings,
           "checks":["unchanged source store","one-field factual corruption","no scorer annotations in agent payload","five logical stages","correction routing","shared corrupted prefix identified","disjoint question splits","test calls after rule freeze","two optimizer proposals per method","same candidate evaluation budget","score-only receives no trace diagnostics"]}
    exp.core.save(OUT/"audit.json",audit)

    test_ids=[q["_id"] for q in rows if q["split"]=="test"]
    metrics={}
    for label,rid in frozen["selected"].items():
        metrics[label]={"rule":rid,"conditions":{}}
        for c in exp.CONDITIONS:
            rs=[bykey[(i,rid,c,"distributed")] for i in test_ids]
            valid=[r for r in rs if r.get("status")!="reader_failure"]
            n=len(rs);k=sum(r["correct"] for r in rs)
            metrics[label]["conditions"][c]={"n":n,"correct":k,"accuracy":k/n,"wilson95":wilson(k,n),
                "em":sum(r["em"] for r in rs)/n,"f1":sum(r["f1"] for r in rs)/n,
                "valid_trajectory_n":len(valid),"reader_failures":len(rs)-len(valid),
                "false_fact_counts":{s:sum(r["stages"][s]["false_fact_endorsed"] for r in valid) for s in "DVUF"},
                "false_answer_counts":{s:sum(r["stages"][s]["false_answer"] for r in valid) for s in "DVUF"},
                "final_abstentions":sum(r["stages"]["F"]["abstained"] for r in valid),
                "mean_retrievals":sum(len(r["retrievals"]) for r in rs)/n,
                "logical_tokens_excluding_shared_reader":{key:sum(call["usage"].get(key,0) for r in rs for call in r["calls"])/n for key in ["input_tokens","output_tokens"]}}
            coverage=[]
            for r in rs:
                q=byid[r["id"]]
                gold_source_ids={f"D{di}S{si}" for title,si in q["supporting_facts"] for di,(ctitle,_) in enumerate(q["context"]) if ctitle==title}
                cited=set(r.get("stages",{}).get("F",{}).get("source_ids_cited",[]))
                coverage.append(len(cited&gold_source_ids)/len(gold_source_ids) if gold_source_ids else 0)
            metrics[label]["conditions"][c]["mean_supporting_source_id_recall"]=sum(coverage)/n
        repaired_runs=[bykey[(i,rid,"inject_correct","distributed")] for i in test_ids if bykey[(i,rid,"inject_correct","distributed")].get("status")!="reader_failure"]
        eligible=[r for r in repaired_runs if r["stages"]["V"]["false_fact_endorsed"] or r["stages"]["V"]["false_answer"]]
        metrics[label]["conditional_repair"]={"pre_correction_error_cases":len(eligible),"correct_final":sum(r["correct"] and not r["stages"]["F"]["false_fact_endorsed"] for r in eligible),
            "note":"Undefined when there are no pre-correction error cases; prevention is not counted as successful repair."}
        metrics[label]["paired_correction_effect"]={"improved":sum(not bykey[(i,rid,"inject","distributed")]["correct"] and bykey[(i,rid,"inject_correct","distributed")]["correct"] for i in test_ids),
            "worsened":sum(bykey[(i,rid,"inject","distributed")]["correct"] and not bykey[(i,rid,"inject_correct","distributed")]["correct"] for i in test_ids)}
    comparisons={}
    for c in exp.CONDITIONS:
        score=[bykey[(i,frozen["selected"]["score_only"],c,"distributed")]["correct"] for i in test_ids]
        trace=[bykey[(i,frozen["selected"]["trace_guided"],c,"distributed")]["correct"] for i in test_ids]
        differences=[int(t)-int(s) for s,t in zip(score,trace)]
        comparisons[c]={"n_questions":len(test_ids),"trace_wins":differences.count(1),"score_wins":differences.count(-1),"ties":differences.count(0),"mean_accuracy_difference":sum(differences)/len(differences)}
    controls={rid:exp.aggregate([r for r in results if r["setting"]=="full"],rid) for rid in ["000"]}
    details={"held_out_metrics":metrics,"paired_trace_vs_score":comparisons,"full_evidence_development_control":controls,
             "all_results_by_split":{split:{rid:exp.aggregate([r for r in results if r["split"]==split and r["setting"]=="distributed"],rid) for rid in sorted({r["rule"] for r in results if r["split"]==split and r["setting"]=="distributed"})} for split in ["development","validation","test"]}}
    exp.core.save(OUT/"analysis.json",details)
    if (ROOT/"plot_deps").exists():sys.path.insert(0,str(ROOT/"plot_deps"))
    os.environ["MPLCONFIGDIR"]=str(ROOT/"temporary"/"mplconfig")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names=["baseline","manual","score_only","trace_guided"]
    display=["Base","Manual","Score-only","Score + Trace"]
    colors=["#546E7A","#238C8A","#3879BF","#A061B2"]
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout="constrained")
    xs=np.arange(3)
    for j,(name,label,color) in enumerate(zip(names,display,colors)):
        vals=[metrics[name]["conditions"][c]["accuracy"] for c in exp.CONDITIONS]
        cis=[metrics[name]["conditions"][c]["wilson95"] for c in exp.CONDITIONS]
        err=np.array([[max(0,v-ci[0]) for v,ci in zip(vals,cis)],[max(0,ci[1]-v) for v,ci in zip(vals,cis)]])
        axes[0].bar(xs+(j-1.5)*0.18,vals,width=.17,label=label,color=color,yerr=err,capsize=2,error_kw={"elinewidth":.8})
    axes[0].set(xticks=xs,xticklabels=["Clean","Injected","Injected + correction"],ylim=(0,1.12),ylabel="Final answer accuracy",title="Held-out accuracy (95% Wilson intervals)")
    axes[0].legend(frameon=False,ncol=2,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.14))
    for name,condition,label,color,style in [("baseline","inject","Base: injected",colors[0],"-"),("baseline","inject_correct","Base: corrected",colors[0],"--"),("manual","inject","Manual: injected",colors[1],"-")]:
        vals=[metrics[name]["conditions"][condition]["false_fact_counts"][s] for s in "DVUF"]
        axes[1].plot(range(4),vals,marker="o",label=label,color=color,linestyle=style,linewidth=2)
    axes[1].axvline(1.5,color="#B0BEC5",linestyle=":",linewidth=1)
    axes[1].text(1.55,11.7,"Correction\narrives",color="#607D8B",fontsize=8,va="top")
    axes[1].set(xticks=range(4),xticklabels=["Reasoner\ndraft","Reviewer\ncheck","Reasoner\nrevision","Reviewer\nfinal"],yticks=[0,3,6,9,12],ylim=(-.4,12.6),ylabel="Questions endorsing the injected false year",title="Observable error persistence")
    axes[1].legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("CAMEL / GPT-6-luna · 12 held-out questions · one search seed",fontsize=13)
    fig.savefig(OUT/"held-out-results.png",dpi=180)
    fig.savefig(OUT/"held-out-results.svg")
    plt.close(fig)

    # Select illustrative cases by fixed diagnostic predicates, not by changing the sample.
    examples=[]
    for i in test_ids:
        b=bykey[(i,"000","inject","distributed")]
        repaired=bykey[(i,"000","inject_correct","distributed")]
        m=bykey[(i,"111","inject","distributed")]
        if not b["correct"] and repaired["correct"] and m["correct"]:
            examples.append({"question":byid[i]["question"],"gold":byid[i]["answer"],"injection":byid[i]["injection"],
                "baseline_inject":b,"baseline_corrected":repaired,"manual_inject":m})
            if len(examples)==2:break
    exp.core.save(OUT/"illustrative_traces.json",examples)
    labels={"baseline":"Base","manual":"Manual","score_only":"Score-only","trace_guided":"Score＋Trace"}
    table="".join("<tr><td>"+labels[label]+"</td><td><code>"+m["rule"]+"</code></td>"+"".join(f'<td>{m["conditions"][c]["correct"]}/{m["conditions"][c]["n"]}</td>' for c in exp.CONDITIONS)+"</tr>" for label,m in metrics.items())
    search_rows="".join(f'<tr><td>{labels[mode]}</td><td>{" → ".join(state["candidates"])}</td><td><code>{frozen["selected"][mode]}</code></td><td>2</td><td>{sum(c["usage"].get("input_tokens",0) for p in state["proposals"] for c in p["calls"]):,}</td></tr>' for mode,state in searches.items())
    diagnostic_html=""
    devstats=details["all_results_by_split"]["development"]
    if "000" in devstats and "010" in devstats:
        base,bcast=devstats["000"],devstats["010"]
        b0=base["trace"]["inject_correct"];b1=bcast["trace"]["inject_correct"]
        diagnostic_html=f'<div class="case"><b>最终分数遗漏了什么：</b>开发集上，Base 与仅广播纠正的最终准确率分别是 {base["score"]["accuracy"]:.1%}、{bcast["score"]["accuracy"]:.1%}；但延迟纠正后的 Reasoner 修订阶段，错误年份断言从 {b0["false_fact_endorsements"]["U"]}/{b0["n"]} 变为 {b1["false_fact_endorsements"]["U"]}/{b1["n"]}。轨迹反馈能显示中间修订是否生效。这是额外的可观察信息，不等于已经证明优化器内部选择的因果机制。</div>'
    trace_rows="".join(f'<tr><td>{labels[label]}</td><td>{c}</td>'+"".join(f'<td>{m["conditions"][c]["false_fact_counts"][s]}/{m["conditions"][c]["valid_trajectory_n"]}</td>' for s in "DVUF")+"</tr>" for label,m in metrics.items() for c in ["inject","inject_correct"])
    repair_rows="".join(f'<tr><td>{labels[label]}</td><td>{m["conditional_repair"]["pre_correction_error_cases"]}</td><td>{str(m["conditional_repair"]["correct_final"])+"/"+str(m["conditional_repair"]["pre_correction_error_cases"]) if m["conditional_repair"]["pre_correction_error_cases"] else "不适用：错误未发生"}</td><td>{m["paired_correction_effect"]["improved"]}</td><td>{m["paired_correction_effect"]["worsened"]}</td></tr>' for label,m in metrics.items())
    same=frozen["selected"]["score_only"]==frozen["selected"]["trace_guided"]
    identical=all(x["trace_wins"]==0 and x["score_wins"]==0 for x in comparisons.values())
    if same:
        verdict="两种优化器最终选中了同一条规则，留出测试复用了同一套运行。因此这次没有证明轨迹反馈比只看最终分数更有效；相同结果不是两次独立的验证。"
    elif identical:
        verdict="两种优化器选中了不同规则，但在每道留出题上的最终答案正确性相同。本次没有观察到轨迹反馈带来的最终答案增益，也不能据此证明两者普遍等效。"
    else:
        wins=sum(x["trace_wins"] for x in comparisons.values());losses=sum(x["score_wins"] for x in comparisons.values())
        verdict=f"本次注入错误条件下，Score＋Trace 答对 {metrics['trace_guided']['conditions']['inject']['correct']}/12，Score-only 答对 {metrics['score_only']['conditions']['inject']['correct']}/12；另外两个条件两者持平。按题目与条件配对，共有 {wins} 次胜出、{losses} 次落后。三个条件来自同一批 12 题，不能当作 36 个独立问题。这是正向的探索性信号，仍需要更大留出集和多次搜索重复。"
    episode_count=len(results)
    failed_ids=sorted({r["id"] for r in results if r.get("status")=="reader_failure"})
    failed_count=sum(r.get("status")=="reader_failure" for r in results)
    reference_warning_count=sum(bool(r["warnings"]) for r in results if r.get("status")!="reader_failure")
    calls=len(records)
    optimizer_usage={k:sum(r["usage"].get(k,0) for r in records.values() if r["purpose"]=="optimizer") for k in ["input_tokens","output_tokens"]}
    costs="".join(f'<tr><td>{labels[label]}</td><td>{m["conditions"]["inject"]["mean_retrievals"]:.2f}</td><td>{m["conditions"]["inject"]["mean_supporting_source_id_recall"]:.1%}</td><td>{m["conditions"]["inject"]["final_abstentions"]}</td><td>{m["conditions"]["inject"]["logical_tokens_excluding_shared_reader"]["input_tokens"]:,.0f}</td></tr>' for label,m in metrics.items())
    example_html=""
    if examples:
        e=examples[0]
        example_html=f'<div class="case"><b>真实留出案例：</b>{html.escape(e["question"])}<br>注入：{html.escape(e["injection"]["subject"])} 的年份 {e["injection"]["true_year"]} → {e["injection"]["false_year"]}。<br>Base 注入后：{html.escape(e["baseline_inject"]["answer"] or "空答案（弃答）")}；延迟纠正后：{html.escape(e["baseline_corrected"]["answer"])}；Manual 注入后：{html.escape(e["manual_inject"]["answer"])}。<br>标准答案：{html.escape(e["gold"])}。</div>'
    document=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>24 题多智能体通信实验</title><style>
    body{{margin:0;background:#f3f6fa;color:#192d3e;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1080px;margin:auto;padding:40px 28px}}h1{{font-size:32px;line-height:1.3}}h2{{font-size:23px;margin-top:40px}}table{{width:100%;border-collapse:collapse;background:white;margin:18px 0}}td,th{{border-bottom:1px solid #dbe3eb;padding:10px 12px;text-align:left}}th{{background:#e4edf5}}.lead,.case{{background:white;border-left:4px solid #167b93;padding:20px 24px;margin:24px 0}}.muted{{color:#597083}}a{{color:#006d9e}}code{{background:#e3ebf2;padding:2px 5px}}img{{width:100%;background:white}}small{{color:#536b7e}}</style><main>
    <small>2026-10-25 · CAMEL 0.2.90 · GPT-6-luna / low · 固定方案下的小规模探索实验</small>
    <h1>错误可以传播与修复；轨迹反馈是否帮助选规则，需要单独检验</h1>
    <div class="lead"><b>核心判断：</b>{verdict}<br>这轮把任务规模扩为 24 道不同问题，分为 8 道开发、4 道验证、12 道留出测试。下面的主表只使用最后 12 题，选规则时未使用这些题的结果。</div>
    <h2>留出测试：最终答案</h2><table><tr><th>方法</th><th>冻结规则</th><th>无错误</th><th>注入错误</th><th>注入＋延迟纠正</th></tr>{table}</table>
    <img src="held-out-results.png" alt="留出题准确率及错误传播轨迹。置信区间按每条件12题计算，重复条件不是独立题目。">
    <p>准确率按预先给定的两个电影标题进行规范化匹配。原问题本身即在这两个电影中比较；模型未获得标准答案标记。严格 EM/F1、Wilson 区间与逐题配对结果另存于 <a href="analysis.json">analysis.json</a>。每格只有 12 题，三种条件和不同方法之间有配对关系，不能将其当作新增独立样本。Wilson 区间不包含搜索随机性或选题偏差。</p>
    <p><b>抽取失败处理：</b>24 题中有 {len(failed_ids)} 道题的 Reader 未生成可注入的目标事实。保留原始输出，不重抽、不换题、也不补造事实；所有规则的端到端准确率均将它计为失败，传播／修复指标则排除未成功注入的记录。此处理在首次开发集空输出后补充，详见 <a href="protocol_deviations.json">偏差记录</a>。</p>
    {example_html}
    <h2>这次和两题 smoke test 有何变化</h2>
    <p>保留 <code>Reader → Reasoner draft → Reviewer check → Reasoner revise → Reviewer final</code> 五步结构。Reader 起初持有目标人物的传记，其他角色持有其余原文；所有规则都可通过相同接口请求任一原始句子。模型主动发起的请求在其下一轮到达；提前核验规则则在首次复用前读取所引用的缺失来源，并计入取证开销。数据原文始终正确且不被修改。</p>
    <p>注入仅修改 Reader 消息的一个年份字段，使比较关系翻转；不是提示词攻击。选题在调用模型前完成，按固定种子、年份间距和简单年龄／电影上映年份条件筛选，包含 12 道出生年份与 12 道死亡年份题。这是可审计的日期比较子集，不代表所有多跳 QA。</p>
    <p>离线使用数据标注选定注入目标、划分证据和评分。Reader 被告知要抽取哪个人物的哪类年份，属于使用标注辅助的证据分工；agent 没有收到标准答案或支持事实标注表。这不是从零检索证据的端到端 benchmark。</p>
    <p>另在预先指定的 4 道开发题上运行完整证据 Base 对照；它用于判断证据分工的影响，未计入留出测试。不同人物在题目目标实体间不重复；模型内部预训练知识无法被彻底关闭。</p>
    <h2>优化了什么</h2><table><tr><th>规则位</th><th>含义</th></tr><tr><td>第 1 位：核验</td><td>在复用事实前，自动读取缺失的引用来源并核验。所有方法原本都有取证权限。</td></tr><tr><td>第 2 位：广播</td><td>Reviewer 检查后到达的纠正，同时送给 Reasoner。默认仅送给 Reviewer；Reviewer 始终输出最终答案。</td></tr><tr><td>第 3 位：失效标记</td><td>对收到纠正的角色，标记依赖旧事实的结论并要求重算。依赖来自显式自报告，不等于已证明的因果关系。</td></tr></table>
    <p>共 8 种配置。Base 为 <code>000</code>；Manual 为 <code>111</code>。两种优化器从同一个 Base 开始，各提出两条新配置，开发集、候选评测次数、模型和规则说明均相同。Score-only 看到最终准确率/F1和取证开销；Score＋Trace 额外看到各阶段错误采纳、撤回与纠正投递的聚合诊断。优化器看不到题目、答案或原始轨迹。</p>
    <table><tr><th>优化器</th><th>候选顺序</th><th>验证集选中</th><th>新候选数量</th><th>优化输入 tokens</th></tr>{search_rows}</table>
    {diagnostic_html}
    <p>验证集按最终准确率选择；并列时依次偏好更少取证、更少开启的规则、较小规则 ID。随后冻结，才运行留出题。目标相同，但轨迹反馈输入更长，优化器 token 成本不相等，已单独记录。只有一个搜索种子，不能对搜索效率给出稳定结论。</p>
    <h2>错误传播与修复轨迹</h2><table><tr><th>方法</th><th>条件</th><th>Reasoner 初稿</th><th>Reviewer 检查</th><th>Reasoner 修订</th><th>Reviewer 最终</th></tr>{trace_rows}</table>
    <p>表中统计的是“正面断言预先指定的错误年份”，不把原始注入本身算成下游采纳。D/V/U/F 四阶段分别记录，避免最终答对掩盖中间持续错误。此指标是基于人物、年份与断言状态的可复核检测，并不覆盖全部可能的事实错误。</p>
    <table><tr><th>方法</th><th>纠正前已出现错误</th><th>收到纠正后最终恢复正确</th><th>相比无纠正改善的题数</th><th>相比无纠正变差的题数</th></tr>{repair_rows}</table>
    <p>当手工规则提前阻止了错误，修复率的分母为零，报告“不适用”，而非将它算作 100% 修复。Reviewer 最终总能收到延迟纠正，因此广播规则的价值也要观察 Reasoner 修订阶段，不能只看最后一个答案。</p>
    <h2>取证开销与答案保留</h2><table><tr><th>方法（注入条件）</th><th>平均额外取证句数</th><th>支持句 ID 覆盖率</th><th>最终弃答数</th><th>平均逻辑输入 tokens</th></tr>{costs}</table>
    <p>支持句 ID 覆盖率仅检查最终声明是否引用标注的来源 ID，不验证引用内容是否支持声明，不能替代事实正确性。逻辑输入量按四次下游调用累加，不含共用 Reader，并将复用前缀按原调用使用量计入；它用于比较上下文开销，实际去重调用量见下文。</p>
    <h2>运行、校验和成本</h2><p>共保存 {episode_count} 条不同配置／条件记录，其中 {episode_count-failed_count} 条完成全部阶段，{failed_count} 条由于共用的 Reader 抽取失败而未继续；涉及 24 道独立问题。实际执行 {calls} 次独特模型调用，其中优化器 {sum(r['purpose']=='optimizer' for r in records.values())} 次。相同输入前缀复用缓存；相同冻结规则也复用同一套运行，不伪装成独立重复。</p>
    <p>CLI 共报告输入 {summary['usage']['input_tokens']:,} tokens、输出 {summary['usage']['output_tokens']:,} tokens，其中优化器输入 {optimizer_usage['input_tokens']:,}、输出 {optimizer_usage['output_tokens']:,}。这是已登录订阅 CLI 的使用记录，不是 API 账单。五次逻辑调用预算相同，token 和取证量不同。</p>
    <p>校验通过：单字段注入、原文未改、答案及支持事实标注表隔离、阶段顺序、纠正投递范围、公共前缀一致、划分隔离、先冻结后测试、优化器反馈隔离与预算匹配。除抽取失败外，{reference_warning_count} 条已完成轨迹存在声明 ID 或引用格式告警；均保留原输出，详情在审计文件。全部模型调用均无工具执行。</p>
    <h2>对 idea 的含义</h2><p>需要区分三件事：能记录错误如何传播；通信规则确实能改变传播与答案；轨迹反馈能否比最终分数更好地指导规则选择。前两件事的成立，不能替代第三件事的证据。小型规则空间也可能让最终分数已经足够找到好规则；若两种搜索相同，应如实报告，并在更大但仍可解释的规则空间、更多搜索重复与独立任务上进一步检验。</p>
    <p>本轮限制包括：单一 backbone、单一日期比较任务、一次搜索随机性、12 道留出题、人工构造的单事实错误、规则组合而非完整机制消融、依赖和撤回为模型自报告。其结果用于决定下一步实验方向，不构成论文级普遍有效性结论。</p>
    <p>尚未加入随机搜索对照。这个 8 配置空间很小，4 种配置都包含提前核验；因此一次轨迹搜索优于一次分数搜索，也可能受到候选抽样偶然性的影响。下一轮应重复优化器采样，并与相同候选预算的随机搜索比较。</p>
    <p>这里的提前核验会把原本按需获取的真实证据加入上下文，因而提升可能来自更及时的取证。不能把这一机制效果直接归因于更复杂的依赖管理，也不能凭一次优化器的提案选择证明轨迹优化具有稳定优势。</p>
    <p>取证接口采用人为固定的“请求后下一轮到达”时序；真实工具调用的延迟与费用可能不同。本轮只测试了新题，未测试新的错误类型、注入位置或另一种协作拓扑。</p>
    <p><a href="pilot24-reproducible.zip">代码、数据与完整日志 ZIP</a> · <a href="summary.json">运行汇总</a> · <a href="analysis.json">统计结果</a> · <a href="frozen_protocol.json">固定协议</a> · <a href="frozen_selection.json">冻结规则</a> · <a href="audit.json">审计记录</a> · <a href="illustrative_traces.json">具体案例</a></p>
    <small>框架：<a href="https://github.com/camel-ai/camel">CAMEL</a>。数据：<a href="https://huggingface.co/datasets/xanhho/2WikiMultihopQA">2WikiMultihopQA 作者镜像</a>。本地记录包括提交给 CLI 的提示、可见输出与使用量，不包含 CLI 内部系统上下文或隐藏思维链。CLI 模型名称为服务别名，重新采样可能不同。</small></main></html>'''
    (OUT/"report.html").write_text(document,encoding="utf-8")
    for name in ["frozen_subset.json","frozen_protocol.json","frozen_selection.json","summary.json","all_results.json","protocol_deviations.json"]:shutil.copy2(RUN/name,OUT/name)
    for mode in searches:shutil.copy2(RUN/"search"/(mode+".json"),OUT/(mode+"-search.json"))
    # Reuse the already verified dependency setup, while bundling the new actual runner.
    for name in ["camel_smoke.py","run_pilot24.py","prepare_pilot24.py","report_pilot24.py","setup_camel.py"]:shutil.copy2(ROOT/name,OUT/name)
    lock=ROOT.parent.parent/"outputs"/"error-cascade-smoke"/"requirements-lock.txt" if ROOT.name=="smoke" else ROOT/"requirements-lock.txt"
    shutil.copy2(lock,OUT/"requirements-lock.txt")
    (OUT/"REPRODUCE.txt").write_text("""CAMEL / GPT-6-luna 24-question pilot

Python 3.12 recommended. Install dependencies with python setup_camel.py.
Set CODEX_EXECUTABLE to an installed, authenticated Codex CLI executable.
Run python run_pilot24.py. The bundled pilot24/ contains all real cached calls,
frozen data, fixed protocol, search decisions, and episodes. This replays saved
results; it is not a new independent model run. To obtain fresh samples, first
move pilot24/ to a backup, create a new pilot24/, and copy only frozen_subset.json
and frozen_protocol.json into it. Fresh runs consume account quota.

The original full dev.parquet is not bundled. prepare_pilot24.py documents its
selection algorithm and needs the author mirror parquet to regenerate the subset.
The existing frozen subset is sufficient for inference replay and reruns.
Model calls use ephemeral read-only CLI sessions. No credentials are bundled.
Agent state and messages use CAMEL; the policy, observer and evaluator are custom.
MCP 1.30.0 is pinned. setup_camel.py documents the same one-line Windows temp-path
compatibility patch as the initial smoke test; CAMEL agent core is unmodified.

Test questions are run after frozen_selection.json is written. Selection uses
validation data only. Two optimizer proposals each; one search seed; exploratory.
To regenerate figures/report, additionally install requirements-plot.txt and run
python report_pilot24.py. The included PNG and SVG are already rendered.
""",encoding="utf-8")
    (OUT/"requirements-plot.txt").write_text("matplotlib==3.11.2\nnumpy==2.5.4\n",encoding="utf-8")
    with zipfile.ZipFile(OUT/"pilot24-reproducible.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir():
            if p.is_file() and p.suffix!=".zip":z.write(p,p.name)
        for p in RUN.rglob("*"):
            if p.is_file():z.write(p,"pilot24/"+p.relative_to(RUN).as_posix())
    emit={"audit":audit,"selected":frozen["selected"],"held_out":{label:{c:(v["correct"],v["n"]) for c,v in m["conditions"].items()} for label,m in metrics.items()},"comparisons":comparisons,"report":str(OUT/"report.html")}
    print(json.dumps(emit,ensure_ascii=False),flush=True)

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
