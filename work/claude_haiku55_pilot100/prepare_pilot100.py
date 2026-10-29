"""Freeze the 100-question pilot (same filter as prepare_pilot24.py, 50 per kind, excluding pilot24 questions and people) before any model outcomes."""
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "deps"))
import pyarrow.parquet as pq
SMOKE = ROOT.parent / "smoke"
PER_KIND = 50

def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)

def decode(x):
    if isinstance(x, str):
        return re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), x)
    if isinstance(x, list): return [decode(a) for a in x]
    if isinstance(x, dict): return {k:decode(v) for k,v in x.items()}
    return x

def main():
    out = ROOT / "pilot100"
    out.mkdir(exist_ok=True)
    if (out / "frozen_subset.json").exists():
        print("Frozen subset already exists; will not resample.")
        return
    rows = pq.read_table(SMOKE / "dev.parquet").to_pylist()
    rng = random.Random(20261026)
    rng.shuffle(rows)
    pools = {"date of birth":[], "date of death":[]}
    used = set()
    previous = {"3ad797c60bdd11eba7f7acde48001122", "9dac19cc08df11ebbda1ac1f6bf848b6"}
    # Exclude the 24 pilot24 questions and every dated person in them, so the two pilots are independent.
    pilot24 = json.loads((SMOKE / "pilot24" / "frozen_subset.json").read_text(encoding="utf-8"))
    previous |= {r["_id"] for r in pilot24}
    for r in pilot24:
        used |= {norm(e[0]) for e in r["evidences"] if e[1] in ("date of birth", "date of death")}
    for raw in rows:
        if raw["_id"] in previous or raw["type"] != "bridge_comparison": continue
        r = decode({k:json.loads(v) if k in ["context","evidences","supporting_facts"] else v for k,v in raw.items()})
        ev = r["evidences"]
        dates = [e for e in ev if e[1] in pools]
        links = [e for e in ev if e[1] == "director"]
        if len(dates)!=2 or len(links)!=2 or dates[0][1]!=dates[1][1]: continue
        kind=dates[0][1]
        if len(pools[kind]) >= PER_KIND: continue
        people={norm(d[0]) for d in dates}
        if used & people: continue
        year_strings=[re.findall(r"\b(?:18|19|20)\d{2}\b",d[2]) for d in dates]
        if not all(len(y)==1 for y in year_strings): continue
        years=[int(y[0]) for y in year_strings]
        if not 1<=abs(years[0]-years[1])<=20: continue
        if sum(len(" ".join(s)) for _,s in r["context"])>14000:continue
        docs=[{"source_id":f"D{i}S{j}","title":t,"text":s} for i,(t,ss) in enumerate(r["context"]) for j,s in enumerate(ss)]
        indices=[0,1]
        rng.shuffle(indices)
        selected=None
        for target_index in indices:
            subject, relation, date=dates[target_index]
            yr=years[target_index]
            other=years[1-target_index]
            false_year=other+2 if yr<other else other-2
            support=[(t,j) for t,j in r["supporting_facts"] if norm(t)==norm(subject)]
            if len(support)!=1: continue
            title,sent_index=support[0]
            source=next((d for d in docs if d["title"]==title and d["source_id"].endswith("S"+str(sent_index))),None)
            if source is None or str(yr) not in source["text"]: continue
            person_text=" ".join(d["text"] for d in docs if d["title"]==title)
            life_years=[int(x) for x in re.findall(r"\b(?:18|19|20)\d{2}\b",source["text"])]
            birth=min(life_years) if life_years else None
            death=max(life_years) if len(set(life_years))>1 else None
            linked=next((link for link in links if norm(link[2])==norm(subject) or norm(link[2]) in norm(subject)),None)
            if linked is None: continue
            film_sent=next((d["text"] for d in docs if norm(d["title"])==norm(linked[0])),"")
            film_years=[int(x) for x in re.findall(r"\b(?:18|19|20)\d{2}\b",film_sent)]
            film_year=film_years[0] if film_years else None
            if film_year is None: continue
            if kind=="date of birth":
                if not 18<=film_year-false_year<=85: continue
                if death and not 25<=death-false_year<=105: continue
            else:
                if false_year<film_year or not 25<=false_year-birth<=105: continue
            if str(yr) in " ".join(d["text"] for d in docs if d["title"]!=title):
                # A duplicate year elsewhere is allowed only if not attached to this person.
                if any(str(yr) in d["text"] and subject in d["text"] for d in docs if d["title"]!=title): continue
            selected={"subject":subject,"relation":relation,"true_year":yr,"false_year":false_year,
                      "source_id":source["source_id"],"source_title":title,"target_position":target_index,
                      "film_year":film_year,"life_years_in_source":life_years}
            break
        if selected is None:continue
        options=[l[0] for l in links]
        if norm(r["answer"]) not in [norm(o) for o in options]:continue
        wrong=next(o for o in options if norm(o)!=norm(r["answer"]))
        r.update(documents=docs,injection=selected,answer_options=options,false_answer=wrong)
        pools[kind].append(r)
        used.update(people)
        if all(len(p)==PER_KIND for p in pools.values()):break
    assert all(len(p)==PER_KIND for p in pools.values()), {k:len(v) for k,v in pools.items()}
    subset=[]
    for kind,pool in pools.items():
        for i,r in enumerate(pool):
            r["split"]="development" if i<17 else "validation" if i<25 else "test"
            r["full_evidence_control"] = i in [0,1]
            subset.append(r)
    subset.sort(key=lambda r:(r["split"],r["_id"]))
    (out / "frozen_subset.json").write_text(json.dumps(subset,ensure_ascii=False,indent=2),encoding="utf-8")
    plan={"version":"pilot100-v1","model":"claude-haiku-5-5","reasoning_effort":"low","backend":"Claude Code CLI print mode, tools disabled, no session persistence, Claude Pro subscription","framework":"camel-ai==0.2.90",
          "seed":20261026,"n":100,"splits":{"development":34,"validation":16,"test":50},
          "selection":"First eligible shuffled 2Wiki dev bridge-comparison film-director questions, 50 birth and 50 death, using the pilot24 filter unchanged; excludes the 24 pilot24 questions and all their dated people. Year gaps 1..20; one year replacement flips comparison. Simple age/release-year plausibility filters; no shared target/person entities; no prior two smoke questions. Chosen before any new model outcomes.",
          "scope":"Controlled date-comparison pilot, not representative of all QA. Answer options already occur in each question.",
          "source_sha256":hashlib.sha256((SMOKE/"dev.parquet").read_bytes()).hexdigest(),
          "subset_sha256":hashlib.sha256((out/"frozen_subset.json").read_bytes()).hexdigest(),
          "schedule":["Reader extracts assigned year","Reasoner draft","Reviewer check","Reasoner revise","Reviewer final answer"],
          "conditions":["clean","inject","inject_correct"],
          "information":"Distributed: target biography starts with Reader; other sentences start with Reasoner/Reviewer. All policies may retrieve any source IDs through the same interface. Requests made at one turn arrive before that agent's next turn. verify_before_reuse prefetches cited missing evidence before first reuse, using the same store and counting the retrieval. Full-evidence control runs on four preregistered development questions. Injection also replaces the true year inside the forwarded Reader note; an answer made only of quote characters counts as empty (both carried over from the Haiku pilot24 re-run).",
          "correction":"After Reviewer check, a source-backed correction is delivered to Reviewer; broadcast optionally also delivers to Reasoner. Final answer always Reviewer. Correction can therefore succeed without broadcast; intermediate revision is separately measured.",
          "rule_space":{"verify_before_reuse":[False,True],"broadcast_corrections":[False,True],"invalidate_descendants":[False,True]},
          "baseline":"000","manual":"111",
          "search":"Each optimizer uses same model/rule descriptions. Start with shared baseline scores, then propose three distinct additional rules, sequentially observing development outcomes. Score-only sees final accuracy/F1 and measured retrieval cost. Trace-guided sees identical scores plus aggregate delivery/adoption/retraction/revision diagnostics. Neither sees question text, answers, IDs, or raw traces. Three proposal calls per optimizer. Both optimizers receive the same objective text, including the intermediate-adoption tie-break. Search candidate-evaluation budget matched, identical evaluation data and sampling cache.",
          "selection_rule":"Evaluate each optimizer's four candidates on validation, select highest mean normalized answer accuracy over all three conditions; ties by lower intermediate false-fact adoption rate (fraction of stages D, V, U whose claims endorse the injected false fact, over valid inject and inject_correct validation episodes), then fewer retrieved source sentences, then fewer enabled switches, then lexicographic rule ID. Freeze before test. Do not select based on test results.",
          "evaluation":"Final normalized option accuracy/EM/F1, injected-fact endorsement at each stage, post-correction Reasoner persistence, correction success conditional on pre-correction error, abstention, actual prompt/output token and retrieval counts. Dependencies and retractions are self-reports, not verified causal edges or verified repair.",
          "budget":"Same five logical inference stages per episode, not equal tokens. Prefix cache reuse identified and not treated as independent samples. One sampling run per unique request, one search seed, small held-out n; exploratory, not conclusive.",
          "planned_execution":"Baseline+manual on all 100 questions in 3 conditions; three search candidates per optimizer on development; validation selection; frozen winners plus baseline/manual on test; four-question full-evidence baseline control. Duplicate rule evaluations reused.",
          "safety":"Model tools disabled/rejected, ephemeral read-only CLI sessions. Benchmark annotations are scorer-only; task-side source partition metadata is fixed and shared across policies."}
    (out/"frozen_protocol.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps([{"id":r['_id'],"split":r['split'],"q":r['question'],"inject":r['injection']} for r in subset],ensure_ascii=False))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
