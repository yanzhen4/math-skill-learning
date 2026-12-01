"""Materialize manually reviewed cluster decisions; no generation or training calls."""
import json,re,csv,collections,html,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
P=ROOT/'data/analysis/math-skill-clusters-v1'
def read(p):return [json.loads(x) for x in p.read_text().splitlines()]
qs={x['problem_id']:x for x in read(P/'assignments.jsonl')}
ex={i for c in read(P/'strict_semantic_accepted.jsonl') for i in c['problem_ids']}
cs=[c for c in read(P/'clusters.jsonl') if c['size']==5 and not ex.intersection(c['problem_ids'])]
def norm(s):
 s=re.sub(r'\[asy\].*?\[/asy\]',' DIAGRAM ',s,flags=re.S)
 return re.sub(r'\s+',' ',re.sub(r'\d+(?:\.\d+)?',' NUM ',s.lower())).strip()
templates=collections.defaultdict(list)
for pid in sorted(ex):templates[norm(qs[pid]['problem'])].append(pid)
manual={}
for l in (OUT/'decisions.tsv').read_text().splitlines():
 cid,spec,reason=l.split('\t');manual[cid]=(spec,reason)
assert set(manual)=={c['cluster_id'] for c in cs}
graph_hold={'C0040','C0489','C0493','C0514','C0639','C0985'}
basic={'C0003','C0018','C0080','C0097','C0112','C0117','C0119','C0131','C0143','C0150','C0153','C0174','C0197','C0212','C0231','C0281','C0292','C0328','C0354','C0356','C0372','C0407','C0412','C0537','C0568','C0597','C0640','C0641','C0653','C0657','C0662','C0670','C0719','C0722','C0798','C0868','C1099'}
review=[];selected=[];reserve=[];holds=[];issues=[];clean_groups=[]
for c in cs:
 cid=c['cluster_id'];spec,reason=manual[cid]; original_groups=[];candidate_groups=[]
 for k,part in enumerate([] if spec=='-' else spec.split(';'),1):
  nums,method=part.split(':',1);pos=[int(n) for n in nums];assert len(set(pos))==len(pos)
  original_groups.append(pos);eligible=[]
  for n in pos:
   q=qs[c['problem_ids'][n-1]];hit=templates.get(norm(q['problem']),[])
   item=dict(cluster_id=cid,position=n,problem_id=q['problem_id'],source=q['source'])
   if hit:issues.append(dict(item,reason='与评估315题的数字归一化模板完全一致',evaluation_matches=[qs[i]['source'] for i in hit]));continue
   if cid=='C0891' and n==4:issues.append(dict(item,reason='与本组第3题同为3:20钟表夹角，删除语义重复'));continue
   eligible.append(n)
  g=dict(group_id=f'{cid}-G{k}',original_cluster=cid,method=method,positions=eligible,problem_ids=[c['problem_ids'][n-1] for n in eligible],sources=[qs[c['problem_ids'][n-1]]['source'] for n in eligible],basic_control=cid in basic)
  if cid in graph_hold:g['status']='图形或表述处理后再用';holds.append(g)
  elif len(eligible)>=3:g['status']='推荐';clean_groups.append(g)
  elif len(eligible)==2:g['status']='二题备用';reserve.append(g)
  else:g['status']='不足两题，暂不入选'
  candidate_groups.append(g)
 active=[g for g in candidate_groups if g['status']=='推荐']
 if cid in graph_hold:status='输入修订'
 elif len(active)==1 and len(active[0]['positions'])==5:status='完整保留'
 elif active:status='部分保留'
 elif any(g['status']=='二题备用' for g in candidate_groups):status='二题备用'
 else:status='不纳入本轮'
 record=dict(c,status=status,reason=reason,basic_control=cid in basic,groups=candidate_groups,questions=[qs[i] for i in c['problem_ids']]);review.append(record)
 for g in active:
  for pid in g['problem_ids']:
   selected.append(dict(qs[pid],review_group=g['group_id'],shared_method=g['method'],basic_control=g['basic_control'],eligibility='method_compatible_candidate',trajectory_verified=False))
assert len({q['problem_id'] for q in selected})==len(selected)
assert not {q['problem_id'] for q in selected}.intersection(ex)
# Names identify conservative merge proposals, not a newly validated global reclustering.
methods=collections.defaultdict(list)
for g in clean_groups:methods[g['method']].append(g['group_id'])
summary=dict(original_clusters=len(cs),original_questions=sum(c['size'] for c in cs),cluster_decisions=dict(collections.Counter(c['status'] for c in review)),recommended_groups=len(clean_groups),recommended_questions=len(selected),basic_groups=sum(g['basic_control'] for g in clean_groups),basic_questions=sum(q['basic_control'] for q in selected),nonbasic_questions=sum(not q['basic_control'] for q in selected),reserve_groups=len(reserve),reserve_questions=sum(len(g['positions']) for g in reserve),graph_hold_groups=len(holds),graph_hold_questions=sum(len(g['positions']) for g in holds),template_duplicate_questions=len({i['problem_id'] for i in issues if 'evaluation_matches' in i}),within_cluster_semantic_duplicates=1,distinct_method_names=len(methods),review_scope='逐组读1100题题干，审核共享方法与单来源覆盖；对条件异常及方法歧义查参考解。非1100题独立数值答案全验；生成SFT轨迹后需验答案和步骤，RL需答案评分器校验。',threshold='推荐组至少3题；二题组单独备用；不补题凑5题；图形输入修订后另审。',training_started=False,skill_generation_started=False)
for name,data in [('review.jsonl',review),('recommended_groups.jsonl',clean_groups),('recommended_questions.jsonl',selected),('reserve_groups.jsonl',reserve),('quarantine_issues.jsonl',issues)]:
 (OUT/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
(OUT/'method_merge_candidates.json').write_text(json.dumps(dict(methods),ensure_ascii=False,indent=2))
with (OUT/'cluster_review.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['聚类','结论','基础对照','保留题号','共享方法','理由'])
 for c in review:w.writerow([c['cluster_id'],c['status'],c['basic_control'],'; '.join(','.join(g['sources']) for g in c['groups'] if g['status']=='推荐'),'; '.join(g['method'] for g in c['groups']),c['reason']])
e=html.escape
parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>训练侧220聚类审核</title><style>body{max-width:1100px;margin:36px auto;padding:0 24px;font:16px/1.7 system-ui;color:#172536}h1{line-height:1.3}article{border:1px solid #d4dce5;padding:18px 22px;border-radius:10px;margin:18px 0}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 monospace;background:#f5f7fa;padding:14px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #d4dce5;text-align:left}input,select{padding:10px;margin:8px;border:1px solid #aaa}small{color:#526171}.stats{background:#eff6ff;padding:18px}a{color:#1764b0}</style><h1>训练侧220组 · 方法适用性审核</h1>']
parts += [f'<div class="stats">1100题 → 推荐 {len(clean_groups)} 个组 / {len(selected)} 题（基础对照 {summary["basic_questions"]} 题）；二题备用 {summary["reserve_groups"]} 组。<br>数字模板与评估重复10题、同组语义重复1题已从推荐清单排除。</div><p>标准：共同适用条件、有限具体步骤、来源题能够展示关键操作、输入完整。推荐组至少3题；组数不等于独立skill数，同方法组可合并。</p><p>{e(summary["review_scope"])}</p><p>纠正前次抽查：C1223第1题CHX=73°，高线关系已复核；C0036第1题采用幂零矩阵二项式截断。</p><input id="search" placeholder="搜索聚类、方法、题号" oninput="filter()"><select id="status" onchange="filter()"><option value="">所有结论</option>完整保留<option>部分保留</option><option>二题备用</option><option>输入修订</option><option>不纳入本轮</option></select>']
# Explicitly encode every status option to avoid malformed controls.
parts[-1]=parts[-1].replace('<option>完整保留<option>','<option>完整保留</option><option>') if '<option>完整保留<option>' in parts[-1] else parts[-1].replace('</option>完整保留<option>','</option><option>完整保留</option><option>')
for c in review:
 parts += [f'<article data-status="{e(c["status"])}"><h2>{c["cluster_id"]} · {e(c["status"])}'+(' · 基础对照' if c['basic_control'] else '')+f'</h2><small>{e(c["subject"])}；原相似度 {c["min_pair_similarity"]:.3f}</small><p>{e(c["reason"])}</p><ul>']
 for g in c['groups']:parts += [f'<li>{e(g["status"])}：题{",".join(map(str,g["positions"])) or "无"} — {e(g["method"])}</li>']
 parts+=['</ul>']
 for j,q in enumerate(c['questions'],1):
  parts += [f'<details><summary>题{j} · {e(q["source"])} · {q["problem_id"]}</summary><pre>{e(q["problem"])}</pre><details><summary>数据集参考解答（原文）</summary><pre>{e(q["solution"])}</pre></details></details>']
 parts+=['</article>']
parts+=['<script>function filter(){let q=document.getElementById("search").value.toLowerCase(),s=document.getElementById("status").value;document.querySelectorAll("article").forEach(a=>a.hidden=!(a.textContent.toLowerCase().includes(q)&&(!s||a.dataset.status===s)))}</script></html>']
(OUT/'review.html').write_text(''.join(parts))
print(json.dumps(summary,ensure_ascii=False,indent=2))
