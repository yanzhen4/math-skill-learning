"""Freeze a source/test manifest; reserve external questions for later audited SFT curation."""
import collections, hashlib, json, random, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
INP=ROOT/'output/analysis/math-skill-clusters-v1'
if not INP.is_dir():
    INP=ROOT/'data/analysis/math-skill-clusters-v1'
OUT=ROOT/'output/analysis/skill-transfer-315-v1'
SEED=230
MISSING=set('vector_projection units_digit_cycle rational_power multiset_permutations triangle_incircle linear_remainder_theorem linear_radical_equation base_multiplication'.split())
REPEATED=set('binomial_evaluation matrix_product modular_power_cycle reciprocal_sum_cauchy recover_linear_map evaluate_defined_function repeating_decimal_fraction parabola_standard_form terminating_fraction_count special_angle_trigonometry integer_gcd complex_arithmetic arithmetic_progression_count polynomial_expansion cartesian_to_polar'.split())
def normalize(s):return re.sub(r'\s+','',s).lower()
def tokens(s):return set(re.findall(r'[a-z]+|[+*/=^]',re.sub(r'\d+(?:\.\d+)?',' NUM ',s.lower())))
def dump(name,obj):
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def lines(name,rs):
 (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 fs=collections.defaultdict(list)
 for r in map(json.loads,(INP/'strict_semantic_accepted.jsonl').read_text().splitlines()):fs[r['family']]+=r['questions']
 assert len(fs)==39 and len(MISSING)==8 and len(REPEATED)==15 and not MISSING&REPEATED
 src=[];test=[];manifest=[]
 for family,qs in sorted(fs.items()):
  qs=sorted(qs,key=lambda q:q['problem_id'])
  rng=random.Random(f'{SEED}:{family}');first=rng.choice(qs)
  n=0 if family in MISSING else 2 if family in REPEATED else 1
  chosen=[] if n==0 else [first]
  if n==2:
   a=tokens(first['problem'])
   chosen.append(min((q for q in qs if q!=first),key=lambda q:(len(a&tokens(q['problem']))/max(1,len(a|tokens(q['problem']))),q['problem_id'])))
  ids={q['problem_id'] for q in chosen}
  category={0:'uncovered',1:'single_source',2:'repeated_source'}[n]
  for rank,q in enumerate(chosen,1):
   # Generator export deliberately omits reference solutions and curator procedure.
   src.append({k:q[k] for k in ['problem_id','source','problem']}|{'family':family,'category':category,'source_rank':rank})
  for q in qs:
   if q['problem_id'] not in ids:test.append(q|{'family':family,'category':category})
  manifest.append({'family':family,'category':category,'source_ids':[q['problem_id'] for q in chosen],'test_ids':[q['problem_id'] for q in qs if q['problem_id'] not in ids],'source_selection':'seed230 first; second maximizes number-normalized question-token distance; semantic diversity review pending'})
 allqs=[q for qs in fs.values() for q in qs]; reserved={q['problem_id'] for q in allqs};textset={normalize(q['problem']) for q in allqs}
 external=[q for q in map(json.loads,(INP/'assignments.jsonl').read_text().splitlines()) if q['problem_id'] not in reserved and normalize(q['problem']) not in textset]
 assert len(src)==46 and len(test)==269 and len(reserved)==315
 assert not {q['problem_id'] for q in src}&{q['problem_id'] for q in test}
 lines('skill_source_questions.jsonl',src);lines('test_questions_with_reference.jsonl',test)
 lines('external_sft_pool_manifest.jsonl',[{k:q[k] for k in ['problem_id','source','subject','seen_skill_generation_480','seen_frozen_sft475']} for q in external])
 dump('family_split.json',manifest)
 dump('summary.json',{'seed':SEED,'families':39,'category_families':dict(collections.Counter(m['category'] for m in manifest)),'source_questions':len(src),'test_questions':len(test),'external_sft_pool':len(external),'source_sha256':hashlib.sha256((OUT/'skill_source_questions.jsonl').read_bytes()).hexdigest(),'test_sha256':hashlib.sha256((OUT/'test_questions_with_reference.jsonl').read_bytes()).hexdigest(),'status':'split_prepared_skills_and_trajectories_not_generated','limitations':['Family allocation is a curated domain/method mix, not an exactly difficulty-matched randomization.','Second-source token diversity still requires mathematical review.','External pool is ID/text disjoint only; near-duplicates and method compatibility must be screened before SFT.','Full315 was inspected in curation; report as a curated development transfer benchmark.']})
 dump('sft_design.json',{'status':'design_only','initialization':'fresh fixed Base for controlled new experiment','excluded_question_ids':sorted(reserved),'skill_library':'generate from46 source questions only; retain per-source candidates and provenance; consolidate duplicates separately','uncovered_definition':'no source question from8 families; audit actual cross-family applicability after generation','trajectory_question_pool':'external_sft_pool_manifest.jsonl; no direct use before semantic/near-duplicate audit','trajectory_fields':['problem','candidate_skills','selected_skill_id_or_none','applicability_justification','skill_grounded_solution','final_answer'],'candidate_construction':'fix candidate count and order randomization across comparisons; assess coverage explicitly','uncovered_policy':'do not create missing-family skills using SFT questions; retain fallback solving without inventing a matching skill','quality_gates':['correct final answer checked against reference','selected skill genuinely applicable or none','each mathematical step valid','no answer-specific information embedded in skill','no near-duplicate of any315 reserved question'],'training_start':'after skill and trajectory audits; existing frozen475 unchanged','primary_comparison':'Base vs new SFT on same269 questions and same frozen skill candidates','metrics':['answer_accuracy','applicable_skill_selection','mathematical_execution','format_compliance','truncation','per_family_macro_accuracy'],'training_hyperparameters':'not assigned in this preparation step'})
 print((OUT/'summary.json').read_text())
if __name__=='__main__':main()
