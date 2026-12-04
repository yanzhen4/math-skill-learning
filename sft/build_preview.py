"""Build and independently review the ten-example multi-skill SFT preview."""
import json,os,subprocess,tempfile
from pathlib import Path

from sft.prompts.preview import AUDIT_PROMPT, GEN_PROMPT
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/runs/sft-multiskill-preview-10-v1'
def call(prompt,name):
 path=OUT/(name+'.receipt.json')
 if path.exists(): return json.loads(path.read_text())['result']
 env=os.environ.copy()
 for k in ['CURSOR_API_KEY','OPENAI_API_KEY']:env.pop(k,None)
 with tempfile.TemporaryDirectory(prefix='cs230-sft-preview-') as tmp:
  r=subprocess.run([str(Path.home()/'.local/bin/agent'),'--trust','--print','--mode','ask','--model','claude-opus-5-5-medium','--output-format','json',prompt],cwd=tmp,env=env,capture_output=True,text=True,timeout=420)
 if r.returncode: raise RuntimeError(r.stderr[-500:])
 obj=json.loads(r.stdout);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
 if obj.get('is_error'):raise RuntimeError('Teacher failed')
 return obj['result']
def parse(s):
 s=s.strip()
 if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
 return json.loads(s)
def main():
 rows=[json.loads(l) for l in (OUT/'teacher_inputs.jsonl').read_text().splitlines()]
 targets=[]
 for i in range(0,10,5):
  chunk=rows[i:i+5]
  result=parse(call(GEN_PROMPT+'\nINPUTS:\n'+json.dumps(chunk),f'generation-{i//5+1}'))
  targets.extend(result);print('generated',len(targets),flush=True)
 (OUT/'teacher_targets.json').write_text(json.dumps(targets,ensure_ascii=False,indent=2))
 audit_inputs=[{'input':{k:v for k,v in row.items() if k!='old_attempts'},'output':next(t for t in targets if t['sample_id']==row['sample_id'])} for row in rows]
 audits=parse(call(AUDIT_PROMPT+'\nEXAMPLES:\n'+json.dumps(audit_inputs),'audit'))
 (OUT/'audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2));print('audit',[(a['sample_id'],a['passed']) for a in audits],flush=True)
if __name__=='__main__':main()
