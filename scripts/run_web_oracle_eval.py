"""Run the audited oracle-skill base/SFT comparison in foreground web Colab."""
import os
from pathlib import Path
import subprocess
import sys
import time
import json

root = Path('/content/cs230-project')
drive = Path('/content/drive/MyDrive/CS230-self-derived-skills-checkpoints')
t4 = os.environ.get('CS230_EVAL_T4') == '1'
output = drive / 'web-colab-code/text-results' / ('oracle-eval50-base-vs-sft1-v2-t4' if t4 else 'oracle-eval50-base-vs-sft1-v2')
output.mkdir(parents=True, exist_ok=True)
checkpoint = drive/'sft-lf-sonnet480-lr1e-5-60steps-seed230/final_adapter'
assert (checkpoint/'sft_complete.json').is_file()
assert json.loads((checkpoint/'trainer_state.json').read_text())['global_step'] == 60
started = time.time()
status = {'status':'running', 'execution_mode':'web_colab_foreground', 'stage':'install'}
def persist():
    (output/'web_execution.json').write_text(json.dumps(status,indent=2)+'\n')
persist()
try:
    subprocess.run(['bash','scripts/colab_install_sft.sh'],check=True)
    env = dict(os.environ, PYTHONPATH=str(root/'src'))
    for name, extra in [('base',[]),('sft_lr1e-5_step60',['--adapter',str(checkpoint)])]:
        status['stage']=name; persist()
        subprocess.run([sys.executable,'experiments/evaluate_oracle_skills.py',
            '--skills-run','output/runs/opus-eval50-oracle-skills-v1',
            '--output-dir',str(output/name),*extra,*(['--t4-fp16'] if t4 else [])],check=True,env=env,timeout=7200)
    status.update(status='completed',stage='completed')
finally:
    if status['status'] != 'completed': status['status']='failed'
    status['elapsed_seconds']=time.time()-started
    persist()
