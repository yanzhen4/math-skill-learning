"""Foreground Colab selection ablation; model inputs contain no reference answers."""
import json, os, subprocess, sys, time
from pathlib import Path
root=Path('/content/cs230-project')
output=Path('/content/drive/MyDrive/CS230-self-derived-skills-checkpoints/web-colab-code/text-results/skill-design-selection-v1')
output.mkdir(parents=True,exist_ok=True)
state={'status':'installing','started_at':time.time()}
def save():
    tmp=output/'web_execution.tmp'
    tmp.write_text(json.dumps(state,indent=2))
    tmp.replace(output/'web_execution.json')
save()
try:
    subprocess.run(['bash','scripts/colab_install_sft.sh'],check=True)
    env=dict(os.environ,PYTHONPATH=str(root/'src'))
    for arm in ['original_four','check_conditions_four','provided_relevant_one']:
        state.update(status='evaluating',condition=arm);save()
        subprocess.run([sys.executable,'experiments/evaluate_skill_selection.py','--skills-run','output/runs/opus-eval50-oracle-skills-v1','--output-dir',str(output/arm),'--condition',arm],env=env,check=True,timeout=7200)
    state.update(status='selection_completed',next_stage='skill_rewriting_review_pending')
except Exception as e:
    state.update(status='failed',error=type(e).__name__+': '+str(e));raise
finally:
    state['elapsed_seconds']=time.time()-state['started_at'];save()
