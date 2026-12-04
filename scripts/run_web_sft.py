"""Foreground Colab SFT recovery; persist text artifacts to Drive before release."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path('/content/cs230-project')
    drive = Path('/content/drive/MyDrive/CS230-self-derived-skills-checkpoints')
    name = os.environ.get('CS230_SFT_RUN', 'sft-lf-sonnet480-lr1e-5-60steps-seed230')
    lr = os.environ.get('CS230_SFT_LR', '1e-5')
    eval_prompts = os.environ.get('CS230_EVAL_PROMPTS', 'data/testing/math/math500_sft_eval50_prompts.jsonl')
    checkpoint = drive / name
    if name == 'sft-lf-sonnet480-lr1e-5-60steps-seed230':
        assert (checkpoint / 'final_adapter/checkpoint-20/trainer_state.json').is_file(), 'Expected checkpoint20 missing'
    output = root / 'output/runs' / name
    output.mkdir(parents=True, exist_ok=True)
    destination = drive / 'web-colab-code' / 'text-results' / name
    destination.mkdir(parents=True, exist_ok=True)
    started = time.time()
    status = {'execution_mode': 'web_colab_foreground', 'resume_expected_step': 20 if name == 'sft-lf-sonnet480-lr1e-5-60steps-seed230' else None, 'status': 'running'}
    (destination / 'web_execution.json').write_text(json.dumps(status, indent=2)+'\n')
    try:
        subprocess.run(['bash', 'scripts/colab_install_sft.sh'], check=True)
        env = dict(os.environ, PYTHONPATH=str(root/'src'))
        subprocess.run([sys.executable,'experiments/train_sft.py',
            '--data','output/runs/sonnet-sft-frozen-v1/train.jsonl',
            '--output-dir',str(output),'--checkpoint-root',str(checkpoint),
            '--learning-rate',lr,'--max-steps','60','--eval-prompts',eval_prompts],
            check=True, env=env, timeout=7200)
        assert (checkpoint / 'final_adapter/sft_complete.json').exists()
        status['status'] = 'completed'
    except BaseException as error:
        status.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        # Copy only experimental text, never credentials or model artifacts.
        for source in output.iterdir():
            if source.is_file() and source.suffix in {'.json','.jsonl','.yaml'}:
                shutil.copy2(source, destination/source.name)
        status['elapsed_seconds'] = time.time()-started
        (destination/'web_execution.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__ == '__main__':
    main()
