# AWS L4 environment

Target: `g6.2xlarge`, NVIDIA L4 24 GB, 8 vCPU, 32 GiB RAM, us-east-1.
Local private resource state is in `.colab/aws/instance.json`; SSH private keys stay in `~/.ssh/`.
Do not copy AWS credentials, Colab sessions, or W&B keys into source bundles.

## Provisioning and checks

Use the official AWS Deep Learning Base GPU Ubuntu 24.04 AMI, encrypted 100 GiB gp3 root disk,
IMDSv2, shutdown behavior `stop`, and SSH restricted to the owner's current public IP /32.
No public Jupyter endpoint or broad inbound rule is required.

1. Upload the allowlisted project bundle to `/opt/cs230/project`.
2. Install protection with `sudo bash scripts/aws/install_services.sh`.
3. Run `bash scripts/aws/setup_env.sh` (it holds the job lock during installation).
4. Set `HF_HOME=/opt/cs230/cache/huggingface`, activate `/opt/cs230/venv`, and run
   `python scripts/aws/smoke_check.py` under the job lock. This downloads the fixed base
   and tests BF16 forward/backward, finite LoRA gradients, and generation using a fresh
   synthetic adapter. It does not modify the trained checkpoint or run an evaluation.
5. Run the actual LLaMA-Factory `experiments/train_sft.py --prepare-only` over the frozen
   475-row file with the audited oracle eval prompts. Preserve the data and prompt hashes.
6. Save environment_check.json, pip-freeze.txt, and preflight reports locally.
7. Only after checks pass, disable the temporary 90-minute provisioning stop timer.
8. Stop the instance and verify EC2 state is `stopped`.

The existing training entry point still requires Drive for checkpoints. Keep that storage
contract until an explicitly chosen AWS checkpoint/sync path is implemented. Existing final
LoRA checkpoint remains on Drive. W&B authentication and checkpoint transfer are not part of
an environment-only smoke test.

## Automatic stop

- `cs230-job COMMAND ...`: exclusive job lock, default four-hour timeout, file flush, then
  OS shutdown on success or failure. EC2 shutdown behavior MUST be `stop`, not terminate.
- `cs230-idle-stop.timer`: checks every minute; stops after 15 minutes with no job lock
  and no GPU compute process. An open SSH session alone does not keep the instance running.
- Provisioning has a separate 90-minute stop deadline, preventing abandoned setup charges.
- EBS persists while stopped and continues to incur storage charges. Public IP may change
  on restart. No Elastic IP is allocated.

Status must be checked in `.colab/aws/instance.json`; scripts being present does not indicate
that an instance exists or that remote checks have passed.

## Verified environment (2026-11-30)

Python 3.12; PyTorch 2.10.0+cu128; LLaMA-Factory 0.9.5; Transformers 5.6.0;
PEFT 0.18.1; Accelerate 1.11.0; datasets 4.0.0; TRL 0.24.0; W&B 0.31.2; FLA 0.5.0.
BF16 ConditionalGeneration forward/backward, finite nonzero LoRA gradients, and generation passed.
All 475 frozen examples passed actual LF token/mask checks, with zero truncated examples.
The current Transformers backend reports a torch fallback (causal-conv1d fast path is absent),
consistent with the earlier training log; accelerated kernels have not been validated here.
Environment-only checks do not validate the existing trained adapter or constitute oracle evaluation.
Validation reports are saved under `.colab/aws/validation/`.

`python3 scripts/aws/ec2.py status|start|stop` controls the recorded instance.
On restart, check the newly assigned IP and update the SSH /32 rule if the owner IP changed.
If AWS requires login again, use `aws login --profile cs230 --region us-east-1`.

## Report-deadline keep-running window

Authorized on 2026-11-30: keep the existing worker running until Saturday 2026-12-05
00:30 America/Los_Angeles (08:30 UTC), after the Friday report deadline.
`keep_running_until.sh` installs a root-owned expiry and a one-time shutdown timer;
the idle timer is disabled and `cs230-job` preserves the worker on job exit during the window.
A detached `tmux` 3.4 session named `cs230` loads the project virtualenv and cache settings.
Attach using `tmux attach -t cs230`; detach using Ctrl-b then d.
The deadline timer is persistent: disable or reschedule it explicitly before any later
restart intended for work after the report deadline.
