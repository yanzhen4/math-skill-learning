# Run from the local terminal on Colab GPUs

The project has a separate `.colab-venv` with `google-colab-cli==0.8.0`.
The local training/test environment remains `.venv`.

## One-time login

From the repository root:

```bash
bash scripts/setup_colab.sh
.colab-venv/bin/colab sessions
```

Open the Google authorization URL, sign in to the Colab account, and paste the returned code
into the terminal. Credentials are managed by the official CLI and the macOS keychain.
A read-only session listing authenticates without reserving a GPU.

## Execute a job

```bash
./colab-run smoke
./colab-run baseline-inference
./colab-run baseline-grpo --max-steps 60
./colab-run skill-pipeline --max-steps 60
./colab-run skill-grpo --max-steps 60 --skills-run skills-seed230
./colab-run probe --max-steps 6
```

The smoke experiment runs 100 steps of a small CUDA regression model and checks the three
dataset sizes. It does not download or train Qwen. Real training and evaluation use the same
Python workflows as the notebooks. The skill GRPO command checks the pilot before allocating.

Options:

- `--gpu T4` (default); `L4`, `A100`, `H100` are also accepted when available to the account.
- `--run-name NAME`: a stable name for resume; the default includes a UTC timestamp.
- `--max-minutes N`: total wall-clock limit after allocation, including setup and data transfer.
  Defaults: 10 minutes for smoke; 480 minutes for other workflows.
- `--batch-size N`: default 4.
- `--no-push`: retain results locally without committing/pushing to GitHub.

## Storage and lifetime

Each invocation creates one fresh GPU session, uploads a snapshot of the current local code
and text data, and executes it. Local edits are included. GitHub credentials are never sent
to the runtime. Training/probe workflows mount Google Drive using the CLI; Google may request
Drive consent in your browser. They use the existing
`MyDrive/CS230-self-derived-skills-checkpoints/<RUN_NAME>/` folders.

On completion or an exception, non-model results are downloaded to `output/runs/<RUN_NAME>/`.
A `finally` block releases this invocation's VM, retries transient release errors, and verifies
that the backend no longer lists its endpoint. Only after release does the local process commit
and push results. Failed Git pushes leave the files locally. Other Colab sessions are untouched.

SIGINT (Ctrl-C), SIGTERM and the wall-clock limit trigger cleanup. No keep-session option is
exposed. An abrupt computer shutdown, SIGKILL or network outage can interrupt cleanup; in that
case the saved session can be stopped explicitly:

```bash
.colab-venv/bin/colab --config .colab/sessions.json sessions
.colab-venv/bin/colab --config .colab/sessions.json stop -s SESSION_NAME
```

`output/runs/<RUN_NAME>/local_execution.json` records the job status and
`released_verified`. A cleanup failure produces an error and an explicit stop command.
`.colab/` contains private session state and transient archives, and is excluded from Git.

The CLI workflow retrieves experiment data at the end of the job. In contrast, the notebook
workflow pushes data during execution. Runtime loss before retrieval can lose CLI data outputs;
model checkpoints already written to Drive remain available.

## Validation

CPU tests exercise verified release, retry behavior, isolation from unrelated sessions, result
archive validation, and shared orchestration. A successful live smoke run produces `smoke.json`
with the GPU name, training loss, and dataset counts, plus `local_execution.json` with the verified
release result.

Official client: https://github.com/googlecolab/google-colab-cli
