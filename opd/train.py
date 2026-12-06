"""Run one 482-question arm of on-policy distillation."""

import argparse
import gc
import json
import time

import torch
import transformers
import trl
from datasets import Dataset
from peft import LoraConfig
from torch.utils.checkpoint import checkpoint
from torch.utils.data import SequentialSampler
from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import import_utils

from common.io import jsonl, save, sha, write
from common.paths import STUDENT
from opd.settings import ARMS, OUT, ROLLOUT_TOKENS, SEED, TEACHER
from opd.verify import verify

# Some of TRL 0.24's optional-dependency flags are (available, version) tuples; reduce them to the
# boolean before importing the GKD trainer.
for name, value in vars(import_utils).copy().items():
    if name.endswith("_available") and isinstance(value, tuple):
        setattr(import_utils, name, value[0])
from trl import GKDConfig, GKDTrainer  # noqa: E402 (must follow the flag fix above)


def load_model(spec):
    """Load a (name, revision) model from the local cache in BF16."""
    name, revision = spec
    return AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, local_files_only=True
    )


def load_tokenizer(spec=STUDENT):
    """Load a (name, revision) tokenizer from the local cache."""
    return AutoTokenizer.from_pretrained(spec[0], revision=spec[1], local_files_only=True)


def render(tokenizer, messages):
    """Return the prompt token IDs of a chat, with thinking disabled."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def align(sequence, prompt):
    """Return the attention mask and labels for a sampled sequence, masking its prompt."""
    boundary = prompt.shape[1]
    assert sequence.shape[0] == 1 and sequence.shape[1] > boundary
    assert torch.equal(sequence[:, :boundary], prompt)
    labels = sequence.clone()
    labels[:, :boundary] = -100
    return torch.ones_like(sequence), labels


def reverse_kl(student, teacher):
    """Return the summed reverse KL(student || teacher) over positions and the vocabulary."""
    student = student.float().log_softmax(dim=-1)
    teacher = teacher.float().log_softmax(dim=-1)
    return (student.exp() * (student - teacher)).sum()


def validate_loss():
    """Check that the chunked reverse KL matches TRL's dense loss and its gradient."""
    s = torch.randn(1, 7, 11, generator=torch.Generator().manual_seed(230), requires_grad=True)
    t = torch.randn_like(s)
    dense = GKDTrainer.generalized_jsd_loss(s, t, torch.ones(1, 7), beta=1)
    chunked = sum(reverse_kl(p, q) for p, q in zip(s.split(3, 1), t.split(3, 1), strict=True)) / 7
    torch.testing.assert_close(chunked, dense)
    torch.testing.assert_close(torch.autograd.grad(chunked, s)[0], torch.autograd.grad(dense, s)[0])
    mask, labels = align(torch.tensor([[3, 4, 0, 8]]), torch.tensor([[3, 4]]))
    assert mask.tolist() == [[1, 1, 1, 1]] and labels.tolist() == [[-100, -100, 0, 8]]


def status(message):
    """Append a timestamped line to output/opd/status.md and print it."""
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC — {message}"
    with (OUT / "status.md").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


class Progress(TrainerCallback):
    """Log every update's prompts, losses and memory, and check the prompt order on resume."""

    def __init__(self, directory, model, arm, limit, ids):
        """Remember the run and one LoRA B parameter, to detect when the adapter first changes."""
        self.directory, self.arm, self.limit, self.ids = directory, arm, limit, ids
        self.parameter = next(
            p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad
        )
        self.initial = self.parameter.detach().clone()
        self.started = time.monotonic()
        self.pending = []
        self.updated = False

    def on_train_begin(self, args, state, control, **kwargs):
        """Check a resumed run's earlier updates and drop any logged after its checkpoint."""
        assert state.max_steps == 121, state.max_steps
        self.offset = min(state.global_step * 4, len(self.ids))
        self.committed = self.offset
        if self.offset:
            previous = [
                json.loads(line)
                for line in (self.directory / "updates.jsonl").read_text().splitlines()
            ]
            committed = [r for r in previous if r["step"] <= state.global_step]
            assert [i for r in committed for i in r["ids"]] == self.ids[: self.offset]
            (self.directory / "updates.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in committed)
            )
            self.updated = any(r["adapter_parameter_changed"] for r in committed)

    def on_step_end(self, args, state, control, **kwargs):
        """Record the update that just finished and check it used the next prompts in order."""
        expected = min(4, len(self.ids) - self.committed)
        ids = [r["problem_id"] for r in self.pending]
        assert len(ids) == expected and ids == self.ids[self.committed : self.committed + expected]
        assert not kwargs["optimizer"].step_was_skipped
        self.committed += expected
        self.updated |= not torch.equal(self.parameter.detach(), self.initial)
        record = dict(
            step=state.global_step,
            prompts=self.committed,
            ids=ids,
            microbatches=expected,
            adapter_parameter_changed=self.updated,
            elapsed_seconds=time.monotonic() - self.started,
            allocated_peak_bytes=torch.cuda.max_memory_allocated(),
            reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            samples=self.pending,
        )
        with (self.directory / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        self.pending = []
        summary = {k: v for k, v in record.items() if k not in ("ids", "samples")}
        save(self.directory / "progress.json", summary)
        if state.global_step == 1 or state.global_step % 10 == 0 or self.committed == 482:
            status(
                f"{self.arm} at {self.limit} tokens — {self.committed}/482 prompts, "
                f"{state.global_step}/121 updates, adapter changed={self.updated}, "
                f"CUDA allocated peak {record['allocated_peak_bytes'] / 2**30:.2f} GiB, "
                f"{record['elapsed_seconds']:.1f}s in this attempt. "
                f"See {self.directory.name}/updates.jsonl."
            )
        if self.committed == 482:
            assert expected == 2 and self.updated


class PromptGKDTrainer(GKDTrainer):
    """GKD trainer that keeps prompt order and computes reverse KL in memory-saving chunks."""

    def _get_train_sampler(self, train_dataset=None):
        """Visit prompts in file order."""
        return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

    @staticmethod
    def generate_on_policy_outputs(model, inputs, generation_config, pad_token_id=None):
        """Sample the student's completion and build its mask and labels."""
        mode = model.training
        model.eval()
        started = time.monotonic()
        try:
            with torch.no_grad():
                sequence = model.generate(
                    input_ids=inputs["prompts"],
                    attention_mask=inputs["attention_mask"],
                    generation_config=generation_config,
                )
        finally:
            model.train(mode)
        mask, labels = align(sequence, inputs["prompts"])
        inputs["generation_seconds"] = time.monotonic() - started
        return sequence, mask, labels

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Average the reverse KL over the generated tokens, in FP32 chunks of 64 positions."""
        started = time.monotonic()
        boundary = inputs["prompts"].shape[1]
        count = inputs["input_ids"].shape[1] - boundary
        assert count > 0 and (inputs["labels"][:, :boundary] == -100).all()
        assert torch.equal(inputs["labels"][:, boundary:], inputs["input_ids"][:, boundary:])
        positions = torch.arange(
            boundary - 1, boundary - 1 + count, device=inputs["input_ids"].device
        )
        kwargs = dict(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            logits_to_keep=positions,
            use_cache=False,
        )
        with torch.no_grad():
            teacher = self.accelerator.unwrap_model(self.teacher_model)(**kwargs).logits
        student = model(**kwargs).logits
        assert student.shape == teacher.shape and student.shape[1] == count
        loss = (
            sum(
                checkpoint(reverse_kl, s, t, use_reentrant=False)
                for s, t in zip(student.split(64, 1), teacher.split(64, 1), strict=True)
            )
            / count
        )
        value = loss.item()
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite loss for {inputs['problem_id']}: {value}")
        self.progress.pending.append(
            dict(
                problem_id=inputs["problem_id"],
                loss=value,
                prompt_tokens=boundary,
                completion_tokens=count,
                generation_seconds=inputs["generation_seconds"],
                scoring_forward_seconds=time.monotonic() - started,
            )
        )
        return loss


def tokenize_rows(rows, tokenizer, teacher_tokenizer):
    """Tokenize each prompt, checking the student and teacher tokenizers agree."""
    assert tokenizer.eos_token_id == teacher_tokenizer.eos_token_id
    examples = []
    for row in rows:
        ids = render(tokenizer, row["messages"])
        assert ids == render(teacher_tokenizer, row["messages"]), row["problem_id"]
        examples.append(dict(problem_id=row["problem_id"], tokens=ids))
    return examples


class StopAfterCheckpoint(TrainerCallback):
    """Pause a full-length run at a saved checkpoint without shortening the scheduler."""

    def on_save(self, args, state, control, **kwargs):
        """Stop the trainer after checkpoint 40 has been written."""
        if state.global_step == 40:
            control.should_training_stop = True
        return control


def train(arm, limit, stop_after_step_40=False):
    """Train one arm, optionally stopping after the step-40 checkpoint."""
    rows = verify()[0][arm]
    started = time.monotonic()
    set_seed(SEED)
    validate_loss()
    directory = OUT / f"{arm}-{limit}"
    directory.mkdir(parents=True, exist_ok=True)
    completion = directory / "training.json"
    if completion.exists():
        record = json.loads(completion.read_text())
        assert record["steps"] == 121 and record["prompts"] == 482
        for step in (20, 40, 60, 80, 100, 120):
            assert (directory / f"checkpoint-{step}" / "adapter_model.safetensors").is_file()
        assert (directory / "final_adapter" / "adapter_model.safetensors").is_file()
        status(f"{arm}/{limit} already complete.")
        return
    step_40 = directory / "checkpoint-40"
    if stop_after_step_40 and (step_40 / "trainer_state.json").is_file():
        assert json.loads((step_40 / "trainer_state.json").read_text())["global_step"] == 40
        assert (step_40 / "adapter_model.safetensors").is_file()
        assert (step_40 / "optimizer.pt").is_file()
        status(f"{arm}/{limit} checkpoint 40 already exists.")
        return
    prompts_file = directory / "training_prompts.jsonl"
    if prompts_file.exists():
        assert prompts_file.read_text() == jsonl(rows)
    else:
        write(prompts_file, jsonl(rows))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("OPD training requires a CUDA GPU with BF16 support.")
    tokenizer = load_tokenizer()
    examples = tokenize_rows(rows, tokenizer, load_tokenizer(TEACHER))
    lengths = [len(r["tokens"]) for r in examples]

    def collate(batch):
        """Turn one prompt into the tensors GKD expects, with every label masked."""
        (example,) = batch
        tokens = torch.tensor([example["tokens"]], dtype=torch.long)
        mask = torch.ones_like(tokens)
        return dict(
            problem_id=example["problem_id"],
            prompts=tokens,
            input_ids=tokens,
            attention_mask=mask,
            labels=torch.full_like(tokens, -100),
        )

    student, teacher = load_model(STUDENT), load_model(TEACHER).requires_grad_(False).eval()
    for model in (student, teacher):
        assert max(lengths) + limit <= model.config.text_config.max_position_embeddings
    student.config.use_cache = False
    teacher.config.use_cache = False
    # LoRA on every attention, feed-forward and linear-attention projection of the language model.
    target = (
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
        r"|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    )
    lora = LoraConfig(r=32, lora_alpha=64, task_type="CAUSAL_LM", target_modules=target)
    config = GKDConfig(
        output_dir=str(directory),
        seed=SEED,
        data_seed=SEED,
        bf16=True,
        tf32=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        num_train_epochs=1,
        gradient_accumulation_steps=4,
        per_device_train_batch_size=1,
        learning_rate=1e-5,
        lmbda=1.0,
        beta=1.0,
        seq_kd=False,
        max_new_tokens=limit,
        save_strategy="steps",
        save_steps=20,
        report_to=[],
        disable_tqdm=True,
        logging_steps=1,
        logging_nan_inf_filter=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
    )
    trainer = PromptGKDTrainer(
        model=student,
        teacher_model=teacher,
        args=config,
        data_collator=collate,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.generation_config.use_cache = True
    trainer.progress = Progress(
        directory, trainer.model, arm, limit, [r["problem_id"] for r in rows]
    )
    trainer.add_callback(trainer.progress)
    if stop_after_step_40:
        trainer.add_callback(StopAfterCheckpoint())
    settings = dict(
        student=STUDENT,
        teacher=TEACHER,
        transformers=transformers.__version__,
        trl=trl.__version__,
        torch=torch.__version__,
        lmbda=1,
        seq_kd=False,
        beta=1,
        generation_temperature=0.9,
        max_new_tokens=limit,
        prompt_tokens_min=min(lengths),
        prompt_tokens_max=max(lengths),
        seed=SEED,
        microbatch=1,
        accumulation=4,
        dtype="bfloat16",
        gradient_checkpointing=True,
        lr=1e-5,
        lora_r=32,
        lora_alpha=64,
        target_modules=target,
        loss="FP32 exact full-vocabulary reverse KL in 64-position chunks",
        save_steps=20,
        validation="dense TRL parity and tokenizer/template parity for every prompt",
    )
    if arm == "four_skills":
        settings["prompt_sha256"] = sha(prompts_file)
    settings_path = directory / "settings.json"
    if settings_path.exists():
        assert json.dumps(json.loads(settings_path.read_text()), sort_keys=True) == json.dumps(
            settings, sort_keys=True
        )
    else:
        save(settings_path, settings)
    resume = get_last_checkpoint(str(directory))
    torch.cuda.reset_peak_memory_stats()
    status(
        f"{arm} started at {limit} tokens with TRL {trl.__version__}. Resume checkpoint: {resume}."
    )
    trainer.train(resume_from_checkpoint=resume)
    if stop_after_step_40:
        checkpoint = directory / "checkpoint-40"
        assert trainer.state.global_step == 40 and trainer.progress.committed == 160
        assert (checkpoint / "adapter_model.safetensors").is_file()
        assert (checkpoint / "optimizer.pt").is_file()
        status(f"{arm} paused after step 40 for the four evaluations.")
        return
    assert (
        trainer.progress.committed == 482
        and trainer.state.global_step == 121
        and trainer.progress.updated
    )
    for step in (20, 40, 60, 80, 100, 120):
        checkpoint_dir = directory / f"checkpoint-{step}"
        assert (checkpoint_dir / "adapter_model.safetensors").is_file()
        assert (
            json.loads((checkpoint_dir / "trainer_state.json").read_text())["global_step"] == step
        )
    adapter = directory / "final_adapter"
    trainer.model.save_pretrained(adapter, safe_serialization=True)
    from safetensors import safe_open

    with safe_open(adapter / "adapter_model.safetensors", framework="pt") as tensors:
        assert any(
            "lora_B" in key and torch.count_nonzero(tensors.get_tensor(key))
            for key in tensors.keys()
        )
    assert (adapter / "adapter_config.json").is_file()
    stats = dict(
        status="complete",
        adapter=str(adapter),
        prompts=482,
        steps=121,
        last_accumulation=2,
        max_new_tokens=limit,
        elapsed_seconds=time.monotonic() - started,
        allocated_peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_peak_bytes=torch.cuda.max_memory_reserved(),
    )
    save(completion, stats)
    status(
        f"{arm} training complete. Verified 482 prompts, 121 updates, final group of 2, "
        f"and adapter at {adapter}."
    )
    del trainer, student, teacher
    gc.collect()


def main():
    """Train one arm, or with --preflight run the offline data, tokenizer and loss checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--stop-after-step-40", action="store_true")
    parser.add_argument(
        "--preflight", action="store_true", help="Check data, loss, tokenizers on CPU."
    )
    args = parser.parse_args()
    if args.preflight:
        validate_loss()
        arms = verify()[0]
        tokenizer, teacher_tokenizer = load_tokenizer(), load_tokenizer(TEACHER)
        for arm, rows in arms.items():
            examples = tokenize_rows(rows, tokenizer, teacher_tokenizer)
            lengths = [len(example["tokens"]) for example in examples]
            print(
                f"{arm}: {len(examples)} tokenizer-matched prompts "
                f"({min(lengths)}–{max(lengths)} tokens)."
            )
        print("Chunked reverse-KL loss and gradient agree with dense TRL.")
        return
    if args.arm is None:
        parser.error("--arm is required for training")
    train(args.arm, ROLLOUT_TOKENS, args.stop_after_step_40)


if __name__ == "__main__":
    main()
