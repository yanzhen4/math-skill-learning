"""Exercise LLaMA-Factory adapter gradients locally on a tiny CPU model."""

import pytest


def test_real_trainer_updates_only_adapter(tmp_path):
    """Mask prompt/padding and perform two optimizer steps without saving model files."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("llamafactory")
    from datasets import Dataset
    from llamafactory.hparams import FinetuningArguments, TrainingArguments
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        GPT2Config,
        GPT2LMHeadModel,
    )

    torch.set_num_threads(2)
    torch.manual_seed(230)
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
        local_files_only=True,
    )
    tokenizer.padding_side = "right"
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tokenizer),
            n_embd=8,
            n_layer=1,
            n_head=1,
            n_positions=32,
            pad_token_id=tokenizer.pad_token_id,
        )
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["c_attn"],
            task_type="CAUSAL_LM",
        ),
    )
    rows = [
        {"input_ids": [10, 11, 12, 13], "attention_mask": [1] * 4, "labels": [-100, -100, 12, 13]},
        {"input_ids": [10, 14, 15], "attention_mask": [1] * 3, "labels": [-100, 14, 15]},
    ]
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)
    batch = collator(rows)
    assert batch["labels"][1, -1].item() == -100
    assert batch["labels"][0, :2].tolist() == [-100, -100]
    trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    trainer = CustomSeq2SeqTrainer(
        finetuning_args=FinetuningArguments(finetuning_type="lora"),
        processor=None,
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path),
            use_cpu=True,
            max_steps=2,
            per_device_train_batch_size=2,
            learning_rate=0.01,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_list(rows),
        data_collator=collator,
        tokenizer=tokenizer,
    )
    result = trainer.train()
    assert result.global_step == 2
    assert torch.isfinite(torch.tensor(result.training_loss))
    params = dict(model.named_parameters())
    assert any(not torch.equal(p, params[n]) for n, p in trainable.items())
    assert all(torch.equal(p, params[n]) for n, p in frozen.items())
