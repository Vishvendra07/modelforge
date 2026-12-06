from collections import defaultdict
from pathlib import Path
import argparse
import os
import platform
import time

from .data import DATASET_REVISION, MODEL, MODEL_REVISION, SEED, messages, snapshot
from .evaluate import baseline, write_report


def train(args, data):
    import mlflow
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed,
    )

    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.mode == "qlora" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run the supported LoRA CPU configuration explicitly.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    options = {"torch_dtype": torch.float32, "attn_implementation": "sdpa"}
    if args.mode == "qlora":
        options = {
            "device_map": {"": 0},
            "torch_dtype": torch.bfloat16,
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            ),
        }
        torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REVISION, use_kernels=False, **options)
    model.config.use_cache = False
    if args.mode == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    def encode(row):
        conversation = messages(row["text"], data.labels)
        prefix = tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        output = tokenizer.encode(str(row["label"]), add_special_tokens=False) + [tokenizer.eos_token_id]
        tokens = prefix + output
        if len(tokens) > args.max_tokens:
            raise ValueError("A tokenized record exceeds the configured sequence length")
        return {"input_ids": tokens, "labels": [-100] * len(prefix) + output}

    def collate(items):
        width = max(len(item["input_ids"]) for item in items)
        result = defaultdict(list)
        for item in items:
            size = len(item["input_ids"])
            padding = width - size
            result["input_ids"].append(item["input_ids"] + [tokenizer.pad_token_id] * padding)
            result["labels"].append(item["labels"] + [-100] * padding)
            result["attention_mask"].append([1] * size + [0] * padding)
        return {key: torch.tensor(value) for key, value in result.items()}

    work = Path(args.artifacts).resolve()
    training = TrainingArguments(
        output_dir=str(work / "training"), seed=args.seed, data_seed=args.seed,
        num_train_epochs=args.epochs, max_steps=args.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.accumulate, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False}, learning_rate=2e-4,
        use_cpu=args.mode == "cpu", bf16=args.mode == "qlora", logging_steps=10,
        save_strategy="steps", save_steps=25, save_total_limit=2, report_to=[],
        label_names=["labels"], remove_unused_columns=False, disable_tqdm=True,
        optim="adamw_torch",
    )
    examples = [encode(row) for row in data.train]
    validation = [encode(row) for row in data.validation[:args.validation_loss_rows]]
    trainer = Trainer(model=model, args=training, train_dataset=examples, eval_dataset=validation, data_collator=collate)
    mlflow.set_tracking_uri((work / "mlruns").as_uri())
    mlflow.set_experiment("BANKING77 intent adaptation")
    hardware = torch.cuda.get_device_name(0) if args.mode == "qlora" else platform.processor()
    start = time.perf_counter()
    with mlflow.start_run() as run:
        mlflow.log_params({"model": MODEL, "model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION,
                           "seed": args.seed, "max_steps":args.max_steps, "train_rows":len(examples),
                           "mode":args.mode, "torch":torch.__version__, "device":hardware})
        trained = trainer.train(resume_from_checkpoint=True if args.resume else None)
        validation_metrics = trainer.evaluate()
        peak = torch.cuda.max_memory_allocated() if args.mode == "qlora" else None
        elapsed = time.perf_counter() - start
        mlflow.log_metrics({"train_loss":trained.training_loss, "eval_loss":validation_metrics["eval_loss"],
                            "runtime_seconds":elapsed})
        model.save_pretrained(work / "adapter", safe_serialization=True)
        tokenizer.save_pretrained(work / "adapter")
        report = {
            "mode": args.mode, "device": hardware, "torch": torch.__version__, "elapsed_seconds": elapsed,
            "train_examples":len(examples), "validation_loss_examples":len(validation), "dataset_hashes":data.hashes,
            "train_loss":trained.training_loss, "validation_loss":validation_metrics["eval_loss"],
            "global_steps":trained.global_step, "peak_cuda_allocator_bytes":peak,
            "physical_device_memory_bytes":torch.cuda.get_device_properties(0).total_memory
            if args.mode == "qlora" else None, "mlflow_run":run.info.run_id,
            "model":MODEL, "model_revision":MODEL_REVISION, "dataset_revision":DATASET_REVISION,
            "seed":args.seed, "max_tokens":args.max_tokens,
        }
        write_report(work / "training.json", report)
        mlflow.log_artifact(str(work / "training.json"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "train"))
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--mode", choices=("qlora", "cpu"), default="qlora")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--validation-loss-rows", type=int, default=96)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run with the same arguments")
    args = parser.parse_args()
    data = snapshot(args.seed, args.train_limit)
    if args.action == "baseline":
        report = {"dataset_revision": DATASET_REVISION, "seed": args.seed,
                  "dataset_hashes":data.hashes, "training_rows":len(data.train), **baseline(data, args.seed)}
        write_report(Path(args.artifacts) / "baseline.json", report)
    else:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        train(args, data)


if __name__ == "__main__":
    main()
