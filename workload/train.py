"""
Real Training Workload with Checkpointing

Fine-tunes a small language model (distilgpt2) using LoRA.
Designed to be paused/resumed by the energy-aware scheduler.

Features:
- Checkpoint saving every N steps
- Graceful shutdown on SIGTERM (saves checkpoint before exit)
- Resume from latest checkpoint
- Progress reporting to status file
- Runs on a single GPU or CPU

Usage:
    # Start fresh
    python workload/train.py --checkpoint_dir ./checkpoints

    # Resume from checkpoint
    python workload/train.py --checkpoint_dir ./checkpoints --resume

    # Quick demo (fewer steps)
    python workload/train.py --demo
"""

import os
import sys
import json
import signal
import argparse
import time
from pathlib import Path
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description="Energy-aware training workload")
    parser.add_argument("--model_name", default="distilgpt2",
                        help="Base model (default: distilgpt2, 82M params)")
    parser.add_argument("--dataset", default="wikitext",
                        help="Dataset name (default: wikitext)")
    parser.add_argument("--dataset_config", default="wikitext-2-raw-v1",
                        help="Dataset config")
    parser.add_argument("--checkpoint_dir", default="./checkpoints",
                        help="Directory for checkpoints")
    parser.add_argument("--output_dir", default="./training_output",
                        help="Final output directory")
    parser.add_argument("--status_file", default="./training_status.json",
                        help="Status file for progress reporting")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Max training steps (-1 = full epochs)")
    parser.add_argument("--save_steps", type=int, default=50,
                        help="Save checkpoint every N steps")
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha")
    parser.add_argument("--block_size", type=int, default=128,
                        help="Token sequence length")
    parser.add_argument("--demo", action="store_true",
                        help="Quick demo mode (100 steps)")
    args = parser.parse_args()

    if args.demo:
        args.max_steps = 100
        args.save_steps = 25
        print("=== DEMO MODE: 100 steps, checkpoint every 25 ===\n")

    # Import heavy deps after arg parsing for fast --help
    try:
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForCausalLM,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from peft import LoraConfig, get_peft_model, TaskType
        from datasets import load_dataset
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("\nInstall with:")
        print("  pip install torch transformers peft datasets accelerate")
        sys.exit(1)

    # ============================================================
    # Status reporting
    # ============================================================

    status = {
        "state": "initializing",
        "model": args.model_name,
        "started_at": datetime.now().isoformat(),
        "current_step": 0,
        "total_steps": 0,
        "current_epoch": 0,
        "loss": None,
        "checkpoint_dir": args.checkpoint_dir,
        "last_checkpoint": None,
        "last_updated": datetime.now().isoformat(),
    }

    def update_status(**kwargs):
        status.update(kwargs)
        status["last_updated"] = datetime.now().isoformat()
        try:
            Path(args.status_file).parent.mkdir(parents=True, exist_ok=True)
            with open(args.status_file, "w") as f:
                json.dump(status, f, indent=2)
        except Exception:
            pass

    # ============================================================
    # Graceful shutdown handler
    # ============================================================

    shutdown_requested = False
    trainer_ref = [None]  # mutable container for signal handler

    def handle_signal(signum, frame):
        nonlocal shutdown_requested
        sig_name = signal.Signals(signum).name
        print(f"\n{'='*50}")
        print(f"Received {sig_name} — saving checkpoint and exiting...")
        print(f"{'='*50}")
        shutdown_requested = True
        update_status(state="shutting_down")

        # If trainer exists, it will save on next step check
        # For immediate save, we can call save directly
        if trainer_ref[0] is not None:
            try:
                ckpt_path = os.path.join(args.checkpoint_dir, "checkpoint-signal")
                trainer_ref[0].save_model(ckpt_path)
                trainer_ref[0].save_state()
                print(f"Checkpoint saved to {ckpt_path}")
                update_status(state="stopped", last_checkpoint=ckpt_path)
            except Exception as e:
                print(f"Error saving checkpoint: {e}")
                update_status(state="stopped_error")

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    # ============================================================
    # Load model & tokenizer
    # ============================================================

    print(f"Loading model: {args.model_name}")
    update_status(state="loading_model")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    # Apply LoRA
    print(f"Applying LoRA (r={args.lora_r}, alpha={args.lora_alpha})")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["c_attn", "c_proj"],  # GPT-2 attention layers
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    # ============================================================
    # Load dataset
    # ============================================================

    print(f"Loading dataset: {args.dataset}/{args.dataset_config}")
    update_status(state="loading_dataset")

    dataset = load_dataset(args.dataset, args.dataset_config)
    train_data = dataset["train"]

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.block_size,
            padding="max_length",
        )

    tokenized = train_data.map(
        tokenize_fn,
        batched=True,
        remove_columns=train_data.column_names,
        desc="Tokenizing",
    )
    # Filter empty sequences
    tokenized = tokenized.filter(lambda x: sum(x["attention_mask"]) > 10)

    print(f"Training samples: {len(tokenized)}")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    # ============================================================
    # Training arguments
    # ============================================================

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=50,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=3,
        max_steps=args.max_steps,
        report_to="none",
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        # Checkpoint resumption
        save_safetensors=True,
        load_best_model_at_end=False,
    )

    # ============================================================
    # Custom callback for status updates
    # ============================================================

    from transformers import TrainerCallback

    class StatusCallback(TrainerCallback):
        def on_log(self, cb_args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                update_status(
                    state="training",
                    current_step=state.global_step,
                    total_steps=state.max_steps if state.max_steps > 0 else "unknown",
                    current_epoch=round(state.epoch, 2) if state.epoch else 0,
                    loss=round(logs["loss"], 4),
                )
                print(f"  Step {state.global_step}: loss={logs['loss']:.4f}")

        def on_save(self, cb_args, state, control, **kwargs):
            ckpt = os.path.join(args.checkpoint_dir, f"checkpoint-{state.global_step}")
            update_status(last_checkpoint=ckpt)
            print(f"  Checkpoint saved: {ckpt}")

        def on_step_end(self, cb_args, state, control, **kwargs):
            if shutdown_requested:
                control.should_training_stop = True
                control.should_save = True

    # ============================================================
    # Train
    # ============================================================

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
        callbacks=[StatusCallback()],
    )
    trainer_ref[0] = trainer

    # Find latest checkpoint for resumption
    resume_from = None
    if args.resume:
        checkpoints = sorted(
            Path(args.checkpoint_dir).glob("checkpoint-*"),
            key=lambda p: p.stat().st_mtime,
        )
        if checkpoints:
            resume_from = str(checkpoints[-1])
            print(f"\nResuming from: {resume_from}")
            update_status(state="resuming", last_checkpoint=resume_from)
        else:
            print("No checkpoint found, starting fresh")

    print(f"\n{'='*50}")
    print(f"Starting training")
    print(f"  Model: {args.model_name} + LoRA")
    print(f"  Steps: {args.max_steps if args.max_steps > 0 else f'{args.epochs} epochs'}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Checkpoint every: {args.save_steps} steps")
    print(f"  Resume: {resume_from or 'No'}")
    print(f"{'='*50}\n")

    update_status(state="training")
    start_time = time.time()

    try:
        trainer.train(resume_from_checkpoint=resume_from)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        update_status(state="interrupted")

    elapsed = time.time() - start_time

    # Save final model
    if not shutdown_requested:
        print(f"\nSaving final model to {args.output_dir}")
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

    update_status(
        state="completed" if not shutdown_requested else "stopped",
        elapsed_seconds=round(elapsed, 1),
        final_step=trainer.state.global_step,
    )

    print(f"\nDone! Elapsed: {elapsed:.1f}s")
    print(f"Final step: {trainer.state.global_step}")
    print(f"Status: {status['state']}")


if __name__ == "__main__":
    main()
