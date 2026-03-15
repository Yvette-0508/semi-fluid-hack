"""
Thinking Machines Tinker API Integration

Distributed fine-tuning via Tinker's training primitives.
GPU orchestration is fully managed — we just write the training loop.

Tinker's key advantage for energy-aware scheduling:
- save_state() / load_state() for checkpoint/resume
- Training runs locally (CPU), compute happens on Tinker's GPUs
- Can pause between steps when electricity is expensive

Requires:
    pip install tinker
    export TINKER_API_KEY="your-key"

Usage:
    # Start training
    python workload/tinker_train.py train --model Qwen3-8B --epochs 3

    # Resume from checkpoint
    python workload/tinker_train.py train --model Qwen3-8B --resume

    # Sample from trained model
    python workload/tinker_train.py sample --model Qwen3-8B

    # List available models
    python workload/tinker_train.py models
"""

import os
import sys
import json
import argparse
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Optional


# Status file for dashboard integration
DEFAULT_STATUS_FILE = "./tinker_training_status.json"


def update_status(status_file: str, **kwargs):
    """Write training status to JSON file for dashboard."""
    status = {}
    if os.path.exists(status_file):
        try:
            with open(status_file) as f:
                status = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    status.update(kwargs)
    status["last_updated"] = datetime.now().isoformat()
    status["backend"] = "tinker"

    Path(status_file).parent.mkdir(parents=True, exist_ok=True)
    with open(status_file, "w") as f:
        json.dump(status, f, indent=2)


def list_models():
    """List available models on Tinker."""
    try:
        from tinker import ServiceClient
        client = ServiceClient()
        caps = client.get_server_capabilities()
        print("Available models on Tinker:")
        for model in caps.models:
            print(f"  - {model}")
        return caps.models
    except ImportError:
        print("Tinker SDK not installed. Run: pip install tinker")
        # Show known models as fallback
        known = [
            "Llama-3.2-1B", "Llama-3.2-3B", "Llama-3.1-8B", "Llama-3.1-70B",
            "Llama-3.3-70B", "Qwen3-8B", "Qwen3-32B", "Qwen3-235B-A22B",
            "DeepSeek-V3.1",
        ]
        print("Known Tinker models (install SDK for live list):")
        for m in known:
            print(f"  - {m}")
        return known
    except Exception as e:
        print(f"Error listing models: {e}")
        return []


def generate_training_data(
    n_samples: int = 200,
    dataset_name: Optional[str] = None,
    dataset_split: str = "train",
    energy_filter: bool = True,
):
    """
    Load training data from HuggingFace datasets.

    Falls back to hardcoded energy-domain Q&A if datasets library
    is unavailable or the download fails.

    Args:
        n_samples: Number of training examples to return.
        dataset_name: HuggingFace dataset identifier.
            Defaults to "databricks/databricks-dolly-15k".
        dataset_split: Which split to load (default: "train").
        energy_filter: If True and using dolly, prefer energy/science rows.
    """
    examples = _load_from_huggingface(n_samples, dataset_name, dataset_split, energy_filter)
    if examples:
        return examples

    print("  Using hardcoded energy-domain Q&A as fallback")
    return _hardcoded_energy_qa(n_samples)


def _load_from_huggingface(
    n_samples: int,
    dataset_name: Optional[str],
    dataset_split: str,
    energy_filter: bool,
) -> list:
    """Attempt to load and format data from a HuggingFace dataset."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  HuggingFace datasets library not installed (pip install datasets)")
        return []

    if dataset_name is None:
        dataset_name = "databricks/databricks-dolly-15k"

    try:
        print(f"  Loading HuggingFace dataset: {dataset_name} ...")
        ds = load_dataset(dataset_name, split=dataset_split, trust_remote_code=True)
    except Exception as e:
        print(f"  Failed to load dataset {dataset_name}: {e}")
        return []

    # --- Detect column mapping ---
    cols = set(ds.column_names)
    q_col, a_col, ctx_col, cat_col = None, None, None, None

    # Dolly-style: instruction / response / context / category
    if "instruction" in cols and "response" in cols:
        q_col, a_col = "instruction", "response"
        ctx_col = "context" if "context" in cols else None
        cat_col = "category" if "category" in cols else None
    # SQuAD-style: question / answers / context
    elif "question" in cols and "answers" in cols:
        q_col, a_col = "question", "answers"
        ctx_col = "context" if "context" in cols else None
    # Generic: input / output  or  prompt / completion
    elif "input" in cols and "output" in cols:
        q_col, a_col = "input", "output"
    elif "prompt" in cols and "completion" in cols:
        q_col, a_col = "prompt", "completion"
    elif "text" in cols:
        # Single-text corpus (e.g. wikitext, pile)
        q_col, a_col = "text", None
    else:
        print(f"  Unsupported dataset schema: {cols}")
        return []

    # --- Optional energy-keyword filter ---
    energy_keywords = {
        "electricity", "energy", "power", "grid", "solar", "wind", "nuclear",
        "datacenter", "data center", "gpu", "lmp", "ercot", "caiso", "pjm",
        "megawatt", "kilowatt", "pue", "renewable", "battery", "transformer",
        "utility", "generation", "transmission", "carbon", "emissions",
    }

    def _is_energy_related(row) -> bool:
        text = " ".join(str(v) for v in row.values()).lower()
        return any(kw in text for kw in energy_keywords)

    # --- Build examples ---
    examples = []
    energy_examples = []

    for row in ds:
        question = str(row.get(q_col, ""))
        if not question.strip():
            continue

        # Extract answer
        if a_col is None:
            # Single-text corpus — split into prompt/completion
            text = question
            if len(text) < 40:
                continue
            mid = len(text) // 2
            question = text[:mid].strip()
            answer = text[mid:].strip()
        elif a_col == "answers":
            # SQuAD format: answers is {"text": [...], "answer_start": [...]}
            ans_field = row.get(a_col, {})
            if isinstance(ans_field, dict):
                texts = ans_field.get("text", [])
                answer = texts[0] if texts else ""
            elif isinstance(ans_field, list):
                answer = ans_field[0] if ans_field else ""
            else:
                answer = str(ans_field)
        else:
            answer = str(row.get(a_col, ""))

        if not answer.strip():
            continue

        # Optionally prepend context
        if ctx_col and row.get(ctx_col, ""):
            question = f"{row[ctx_col].strip()}\n\n{question}"

        item = {"question": question, "answer": answer}

        if energy_filter and _is_energy_related(row):
            energy_examples.append(item)
        examples.append(item)

        # Early exit once we have plenty
        if len(examples) >= n_samples * 3 and len(energy_examples) >= n_samples:
            break

    # Prefer energy-related rows when filtering is on
    if energy_filter and len(energy_examples) >= n_samples:
        print(f"  Loaded {len(energy_examples)} energy-related examples from {dataset_name}")
        return energy_examples[:n_samples]

    if energy_filter and energy_examples:
        # Pad with general examples to reach n_samples
        remaining = n_samples - len(energy_examples)
        combined = energy_examples + examples[:remaining]
        print(f"  Loaded {len(energy_examples)} energy + {min(remaining, len(examples))} general examples from {dataset_name}")
        return combined[:n_samples]

    if examples:
        print(f"  Loaded {min(len(examples), n_samples)} examples from {dataset_name}")
        return examples[:n_samples]

    return []


def _hardcoded_energy_qa(n_samples: int) -> list:
    """Fallback: 6 hardcoded energy-domain Q&A pairs cycled to n_samples."""
    qa_pairs = [
        ("What causes electricity price spikes in ERCOT?",
         "ERCOT price spikes are caused by high demand during summer heat waves, "
         "low wind generation, transmission congestion, or generator outages. "
         "Prices can spike from $30/MWh to over $5,000/MWh during scarcity events."),
        ("How much power does an AI datacenter consume?",
         "A large AI training datacenter consumes 10-100+ MW. A 2048x H100 cluster "
         "draws about 1.86 MW of GPU power, or ~2.4 MW total with cooling (PUE 1.3)."),
        ("What is PUE and why does it matter?",
         "Power Usage Effectiveness (PUE) is the ratio of total facility power to "
         "IT equipment power. A PUE of 1.3 means 30% goes to cooling, lighting, etc. "
         "Top hyperscalers achieve PUE of 1.1."),
        ("How can training jobs save on electricity?",
         "By scheduling GPU workloads during off-peak hours when electricity is cheapest. "
         "ERCOT prices vary 2-5x within a day. Running during valley hours (2-5 AM) "
         "instead of peak (4-7 PM) can save 15-20% on electricity costs."),
        ("What is LMP in electricity markets?",
         "Locational Marginal Price (LMP) is the cost of serving the next MW of demand "
         "at a specific location. It includes energy, congestion, and loss components. "
         "LMP varies by node, reflecting local grid conditions."),
        ("Compare ERCOT, CAISO, and PJM for datacenter operations.",
         "ERCOT (Texas) has low average prices ($25-35/MWh) but high volatility. "
         "CAISO (California) has higher average prices ($40-50/MWh) with solar duck curve. "
         "PJM (Virginia) is moderate ($35-40/MWh) with 70%+ of global internet traffic."),
    ]
    return [{"question": qa_pairs[i % len(qa_pairs)][0],
             "answer": qa_pairs[i % len(qa_pairs)][1]}
            for i in range(n_samples)]


def train(
    model_name: str = "Qwen3-8B",
    epochs: int = 3,
    learning_rate: float = 1e-4,
    batch_size: int = 4,
    checkpoint_dir: str = "./tinker_checkpoints",
    status_file: str = DEFAULT_STATUS_FILE,
    resume: bool = False,
    n_samples: int = 200,
    electricity_price: Optional[float] = None,
    price_threshold: float = 40.0,
    dataset_name: Optional[str] = None,
):
    """
    Run fine-tuning via Tinker API.

    The training loop runs locally on CPU. Forward/backward passes
    and gradient updates happen on Tinker's managed GPU cluster.
    """
    # Check electricity price before starting
    if electricity_price is not None and electricity_price > price_threshold:
        msg = (f"Electricity price ${electricity_price:.1f}/MWh exceeds "
               f"threshold ${price_threshold:.1f}/MWh — deferring training")
        print(msg)
        update_status(status_file, state="deferred", reason=msg)
        return {"state": "deferred", "reason": msg}

    try:
        from tinker import ServiceClient, types
    except ImportError:
        print("Tinker SDK not installed. Run: pip install tinker")
        print("\nFalling back to simulated Tinker training for demo...")
        return _simulate_training(model_name, epochs, status_file)

    # Signal handler for graceful shutdown
    shutdown = [False]

    def handle_signal(signum, frame):
        print(f"\nReceived signal {signum} — saving state and stopping...")
        shutdown[0] = True

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    print(f"=== Tinker Training ===")
    print(f"Model: {model_name}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")
    print()

    update_status(status_file,
                  state="initializing",
                  model=model_name,
                  started_at=datetime.now().isoformat())

    # Initialize Tinker client
    service_client = ServiceClient()

    # Create LoRA training client
    print(f"Creating LoRA training client for {model_name}...")
    training_client = service_client.create_lora_training_client(
        base_model=model_name,
    )

    # Resume from checkpoint if requested
    os.makedirs(checkpoint_dir, exist_ok=True)
    start_epoch = 0
    if resume:
        checkpoint_files = sorted(Path(checkpoint_dir).glob("tinker_state_*.json"))
        if checkpoint_files:
            latest = checkpoint_files[-1]
            print(f"Resuming from: {latest}")
            training_client.load_state(str(latest))
            # Parse epoch from filename
            try:
                start_epoch = int(latest.stem.split("_")[-1]) + 1
            except ValueError:
                start_epoch = 0
            update_status(status_file, state="resuming", resumed_from=str(latest))

    # Load training data from HuggingFace (or fallback)
    print("Preparing training data...")
    raw_data = generate_training_data(n_samples=n_samples, dataset_name=dataset_name)

    # Training loop
    update_status(status_file, state="training")
    total_steps = 0
    start_time = time.time()

    for epoch in range(start_epoch, epochs):
        if shutdown[0]:
            break

        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(raw_data), batch_size):
            if shutdown[0]:
                break

            batch = raw_data[i:i + batch_size]

            # Prepare Tinker Datum objects
            examples = []
            for item in batch:
                prompt = f"Question: {item['question']}\nAnswer:"
                completion = f" {item['answer']}"
                # Tinker handles tokenization — we provide text
                datum = types.Datum(
                    model_input=prompt + completion,
                    loss_fn_inputs={"target": completion},
                )
                examples.append(datum)

            # Forward + backward pass (runs on Tinker's GPUs)
            try:
                fwdbwd = training_client.forward_backward(examples, "cross_entropy")
                result = fwdbwd.result()
                batch_loss = result.loss if hasattr(result, 'loss') else 0.0
            except Exception as e:
                print(f"  forward_backward error: {e}")
                batch_loss = 0.0

            epoch_loss += batch_loss
            n_batches += 1
            total_steps += 1

            # Optimizer step
            try:
                optim = training_client.optim_step(
                    types.AdamParams(learning_rate=learning_rate)
                )
                optim.result()
            except Exception as e:
                print(f"  optim_step error: {e}")

            if total_steps % 10 == 0:
                avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
                print(f"  Step {total_steps}: loss={avg_loss:.4f}")
                update_status(status_file,
                              current_step=total_steps,
                              current_epoch=epoch + 1,
                              loss=round(avg_loss, 4))

        # Save checkpoint after each epoch
        ckpt_path = os.path.join(checkpoint_dir, f"tinker_state_{epoch}.json")
        try:
            training_client.save_state(ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")
            update_status(status_file, last_checkpoint=ckpt_path)
        except Exception as e:
            print(f"  Checkpoint save error: {e}")

        avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
        print(f"  Epoch {epoch + 1} complete: avg_loss={avg_loss:.4f}")

    elapsed = time.time() - start_time

    # Save final model
    final_state = "completed" if not shutdown[0] else "stopped"
    if not shutdown[0]:
        try:
            print("\nSaving trained LoRA weights...")
            sampling_client = training_client.save_weights_and_get_sampling_client(
                name=f"power-to-prefill-{model_name}-{int(time.time())}"
            )
            print("Model saved and ready for inference!")
            update_status(status_file, sampling_ready=True)
        except Exception as e:
            print(f"Model save error: {e}")

    update_status(status_file,
                  state=final_state,
                  elapsed_seconds=round(elapsed, 1),
                  final_step=total_steps)

    print(f"\nDone! State: {final_state}, Steps: {total_steps}, Time: {elapsed:.1f}s")
    return {"state": final_state, "steps": total_steps, "elapsed": elapsed}


def _simulate_training(model_name: str, epochs: int, status_file: str) -> dict:
    """Simulated Tinker training for demo when SDK is not installed."""
    print(f"\n=== Simulated Tinker Training ===")
    print(f"Model: {model_name} (simulated)")
    print(f"Epochs: {epochs}\n")

    update_status(status_file,
                  state="training",
                  model=model_name,
                  backend="tinker_simulated",
                  started_at=datetime.now().isoformat())

    total_steps = 0
    loss = 3.5

    for epoch in range(epochs):
        print(f"--- Epoch {epoch + 1}/{epochs} ---")
        for step in range(50):
            total_steps += 1
            loss *= 0.99  # simulate loss decrease
            if total_steps % 10 == 0:
                print(f"  Step {total_steps}: loss={loss:.4f}")
                update_status(status_file,
                              current_step=total_steps,
                              current_epoch=epoch + 1,
                              loss=round(loss, 4))
            time.sleep(0.05)  # simulate compute time

    update_status(status_file, state="completed", final_step=total_steps)
    print(f"\nSimulated training complete: {total_steps} steps")
    return {"state": "completed", "steps": total_steps}


def sample_from_model(model_name: str = "Qwen3-8B", prompt: str = ""):
    """Generate text from a trained model."""
    try:
        from tinker import ServiceClient
    except ImportError:
        print("Tinker SDK not installed. Run: pip install tinker")
        return

    if not prompt:
        prompt = "Question: How can AI datacenters reduce electricity costs?\nAnswer:"

    print(f"Sampling from {model_name}...")
    print(f"Prompt: {prompt}\n")

    client = ServiceClient()
    sampling_client = client.create_sampling_client(base_model=model_name)

    result = sampling_client.sample(prompt, max_tokens=200)
    print(f"Response: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Tinker distributed training")
    parser.add_argument("action", choices=["train", "sample", "models", "status"],
                        help="Action to perform")
    parser.add_argument("--model", default="Qwen3-8B",
                        help="Model name (default: Qwen3-8B)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--prompt", default="", help="Prompt for sampling")
    parser.add_argument("--status_file", default=DEFAULT_STATUS_FILE)
    parser.add_argument("--checkpoint_dir", default="./tinker_checkpoints")
    parser.add_argument("--electricity_price", type=float, default=None,
                        help="Current electricity price (for schedule-aware training)")
    parser.add_argument("--price_threshold", type=float, default=40.0,
                        help="Max electricity price to allow training")
    parser.add_argument("--dataset", default=None,
                        help="HuggingFace dataset identifier (default: databricks/databricks-dolly-15k)")
    parser.add_argument("--n_samples", type=int, default=200,
                        help="Number of training examples to load")
    args = parser.parse_args()

    if args.action == "train":
        train(
            model_name=args.model,
            epochs=args.epochs,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            checkpoint_dir=args.checkpoint_dir,
            status_file=args.status_file,
            resume=args.resume,
            n_samples=args.n_samples,
            electricity_price=args.electricity_price,
            price_threshold=args.price_threshold,
            dataset_name=args.dataset,
        )

    elif args.action == "sample":
        sample_from_model(args.model, args.prompt)

    elif args.action == "models":
        list_models()

    elif args.action == "status":
        if os.path.exists(args.status_file):
            with open(args.status_file) as f:
                status = json.load(f)
            print(json.dumps(status, indent=2))
        else:
            print("No training status found")


if __name__ == "__main__":
    main()
