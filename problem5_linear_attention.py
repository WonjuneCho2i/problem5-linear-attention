"""Problem 5: Comparing softmax and linear attention.

Self-contained PyTorch script for Google Colab and a local Python environment.
It does not use built-in attention or Transformer modules.

Run the numerical check locally:

    python problem5_linear_attention.py --check-only

Run training, evaluation, and attention timing (uses CUDA when available):

    python problem5_linear_attention.py

Draw the report figures from a saved results file:

    python problem5_linear_attention.py --plot results/problem5_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# Recorded experiment settings. Each run seed rebuilds both models and replays the
# same training minibatches. Validation and test sequences stay on separate streams.
RUN_SEEDS = (2026, 2027, 2028)
VAL_SEED = 3001
CHECK_SEED = 2026

NUM_KEYS = 32
NUM_VALUES = 4
IN_DIM = NUM_KEYS + NUM_VALUES + 2  # key one-hot, value one-hot, record/query one-hot
N_TRAIN = 8
EVAL_LENGTHS = (8, 16, 32)
D_MODEL = 32
D_FF = 64
BATCH_SIZE = 128
UPDATES = 1200
EVAL_EVERY = 100
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 0.01
VAL_SIZE = 2048
TEST_SIZE = 8192
EVAL_BATCH_SIZE = 512
DENOMINATOR_EPS = 1e-6

TIME_LENGTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
TIME_BATCH_SIZE = 8
TIME_WIDTH = 32
TIME_WARMUP = 10
TIME_REPEATS = 30


def phi(x: torch.Tensor) -> torch.Tensor:
    """Elementwise feature map phi(x) = ELU(x) + 1 with ELU parameter 1."""
    return F.elu(x, alpha=1.0) + 1.0


def softmax_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Full non-causal softmax attention. Scores have shape (batch, N, N)."""
    scale = math.sqrt(query.shape[-1])
    scores = torch.matmul(query, key.transpose(-2, -1)) / scale
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, value)


def linear_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    eps: float = DENOMINATOR_EPS,
) -> torch.Tensor:
    """Linear attention without forming an N by N matrix.

    Numerator: phi(Q) (phi(K)^T V). Denominator: phi(Q) sum_j phi(k_j) + eps.
    Division is row-wise. Sequences in the batch do not interact.
    """
    phi_query = phi(query)
    phi_key = phi(key)
    key_value = torch.einsum("bnd,bnv->bdv", phi_key, value)
    numerator = torch.einsum("bnd,bdv->bnv", phi_query, key_value)
    key_sum = phi_key.sum(dim=1)
    denominator = torch.einsum("bnd,bd->bn", phi_query, key_sum).unsqueeze(-1) + eps
    return numerator / denominator


def linear_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    eps: float = DENOMINATOR_EPS,
) -> torch.Tensor:
    """Dense check: G = phi(Q) phi(K)^T and O = G V / (rowsum(G) + eps)."""
    gram = torch.matmul(phi(query), phi(key).transpose(-2, -1))
    numerator = torch.matmul(gram, value)
    denominator = gram.sum(dim=-1, keepdim=True) + eps
    return numerator / denominator


class AttentionBlock(nn.Module):
    """One pre-norm Transformer block with a single attention head."""

    def __init__(self, attention_fn, d_model: int = D_MODEL, d_ff: int = D_FF):
        super().__init__()
        self.attention_fn = attention_fn
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(hidden)
        attended = self.attention_fn(
            self.query_proj(normalized),
            self.key_proj(normalized),
            self.value_proj(normalized),
        )
        hidden = hidden + self.out_proj(attended)
        normalized = self.norm2(hidden)
        hidden = hidden + self.ff2(F.relu(self.ff1(normalized)))
        return hidden


class RetrievalTransformer(nn.Module):
    """Input projection, one attention block, and a 4-way classifier on the query.

    There is no positional embedding. The target depends on which record key matches
    the query, and the query is already marked by its type bit, so record order is irrelevant.
    """

    def __init__(self, attention_fn, d_model: int = D_MODEL, d_ff: int = D_FF):
        super().__init__()
        self.input_proj = nn.Linear(IN_DIM, d_model)
        self.block = AttentionBlock(attention_fn, d_model=d_model, d_ff=d_ff)
        self.classifier = nn.Linear(d_model, NUM_VALUES)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.block(self.input_proj(tokens))
        return self.classifier(hidden[:, -1, :])


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(attention_fn, device: torch.device, seed: int) -> RetrievalTransformer:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = RetrievalTransformer(attention_fn)
    return model.to(device)


def sample_batch(n_records: int, batch_size: int, generator: torch.Generator):
    """Sample key-value records and a final query that hides the target value.

    Returns tokens of shape (batch, n_records + 1, 38), labels of shape (batch,),
    and the stored values of shape (batch, n_records).
    """
    if not 1 <= n_records <= NUM_KEYS:
        raise ValueError(f"n_records must be in 1..{NUM_KEYS}, got {n_records}")

    key_scores = torch.rand(batch_size, NUM_KEYS, generator=generator)
    keys = torch.argsort(key_scores, dim=1)[:, :n_records]
    values = torch.randint(0, NUM_VALUES, (batch_size, n_records), generator=generator)
    query_index = torch.randint(0, n_records, (batch_size,), generator=generator)
    gather_index = query_index.unsqueeze(1)
    labels = values.gather(1, gather_index).squeeze(1)
    query_keys = keys.gather(1, gather_index).squeeze(1)

    n_tokens = n_records + 1
    tokens = torch.zeros(batch_size, n_tokens, IN_DIM)
    batch_index = torch.arange(batch_size).unsqueeze(1).expand(batch_size, n_records)
    time_index = torch.arange(n_records).unsqueeze(0).expand(batch_size, n_records)
    tokens[batch_index, time_index, keys] = 1.0
    tokens[batch_index, time_index, NUM_KEYS + values] = 1.0
    tokens[:, :n_records, NUM_KEYS + NUM_VALUES] = 1.0
    tokens[torch.arange(batch_size), n_records, query_keys] = 1.0
    tokens[:, n_records, NUM_KEYS + NUM_VALUES + 1] = 1.0
    return tokens, labels, values


def mode_baseline(values: torch.Tensor) -> torch.Tensor:
    """Most frequent stored value. Ties keep the smallest value id."""
    counts = torch.zeros(values.shape[0], NUM_VALUES, dtype=torch.long)
    counts.scatter_add_(1, values, torch.ones_like(values, dtype=torch.long))
    return counts.argmax(dim=1)


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


@torch.no_grad()
def evaluate(model: nn.Module, tokens: torch.Tensor, labels: torch.Tensor, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = labels.shape[0]
    for start in range(0, total, EVAL_BATCH_SIZE):
        batch_tokens = tokens[start : start + EVAL_BATCH_SIZE].to(device)
        batch_labels = labels[start : start + EVAL_BATCH_SIZE].to(device)
        logits = model(batch_tokens)
        total_loss += F.cross_entropy(logits, batch_labels, reduction="sum").item()
        total_correct += (logits.argmax(dim=-1) == batch_labels).sum().item()
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def _checkpoint_key(accuracy: float, loss: float, step: int):
    """Higher accuracy wins. Ties keep the lower loss, then the earlier step."""
    return (accuracy, -loss, -step)


def train_model(
    model: nn.Module,
    val_tokens: torch.Tensor,
    val_labels: torch.Tensor,
    device: torch.device,
    train_seed: int,
):
    """Train for a fixed number of updates and restore the selected validation checkpoint."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = make_generator(train_seed)
    history = []
    best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    best_key = None
    best_step = 0
    interval_loss = 0.0
    interval_count = 0
    started = time.perf_counter()

    def record(step: int) -> None:
        nonlocal best_state, best_key, best_step, interval_loss, interval_count
        validation = evaluate(model, val_tokens, val_labels, device)
        train_loss = interval_loss / interval_count if interval_count else None
        row = {
            "step": step,
            "train_loss": train_loss,
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
        }
        history.append(row)
        train_text = "n/a" if row["train_loss"] is None else f"{row['train_loss']:.4f}"
        print(
            f"step {step:04d}  train_loss {train_text}  "
            f"val_loss {row['val_loss']:.4f}  val_acc {row['val_accuracy']:.4f}",
            flush=True,
        )
        key = _checkpoint_key(validation["accuracy"], validation["loss"], step)
        if best_key is None or key > best_key:
            best_key = key
            best_step = step
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        interval_loss = 0.0
        interval_count = 0

    record(0)
    model.train()
    for step in range(1, UPDATES + 1):
        tokens, labels, _ = sample_batch(N_TRAIN, BATCH_SIZE, generator)
        tokens = tokens.to(device)
        labels = labels.to(device)
        logits = model(tokens)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        interval_loss += loss.item()
        interval_count += 1
        if step % EVAL_EVERY == 0:
            record(step)
            model.train()

    model.load_state_dict(best_state)
    selected = history[best_step // EVAL_EVERY]
    return {
        "updates": UPDATES,
        "best_step": best_step,
        "best_val_accuracy": selected["val_accuracy"],
        "best_val_loss": selected["val_loss"],
        "training_seconds": time.perf_counter() - started,
        "history": history,
    }


def _batch_independent_error(attention_fn, query, key, value) -> float:
    batched = attention_fn(query, key, value)
    separate = torch.cat(
        [attention_fn(query[index : index + 1], key[index : index + 1], value[index : index + 1]) for index in range(query.shape[0])],
        dim=0,
    )
    return (batched - separate).abs().max().item()


def numerical_check() -> dict:
    """Compare the factored linear rule with the dense formula, then stress the denominator."""
    results = {}
    for dtype_name, dtype in (("float32", torch.float32), ("float64", torch.float64)):
        generator = make_generator(CHECK_SEED)
        query = torch.randn(2, 4, 3, generator=generator, dtype=dtype)
        key = torch.randn(2, 4, 3, generator=generator, dtype=dtype)
        value = torch.randn(2, 4, 5, generator=generator, dtype=dtype)
        with torch.no_grad():
            fast = linear_attention(query, key, value)
            reference = linear_attention_reference(query, key, value)
        results[f"{dtype_name}_max_abs_error"] = (fast - reference).abs().max().item()

    generator = make_generator(CHECK_SEED + 1)
    query = torch.randn(2, 5, 3, generator=generator, dtype=torch.float64)
    key = torch.randn(2, 5, 3, generator=generator, dtype=torch.float64)
    value = torch.randn(2, 5, 2, generator=generator, dtype=torch.float64)
    shifted_query = query.clone()
    shifted_key = key.clone()
    shifted_query[0] -= 8
    shifted_key[0] -= 8
    with torch.no_grad():
        shifted_error = (
            linear_attention(shifted_query, shifted_key, value)
            - linear_attention_reference(shifted_query, shifted_key, value)
        ).abs().max().item()
        softmax_batch_error = _batch_independent_error(softmax_attention, query, key, value)
        linear_batch_error = _batch_independent_error(linear_attention, query, key, value)
    results["shifted_float64_max_abs_error"] = shifted_error
    results["softmax_batch_independence_max_abs_error"] = softmax_batch_error
    results["linear_batch_independence_max_abs_error"] = linear_batch_error

    # Both queries are 0, so each dot product is 0. Softmax is uniform.
    # phi(0)=1 and phi(1)=2, so the linear weights are 1 and 2 over 3+eps.
    query = torch.tensor([[[0.0], [0.0]]])
    key = torch.tensor([[[0.0], [1.0]]])
    value = torch.tensor([[[0.0], [1.0]]])
    with torch.no_grad():
        softmax_out = softmax_attention(query, key, value).view(-1)
        linear_out = linear_attention(query, key, value).view(-1)
        similarity = torch.matmul(phi(query), phi(key).transpose(-2, -1))[0, 0]
        linear_weights = similarity / (similarity.sum() + DENOMINATOR_EPS)
    results["example"] = {
        "softmax_output": softmax_out.tolist(),
        "linear_output": linear_out.tolist(),
        "linear_weights": linear_weights.tolist(),
        "linear_weight_sum": linear_weights.sum().item(),
        "exact_linear_output": 2.0 / (3.0 + DENOMINATOR_EPS),
    }
    results["batch"] = 2
    results["N"] = 4
    results["d_k"] = 3
    results["d_v"] = 5
    return results


def check_task_invariants() -> None:
    generator = make_generator(CHECK_SEED)
    n_records = 16
    batch_size = 64
    tokens, labels, values = sample_batch(n_records, batch_size, generator)
    if tokens.shape != (batch_size, n_records + 1, IN_DIM):
        raise AssertionError(tokens.shape)
    if not torch.equal(tokens[:, -1, NUM_KEYS : NUM_KEYS + NUM_VALUES], torch.zeros(batch_size, NUM_VALUES)):
        raise AssertionError("query value block must be hidden")
    if not torch.equal(tokens[:, -1, -1], torch.ones(batch_size)):
        raise AssertionError("query type bit")
    if not torch.equal(tokens[:, :-1, -2], torch.ones(batch_size, n_records)):
        raise AssertionError("record type bit")
    record_keys = tokens[:, :-1, :NUM_KEYS].argmax(dim=-1)
    if torch.any(record_keys.sort(dim=-1).values.diff(dim=-1) == 0):
        raise AssertionError("keys must be distinct")
    query_keys = tokens[:, -1, :NUM_KEYS].argmax(dim=-1)
    match = record_keys == query_keys.unsqueeze(1)
    if not torch.all(match.sum(dim=-1) == 1):
        raise AssertionError("query key must match one record")
    match_index = match.float().argmax(dim=-1)
    recovered = values.gather(1, match_index.unsqueeze(1)).squeeze(1)
    if not torch.equal(recovered, labels):
        raise AssertionError("label must be the value of the queried key")

    tied = torch.tensor([[0, 1, 0, 1], [3, 3, 2, 2]])
    predicted = mode_baseline(tied)
    if not torch.equal(predicted, torch.tensor([0, 2])):
        raise AssertionError(predicted.tolist())


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_attention(attention_fn, query, key, value, device: torch.device) -> dict:
    def run_once():
        with torch.inference_mode():
            attention_fn(query, key, value)

    for _ in range(TIME_WARMUP):
        run_once()
    synchronize(device)
    samples = []
    for _ in range(TIME_REPEATS):
        synchronize(device)
        started = time.perf_counter()
        run_once()
        synchronize(device)
        samples.append(time.perf_counter() - started)
    measured = torch.tensor(samples)
    return {"mean_s": measured.mean().item(), "std_s": measured.std(unbiased=True).item()}


def benchmark(device: torch.device) -> dict:
    rows = []
    for length in TIME_LENGTHS:
        generator = make_generator(CHECK_SEED + length)
        query = torch.randn(TIME_BATCH_SIZE, length, TIME_WIDTH, generator=generator).to(device)
        key = torch.randn(TIME_BATCH_SIZE, length, TIME_WIDTH, generator=generator).to(device)
        value = torch.randn(TIME_BATCH_SIZE, length, TIME_WIDTH, generator=generator).to(device)
        softmax_time = benchmark_attention(softmax_attention, query, key, value, device)
        linear_time = benchmark_attention(linear_attention, query, key, value, device)
        row = {
            "N": length,
            "softmax_mean_s": softmax_time["mean_s"],
            "softmax_std_s": softmax_time["std_s"],
            "linear_mean_s": linear_time["mean_s"],
            "linear_std_s": linear_time["std_s"],
            "softmax_over_linear": softmax_time["mean_s"] / linear_time["mean_s"],
        }
        rows.append(row)
        print(
            f"timing N={length}  softmax {row['softmax_mean_s'] * 1e3:.3f} ms  "
            f"linear {row['linear_mean_s'] * 1e3:.3f} ms",
            flush=True,
        )
        del query, key, value
    return {
        "warmup": TIME_WARMUP,
        "repeats": TIME_REPEATS,
        "batch_size": TIME_BATCH_SIZE,
        "d_k": TIME_WIDTH,
        "d_v": TIME_WIDTH,
        "device": device.type,
        "method": "perf_counter around a forward pass, with cuda.synchronize before and after on CUDA",
        "results": rows,
    }


def device_info(device: torch.device) -> dict:
    info = {
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_memory_mib": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info["gpu_name"] = properties.name
        info["gpu_memory_mib"] = properties.total_memory // (1024 * 1024)
    return info


def hyperparameters() -> dict:
    return {
        "run_seeds": list(RUN_SEEDS),
        "val_seed": VAL_SEED,
        "test_seed_offset": 6000,
        "train_seed_offset": 4000,
        "n_train": N_TRAIN,
        "eval_lengths": list(EVAL_LENGTHS),
        "d_model": D_MODEL,
        "d_k": D_MODEL,
        "d_v": D_MODEL,
        "d_ff": D_FF,
        "heads": 1,
        "blocks": 1,
        "batch_size": BATCH_SIZE,
        "updates": UPDATES,
        "eval_every": EVAL_EVERY,
        "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW",
        "weight_decay": WEIGHT_DECAY,
        "dropout": 0.0,
        "val_size": VAL_SIZE,
        "test_size": TEST_SIZE,
        "normalization": "pre-norm LayerNorm",
        "activation": "ReLU in the feed-forward network; ELU(alpha=1)+1 in linear attention",
        "initialization": "PyTorch default (Kaiming uniform linear layers, LayerNorm scale 1 and bias 0)",
        "denominator_eps": DENOMINATOR_EPS,
        "positional_embedding": False,
    }


def _mean_std(values: list[float]) -> dict:
    tensor = torch.tensor(values, dtype=torch.float64)
    std = tensor.std(unbiased=True).item() if len(values) > 1 else 0.0
    return {"mean": tensor.mean().item(), "std": std}


def _mean_std_rows(rows: list[list[float]]) -> dict:
    cleaned = [[float("nan") if value is None else float(value) for value in row] for row in rows]
    tensor = torch.tensor(cleaned, dtype=torch.float64)
    mean = torch.nanmean(tensor, dim=0)
    count = torch.sum(~torch.isnan(tensor), dim=0)
    centered = torch.where(torch.isnan(tensor), torch.zeros_like(tensor), tensor - mean)
    variance = torch.sum(centered ** 2, dim=0) / (count - 1).clamp(min=1)
    std = torch.sqrt(variance)
    std = torch.where(count > 1, std, torch.zeros_like(std))

    def plain(values: torch.Tensor) -> list:
        return [None if math.isnan(value) else value for value in values.tolist()]

    return {"mean": plain(mean), "std": plain(std)}


def run_experiment(output_path: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        try:
            print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"nvidia-smi unavailable: {exc}", flush=True)

    check_task_invariants()
    verification = numerical_check()
    print(
        "linear attention max abs error  "
        f"float32 {verification['float32_max_abs_error']:.3e}  "
        f"float64 {verification['float64_max_abs_error']:.3e}",
        flush=True,
    )

    val_tokens, val_labels, _ = sample_batch(N_TRAIN, VAL_SIZE, make_generator(VAL_SEED))
    test_sets = {}
    for length in EVAL_LENGTHS:
        test_sets[length] = sample_batch(length, TEST_SIZE, make_generator(6000 + length))

    rules = (("softmax", softmax_attention), ("linear", linear_attention))
    runs = []
    parameter_count = None
    for seed in RUN_SEEDS:
        print(f"seed {seed}", flush=True)
        models = {name: build_model(attention_fn, device, seed) for name, attention_fn in rules}
        parameter_count = count_parameters(models["softmax"])
        init_identical = all(
            torch.equal(left, right)
            for left, right in zip(models["softmax"].state_dict().values(), models["linear"].state_dict().values())
        )
        if count_parameters(models["linear"]) != parameter_count or not init_identical:
            raise RuntimeError("the two models must start with the same parameters")
        trained = {"seed": seed, "initial_parameters_identical": init_identical}
        for name, model in models.items():
            print(f"training {name} seed {seed}", flush=True)
            result = train_model(model, val_tokens, val_labels, device, train_seed=4000 + seed)
            result["test"] = {}
            for length, (tokens, labels, _) in test_sets.items():
                result["test"][str(length)] = evaluate(model, tokens, labels, device)
                print(
                    f"test n={length}  acc {result['test'][str(length)]['accuracy']:.4f}  "
                    f"loss {result['test'][str(length)]['loss']:.4f}",
                    flush=True,
                )
            trained[name] = result
        runs.append(trained)

    summary = {}
    for name in ("softmax", "linear"):
        summary[name] = {"test": {}}
        for length in EVAL_LENGTHS:
            accuracies = [run[name]["test"][str(length)]["accuracy"] for run in runs]
            losses = [run[name]["test"][str(length)]["loss"] for run in runs]
            summary[name]["test"][str(length)] = {
                "accuracy": _mean_std(accuracies),
                "loss": _mean_std(losses),
            }
        steps = [row["step"] for row in runs[0][name]["history"]]
        accuracy_rows = [[row["val_accuracy"] for row in run[name]["history"]] for run in runs]
        loss_rows = [[row["train_loss"] for row in run[name]["history"]] for run in runs]
        summary[name]["validation"] = {
            "steps": steps,
            "accuracy": _mean_std_rows(accuracy_rows),
            "train_loss": _mean_std_rows(loss_rows),
        }

    baseline = {}
    for length, (_, labels, values) in test_sets.items():
        predictions = mode_baseline(values)
        baseline[str(length)] = (predictions == labels).double().mean().item()
        print(f"baseline n={length}  acc {baseline[str(length)]:.4f}", flush=True)

    print("benchmarking attention", flush=True)
    timing = benchmark(device)
    results = {
        "hyperparameters": hyperparameters(),
        "hardware": device_info(device),
        "verification": verification,
        "parameter_count": parameter_count,
        "runs": runs,
        "summary": summary,
        "baseline": baseline,
        "timing": timing,
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print("===PROBLEM5_JSON_START===", flush=True)
    print(json.dumps(results), flush=True)
    print("===PROBLEM5_JSON_END===", flush=True)
    print(f"wrote {output_path}", flush=True)
    return results


def plot_results(results_path: str, figure_dir: str = "report/figures") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)
    os.makedirs(figure_dir, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = {"softmax": "#0072B2", "linear": "#D55E00"}

    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    for name in ("softmax", "linear"):
        curve = results["summary"][name]["validation"]
        steps = curve["steps"]
        for axis, key in ((axes[0], "train_loss"), (axes[1], "accuracy")):
            mean = [float("nan") if value is None else value for value in curve[key]["mean"]]
            std = [0.0 if value is None else value for value in curve[key]["std"]]
            axis.plot(steps, mean, color=colors[name], label=name)
            axis.fill_between(
                steps,
                [value - spread for value, spread in zip(mean, std)],
                [value + spread for value, spread in zip(mean, std)],
                color=colors[name],
                alpha=0.18,
            )
    axes[0].set_xlabel("Update")
    axes[0].set_ylabel("Training loss")
    axes[0].legend()
    axes[1].set_xlabel("Update")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(loc="center right")
    figure.tight_layout()
    figure.savefig(os.path.join(figure_dir, "learning_curves.pdf"), bbox_inches="tight")
    figure.savefig(os.path.join(figure_dir, "learning_curves.png"), dpi=200, bbox_inches="tight")
    plt.close(figure)

    lengths = results["hyperparameters"]["eval_lengths"]
    figure, axis = plt.subplots(figsize=(5.2, 3.4))
    for name in ("softmax", "linear"):
        stats = [results["summary"][name]["test"][str(length)]["accuracy"] for length in lengths]
        axis.errorbar(
            lengths,
            [item["mean"] for item in stats],
            yerr=[item["std"] for item in stats],
            marker="o",
            color=colors[name],
            label=name,
            capsize=2,
        )
    baseline = [results["baseline"][str(length)] for length in lengths]
    axis.plot(lengths, baseline, marker="s", color="#666666", linestyle=":", label="mode baseline")
    axis.axvline(
        results["hyperparameters"]["n_train"],
        color="#999999",
        linewidth=0.8,
        linestyle="--",
        label="training length",
    )
    axis.set_xlabel("Number of records $n$")
    axis.set_ylabel("Test accuracy")
    axis.set_xticks(lengths)
    axis.set_ylim(0.0, 1.02)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    figure.tight_layout()
    figure.savefig(os.path.join(figure_dir, "accuracy_vs_length.pdf"), bbox_inches="tight")
    figure.savefig(os.path.join(figure_dir, "accuracy_vs_length.png"), dpi=200, bbox_inches="tight")
    plt.close(figure)

    timing_rows = results["timing"]["results"]
    ns = [row["N"] for row in timing_rows]
    figure, axis = plt.subplots(figsize=(5.2, 3.4))
    for name, mean_key, std_key in (
        ("softmax", "softmax_mean_s", "softmax_std_s"),
        ("linear", "linear_mean_s", "linear_std_s"),
    ):
        means = [row[mean_key] * 1e3 for row in timing_rows]
        stds = [row[std_key] * 1e3 for row in timing_rows]
        axis.errorbar(ns, means, yerr=stds, marker="o", color=colors[name], label=name, capsize=2)
    anchor_n = ns[-1]
    softmax_anchor = timing_rows[-1]["softmax_mean_s"] * 1e3
    linear_anchor = timing_rows[-1]["linear_mean_s"] * 1e3
    guide_n = [ns[0], ns[-1]]
    axis.plot(
        guide_n,
        [softmax_anchor * (n / anchor_n) ** 2 for n in guide_n],
        color=colors["softmax"],
        linestyle="--",
        linewidth=0.9,
        label=r"$\propto N^2$",
    )
    axis.plot(
        guide_n,
        [linear_anchor * (n / anchor_n) for n in guide_n],
        color=colors["linear"],
        linestyle="--",
        linewidth=0.9,
        label=r"$\propto N$",
    )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("Sequence length $N$")
    axis.set_ylabel("Forward time (ms)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(figure_dir, "runtime_vs_length.pdf"), bbox_inches="tight")
    figure.savefig(os.path.join(figure_dir, "runtime_vs_length.png"), dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote figures to {figure_dir}", flush=True)


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def main() -> None:
    if in_colab():
        run_experiment("/content/problem5_results.json")
        return
    parser = argparse.ArgumentParser(description="Problem 5: softmax versus linear attention")
    parser.add_argument("--check-only", action="store_true", help="Run identity and task checks, then exit")
    parser.add_argument("--plot", default="", help="Results JSON to plot")
    parser.add_argument("--output", default=os.path.join("results", "problem5_results.json"))
    parser.add_argument("--figure-dir", default=os.path.join("report", "figures"))
    args = parser.parse_args()
    if args.plot:
        plot_results(args.plot, args.figure_dir)
        return
    if args.check_only:
        check_task_invariants()
        verification = numerical_check()
        print(json.dumps(verification, indent=2))
        return
    run_experiment(args.output)


if __name__ == "__main__":
    main()
