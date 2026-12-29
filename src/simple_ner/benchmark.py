"""Measure synchronized, end-to-end NER throughput and batch latency."""

from collections.abc import Sequence
from time import perf_counter
from typing import Any

from .config import require_positive
from .inference import NERPredictor
from .runtime import resolve_precision


def synchronize(device: str) -> None:
    """Wait for queued CUDA work so wall-clock measurements are meaningful."""
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def percentile(values: Sequence[float], percent: float) -> float:
    """Return a linearly interpolated percentile of a non-empty sample."""
    if not values or not 0 <= percent <= 100:
        raise ValueError("A percentile needs samples and a percentage from 0 to 100.")
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent / 100
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def run_benchmark(
    predictor: NERPredictor,
    sentences: Sequence[Sequence[str]],
    batch_size: int = 64,
    repeats: int = 3,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Time tokenization, inference and decoding, excluding loading and warm-up."""
    require_positive("batch_size", batch_size)
    require_positive("repeats", repeats)
    if not sentences:
        raise ValueError("Benchmark requires at least one sentence.")
    mode = resolve_precision(predictor.device, precision)
    batches = [
        sentences[i : i + batch_size] for i in range(0, len(sentences), batch_size)
    ]
    predictor.predict_word_tags(batches[0], batch_size, mode)
    synchronize(predictor.device)
    times = []
    for _ in range(repeats):
        for batch in batches:
            synchronize(predictor.device)
            start = perf_counter()
            predictor.predict_word_tags(batch, batch_size, mode)
            synchronize(predictor.device)
            times.append(perf_counter() - start)
    total_time = sum(times)
    total_sentences = len(sentences) * repeats
    if total_time <= 0:
        raise RuntimeError("Benchmark timer did not advance.")
    return {
        "device": predictor.device,
        "precision": mode,
        "batch_size": batch_size,
        "sentences_processed": total_sentences,
        "seconds": total_time,
        "sentences_per_second": total_sentences / total_time,
        "batch_p50_ms": 1000 * percentile(times, 50),
        "batch_p95_ms": 1000 * percentile(times, 95),
        "amortized_ms_per_sentence": 1000 * total_time / total_sentences,
    }


def benchmark_modes(
    predictor: NERPredictor,
    sentences: Sequence[Sequence[str]],
    batch_size: int = 64,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure FP32 and, when available, CUDA mixed precision on the same data."""
    fp32 = run_benchmark(predictor, sentences, batch_size, repeats, "fp32")
    result: dict[str, Any] = {"runs": [fp32]}
    if predictor.device == "cuda":
        mixed = run_benchmark(predictor, sentences, batch_size, repeats, "auto")
        result["runs"].append(mixed)
        result["mixed_precision_speedup"] = (
            mixed["sentences_per_second"] / fp32["sentences_per_second"]
        )
    return result
