"""Load a saved NER model and recover word tags and character-level entities."""

import re
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from .config import require_positive
from .labels import ID2LABEL, LABELS, bio_to_spans, decode_label
from .runtime import (
    load_fast_tokenizer,
    resolve_device,
    resolve_precision,
    saved_max_length,
    validate_max_length,
    validate_model_length,
)
from .tokenization import encode_words

TOKEN_RE = re.compile(r"\w+(?:[-’'ʼ]\w+)*|[^\w\s]")


def simple_tokenize(text: str) -> list[str]:
    """Split text into words and punctuation while preserving their spelling."""
    return TOKEN_RE.findall(text)


@dataclass(frozen=True)
class Entity:
    """An entity with half-open character offsets into the original text."""

    type: str
    text: str
    start: int
    end: int
    confidence: float


def entities_from_tags(
    text: str, tags: Sequence[str], confidences: Sequence[float]
) -> list[dict[str, Any]]:
    """Convert word-level predictions into exact original text substrings."""
    matches = list(TOKEN_RE.finditer(text))
    if len(matches) != len(tags) or len(tags) != len(confidences):
        raise ValueError("Token, tag and confidence counts do not match.")
    entities = []
    for entity_type, first, last in bio_to_spans(tags):
        start, end = matches[first].start(), matches[last].end()
        entities.append(
            asdict(
                Entity(
                    type=entity_type,
                    text=text[start:end],
                    start=start,
                    end=end,
                    confidence=round(mean(confidences[first : last + 1]), 3),
                )
            )
        )
    return entities


class NERPredictor:
    """Own a tokenizer and trained model independently of any Trainer object."""

    def __init__(
        self, tokenizer: Any, model: Any, device: str, max_length: int
    ) -> None:
        """Initialize an already loaded model and validate its NER contract."""
        validate_max_length(tokenizer, max_length)
        labels = {int(key): value for key, value in model.config.id2label.items()}
        if labels != ID2LABEL:
            raise ValueError(
                "Saved model label mapping does not match WikiNEuRal BIO labels."
            )
        validate_model_length(model.config, max_length)
        self.tokenizer = tokenizer
        self.model = model.to(device).float().eval()
        self.device = device
        self.max_length = max_length
        self.decoder = "argmax"
        self.crf: dict[str, Any] | None = None

    def set_decoder(self, decoder: str, crf: dict[str, Any] | None = None) -> None:
        """Select independent decoding without changing model weights."""
        from .decoding import viterbi_decode

        if decoder not in {"argmax", "bio", "crf"}:
            raise ValueError("Unknown decoding method.")
        if decoder == "crf":
            if crf is None or crf.get("labels") != list(LABELS):
                raise ValueError("CRF state has an incompatible label mapping.")
            viterbi_decode([], crf["transitions"], crf["start"], crf["end"])
        self.decoder = decoder
        self.crf = crf if decoder == "crf" else None

    def predict_word_scores(
        self,
        sentences: Sequence[Sequence[str]],
        batch_size: int = 32,
        precision: str = "fp32",
    ) -> list[list[list[float]]]:
        """Return full word logits for sequence decoding and frozen CRF fitting."""
        require_positive("batch_size", batch_size)
        mode = resolve_precision(self.device, precision)
        result = []
        for offset in range(0, len(sentences), batch_size):
            _, scores = self._predict_batch(
                sentences[offset : offset + batch_size],
                batch_size,
                mode,
                collect_scores=True,
            )
            result.extend(scores)
        return result

    @classmethod
    def load(
        cls, path: str | Path, device: str = "auto", max_length: int | None = None
    ) -> "NERPredictor":
        """Restore model and tokenizer from a local fine-tuned model directory."""
        from transformers import AutoModelForTokenClassification

        model_dir = Path(path)
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"No saved model directory at {model_dir}. Run train or supply a model directory."
            )
        if not (model_dir / "config.json").is_file() or not any(
            (model_dir / filename).is_file()
            for filename in (
                "model.safetensors",
                "model.safetensors.index.json",
                "pytorch_model.bin",
                "pytorch_model.bin.index.json",
            )
        ):
            raise ValueError(f"Model config or weights are missing in {model_dir}.")
        tokenizer = load_fast_tokenizer(model_dir)
        model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
        return cls(
            tokenizer,
            model,
            resolve_device(device),
            saved_max_length(model_dir, max_length),
        )

    def predict_word_tags(
        self,
        sentences: Sequence[Sequence[str]],
        batch_size: int = 32,
        precision: str = "fp32",
    ) -> list[tuple[list[str], list[float]]]:
        """Return a BIO tag and confidence for every original word.

        Overflow windows prevent silent truncation. batch_size limits both the
        number of source sentences and the number of encoded model windows.
        """
        require_positive("batch_size", batch_size)
        mode = resolve_precision(self.device, precision)
        results = []
        for start in range(0, len(sentences), batch_size):
            predictions, scores = self._predict_batch(
                sentences[start : start + batch_size],
                batch_size,
                mode,
                collect_scores=self.decoder != "argmax",
            )
            if self.decoder != "argmax":
                import math

                from .decoding import viterbi_decode

                predictions = []
                for rows in scores:
                    state = self.crf or {}
                    ids = viterbi_decode(
                        rows,
                        state.get("transitions"),
                        state.get("start"),
                        state.get("end"),
                    )
                    # Marginal emission probabilities; not calibrated CRF marginals.
                    confidence = [
                        math.exp(row[j] - max(row))
                        / sum(math.exp(v - max(row)) for v in row)
                        for row, j in zip(rows, ids, strict=True)
                    ]
                    predictions.append(([decode_label(j) for j in ids], confidence))
            results.extend(predictions)
        return results

    def _predict_batch(
        self,
        sentences: Sequence[Sequence[str]],
        batch_size: int,
        precision: str,
        *,
        collect_scores: bool = False,
    ) -> tuple[list[tuple[list[str], list[float]]], list[list[list[float]]]]:
        """Predict one bounded source batch, then combine overflow windows."""
        import torch

        tags: list[list[str | None]] = [[None] * len(words) for words in sentences]
        confidences = [[0.0] * len(words) for words in sentences]
        scores = [[[] for _ in words] for words in sentences] if collect_scores else []
        nonempty = [(i, words) for i, words in enumerate(sentences) if words]
        if not nonempty:
            return [([], []) for _ in sentences], scores
        encoded, locations = encode_words(
            self.tokenizer, [words for _, words in nonempty], self.max_length
        )
        keys = [key for key in self.tokenizer.model_input_names if key in encoded]
        with torch.inference_mode():
            for start in range(0, len(locations), batch_size):
                window_ids = range(start, min(start + batch_size, len(locations)))
                features = [{key: encoded[key][i] for key in keys} for i in window_ids]
                batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                context = (
                    nullcontext()
                    if precision == "fp32"
                    else torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
                    )
                )
                with context:
                    logits = self.model(**batch).logits
                raw_scores = logits.float().cpu().tolist() if collect_scores else None
                probs = torch.softmax(logits.float(), dim=-1)
                values, ids = probs.max(dim=-1)
                values, ids = values.cpu().tolist(), ids.cpu().tolist()
                for row, window_id in enumerate(window_ids):
                    window = locations[window_id]
                    offset = (
                        len(ids[row]) - len(window)
                        if self.tokenizer.padding_side == "left"
                        else 0
                    )
                    for position, location in enumerate(window):
                        if location is None:
                            continue
                        local_id, word_id = location
                        source_id = nonempty[local_id][0]
                        if raw_scores is not None:
                            scores[source_id][word_id] = raw_scores[row][
                                position + offset
                            ]
                        tags[source_id][word_id] = decode_label(
                            ids[row][position + offset]
                        )
                        confidences[source_id][word_id] = float(
                            values[row][position + offset]
                        )
        if any(tag is None for sentence in tags for tag in sentence):
            raise RuntimeError("At least one word was not assigned a prediction.")
        return [
            ([tag for tag in sentence if tag is not None], confidence)
            for sentence, confidence in zip(tags, confidences, strict=True)
        ], scores

    def extract_entities(self, text: str) -> list[dict[str, Any]]:
        """Extract entities and exact character offsets from one raw text."""
        tokens = simple_tokenize(text)
        if not tokens:
            return []
        tags, confs = self.predict_word_tags([tokens])[0]
        return entities_from_tags(text, tags, confs)
