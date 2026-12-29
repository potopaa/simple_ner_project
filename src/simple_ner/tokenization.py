"""Overflow-aware first-subtoken alignment shared by training and inference."""

from collections.abc import Sequence
from typing import Any

from .labels import IGNORE_INDEX, validate_example
from .runtime import validate_max_length

WordLocation = tuple[int, int] | None


def encode_words(
    tokenizer: Any, sentences: Sequence[Sequence[str]], max_length: int
) -> tuple[Any, list[list[WordLocation]]]:
    """Encode all words in non-overlapping windows, retaining their original IDs.

    Each original word is supervised/predicted only at its first subtoken,
    even if subsequent pieces overflow into another window. Special tokens
    and repeated subtoken pieces have None locations. No words are silently
    labeled O: a word normalizing to no pieces is replaced by the UNK token.
    """
    validate_max_length(tokenizer, max_length)
    if not sentences or any(not sentence for sentence in sentences):
        raise ValueError("Encoding requires non-empty sentences and a non-empty batch.")
    words = [list(sentence) for sentence in sentences]

    def encode() -> tuple[Any, list[list[WordLocation]], list[set[int]]]:
        """Tokenize windows and locate the first occurrence of each word."""
        encoded = tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_overflowing_tokens=True,
            stride=0,
            padding=False,
        )
        seen: list[set[int]] = [set() for _ in words]
        locations: list[list[WordLocation]] = []
        mapping = encoded["overflow_to_sample_mapping"]
        if list(mapping) != sorted(mapping):
            raise ValueError("Tokenizer returned windows out of sentence order.")
        for window_id, sentence_id in enumerate(mapping):
            row = []
            for word_id in encoded.word_ids(batch_index=window_id):
                if word_id is None or word_id in seen[sentence_id]:
                    row.append(None)
                else:
                    if not 0 <= word_id < len(words[sentence_id]):
                        raise ValueError("Tokenizer returned an invalid word index.")
                    seen[sentence_id].add(word_id)
                    row.append((sentence_id, word_id))
            locations.append(row)
        return encoded, locations, seen

    encoded, locations, seen = encode()
    if any(
        len(indices) != len(sentence)
        for indices, sentence in zip(seen, words, strict=True)
    ):
        if tokenizer.unk_token is None:
            raise ValueError("Tokenizer skipped a word and has no unknown token.")
        # Some normalizers remove control characters or whitespace-only words.
        for sentence, indices in zip(words, seen, strict=True):
            for missing in set(range(len(sentence))) - indices:
                sentence[missing] = tokenizer.unk_token
        encoded, locations, seen = encode()
        if any(
            len(indices) != len(sentence)
            for indices, sentence in zip(seen, words, strict=True)
        ):
            raise ValueError("Tokenizer could not represent every input word.")
    expected = [
        (i, j) for i, sentence in enumerate(words) for j in range(len(sentence))
    ]
    actual = [
        location for window in locations for location in window if location is not None
    ]
    if actual != expected:
        raise ValueError("Tokenizer did not preserve the original word order.")
    return encoded, locations


def align_batch(
    examples: dict[str, Any], indices: list[int], tokenizer: Any, max_length: int
) -> dict[str, list]:
    """Produce training windows with first-subtoken labels and sentence IDs."""
    sentences, labels = examples["tokens"], examples["ner_tags"]
    for words, tags in zip(sentences, labels, strict=True):
        validate_example(words, tags)
    if len(indices) != len(sentences):
        raise ValueError("Dataset indices do not match the input sentences.")
    encoded, locations = encode_words(tokenizer, sentences, max_length)
    result: dict[str, list] = {
        key: [] for key in tokenizer.model_input_names if key in encoded
    }
    result["labels"] = []
    result["sentence_id"] = []
    for window_id, window in enumerate(locations):
        aligned = [
            IGNORE_INDEX if location is None else labels[location[0]][location[1]]
            for location in window
        ]
        # An overflow window containing only later pieces has no training target.
        if all(label == IGNORE_INDEX for label in aligned):
            continue
        for key in result.keys() - {"labels", "sentence_id"}:
            result[key].append(encoded[key][window_id])
        result["labels"].append(aligned)
        result["sentence_id"].append(
            indices[encoded["overflow_to_sample_mapping"][window_id]]
        )
    return result


def tokenize_split(dataset: Any, tokenizer: Any, max_length: int) -> Any:
    """Expand a dataset into encoded windows without changing source word IDs."""
    return dataset.map(
        align_batch,
        batched=True,
        with_indices=True,
        batch_size=128,
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
        remove_columns=dataset.column_names,
        desc="Tokenizing and aligning BIO labels",
    )


def inspect_tokenization(
    tokenizer: Any, words: list[str], tags: list[str] | None, max_length: int
) -> list[dict[str, Any]]:
    """Display each model token, its word ID and its training label (if supplied)."""
    from .labels import LABEL2ID, decode_label

    if tags is not None:
        if any(tag not in LABEL2ID for tag in tags):
            raise ValueError("Unknown BIO label in the tokenization example.")
        validate_example(words, [LABEL2ID[tag] for tag in tags])
    encoded, locations = encode_words(tokenizer, [words], max_length)
    output = []
    for index, window in enumerate(locations):
        model_tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][index])
        word_ids = encoded.word_ids(batch_index=index)
        for position, (token, word_id, location) in enumerate(
            zip(model_tokens, word_ids, window, strict=True)
        ):
            label = (
                None
                if tags is None
                else IGNORE_INDEX
                if location is None
                else decode_label(LABEL2ID[tags[location[1]]])
            )
            output.append(
                {
                    "window": index,
                    "position": position,
                    "token": token,
                    "word_id": word_id,
                    "first_subtoken": location is not None,
                    "label": label,
                }
            )
    return output
