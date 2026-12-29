"""Offline integration tests with a real tiny Transformer and fast tokenizer."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from simple_ner.benchmark import benchmark_modes
from simple_ner.comparison import compare_models
from simple_ner.config import TrainConfig
from simple_ner.error_analysis import analyze_model
from simple_ner.evaluation import evaluate_model
from simple_ner.inference import NERPredictor
from simple_ner.labels import ID2LABEL, LABEL2ID
from simple_ner.tokenization import align_batch, encode_words, inspect_tokenization
from simple_ner.training import resume_training, train_model

DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "transformers", "datasets", "accelerate", "tokenizers")
)


@unittest.skipUnless(DEPS, "Install the ML dependencies to run integration tests.")
class IntegrationTests(unittest.TestCase):
    """Train, save, restore, infer and score a tiny local model without the Hub."""

    @classmethod
    def setUpClass(cls):
        """Create an isolated tokenizer, dataset and small XLM-R checkpoint."""
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from tokenizers.processors import TemplateProcessing
        from transformers import (
            PreTrainedTokenizerFast,
            XLMRobertaConfig,
            XLMRobertaForTokenClassification,
        )

        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        vocabulary = [
            "<s>",
            "<pad>",
            "</s>",
            "<unk>",
            "Apple",
            "opened",
            "office",
            "in",
            "London",
            "Tim",
            "Cook",
            "a",
            ".",
            "San",
            "Francisco",
            "multi",
            "##piece",
            "##word",
            "hello",
        ]
        backend = Tokenizer(
            WordPiece(
                vocab={word: i for i, word in enumerate(vocabulary)},
                unk_token="<unk>",
            )
        )
        backend.pre_tokenizer = WhitespaceSplit()
        backend.post_processor = TemplateProcessing(
            single="<s> $A </s>",
            special_tokens=[("<s>", 0), ("</s>", 2)],
        )
        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="<pad>",
            model_max_length=32,
        )
        config = XLMRobertaConfig(
            vocab_size=len(vocabulary),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=34,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )
        cls.base = cls.root / "base"
        XLMRobertaForTokenClassification(config).save_pretrained(cls.base)
        cls.tokenizer.save_pretrained(cls.base)
        cls.dataset = Dataset.from_dict(
            {
                "tokens": [
                    ["Apple", "opened", "a", "office", "in", "London", "."],
                    ["Tim", "Cook", "opened", "office"],
                    ["Apple", "multipieceword", "San", "Francisco", "."],
                    ["hello", "."],
                ],
                "ner_tags": [
                    [3, 0, 0, 0, 0, 5, 0],
                    [1, 2, 0, 0],
                    [3, 0, 5, 6, 0],
                    [0, 0],
                ],
            }
        )

    def test_overflow_and_subtoken_alignment(self):
        words = [
            ["Apple", "San", "Francisco", "multipieceword", "London", "."],
            ["Tim"],
        ]
        encoding, locations = encode_words(self.tokenizer, words, max_length=6)
        self.assertGreater(len(locations), len(words))
        actual = [
            location
            for window in locations
            for location in window
            if location is not None
        ]
        expected = [
            (i, j) for i, sentence in enumerate(words) for j in range(len(sentence))
        ]
        self.assertEqual(actual, expected)
        aligned = align_batch(
            {"tokens": words, "ner_tags": [[3, 5, 6, 0, 5, 0], [1]]},
            [0, 1],
            self.tokenizer,
            6,
        )
        self.assertEqual(
            [tag for window in aligned["labels"] for tag in window if tag != -100],
            [3, 5, 6, 0, 5, 0, 1],
        )
        self.assertTrue(
            all(
                len(ids) == len(tags)
                for ids, tags in zip(
                    aligned["input_ids"], aligned["labels"], strict=True
                )
            )
        )
        self.assertTrue(all(len(ids) <= 6 for ids in encoding["input_ids"]))

    def test_tokenization_inspection_masks_subtokens(self):
        rows = inspect_tokenization(self.tokenizer, ["multipieceword"], ["B-MISC"], 4)
        self.assertEqual(
            [row["label"] for row in rows if row["first_subtoken"]], ["B-MISC"]
        )
        self.assertTrue(
            all(row["label"] == -100 for row in rows if not row["first_subtoken"])
        )

    def test_local_sample_comparison(self):
        """Check scoring on both positive and negative rows."""
        from datasets import Dataset

        dataset = Dataset.from_dict(
            {
                "tokens": [["London", "."], ["hello", "."]],
                "ner_tags": [[5, 0], [0, 0]],
            }
        )
        predictor = Mock(device="cpu")
        predictor.predict_word_tags.side_effect = lambda sentences, *args: [
            (["O"] * len(sentence), [1.0] * len(sentence)) for sentence in sentences
        ]
        result = compare_models(
            predictor, dataset, 2, batch_size=2, repeatability_runs=2
        )
        self.assertEqual(result["local"]["metrics"]["ALL"]["f1"], 0.0)
        self.assertEqual(set(result["sample_indices"]), {0, 1})
        self.assertEqual(result["sentences"], 2)
        self.assertTrue(result["repeatability"]["local_same_tags"])
        self.assertGreater(result["local"]["sentences_per_second"], 0)

    def test_resume_interrupted_checkpoint_matches_uninterrupted(self):
        """Interrupt real Trainer after a mid-epoch save and restore full state."""
        import json

        import torch
        from safetensors.torch import load_file
        from transformers import TrainerCallback

        from simple_ner.checkpoints import latest_checkpoint

        class InterruptFirstSave(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                raise InterruptedError("Simulated notebook interruption")

        def configuration(name):
            return TrainConfig(
                model_checkpoint=str(self.base),
                output_dir=self.root / name,
                max_length=6,
                train_limit=0,
                validation_limit=0,
                epochs=2,
                train_batch_size=2,
                eval_batch_size=2,
                device="cpu",
                checkpoint_steps=1,
            )

        splits = {"train": self.dataset, "validation": self.dataset}
        reference = train_model(configuration("reference"), splits)
        interrupted = self.root / "interrupted"
        with self.assertRaises(InterruptedError):
            train_model(
                configuration("interrupted"), splits, callbacks=(InterruptFirstSave(),)
            )
        checkpoint, state = latest_checkpoint(interrupted, "fp32")
        self.assertEqual(state["global_step"], 1)
        self.assertTrue((checkpoint / "optimizer.pt").is_file())
        self.assertTrue((checkpoint / "scheduler.pt").is_file())
        self.assertTrue((checkpoint / "rng_state.pth").is_file())
        self.assertFalse((interrupted / "run_complete.json").exists())

        # A later torn snapshot should never be selected.
        partial = interrupted / "checkpoints" / "checkpoint-2"
        partial.mkdir()
        (partial / "model.safetensors").write_bytes(b"partial")

        changed = {
            "train": self.dataset.select([1, 0, 2, 3]),
            "validation": self.dataset,
        }
        with self.assertRaisesRegex(
            ValueError, "ordered train/validation data changed"
        ):
            resume_training(interrupted, changed)

        resumed = resume_training(interrupted, splits)
        final_state = json.loads((interrupted / "trainer_state.json").read_text())
        original_state = json.loads(
            (reference.parent / "trainer_state.json").read_text()
        )
        self.assertEqual(final_state["global_step"], original_state["global_step"])
        self.assertEqual(final_state["global_step"], final_state["max_steps"])
        self.assertTrue((interrupted / "run_complete.json").exists())
        self.assertTrue(
            list((interrupted / "checkpoints").glob("interrupted-checkpoint-2-*"))
        )
        actual = load_file(str(resumed / "model.safetensors"))
        expected = load_file(str(reference / "model.safetensors"))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "already completed"):
            resume_training(interrupted, splits)

    def test_weighted_misc_checkpoint_resume(self):
        """Verify the optional objective in a real tiny CPU run and resume."""
        import json

        import torch
        from datasets import Dataset
        from safetensors.torch import load_file
        from transformers import TrainerCallback

        class InterruptFirstSave(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                raise InterruptedError("Simulated weighted training interruption")

        dataset = Dataset.from_dict(
            {
                "tokens": [
                    ["Apple", "in", "London"],
                    ["Tim", "Cook", "opened", "office"],
                    ["San", "Francisco", "hello"],
                    ["hello", "."],
                ],
                "ner_tags": [[7, 0, 5], [1, 2, 0, 0], [7, 8, 0], [0, 0]],
            }
        )
        splits = {"train": dataset, "validation": dataset}

        def configuration(name):
            return TrainConfig(
                model_checkpoint=str(self.base),
                output_dir=self.root / name,
                max_length=16,
                train_limit=0,
                validation_limit=0,
                epochs=2,
                train_batch_size=2,
                eval_batch_size=2,
                device="cpu",
                checkpoint_steps=1,
                misc_loss_weight=1.5,
            )

        reference = train_model(configuration("weighted_reference"), splits)
        interrupted = self.root / "weighted_interrupted"
        with self.assertRaises(InterruptedError):
            train_model(
                configuration("weighted_interrupted"),
                splits,
                callbacks=(InterruptFirstSave(),),
            )
        resumed = resume_training(interrupted, splits)
        for run in (reference, resumed):
            saved = json.loads((run / "ner_config.json").read_text())
            self.assertEqual(saved["misc_loss_weight"], 1.5)
            metadata = json.loads((run.parent / "run_config.json").read_text())
            self.assertEqual(metadata["config"]["misc_loss_weight"], 1.5)
            scores = json.loads((run.parent / "validation_metrics.json").read_text())
            self.assertTrue(torch.isfinite(torch.tensor(scores["eval_loss"])).item())
        expected = load_file(str(reference / "model.safetensors"))
        actual = load_file(str(resumed / "model.safetensors"))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)

    def test_resume_after_final_checkpoint_exports_best_without_training(self):
        """Recover when the final step was saved, but model export was interrupted."""
        import json
        from unittest.mock import patch

        from transformers import Trainer, TrainerCallback

        class InterruptFinalSave(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                if state.global_step == state.max_steps:
                    raise InterruptedError("Interrupted before final model export")

        output = self.root / "final_checkpoint"
        config = TrainConfig(
            model_checkpoint=str(self.base),
            output_dir=output,
            max_length=6,
            train_limit=0,
            validation_limit=0,
            epochs=1,
            train_batch_size=2,
            eval_batch_size=2,
            device="cpu",
            checkpoint_steps=1,
        )
        splits = {"train": self.dataset, "validation": self.dataset}
        with self.assertRaises(InterruptedError):
            train_model(config, splits, callbacks=(InterruptFinalSave(),))
        with patch.object(
            Trainer, "train", side_effect=AssertionError("Must not train again")
        ):
            model = resume_training(output, splits)
        self.assertTrue((model / "model.safetensors").is_file())
        state = json.loads((output / "run_complete.json").read_text())
        self.assertEqual(state["global_step"], state["resumed_from_step"])

    def test_focal_schedule_and_decoding(self):
        """Train the focal/scheduler path and exercise constrained full-word decoding."""
        from simple_ner.decoding import legal_transition

        output = self.root / "focal_schedule"
        saved = train_model(
            TrainConfig(
                model_checkpoint=str(self.base),
                output_dir=output,
                max_length=6,
                train_limit=0,
                validation_limit=0,
                epochs=2,
                train_batch_size=2,
                eval_batch_size=2,
                device="cpu",
                focal_gamma=2.0,
                scheduler="cosine",
                warmup_ratio=0.1,
                early_stopping_patience=1,
            ),
            {"train": self.dataset, "validation": self.dataset},
        )
        predictor = NERPredictor.load(saved, "cpu")
        words = self.dataset["tokens"][:]
        scores = predictor.predict_word_scores(words + [[]], batch_size=2)
        self.assertEqual([len(s) for s in scores], [len(w) for w in words] + [0])
        predictor.set_decoder("bio")
        for tags, confidences in predictor.predict_word_tags(words, batch_size=2):
            previous = None
            for tag in tags:
                self.assertTrue(legal_transition(previous, tag))
                previous = tag
            self.assertEqual(len(tags), len(confidences))

    def test_train_save_reload_evaluate_benchmark_and_compare(self):
        model_dir = train_model(
            TrainConfig(
                model_checkpoint=str(self.base),
                output_dir=self.root / "run",
                max_length=6,
                train_limit=0,
                validation_limit=0,
                epochs=1,
                train_batch_size=2,
                eval_batch_size=2,
                device="cpu",
            ),
            splits={"train": self.dataset, "validation": self.dataset},
        )
        self.assertTrue((model_dir / "model.safetensors").exists())
        self.assertTrue((model_dir / "ner_config.json").exists())
        predictor = NERPredictor.load(model_dir, "cpu")
        self.assertEqual(predictor.max_length, 6)
        words = self.dataset["tokens"][:]
        predictions = predictor.predict_word_tags(words + [[]], batch_size=2)
        self.assertEqual(
            [len(tags) for tags, _ in predictions], [len(w) for w in words] + [0]
        )
        self.assertEqual(
            predictions, predictor.predict_word_tags(words + [[]], batch_size=2)
        )
        text = "Apple opened an office in London."
        for entity in predictor.extract_entities(text):
            self.assertEqual(entity["text"], text[entity["start"] : entity["end"]])
        evaluation = evaluate_model(predictor, self.dataset, 2)
        diagnostics = analyze_model(predictor, self.dataset, 2, max_examples=1)
        self.assertEqual(diagnostics["metrics"], evaluation["metrics"])
        self.assertEqual(diagnostics["sentences"], evaluation["sentences"])
        self.assertEqual(evaluation["sentences"], 4)
        self.assertIn("ALL", evaluation["metrics"])
        perf = benchmark_modes(predictor, words, 2, 1)
        self.assertGreater(perf["runs"][0]["sentences_per_second"], 0)
        comparison = compare_models(
            predictor, self.dataset, 4, batch_size=2, repeatability_runs=2
        )
        self.assertEqual(comparison["sentences"], 4)
        self.assertTrue(comparison["repeatability"]["local_same_tags"])
        self.assertEqual(set(comparison["sample_indices"]), set(range(4)))
        with self.assertRaises(ValueError):
            train_model(TrainConfig(output_dir=self.root / "run", device="cpu"))


if __name__ == "__main__":
    unittest.main()
