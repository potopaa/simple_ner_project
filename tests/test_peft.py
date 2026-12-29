"""Real tiny local LoRA training, checkpoint restoration and merged export."""

import json
import unittest

import test_integration as fixtures

from simple_ner.config import TrainConfig
from simple_ner.inference import NERPredictor
from simple_ner.training import resume_training, train_model


class PeftTests(unittest.TestCase):
    """Run under the optional PEFT environment before expensive adapter runs."""

    @classmethod
    def setUpClass(cls):
        """Reuse the tiny real Transformer fixture without inheriting its tests."""
        fixtures.IntegrationTests.setUpClass.__func__(cls)

    def test_lora_training_resume_and_merged_model(self):
        """A complete checkpoint can be resumed and exported without adapter API."""
        from transformers import TrainerCallback

        class Interrupt(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                raise InterruptedError("Simulated interrupted adapter training")

        output = self.root / "lora"
        config = TrainConfig(
            model_checkpoint=str(self.base),
            output_dir=output,
            max_length=16,
            train_limit=0,
            validation_limit=0,
            epochs=2,
            train_batch_size=2,
            eval_batch_size=2,
            device="cpu",
            checkpoint_steps=1,
            lora_rank=2,
            lora_alpha=4,
        )
        splits = {"train": self.dataset, "validation": self.dataset}
        with self.assertRaises(InterruptedError):
            train_model(config, splits, callbacks=(Interrupt(),))
        checkpoint = output / "checkpoints/checkpoint-1"
        self.assertTrue((checkpoint / "adapter_model.safetensors").is_file())
        self.assertTrue((checkpoint / "checkpoint_complete.json").is_file())
        model = resume_training(output, splits)
        self.assertTrue((model / "model.safetensors").is_file())
        self.assertFalse((model / "adapter_config.json").exists())
        manifest = json.loads((model / "ner_config.json").read_text())
        self.assertLess(
            manifest["parameter_counts"]["trainable"],
            manifest["parameter_counts"]["total"],
        )
        predictor = NERPredictor.load(model, "cpu")
        self.assertEqual(len(predictor.predict_word_tags([["Apple"]])), 1)
