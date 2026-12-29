"""Optional training-only MISC weighting for token classification."""

from typing import Any

from .config import require_positive
from .labels import IGNORE_INDEX, LABELS


def misc_class_weights(misc_weight: float) -> tuple[float, ...]:
    """Assign a shared relative loss weight to both MISC BIO classes."""
    require_positive("misc_loss_weight", misc_weight)
    if misc_weight < 1.0:
        raise ValueError("misc_loss_weight must be at least 1.0.")
    return tuple(
        float(misc_weight) if label in {"B-MISC", "I-MISC"} else 1.0 for label in LABELS
    )


def weighted_misc_loss(logits: Any, labels: Any, misc_weight: float) -> Any:
    """Compute weighted mean cross-entropy over supervised word positions.

    The denominator is the sum of gold-class weights. Special tokens,
    padding and non-first subtokens use IGNORE_INDEX and contribute zero.
    FP32 loss calculation keeps the operation stable during AMP training.
    """
    from torch.nn import functional

    if logits.shape[:-1] != labels.shape or logits.shape[-1] != len(LABELS):
        raise ValueError("Unexpected token-classification logits or labels shape.")
    flat_logits = logits.float().reshape(-1, len(LABELS))
    flat_labels = labels.reshape(-1)
    weights = flat_logits.new_tensor(misc_class_weights(misc_weight))
    valid = flat_labels.ne(IGNORE_INDEX)
    # Replace ignored indices before looking up weights; they remain masked.
    safe_labels = flat_labels.masked_fill(~valid, 0)
    denominator = (weights[safe_labels] * valid).sum().clamp_min(1.0)
    numerator = functional.cross_entropy(
        flat_logits,
        flat_labels,
        weight=weights,
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    return numerator / denominator


def focal_loss(logits: Any, labels: Any, gamma: float) -> Any:
    """Compute masked multiclass focal loss in FP32; gamma=0 reduces to CE."""
    import math

    from torch.nn import functional

    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be nonnegative and finite.")
    if logits.shape[:-1] != labels.shape or logits.shape[-1] != len(LABELS):
        raise ValueError("Unexpected token-classification logits or labels shape.")
    flat_labels = labels.reshape(-1)
    ce = functional.cross_entropy(
        logits.float().reshape(-1, len(LABELS)),
        flat_labels,
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    valid = flat_labels.ne(IGNORE_INDEX)
    # -expm1(-CE) is more stable than 1-exp(-CE) at small losses.
    modulation = (-(-ce).expm1()).clamp_min(1e-12).pow(gamma)
    return (modulation * ce * valid).sum() / valid.sum().clamp_min(1)


def misc_weighted_trainer() -> type:
    """Load a Trainer subclass lazily so CLI help needs no ML dependencies."""
    from transformers import Trainer

    class MiscWeightedTrainer(Trainer):
        """Use weighted loss for optimization, standard loss for evaluation."""

        def __init__(self, *args: Any, misc_loss_weight: float, **kwargs: Any):
            """Store validated loss settings and configure standard scaling."""
            misc_class_weights(misc_loss_weight)
            self.misc_loss_weight = misc_loss_weight
            super().__init__(*args, **kwargs)
            # The custom loss is already normalized over supervised weights.
            # Do not forward Trainer's item-count normalization to the model.
            self.model_accepts_loss_kwargs = False

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            """Apply weighting only on the training path."""
            if not model.training:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            labels = inputs["labels"]
            model_inputs = {
                key: value for key, value in inputs.items() if key != "labels"
            }
            outputs = model(**model_inputs)
            loss = weighted_misc_loss(outputs.logits, labels, self.misc_loss_weight)
            return (loss, outputs) if return_outputs else loss

    return MiscWeightedTrainer


def focal_trainer() -> type:
    """Apply focal loss during training while keeping ordinary evaluation loss."""
    from transformers import Trainer

    class FocalTrainer(Trainer):
        """Trainer with a masked, normalized multiclass objective."""

        def __init__(self, *args: Any, focal_gamma: float, **kwargs: Any):
            """Store the focal parameter independently of Trainer arguments."""
            self.focal_gamma = focal_gamma
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            """Leave evaluation comparable to standard cross-entropy runs."""
            if not model.training:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
            loss = focal_loss(outputs.logits, inputs["labels"], self.focal_gamma)
            return (loss, outputs) if return_outputs else loss

    return FocalTrainer
