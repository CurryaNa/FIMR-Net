"""Optional focal classification loss for the conventional YOLO Detect head."""

import json
from functools import partial

import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import v8DetectionLoss


def focal_bce(logits, targets, *, gamma, alpha):
    """Return unreduced focal BCE on the framework's soft assignment targets."""
    logits, targets = logits.float(), targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = logits.sigmoid()
    pt = targets * probability + (1 - targets) * (1 - probability)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    return bce * alpha_t * (1 - pt).pow(gamma)


class FocalDetectionTrainer(DetectionTrainer):
    def __init__(self, *args, focal_gamma, focal_alpha, **kwargs):
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        super().__init__(*args, **kwargs)

    def set_model_attributes(self):
        # Ultralytics calls this after moving the model to its training device
        # and before constructing the EMA copy used for validation.
        super().set_model_attributes()
        criterion = self.model.init_criterion()
        if type(criterion) is not v8DetectionLoss:
            raise ValueError("Focal loss requires a conventional YOLO Detect head")
        criterion.bce = partial(focal_bce, gamma=self.focal_gamma, alpha=self.focal_alpha)
        self.model.criterion = criterion
        (self.save_dir / "loss_config.json").write_text(
            json.dumps({"classification": "focal", "gamma": self.focal_gamma, "alpha": self.focal_alpha}, indent=2)
            + "\n", encoding="utf-8"
        )
