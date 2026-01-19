from lightning.pytorch import Trainer
from lightning.pytorch.core import LightningModule
from lightning.pytorch.callbacks import ModelCheckpoint
from schedulefree import AdamWScheduleFree

from typing import Literal


class SchedulerFreeModelCheckpoint(ModelCheckpoint):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        opts = trainer.optimizers
        if not isinstance(opts, list):
            opts = [opts]

        # save current train/eval state so that we can restore them
        states = []
        for opt in opts:
            if isinstance(opt, AdamWScheduleFree):
                # probe optimizer state by checking the train state of the first parameter group
                is_train_mode = opt.param_groups[0]["train_mode"]
                if is_train_mode:
                    opt.eval()
            else:
                is_train_mode = None
            states.append(is_train_mode)

        super()._save_checkpoint(trainer, filepath)

        # restore previous state
        for (opt, wasintrainmode) in zip(opts, states):
            if isinstance(opt, AdamWScheduleFree):
                if wasintrainmode:
                    opt.train()



class SchedulerFreeLightningModule(LightningModule):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def configure_optimizers(self):
        weight_decay = self.weight_decay if hasattr(self, "weight_decay") else 0.0
        optimizer = AdamWScheduleFree(self.parameters(), lr=1e-3, weight_decay=weight_decay)
        return optimizer
    
    def set_optimizer_state(self, state: Literal["train", "eval"]) -> None:
        opts = self.optimizers()
        if not isinstance(opts, list):
            opts = [opts]

        for opt in opts:
            if isinstance(opt, AdamWScheduleFree):
                if state == "train":
                    opt.train()
                elif state == "eval":
                    opt.eval()
                else:
                    raise ValueError(f"Unknown train state {state}")

    def on_train_epoch_start(self):
        self.set_optimizer_state("train")

    def on_validation_epoch_start(self):
        self.set_optimizer_state("eval")

    def on_test_epoch_start(self):
        self.set_optimizer_state("eval")

    def on_predict_start(self):
        self.set_optimizer_state("eval")

    def on_fit_start(self):
        self.set_optimizer_state("train")
        