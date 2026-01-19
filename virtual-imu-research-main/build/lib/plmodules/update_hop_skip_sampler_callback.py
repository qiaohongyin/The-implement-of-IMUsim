from lightning.pytorch import Callback
import logging


from ..data.hop_skip_sampler import HopSkipSampler

logger = logging.getLogger(__name__)

class ScheduledUpdateHopSkipSamplerCallback(Callback):
    def __init__(
            self, 
            train_loader: HopSkipSampler,
            val_loader: HopSkipSampler,
            epochs: list[int],
            num_hops: list[int],
            num_nodes: list[int],
        ):
        """
        Args:
            train_loader: `HopSkipSampler` for training
            val_loader: `HopSkipSampler` for validation
            epochs: list of epochs to update the parameters
            num_hops: list of `n_hop` to update
            num_nodes: list of `min_nodes_per_hop` to update
        """
        assert len(epochs) == len(num_hops) == len(num_nodes)

        super().__init__()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.num_hops = num_hops
        self.num_nodes = num_nodes


    def on_validation_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if epoch in self.epochs:
            idx = self.epochs.index(epoch)
            n_hop = self.num_hops[idx]
            min_nodes_per_hop = self.num_nodes[idx]

            self.train_loader.update_nhop(n_hop)
            self.train_loader.update_min_nodes_per_hop(min_nodes_per_hop)

            self.val_loader.update_nhop(n_hop)
            self.val_loader.update_min_nodes_per_hop(min_nodes_per_hop)

            logger.info(f"Update n_hop to {n_hop} and min_nodes_per_hop to {min_nodes_per_hop}")
        
        pl_module.log("HopSkipSampler/n_hop", self.train_loader.n_hop)
        pl_module.log("HopSkipSampler/min_nodes_per_hop", self.train_loader.current_min_nodes_per_hop)

