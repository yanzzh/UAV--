"""Backward-compatible entry point for stage-1 router training."""

from stage1_routing.train_router import GNNTrainer, GNNTrainingConfig


if __name__ == "__main__":
    trainer = GNNTrainer(GNNTrainingConfig())
    trainer.train()
