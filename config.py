from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # Paths
    data_dir: Path = Path('data')
    train_dir: Path = data_dir / 'train'
    val_dir: Path = data_dir / 'val'
    test_dir: Path = data_dir / 'test'
    out_dir: Path = Path('outputs')

    # Training
    image_size: int = 300                # EfficientNet-B3 default 300
    batch_size: int = 32
    num_workers: int = 4
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.2             # set 0 to disable
    cutmix_alpha: float = 0.2            # set 0 to disable

    # Early stopping / scheduling
    early_stop_patience: int = 7
    cosine_t0: int = 10                  # CosineAnnealingWarmRestarts T_0

    # Model
    model_name: str = 'efficientnet_b3'  # torchvision name
    pretrained: bool = True
    dropout: float = 0.3

    # Misc
    seed: int = 42
    amp: bool = True                     # mixed precision

    def ensure(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        (self.out_dir / 'figures').mkdir(parents=True, exist_ok=True)
        (self.out_dir / 'logs').mkdir(parents=True, exist_ok=True)
        return self
