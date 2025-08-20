from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from .transforms import get_transforms

def make_dataloaders(train_dir: Path, val_dir: Path, test_dir: Path, image_size: int,
                     batch_size: int, num_workers: int, mixup_cutmix):
    train_tfms, val_tfms = get_transforms(image_size)

    train_ds = datasets.ImageFolder(str(train_dir), transform=lambda img: train_tfms(image=img)['image'])
    val_ds   = datasets.ImageFolder(str(val_dir), transform=lambda img: val_tfms(image=img)['image'])
    test_ds  = datasets.ImageFolder(str(test_dir), transform=lambda img: val_tfms(image=img)['image'])

    class_names = train_ds.classes

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, class_names
