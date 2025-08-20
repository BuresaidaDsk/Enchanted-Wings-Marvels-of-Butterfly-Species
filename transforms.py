import albumentations as A
from albumentations.pytorch import ToTensorV2

# Strong but safe augmentations for butterflies (pose/background variance)
def get_transforms(image_size: int):
    train_tfms = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0, value=(124, 116, 104)),
        A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=25, border_mode=0, p=0.7),
        A.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.2, hue=0.02, p=0.7),
        A.RandomFog(p=0.05),
        A.CoarseDropout(max_holes=1, max_height=int(0.15*image_size), max_width=int(0.15*image_size), p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    val_tfms = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0, value=(124, 116, 104)),
        A.CenterCrop(height=image_size, width=image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    return train_tfms, val_tfms
