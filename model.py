import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

def build_model(num_classes: int, dropout: float = 0.3, pretrained: bool = True):
    weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b3(weights=weights)
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_feats, num_classes)
    )
    return model
