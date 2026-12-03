from torch import nn
from torchvision import models, transforms


def preprocess(size, training=False, photometric=False):
    operations = [transforms.Resize((size, size), antialias=True)]
    if training:
        operations += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    if photometric:
        operations.append(transforms.RandomApply([
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomAutocontrast(p=0.20),
        ], p=0.8))
    operations += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(operations)


def model_for(pretrained):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model
