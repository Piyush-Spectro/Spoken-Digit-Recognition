"""ResNet-18 with one input channel and ten output classes."""
import torch.nn as nn
from torchvision.models import resnet18

from src.common import get_device


def get_resnet18_model(num_classes=10, in_channels=1, device=None):
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device if device is not None else get_device())
