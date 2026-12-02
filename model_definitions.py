"""Architectures for reloading workshop inference checkpoints."""
from torch import nn

def build_dense_alexnet():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 4096),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(4096, 10),
    )

def build_vgg16_cifar():
    layers = []
    in_channels = 3
    for out_channels, repeats in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
        for _ in range(repeats):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(512, 10),
    )

MODEL_BUILDERS = {"dense_alexnet": build_dense_alexnet, "vgg16_cifar": build_vgg16_cifar}
