"""Runtime architectures matching the participant notebook exports."""
from pathlib import Path
import sys

from torch import nn

# Reuse the workshop's base class when the app is launched from this subdirectory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural_network_model import NeuralNetworkModel


class DenseNet(NeuralNetworkModel):
    """Fully connected baseline; unrelated to the DenseNet CNN architecture."""
    model_name = "dense_baseline"

    def __init__(self, class_names=None, artifact_dir="artifacts"):
        super().__init__(class_names=class_names, artifact_dir=artifact_dir)
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 4096), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(4096, 4096), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(4096, self.num_classes),
        )

    def forward(self, x):
        return self.network(x)


class VGG(NeuralNetworkModel):
    """VGG-16 adapted to CIFAR-10, with batch normalisation."""
    model_name = "vgg16_cifar"

    def __init__(self, class_names=None, artifact_dir="artifacts"):
        super().__init__(class_names=class_names, artifact_dir=artifact_dir)
        layers = []
        in_channels = 3
        for out_channels, repetitions in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
            for _ in range(repetitions):
                layers.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                ])
                in_channels = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.extend([
            nn.Flatten(),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, self.num_classes),
        ])
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


MODEL_CLASSES = {"DenseNet": DenseNet, "VGG": VGG}
