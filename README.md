<p align="center"><img src="assets/railway.png" alt="A quiet coastal railway, illustrated in a Japanese travel-poster style" width="900"></p>

# Image classification with PyTorch

**SUTD AI Interest Group · 2 December 2026 · 3:30–6:00 pm**

Train a dense neural network and a VGG-16 CNN from scratch on CIFAR-10. Extend the supplied `NeuralNetworkModel` class with your own `DenseNet` and `VGG` child classes, then use the inherited helpers to train, evaluate and export them.

## Start in Google Colab

**Participants**

[![Open participant notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SUTD-AI-Interest-Group/Deep-Learning-Workshop/blob/main/participant_copy.ipynb)

1. Open the participant notebook and choose **File → Save a copy in Drive**.
2. Choose **Runtime → Change runtime type → T4 GPU**, if available.
3. Run the setup cells, then complete each marked exercise in order.
4. Save your notebook and download the exported model before the runtime disconnects.

The participant notebook intentionally stops at unfinished exercises. All display, augmentation, batching, validation, plotting, checkpoint and inference helpers are supplied. Basic Python familiarity is helpful. You do not need prior PyTorch experience. Internet access is needed for the first dataset download. Free Colab GPU availability and speed vary.

## Materials

| File | Purpose |
|---|---|
| [participant_copy.ipynb](participant_copy.ipynb) | Eleven guided exercises with complete helper functions |
| [neural_network_model.py](neural_network_model.py) | Reusable base class, also included in full inside the notebook |
| [requirements.txt](requirements.txt) | Local environment dependencies |
| [assets/](assets/) | Workshop illustrations and dataset visualisations |

## One parent, two child classes

```text
torch.nn.Module
└── NeuralNetworkModel       supplied utilities
    ├── DenseNet             fully connected baseline
    └── VGG                  VGG-16 CIFAR adaptation
```

Participants implement each child's `__init__()` and `forward()`. Call `super().__init__(...)`, assign layers to `self.network`, then return `self.network(x)` from `forward`. Call `model(x)` to use the network. **DenseNet is our workshop name for the fully connected baseline; it is not the DenseNet CNN architecture.**

The base class contains image display, augmentation, datasets/loaders, shape tracing, parameter counting, training, evaluation, plotting, scheduling, export/reload and prediction utilities. The notebook includes the complete class and runs without downloading a helper module. The `.py` file supports reuse outside notebooks.

After completing a child class:

```python
model = DenseNet(class_names=labels)
model.fit(train_loader, val_loader, epochs=6, lr=0.001, device=DEVICE)
model.acclossgraph()
result = model.evaluate(test_loader)  # After model choices are fixed.
path = model.export_model("artifacts/dense_baseline.pt")
restored, metadata = DenseNet.load_model(path, device=DEVICE)
```

`fit()` learns weights. PyTorch's `train()` and `eval()` still switch training/evaluation modes. Each `fit()` call starts fresh optimizer state and history; instantiate a new child to restart from random weights. Reload through the matching child class. A VGG checkpoint cannot be loaded as DenseNet.

## What we build

**Dense baseline with AlexNet-style classifier layers**

`Flatten → 3072 → 4096 → 4096 → 10`, with ReLU and dropout after both hidden layers. It has **29,409,290 trainable parameters**. This is a dense-only teaching model. Historical AlexNet is a CNN.

**VGG-16 CIFAR adaptation with batch normalisation**

Five convolution blocks with **2, 2, 3, 3, 3** convolutions and **64, 128, 256, 512, 512** channels. Each block ends in max pooling. A smaller classifier uses `512 → 512 → 512 → 10`. The model has **13 convolutional + 3 linear layers**, and **15,249,354 trainable parameters**. Batch normalisation follows each convolution. The classifier and input size differ from original ImageNet VGG-16.

Both networks start with random weights. Exactly these two models are trained. The final scheduler demonstration uses one scalar parameter and illustrative losses; it does not train another model.

## Data pipeline

This workshop is maintained by **[SUTD AI Interest Group](https://github.com/SUTD-AI-Interest-Group)**.

- Inspect shapes, pixels and labels, then display the first 25 training images.
- Use pixel scaling by **255**, without additional mean/std normalisation.
- Apply training augmentation: **±10° rotation**, horizontal flipping and **10% horizontal/vertical shifts**.
- Use an unstratified sklearn **70/30 split with seed 42**: 35,000 training and 15,000 validation images.
- Reserve the **10,000 official test images** for final evaluation.
- Demonstrate one-hot labels, then use integer `torch.long` class labels with `CrossEntropyLoss`.

The notebook downloads the unchanged official archive through a pinned [MIT Open Learning mirror](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) and retains torchvision’s original MD5 verification. Set `USE_DATASET_MIRROR = False` to use the Toronto server.

Training uses random augmentation. Validation and test use deterministic scaling only. The affine transform uses edge padding and bilinear interpolation.

## Runtime profiles

Set `PROFILE` near the top of the notebook.

| Profile | Train / validation images | Dense / VGG epochs | Use |
|---|---:|---:|---|
| `quick` | 5,000 / 2,000 | 3 / 3 | Short demonstration or constrained hardware |
| `workshop` | 35,000 / 15,000 | 6 / 10 | Default session run |
| `full` | 35,000 / 15,000 | 150 / 150 | Longer follow-up training |

Quick-mode subsets are chosen **after** the original full split. They are not full-data benchmarks. The workshop budgets differ between models, so they illustrate training behaviour rather than provide a controlled architecture comparison. Use matched budgets for follow-up comparisons. Epoch counts do not promise convergence or a particular accuracy.

Batch size defaults to 128. Reduce it to 64 or 32 if GPU memory runs out. `NUM_WORKERS = 0` is a portable notebook default. CPU training is supported, but VGG can take a long time. The notebook reports measured epoch durations.

## Curves, checkpoints and learning rate

`model.acclossgraph()` plots training/validation loss and accuracy from `model.history`. `model.plotLossAccGraph()` is an alias. Epoch metrics are weighted by the number of examples.

Each run saves a best-validation-loss `.pt` checkpoint, a CSV history and a graph under `artifacts/`. The trainer restores the best checkpoint at the end. The final notebook section explains `ReduceLROnPlateau`, which is already called **after validation once per epoch** during training. It monitors validation loss only.

| Setting | Quick / workshop | Full |
|---|---:|---:|
| factor | 0.5 | 0.1 |
| patience | 2 | 10 |
| absolute threshold | 0.0001 | 0.0001 |
| cooldown | 0 | 5 |
| min_lr | 0.000001 | 0 |

In PyTorch, patience 2 permits two bad epochs and reduces on the third. The final demonstration makes this distinction visible without another training run.

The inference checkpoint includes weights, child class, model name, classes, input shape and preprocessing metadata. It does not contain optimizer/scheduler state for exact training continuation. Keep your completed notebook, or the base module plus your child definitions, with the checkpoint. A reload check compares logits before and after saving. The class-based version uses checkpoint format 2; checkpoints from the earlier function-based notebook must be regenerated.

## Local use

Use Python 3.10 or later and a matched PyTorch/torchvision installation for your hardware. For a GPU install, follow the [official PyTorch selector](https://pytorch.org/get-started/locally/) first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

On Windows, activate with `.venv\Scripts\activate`. Open `participant_copy.ipynb`. Colab already includes PyTorch; the notebook installs only missing packages rather than replacing its CUDA build.

## Monthly workshop roadmap

| Month | Session |
|---|---|
| July | Spec-driven Development with AWS Kiro |
| August | Break |
| September | Model Context Protocol (MCP) Workshop |
| October | Computer Vision Workshop |
| November | AI Agents with CrewAI Workshop |
| December | Deep-Learning Workshop — final workshop of this series |

## References and credits

- [CIFAR-10 dataset and original technical report](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.
- [AlexNet paper](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html).
- [VGG paper](https://arxiv.org/abs/1409.1556).
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
- [PyTorch model classes and forward](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html).
- [PyTorch ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
- [Visual asset credits and generation prompts](assets/ASSET_CREDITS.md).

Dataset files and trained weights are not committed to this repository. The participant notebook contains exercise scaffolding and complete helpers, without fabricated training outputs.
