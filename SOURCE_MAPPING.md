# Source-to-workshop mapping

Source: [AngKS/Deep-Learning-CA1/cifar10.ipynb](https://github.com/AngKS/Deep-Learning-CA1/blob/master/cifar10.ipynb), inspected 2 December 2026. Cell numbers below are zero-based in that source snapshot.

| Source cells | Original behaviour | Workshop behaviour |
|---|---|---|
| 1 | TensorFlow imports and GPU check; disables SSL verification | PyTorch imports/device check; standard SSL verification remains enabled |
| 3–4 | Keras CIFAR-10 loader and four shape prints | Same arrays and initial label shapes via torchvision |
| 6–9 | Class names, raw pixel/label inspection, flatten labels | Same sequence, with a bounded pixel display |
| 10 | First 25 images on a 5 × 5 grid | `imageLoader()` displays the same first 25 images |
| 12 | `rotation_range=10`, flip, width/height shifts 0.1 | Same augmentation ranges, applied lazily to training images |
| 12 | `dataGen.fit(X_train)` with no featurewise statistics enabled | No equivalent fit is needed |
| 13–14 | Divide images by 255 | Float32 `ToTensor()` scaling, without added mean/std normalisation |
| 15–16 | One-hot encode 10 classes | One-hot demonstration followed by integer labels for PyTorch cross-entropy |
| 18 | 30% validation, random_state 42, no stratification | Identical index membership via sklearn |
| 19 | `plotLossAccGraph` | Complete `acclossgraph`, plus original-name alias |
| 21–33 | Several experimental CNNs | Exactly two models requested by the organiser |
| 24,29,33 | Batch 1,024 and 150 epochs | Batch 128 by default; quick/workshop/full profiles; full uses 150 epochs |
| 30 | Keras ReduceLROnPlateau | PyTorch scheduler with explicit absolute threshold; full profile preserves numerical settings |
| 34–35 | Save model, then evaluate an inconsistent variable name | Save a validation-selected state_dict checkpoint; reload and evaluate the correct model |

## Necessary framework differences

- PyTorch models receive NCHW tensors, while the source Keras models use NHWC.
- `CrossEntropyLoss` receives raw logits and integer labels. The final model layers do not include softmax.
- Affine interpolation, transform ordering and random sampling differ. The ranges are preserved, but augmented images are not pixel-identical. Edge padding approximates the source's nearest-edge fill. Rotation and shifts are sampled anew on each training access.
- The source's augmentation generator is configured before scaling, but transformations happen later during `.flow()`. Our lazy training transform likewise operates on scaled float tensors.
- PyTorch reduces LR when bad-epoch count exceeds patience. Keras's exact patience behaviour is different. This is explained with a deterministic demonstration.

## Model choices

The organiser confirmed a **fully connected baseline with AlexNet-style dense layers**. It is not historical AlexNet. We use two 4,096-unit hidden layers with ReLU and 0.5 dropout.

The VGG model preserves the 2/2/3/3/3 convolution pattern and three linear layers. It is adapted to 32 × 32 input, adds BatchNorm2d after every convolution, and uses a smaller 512/512/10 classifier. Both models initialise from scratch.

## Workshop additions

Class-balance checks, augmentation previews, loader shape assertions, model shape tracing, sample-weighted metrics, validation-based checkpointing, confusion matrices, per-class metrics, export metadata and reload verification make the workshop easier to teach and debug. Quick mode is explicitly labelled as a subset run.

## Download reliability

A pinned MIT Open Learning mirror serves the unchanged official archive, checked against the original MD5 `c58f30108f718f92721af3b95e74349a`. The notebook can switch back to the Toronto URL. This changes transport only, not images, labels, ordering or split membership.
