# Facilitator notes

**SUTD AI Interest Group · 2 December 2026 · 3:30–6:00 pm**

The instructor guide contains every code solution. The participant notebook has 11 exercises. Run all cells in sequence; all helper functions are already complete. The slide deck includes speaker notes. This document is a compact running order.

## Before participants arrive

Open the participant Colab button from the README. Save a copy to Drive, select a GPU and run the environment and dataset cells. Check internet access and dataset download speed. Keep the instructor guide open for live demonstrations. Download a copy of the notebooks in case Colab access is interrupted.

Choose the runtime profile based on the first epoch duration. The default `workshop` uses the complete 35,000 / 15,000 split and trains the dense model for 6 epochs, VGG for 10. If time is limited, use `quick` (5,000 / 2,000, 3 epochs each). Rebuild the model and loaders after changing the profile. Do not promise a target accuracy.

## Running order

| Time | Slides / notebook | Teaching prompt and expected result |
|---|---|---|
| 3:30–3:40 | Slides 1–4 | Introduce SUTD AI and the confirmed July–December roadmap. Explain the take-home classifier. |
| 3:40–4:00 | Slides 5–7, then a quick preview of 9, 14, 18 | Define supervised learning and deep learning. Show that 32 × 32 × 3 = 3,072 values represent an image. |
| 4:00–4:25 | Slides 8–13, exercises 01–05 | Load CIFAR-10; inspect shapes, pixels and labels; show 25 images; split; inspect a batch. |
| 4:25–4:45 | Slides 14–17 and 24–27, exercises 06, 08, 09 | Write the dense model, explain the training loop and start the first run. |
| 4:45–5:10 | Slides 18–23, exercise 07 | Explain local filters, padding, pooling and batch norm. Write VGG-16 and inspect the shape trace. |
| 5:10–5:35 | Slides 28–30, exercise 10 | Start VGG training. Discuss the actual curves and overfitting while it runs. |
| 5:35–5:50 | Slides 33–34, notebook sections 07–09 | Select by validation loss, test once, export, reload and predict. |
| 5:50–6:00 | Slides 31–32 and 35, exercise 11 | Demonstrate ReduceLROnPlateau, then take questions. |

The topic slides are in reference order. The live sequence above deliberately revisits the loss/training slides before starting the dense model, and returns to the scheduler at the end. The notebook already integrates the scheduler into training so the late explanation does not require a third model run.

## Exercise answer checkpoints

1. **Load:** images `(50000,32,32,3)` and `(10000,32,32,3)`; initial label views `(50000,1)` and `(10000,1)`.
2. **Inspect:** uint8 pixels in 0–255; first five training labels `[6,9,9,4,1]`; flatten to 1-D.
3. **Visualise:** a 5 × 5 image grid, with 5,000 official training images per class.
4. **Split:** sklearn `train_test_split(..., test_size=0.3, random_state=42)` without stratification. Result 35,000 train / 15,000 validation; disjoint indices.
5. **Batch:** `[B,3,32,32]` float32 images and `[B]` int64 labels. Values in [0,1].
6. **Dense:** flatten, Linear(3072,4096), ReLU, Dropout(.5), Linear(4096,4096), ReLU, Dropout(.5), Linear(4096,10). No final softmax.
7. **VGG:** 13 convolutions in blocks 2/2/3/3/3, channel widths 64/128/256/512/512, max pool after each block, 3 linear layers. Final output `[B,10]`.
8. **Training:** zero gradients, forward pass, loss, backward pass, optimizer step. Multiply batch loss by batch size before aggregation.
9. **Dense run:** Adam lr=0.001; best validation checkpoint, CSV history and accuracy/loss figure written.
10. **VGG run:** independent randomly initialised model and optimizer, same split and preprocessing, own checkpoint and curves. Move the dense model to CPU and delete its optimizer before VGG to free memory.
11. **Scheduler:** losses `[1,.9,.9,.9,.9,.88]`, factor .5, patience 2. The rate halves after epoch 5. There is no third trained model.

## Explanations to emphasise

**AlexNet naming:** The first model is a dense-only teaching baseline inspired by AlexNet's classifier. Historical AlexNet has convolutions. The second model is a CIFAR adaptation of VGG-16 with batch normalisation and a smaller head, not the unchanged ImageNet architecture.

**Loss versus accuracy:** Cross-entropy measures how much probability mass the model gives the correct class. Accuracy counts correct winning classes. Loss can improve even when accuracy stays constant.

**Batch normalisation versus input scaling:** Input scaling divides pixels by 255. Batch normalisation operates on intermediate activations, has learned scale/shift parameters, and behaves differently in training and evaluation.

**Validation versus test:** Validation supports model choice and LR decisions. Test is a final report after choices are fixed. Choosing the best model based on test accuracy leaks information from the test set.

**Curves:** Training uses augmentation and dropout, validation does not. A higher validation accuracy early on is therefore possible. Slide 29's example curves are labelled illustrative and must not be presented as measured results.

**Scheduler timing:** It runs after validation every epoch. Explaining it at the end of the session does not mean calling it once after training. The best validation model is restored for export and inference.

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| First exercise stops `Run all` | Expected in the participant copy. Fill the marked cell, then rerun it. |
| `NameError` | An earlier cell was skipped, or the runtime reset. Run setup and dependency cells first. |
| GPU not available | Select a GPU runtime if offered; otherwise use quick mode or demonstrate a few batches on CPU. |
| CUDA out of memory | Reduce batch size to 64 or 32. Move the completed dense model to CPU and delete its optimizer/scheduler. Restart if stale models remain. |
| `Expected Long` for labels | Use integer `torch.long` labels, not one-hot float labels. |
| Matrix shape mismatch | Inspect `trace_shapes()`. Dense input is 3,072; VGG flatten output is 512. |
| Wrong channels | PyTorch expects `[B,C,H,W]`, not `[B,H,W,C]`. |
| BatchNorm error with one value per channel | Use a batch of at least 2 when training or tracing; inference uses `eval()`. The supplied defaults avoid singleton training batches. |
| Loss does not fall | Check labels, scaling, optimizer parameters, zero_grad/backward/step, then LR. A short run need not converge. |
| Network/dataset failure | Retry the download using the checksum-verified mirror option if provided. Do not disable SSL verification. |
| Checkpoint is missing | Training has not completed its first validation epoch. Run the training cell before reload. |

## Reporting results

Record the model name, profile, split sizes, batch size, epochs, learning rate and scheduler settings. Report the actual test score only after the run completes. The materials do not supply fabricated target accuracy or completed full-training outputs.
