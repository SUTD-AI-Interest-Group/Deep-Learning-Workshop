"""Shared CIFAR-10 workshop utilities. Subclass this module to define a network."""
from pathlib import Path
import math
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF, InterpolationMode
from sklearn.metrics import confusion_matrix, classification_report


class NeuralNetworkModel(nn.Module):
    """A PyTorch model plus the utilities used in this CIFAR-10 workshop.

    Children implement __init__ and forward. Use fit() to learn weights.
    nn.Module.train(mode) and eval() retain their normal PyTorch behaviour.
    """
    CLASS_NAMES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
    model_name = 'base'

    def __init__(self, class_names=None, artifact_dir='artifacts'):
        super().__init__()
        self.class_names = list(self.CLASS_NAMES if class_names is None else class_names)
        self.num_classes = len(self.class_names)
        self.artifact_dir = Path(artifact_dir)
        self.history = {}
        self.run_config = {}
        self.best_epoch = None
        self.best_val_loss = None

    def forward(self, x):
        raise NotImplementedError('Implement forward(self, x) in the child class.')

    @property
    def device(self):
        return next(self.parameters()).device

    @staticmethod
    def choose_device():
        return torch.device('cuda' if torch.cuda.is_available() else
                            'mps' if torch.backends.mps.is_available() else 'cpu')

    @staticmethod
    def seed_everything(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    @staticmethod
    def load_cifar10(root='data', use_mirror=True):
        """Download the official archive; torchvision verifies its original MD5."""
        old_url = datasets.CIFAR10.url
        mirror = ('https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/'
                  'resolve/a48007227f9e2cd0af96175f4afb5ac4965e261b/'
                  'cifar-10-python.tar.gz')
        datasets.CIFAR10.url = mirror if use_mirror else 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
        try:
            return (datasets.CIFAR10(root=root, train=True, download=True),
                    datasets.CIFAR10(root=root, train=False, download=True))
        finally:
            datasets.CIFAR10.url = old_url

    @classmethod
    def imageLoader(cls, images, targets=None, class_names=None, n=25,
                    cols=5, title='Images'):
        """Display raw NHWC arrays or CHW/NCHW tensors in [0, 1]."""
        class_names = cls.CLASS_NAMES if class_names is None else class_names
        images = images.detach().cpu().numpy() if torch.is_tensor(images) else np.asarray(images)
        if images.ndim == 3:
            images = images[None]
        if images.shape[1] in (1, 3) and images.shape[-1] not in (1, 3):
            images = np.transpose(images, (0, 2, 3, 1))
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        if targets is not None:
            targets = np.asarray(targets).reshape(-1)
        n = min(n, len(images))
        if n < 1 or cols < 1:
            raise ValueError('Provide at least one image and one column.')
        fig, axes = plt.subplots(math.ceil(n / cols), cols,
                                 figsize=(cols * 1.65, math.ceil(n / cols) * 1.8), squeeze=False)
        for i, ax in enumerate(axes.flat):
            ax.axis('off')
            if i < n:
                im = images[i]
                ax.imshow(im.astype(np.uint8) if im.dtype == np.uint8 else np.clip(im, 0, 1))
                if targets is not None:
                    ax.set_title(class_names[int(targets[i])], fontsize=10)
        fig.suptitle(title, fontsize=15)
        fig.tight_layout()
        plt.show()
        return fig

    class WorkshopAugment:
        """Rotate ±10°, shift by up to 10%, flip horizontally with p=0.5."""
        def __call__(self, image):
            x = TF.to_tensor(image)
            _, height, width = x.shape
            angle, shift, scale, shear = transforms.RandomAffine.get_params(
                degrees=[-10, 10], translate=[0.1, 0.1], scale_ranges=None,
                shears=None, img_size=[width, height])
            pad = 8
            x = TF.pad(x, [pad, pad, pad, pad], padding_mode='edge')
            x = TF.affine(x, angle=angle, translate=shift, scale=scale, shear=shear,
                          interpolation=InterpolationMode.BILINEAR)
            x = TF.crop(x, pad, pad, height, width)
            if torch.rand(()) < 0.5:
                x = TF.hflip(x)
            return x.clamp(0, 1)

    class CIFARArrayDataset(Dataset):
        def __init__(self, images, targets, transform):
            self.images, self.targets, self.transform = images, targets, transform

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, index):
            image = Image.fromarray(self.images[index])
            return self.transform(image), int(self.targets[index])

    @classmethod
    def make_transforms(cls):
        return cls.WorkshopAugment(), transforms.ToTensor()

    @classmethod
    def make_loaders(cls, X_train, y_train, X_test, y_test, train_indices, val_indices,
                     batch_size=128, train_limit=None, val_limit=None,
                     num_workers=0, seed=42, device=None):
        train_transform, eval_transform = cls.make_transforms()
        train_ids = train_indices[:train_limit] if train_limit is not None else train_indices
        val_ids = val_indices[:val_limit] if val_limit is not None else val_indices
        train_set = Subset(cls.CIFARArrayDataset(X_train, y_train, train_transform), train_ids)
        val_set = Subset(cls.CIFARArrayDataset(X_train, y_train, eval_transform), val_ids)
        test_set = cls.CIFARArrayDataset(X_test, y_test, eval_transform)
        device = cls.choose_device() if device is None else torch.device(device)
        kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == 'cuda')
        generator = torch.Generator().manual_seed(seed)
        return (DataLoader(train_set, shuffle=True, generator=generator, **kwargs),
                DataLoader(val_set, shuffle=False, **kwargs),
                DataLoader(test_set, shuffle=False, **kwargs))

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def trace_shapes(self):
        """Run two dummy images through leaf layers without changing BN statistics."""
        was_training = self.training
        rows, handles = [], []

        def record(layer, inputs, output):
            rows.append({'layer': layer.__class__.__name__, 'output': tuple(output.shape),
                         'parameters': sum(p.numel() for p in layer.parameters(recurse=False))})

        try:
            self.eval()
            for layer in self.modules():
                if layer is not self and not list(layer.children()):
                    handles.append(layer.register_forward_hook(record))
            logits = self(torch.zeros(2, 3, 32, 32, device=self.device))
            assert logits.shape == (2, self.num_classes)
        finally:
            for handle in handles:
                handle.remove()
            self.train(was_training)
        return pd.DataFrame(rows)

    def train_one_epoch(self, loader, optimizer, criterion):
        self.train()
        total_loss, correct, seen = 0.0, 0, 0
        for images, targets in loader:
            images, targets = images.to(self.device), targets.to(self.device)
            optimizer.zero_grad(set_to_none=True)
            logits = self(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            batch_n = targets.size(0)
            total_loss += loss.item() * batch_n
            correct += (logits.argmax(dim=1) == targets).sum().item()
            seen += batch_n
        if not seen:
            raise ValueError('Training loader is empty.')
        return total_loss / seen, correct / seen

    @torch.no_grad()
    def evaluate(self, loader, criterion=None, return_predictions=False):
        criterion = nn.CrossEntropyLoss() if criterion is None else criterion
        was_training = self.training
        total_loss, correct, seen = 0.0, 0, 0
        all_targets, all_predictions = [], []
        try:
            self.eval()
            for images, targets in loader:
                images, targets = images.to(self.device), targets.to(self.device)
                logits = self(images)
                loss = criterion(logits, targets)
                predictions = logits.argmax(dim=1)
                batch_n = targets.size(0)
                total_loss += loss.item() * batch_n
                correct += (predictions == targets).sum().item()
                seen += batch_n
                if return_predictions:
                    all_targets.extend(targets.cpu().tolist())
                    all_predictions.extend(predictions.cpu().tolist())
        finally:
            self.train(was_training)
        if not seen:
            raise ValueError('Evaluation loader is empty.')
        result = {'loss': total_loss / seen, 'accuracy': correct / seen}
        if return_predictions:
            result.update(targets=np.array(all_targets), predictions=np.array(all_predictions))
        return result

    @staticmethod
    def make_scheduler(optimizer, profile='workshop'):
        long_run = profile == 'full'
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.1 if long_run else 0.5,
            patience=10 if long_run else 2, threshold=1e-4, threshold_mode='abs',
            cooldown=5 if long_run else 0, min_lr=0.0 if long_run else 1e-6)

    def fit(self, train_loader, val_loader, epochs, lr=1e-3, device=None,
            profile='workshop', use_scheduler=True, run_config=None):
        """Train this model, log metrics and restore its best validation checkpoint.

        Each call creates a fresh Adam optimizer and history. To restart from
        scratch, instantiate a new child model before calling fit().
        """
        if epochs < 1:
            raise ValueError('epochs must be at least 1.')
        self.to(self.choose_device() if device is None else device)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        scheduler = self.make_scheduler(optimizer, profile) if use_scheduler else None
        self.history = {k: [] for k in ['loss', 'accuracy', 'val_loss', 'val_accuracy', 'lr', 'lr_next', 'seconds']}
        self.run_config = dict(run_config or {})
        self.run_config.update(profile=profile, epochs=epochs, lr=lr,
                               batch_size=train_loader.batch_size, scheduler=use_scheduler)
        self.best_val_loss, self.best_epoch = float('inf'), None
        best_path = self.artifact_dir / f'{self.model_name}_best.pt'
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            lr_used = optimizer.param_groups[0]['lr']
            train_loss, train_acc = self.train_one_epoch(train_loader, optimizer, criterion)
            val = self.evaluate(val_loader, criterion)
            if not math.isfinite(train_loss) or not math.isfinite(val['loss']):
                raise ValueError('Non-finite loss: inspect the data and learning rate.')
            if scheduler is not None:
                scheduler.step(val['loss'])
            elapsed = time.perf_counter() - start
            values = [train_loss, train_acc, val['loss'], val['accuracy'], lr_used,
                      optimizer.param_groups[0]['lr'], elapsed]
            for key, value in zip(self.history, values):
                self.history[key].append(float(value))
            if val['loss'] < self.best_val_loss:
                self.best_val_loss, self.best_epoch = val['loss'], epoch
                self.export_model(best_path)
            print(f'{type(self).__name__} | {epoch:02d}/{epochs} | loss {train_loss:.4f} / {val["loss"]:.4f} '
                  f'| acc {train_acc:.1%} / {val["accuracy"]:.1%} | lr {lr_used:.2g} | {elapsed:.1f}s')
            pd.DataFrame(self.history).to_csv(self.artifact_dir / f'{self.model_name}_history.csv', index=False)
        best = torch.load(best_path, map_location='cpu', weights_only=True)
        self.load_state_dict(best['model_state_dict'])
        self.eval()
        print(f'Restored epoch {self.best_epoch} with validation loss {self.best_val_loss:.4f}')
        return self.history

    def acclossgraph(self, history=None, title=None, save_path=None):
        history = self.history if history is None else history
        if not history or not history.get('loss'):
            raise ValueError('Run fit() before plotting a history.')
        epochs = np.arange(1, len(history['loss']) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(epochs, history['loss'], label='Training')
        axes[0].plot(epochs, history['val_loss'], label='Validation')
        axes[0].set(title='Cross-entropy loss', xlabel='Epoch', ylabel='Loss')
        axes[1].plot(epochs, np.asarray(history['accuracy']) * 100, label='Training')
        axes[1].plot(epochs, np.asarray(history['val_accuracy']) * 100, label='Validation')
        axes[1].set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy (%)', ylim=(0, 100))
        for ax in axes:
            ax.legend(frameon=False)
            ax.grid(alpha=0.2)
        fig.suptitle(title or type(self).__name__)
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=160, bbox_inches='tight')
        plt.show()
        return fig

    plotLossAccGraph = acclossgraph

    def export_model(self, path=None):
        path = Path(path) if path is not None else self.artifact_dir / f'{self.model_name}.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'format_version': 2, 'model_class': type(self).__name__, 'model_name': self.model_name,
            'model_state_dict': {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
            'classes': list(self.class_names), 'input_shape': [3, 32, 32],
            'preprocessing': {'scale': 'divide_by_255', 'mean_std_normalization': False},
            'torch_version': str(torch.__version__), 'config': dict(self.run_config),
            'best_epoch': self.best_epoch, 'best_val_loss': self.best_val_loss,
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_model(cls, path, device=None):
        """Use the matching child: DenseNet.load_model(path) or VGG.load_model(path)."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint.get('format_version') != 2 or checkpoint.get('model_class') != cls.__name__:
            raise ValueError(f'Checkpoint belongs to {checkpoint.get("model_class")}; use that child class to load it.')
        model = cls(class_names=checkpoint['classes'], artifact_dir=Path(path).parent)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.run_config = checkpoint['config']
        model.best_epoch = checkpoint['best_epoch']
        model.best_val_loss = checkpoint['best_val_loss']
        return model.to(cls.choose_device() if device is None else device).eval(), checkpoint

    @torch.inference_mode()
    def predict_image(self, image, top_k=3):
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                image = opened.convert('RGB')
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = image.convert('RGB').resize((32, 32), Image.Resampling.BILINEAR)
        x = TF.to_tensor(image).unsqueeze(0).to(self.device)
        was_training = self.training
        try:
            self.eval()
            probabilities = self(x).softmax(dim=1)[0].cpu()
        finally:
            self.train(was_training)
        top = probabilities.topk(min(top_k, self.num_classes))
        return pd.DataFrame({'class': [self.class_names[i] for i in top.indices.tolist()],
                             'probability': top.values.tolist()})

    def classification_report(self, result, save_path=None):
        cm = confusion_matrix(result['targets'], result['predictions'], labels=np.arange(self.num_classes))
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(self.num_classes), labels=self.class_names, rotation=45, ha='right')
        ax.set_yticks(range(self.num_classes), labels=self.class_names)
        ax.set(xlabel='Predicted class', ylabel='True class', title=f'{type(self).__name__}: test confusion matrix')
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8,
                        color='white' if cm[i, j] > cm.max() / 2 else '#183C4A')
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=160)
        plt.show()
        print(classification_report(result['targets'], result['predictions'],
                                    labels=range(self.num_classes), target_names=self.class_names, zero_division=0))
        return fig
