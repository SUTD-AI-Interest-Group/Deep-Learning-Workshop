"""Loading and prediction support for the Streamlit workshop app."""
from io import BytesIO
from pathlib import Path
import warnings

from PIL import Image, ImageOps

from inference_models import MODEL_CLASSES
from neural_network_model import NeuralNetworkModel


def load_model_upload(contents, filename):
    checkpoint = NeuralNetworkModel.read_checkpoint(
        BytesIO(contents), file_format=Path(filename).suffix)
    model_class = MODEL_CLASSES.get(checkpoint.get('model_class'))
    if model_class is None:
        raise ValueError('Choose a workshop DenseNet or VGG export.')
    model, _ = model_class.from_checkpoint(checkpoint, device='cpu')
    return model


def load_image_upload(contents):
    if len(contents) > 10 * 1024**2:
        raise ValueError('Choose an image smaller than 10 MB.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(BytesIO(contents)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError('Choose an image smaller than 20 megapixels.')
            return ImageOps.exif_transpose(image).convert('RGB')
