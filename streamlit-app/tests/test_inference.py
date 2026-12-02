from io import BytesIO
from pathlib import Path
import json
import sys

import h5py
import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import load_image_upload, load_model_upload
from inference_models import DenseNet, VGG
from neural_network_model import NeuralNetworkModel

torch.set_num_threads(2)


@pytest.fixture(scope='module', params=[DenseNet, VGG], ids=['dense', 'vgg'])
def exported(request, tmp_path_factory):
    model_class = request.param
    torch.manual_seed(42)
    model = model_class()
    expected_count = 29_409_290 if model_class is DenseNet else 15_249_354
    assert model.parameter_count() == expected_count
    # Exercise learned parameters and BatchNorm buffers before testing serialization.
    x = torch.rand(2, 3, 32, 32)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([1, 7]))
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    model.best_epoch, model.best_val_loss = 1, float(loss.detach())
    model.run_config = {'profile': 'test', 'lr': 0.001}
    directory = tmp_path_factory.mktemp(model_class.__name__)
    paths = {suffix: model.export_model(directory / f'{model.model_name}{suffix}')
             for suffix in ['.pt', '.h5']}
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (48, 64, 3), dtype=np.uint8))
    image.save(directory / 'sample.png')
    return model, paths, image


@pytest.mark.parametrize('suffix', ['.pt', '.h5'])
def test_export_upload_preserves_predictions_and_buffers(exported, suffix):
    original, paths, image = exported
    restored = load_model_upload(paths[suffix].read_bytes(), paths[suffix].name)
    assert not restored.training
    assert restored.device.type == 'cpu'
    assert restored.class_names == original.class_names
    assert restored.run_config == original.run_config
    assert restored.best_epoch == original.best_epoch
    for name, tensor in original.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name]), name
    expected = original.predict_image(image, top_k=10)
    actual = restored.predict_image(image, top_k=10)
    assert actual['class'].tolist() == expected['class'].tolist()
    np.testing.assert_allclose(actual['probability'], expected['probability'], rtol=0, atol=1e-7)
    assert actual['probability'].sum() == pytest.approx(1.0)
    if suffix == '.h5':
        with h5py.File(paths[suffix], 'r') as h5:
            assert 'workshop_metadata' in h5.attrs


def test_reload_child_rejects_other_architecture(exported):
    model, paths, _ = exported
    wrong = VGG if isinstance(model, DenseNet) else DenseNet
    with pytest.raises(ValueError, match='use that child class'):
        wrong.load_model(paths['.pt'], device='cpu')


def test_invalid_metadata_and_weights_are_rejected(tmp_path):
    model = VGG()
    path = model.export_model(tmp_path / 'model.pt')
    payload = NeuralNetworkModel.read_checkpoint(path)
    payload['input_shape'] = [3, 224, 224]
    with pytest.raises(ValueError, match='input'):
        VGG.from_checkpoint(payload, device='cpu')
    payload['input_shape'] = [3, 32, 32]
    name = next(iter(payload['model_state_dict']))
    payload['model_state_dict'][name].view(-1)[0] = float('nan')
    with pytest.raises(ValueError, match='Non-finite'):
        VGG.from_checkpoint(payload, device='cpu')
    payload['model_state_dict'][name] = torch.zeros(1)
    with pytest.raises(ValueError, match='shape or dtype'):
        VGG.from_checkpoint(payload, device='cpu')


def test_hdf5_external_links_are_rejected(tmp_path):
    path = tmp_path / 'external.h5'
    metadata = dict(format_version=2, model_class='VGG', model_name='vgg16_cifar',
                    classes=list(NeuralNetworkModel.CLASS_NAMES), input_shape=[3, 32, 32],
                    preprocessing={'scale': 'divide_by_255', 'mean_std_normalization': False})
    with h5py.File(path, 'w') as h5:
        h5.attrs['workshop_metadata'] = json.dumps(metadata)
        group = h5.create_group('model_state_dict')
        group['weight'] = h5py.ExternalLink('other.h5', '/weight')
    with pytest.raises(ValueError, match='embedded'):
        NeuralNetworkModel.read_checkpoint(path)


def test_image_conversion_and_corrupt_uploads():
    image = Image.new('L', (48, 64), 128)
    stream = BytesIO()
    image.save(stream, format='PNG')
    rgb = load_image_upload(stream.getvalue())
    assert rgb.mode == 'RGB'
    processed = NeuralNetworkModel.prepare_image(rgb)
    assert processed.size == (32, 32)
    np.testing.assert_array_equal(np.asarray(processed), np.full((32, 32, 3), 128))
    with pytest.raises(Exception):
        load_image_upload(b'not an image')
    with pytest.raises(Exception):
        load_model_upload(b'not a checkpoint', 'broken.pt')


def test_streamlit_starts_without_weights():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'streamlit_app.py')).run(timeout=30)
    assert not app.exception
    assert len(app.get('file_uploader')) == 2
    assert app.button[0].disabled
