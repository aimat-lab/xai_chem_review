"""Loading of the pre-trained models that are shipped with the tutorials.

The weights live in the ``weights`` folder of this package. Every model consists of a ``<name>.pt`` file (a
PyTorch ``state_dict``) and a ``<name>.json`` file that records how the model was trained (epochs, training
time, library versions and a fingerprint of the train/test split it was trained on).
"""
import hashlib
import inspect
import json
import warnings
from typing import Optional, Sequence

import torch

from xai_chem_review.utils import PATH

WEIGHTS_PATH = PATH / 'weights'


def split_fingerprint(train_indices: Sequence[int], test_indices: Sequence[int]) -> str:
    """
    Returns a short fingerprint of a train/test split, given as the two lists of molecule indices.
    Two splits have the same fingerprint only if both lists are identical (including their order).

    :param train_indices: The indices of the training molecules.
    :param test_indices: The indices of the test molecules.
    :returns: A 16 character hexadecimal string.
    """
    payload = json.dumps([[int(i) for i in train_indices], [int(i) for i in test_indices]])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _plain(value):
    """Returns (True, value) if the value consists only of plain numbers, strings and lists/dicts of those."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True, value
    if isinstance(value, (list, tuple)):
        items = [_plain(v) for v in value]
        return all(ok for ok, _ in items), [v for _, v in items]
    if isinstance(value, dict):
        items = {str(k): _plain(v) for k, v in value.items()}
        return all(ok for ok, _ in items.values()), {k: v for k, (_, v) in items.items()}
    return False, None


def model_settings(model: torch.nn.Module) -> dict:
    """
    Returns the settings a model was created with (layer sizes, learning rate, ...) as plain values, so that
    they can be stored next to the weights and compared later. Uses the Lightning hyperparameters if the model
    saved them, otherwise the constructor arguments that the model keeps as attributes.
    """
    values = dict(getattr(model, 'hparams', None) or {})
    if not values:
        for name in inspect.signature(type(model).__init__).parameters:
            if name not in ('self', 'args', 'kwargs') and hasattr(model, name):
                values[name] = getattr(model, name)
    plain = {}
    for key, value in values.items():
        ok, converted = _plain(value)
        if ok:
            plain[key] = converted
    return plain


def _differences(current: dict, expected: dict) -> list:
    return [f'{key}: {current[key]!r} (yours) instead of {expected[key]!r} (pre-trained)'
            for key in current if key in expected and current[key] != expected[key]]


def _settings_error(name: str, differences: list) -> RuntimeError:
    return RuntimeError(
        f"The settings differ from those of the pre-trained model '{name}': " + '; '.join(differences) +
        '. Pre-trained weights only match the original settings. To use your own settings, turn on '
        'the optional training cell above (set its TRAIN_..._FROM_SCRATCH switch to True) and train the model yourself.'
    )


def check_config(name: str, **config) -> None:
    """
    Checks the given notebook settings against the ones the pre-trained model ``name`` was trained with and
    raises an error that points to the training cell if any of them differs.
    """
    expected = load_meta(name).get('config', {})
    current = {key: _plain(value)[1] for key, value in config.items()}
    differences = _differences(current, expected)
    if differences:
        raise _settings_error(name, differences)


def load_meta(name: str) -> dict:
    """
    Returns the training record (the ``.json`` file) that belongs to the pre-trained model ``name``.
    For the members of an ensemble, ``name`` may be ``'<ensemble>/<member>'``: the record of the whole
    ensemble is returned.

    :param name: The name of the pre-trained model, for example ``'tutorial3_gnn'``.
    """
    meta_path = WEIGHTS_PATH / f'{name.split("/")[0]}.json'
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No training record found for the pre-trained model '{name}' (expected {meta_path}). "
            f'Is the xai_chem_review package up to date?'
        )
    with open(meta_path) as file:
        return json.load(file)


def load_pretrained(model: torch.nn.Module,
                    name: str,
                    train_indices: Optional[Sequence[int]] = None,
                    test_indices: Optional[Sequence[int]] = None,
                    ) -> torch.nn.Module:
    """
    Loads the weights of the pre-trained model ``name`` into ``model`` and switches the model to evaluation
    mode. The model has to be built with the same architecture the weights were trained for.

    If the train/test split of the notebook is passed as well, it is compared with the split the weights
    were trained with. A mismatch means that molecules of the notebook's test set may have been part of the
    training data, so a warning is issued.

    :param model: The freshly created model to load the weights into.
    :param name: The name of the pre-trained model, for example ``'tutorial3_gnn'``.
    :param train_indices: The training indices of the notebook's split (optional).
    :param test_indices: The test indices of the notebook's split (optional).
    :returns: The same model, now holding the pre-trained weights.
    """
    weights_path = WEIGHTS_PATH / f'{name}.pt'
    if not weights_path.exists():
        raise FileNotFoundError(
            f"No pre-trained weights found for '{name}' (expected {weights_path}). "
            f'Is the xai_chem_review package up to date? You can also train the model yourself by '
            f'turning on the optional training cell (set its TRAIN_..._FROM_SCRATCH switch to True).'
        )

    expected_settings = load_meta(name).get('settings')
    if expected_settings:
        differences = _differences(model_settings(model), expected_settings)
        if differences:
            raise _settings_error(name, differences)

    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    try:
        model.load_state_dict(state)
    except RuntimeError as error:
        first_line = str(error).strip().splitlines()[0]
        raise RuntimeError(
            f"The pre-trained weights '{name}' do not fit this model, most likely because its architecture "
            f'was changed (for example in an exercise). Pre-trained weights only work with the original '
            f'architecture. To use a modified model, turn on the optional '
            f'training cell above (set its TRAIN_..._FROM_SCRATCH switch to True) and train it yourself.\nDetails: {first_line}'
        ) from error

    if train_indices is not None and test_indices is not None:
        expected = load_meta(name).get('split_fingerprint')
        if expected is not None and expected != split_fingerprint(train_indices, test_indices):
            warnings.warn(
                f"The train/test split of this notebook differs from the one the pre-trained model '{name}' "
                f'was trained with. Molecules of your test set may have been part of its training data, so '
                f'results on the test set are not reliable. Use the original split code, or '
                f'turn on the optional training cell (TRAIN_..._FROM_SCRATCH = True) and train a model on your split.'
            )

    model.eval()
    return model
