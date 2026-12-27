"""Find and load our own trained models (the cross-encoder and the LSTM for NER).

A model is taken from the local models/ folder if it is there (you trained
it yourself), otherwise from Hugging Face Hub, which downloads it once and
keeps it on disk.
"""

from functools import partial
from pathlib import Path

LOCAL_FOLDER = Path("models")
LSTM_FILE = "model.pt"

# Hugging Face Hub names, e.g. "our-team/resumind-cross-encoder".
# None means not uploaded yet. Only put names here that our team owns.
HUB_NAMES = {"cross_encoder": None, "bilstm_crf": None}

# Loaded models, so each one is loaded only once.
_MODELS = {}


def find_model(name):
    """Local folder of the model, else its Hub name, else None."""
    folder = LOCAL_FOLDER / name
    if (folder / "config.json").exists() or (folder / LSTM_FILE).exists():
        return str(folder)
    return HUB_NAMES[name]


def load_trained_model(name, loader):
    """(tokenizer, model) on the GPU if there is one, or None if the model is nowhere.

    loader is the function that loads this kind of model from a folder or Hub name.
    """
    if name in _MODELS:
        return _MODELS[name]

    source = find_model(name)
    if source is None:
        return None

    # Imported here so that `import resumind` (and CI) does not need torch.
    import torch

    tokenizer, model = loader(source)
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    _MODELS[name] = (tokenizer, model)
    return _MODELS[name]


def load_ner_predictor():
    """The LSTM as a function text -> entities, or None if the model is nowhere.

    It also finds a name below the first line (see parsing/top_names.py).

    It stays on the CPU, where it is about 4 times faster than on our GPU
    (it reads one word at a time).
    """
    if "bilstm_crf" in _MODELS:
        return _MODELS["bilstm_crf"]

    source = find_model("bilstm_crf")
    if source is None:
        return None

    from resumind.parsing.bilstm_crf import load_model, predict_entities
    from resumind.parsing.top_names import find_with_top_names

    path = Path(source) / LSTM_FILE
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(source, LSTM_FILE)
    find_entities = partial(predict_entities, model=load_model(path))
    _MODELS["bilstm_crf"] = partial(find_with_top_names, find_entities=find_entities)
    return _MODELS["bilstm_crf"]
