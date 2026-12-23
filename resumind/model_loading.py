"""Find and load our own trained models (the cross-encoder and the NER model).

A model is taken from the local models/ folder if it is there (you trained
it yourself), otherwise from Hugging Face Hub, which downloads it once and
keeps it on disk.
"""

from pathlib import Path

LOCAL_FOLDER = Path("models")

# Hugging Face Hub names, e.g. "our-team/resumind-cross-encoder".
# None means not uploaded yet. Only put names here that our team owns.
HUB_NAMES = {"cross_encoder": None, "ner": None}

# Loaded (tokenizer, model) pairs, so each model is loaded only once.
_MODELS = {}


def find_model(name):
    """Local folder of the model, else its Hub name, else None."""
    folder = LOCAL_FOLDER / name
    if (folder / "config.json").exists():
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
