"""The original base model repo was removed from HuggingFace (issue #5)."""
import glob
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
REMOVED = "decapoda-research"


def test_no_references_to_removed_base_model():
    files = [ROOT / "train.py", ROOT / "utils" / "model_utils.py"]
    files += [pathlib.Path(p) for p in glob.glob(str(ROOT / "models/weights/*/adapter_config.json"))]
    assert files
    for f in files:
        assert REMOVED not in f.read_text(), f
