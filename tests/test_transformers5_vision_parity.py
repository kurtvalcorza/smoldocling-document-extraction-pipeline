"""transformers 5.x loads keep the transformers 4.57.6 vision arithmetic: the Idefics3VisionEmbeddings
position-id formula and the PIL image-processor backend. No network and no weights: a tiny randomly
initialised Idefics3 model and the committed processor files of the pinned snapshot."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from smoldocling_document_extraction_pipeline.pipeline import (  # noqa: E402
    DEFAULT_WEIGHTS_DIR,
    load_processor,
    restore_legacy_vision_positions,
)

GRID = 32  # the pinned checkpoint: 512-px tiles, 16-px patches


def _tiny_model():
    from transformers import Idefics3Config, Idefics3ForConditionalGeneration

    config = Idefics3Config(
        vision_config={
            "image_size": GRID * 16, "patch_size": 16, "hidden_size": 8, "intermediate_size": 16,
            "num_hidden_layers": 1, "num_attention_heads": 2,
        },
        text_config={
            "model_type": "llama", "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 64,
        },
        scale_factor=2,
    )
    torch.manual_seed(0)
    return Idefics3ForConditionalGeneration(config).eval()


def _position_ids_fed(embeddings):
    """Run the embeddings on one full 32x32 patch grid and return the ids given to its position embedding."""
    seen = []
    hook = embeddings.position_embedding.register_forward_hook
    handle = hook(lambda _m, args, _out: seen.append(args[0].clone()))
    try:
        pixel_values = torch.zeros(1, 3, GRID * 16, GRID * 16)
        mask = torch.ones(1, GRID, GRID, dtype=torch.bool)
        with torch.no_grad():
            embeddings(pixel_values=pixel_values, patch_attention_mask=mask)
    finally:
        handle.remove()
    return seen[0][0]


def test_loaded_model_uses_the_4576_position_id_formula():
    model = _tiny_model()
    restore_legacy_vision_positions(model)
    ids = _position_ids_fed(model.model.vision_model.embeddings)
    buckets = [0, 0, *range(1, GRID - 1)]  # 4.57.6: patches 0 and 1 share bucket 0; bucket 31 is never used
    expected = torch.tensor([row * GRID + col for row in buckets for col in buckets])
    assert torch.equal(ids.cpu(), expected)
    assert len(set(ids.tolist())) == 961


def test_position_override_is_bound_on_the_instance_not_the_class():
    from transformers.models.idefics3.modeling_idefics3 import Idefics3VisionEmbeddings

    class_forward = Idefics3VisionEmbeddings.forward
    patched, untouched = _tiny_model(), _tiny_model()
    restore_legacy_vision_positions(patched)
    assert Idefics3VisionEmbeddings.forward is class_forward
    assert "forward" not in vars(untouched.model.vision_model.embeddings)


def test_position_override_refuses_an_unexpected_model_layout():
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("transformers 4.x runs the 4.57.6 formula natively; nothing is bound")
    with pytest.raises(RuntimeError, match="Idefics3VisionEmbeddings"):
        restore_legacy_vision_positions(torch.nn.Linear(2, 2))


def test_processor_uses_the_pil_image_backend():
    processor = load_processor(DEFAULT_WEIGHTS_DIR, trust_remote_code=False, local_files_only=True)
    image_processor = type(processor.image_processor)
    assert image_processor.__name__ in {"Idefics3ImageProcessorPil", "Idefics3ImageProcessor"}
    assert "TorchvisionBackend" not in [base.__name__ for base in image_processor.__mro__]


def test_from_pretrained_applies_both_restores(monkeypatch, tmp_path):
    """The one load path must call load_processor and restore_legacy_vision_positions (review F3 on PR
    #18): without this, removing either call would only fail the notebook-parity tests, which a
    regeneration hides."""
    import types

    from smoldocling_document_extraction_pipeline import pipeline as module

    calls = []
    model = _tiny_model()
    tokenizer = types.SimpleNamespace(convert_tokens_to_ids=lambda token: 1, pad_token_id=0)

    def fake_processor(location, **common):
        calls.append(("load_processor", common.get("trust_remote_code")))
        return types.SimpleNamespace(tokenizer=tokenizer)

    def fake_restore(loaded):
        calls.append(("restore_legacy_vision_positions", loaded is model))
        return True

    monkeypatch.setattr(module, "load_processor", fake_processor)
    monkeypatch.setattr(module, "restore_legacy_vision_positions", fake_restore)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: model)
    module.SmolDoclingPipeline.from_pretrained(device="cpu", weights_dir=tmp_path, allow_download=True)
    assert calls == [("load_processor", False), ("restore_legacy_vision_positions", True)]
