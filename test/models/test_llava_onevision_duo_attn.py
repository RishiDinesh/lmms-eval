import importlib.util
import types

import numpy as np
import pytest
import torch

TRANSFORMERS_AVAILABLE = importlib.util.find_spec("transformers") is not None
DECORD_AVAILABLE = importlib.util.find_spec("decord") is not None

pytestmark = pytest.mark.skipif(not (TRANSFORMERS_AVAILABLE and DECORD_AVAILABLE), reason="requires transformers and decord")

from lmms_eval.models.simple import llava_onevision_duo_attn as duo_model_module


class _FakeInnerModel:
    def __init__(self):
        self.config = types.SimpleNamespace(model_type="llava_onevision")
        self.dtype = torch.float16


def _fake_llava_hf_init(self, **kwargs):
    self.super_init_kwargs = kwargs
    self._model = _FakeInnerModel()
    self._config = self._model.config
    self._tokenizer = types.SimpleNamespace(eos_token_id=0, chat_template=None)
    self._image_processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(padding_side="left"))
    self._device = torch.device("cpu")
    self.max_frames_num = kwargs["max_frames_num"]
    self.batch_size_per_gpu = int(kwargs["batch_size"])
    self.chat_template = kwargs["chat_template"]
    self.use_cache = kwargs["use_cache"]
    self.accelerator = types.SimpleNamespace(
        is_main_process=True,
        is_local_main_process=True,
        unwrap_model=lambda model: model,
    )
    self._rank = 0
    self._world_size = 1


def test_model_init_applies_duo_attention_and_forces_eager(tmp_path, monkeypatch):
    attn_dir = tmp_path / "demo_exp"
    attn_dir.mkdir()
    (attn_dir / "full_attention_heads.tsv").write_text("0.1\t0.9\n")
    (attn_dir / "config.json").write_text('{"sink_size": 64, "recent_size": 256}')

    calls = {}

    def fake_load_attn_pattern(path):
        calls["load_path"] = path
        return np.array([[0.1, 0.9]], dtype=float), 64, 256

    def fake_sparsify_attention_heads(full_attention_heads, threshold=None, sparsity=None):
        calls["threshold"] = threshold
        calls["sparsity"] = sparsity
        return full_attention_heads, 0.5

    def fake_enable_duo_attention_eval(model, full_attention_heads, sink_size, recent_size):
        calls["enable"] = (model, full_attention_heads.copy(), sink_size, recent_size)

    monkeypatch.setattr(duo_model_module.LlavaHf, "__init__", _fake_llava_hf_init)
    monkeypatch.setattr(
        duo_model_module,
        "import_duo_attention_tools",
        lambda: (
            fake_enable_duo_attention_eval,
            fake_load_attn_pattern,
            fake_sparsify_attention_heads,
        ),
    )

    model = duo_model_module.LlavaOnevisionDuoAttn(
        pretrained="demo",
        device="cpu",
        attn_load_dir=str(attn_dir / "full_attention_heads.tsv"),
        sparsity=0.5,
        threshold=0.9,
        decoding_simulation_length=50,
    )

    assert model.attn_dir == attn_dir.resolve()
    assert model.super_init_kwargs["attn_implementation"] == "eager"
    assert calls["load_path"] == str(attn_dir.resolve())
    assert calls["threshold"] == 0.9
    assert calls["sparsity"] == 0.5
    assert calls["enable"][0] is model.model
    assert calls["enable"][2:] == (64, 256)
    assert model.actual_sparsity == 0.5
    assert model.decoding_simulation_length == 50
