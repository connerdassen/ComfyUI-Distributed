"""These tests require neither llama.cpp nor ComfyUI."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


def _load():
    path = Path(__file__).resolve().parents[1] / "nodes" / "prompt.py"
    spec = importlib.util.spec_from_file_location("distributed_test_prompt", path)
    module = importlib.util.module_from_spec(spec)
    api = SimpleNamespace(io=SimpleNamespace(ComfyNode=object))
    with patch.dict(sys.modules, {"comfy_api.v0_0_2": api}):
        spec.loader.exec_module(module)
    return module


prompt = _load()


def test_configurable_fields_and_square_reference_resolution():
    raw = '<think>plan</think>\n\x60\x60\x60json\n{"message":"café", "shape":"3:2"}\n\x60\x60\x60'
    assert prompt._fields(raw, "message", "shape", 0.25, 16) == ("café", "plan", 624, 416, 512)


@pytest.mark.parametrize("ratio", ["", "invalid", "0:1", "1:1000000"])
def test_missing_or_unreasonable_ratio_falls_back_to_square(ratio):
    response = '{"prompt":"cat","ratio":"' + ratio + '"}'
    assert prompt._fields(response, "prompt", "ratio", 1, 16) == ("cat", "", 1024, 1024, 1024)


def test_plain_text_and_missing_answer():
    assert prompt._fields(" Hello ", "prompt", "ratio", 1, 16)[0:2] == ("Hello", "")
    with pytest.raises(ValueError, match="Empty prompt"):
        prompt._fields("plan</think>", "prompt", "ratio", 1, 16)
    with pytest.raises(ValueError, match="invalid prompt JSON"):
        prompt._fields('{"prompt":"no closing quote', "prompt", "ratio", 1, 16)


class Model:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.reset = Mock()
        self.tokenize = Mock(return_value=[1, 2])
        self.n_ctx = Mock(return_value=100)
        self.calls = []
        self.closed = 0

    def create_completion(self, text, max_tokens, stream, present_penalty):
        self.calls.append((text, max_tokens, present_penalty))
        assert stream
        try:
            for word in next(self.chunks):
                yield {"choices": [{"text": word}]}
        finally:
            self.closed += 1


def generate(model, thinking=True, cap=-1, check=lambda: None):
    return prompt._generate(model, "system", "test", thinking, cap, 7,
                            {"presence_penalty": 1.5, "extra": True}, check, Mock())


def test_capped_plan_resets_state_and_obeys_total_budget():
    model = Model([["1", "2", "3"], ["answer"]])
    assert generate(model, cap=2) == "12\n</think>\n\nanswer"
    assert model.reset.call_count == model.closed == 2
    assert model.calls[1][0].endswith("12\n</think>\n\n")
    assert [call[1:] for call in model.calls] == [(7, 1.5), (5, 1.5)]


def test_natural_plan_and_no_planning():
    assert generate(Model([["plan", "</think>", "answer"]])) == "plan</think>answer"
    assert generate(Model([["answer"]]), thinking=False) == "answer"
    with pytest.raises(ValueError, match="No answer"):
        generate(Model([["plan"]]))


def test_cancel_closes_stream():
    model = Model([["hello", "world"]])
    with pytest.raises(InterruptedError):
        generate(model, check=Mock(side_effect=[None, InterruptedError()]))
    assert model.closed == 1
