"""Registered V3 DistributedCollector: transfer options in the public schema and forwarded to the runtime.

Runs without a ComfyUI checkout by loading nodes/v3.py against a recording
stand-in for comfy_api's io module. tests/test_v3_migration.py covers the same
boundary against the real framework when COMFYUI_SOURCE_ROOT is set.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_v3_transfer_testpkg"
PER_GPU_OUTPUT_NAMES = ("master", "worker_1", "worker_2")


class _Field:
    def __init__(self, kind, id=None, **kwargs):
        self.kind = kind
        self.id = id
        self.kwargs = kwargs


def _io_type(kind):
    return types.SimpleNamespace(
        Input=lambda id, **kw: _Field(kind, id, **kw),
        Output=lambda id=None, **kw: _Field(kind, id, **kw),
    )


def _fake_io():
    io = types.ModuleType("io")

    class ComfyNode:
        pass

    io.ComfyNode = ComfyNode
    io.Schema = lambda **kw: types.SimpleNamespace(**kw)
    io.NodeOutput = lambda *values, **kw: ("NodeOutput", values, kw)
    io.NumberDisplay = types.SimpleNamespace(number="number")
    io.Hidden = types.SimpleNamespace(unique_id="unique_id", extra_pnginfo="extra_pnginfo")
    for name in ("Int", "Float", "String", "Boolean", "Combo", "Image", "Audio",
                 "AnyType", "Model", "Conditioning", "Vae"):
        setattr(io, name, _io_type(name))
    return io


@pytest.fixture
def v3(monkeypatch):
    calls = []

    class CollectorRuntime:
        participant_images_for_run = {}

        def __init__(self):
            self.participant_images = {}

        def run(self, **kwargs):
            calls.append(kwargs)
            self.participant_images = dict(self.participant_images_for_run)
            return (kwargs["images"], kwargs["audio"])

    class ExecutionBlocker:
        def __init__(self, message):
            self.message = message

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    for name in [n for n in sys.modules if n == PKG or n.startswith(PKG + ".")]:
        monkeypatch.delitem(sys.modules, name)
    module(PKG, __path__=[])
    module(f"{PKG}.nodes", __path__=[str(ROOT / "nodes")])
    module(f"{PKG}.utils", __path__=[])
    module(f"{PKG}.nodes.utilities")
    module(f"{PKG}.nodes.prompt", DistributedGGUFGenerate=object, DistributedPromptFields=object)
    module(f"{PKG}.nodes.distributed_upscale", UltimateSDUpscaleDistributed=object)
    module(f"{PKG}.nodes.collector", DistributedCollectorNode=CollectorRuntime,
           PER_GPU_OUTPUT_NAMES=PER_GPU_OUTPUT_NAMES)
    module(f"{PKG}.nodes.image_list", DistributedImageListStart=object, DistributedImageListEnd=object,
           DistributedImageListGetValue=object)
    module("comfy", __path__=[])
    module("comfy.samplers", KSampler=types.SimpleNamespace(SAMPLERS=["euler"], SCHEDULERS=["normal"]))
    module("comfy_api", __path__=[])
    module("comfy_api.v0_0_2", io=_fake_io())
    module("comfy_execution", __path__=[])
    module("comfy_execution.graph_utils", ExecutionBlocker=ExecutionBlocker)

    codec_spec = importlib.util.spec_from_file_location(f"{PKG}.utils.transfer_codec", ROOT / "utils" / "transfer_codec.py")
    codec = importlib.util.module_from_spec(codec_spec)
    monkeypatch.setitem(sys.modules, f"{PKG}.utils.transfer_codec", codec)
    codec_spec.loader.exec_module(codec)

    spec = importlib.util.spec_from_file_location(f"{PKG}.nodes.v3", ROOT / "nodes" / "v3.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{PKG}.nodes.v3", mod)
    spec.loader.exec_module(mod)
    mod._TestRuntime = CollectorRuntime
    return mod, codec, calls


def test_scalar_schemas_correspond_by_index_and_name(v3):
    mod, _, _ = v3
    pack = mod.DistributedPackValues.define_schema()
    unpack = mod.DistributedUnpackValues.define_schema()
    expected = [(f"{prefix}_{i}", kind)
                for prefix, kind in (("string", "String"), ("int", "Int"),
                                     ("float", "Float"), ("bool", "Boolean"))
                for i in range(1, 4)]
    assert mod.DistributedPackValues in mod.NODES and mod.DistributedUnpackValues in mod.NODES
    assert [(field.id, field.kind) for field in pack.inputs] == expected
    assert all(field.kwargs["optional"] and field.kwargs["force_input"] for field in pack.inputs)
    assert [(field.id, field.kind) for field in unpack.outputs] == expected
    assert all(field.kwargs["is_output_list"] for field in unpack.outputs)
    assert pack.outputs[0].kind == unpack.inputs[0].kind == "Image"
    assert pack.outputs[0].kwargs["display_name"] == unpack.inputs[0].id == "packed_values"


def test_scalars_round_trip_for_multiple_participants(v3):
    torch = pytest.importorskip("torch")
    mod, _, _ = v3
    pack = mod.DistributedPackValues.execute
    text = "こんにちは\n🪻\0"
    first = pack(string_1=text, int_1=2**64 - 1, int_2=-(2**63), float_1=1.2e-40, bool_3=True)[1][0]
    second = pack(string_3="a" * 1234, int_3=-3, float_2=-1.05, bool_1=True)[1][0]
    result = mod.DistributedUnpackValues.execute(torch.cat([first, second]))[1]
    assert result == ([text, ""], ["", ""], ["", "a" * 1234],
                      [2**64 - 1, 0], [-(2**63), 0], [0, -3],
                      [1.2e-40, 0.0], [0.0, -1.05], [0.0, 0.0],
                      [False, True], [False, False], [True, False])


@pytest.mark.parametrize("inputs", [
    {"int_1": True}, {"int_2": 2**64}, {"int_3": -(2**63) - 1},
    {"float_1": float("inf")}, {"float_3": float("nan")}, {"bool_2": 0},
    {"string_1": ["nested"]}, {"string_2": "A" * 100000}, {"string_1": "字" * 40000},
], ids=["bool-as-int", "overflow", "underflow", "infinity", "nan", "wrong-bool",
        "nested", "text-limit", "utf8-limit"])
def test_invalid_or_oversized_values_rejected(v3, inputs):
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        v3[0].DistributedPackValues.execute(**inputs)


def test_unpack_rejects_bad_data_in_any_frame(v3):
    torch = pytest.importorskip("torch")
    mod, _, _ = v3
    valid = mod.DistributedPackValues.execute(string_2="plain text")[1][0]
    corrupted = valid.clone()
    corrupted[0, 0, 6, 0] = 0.0
    for batch in (valid[0], valid[:0], valid[:, :-1], valid.byte(),
                  valid.expand(257, -1, -1, -1), torch.zeros_like(valid), torch.cat([valid, corrupted])):
        with pytest.raises(ValueError, match="exact"):
            mod.DistributedUnpackValues.execute(batch)


def test_unpack_rejects_malformed_payload_with_valid_checksum(v3):
    import struct
    import zlib

    torch = pytest.importorskip("torch")
    mod, _, _ = v3
    for payload in (b"\xff", b"[]", b'["","","",true,0,0,0.0,0.0,0.0,false,false,false]'):
        frame = mod.DistributedPackValues.execute()[1][0]
        data = struct.pack(">4sI", b"CDV1", zlib.crc32(payload)) + payload
        frame.zero_().view(-1)[:len(data)] = torch.tensor(list(data)) / 255
        with pytest.raises(ValueError):
            mod.DistributedUnpackValues.execute(frame)


def test_registered_collector_schema_exposes_optional_transfer_inputs(v3):
    mod, codec, _ = v3
    schema = mod.DistributedCollector.define_schema()
    inputs = {field.id: field for field in schema.inputs}

    assert [field.id for field in schema.inputs] == [
        "load_balance", "images", "audio", "transfer_format", "transfer_quality"]
    fmt = inputs["transfer_format"]
    assert fmt.kind == "Combo"
    assert fmt.kwargs["options"] == list(codec.TRANSFER_FORMATS)
    assert fmt.kwargs["options"][-1] == "exact"
    assert fmt.kwargs["default"] == "legacy_png"
    assert fmt.kwargs["optional"] is True
    quality = inputs["transfer_quality"]
    assert quality.kind == "Int"
    assert (quality.kwargs["default"], quality.kwargs["min"], quality.kwargs["max"]) == (90, 1, 100)
    assert quality.kwargs["optional"] is True
    assert schema.is_input_list is True


@pytest.mark.parametrize("fmt", ["av1", "exact"])
def test_registered_collector_forwards_transfer_options(v3, fmt):
    mod, _, calls = v3

    mod.DistributedCollector.execute(images=["img"], audio=[None], transfer_format=[fmt], transfer_quality=[70],
                                     multi_job_id=["job"], is_worker=[True])

    assert calls[-1]["transfer_format"] == [fmt]
    assert calls[-1]["transfer_quality"] == [70]
    assert calls[-1]["multi_job_id"] == ["job"]


def test_registered_collector_defaults_to_legacy_transfer(v3):
    mod, _, calls = v3

    mod.DistributedCollector.execute(images=["img"])

    assert calls[-1]["transfer_format"] == "legacy_png"
    assert calls[-1]["transfer_quality"] == 90


def test_registered_collector_appends_per_gpu_outputs_after_combined_outputs(v3):
    mod, _, _ = v3
    schema = mod.DistributedCollector.define_schema()

    assert [field.kind for field in schema.outputs] == ["Image", "Audio", "Image", "Image", "Image"]
    assert [field.kwargs["display_name"] for field in schema.outputs] == [
        "images", "audio", "master", "worker_1", "worker_2"]


def test_registered_collector_blocks_per_gpu_outputs_without_images(v3):
    mod, _, _ = v3
    mod._TestRuntime.participant_images_for_run = {"master": "m", "worker_2": "w2"}

    _, values, _ = mod.DistributedCollector.execute(images=["img"], audio=["aud"])

    assert values[:2] == (["img"], ["aud"])
    assert values[2] == "m"
    assert type(values[3]).__name__ == "ExecutionBlocker" and values[3].message is None
    assert values[4] == "w2"
