"""Carry small typed values through a separate Distributed Collector in exact mode."""
import json
import math
import struct
import zlib

from comfy_api.v0_0_2 import io


# Socket order is also the wire format. Keep each participant's frame the same
# size so the collector can concatenate batches even for different text lengths.
_FIELDS = tuple(
    (f"{prefix}_{index}", kind, default)
    for prefix, kind, default in (
        ("string", io.String, ""), ("int", io.Int, 0),
        ("float", io.Float, 0.0), ("bool", io.Boolean, False),
    )
    for index in range(1, 4)
)
_FRAME = (128, 256, 3)
_HEADER = struct.Struct(">4sI")
_MAGIC = b"CDV1"
_MAX_BYTES = math.prod(_FRAME) - _HEADER.size
_INVALID = "Invalid packed values. Use a separate Distributed Collector with transfer format exact."


def _validate(row):
    if not isinstance(row, list) or len(row) != len(_FIELDS):
        raise ValueError(_INVALID)
    for value, (name, _, default) in zip(row, _FIELDS):
        # bool is an int subclass. A mismatched type must never reach an output.
        if type(value) is not type(default):
            raise ValueError(f"Invalid type for distributed value {name}.")
        if type(value) is int and not -(1 << 63) <= value < (1 << 64):
            raise ValueError(f"Distributed value {name} must fit a signed or unsigned 64-bit integer.")
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"Distributed value {name} must be finite.")
        if type(value) is str and len(value) > _MAX_BYTES:
            raise ValueError("Text exceeds the distributed values frame size.")


def _pack(values):
    import torch

    row = [values.get(name, default) for name, _, default in _FIELDS]
    _validate(row)
    payload = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > _MAX_BYTES:
        raise ValueError(f"Distributed values exceed the {_MAX_BYTES}-byte UTF-8 JSON limit.")
    data = bytearray(math.prod(_FRAME))
    _HEADER.pack_into(data, 0, _MAGIC, zlib.crc32(payload))
    data[_HEADER.size:_HEADER.size + len(payload)] = payload
    return torch.frombuffer(data, dtype=torch.uint8).reshape(1, *_FRAME).float().div_(255)


def _unpack(batch):
    import torch

    if (not isinstance(batch, torch.Tensor) or not batch.is_floating_point()
            or batch.ndim != 4 or tuple(batch.shape[1:]) != _FRAME or not 1 <= len(batch) <= 256):
        raise ValueError(_INVALID)
    rows = []
    for frame in batch:
        data = frame.detach().cpu().mul(255).round().byte().numpy().tobytes()
        magic, checksum = _HEADER.unpack_from(data)
        # JSON escapes literal nulls, so the zero padding is unambiguous.
        payload = data[_HEADER.size:].rstrip(b"\x00")
        if magic != _MAGIC or zlib.crc32(payload) != checksum:
            raise ValueError(_INVALID)
        try:
            row = json.loads(payload.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ValueError(_INVALID) from None
        _validate(row)
        rows.append(row)
    return tuple(list(column) for column in zip(*rows))


class DistributedPackValues(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DistributedPackValues", display_name="Distributed Pack Values", category="utils",
            inputs=[kind.Input(name, optional=True, force_input=True) for name, kind, _ in _FIELDS],
            outputs=[io.Image.Output(display_name="packed_values",
                                     tooltip="Connect to a separate Distributed Collector in exact mode.")],
        )

    @classmethod
    def execute(cls, **values):
        return io.NodeOutput(_pack(values))


class DistributedUnpackValues(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DistributedUnpackValues", display_name="Distributed Unpack Values", category="utils",
            inputs=[io.Image.Input("packed_values", tooltip="Collected frames from Distributed Pack Values.")],
            outputs=[kind.Output(id=name, display_name=name, is_output_list=True) for name, kind, _ in _FIELDS],
        )

    @classmethod
    def execute(cls, packed_values):
        return io.NodeOutput(*_unpack(packed_values))
