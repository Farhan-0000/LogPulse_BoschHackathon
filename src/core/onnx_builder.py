"""PyTorch TemporalFailureNet trainer + zero-dependency ONNX (FP32 & INT8) wire serializer
and SHA-256 weight integrity verifier.

Produces spec-compliant ONNX Opset-13 ModelProto binaries directly loadable by onnxruntime
(both FP32 MatMul and INT8 DynamicQuantizeLinear + MatMulInteger) without requiring external
C++ exporter packages.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


FEATURE_NAMES: list[tuple[str, str]] = [
    ("error_rate", "Window Error Rate"),
    ("warn_rate", "Warning Event Ratio"),
    ("latency_norm", "p95 Latency vs SLA"),
    ("cpu_norm", "CPU Utilization"),
    ("mem_norm", "Memory Utilization"),
    ("rare_burst_norm", "Rare Log Template Burst"),
    ("error_slope", "Error Acceleration (dE/dt)"),
    ("mem_slope", "Memory Growth Slope (dM/dt)"),
    ("latency_slope", "Latency Drift Slope (dL/dt)"),
    ("upstream_cascade", "Upstream Cascade Risk"),
]


# --- Minimal Protocol Buffers Wire Serializer for ONNX ModelProto (IR v8, Opset 13) ---

def _varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while val > 0x7F:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val & 0x7F)
    return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _f_int(field_num: int, val: int) -> bytes:
    return _tag(field_num, 0) + _varint(val)


def _f_bytes(field_num: int, data: bytes) -> bytes:
    return _tag(field_num, 2) + _varint(len(data)) + data


def _f_str(field_num: int, text: str) -> bytes:
    return _f_bytes(field_num, text.encode("utf-8"))


def _tensor_proto(name: str, arr: np.ndarray, data_type: int) -> bytes:
    msg = bytearray()
    for d in arr.shape:
        msg += _f_int(1, int(d))
    msg += _f_int(2, data_type)  # 1=FLOAT, 2=UINT8, 3=INT8, 6=INT32
    msg += _f_str(8, name)
    msg += _f_bytes(9, np.ascontiguousarray(arr).tobytes())
    return bytes(msg)


def _value_info_float(name: str, dims: list[int | str]) -> bytes:
    shape_msg = bytearray()
    for d in dims:
        dim_entry = _f_str(2, d) if isinstance(d, str) else _f_int(1, int(d))
        shape_msg += _f_bytes(1, dim_entry)
    tensor_type = _f_int(1, 1) + _f_bytes(2, bytes(shape_msg))  # elem_type=1 (FLOAT)
    type_proto = _f_bytes(1, tensor_type)
    return _f_str(1, name) + _f_bytes(2, type_proto)


def _attr_int(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3, type=20 (INT=2)
    return _f_str(1, name) + _f_int(3, val) + _f_int(20, 2)


def _node_proto(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] | None = None) -> bytes:
    msg = bytearray()
    for inp in inputs:
        msg += _f_str(1, inp)
    for out in outputs:
        msg += _f_str(2, out)
    msg += _f_str(3, name)
    msg += _f_str(4, op_type)
    for at in attrs or []:
        msg += _f_bytes(5, at)
    return bytes(msg)


def _model_proto(graph_bytes: bytes) -> bytes:
    opset = _f_str(1, "") + _f_int(2, 13)
    msg = bytearray()
    msg += _f_int(1, 8)  # ir_version = 8
    msg += _f_str(2, "logpulse-onnx-exporter")
    msg += _f_bytes(7, graph_bytes)
    msg += _f_bytes(8, opset)
    return bytes(msg)


def serialize_mlp_fp32_onnx(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> bytes:
    """Serialize 2-layer MLP (MatMul -> Add -> Relu -> MatMul -> Add -> Sigmoid) to FP32 ONNX."""
    inits = [
        _tensor_proto("W1", w1.astype(np.float32), 1),
        _tensor_proto("b1", b1.astype(np.float32), 1),
        _tensor_proto("W2", w2.astype(np.float32), 1),
        _tensor_proto("b2", b2.astype(np.float32), 1),
    ]
    nodes = [
        _node_proto("MatMul", ["x", "W1"], ["h1_mm"], "mm1"),
        _node_proto("Add", ["h1_mm", "b1"], ["h1_lin"], "add1"),
        _node_proto("Relu", ["h1_lin"], ["h1"], "relu1"),
        _node_proto("MatMul", ["h1", "W2"], ["out_mm"], "mm2"),
        _node_proto("Add", ["out_mm", "b2"], ["logits"], "add2"),
        _node_proto("Sigmoid", ["logits"], ["probs"], "sig_out"),
    ]
    g = bytearray()
    for n in nodes:
        g += _f_bytes(1, n)
    g += _f_str(2, "TemporalFailureNet_FP32")
    for ini in inits:
        g += _f_bytes(5, ini)
    g += _f_bytes(11, _value_info_float("x", ["N", w1.shape[0]]))
    g += _f_bytes(12, _value_info_float("probs", ["N", w2.shape[1]]))
    return _model_proto(bytes(g))


def _quantize_symmetric_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_abs = float(np.max(np.abs(w)))
    scale = np.array(max(max_abs / 127.0, 1e-6), dtype=np.float32)
    w_q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    zp = np.array(0, dtype=np.int8)
    return w_q, scale, zp


def serialize_mlp_int8_onnx(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> bytes:
    """Serialize genuine INT8 dynamically quantized MLP (DynamicQuantizeLinear + MatMulInteger)."""
    w1_q, w1_s, w1_zp = _quantize_symmetric_int8(w1)
    w2_q, w2_s, w2_zp = _quantize_symmetric_int8(w2)

    inits = [
        _tensor_proto("W1_q", w1_q, 3),      # INT8
        _tensor_proto("W1_s", w1_s, 1),      # FLOAT
        _tensor_proto("W1_zp", w1_zp, 3),    # INT8
        _tensor_proto("b1", b1.astype(np.float32), 1),
        _tensor_proto("W2_q", w2_q, 3),      # INT8
        _tensor_proto("W2_s", w2_s, 1),      # FLOAT
        _tensor_proto("W2_zp", w2_zp, 3),    # INT8
        _tensor_proto("b2", b2.astype(np.float32), 1),
    ]
    nodes = [
        _node_proto("DynamicQuantizeLinear", ["x"], ["x_q", "x_s", "x_zp"], "dql1"),
        _node_proto("MatMulInteger", ["x_q", "W1_q", "x_zp", "W1_zp"], ["h1_i32"], "mmi1"),
        _node_proto("Cast", ["h1_i32"], ["h1_fp"], "cast1", attrs=[_attr_int("to", 1)]),
        _node_proto("Mul", ["x_s", "W1_s"], ["s1"], "mul_s1"),
        _node_proto("Mul", ["h1_fp", "s1"], ["h1_scaled"], "mul_h1"),
        _node_proto("Add", ["h1_scaled", "b1"], ["h1_lin"], "add1"),
        _node_proto("Relu", ["h1_lin"], ["h1"], "relu1"),
        _node_proto("DynamicQuantizeLinear", ["h1"], ["h1_q", "h1_s", "h1_zp"], "dql2"),
        _node_proto("MatMulInteger", ["h1_q", "W2_q", "h1_zp", "W2_zp"], ["out_i32"], "mmi2"),
        _node_proto("Cast", ["out_i32"], ["out_fp"], "cast2", attrs=[_attr_int("to", 1)]),
        _node_proto("Mul", ["h1_s", "W2_s"], ["s2"], "mul_s2"),
        _node_proto("Mul", ["out_fp", "s2"], ["out_scaled"], "mul_out"),
        _node_proto("Add", ["out_scaled", "b2"], ["logits"], "add2"),
        _node_proto("Sigmoid", ["logits"], ["probs"], "sig_out"),
    ]
    g = bytearray()
    for n in nodes:
        g += _f_bytes(1, n)
    g += _f_str(2, "TemporalFailureNet_INT8")
    for ini in inits:
        g += _f_bytes(5, ini)
    g += _f_bytes(11, _value_info_float("x", ["N", w1.shape[0]]))
    g += _f_bytes(12, _value_info_float("probs", ["N", w2.shape[1]]))
    return _model_proto(bytes(g))


class TemporalFailureNet(nn.Module):
    """2-layer PyTorch failure probability & urgency estimator (96 hidden units)."""

    def __init__(self, in_features: int = 10, hidden_dim: int = 96) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(self.relu(self.fc1(x))))


def train_and_export_models(models_dir: Path) -> dict[str, float]:
    """Train TemporalFailureNet on deterministic pre-failure trajectories & export FP32 + INT8 ONNX."""
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    # Construct structured training regimes: healthy, benign high-volume burst, gradual saturation, error storm, cascade
    rows_x: list[list[float]] = []
    rows_y: list[list[float]] = []

    for i in range(180):
        frac = (i % 30) / 30.0
        # 1. Healthy normal windows -> Low risk
        rows_x.append([0.0, 0.02 * frac, 0.28 + 0.08 * frac, 0.28, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0])
        rows_y.append([0.04, 0.05])

        # 2. Benign scheduled batch burst (high CPU/volume, zero errors, zero rare templates, flat slopes) -> Low risk!
        rows_x.append([0.0, 0.01, 0.36 + 0.05 * frac, 0.48, 0.50, 0.0, 0.0, 0.01, 0.01, 0.0])
        rows_y.append([0.08, 0.06])

        # 3. Early warning saturation / lock creep -> Medium-to-High risk
        sev = 0.35 + 0.60 * frac
        rows_x.append([
            0.05 * frac, 0.22 + 0.35 * frac, 0.48 + 0.40 * frac,
            0.55 + 0.35 * frac, 0.62 + 0.34 * frac, 0.25 + 0.45 * frac,
            0.06 * frac, 0.12 + 0.25 * frac, 0.15 + 0.35 * frac, 0.20 * frac,
        ])
        rows_y.append([min(0.96, 0.52 + 0.44 * frac), sev])

        # 4. Escalating error storm & upstream cascade -> High risk
        rows_x.append([
            0.18 + 0.55 * frac, 0.25, 0.65 + 0.35 * frac,
            0.70 + 0.25 * frac, 0.68 + 0.22 * frac, 0.55 + 0.45 * frac,
            0.18 + 0.35 * frac, 0.08 + 0.15 * frac, 0.25 + 0.40 * frac, 0.45 + 0.50 * frac,
        ])
        rows_y.append([min(0.99, 0.76 + 0.22 * frac), min(0.99, 0.72 + 0.26 * frac)])

    x_tensor = torch.tensor(rows_x, dtype=torch.float32)
    y_tensor = torch.tensor(rows_y, dtype=torch.float32)

    net = TemporalFailureNet(in_features=len(FEATURE_NAMES), hidden_dim=96)
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    loss_fn = nn.BCELoss()

    for _ in range(220):
        opt.zero_grad()
        pred = net(x_tensor)
        loss = loss_fn(pred, y_tensor)
        loss.backward()
        opt.step()

    with torch.no_grad():
        w1 = net.fc1.weight.detach().cpu().numpy().T  # [in, hidden]
        b1 = net.fc1.bias.detach().cpu().numpy()
        w2 = net.fc2.weight.detach().cpu().numpy().T  # [hidden, 2]
        b2 = net.fc2.bias.detach().cpu().numpy()

    fp32_path = models_dir / "temporal_failure_fp32.onnx"
    int8_path = models_dir / "temporal_failure_int8.onnx"

    fp32_bytes = serialize_mlp_fp32_onnx(w1, b1, w2, b2)
    int8_bytes = serialize_mlp_int8_onnx(w1, b1, w2, b2)

    fp32_path.write_bytes(fp32_bytes)
    int8_path.write_bytes(int8_bytes)

    sha_fp32 = hashlib.sha256(fp32_bytes).hexdigest()
    sha_int8 = hashlib.sha256(int8_bytes).hexdigest()

    checksum_lines = [
        f"{sha_fp32}  temporal_failure_fp32.onnx",
        f"{sha_int8}  temporal_failure_int8.onnx",
    ]
    (models_dir / "sha256sums.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    return {
        "fp32_size_kb": round(len(fp32_bytes) / 1024.0, 2),
        "int8_size_kb": round(len(int8_bytes) / 1024.0, 2),
    }


def verify_model_checksums(models_dir: Path) -> bool:
    """Verify SHA-256 integrity of exported ONNX models against models/sha256sums.txt."""
    sha_file = models_dir / "sha256sums.txt"
    if not sha_file.exists():
        return False
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        expected_hash, fname = parts
        fpath = models_dir / fname
        if not fpath.exists():
            return False
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected_hash:
            return False
    return True
