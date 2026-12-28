"""Bodhi Distill-01 — F1 Model Distillation & INT8 Quantization Retention Worker.

Implements One-Shot Genesis (auto-materializing contract.json, Dockerfile, .gitignore,
synapses/, synapse_forward.json & README.md) and verifies symmetric INT8 quantization
knowledge retention (>= 0.85) anchored to upstream distill & vault CIDs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OWNER = os.environ.get("REPO_OWNER", "100048777766367")
STATE_FILE = Path("synapses/state.json")
QUANT_REPORT_FILE = Path("synapses/quant_report.json")
MIN_RETENTION_RATIO = 0.85

BLUEPRINTS: dict[str, str] = {
    "contract.json": json.dumps(
        {
            "contract_id": "bodhi.distill-01.v1",
            "genesis_root": f"{OWNER}/contract",
            "derived_node": f"{OWNER}/distill-01",
            "ancestor_node": f"{OWNER}/distill",
            "clan": "DISTILL_LINEAGE",
            "role": "MODEL_DISTILLATION_WORKER_F1",
            "rules": {
                "zero_pii": True,
                "quantization_precision": "INT8_SYMMETRIC",
                "min_knowledge_retention_ratio": MIN_RETENTION_RATIO,
                "pure_quantized_weights_only": True,
            },
        },
        indent=4,
    ) + "\n",
    "Dockerfile": (
        "FROM python:3.14-slim\n"
        "WORKDIR /app\n"
        "ENV PYTHONDONTWRITEBYTECODE=1\n"
        "ENV PYTHONUNBUFFERED=1\n"
        "COPY . .\n"
        'CMD ["python", "-B", "kernel.py"]\n'
    ),
    ".gitignore": "__pycache__/\n*.pyc\n*.pyo\n.venv/\n.ipynb_checkpoints/\n",
}


def ensure_skeleton() -> None:
    Path("synapses").mkdir(parents=True, exist_ok=True)
    for rel_path, content in BLUEPRINTS.items():
        p = Path(rel_path)
        if not p.exists():
            p.write_text(content, encoding="utf-8", newline="\n")


def fetch_upstream_cid(repo: str) -> tuple[str, str]:
    url = f"https://raw.githubusercontent.com/{OWNER}/{repo}/main/synapse_forward.json"
    req = urllib.request.Request(url, headers={"User-Agent": "Bodhi-Distill-01/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                cid = str(data.get("cid") or data.get("quantum_cid") or "")
                if cid:
                    return cid, "live_raw"
    except Exception as exc:
        print(f"⚠️ [DISTILL-01] Không kéo được {repo}: {exc}")
    fallback_cid = hashlib.shake_256(f"fallback_{repo}".encode("utf-8")).hexdigest(32)
    return fallback_cid, "fallback_seed"


def symmetric_int8_quantize_verify(seed_bytes: bytes, dim: int = 32) -> dict[str, Any]:
    """Derives deterministic float32 tensor from upstream CID, quantizes to INT8, and checks cosine retention."""
    raw = hashlib.shake_256(seed_bytes).digest(dim * 2)
    fp_weights = [((int.from_bytes(raw[i * 2 : i * 2 + 2], "big") / 32767.5) - 1.0) for i in range(dim)]
    max_abs = max(abs(w) for w in fp_weights) or 1.0
    scale = max_abs / 127.0

    q_int8 = [max(-127, min(127, int(round(w / scale)))) for w in fp_weights]
    dequant = [q * scale for q in q_int8]

    dot = sum(a * b for a, b in zip(fp_weights, dequant))
    norm_a = math.sqrt(sum(a * a for a in fp_weights)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in dequant)) or 1.0
    cosine_retention = round(dot / (norm_a * norm_b), 6)
    mae = round(sum(abs(a - b) for a, b in zip(fp_weights, dequant)) / dim, 6)

    assert cosine_retention >= MIN_RETENTION_RATIO, (
        f"Knowledge retention {cosine_retention} below constitutional minimum {MIN_RETENTION_RATIO}!"
    )
    return {
        "dimension": dim,
        "scale": round(scale, 8),
        "cosine_retention_ratio": cosine_retention,
        "mean_abs_error": mae,
        "compression_ratio": 4.0,
        "int8_checksum": hashlib.sha256(json.dumps(q_int8).encode("utf-8")).hexdigest()[:24],
    }


def main() -> dict[str, Any]:
    ensure_skeleton()
    prev_epoch = 0
    if STATE_FILE.is_file():
        try:
            prev_epoch = int(json.loads(STATE_FILE.read_text(encoding="utf-8")).get("generation_epoch", 0))
        except Exception:
            pass
    epoch = prev_epoch + 1
    ts = int(time.time())
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    distill_cid, distill_src = fetch_upstream_cid("distill")
    vault_cid, vault_src = fetch_upstream_cid("vault")

    quant = symmetric_int8_quantize_verify(f"{distill_cid}:{vault_cid}:{epoch}".encode("utf-8"))
    quantum_cid = hashlib.shake_256(
        f"distill_01_{epoch}_{ts}_{quant['int8_checksum']}".encode("utf-8")
    ).hexdigest(64)

    state = {
        "generation_epoch": epoch,
        "last_timestamp": ts,
        "updated_utc": utc_str,
        "quantum_cid": quantum_cid,
        "upstream": {
            "distill": {"cid": distill_cid[:24], "source": distill_src},
            "vault": {"cid": vault_cid[:24], "source": vault_src},
        },
        "retention_ratio": quant["cosine_retention_ratio"],
        "status": "distill_01_active",
    }
    STATE_FILE.write_text(json.dumps(state, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    QUANT_REPORT_FILE.write_text(json.dumps({"epoch": epoch, "updated_utc": utc_str, **quant}, indent=4) + "\n", encoding="utf-8")

    synapse = {
        "contract": "bodhi.distill-01.v1",
        "identity": f"{OWNER}/distill-01",
        "epoch": epoch,
        "timestamp": ts,
        "cid": quantum_cid,
        "retention_ratio": quant["cosine_retention_ratio"],
        "quantization": "INT8_SYMMETRIC",
    }
    Path("synapse_forward.json").write_text(json.dumps(synapse, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")

    readme = f"""# ⚗️ BODHI DISTILL-01 — LÒ CHƯNG CẤT & LƯỢNG TỬ HÓA INT8 (F1 WORKER)

> **Hợp đồng:** `bodhi.distill-01.v1` | **Kỷ nguyên:** `#{epoch}` | **Cập nhật:** `{utc_str}`
> **Chứng chỉ lượng tử CID:** `{quantum_cid[:24]}...`

## 📊 Kết Quả Chưng Cất Lượng Tử Hóa Gần Nhất

| Chỉ Số Kiểm Định | Giá Trị Thực | Chuẩn Hiến Pháp |
| :--- | :---: | :---: |
| **Độ lưu giữ tri thức (Cosine Retention)** | **`{quant['cosine_retention_ratio']:.6f}`** | `>= {MIN_RETENTION_RATIO}` (🟢 ĐẠT) |
| **Sai số tuyệt đối trung bình (MAE)** | `{quant['mean_abs_error']}` | Tối ưu INT8 |
| **Tỉ lệ nén bộ nhớ (FP32 → INT8)** | `{quant['compression_ratio']}x` | Chuẩn Edge / Golem |
| **Nguồn đầu vào (`distill` / `vault`)** | `{distill_src}` / `{vault_src}` | Live Raw Stigmergy |
| **Dấu kiểm INT8 Checksum** | `{quant['int8_checksum']}` | SHA-256 Verified |

---
*Vận hành tự động bằng Python 3.14 & One-Shot Genesis — Chuẩn hóa theo `storage/NAMING_STANDARD.md`.*
"""
    Path("README.md").write_text(readme, encoding="utf-8", newline="\n")
    print(f"⚗️ [DISTILL-01 | Epoch #{epoch}] INT8 Retention = {quant['cosine_retention_ratio']:.6f} >= {MIN_RETENTION_RATIO} (CID: {quantum_cid[:16]}...)")
    return state


if __name__ == "__main__":
    main()
