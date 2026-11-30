"""ULB credit-card fraud adapter.

The ULB dataset has PCA features but no real card, device, merchant or IP
fields. Derived pseudo-entities exist only so the graph pipeline can run. Do not
interpret them as recovered payment identities or network telemetry.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ..iso8583 import tokenize_pan
from .common import TransactionEvent


def load_ulb(
    csv_path: str | Path,
    *,
    max_events: int | None = None,
    pan_salt: str = "finnet-local-salt-change-me",
) -> list[TransactionEvent]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"ULB CSV not found: {path}")
    frame = pd.read_csv(path, nrows=max_events)
    required = {"Time", "Amount", "Class"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"ULB CSV missing columns: {sorted(missing)}")
    frame = frame.sort_values("Time", kind="stable")

    def digest(value: str) -> bytes:
        return hashlib.blake2b(value.encode("utf-8", "ignore"), digest_size=8).digest()

    events: list[TransactionEvent] = []
    for index, row in enumerate(frame.itertuples(index=False)):
        values = row._asdict()
        timestamp = float(values.get("Time", 0) or 0)
        amount = float(values.get("Amount", 0) or 0)
        label = int(values.get("Class", 0) or 0)
        v1 = float(values.get("V1", 0) or 0)
        v2 = float(values.get("V2", 0) or 0)
        v3 = float(values.get("V3", 0) or 0)
        pseudo_card = f"pcard:{round(v1, 1)}:{round(v2, 1)}"
        pseudo_device = f"pdev:{round(v2, 1)}:{round(v3, 1)}"
        pseudo_merchant = f"pmer:{round(v3, 1)}:{round(v1, 1)}"
        digest_bytes = digest(f"{pseudo_card}|{timestamp}")
        card_token = tokenize_pan(pseudo_card, pan_salt)
        device_id = f"T{digest(pseudo_device).hex()[:7].upper()}"[:8]
        merchant_id = f"M{digest(pseudo_merchant).hex()[:12].upper()}"
        subnet = f"10.{digest_bytes[0] % 250}.{digest_bytes[1] % 250}.0/24"
        src_ip = f"{subnet.rsplit('.', 1)[0]}.{10 + digest_bytes[2] % 200}"
        payload = f"ulb:{timestamp:.0f}:{amount:.2f}:{v1:.4f}:{v2:.4f}:{v3:.4f}".encode()
        events.append(
            TransactionEvent(
                event_id=f"ulb_{index}_{digest_bytes.hex()[:8]}",
                timestamp=timestamp,
                src_ip=src_ip,
                subnet=subnet,
                device_id=device_id,
                card_token=card_token,
                merchant_id=merchant_id,
                amount=amount,
                currency="USD",
                terminal_id=device_id,
                stan=digest_bytes.hex()[:6],
                label=label,
                attack_type="fraud" if label else "normal",
                payload_size=len(payload),
                raw_payload=payload,
            )
        )
    return events
