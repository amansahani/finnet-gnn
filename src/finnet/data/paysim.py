"""PaySim mobile-money adapter.

PaySim has no network fields. Subnets, terminals and account/card pseudonyms are
derived deterministically from `nameOrig`/`nameDest` hashes for graph
benchmarking only. They are not captured IP or device telemetry.
"""

from __future__ import annotations

import hashlib
import ipaddress
from pathlib import Path

import pandas as pd

from ..iso8583 import tokenize_pan
from .common import TransactionEvent

REQUIRED = {
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud",
}


def _digest(value: str) -> bytes:
    return hashlib.blake2b(value.encode("utf-8", "ignore"), digest_size=8).digest()


def _hex(value: str, length: int = 12) -> str:
    return _digest(value).hex()[:length]


def _network(value: str) -> tuple[str, str]:
    digest = int.from_bytes(_digest(value), "big")
    second = (digest >> 24) % 250
    third = (digest >> 16) % 250
    host = 10 + digest % 200
    subnet = ipaddress.ip_network(f"10.{second}.{third}.0/24", strict=False)
    return str(subnet), f"{subnet.network_address + host}"


def load_paysim(
    csv_path: str | Path,
    *,
    max_events: int | None = None,
    pan_salt: str = "finnet-local-salt-change-me",
) -> list[TransactionEvent]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"PaySim CSV not found: {path}")
    frame = pd.read_csv(path, nrows=max_events)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"PaySim CSV missing columns: {sorted(missing)}")
    frame = frame.sort_values("step", kind="stable")

    events: list[TransactionEvent] = []
    for index, row in enumerate(frame.itertuples(index=False)):
        values = row._asdict()
        origin = str(values.get("nameOrig", ""))
        destination = str(values.get("nameDest", ""))
        subnet, src_ip = _network(origin)
        device = f"T{_hex(origin, 7).upper()}"[:8]
        card_token = tokenize_pan(origin, pan_salt)
        merchant_id = f"M{_hex(destination, 12).upper()}"
        amount = float(values.get("amount", 0.0) or 0.0)
        label = int(values.get("isFraud", 0) or 0)
        attack_type = str(values.get("type", "normal")) if label else "normal"
        timestamp = float(values.get("step", 0) or 0) * 3600.0
        payload = (
            f"paysim:{origin}:{destination}:{attack_type}:{amount:.2f}:{timestamp:.0f}".encode()
        )
        events.append(
            TransactionEvent(
                event_id=f"paysim_{index}_{_hex(f'{origin}:{destination}:{timestamp}', 8)}",
                timestamp=timestamp,
                src_ip=src_ip,
                subnet=subnet,
                device_id=device,
                card_token=card_token,
                merchant_id=merchant_id,
                amount=amount,
                currency="USD",
                terminal_id=device,
                stan=f"{_hex(f'{origin}:{timestamp}', 6)}"[:6],
                label=label,
                attack_type=attack_type,
                payload_size=len(payload),
                raw_payload=payload,
            )
        )
    return events
