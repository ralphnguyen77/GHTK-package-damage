"""
Module tích hợp hệ thống ngoài (giả lập WMS/ERP và Bot cảnh báo Telegram)
cho dự án nhận diện kiện hàng GHTK.
"""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional

import requests

VN_TZ = timezone(timedelta(hours=7))
_CSV_LOCK = threading.Lock()


class WMSLogger:
    """Ghi nhật ký kiểm tra kiện hàng ra file CSV để giả lập đồng bộ WMS/ERP."""

    FIELDNAMES = [
        "timestamp",
        "package_id",
        "label",
        "confidence",
        "inference_ms",
        "wms_status",
        "action_taken",
    ]

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._lock = _CSV_LOCK
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if not self.log_path.exists():
                with self.log_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                    writer.writeheader()

    def log_event(
        self,
        package_id: str,
        label: str,
        confidence: float,
        inference_ms: float,
        is_damaged: bool,
    ) -> Dict[str, str]:
        """Ghi nhận 1 lượt kiện hàng đi qua băng chuyền vào file CSV."""
        now_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        if is_damaged:
            wms_status = "Phat sinh su co ngoai quan tai Hub - Tam dung giao"
            action_taken = "Gat sang line Xu ly su co & Gui canh bao"
        else:
            wms_status = "Kien hang nguyen ven - Cho phep chuyen chang"
            action_taken = "Tiep tuc vao bao hang"

        row = {
            "timestamp": now_str,
            "package_id": package_id,
            "label": label,
            "confidence": f"{confidence:.4f}",
            "inference_ms": f"{inference_ms:.2f}",
            "wms_status": wms_status,
            "action_taken": action_taken,
        }
        with self._lock:
            with self.log_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writerow(row)
        return row


def send_telegram_alert(
    bot_token: str,
    chat_id: str,
    caption: str,
    image_bytes: Optional[bytes] = None,
    timeout: int = 10,
) -> Dict[str, object]:
    """Gửi thông báo cảnh báo kiện hàng móp rách qua Telegram Bot API."""
    if not bot_token or not chat_id:
        return {"ok": False, "error": "Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID"}

    base_url = f"https://api.telegram.org/bot{bot_token}"
    try:
        if image_bytes:
            resp = requests.post(
                f"{base_url}/sendPhoto",
                data={"chat_id": chat_id, "caption": caption},
                files={"photo": ("damaged_package.jpg", image_bytes, "image/jpeg")},
                timeout=timeout,
            )
        else:
            resp = requests.post(
                f"{base_url}/sendMessage",
                json={"chat_id": chat_id, "text": caption},
                timeout=timeout,
            )
        data = resp.json()
        ok = bool(resp.ok and data.get("ok"))
        result: Dict[str, object] = {"ok": ok, "status_code": resp.status_code, "response": data}
        if not ok:
            result["error"] = data.get("description") or f"HTTP {resp.status_code}"
        return result
    except requests.RequestException as exc:
        return {"ok": False, "error": str(exc)}
