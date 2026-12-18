"""
Module suy luận (Inference) cho hệ thống nhận diện kiện hàng GHTK.
Hỗ trợ tải mô hình YOLOv8n-cls (.pt) hoặc PyTorch JIT (.pt),
đồng thời cung cấp chế độ demo dự phòng khi chưa có file trọng số.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

LABELS = ("Kien_Nguyen_Ven", "Kien_Mop_Rach")


def load_rgb_image_safe(source) -> Optional[Image.Image]:
    """Đọc ảnh, tự động xoay theo thẻ EXIF và chuyển RGB; trả về None nếu tệp hỏng hoặc thiếu bộ giải mã."""
    try:
        return ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except (UnidentifiedImageError, ImportError, OSError, ValueError):
        return None


@dataclass
class PredictionResult:
    label: str
    raw_class: str
    confidence: float
    is_damaged: bool
    inference_ms: float
    model_name: str


def preprocess_pil_image(image: Image.Image, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Chuẩn hóa hướng EXIF, chuyển sang RGB, resize về target_size và đưa về [0.0, 1.0]."""
    fixed = ImageOps.exif_transpose(image)
    rgb = fixed.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float32) / 255.0


class PackageClassifier:
    """Bộ phân loại trạng thái kiện hàng (intact / damaged)."""

    def __init__(self, model_path: Path | None = None, damage_threshold: float = 0.70) -> None:
        self.model_path = model_path
        self.damage_threshold = damage_threshold
        self.model = None
        self.backend = "demo_heuristic"
        self._load_model_if_available()

    def _load_model_if_available(self) -> None:
        if self.model_path is None or not self.model_path.exists():
            return

        if self.model_path.suffix.lower() == ".pt":
            try:
                from ultralytics import YOLO  # type: ignore

                self.model = YOLO(str(self.model_path))
                self.backend = f"yolov8-cls ({self.model_path.name})"
                return
            except Exception:
                pass

            try:
                import torch  # type: ignore

                self.model = torch.jit.load(str(self.model_path), map_location="cpu")
                self.model.eval()
                self.backend = f"pytorch-jit ({self.model_path.name})"
            except Exception:
                self.model = None
                self.backend = "demo_heuristic"

    def predict(
        self,
        image_input: Union[Image.Image, Path, str],
        damage_threshold: float | None = None,
    ) -> PredictionResult:
        """Dự đoán trạng thái kiện hàng từ ảnh PIL hoặc đường dẫn file."""
        threshold = self.damage_threshold if damage_threshold is None else damage_threshold
        start = time.perf_counter()
        if isinstance(image_input, (str, Path)):
            with Image.open(image_input) as img:
                pil_img = ImageOps.exif_transpose(img).convert("RGB")
        else:
            pil_img = ImageOps.exif_transpose(image_input).convert("RGB")

        if self.model is not None and self.backend.startswith("yolov8-cls"):
            results = self.model.predict(pil_img, verbose=False)
            probs = results[0].probs
            names = results[0].names

            # Tìm đúng chỉ số lớp damaged / intact để áp dụng self.damage_threshold
            damaged_idx = next(
                (int(idx) for idx, name in names.items() if any(k in str(name).lower() for k in ("damag", "mop", "móp"))),
                None,
            )
            if damaged_idx is not None:
                damaged_prob = float(probs.data[damaged_idx].item())
                intact_prob = 1.0 - damaged_prob
                is_damaged = damaged_prob >= threshold
                raw_class = "damaged" if is_damaged else "intact"
                label = "Kien_Mop_Rach" if is_damaged else "Kien_Nguyen_Ven"
                conf = damaged_prob if is_damaged else intact_prob
            else:
                top_idx = int(probs.top1)
                conf = float(probs.top1conf)
                raw_name = str(names.get(top_idx, LABELS[top_idx]))
                is_damaged = any(k in raw_name.lower() for k in ("damag", "mop", "móp"))
                raw_class = "damaged" if is_damaged else "intact"
                label = "Kien_Mop_Rach" if is_damaged else "Kien_Nguyen_Ven"
        elif self.model is not None and self.backend.startswith("pytorch-jit"):
            import torch  # type: ignore

            arr = preprocess_pil_image(pil_img)
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                # ImageFolder sắp xếp lớp theo alphabet: damaged = 0, intact = 1
                damaged_prob = float(probs[0].item())
                intact_prob = float(probs[1].item())
            is_damaged = damaged_prob >= threshold
            raw_class = "damaged" if is_damaged else "intact"
            label = "Kien_Mop_Rach" if is_damaged else "Kien_Nguyen_Ven"
            conf = damaged_prob if is_damaged else intact_prob
        else:
            arr = preprocess_pil_image(pil_img)
            edge_energy = float(np.mean(np.abs(np.diff(arr, axis=0))) + np.mean(np.abs(np.diff(arr, axis=1))))
            damaged_score = min(0.95, max(0.15, edge_energy * 3.5))
            is_damaged = damaged_score >= threshold
            raw_class = "damaged" if is_damaged else "intact"
            label = "Kien_Mop_Rach" if is_damaged else "Kien_Nguyen_Ven"
            conf = damaged_score if is_damaged else (1.0 - damaged_score)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PredictionResult(
            label=label,
            raw_class=raw_class,
            confidence=round(conf, 4),
            is_damaged=is_damaged,
            inference_ms=round(elapsed_ms, 2),
            model_name=self.backend,
        )
