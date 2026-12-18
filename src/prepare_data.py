"""
Chuẩn hóa, kiểm tra chất lượng ảnh và chia tập Train/Val/Test cho bài toán
nhận diện kiện hàng GHTK (Kien_Nguyen_Ven vs Kien_Mop_Rach).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, UnidentifiedImageError

CLASSES = ("Kiện nguyên vẹn", "Kiện móp rách")
SAFE_PREFIX = {"Kiện nguyên vẹn": "Kien_Nguyen_Ven", "Kiện móp rách": "Kien_Mop_Rach"}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def validate_image_file(path: Path) -> Tuple[bool, Tuple[int, int] | None]:
    """Kiểm tra file ảnh có hợp lệ và đọc được kích thước (width, height) hay không."""
    if path.suffix.lower() not in VALID_EXTENSIONS or not path.is_file():
        return False, None
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            return True, img.size
    except (UnidentifiedImageError, OSError, ValueError):
        return False, None


def split_dataset(
    raw_dir: Path,
    processed_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    clear_existing: bool = True,
) -> Dict[str, object]:
    """
    Quét ảnh hợp lệ từ raw_dir và chia theo tỷ lệ train/val/test vào processed_dir.
    Trả về từ điển thống kê để phục vụ báo cáo Mục 3 (Data Curation).
    """
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Tỷ lệ train_ratio + val_ratio phải nhỏ hơn 1.0")

    if clear_existing and processed_dir.exists():
        for split_name in ("train", "val", "test"):
            split_path = processed_dir / split_name
            if split_path.exists():
                shutil.rmtree(split_path)

    rng = random.Random(seed)
    stats: Dict[str, object] = {
        "classes": {},
        "invalid_files": [],
        "splits": {"train": {}, "val": {}, "test": {}},
    }

    for cls_name in CLASSES:
        cls_raw = raw_dir / cls_name
        valid_files: List[Path] = []
        widths: List[int] = []
        heights: List[int] = []

        if cls_raw.exists():
            for item in sorted(cls_raw.iterdir()):
                if item.name.startswith("."):
                    continue
                ok, size = validate_image_file(item)
                if ok and size is not None:
                    valid_files.append(item)
                    widths.append(size[0])
                    heights.append(size[1])
                elif item.is_file():
                    stats["invalid_files"].append(str(item))

        rng.shuffle(valid_files)
        total = len(valid_files)
        n_train = int(total * train_ratio)
        n_val = int(total * val_ratio)

        split_map = {
            "train": valid_files[:n_train],
            "val": valid_files[n_train : n_train + n_val],
            "test": valid_files[n_train + n_val :],
        }

        for split_name, files in split_map.items():
            dest_dir = processed_dir / split_name / cls_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for idx, src_path in enumerate(files):
                prefix = SAFE_PREFIX.get(cls_name, cls_name)
                dest_name = f"{prefix}_{idx:04d}{src_path.suffix.lower()}"
                shutil.copy2(src_path, dest_dir / dest_name)
            stats["splits"][split_name][cls_name] = len(files)

        stats["classes"][cls_name] = {
            "total_valid": total,
            "avg_width": round(sum(widths) / total, 1) if total else 0.0,
            "avg_height": round(sum(heights) / total, 1) if total else 0.0,
        }

    return stats


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "Dữ liệu" / "Ảnh gốc"
    processed_dir = project_root / "Dữ liệu" / "Đã chia Train Val Test"
    docs_dir = project_root / "Tài liệu báo cáo"
    docs_dir.mkdir(parents=True, exist_ok=True)

    stats = split_dataset(raw_dir=raw_dir, processed_dir=processed_dir)
    stats_path = docs_dir / "data_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã xử lý dữ liệu xong. Thống kê lưu tại: {stats_path}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
