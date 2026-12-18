"""
Bộ kiểm thử hệ thống (Unit Test, Integration Test, Acceptance Test)
cho dự án nhận diện kiện hàng GHTK (Mục 5 trong rubric chấm điểm).
Chạy bằng: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from src.inference import PackageClassifier, load_rgb_image_safe, preprocess_pil_image
from src.notifier import WMSLogger, send_telegram_alert
from src.prepare_data import split_dataset, validate_image_file


def _create_dummy_image(path: Path, color: tuple[int, int, int] = (200, 160, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (320, 240), color=color)
    img.save(path, format="JPEG")


class TestGHTKPackageSystem(unittest.TestCase):
    # =========================================================================
    # 1. UNIT TESTS (Kiểm thử từng hàm/module đơn lẻ)
    # =========================================================================
    def test_unit_preprocess_pil_image_shape_and_range(self):
        img = Image.new("RGB", (640, 480), color=(255, 0, 0))
        arr = preprocess_pil_image(img, target_size=(224, 224))
        self.assertEqual(arr.shape, (224, 224, 3))
        self.assertGreaterEqual(float(arr.min()), 0.0)
        self.assertLessEqual(float(arr.max()), 1.0)

    def test_unit_validate_image_file_rejects_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "corrupt.jpg"
            bad_file.write_text("not an image", encoding="utf-8")
            ok, size = validate_image_file(bad_file)
            self.assertFalse(ok)
            self.assertIsNone(size)

    def test_unit_classifier_predict_returns_valid_schema(self):
        classifier = PackageClassifier(model_path=None, damage_threshold=0.70)
        img = Image.new("RGB", (224, 224), color=(180, 140, 100))
        res = classifier.predict(img, damage_threshold=0.99)
        self.assertFalse(res.is_damaged)
        self.assertIn(res.label, ("Kien_Nguyen_Ven", "Kien_Mop_Rach"))
        self.assertGreaterEqual(res.confidence, 0.0)
        self.assertLessEqual(res.confidence, 1.0)
        self.assertGreaterEqual(res.inference_ms, 0.0)

    def test_unit_load_rgb_image_safe_handles_corrupt_and_import_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "anh_hong.jpg"
            bad_file.write_text("not a real jpeg", encoding="utf-8")
            self.assertIsNone(load_rgb_image_safe(bad_file))

        with patch("src.inference.Image.open", side_effect=ImportError("No module named 'pi_heif'")):
            self.assertIsNone(load_rgb_image_safe("dummy.jpg"))

    # =========================================================================
    # 2. INTEGRATION TESTS (Kiểm thử kết nối dữ liệu, WMS Logger, Telegram)
    # =========================================================================
    def test_integration_split_dataset_creates_train_val_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            proc = Path(tmp) / "processed"
            for i in range(10):
                _create_dummy_image(raw / "intact" / f"ok_{i}.jpg")
                _create_dummy_image(raw / "damaged" / f"dmg_{i}.jpg")

            stats = split_dataset(raw, proc, train_ratio=0.7, val_ratio=0.15, seed=42)
            self.assertEqual(stats["classes"]["intact"]["total_valid"], 10)
            self.assertEqual(stats["splits"]["train"]["intact"], 7)
            self.assertEqual(stats["splits"]["val"]["damaged"], 1)
            self.assertTrue((proc / "test" / "damaged").exists())

    def test_integration_wms_logger_writes_csv_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "wms_incidents.csv"
            logger = WMSLogger(log_file)
            logger.log_event(
                package_id="GHTK-TEST01",
                label="Kien_Mop_Rach",
                confidence=0.92,
                inference_ms=14.5,
                is_damaged=True,
            )
            with log_file.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["package_id"], "GHTK-TEST01")
            self.assertIn("Tam dung giao", rows[0]["wms_status"])

    def test_integration_wms_logger_shares_module_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "wms_incidents.csv"
            logger_a = WMSLogger(log_file)
            logger_b = WMSLogger(log_file)
            self.assertIs(logger_a._lock, logger_b._lock)

    @patch("src.notifier.requests.post")
    def test_integration_telegram_alert_mocked(self, mock_post: MagicMock):
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"ok": True}
        mock_post.return_value = mock_resp

        out = send_telegram_alert(
            bot_token="123:ABC",
            chat_id="99999",
            caption="Canh bao kien hang mop rach",
            image_bytes=b"fake_jpeg_bytes",
        )
        self.assertTrue(out["ok"])
        mock_post.assert_called_once()

    # =========================================================================
    # 3. ACCEPTANCE TEST (Kiểm thử luồng đầu-cuối từ ảnh -> phân loại -> WMS)
    # =========================================================================
    def test_acceptance_end_to_end_conveyor_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "package.jpg"
            _create_dummy_image(img_path)

            classifier = PackageClassifier(model_path=None, damage_threshold=0.70)
            result = classifier.predict(img_path)

            log_file = Path(tmp) / "wms_incidents.csv"
            logger = WMSLogger(log_file)
            row = logger.log_event(
                package_id="GHTK-E2E-001",
                label=result.label,
                confidence=result.confidence,
                inference_ms=result.inference_ms,
                is_damaged=result.is_damaged,
            )

            self.assertEqual(row["package_id"], "GHTK-E2E-001")
            self.assertTrue(log_file.exists())


if __name__ == "__main__":
    unittest.main()
