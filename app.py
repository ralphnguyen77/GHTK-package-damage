"""
Giao diện bản mẫu (MVP) giám sát & phân loại kiện hàng tại trạm soi GHTK.
Chạy local hoặc deploy Web: streamlit run app.py
"""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps, UnidentifiedImageError

from src.inference import PackageClassifier
from src.notifier import WMSLogger, send_telegram_alert

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="GHTK - Giám sát kiện hàng AI",
    page_icon="📦",
    layout="wide",
)


def _find_best_model(models_dir: Path) -> Path | None:
    best_pt = models_dir / "best.pt"
    if best_pt.exists():
        return best_pt
    candidates = sorted(models_dir.glob("*.pt"))
    return candidates[0] if candidates else None


def _get_secret(key: str) -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


@st.cache_resource
def load_classifier(model_path_str: str | None) -> PackageClassifier:
    path = Path(model_path_str) if model_path_str else None
    return PackageClassifier(model_path=path)


st.title("📦 Hệ thống AI Giám sát & Phân loại Kiện hàng GHTK")
st.caption("Trạm soi cố định (YOLOv8n-cls) + Cảnh báo Telegram + Nhật ký WMS giả lập (Data hộp/wms_incidents.csv)")

with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống")
    threshold = st.slider("Ngưỡng tin cậy cảnh báo lỗi (damaged)", 0.50, 0.95, 0.70, 0.05)
    enable_telegram = st.checkbox("Gửi cảnh báo Telegram khi phát hiện lỗi", value=False)

    selected_model = _find_best_model(PROJECT_ROOT / "Mô hình đã train")
    classifier = load_classifier(str(selected_model) if selected_model else None)
    st.info(f"**Model đang chạy:** `{classifier.backend}`")

log_file = PROJECT_ROOT / "Data hộp" / "wms_incidents.csv"
wms_logger = WMSLogger(log_file)

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Đầu vào Camera / Ảnh trạm soi")
    input_mode = st.radio("Chọn nguồn ảnh:", ["Tải ảnh lên", "Chụp từ Webcam"], horizontal=True)

    uploaded = None
    if input_mode == "Tải ảnh lên":
        uploaded = st.file_uploader("Chọn ảnh kiện hàng (.jpg, .png, .webp)", type=["jpg", "jpeg", "png", "webp"])
    else:
        uploaded = st.camera_input("Chụp ảnh kiện hàng tại trạm soi")

    if uploaded is not None:
        try:
            pil_image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        except (UnidentifiedImageError, ImportError, OSError, ValueError):
            st.error("Tệp tải lên không phải ảnh hợp lệ hoặc bị hỏng. Vui lòng chọn ảnh khác.")
            pil_image = None

        if pil_image is not None:
            st.image(pil_image, caption="Ảnh kiện hàng đầu vào", use_container_width=True)

            if st.button("🔍 Phân tích kiện hàng", type="primary"):
                result = classifier.predict(pil_image, damage_threshold=threshold)
                pkg_id = f"GHTK-{uuid.uuid4().hex[:8].upper()}"

                wms_logger.log_event(
                    package_id=pkg_id,
                    label=result.raw_class,
                    confidence=result.confidence,
                    inference_ms=result.inference_ms,
                    is_damaged=result.is_damaged,
                )

                telegram_status = None
                if result.is_damaged and enable_telegram:
                    buf = io.BytesIO()
                    pil_image.save(buf, format="JPEG")
                    resp = send_telegram_alert(
                        bot_token=_get_secret("TELEGRAM_BOT_TOKEN"),
                        chat_id=_get_secret("TELEGRAM_CHAT_ID"),
                        caption=(
                            f"🚨 [GHTK HUB] Phát hiện kiện hàng MÓP RÁCH!\n"
                            f"Mã: {pkg_id} | Độ tin cậy: {result.confidence * 100:.1f}%"
                        ),
                        image_bytes=buf.getvalue(),
                    )
                    telegram_status = resp

                st.session_state["last_result"] = {
                    "pkg_id": pkg_id,
                    "result": result,
                    "telegram_status": telegram_status,
                }
                if telegram_status is not None and telegram_status.get("ok"):
                    st.toast("Đã gửi cảnh báo Telegram thành công!", icon="✅")

with col_right:
    if "last_result" in st.session_state:
        st.subheader("2. Kết quả phân loại & Tác động WMS")
        last = st.session_state["last_result"]
        res = last["result"]
        pkg_id = last["pkg_id"]
        if res.is_damaged:
            st.error(
                f"🚨 **CẢNH BÁO: KIỆN HÀNG MÓP RÁCH (`damaged` — {res.confidence * 100:.1f}%)**\n\n"
                f"- Mã vận đơn: `{pkg_id}`\n"
                f"- Thời gian suy luận: `{res.inference_ms} ms`\n"
                f"- Hành động: Kích hoạt cần gạt đẩy sang line **Xử lý sự cố** & cập nhật WMS."
            )
            tele = last["telegram_status"]
            if tele is not None:
                if tele.get("ok"):
                    st.caption("✅ Đã gửi cảnh báo Telegram thành công.")
                else:
                    st.warning(f"Chưa gửi được Telegram: {tele.get('error')}")
        else:
            st.success(
                f"✅ **KIỆN HÀNG NGUYÊN VẸN (`intact` — {res.confidence * 100:.1f}%)**\n\n"
                f"- Mã vận đơn: `{pkg_id}`\n"
                f"- Thời gian suy luận: `{res.inference_ms} ms`\n"
                f"- Hành động: Tiếp tục chạy vào bao hàng để giao."
            )

st.divider()
st.subheader("3. Nhật ký đồng bộ WMS giả lập (Data hộp/wms_incidents.csv)")
if log_file.exists():
    df = pd.read_csv(log_file)
    if not df.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Tổng kiện đã quét", len(df))
        damaged_count = int(df["label"].isin(["damaged", "Kien_Mop_Rach"]).sum())
        c2.metric("Số kiện móp rách", damaged_count)
        c3.metric("Tỷ lệ sự cố", f"{(damaged_count / len(df)) * 100:.1f}%")
        st.dataframe(df.iloc[::-1], use_container_width=True)
        st.download_button(
            label="📥 Tải file nhật ký CSV (wms_incidents.csv)",
            data=log_file.read_bytes(),
            file_name="wms_incidents.csv",
            mime="text/csv",
        )
    else:
        st.caption("Chưa có dữ liệu quét nào. Hãy tải ảnh lên và bấm Phân tích.")
