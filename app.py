"""
GHTK - Trạm kiểm tra ngoại quan kiện hàng.
Chạy: streamlit run app.py
Giao diện, định dạng và dashboard được đặt trong file này để giữ cấu trúc dự án.
"""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from datetime import datetime
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from src.inference import PackageClassifier, load_rgb_image_safe
from src.notifier import VN_TZ, WMSLogger, send_telegram_alert


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="GHTK | Kiểm tra kiện hàng",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="auto",
)

# Giao diện nội bộ: tông trung tính, điểm nhấn xanh và các icon nét.
st.markdown("""
<style>
:root{
 --surface:#fff;--canvas:#f5f6f7;--text:#202b26;--muted:#65716a;--line:#e1e6e3;
 --green:#087c4b;--green-bg:#edf6ef;--red:#b23c3e;--warning:#875c19;
}
.stApp,[data-testid="stAppViewContainer"]{background:var(--canvas);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stAppDeployButton"],.stDeployButton{display:none!important;visibility:hidden!important;}
[data-testid="stMainBlockContainer"],.main .block-container,[data-testid="stAppViewContainer"] .block-container{
 max-width:1430px;padding:2.25rem 2.45rem 2.5rem;
}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line);}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:0!important;}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{height:2rem!important;min-height:2rem!important;}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],[data-testid="stSidebar"] [data-testid="stSidebarContent"] .block-container{padding-top:0.65rem!important;}
[data-testid="stSidebar"] .main-brand{margin-top:0!important;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] h3{color:#303d34;}
.brand{display:flex;align-items:center;gap:13px;margin:6px 0 32px;}
.brand-mark{width:43px;height:43px;display:grid;place-items:center;border-radius:9px;background:#087c4b;color:#fff;flex:none;}
.brand-name{font-size:22px;font-weight:800;color:#087c4b;letter-spacing:-1px;line-height:1.1;}
.brand-sub{font-size:12px;color:#6a776e;margin-top:4px;white-space:nowrap;}
.nav-label,.sidebar-label{font-size:11px;color:#869087;letter-spacing:.6px;font-weight:650;text-transform:uppercase;margin-bottom:7px;}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:5px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]{
 width:100%;padding:10px 12px;border-radius:7px;min-height:43px;gap:10px;cursor:pointer;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover{background:#f2f5f2;}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked){background:#eaf4ec;box-shadow:inset 3px 0 #087c4b;}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p{color:#076d41;font-weight:650;}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]>div:first-child{position:absolute;opacity:0;width:1px;height:1px;overflow:hidden;}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:focus-within{outline:2px solid #29945d;outline-offset:1px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]::before{
 content:"";display:inline-block;flex:0 0 17px;height:17px;background:currentColor;
 mask-size:contain;mask-repeat:no-repeat;mask-position:center;
 -webkit-mask-size:contain;-webkit-mask-repeat:no-repeat;-webkit-mask-position:center;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-child(1)::before{
 mask-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-child(2)::before{
 mask-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7V5a2 2 0 0 1 2-2h2m10 0h2a2 2 0 0 1 2 2v2m0 10v2a2 2 0 0 1-2 2h-2m-10 0H5a2 2 0 0 1-2-2v-2M7 12h10'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-child(3)::before{
 mask-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M8 3h8a2 2 0 0 1 2 2v16H6V5a2 2 0 0 1 2-2Zm1 5h6m-6 4h6m-6 4h6'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-child(4)::before{
 mask-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M4 7h16M4 17h16'/%3E%3Ccircle cx='8' cy='7' r='3' fill='white'/%3E%3Ccircle cx='16' cy='17' r='3' fill='white'/%3E%3C/svg%3E");
}
.side-box{border-top:1px solid var(--line);padding:19px 0;margin:24px 0 0;}
.side-status{display:flex;align-items:center;gap:8px;color:#39473e;font-size:13px;font-weight:600;margin:10px 0 6px;}
.side-dot{height:8px;width:8px;border-radius:50%;background:#2e9b60;flex:none;}
.side-dot.demo{background:#d29941;}
.side-detail{font-size:12px;color:#79857c;overflow-wrap:anywhere;}
.side-note{color:#77837a;font-size:12px;line-height:1.65;margin-top:22px;}
.top-header{display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap;margin-bottom:14px;}
.page-title{font-size:clamp(24px,2.7vw,32px);font-weight:730;color:#202b26;letter-spacing:-.6px;line-height:1.25;margin:0 0 6px;}
.page-description{font-size:14px;color:var(--muted);line-height:1.55;}
.status-pill{display:flex;align-items:center;gap:7px;color:#54735e;font-size:12px;font-weight:600;white-space:nowrap;}
.status-pill.demo{color:#916317;}
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden;margin:0 0 10px;}
.kpi{padding:20px 21px;min-height:110px;border-right:1px solid var(--line);}
.kpi:last-child{border-right:0;}
.kpi-top{display:flex;justify-content:space-between;align-items:center;gap:9px;}
.kpi-label{color:#637068;font-size:13px;font-weight:550;}
.kpi-icon{display:grid;place-items:center;color:#829187;flex:none;}
.kpi-icon.good{color:#087c4b;}.kpi-icon.bad{color:#b23c3e;}.kpi-icon.ratio{color:#98723a;}
.kpi-value{font-size:clamp(25px,2.6vw,34px);font-weight:700;color:#24352b;line-height:1.2;margin:9px 0 4px;letter-spacing:-.7px;font-variant-numeric:tabular-nums;}
.kpi-value.good{color:#087c4b;}.kpi-value.bad{color:#b23c3e;}.kpi-value.ratio{color:#875c19;}
.kpi-foot{font-size:11px;color:#66746a;}
.section-title{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin:19px 0 3px;}
.section-title h2{font-size:18px;line-height:1.4;color:#26352b;font-weight:680;padding:0;margin:0;letter-spacing:-.1px;}
.section-sub{font-size:12px;color:#66746a;}
.card-title{display:flex;align-items:center;gap:8px;font-size:16px;color:#2c3b31;font-weight:650;margin:0 0 4px;}
.card-sub{font-size:12px;color:#65736a;margin-bottom:10px;}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid var(--line)!important;border-radius:10px!important;box-shadow:none!important;}
[data-testid="stVerticalBlock"][height="auto"][border="true"]{background:#fff;border-radius:10px!important;}
[data-testid="stFileUploaderDropzone"]{background:#fafcfb!important;border:1px dashed #b9c9bc!important;border-radius:7px;padding:19px 14px;}
[data-testid="stFileUploaderDropzone"] button{border-radius:6px!important;}
.stApp [data-testid="stButton"] button,.stApp [data-testid="stDownloadButton"] button{border-radius:7px;font-weight:600;min-height:42px;transition:background .15s;}
.stApp button[kind="primary"],.stApp button[data-testid="stBaseButton-primary"]{background:#087c4b!important;border-color:#087c4b!important;color:#fff!important;}
.stApp button[kind="primary"]:hover:not(:disabled),.stApp button[data-testid="stBaseButton-primary"]:hover:not(:disabled){background:#08663f!important;}
.stApp button[kind="primary"]:disabled,.stApp button[data-testid="stBaseButton-primary"]:disabled{opacity:.5;}
.stApp button:focus-visible,.stApp input:focus-visible{outline:2px solid #2e9b60;outline-offset:2px;}
[data-testid="stImage"] img{border-radius:7px;object-fit:contain;}
.placeholder{min-height:205px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;gap:8px;background:#fafbfa;border:1px dashed #d3ded5;border-radius:7px;padding:22px;}
.placeholder-icon{display:grid;place-items:center;color:#8da393;width:40px;height:40px;margin-bottom:4px;}
.placeholder-title{font-size:14px;font-weight:650;color:#44564a;}
.placeholder-desc{font-size:12px;color:#65736a;line-height:1.55;max-width:280px;}
.result-banner{padding:14px 16px;border-radius:7px;background:#eef7f0;border:1px solid #d4e8d7;display:flex;align-items:center;gap:12px;}
.result-banner.bad{background:#fdf0f0;border-color:#f0d0d0;}
.result-icon{display:grid;place-items:center;flex:none;color:#087c4b;width:33px;height:33px;}
.result-banner.bad .result-icon{color:#b23c3e;}
.result-title{font-size:17px;line-height:1.3;font-weight:700;color:#0d7044;}
.result-banner.bad .result-title{color:#b23c3e;}
.result-sub{font-size:12px;color:#637068;margin-top:4px;}
.result-scores{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:14px 0;}
.result-score{padding:13px 14px;}
.result-score:first-child{border-right:1px solid var(--line);}
.score-label{font-size:12px;color:#78857b;}
.score-value{font-size:25px;color:#263b2d;font-weight:680;letter-spacing:-.35px;line-height:1.5;font-variant-numeric:tabular-nums;}
.conf-track{height:5px;border-radius:99px;background:#e8eee9;overflow:hidden;margin:7px 0;}
.conf-fill{height:100%;background:#14844d;border-radius:99px;}.conf-fill.bad{background:#bc4448;}
.result-meta{display:flex;justify-content:space-between;gap:12px;font-size:12px;color:#77847b;margin:7px 0;line-height:1.55;}
.result-meta strong{color:#344a3a;text-align:right;overflow-wrap:anywhere;}
.action-box{border-top:1px solid var(--line);padding:13px 0 0;margin-top:13px;}
.action-label{font-size:11px;color:#839086;font-weight:650;margin-bottom:5px;}
.action-body{font-size:14px;line-height:1.5;color:#31483a;font-weight:550;}
.telegram-note{font-size:12px;margin-top:12px;color:#78877d;}
.chart-empty{padding:54px 15px;text-align:center;color:#7e8c82;background:#fafbfa;border:1px dashed #dbe4dc;border-radius:7px;font-size:13px;line-height:1.65;}
.chart-empty strong{color:#4a6050;font-weight:600;}
.history-note{font-size:12px;color:#758379;}
.device-line{display:flex;align-items:center;justify-content:space-between;gap:10px;border-top:1px solid var(--line);padding:12px 0;font-size:13px;color:#66746a;}
.device-line strong{color:#344a3a;text-align:right;overflow-wrap:anywhere;}
@media(max-width:1050px){
 .kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
 .kpi:nth-child(2){border-right:0;}.kpi:nth-child(-n+2){border-bottom:1px solid var(--line);}
 [data-testid="stMainBlockContainer"],.main .block-container,[data-testid="stAppViewContainer"] .block-container{padding-left:1.35rem;padding-right:1.35rem;}
}
@media(max-width:640px){
 [data-testid="stMainBlockContainer"],.main .block-container,[data-testid="stAppViewContainer"] .block-container{padding:2.8rem 1rem 1.5rem;}
 .top-header{gap:8px;}.kpi{padding:13px;min-height:96px;}.kpi-label{font-size:12px;}
 .kpi-foot{font-size:10px;}.kpi-icon svg{width:17px;height:17px;}.score-value{font-size:20px;}
}

/* Analytics layout */
.st-key-volume_chart,.st-key-quality_chart{
 background:#fff!important;border:1px solid #e1e6e3!important;border-radius:12px!important;
 min-height:385px;
}
.st-key-volume_chart [data-testid="stVerticalBlock"],.st-key-quality_chart [data-testid="stVerticalBlock"]{gap:.65rem;}
.analytics-title{font-size:16px;font-weight:680;color:#26352b;letter-spacing:-.15px;}
.analytics-sub{font-size:12px;color:#64736a;margin-top:4px;line-height:1.45;}
.analytics-period{font-size:12px;color:#64736a;}
.analytics-metric{display:flex;align-items:baseline;gap:8px;margin:9px 0 0;}
.analytics-metric strong{font-size:27px;font-weight:700;color:#26352b;letter-spacing:-.6px;font-variant-numeric:tabular-nums;}
.analytics-metric span{font-size:12px;color:#65736a;}
.analytics-legend{display:flex;flex-wrap:wrap;gap:17px;padding:6px 0 0;font-size:12px;color:#56675d;}
.legend-item{display:flex;align-items:center;gap:6px;}
.legend-dot{width:9px;height:9px;flex:none;border-radius:2px;display:inline-block;}
.analytics-breakdown{border-top:1px solid #e7ece8;margin-top:3px;}
.breakdown-row{display:grid;grid-template-columns:1fr auto auto;align-items:center;gap:12px;padding:9px 0;border-bottom:1px solid #edf1ee;font-size:13px;color:#536459;}
.breakdown-row:last-child{border-bottom:0;}
.breakdown-row strong{font-weight:650;color:#263b2d;font-variant-numeric:tabular-nums;}
.breakdown-percent{min-width:49px;text-align:right;color:#65736a;font-variant-numeric:tabular-nums;}
.analytics-empty{height:245px;display:grid;place-items:center;text-align:center;color:#6b796f;font-size:13px;line-height:1.55;background:#fafbf9;border:1px dashed #dfe6e0;border-radius:8px;}
@media(max-width:640px){.st-key-volume_chart,.st-key-quality_chart{min-height:0;}.analytics-legend{gap:10px;font-size:11px;}.breakdown-row{gap:8px;}}

.st-key-navigation_menu [data-testid="stVerticalBlock"]{gap:3px!important;}
.st-key-navigation_menu [data-testid="stButton"] button{
  background:transparent!important;color:#26332c!important;border:0!important;
  border-radius:8px!important;box-shadow:none!important;min-height:40px;
  justify-content:flex-start!important;padding:8px 12px!important;font-weight:500!important;
}
.st-key-navigation_menu [data-testid="stButton"] button p{font-size:14px!important;}
.st-key-navigation_menu [data-testid="stButton"] button:hover{background:#f0f3f1!important;}
.st-key-navigation_menu [data-testid="stButton"] button[kind="primary"],
.st-key-navigation_menu [data-testid="stButton"] button[data-testid="stBaseButton-primary"]{
 background:#e9f2eb!important;color:#145c35!important;font-weight:650!important;
}
.st-key-navigation_menu button:focus-visible{outline:2px solid #14824b!important;outline-offset:1px;}
.main-brand{display:flex;align-items:center;gap:12px;padding:0;margin:4px 0 25px;}.main-brand img{width:48px;height:48px;object-fit:cover;border-radius:10px;}.main-brand-name{font-size:23px;line-height:1.15;font-weight:800;color:#111;letter-spacing:-.6px;}.main-brand-sub{font-size:13px;color:#65716a;margin-top:4px;}
</style>
""", unsafe_allow_html=True)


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


def esc(value: object) -> str:
    return escape(str(value), quote=True)


ICONS = {
    "box": '<path d="M12 3 3 7.5v9L12 21l9-4.5v-9L12 3Z"/><path d="M3 7.5 12 12l9-4.5M12 12v9M7.5 5.25l9 4.5"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "alert": '<path d="M10.3 4.9 2.6 18.2A1.8 1.8 0 0 0 4.2 21h15.6a1.8 1.8 0 0 0 1.6-2.8L13.7 4.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4m0 4h.01"/>',
    "percent": '<path d="m19 5-14 14"/><circle cx="7" cy="7" r="2.5"/><circle cx="17" cy="17" r="2.5"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2m10 0h2a2 2 0 0 1 2 2v2m0 10v2a2 2 0 0 1-2 2h-2m-10 0H5a2 2 0 0 1-2-2v-2M7 12h10"/>',
    "list": '<path d="M8 3h8a2 2 0 0 1 2 2v16H6V5a2 2 0 0 1 2-2Zm1 5h6m-6 4h6m-6 4h6"/>',
}


def icon(name: str, size: int = 20) -> str:
    return (
        f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICONS.get(name, ICONS["box"])}</svg>'
    )


def section_title(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-title"><h2>{esc(title)}</h2>'
        f'<span class="section-sub">{esc(subtitle)}</span></div>',
        unsafe_allow_html=True,
    )


def card_title(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="card-title">{esc(title)}</div>'
        f'<div class="card-sub">{esc(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, description: str, icon_name: str = "box") -> None:
    st.markdown(
        f'<div class="placeholder"><div class="placeholder-icon">{icon(icon_name, 32)}</div>'
        f'<div class="placeholder-title">{esc(title)}</div>'
        f'<div class="placeholder-desc">{esc(description)}</div></div>',
        unsafe_allow_html=True,
    )


def read_history(log_path: Path) -> tuple[pd.DataFrame, str | None]:
    try:
        df = pd.read_csv(log_path, dtype={"package_id": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        df = pd.DataFrame(columns=WMSLogger.FIELDNAMES)
    except (OSError, UnicodeError, pd.errors.ParserError):
        return pd.DataFrame(columns=WMSLogger.FIELDNAMES), "Không thể đọc nhật ký WMS."

    if not set(WMSLogger.FIELDNAMES).issubset(df.columns):
        return pd.DataFrame(columns=WMSLogger.FIELDNAMES), "Nhật ký WMS thiếu một số cột bắt buộc."
    return df, None


def label_status(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower().map({
        "intact": "Nguyên vẹn",
        "kien_nguyen_ven": "Nguyên vẹn",
        "damaged": "Móp rách",
        "kien_mop_rach": "Móp rách",
    }).fillna("Chưa xác định")


def fmt_count(number: int) -> str:
    return f"{number:,}".replace(",", ".")


def render_kpis(df: pd.DataFrame) -> None:
    status = label_status(df["label"])
    total = len(df)
    intact = int(status.eq("Nguyên vẹn").sum())
    damaged = int(status.eq("Móp rách").sum())
    ratio = f"{damaged / total * 100:.1f}%" if total else "—"
    cards = [
        ("Tổng kiện đã quét", fmt_count(total), "box", "neutral", "Toàn bộ nhật ký WMS"),
        ("Kiện nguyên vẹn", fmt_count(intact), "check", "good", "Cho phép chuyển chặng"),
        ("Kiện móp rách", fmt_count(damaged), "alert", "bad", "Cần xử lý sự cố"),
        ("Tỷ lệ sự cố", ratio, "percent", "ratio", "Kiện lỗi / tổng kiện"),
    ]
    html = "".join(
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-label">{esc(label)}</span>'
        f'<span class="kpi-icon {tone}">{icon(icon_name)}</span></div>'
        f'<div class="kpi-value {tone}">{esc(value)}</div>'
        f'<div class="kpi-foot">{esc(foot)}</div></div>'
        for label, value, icon_name, tone, foot in cards
    )
    st.markdown(f'<div class="kpi-grid">{html}</div>', unsafe_allow_html=True)


def render_result(last: dict) -> None:
    res = last["result"]
    damaged = bool(res.is_damaged)
    tone = " bad" if damaged else ""
    title = "Kiện hàng móp rách (damaged)" if damaged else "Kiện hàng nguyên vẹn (intact)"
    recommendation = (
        "Tạm dừng giao và chuyển sang khu vực xử lý sự cố."
        if damaged else "Tiếp tục vào bao hàng để chuyển chặng."
    )
    confidence = float(res.confidence) * 100
    progress = max(0.0, min(100.0, confidence))
    telegram = last["telegram_status"]
    st.markdown(
        f'<div class="result-banner{tone}"><div class="result-icon">{icon("alert" if damaged else "check", 28)}</div>'
        f'<div><div class="result-title">{title}</div>'
        f'<div class="result-sub">Mã kiện: {esc(last["pkg_id"])}</div></div></div>'
        '<div class="result-scores"><div class="result-score">'
        f'<div class="score-label">Độ tin cậy</div><div class="score-value">{confidence:.1f}%</div>'
        f'<div class="conf-track"><div class="conf-fill{tone}" style="width:{progress:.1f}%"></div></div></div>'
        f'<div class="result-score"><div class="score-label">Thời gian suy luận</div>'
        f'<div class="score-value">{float(res.inference_ms):.2f} <span style="font-size:12px">ms</span></div></div></div>'
        f'<div class="result-meta"><span>Ngưỡng phân loại đã dùng</span><strong>{last["threshold"]:.0%}</strong></div>'
        f'<div class="result-meta"><span>Mô hình</span><strong>{esc(res.model_name)}</strong></div>'
        '<div class="action-box"><div class="action-label">HÀNH ĐỘNG WMS GIẢ LẬP</div>'
        f'<div class="action-body">{esc(recommendation)}</div></div>',
        unsafe_allow_html=True,
    )
    if res.model_name == "demo_heuristic":
        st.warning("Kết quả được tạo bằng chế độ demo dự phòng. Chưa sử dụng mô hình đã huấn luyện.")
    if damaged:
        if telegram is None:
            st.markdown('<div class="telegram-note">Telegram · Chưa bật cảnh báo khi phân tích</div>', unsafe_allow_html=True)
        elif telegram.get("ok"):
            st.success("Đã gửi cảnh báo Telegram.")
        else:
            # Không hiển thị URL lỗi có thể chứa token của bot.
            message = "Chưa gửi được cảnh báo Telegram. Kiểm tra cấu hình bot hoặc kết nối mạng."
            if telegram.get("status_code"):
                message += f' (HTTP {telegram["status_code"]})'
            st.warning(message)


CHART_STATUSES = ["Nguyên vẹn", "Móp rách", "Chưa xác định"]
CHART_COLORS = ["#14824b", "#ce5858", "#a4afa7"]


def chart_window(df: pd.DataFrame, days: int, today: pd.Timestamp | None = None):
    """Calendar dates in local Vietnam time, with zero-filled days."""
    today = (today if today is not None else
             pd.Timestamp(datetime.now(VN_TZ).replace(tzinfo=None))).normalize()
    dates = pd.date_range(today - pd.Timedelta(days=days - 1), today, freq="D")
    chart_data = df.copy()
    chart_data["Trạng thái"] = label_status(chart_data["label"])
    chart_data["Ngày"] = pd.to_datetime(chart_data["timestamp"], errors="coerce").dt.normalize()
    selected = chart_data[chart_data["Ngày"].isin(dates)].copy()
    counts = (
        selected.groupby(["Ngày", "Trạng thái"]).size()
        .reindex(pd.MultiIndex.from_product([dates, CHART_STATUSES], names=["Ngày", "Trạng thái"]), fill_value=0)
        .reset_index(name="Số kiện")
    )
    counts["Nhãn ngày"] = counts["Ngày"].dt.strftime("%d/%m")
    counts["Thứ tự"] = counts["Trạng thái"].map(dict(zip(CHART_STATUSES, range(len(CHART_STATUSES)))))
    return selected, counts, dates


def analytics_legend(statuses: list[str]) -> None:
    items = "".join(
        f'<span class="legend-item"><i class="legend-dot" style="background:{CHART_COLORS[CHART_STATUSES.index(status)]}"></i>'
        f'{esc(status)}</span>' for status in statuses
    )
    st.markdown(f'<div class="analytics-legend">{items}</div>', unsafe_allow_html=True)


def quality_breakdown(counts: pd.Series, total: int, statuses: list[str]) -> None:
    rows = ""
    for status in statuses:
        color = CHART_COLORS[CHART_STATUSES.index(status)]
        count = int(counts.get(status, 0))
        pct = f"{count / total * 100:.1f}%" if total else "—"
        rows += (
            f'<div class="breakdown-row"><span class="legend-item"><i class="legend-dot" style="background:{color}"></i>'
            f'{esc(status)}</span><strong>{fmt_count(count)}</strong><span class="breakdown-percent">{pct}</span></div>'
        )
    st.markdown(f'<div class="analytics-breakdown">{rows}</div>', unsafe_allow_html=True)


def render_charts(df: pd.DataFrame) -> None:
    title_col, filter_col = st.columns([3, 1], gap="medium")
    with title_col:
        section_title("Thống kê kiểm tra", "Tổng hợp theo thời gian ghi nhận")
    with filter_col:
        period = st.selectbox(
            "Khoảng thời gian thống kê", ["7 ngày gần nhất", "14 ngày gần nhất"],
            key="chart_period", label_visibility="collapsed",
        )

    days = 7 if period.startswith("7") else 14
    selected, counts, dates = chart_window(df, days)
    total = len(selected)
    status_counts = selected["Trạng thái"].value_counts()
    active_statuses = CHART_STATUSES[:2] + (
        [CHART_STATUSES[2]] if status_counts.get(CHART_STATUSES[2], 0) > 0 else []
    )
    dates_caption = f'{dates[0].strftime("%d/%m/%Y")} – {dates[-1].strftime("%d/%m/%Y")}'
    days_order = dates.strftime("%d/%m").tolist()
    left, right = st.columns([1.7, 1], gap="medium")

    # Streamlit supports named containers in the installed runtime. They let
    # these two panels have a consistent white background without affecting
    # cards elsewhere.
    with left:
        with st.container(border=True, key="volume_chart"):
            st.markdown(
                f'<div class="analytics-title">Lượt kiểm tra theo ngày</div>'
                f'<div class="analytics-sub">{dates_caption}</div>'
                f'<div class="analytics-metric"><strong>{fmt_count(total)}</strong><span>lượt kiểm tra trong kỳ</span></div>',
                unsafe_allow_html=True,
            )
            day_totals = counts.groupby(["Ngày", "Nhãn ngày"], as_index=False)["Số kiện"].sum()
            max_count = int(day_totals["Số kiện"].max())
            x = alt.X(
                "Nhãn ngày:O", sort=days_order, title=None,
                scale=alt.Scale(paddingInner=0.46, paddingOuter=0.28),
                axis=alt.Axis(labelAngle=0, labelFontSize=11, labelPadding=12,
                              domain=False, ticks=False, labelOverlap="greedy"),
            )
            y = alt.Y("Số kiện:Q", title=None, scale=alt.Scale(domain=[0, max(1, max_count * 1.22)], nice=True),
                      axis=alt.Axis(tickMinStep=1, tickCount=5, labelPadding=8, domain=False, ticks=False,
                                    grid=True, gridDash=[3, 3], gridColor="#e4eae5", labelFontSize=11))
            bars = (
                alt.Chart(counts[counts["Trạng thái"].isin(active_statuses)])
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=x, y=y,
                    color=alt.Color("Trạng thái:N", scale=alt.Scale(domain=CHART_STATUSES, range=CHART_COLORS), legend=None),
                    order=alt.Order("Thứ tự:Q", sort="descending"),
                    tooltip=[alt.Tooltip("Ngày:T", title="Ngày", format="%d/%m/%Y"),
                             alt.Tooltip("Trạng thái:N"), alt.Tooltip("Số kiện:Q")],
                )
            )
            labels = (
                alt.Chart(day_totals[day_totals["Số kiện"] > 0])
                .mark_text(dy=-8, fontSize=11, fontWeight=600, color="#44574a")
                .encode(x=x, y=y, text=alt.Text("Số kiện:Q", format="d"))
            )
            volume_chart = (
                (bars + labels).properties(height=245)
                .configure(background="#ffffff")
                .configure_view(stroke=None)
                .configure_axis(labelColor="#64736a", titleColor="#64736a")
            )
            st.altair_chart(volume_chart, use_container_width=True, theme=None)
            analytics_legend(active_statuses)
            if not total:
                st.caption("Chưa ghi nhận lượt kiểm tra trong khoảng thời gian này.")

    with right:
        with st.container(border=True, key="quality_chart"):
            st.markdown(
                '<div class="analytics-title">Tình trạng kiện hàng</div>'
                '<div class="analytics-sub">Tỷ trọng phân loại trong cùng kỳ</div>',
                unsafe_allow_html=True,
            )
            donut_data = pd.DataFrame([
                {"Trạng thái": status, "Số kiện": int(status_counts.get(status, 0)),
                 "Tỷ lệ": float(status_counts.get(status, 0) / total) if total else 0,
                 "Thứ tự": index}
                for index, status in enumerate(CHART_STATUSES) if status in active_statuses
            ])

            if total:
                arcs = (
                    alt.Chart(donut_data[donut_data["Số kiện"] > 0])
                    .mark_arc(innerRadius=59, outerRadius=78, cornerRadius=4, stroke="#fff", strokeWidth=2)
                    .encode(
                        theta=alt.Theta("Số kiện:Q", stack=True),
                        color=alt.Color("Trạng thái:N", scale=alt.Scale(domain=CHART_STATUSES, range=CHART_COLORS), legend=None),
                        order=alt.Order("Thứ tự:Q"),
                        tooltip=[alt.Tooltip("Trạng thái:N"), alt.Tooltip("Số kiện:Q"), alt.Tooltip("Tỷ lệ:Q", format=".1%")],
                    )
                )
            else:
                arcs = alt.Chart(pd.DataFrame({"empty":[1]})).mark_arc(innerRadius=59, outerRadius=78, color="#e6ece7").encode(theta="empty:Q")

            center = alt.Chart(pd.DataFrame({"total":[fmt_count(total)], "note":["Lượt kiểm tra"]}))
            center_number = center.mark_text(fontSize=29, fontWeight=700, dy=-7, color="#263b2d").encode(text="total:N")
            center_note = center.mark_text(fontSize=11, dy=15, color="#65736a").encode(text="note:N")
            donut_chart = (
                (arcs + center_number + center_note).properties(height=180)
                .configure(background="#ffffff").configure_view(stroke=None)
            )
            st.altair_chart(donut_chart, use_container_width=True, theme=None)
            quality_breakdown(status_counts, total, active_statuses)


def render_history(df: pd.DataFrame, log_file: Path) -> None:
    with st.container(border=True):
        if df.empty:
            empty_state("Chưa có lượt kiểm tra", "Tải ảnh và phân tích để tạo nhật ký WMS đầu tiên.", "list")
            return

        history = df.copy()
        history["status"] = label_status(history["label"])
        history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
        query_col, status_col, download_col = st.columns([1.5, 1, 1], gap="medium")
        with query_col:
            search = st.text_input("Tìm mã kiện", placeholder="GHTK-...", key="history_query")
        with status_col:
            statuses = st.selectbox("Trạng thái", ["Tất cả", "Nguyên vẹn", "Móp rách", "Chưa xác định"], key="history_status")
        with download_col:
            st.markdown('<div class="card-sub">Xuất báo cáo đầy đủ</div>', unsafe_allow_html=True)
            if log_file.exists():
                st.download_button(
                    "Tải nhật ký CSV",
                    data=log_file.read_bytes(),
                    file_name="wms_incidents.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        if search.strip():
            history = history[history["package_id"].fillna("").str.contains(search.strip(), case=False, regex=False)]
        if statuses != "Tất cả":
            history = history[history["status"].eq(statuses)]

        st.markdown(
            f'<div class="history-note">Hiển thị {fmt_count(len(history))} / {fmt_count(len(df))} lượt kiểm tra</div>',
            unsafe_allow_html=True,
        )
        if history.empty:
            st.info("Không có kiện hàng phù hợp với bộ lọc.")
            return

        history = history.sort_values("timestamp", ascending=False, na_position="last").copy()
        history["timestamp"] = history["timestamp"].dt.strftime("%d/%m/%Y %H:%M:%S").fillna("—")
        conf = pd.to_numeric(history["confidence"], errors="coerce").mul(100)
        history["confidence"] = conf.map(lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
        ms = pd.to_numeric(history["inference_ms"], errors="coerce")
        history["inference_ms"] = ms.map(lambda x: f"{x:.2f} ms" if pd.notna(x) else "—")
        history["wms_display"] = history["status"].map({
            "Nguyên vẹn": "Cho phép chuyển chặng",
            "Móp rách": "Tạm dừng giao",
        }).fillna(history["wms_status"].fillna("—"))
        history["action_display"] = history["status"].map({
            "Nguyên vẹn": "Tiếp tục vào bao hàng",
            "Móp rách": "Chuyển sang khu xử lý sự cố",
        }).fillna(history["action_taken"].fillna("—"))
        table = history[[
            "timestamp", "package_id", "status", "confidence",
            "inference_ms", "wms_display", "action_display",
        ]].rename(columns={
            "timestamp": "Thời gian", "package_id": "Mã kiện",
            "status": "Kết quả", "confidence": "Độ tin cậy",
            "inference_ms": "Xử lý", "wms_display": "Trạng thái WMS",
            "action_display": "Hành động",
        })
        st.dataframe(table, hide_index=True, use_container_width=True, height=340)


def header(title: str, description: str, demo: bool) -> None:
    st.markdown(
        '<div class="top-header"><div>'
        f'<div class="page-title">{esc(title)}</div>'
        f'<div class="page-description">{esc(description)}</div></div>'
        f'<div class="status-pill{" demo" if demo else ""}"><span class="side-dot{" demo" if demo else ""}"></span>'
        f'{"Chế độ demo" if demo else "Mô hình sẵn sàng"}</div></div>',
        unsafe_allow_html=True,
    )


def render_inspection(classifier, wms_logger: WMSLogger, threshold: float, enable_telegram: bool) -> None:
    col_left, col_right = st.columns([1.12, 1], gap="medium")
    current_image = None
    with col_left:
        with st.container(border=True):
            card_title("Ảnh đầu vào", "Định dạng hỗ trợ: JPG, JPEG, PNG, WEBP")
            input_mode = st.radio(
                "Nguồn ảnh",
                ["Tải ảnh lên", "Chụp từ Webcam"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if input_mode == "Tải ảnh lên":
                uploaded = st.file_uploader("Ảnh kiện hàng", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
            else:
                uploaded = st.camera_input("Chụp ảnh kiện hàng tại trạm soi", label_visibility="collapsed")

            image_key = None
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
                try:
                    loaded_image = load_rgb_image_safe(io.BytesIO(image_bytes))
                except Image.DecompressionBombError:
                    loaded_image = None
                if loaded_image is None:
                    st.error("Tệp tải lên không phải ảnh hợp lệ hoặc bị hỏng. Vui lòng chọn ảnh khác.")
                else:
                    current_image = loaded_image
                    image_key = hashlib.sha256(input_mode.encode("utf-8") + b"\0" + image_bytes).hexdigest()

            # Tránh hiển thị kết quả cũ khi người dùng đổi hoặc bỏ ảnh.
            if st.session_state.get("active_image_key") != image_key:
                st.session_state.pop("last_result", None)
                st.session_state["active_image_key"] = image_key

            if current_image is None:
                empty_state("Chưa có ảnh kiểm tra", "Chọn ảnh kiện hàng hoặc dùng webcam để bắt đầu.", "image")
            else:
                st.image(current_image, caption="Ảnh kiện hàng đầu vào", use_container_width=True)

            analyze = st.button("Phân tích kiện hàng", type="primary", use_container_width=True, disabled=current_image is None)
            if analyze and current_image is not None:
                # Phân loại, WMS, Telegram: giữ luồng nghiệp vụ từ app.py ban đầu.
                with st.spinner("Đang phân tích tình trạng kiện hàng..."):
                    try:
                        result = classifier.predict(current_image, damage_threshold=threshold)
                        pkg_id = f"GHTK-{uuid.uuid4().hex[:8].upper()}"
                        wms_logger.log_event(
                            package_id=pkg_id,
                            label=result.raw_class,
                            confidence=result.confidence,
                            inference_ms=result.inference_ms,
                            is_damaged=result.is_damaged,
                        )
                    except Exception:
                        st.session_state.pop("last_result", None)
                        st.error("Không thể phân tích hoặc lưu kết quả. Kiểm tra mô hình và quyền ghi nhật ký.")
                    else:
                        telegram_status = None
                        if result.is_damaged and enable_telegram:
                            buf = io.BytesIO()
                            current_image.save(buf, format="JPEG")
                            telegram_status = send_telegram_alert(
                                bot_token=_get_secret("TELEGRAM_BOT_TOKEN"),
                                chat_id=_get_secret("TELEGRAM_CHAT_ID"),
                                caption=(
                                    f"🚨 [GHTK HUB] Phát hiện kiện hàng MÓP RÁCH!\n"
                                    f"Mã: {pkg_id} | Độ tin cậy: {result.confidence * 100:.1f}%"
                                ),
                                image_bytes=buf.getvalue(),
                            )
                        st.session_state["last_result"] = {
                            "pkg_id": pkg_id,
                            "result": result,
                            "telegram_status": telegram_status,
                            "threshold": threshold,
                            "image_key": image_key,
                        }
                        if telegram_status is not None and telegram_status.get("ok"):
                            st.toast("Đã gửi cảnh báo Telegram thành công!")

    with col_right:
        with st.container(border=True):
            card_title("Kết quả phân loại", "Kết quả AI và hướng xử lý tại trạm")
            last = st.session_state.get("last_result")
            if last is not None and last.get("image_key") == st.session_state.get("active_image_key"):
                render_result(last)
            else:
                empty_state("Đang chờ kết quả", "Nhấn Phân tích kiện hàng sau khi đã chọn ảnh để xem kết quả và hướng xử lý.", "scan")


def render_settings(classifier, selected_model: Path | None, demo: bool) -> None:
    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        with st.container(border=True):
            card_title("Phân loại ngoại quan", "Thiết lập ngưỡng áp dụng cho lượt kiểm tra tiếp theo")
            value = st.slider(
                "Ngưỡng tin cậy kiện móp rách", 0.50, 0.95,
                value=st.session_state["damage_threshold"], step=0.05, key="threshold_control",
                help="Xác suất kiện móp rách đạt hoặc vượt ngưỡng này sẽ được xếp vào nhóm lỗi.",
            )
            st.session_state["damage_threshold"] = value
            st.caption(f"Ngưỡng hiện tại: {value:.0%}")
            st.divider()
            card_title("Thông báo Telegram", "Cảnh báo sự cố được gửi khi phát hiện kiện lỗi.")
            enabled = st.checkbox(
                "Gửi cảnh báo Telegram khi có lỗi",
                value=st.session_state["telegram_enabled"], key="telegram_control",
            )
            st.session_state["telegram_enabled"] = enabled
            if enabled and not (_get_secret("TELEGRAM_BOT_TOKEN") and _get_secret("TELEGRAM_CHAT_ID")):
                st.warning("Chưa cấu hình đầy đủ Telegram Bot Token và Chat ID.")
            st.caption("Thay đổi được áp dụng trong phiên làm việc hiện tại.")
    with right:
        with st.container(border=True):
            card_title("Thông tin mô hình", "Trạng thái phục vụ suy luận tại trạm kiểm tra")
            st.markdown(
                f'<div class="device-line"><span>Trạng thái</span><strong>{"Demo dự phòng" if demo else "Đang sẵn sàng"}</strong></div>'
                f'<div class="device-line"><span>Backend</span><strong>{esc(classifier.backend)}</strong></div>'
                f'<div class="device-line"><span>Tệp trọng số</span><strong>{esc(selected_model.name if selected_model else "Chưa có")}</strong></div>'
                '<div class="device-line"><span>Nhật ký WMS</span><strong>CSV (giả lập)</strong></div>',
                unsafe_allow_html=True,
            )
            if demo:
                st.warning("Chưa nạp được mô hình đã huấn luyện. Kết quả demo không dùng để quyết định xử lý kiện thực tế.")


# Nạp mô hình AI và chuẩn bị nhật ký theo đúng các module hiện có.
selected_model = _find_best_model(PROJECT_ROOT / "Mô hình đã train")
classifier = load_classifier(str(selected_model) if selected_model else None)
demo = classifier.backend == "demo_heuristic"
log_file = PROJECT_ROOT / "Data hộp" / "wms_incidents.csv"
wms_logger = WMSLogger(log_file)

if "damage_threshold" not in st.session_state:
    st.session_state["damage_threshold"] = 0.70
if "telegram_enabled" not in st.session_state:
    st.session_state["telegram_enabled"] = False

pages = ["Tổng quan", "Kiểm tra kiện hàng", "Nhật ký kiểm tra", "Cấu hình"]
with st.sidebar:
    st.markdown(
        '<div class="main-brand"><img src="data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAsICAoIBwsKCQoNDAsNERwSEQ8PESIZGhQcKSQrKigkJyctMkA3LTA9MCcnOEw5PUNFSElIKzZPVU5GVEBHSEX/2wBDAQwNDREPESESEiFFLicuRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUX/wAARCABAAEADASIAAhEBAxEB/8QAGwAAAgIDAQAAAAAAAAAAAAAAAAMFBgEEBwL/xAAxEAACAgECBQEFBwUAAAAAAAABAgMEAAURBhIhMUFRBxMiYXEUFTJygZGhI1Kx0fD/xAAaAQABBQEAAAAAAAAAAAAAAAABAAIEBQYD/8QAJREAAQMCBQUBAQAAAAAAAAAAAQACEQMSBAUhMUETUWFxkRSB/9oADAMBAAIRAxEAPwBOGGGVqwyMMMaleWQbqvT1OIkBAkDdKwxxr7HZpogfQtg9aRBvtzD1XrguCFwScMMMKcsMwVSzEAAbknxniKxDMP6U0cn5WBzzLLXbnhllj3YbMhcA7HEVtLoVnEtavGrjs69SMOkaroA203TPC27VuLTKYsyoZZHbkhhXu7HsMr1u5LbnaO/LZtSj8VSmeWKL5M3k5va6t61xJQo6ZA01pq7fZ1GwCsSd269Oig5Y9H9mesJWSOxbqUV7tyKZ5CfJJ6Df98e1jrbmiSVe5RgKNRoq13QD239Dt73VJFWLb4eHAR6vY64Ryahp7rLplGxWIPxRGcSRuPp4/TOoR+zGtttNreoM/nkEaj9uU4qx7MpFUmlrk3N4WzArg/qvKccWV/B+rQfkys6G+PJkfFTxxHRbY3KdyqT+JjHuoP1GSEiKoVkYPG45lYeRkTqWlamNVl0GwkcUqqGnnjbdDEfK79dz22PbJeT3aLHDCNoolCL9BkeCNCIKyub4XB4Ws1mEeXaSZ47KLs6Hp9uy1ixBzyNtuSxHbp65tVaVelGY60QiQncgeTjsiU0LkkL/AHje6nfYS7DOkyIJUBry9tr3kAcalWChPHT4y4evS7CNzJVZz4Zl+H+c6hfvwaZUe1aLLChHOyqW5QTtudvA8nwM5LLBDepyU7JIR+quD1Rh2IywaRx7LpMK0+KopNkHKuoxIXjkHq4HVTneg8RYVb5XiWdPoOMEbeQrbS0imNbs67WsSSyXYUjO0gaPlXsV2/798zrOm1dRm002bcldq1pZolSQL71wD8J9R36ZXlscETlp6msV6Rf4m+y32r7/AFUMB/GRtniXh/TpyeHIZNa1jYqk8kjyrFv5Mjk7D5L3yQSBqVcOcGi5xgLX4hkWb2haiyHcV6MUUn5iS3+DkZmYYXqRTGxN7+9bkMtmX+5j4HyHYZjK9zrnFwWQxVYVq7qjduP4jDDDAo6MbHYkjGwO6+h64rDERKBAO6y8VORuaTT6rN6mMf6xgnKJyQokSeiLtisMFoSIndGGGGFFf//Z" alt="Biểu trưng GHTK"/>'
        '<div><div class="main-brand-name">GHTK</div><div class="main-brand-sub">Kiểm soát chất lượng</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-label">Vận hành</div>', unsafe_allow_html=True)
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = pages[0]
    with st.container(key="navigation_menu"):
        for index, (name, symbol) in enumerate(zip(pages, ["dashboard", "document_scanner", "receipt_long", "tune"])):
            st.button(
                name, key=f"nav_item_{index}", icon=f":material/{symbol}:",
                type="primary" if st.session_state["current_page"] == name else "secondary",
                use_container_width=True,
                on_click=lambda target=name: st.session_state.update(current_page=target),
            )
    page = st.session_state["current_page"]
    st.markdown(
        '<div class="side-box"><div class="sidebar-label">Hệ thống</div>'
        f'<div class="side-status"><span class="side-dot{" demo" if demo else ""}"></span>'
        f'{"Demo dự phòng" if demo else "Mô hình hoạt động"}</div>'
        f'<div class="side-detail">{esc(classifier.backend)}</div>'
        f'<div class="side-note">Ngưỡng nhận diện: {st.session_state["damage_threshold"]:.0%}<br>'
        f'Telegram: {"Đã bật" if st.session_state["telegram_enabled"] else "Đã tắt"}</div></div>',
        unsafe_allow_html=True,
    )

if page == "Tổng quan":
    heading_col, action_col = st.columns([4, 1], gap="medium")
    with heading_col:
        header("Tổng quan vận hành", "Theo dõi chất lượng kiện hàng và sự cố tại trạm kiểm tra.", demo)
    with action_col:
        st.button(
            "Kiểm tra kiện hàng", type="primary", use_container_width=True,
            on_click=lambda: st.session_state.update(current_page="Kiểm tra kiện hàng"),
        )
    df, history_error = read_history(log_file)
    if history_error:
        st.warning(history_error)
    render_kpis(df)
    render_charts(df)

elif page == "Kiểm tra kiện hàng":
    header("Kiểm tra kiện hàng", "Tải ảnh hoặc chụp trực tiếp để phân loại tình trạng ngoại quan.", demo)
    render_inspection(classifier, wms_logger, st.session_state["damage_threshold"], st.session_state["telegram_enabled"])

elif page == "Nhật ký kiểm tra":
    header("Nhật ký kiểm tra", "Tra cứu kết quả phân loại và hành động xử lý đã ghi nhận.", demo)
    df, history_error = read_history(log_file)
    if history_error:
        st.warning(history_error)
    render_kpis(df)
    section_title("Danh sách kiện hàng")
    render_history(df, log_file)

elif page == "Cấu hình":
    header("Cấu hình hệ thống", "Quản lý ngưỡng nhận diện và tích hợp cảnh báo.", demo)
    render_settings(classifier, selected_model, demo)
