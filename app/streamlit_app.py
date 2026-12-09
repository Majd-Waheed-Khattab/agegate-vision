import sys
from pathlib import Path

# ضمان التعرف على مجلد src عند التشغيل من أي مسار
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import streamlit as st

from src.config import settings
from src.detector import AgeGateDetector
from src.schemas import PrivacyMode
from src.storage import StorageManager

st.set_page_config(page_title="AgeGate Vision", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_detector() -> AgeGateDetector:
    det = AgeGateDetector()
    det.load_models()
    return det


storage = StorageManager()

st.title("🛡️ AgeGate Vision — Privacy-First Age & Gender Analytics")
st.caption(
    "Powered by InsightFace (`buffalo_l`) & MiVOLO V2. "
    "Note: Age/gender outputs are probabilistic visual estimates, not legal identity verification."
)

# الشريط الجانبي للإعدادات
with st.sidebar:
    st.header("⚙️ Settings")
    age_limit = st.slider(
        "Age Limit Threshold", min_value=10, max_value=30, value=settings.age_limit
    )
    privacy_mode_str = st.selectbox(
        "Privacy Mode",
        options=[mode.value for mode in PrivacyMode],
        index=1,  # minors_only افتراضياً
        help="minors_only blurs detected under-age faces automatically.",
    )
    privacy_mode = PrivacyMode(privacy_mode_str)

    st.divider()
    st.subheader("📊 Global Stats")
    stats = storage.get_summary_stats()
    st.metric("Total Scans", stats["total_requests"])
    st.metric("Total Minors Flagged", stats["total_minors"])
    st.metric("Avg Latency (ms)", f"{stats['avg_latency_ms']} ms")

# رفع الصورة وتحليلها
uploaded_file = st.file_uploader(
    "Upload an image (JPG, PNG)", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)

    if bgr_image is None:
        st.error("Could not decode the uploaded image.")
    else:
        with st.spinner("Analyzing image..."):
            detector = get_detector()
            annotated_bgr, result = detector.analyze(
                bgr_image, age_limit=age_limit, privacy_mode=privacy_mode
            )
            storage.log_analysis(uploaded_file.name, result)

        # مؤشرات سريعة
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detected Faces", result.total_faces)
        c2.metric("Under-Age Alerts", result.minors_count)
        c3.metric("Borderline (CHECK)", result.check_count)
        c4.metric("Inference Time", f"{result.latency_ms} ms")

        # عرض الصورة الأصلية مقابل النتيجة
        col_orig, col_res = st.columns(2)
        orig_rgb = cv2.cvtColor(detector.preprocess_image(bgr_image), cv2.COLOR_BGR2RGB)
        res_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        col_orig.image(orig_rgb, caption="Original Image", use_container_width=True)
        col_res.image(
            res_rgb,
            caption=f"Analyzed ({privacy_mode.value})",
            use_container_width=True,
        )

        # زر تحميل الصورة الناتجة
        ok, buf = cv2.imencode(".jpg", annotated_bgr)
        if ok:
            st.download_button(
                label="⬇️ Download Annotated Image",
                data=buf.tobytes(),
                file_name=f"analyzed_{uploaded_file.name}",
                mime="image/jpeg",
            )

        # جدول تفاصيل الوجوه
        if result.faces:
            st.subheader("Detected Faces Breakdown")
            st.dataframe(
                [
                    {
                        "Estimated Age": f.estimated_age,
                        "Gender": f.gender,
                        "Status": f.status.value,
                        "Confidence": f.det_score,
                        "BBox": str(f.bbox),
                    }
                    for f in result.faces
                ],
                use_container_width=True,
            )

# عرض أحدث السجلات
with st.expander("🗂️ Recent Analysis Logs (SQLite)"):
    logs = storage.get_recent_logs(limit=15)
    if logs:
        st.dataframe(logs, use_container_width=True)
    else:
        st.info("No logs recorded yet.")
