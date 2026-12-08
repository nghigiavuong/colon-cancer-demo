from __future__ import annotations

import hashlib
import json

import streamlit as st

from inference import (
    CLASS_TITLES, DEFAULT_CLASSES, load_model_bytes,
    model_architecture, predict, preview_image,
)


DISCLAIMER = (
    "Đây là công cụ hỗ trợ tham khảo, không đảm bảo chính xác 100%. "
    "Kết quả cần được chuyên gia xem xét, đánh giá và không thay thế chẩn đoán chuyên môn."
)

st.set_page_config(
    page_title="Colon AI · Demo phân loại ảnh", page_icon="🔬",
    layout="wide", initial_sidebar_state="expanded",
)
st.markdown("""
<style>
  .stApp { background: #f6f9fc; color: #17334c; }
  .block-container { max-width: 1160px; padding-top: 2.4rem; padding-bottom: 2rem; }
  [data-testid="stSidebar"] { background: #edf5f8; }
  h1, h2, h3 { color: #173f5f; }
  h1 { letter-spacing: -.035em; }
  .demo-eyebrow { color: #087e8b; font-size: .8rem; font-weight: 700;
                   letter-spacing: .16em; margin: 0 0 .55rem; }
  [data-testid="stMetricValue"] { color: #087e8b; }
  [data-testid="stAlert"] { border-radius: 12px; }
  div.stButton > button[kind="primary"] { background: #087e8b; border-color: #087e8b; color: white; }
  div.stButton > button[kind="primary"]:disabled { background: #dce8ed; border-color: #dce8ed; color: #5e7788; }
  [data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 16px; }
  @media (max-width: 640px) {
    .block-container { padding-top: 1.4rem; padding-left: 1rem; padding-right: 1rem; }
  }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=2)
def cached_uploaded_model(payload: bytes):
    return load_model_bytes(payload)


st.markdown('<p class="demo-eyebrow">COLON AI / DEMO NGHIÊN CỨU</p>', unsafe_allow_html=True)
st.title("Phân loại ảnh mô bệnh học đại tràng")
st.info(DISCLAIMER, icon="ℹ️")

model_payload = None
model_key = None
architecture = None
classes = DEFAULT_CLASSES
configuration_error = None

with st.sidebar:
    st.header("Mô hình")
    st.caption("Chọn bản mới đã tải từ Google Drive.")
    uploaded_model = st.file_uploader(
        "Tải mô hình Keras (.keras)", type=["keras"], key="drive_model_upload", max_upload_size=512,
        help="Chọn tệp .keras đầy đủ đã huấn luyện của một trong sáu mô hình trong notebook.",
    )
    if uploaded_model:
        model_payload = uploaded_model.getvalue()
        model_key = "upload:" + hashlib.sha256(model_payload).hexdigest()
        st.caption(f"{uploaded_model.name} · {len(model_payload) / 1024**2:.1f} MB")
    else:
        st.caption("Tải tệp .keras ở ô phía trên để bắt đầu.")

    if model_payload:
        try:
            architecture = model_architecture(model_payload)
            st.caption(f"Đã chọn: {architecture}")
        except (ValueError, OSError) as exc:
            configuration_error = str(exc)
    if configuration_error:
        st.error(configuration_error)
    st.divider()
    st.caption("Mỗi lần thử sử dụng một mô hình. Bạn có thể đổi mô hình để thử lại cùng một ảnh.")

left, right = st.columns([1.05, 1], gap="large")
image_bytes = None
image_name = None
preview = None

with left:
    st.subheader("1. Chọn ảnh")
    upload = st.file_uploader("Chọn ảnh JPG, PNG hoặc BMP", type=["jpg", "jpeg", "png", "bmp"], key="image_upload", max_upload_size=25)
    if upload:
        image_bytes, image_name = upload.getvalue(), upload.name

    if image_bytes:
        try:
            preview = preview_image(image_bytes)
            st.image(preview, caption=image_name, width="stretch")
        except ValueError as exc:
            st.error(str(exc))
    else:
        st.caption("Ảnh bạn chọn sẽ hiển thị tại đây. Ảnh tối đa 25 MB.")

current_key = None
if image_bytes and model_key and not configuration_error:
    current_key = (model_key, hashlib.sha256(image_bytes).hexdigest(), tuple(classes))
if model_key is None:
    st.session_state.pop("prediction", None)

with right:
    st.subheader("2. Xem kết quả")
    with st.container(border=True):
        if architecture:
            st.caption(f"Mô hình: {architecture}")
        run = st.button("Phân tích ảnh", type="primary", width="stretch", disabled=preview is None or current_key is None)
        if run:
            st.session_state.pop("prediction", None)
            try:
                with st.spinner("Đang nạp mô hình và phân tích ảnh…"):
                    handle = cached_uploaded_model(model_payload)
                    result = predict(handle, image_bytes, classes)
                    result["image_name"] = image_name
                    st.session_state["prediction"] = {"key": current_key, "result": result}
            except Exception as exc:
                st.error("Chưa phân tích được ảnh. Kiểm tra tệp mô hình đầy đủ và thứ tự nhãn.")
                with st.expander("Chi tiết lỗi"):
                    st.text(f"{type(exc).__name__}: {str(exc)[:1800]}")

        saved = st.session_state.get("prediction")
        if saved and current_key is not None and saved["key"] == current_key:
            result = saved["result"]
            st.caption("NHÃN DỰ ĐOÁN")
            st.subheader(CLASS_TITLES[result["label"]])
            st.metric("Xác suất của nhãn dự đoán", f"{result['probability']:.2%}")
            st.divider()
            for label, probability in zip(result["class_names"], result["probabilities"]):
                st.write(f"**{CLASS_TITLES[label]}** — {probability:.2%}")
                st.progress(float(probability))
            st.caption("Đây là xác suất do mô hình ước tính, không phải mức bảo đảm kết quả đúng.")
            st.download_button(
                "Tải kết quả", data=json.dumps(result, ensure_ascii=False, indent=2),
                file_name="ket_qua_du_doan.json", mime="application/json", key="download_result",
            )
        else:
            st.write("Kết quả sẽ xuất hiện sau khi bạn chọn mô hình, chọn ảnh và nhấn **Phân tích ảnh**.")

st.divider()
st.caption("Demo nghiên cứu · MobileNetV2 và các mô hình đã huấn luyện · Hai lớp colon_aca / colon_n")
