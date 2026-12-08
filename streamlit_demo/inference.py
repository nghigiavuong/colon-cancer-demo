"""Load the project's saved Keras models and reproduce notebook preprocessing."""
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_MODELS = (
    "CNN_Baseline", "MobileNetV2", "ResNet50", "DenseNet121",
    "EfficientNetB0", "InceptionV3",
)
DEFAULT_CLASSES = ("colon_aca", "colon_n")
CLASS_TITLES = {
    "colon_aca": "Ung thư biểu mô tuyến đại tràng",
    "colon_n": "Mô đại tràng lành tính",
}


def read_classes(payload: bytes) -> tuple[str, ...]:
    try:
        names = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Tệp nhãn phải là JSON hợp lệ, ví dụ [\"colon_aca\", \"colon_n\"].") from exc
    if (not isinstance(names, list) or len(names) != 2
            or not all(isinstance(name, str) for name in names)
            or set(names) != set(DEFAULT_CLASSES)):
        raise ValueError("Tệp nhãn phải chứa đúng colon_aca và colon_n, theo thứ tự đầu ra lúc train.")
    return tuple(names)


def model_architecture(source: Path | bytes) -> str:
    stream = BytesIO(source) if isinstance(source, bytes) else source
    try:
        with ZipFile(stream) as archive:
            info = archive.getinfo("config.json")
            if info.file_size > 8 * 1024 * 1024:
                raise ValueError("Cấu hình mô hình quá lớn.")
            config = json.loads(archive.read(info))
    except (BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("Cần tệp mô hình đầy đủ .keras, không phải tệp chỉ chứa trọng số .weights.h5.") from exc
    if not isinstance(config, dict) or not isinstance(config.get("config"), dict):
        raise ValueError("Cấu hình trong tệp .keras không hợp lệ.")
    name = config["config"].get("name")
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            "Mô hình không thuộc sáu mô hình của notebook: "
            + ", ".join(SUPPORTED_MODELS)
            + f". Tên trong tệp: {name!r}."
        )
    return name


@dataclass
class LoadedModel:
    model: Any
    architecture: str
    image_size: tuple[int, int]
    lock: Any = field(default_factory=threading.Lock)


def load_model_file(path: Path) -> LoadedModel:
    architecture = model_architecture(path)
    import keras

    preprocessors = {
        "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
        "ResNet50": keras.applications.resnet50.preprocess_input,
        "DenseNet121": keras.applications.densenet.preprocess_input,
        "EfficientNetB0": keras.applications.efficientnet.preprocess_input,
        "InceptionV3": keras.applications.inception_v3.preprocess_input,
    }
    custom = {"preprocess_input": preprocessors[architecture]} if architecture in preprocessors else {}
    # Keep the full saved graph, including EfficientNet's internal preprocessing.
    # No compile/fit, no ImageNet download, no additional input normalization.
    model = keras.models.load_model(str(path), custom_objects=custom, compile=False, safe_mode=True)
    shape = model.input_shape
    if isinstance(shape, list) or len(shape) != 4 or shape[-1] != 3:
        raise ValueError("Mô hình phải có một đầu vào ảnh RGB.")
    if shape[1] is None or shape[2] is None:
        raise ValueError("Mô hình phải lưu kích thước ảnh đầu vào cụ thể.")
    if isinstance(model.output_shape, list) or model.output_shape[-1] != 2:
        raise ValueError("Demo này cần mô hình có hai đầu ra Softmax.")
    if getattr(getattr(model.layers[-1], "activation", None), "__name__", None) != "softmax":
        raise ValueError("Lớp cuối phải dùng Softmax như notebook đã huấn luyện.")
    return LoadedModel(model, architecture, (int(shape[1]), int(shape[2])))


def load_model_bytes(payload: bytes) -> LoadedModel:
    model_architecture(payload)
    # Close before Keras opens the file: required on Windows.
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as temporary:
        temporary.write(payload)
        path = Path(temporary.name)
    try:
        return load_model_file(path)
    finally:
        path.unlink(missing_ok=True)


def preview_image(payload: bytes) -> Image.Image:
    if len(payload) > 25 * 1024 * 1024:
        raise ValueError("Ảnh tối đa 25 MB. Hãy chọn một ảnh nhỏ hơn.")
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format not in {"JPEG", "PNG", "BMP"}:
                raise ValueError("Vui lòng chọn ảnh JPG, PNG hoặc BMP.")
            if image.width * image.height > 40_000_000:
                raise ValueError("Ảnh quá lớn; hãy dùng ảnh dưới 40 triệu pixel.")
            return image.convert("RGB").copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy chọn một tệp JPG, PNG hoặc BMP hợp lệ.") from exc


def prepare_image(payload: bytes, image_size: tuple[int, int]):
    import tensorflow as tf

    # Match decode_and_resize in the training notebook, including JPEG decoder.
    image = tf.io.decode_image(payload, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.cast(tf.image.resize(image, image_size), tf.float32)
    return tf.expand_dims(image, axis=0)


def predict(handle: LoadedModel, payload: bytes, class_names: tuple[str, ...]) -> dict:
    if len(class_names) != 2 or set(class_names) != set(DEFAULT_CLASSES):
        raise ValueError("Thứ tự nhãn không hợp lệ.")
    preview_image(payload)
    batch = prepare_image(payload, handle.image_size)
    with handle.lock:
        probabilities = np.asarray(handle.model(batch, training=False), dtype=np.float64)
    if probabilities.shape != (1, 2) or not np.isfinite(probabilities).all():
        raise ValueError("Mô hình trả về kết quả không hợp lệ.")
    row = probabilities[0]
    if (row < 0).any() or (row > 1).any() or not np.isclose(row.sum(), 1.0, atol=1e-4):
        raise ValueError("Đầu ra mô hình không phải hai xác suất Softmax hợp lệ.")
    predicted = int(row.argmax())
    return {
        "model": handle.architecture,
        "class_names": list(class_names),
        "probabilities": row.tolist(),
        "label": class_names[predicted],
        "probability": float(row[predicted]),
        "image_size": list(handle.image_size),
    }
