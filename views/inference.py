from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import file_digest
from io import BytesIO
import json
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "ricenet_final.keras"
CONFIG_PATH = ROOT / "final_model_config.json"
UPLOAD_LIMIT_MB = 10
UPLOAD_LIMIT = UPLOAD_LIMIT_MB * 1024 * 1024
MAX_PIXELS = 24_000_000
LOG = logging.getLogger(__name__)


class ScannerError(RuntimeError):
    """An image or model problem the scanner can report to the user."""


@dataclass(frozen=True)
class Analysis:
    scores: tuple[float, ...]
    index: int
    inference_ms: float
    analyzed_at: datetime
    resized_image: Image.Image
    heatmap: Image.Image | None
    explanation_error: str | None


@dataclass
class ScannerModel:
    predictor: object
    classifier: object
    pooling: object
    has_features: bool
    lock: Lock = field(default_factory=Lock)


@st.cache_data(show_spinner=False)
def load_config():
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        checkpoint_hash = config["model_sha256"]
        if (
            config["architecture"] != "ConvNeXt-Tiny"
            or len(set(config["class_names"])) != 4
            or config["image_size"] != [224, 224]
            or not isinstance(config["best_epoch"], int)
            or config["best_epoch"] < 1
            or len(checkpoint_hash) != 64
            or any(character not in "0123456789abcdef" for character in checkpoint_hash)
            or any(config[option] is not False for option in ("class_weighting", "tta", "ensemble"))
        ):
            raise ValueError("Unexpected RiceNet configuration")
        return config
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ScannerError("The locked RiceNet model configuration is missing or invalid.") from exc


def decode_image(contents: bytes) -> Image.Image:
    if not contents:
        raise ScannerError("The uploaded file is empty.")
    if len(contents) > UPLOAD_LIMIT:
        raise ScannerError(f"Choose an image no larger than {UPLOAD_LIMIT_MB} MB.")
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ScannerError("Choose a JPEG or PNG image.")
            if image.width * image.height > MAX_PIXELS:
                raise ScannerError("Choose an image with 24 megapixels or fewer.")
            if getattr(image, "n_frames", 1) != 1:
                raise ScannerError("Choose a single-frame image.")
            image.verify()
        with Image.open(BytesIO(contents)) as image:
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ScannerError("The image could not be decoded. Choose an intact JPEG or PNG file.") from exc


def preprocess(image: Image.Image, size: tuple[int, int]):
    import tensorflow as tf

    # Notebook cells 4, 6 and 44. The backbone normalizes the 0–255 float32 samples.
    cached = image.resize((384, 384), Image.Resampling.LANCZOS)
    with tf.device("/CPU:0"):
        resized = tf.image.resize(np.asarray(cached, dtype=np.uint8), size, method="bilinear", antialias=True)
    return tf.expand_dims(resized, axis=0)


def verify_checkpoint(path: Path, expected_hash: str):
    try:
        with path.open("rb") as checkpoint:
            actual_hash = file_digest(checkpoint, "sha256").hexdigest()
    except FileNotFoundError as exc:
        raise ScannerError("Place ricenet_final.keras in the RiceNet project folder to use the scanner.") from exc
    except OSError as exc:
        raise ScannerError("RiceNet could not read the model checkpoint.") from exc
    if actual_hash != expected_hash:
        raise ScannerError("The model SHA-256 does not match the locked configuration. Use the original RiceNet checkpoint.")


def get_model(config):
    try:
        stat = MODEL_PATH.stat()
    except FileNotFoundError as exc:
        raise ScannerError("Place ricenet_final.keras in the RiceNet project folder to use the scanner.") from exc
    except OSError as exc:
        raise ScannerError("RiceNet could not read the model checkpoint.") from exc
    return _load_model(MODEL_PATH, stat.st_size, stat.st_mtime_ns, config)


@st.cache_resource(show_spinner=False)
def _load_model(path, size_bytes, modified_at, config):
    # File metadata is part of the cache key so replacing the checkpoint triggers verification.
    verify_checkpoint(path, config["model_sha256"])
    try:
        import tensorflow as tf
    except (ImportError, OSError) as exc:
        LOG.exception("Could not import the RiceNet inference runtime")
        raise ScannerError("The inference runtime could not be imported. Install the dependencies listed in requirements.txt.") from exc

    try:
        model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        classifier = model.layers[-1]
        expected_input = (None, *config["image_size"], 3)
        expected_output = (None, len(config["class_names"]))
        if (
            tuple(model.input_shape) != expected_input
            or tuple(model.output_shape) != expected_output
            or tf.as_dtype(model.inputs[0].dtype) != tf.float32
            or tf.as_dtype(model.outputs[0].dtype) != tf.float32
            or not isinstance(classifier, tf.keras.layers.Dense)
            or classifier.get_config()["activation"] != "softmax"
        ):
            raise ValueError("Unexpected RiceNet input, output, or classification head")
        backbone = model.get_layer("convnext_tiny")
        if not isinstance(backbone, tf.keras.Model) or not any(
            isinstance(layer, tf.keras.layers.Normalization) for layer in backbone.layers
        ):
            raise ValueError("Expected a ConvNeXt-Tiny backbone with built-in preprocessing")
    except Exception as exc:
        LOG.exception("Could not load the verified RiceNet checkpoint")
        raise ScannerError("The verified checkpoint could not be loaded. Check the TensorFlow and Keras installation.") from exc

    try:
        pooling = next(layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
        if tuple(pooling.input.shape[1:]) != (7, 7, 768):
            raise ValueError("Unexpected ConvNeXt feature map")
        predictor = tf.keras.Model(model.inputs, [model.outputs[0], pooling.input])
    except (AttributeError, StopIteration, ValueError):
        LOG.exception("Could not expose the RiceNet spatial features")
        return ScannerModel(model, classifier, None, False)
    return ScannerModel(predictor, classifier, pooling, True)


def _gradcam(features, pooling, classifier, index, size):
    import tensorflow as tf
    from matplotlib import colormaps

    # Notebook cells 47–48. Differentiate the pre-softmax class logit with respect to the spatial features.
    features = tf.cast(features, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(features)
        pooled = tf.cast(pooling(features), tf.float32)
        logits = tf.matmul(pooled, tf.cast(classifier.kernel, tf.float32))
        if classifier.use_bias:
            logits += tf.cast(classifier.bias, tf.float32)
        class_score = logits[:, index]
    gradients = tape.gradient(class_score, features)
    if gradients is None or not bool(tf.reduce_all(tf.math.is_finite(gradients))):
        raise ScannerError("The model returned invalid gradients for this image.")
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    positive = tf.maximum(tf.reduce_sum(features[0] * weights[0], axis=-1), 0)
    peak = float(tf.reduce_max(positive))
    if not np.isfinite(peak) or peak <= 0:
        raise ScannerError("The model produced no positive Grad-CAM signal for this image.")
    heatmap = tf.image.resize((positive / peak)[..., tf.newaxis], size, method="bilinear")[:, :, 0].numpy()
    if not np.isfinite(heatmap).all():
        raise ScannerError("The Grad-CAM heatmap could not be normalized.")
    return Image.fromarray(colormaps["jet"](heatmap, bytes=True)[..., :3])


def analyze(image: Image.Image, config) -> Analysis:
    resource = get_model(config)
    size = tuple(config["image_size"])
    try:
        batch = preprocess(image, size)
        with resource.lock:
            started = perf_counter()
            outputs = resource.predictor(batch, training=False)
            tensor, features = outputs if resource.has_features else (outputs, None)
            prediction = tensor.numpy()
            elapsed = (perf_counter() - started) * 1000
    except Exception as exc:
        LOG.exception("RiceNet inference failed")
        raise ScannerError("The model could not analyze this image. Try another image or check the local runtime.") from exc

    if (
        prediction.shape != (1, len(config["class_names"]))
        or not np.isfinite(prediction).all()
        or (prediction < 0).any()
        or (prediction > 1).any()
        or not np.isclose(prediction.sum(), 1.0, atol=1e-3)
    ):
        raise ScannerError("The model returned invalid class probabilities.")
    scores = tuple(float(score) for score in prediction[0])
    index = int(np.argmax(prediction[0]))
    resized = Image.fromarray(np.clip(batch[0].numpy(), 0, 255).astype(np.uint8))
    heatmap, explanation_error = None, None
    if features is None:
        explanation_error = "Grad-CAM is unavailable because the spatial features could not be loaded."
    else:
        try:
            heatmap = _gradcam(features, resource.pooling, resource.classifier, index, size)
        except ScannerError as exc:
            explanation_error = str(exc)
        except Exception:
            LOG.exception("RiceNet Grad-CAM failed")
            explanation_error = "Grad-CAM could not be generated for this image."
    return Analysis(scores, index, elapsed, datetime.now(timezone.utc), resized, heatmap, explanation_error)
