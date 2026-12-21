import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from views import inference
from views.research import saved_gradcam
from views.shared import load_results


def image_bytes(format="PNG", mode="RGBA"):
    result = io.BytesIO()
    Image.new(mode, (40, 30), color=180).save(result, format=format)
    return result.getvalue()


class UploadTests(unittest.TestCase):
    def test_jpeg_and_png_decode_to_rgb(self):
        for fmt, mode in (("JPEG", "L"), ("PNG", "RGBA")):
            with self.subTest(format=fmt):
                image = inference.decode_image(image_bytes(fmt, mode))
                self.assertEqual((image.mode, image.size), ("RGB", (40, 30)))

    def test_invalid_uploads(self):
        for payload in (b"", b"corrupted png", image_bytes("GIF"), image_bytes()[:45]):
            with self.subTest(payload=payload[:15]), self.assertRaises(inference.ScannerError):
                inference.decode_image(payload)
        with self.assertRaisesRegex(inference.ScannerError, "no larger"):
            inference.decode_image(b"x" * (inference.UPLOAD_LIMIT + 1))

    def test_missing_and_mismatched_checkpoint(self):
        config = inference.load_config()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ricenet_final.keras"
            with patch.object(inference, "MODEL_PATH", path):
                with self.assertRaisesRegex(inference.ScannerError, "Place ricenet_final.keras"):
                    inference.get_model(config)
                path.write_bytes(b"invalid checkpoint")
                with self.assertRaisesRegex(inference.ScannerError, "SHA-256"):
                    inference.get_model(config)


@unittest.skipUnless(inference.MODEL_PATH.is_file(), "Local trained checkpoint required")
class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = inference.load_config()
        data = load_results()
        # This is a rendered test-example crop from cell 48, not an original dataset file.
        examples = saved_gradcam(data["notebook"], data["gradcam"]["source_cell"])
        with Image.open(io.BytesIO(examples[0])) as figure:
            cls.leaf = figure.crop((28, 86, 325, 386)).convert("RGB")

    def test_preprocessing_matches_notebook_operations(self):
        import tensorflow as tf

        expected_cache = self.leaf.resize((384, 384), Image.Resampling.LANCZOS)
        expected = tf.image.resize(np.array(expected_cache), (224, 224), antialias=True)
        batch = inference.preprocess(self.leaf, (224, 224))
        self.assertEqual(tuple(batch.shape), (1, 224, 224, 3))
        self.assertEqual(batch.dtype, tf.float32)
        np.testing.assert_array_equal(batch[0].numpy(), expected.numpy())

    def test_real_prediction_gradcam_and_resource_cache(self):
        self.assertEqual(self.config["class_names"], ["Brown Spot", "Healthy", "Hispa", "Leaf Blast"])
        model = inference.get_model(self.config)
        self.assertIs(model, inference.get_model(self.config))
        result = inference.analyze(self.leaf, self.config)
        self.assertEqual(len(result.scores), 4)
        self.assertTrue(np.isfinite(result.scores).all())
        self.assertAlmostEqual(sum(result.scores), 1.0, places=5)
        self.assertEqual(result.index, int(np.argmax(result.scores)))
        self.assertGreater(result.inference_ms, 0)
        self.assertIsNone(result.explanation_error)
        self.assertIsNotNone(result.heatmap)
        self.assertEqual(result.heatmap.size, (224, 224))
        self.assertGreater(int(np.asarray(result.heatmap).std()), 0)
        with patch.object(inference, "_gradcam", side_effect=inference.ScannerError("No Grad-CAM signal")):
            unavailable = inference.analyze(self.leaf, self.config)
        np.testing.assert_allclose(unavailable.scores, result.scores)
        self.assertIsNone(unavailable.heatmap)
        self.assertEqual(unavailable.explanation_error, "No Grad-CAM signal")
        print(f"Local smoke test: {self.config['class_names'][result.index]}, {result.scores[result.index]:.2%}, {result.inference_ms:.1f} ms")

    def test_runtime_error_message(self):
        model = inference.get_model(self.config)
        with patch.object(model, "predictor", side_effect=RuntimeError("test-only inference error")):
            with self.assertRaisesRegex(inference.ScannerError, "could not analyze"):
                inference.analyze(self.leaf, self.config)
