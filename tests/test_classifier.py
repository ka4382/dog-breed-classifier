import hashlib
import unittest

import numpy as np
from PIL import Image
from tensorflow.keras.utils import img_to_array, load_img

from src.model import CHECKPOINT, SHA256, class_names, load_classifier
from src.predict import predict, preprocess


class ClassifierTests(unittest.TestCase):
    def test_mapping(self):
        names = class_names()
        self.assertEqual(len(names), 20)
        self.assertEqual(names[0], "n02085620-Chihuahua")
        self.assertEqual(names[4], "n02086240-Shih-Tzu")
        self.assertEqual(names[-1], "n02090721-Irish_wolfhound")
        self.assertEqual(len(set(names)), 20)

    def test_keras_preprocessing(self):
        from io import BytesIO

        image = Image.fromarray(np.arange(17 * 31, dtype=np.uint8).reshape(17, 31))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        reference = img_to_array(load_img(buffer, target_size=(224, 224))) / 255.0
        x = preprocess(image)
        self.assertEqual(x.shape, (1, 224, 224, 3))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(x[0], reference)

    def test_checkpoint_and_prediction(self):
        self.assertEqual(hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(), SHA256)
        model = load_classifier()
        self.assertEqual(model.input_shape, (None, 224, 224, 3))
        self.assertEqual(model.output_shape, (None, 20))
        self.assertEqual(model.count_params(), 2424532)
        self.assertEqual(sum(int(np.prod(v.shape)) for v in model.trainable_weights), 166548)
        image = Image.new("RGBA", (360, 180), (225, 117, 23, 255))
        scores = model(preprocess(image), training=False).numpy()[0]
        self.assertTrue(np.isfinite(scores).all())
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=5)
        breed, score = predict(model, image)
        self.assertEqual(breed, class_names()[int(scores.argmax())])
        self.assertAlmostEqual(score, float(scores.max()), places=5)


if __name__ == "__main__":
    unittest.main()
