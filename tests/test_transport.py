import base64
import gzip
import json
import unittest
from unittest.mock import patch

import numpy as np

from tron2_vla import benchmark, protocol, server, transport


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = benchmark.synthetic_images(seed=7)
        cls.state = [0.0] * protocol.DIMENSIONS

    def test_all_formats_round_trip_to_model_inputs(self):
        shapes = {"rgb8": (480, 640, 3), "rgb224": (224, 224, 3), "jpeg224": (224, 224, 3)}
        for image_format, shape in shapes.items():
            with self.subTest(image_format=image_format):
                payload = transport.build_request(self.state, self.images, image_format)
                decoded = json.loads(gzip.decompress(transport.encode_body(payload)))

                def predict(agent, state, images, noise=None):
                    self.assertEqual(state, self.state)
                    self.assertEqual(set(images), set(protocol.IMAGE_KEYS))
                    self.assertTrue(all(image.shape == shape and image.dtype == np.uint8
                                        for image in images.values()))
                    if image_format == "rgb8":
                        self.assertEqual({key: image.tobytes() for key, image in images.items()},
                                         self.images)
                    if image_format == "rgb224":
                        self.assertTrue(all(not image[:28].any() and not image[-28:].any()
                                            for image in images.values()))
                    return np.zeros((protocol.HORIZON, protocol.DIMENSIONS)), 1.0

                with patch.object(server, "predict", predict):
                    result = server.process_request(None, decoded)
                transport.validate_response(result, payload["request_id"])

    def test_reject_wrong_dimensions_before_inference(self):
        payload = transport.build_request(self.state, self.images, "rgb224")
        payload["images"][protocol.IMAGE_KEYS[0]] = base64.b64encode(bytes(48)).decode("ascii")
        with patch.object(server, "predict") as predict, self.assertRaises(ValueError):
            server.process_request(None, payload)
        predict.assert_not_called()

    def test_reject_wrong_response_identity(self):
        payload = transport.build_request(self.state, self.images, "rgb8")
        with patch.object(server, "predict", return_value=(np.zeros((50, 16)), 1)):
            result = server.process_request(None, payload)
        with self.assertRaises(ValueError):
            transport.validate_response(result, "wrong-request-id")

    def test_restrict_inference_to_loopback(self):
        for url in ("http://example.com/infer", "http://127.0.0.1/wrong",
                    "http://user@127.0.0.1/infer", "http://127.0.0.1/infer?relay=1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                transport.make_opener(url)
