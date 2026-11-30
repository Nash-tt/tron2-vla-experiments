"""Encode observations and validate the loopback inference contract."""

import base64
import gzip
import io
import json
import math
import urllib.request
import uuid
from urllib.parse import urlsplit

from . import protocol as wire

DEFAULT_URL = "http://127.0.0.1:18770/infer"
IMAGE_FORMATS = ("rgb8", "rgb224", "jpeg224")


def image_bytes(rgb, image_format):
    if image_format == "rgb8":
        return rgb

    from PIL import Image

    image = Image.frombytes("RGB", (640, 480), rgb)
    # Match OpenPI's PIL bilinear resize with centered zero padding for 640x480.
    resized = image.resize((224, 168), Image.Resampling.BILINEAR)
    padded = Image.new("RGB", (224, 224))
    padded.paste(resized, (0, 28))
    if image_format == "rgb224":
        return padded.tobytes()

    output = io.BytesIO()
    padded.save(output, format="JPEG", quality=95)
    return output.getvalue()


def build_request(state, images, image_format):
    if image_format not in IMAGE_FORMATS:
        raise ValueError("Unsupported image format")
    if set(images) != set(wire.IMAGE_KEYS) or any(len(rgb) != 640 * 480 * 3 for rgb in images.values()):
        raise ValueError("Expected the three named packed 640x480 RGB observations")
    return dict(
        version=wire.VERSION, model=wire.MODEL, request_id=uuid.uuid4().hex,
        mode="shadow", prompt=wire.PROMPT, state=state, image_format=image_format,
        images={key: base64.b64encode(image_bytes(rgb, image_format)).decode("ascii")
                for key, rgb in images.items()},
    )


def encode_body(payload):
    raw = json.dumps(payload, allow_nan=False).encode()
    body = gzip.compress(raw, compresslevel=1)
    if max(len(raw), len(body)) > wire.MAX_BODY:
        raise ValueError("Request exceeds server body limit")
    return body


def validate_response(result, request_id):
    fields = dict(version=wire.VERSION, model=wire.MODEL, request_id=request_id,
                  mode="shadow", fps=wire.FPS, action_semantics="absolute",
                  action_shape=[wire.HORIZON, wire.DIMENSIONS])
    if (not isinstance(result, dict) or result.get("executable") is not False
            or any(result.get(key) != value for key, value in fields.items())):
        raise ValueError("Unexpected inference response metadata")
    actions = result.get("actions")
    if not isinstance(actions, list) or len(actions) != wire.HORIZON:
        raise ValueError("Unexpected action horizon")
    for row in actions:
        if (not isinstance(row, list) or len(row) != wire.DIMENSIONS
                or not all(type(x) in (int, float) and math.isfinite(x) for x in row)):
            raise ValueError("Expected finite numeric actions")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Inference endpoint redirected the request")


def make_opener(url):
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path != "/infer":
        raise ValueError("Use an HTTP loopback /infer URL and an SSH tunnel for remote inference")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Unexpected inference URL components")
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def send_request(url, opener, payload, body):
    post = urllib.request.Request(url, data=body, method="POST",
                                  headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    with opener.open(post, timeout=120) as reply:
        if reply.status != 200 or reply.geturl() != url:
            raise ValueError("Unexpected inference HTTP response")
        raw = reply.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Inference response exceeds 1 MB")
    result = json.loads(raw)
    validate_response(result, payload["request_id"])
    return result


def write_json(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")
