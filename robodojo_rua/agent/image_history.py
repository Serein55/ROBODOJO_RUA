"""Bound the inline RGB history while retaining reopenable local files."""

import base64
from binascii import Error
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


def trim_image_history(history, directory, *, prefix, instruction, limit=6):
    """Return a request-safe history without modifying the harness transcript."""
    images = []

    def collect(item):
        if isinstance(item, dict):
            if item.get("type") == "input_image":
                images.append(item)
            else:
                for value in item.values():
                    collect(value)
        elif isinstance(item, list):
            for value in item:
                collect(value)

    collect(history)
    if len(images) <= limit:
        return history
    stale = len(images) - limit
    index = 0

    def visit(item):
        nonlocal index
        if isinstance(item, list):
            return [visit(value) for value in item]
        if not isinstance(item, dict):
            return item
        if item.get("type") != "input_image":
            return {key: visit(value) for key, value in item.items()}
        index += 1
        if index > stale:
            return item
        uri = item.get("image_url", "")
        if isinstance(uri, dict):
            uri = uri.get("url", "")
        if not isinstance(uri, str):
            uri = ""
        header, _, body = uri.partition(",")
        mime = header.removeprefix("data:").removesuffix(";base64")
        if mime not in IMAGE_TYPES or not body:
            return {"type": "input_text", "text": "Earlier image was removed from the inline history. Request a fresh view if needed."}
        try:
            data = base64.b64decode(body, validate=True)
        except (Error, ValueError):
            return {"type": "input_text", "text": "Earlier image was removed from the inline history. Request a fresh view if needed."}
        name = sha256(data).hexdigest()[:24] + IMAGE_TYPES[mime]
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        if not path.exists():
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                stream.write(data)
            Path(stream.name).replace(path)
        return {"type": "input_text", "text": f"Earlier image saved at {prefix}{name}. {instruction}"}

    return visit(history)
