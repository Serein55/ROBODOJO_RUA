"""Prepare a session-local Codex profile with DeepSeek's official model catalog."""

import argparse
from copy import deepcopy
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen


CATALOG_DOC = "https://api-docs.deepseek.com/quick_start/agent_integrations/codex/"


class CodeBlocks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.blocks = []

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.current = []

    def handle_endtag(self, tag):
        if tag == "pre" and self.current is not None:
            self.blocks.append("".join(self.current))
            self.current = None

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)


def fetch_catalog(destination):
    parser = CodeBlocks()
    with urlopen(CATALOG_DOC, timeout=20) as response:
        parser.feed(response.read().decode())
    for block in parser.blocks:
        try:
            catalogue = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(catalogue, dict):
            continue
        if any(
            model.get("slug") == "deepseek-flash" and "image" in model.get("input_modalities", [])
            for model in catalogue.get("models", [])
        ):
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            destination.write_text(json.dumps(catalogue, ensure_ascii=False) + "\n")
            return
    raise RuntimeError("DeepSeek's model catalog has no image-capable deepseek-flash entry")


def ensure_model(destination, model):
    catalogue = json.loads(destination.read_text())
    if any(entry.get("slug") == model for entry in catalogue["models"]):
        return
    template = next(
        entry for entry in catalogue["models"]
        if entry.get("slug") == "deepseek-flash" and "image" in entry.get("input_modalities", [])
    )
    entry = deepcopy(template)
    entry["slug"] = model
    entry["display_name"] = model
    entry["description"] = f"{model} through an OpenAI-compatible Responses API"
    catalogue["models"].insert(0, entry)
    destination.write_text(json.dumps(catalogue, ensure_ascii=False) + "\n")


def write_profile(profile, catalogue, key, mount=None, *, model="deepseek-flash", base_url="https://api.deepseek.com/", effort="low"):
    profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    profile.chmod(0o700)
    if catalogue.resolve() != (profile / "models.json").resolve():
        shutil.copyfile(catalogue, profile / "models.json")
    catalogue_path = str((mount or profile.resolve()) / "models.json")
    config = f'''model = {json.dumps(model)}
model_provider = "deepseek"
model_catalog_json = {json.dumps(catalogue_path)}
model_reasoning_effort = {json.dumps(effort)}
web_search = "disabled"
suppress_unstable_features_warning = true

[model_providers.deepseek]
name = "DeepSeek"
base_url = {json.dumps(base_url)}
wire_api = "responses"
experimental_bearer_token = {json.dumps(key)}
'''
    path = profile / "config.toml"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(config)
    path.chmod(0o600)


def write_chatgpt_profile(profile, auth_source, *, model="gpt-6.2-sol", effort="medium", service_tier=None):
    """Stage an isolated session profile using an existing ChatGPT Codex login (auth.json)."""
    auth_src = Path(auth_source)
    if auth_src.is_dir():
        auth_file = auth_src / "auth.json"
        models_cache = auth_src / "models_cache.json"
    else:
        auth_file = auth_src
        models_cache = auth_src.parent / "models_cache.json"
    if not auth_file.is_file():
        raise FileNotFoundError(f"Codex auth.json not found at {auth_file}")

    profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    profile.chmod(0o700)
    dst_auth = profile / "auth.json"
    shutil.copyfile(auth_file, dst_auth)
    dst_auth.chmod(0o600)
    if models_cache.is_file():
        shutil.copyfile(models_cache, profile / "models_cache.json")
        (profile / "models_cache.json").chmod(0o600)

    tier = (service_tier if service_tier is not None else os.environ.get("RUA_SERVICE_TIER", "")).strip()
    tier_line = f'service_tier = {json.dumps(tier)}\n' if tier else ""
    config = f'''model = {json.dumps(model)}
model_reasoning_effort = {json.dumps(effort)}
{tier_line}web_search = "disabled"
suppress_unstable_features_warning = true
'''
    path = profile / "config.toml"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(config)
    path.chmod(0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com/")
    args = parser.parse_args()
    if not args.catalogue.is_file():
        fetch_catalog(args.catalogue)
    ensure_model(args.catalogue, args.model)
    if args.profile:
        if not args.key_file:
            parser.error("--profile needs --key-file")
        key = args.key_file.read_text().strip()
        if not key or any(char.isspace() for char in key):
            parser.error("Expected a raw API key in --key-file")
        write_profile(args.profile, args.catalogue, key, model=args.model, base_url=args.base_url)


if __name__ == "__main__":
    main()
