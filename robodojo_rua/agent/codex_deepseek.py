"""OpenRUA agent plugin using the upstream Codex harness and DeepSeek Responses."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openrua.agents.base import PreparedProfile, read_api_key
from openrua.plugins.agents.codex import Codex

from robodojo_rua.agent.setup_codex import write_profile


class CodexDeepSeek(Codex):
    def prepare_api_profile(self, key_file, dest, *, limits=None):
        key = read_api_key(key_file)
        catalogue = ROOT / ".runtime/models.json"
        if not catalogue.is_file():
            raise ValueError("Run robodojo_rua/agent/setup_codex.py .runtime/models.json before starting OpenRUA")
        write_profile(dest, catalogue, key, Path(self.credentials.mount_point))
        return PreparedProfile(dest, self.sandbox_mounts(dest), lambda: [key])


HOOKS = CodexDeepSeek
