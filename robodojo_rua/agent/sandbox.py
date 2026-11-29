"""Run the coding agent with a private filesystem and a single model endpoint."""

import asyncio
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingUnixStreamServer
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
from threading import Thread
from urllib.parse import urlsplit


class ResponsesHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        endpoint = self.server.endpoint
        connect = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
        upstream = connect(endpoint.hostname, endpoint.port, timeout=180)
        try:
            length = self.headers.get("Content-Length")
            if length is None or not length.isdecimal():
                self.send_error(411)
                return
            body = self.rfile.read(int(length))
            upstream.request("POST", endpoint.path.rstrip("/") + "/responses", body, {
                "Content-Type": "application/json", "Authorization": "Bearer " + self.server.key,
                "Accept": self.headers.get("Accept", "*/*"), "Accept-Encoding": "identity",
                **{key: self.headers[key] for key in ("Content-Encoding", "OpenAI-Beta") if key in self.headers},
            })
            response = upstream.getresponse()
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
        except (ConnectionError, TimeoutError, OSError):
            self.close_connection = True
        finally:
            upstream.close()

    def log_message(self, *args):
        pass


def model_gateway(socket_path, base_url, key):
    endpoint = urlsplit(base_url)
    if endpoint.scheme not in ("https", "http") or not endpoint.hostname:
        raise ValueError("Expected an HTTP(S) Responses API base URL")
    server = ThreadingUnixStreamServer(str(socket_path), ResponsesHandler)
    server.daemon_threads = True
    server.endpoint, server.key = endpoint, key
    Thread(target=server.serve_forever, daemon=True).start()
    return server


async def relay(reader, writer):
    """Adapt the namespace-local TCP listener to the fixed model Unix socket."""
    upstream, destination = await asyncio.open_unix_connection("/model.sock")

    async def copy(src, dst):
        while chunk := await src.read(65536):
            dst.write(chunk)
            await dst.drain()
        if dst.can_write_eof():
            dst.write_eof()

    try:
        await asyncio.gather(copy(reader, destination), copy(upstream, writer))
    finally:
        destination.close()
        writer.close()


async def serve_codex():
    if Path("/workspace/robot_tools.py").is_file():
        sys.path.insert(0, "/workspace")
        import robot_tools as rt
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp, redirect_stdout(sys.stderr):
            initial = rt._INITIAL
            rt._save_verify_jpg(initial, next(iter(initial.get("wrist_frames", {})), None),
                                str(Path(temp) / "verify.jpg"))
            img = rt._read_bgr(initial["frame"])
            rt.crop(img.shape[1] // 2, img.shape[0] // 2, frame=initial["frame"],
                    out=str(Path(temp) / "crop.jpg"))
            if rt.perception_available():
                import perception_tools as _pt
                print("Sandbox perception preflight:", _pt.ping(), file=sys.stderr)
            print("Sandbox image preflight passed", file=sys.stderr)
    server = await asyncio.start_server(relay, "127.0.0.1", 8000)
    async with server:
        proc = await asyncio.create_subprocess_exec("/opt/codex/bin/codex", *sys.argv[1:])
        return await proc.wait()


def sandbox_command(root, workspace, profile, frames, command_socket, model_socket, perception_socket=None):
    vendor = next((root / ".runtime/codex-runtime").glob("node_modules/@openai/codex-linux-*/vendor/*"))
    # Codex needs its own executable path. Expose that link without mounting host procfs.
    args = [str(vendor / "codex-resources/bwrap"), "--die-with-parent", "--new-session",
            "--unshare-all", "--cap-drop", "ALL", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--dev", "/dev", "--symlink", "/opt/codex/bin/codex", "/proc/self/exe", "--tmpfs", "/tmp",
            "--dir", "/home/agent", "--setenv", "HOME", "/home/agent",
            "--setenv", "CODEX_HOME", "/profile", "--setenv", "PATH", "/usr/bin:/bin:/opt/codex/codex-resources",
            "--setenv", "SHELL", "/bin/bash", "--setenv", "LANG", "C.UTF-8",
            "--bind", str(workspace), "/workspace", "--ro-bind", str(frames), "/frames",
            "--bind", str(profile), "/profile", "--ro-bind", str(command_socket), "/command.sock",
            "--ro-bind", str(model_socket), "/model.sock", "--ro-bind", str(vendor), "/opt/codex"]
    if perception_socket is not None:
        args.extend(["--ro-bind", str(perception_socket), "/perception.sock"])
    tag = subprocess.check_output(["/usr/bin/python3", "-c", "import sys; print(sys.implementation.cache_tag)"],
                                  text=True).strip()
    deps = root / ".runtime" / f"sandbox-{tag}"
    if deps.is_dir():
        args.extend(["--ro-bind", str(deps), "/opt/image-deps", "--setenv", "PYTHONPATH", "/opt/image-deps"])
    for name in ("robotctl", "robodojo_rua/bridge/ipc.py", "robodojo_rua/bridge/robotctl_ipc.py",
                 "robodojo_rua/agent/sandbox.py"):
        args.extend(["--ro-bind", str(root / name), "/opt/robot/" + name])
    return [*args, "--chdir", "/workspace", "/usr/bin/python3", "/opt/robot/robodojo_rua/agent/sandbox.py",
            "app-server", "--listen", "stdio://", "-c", "features.apps=false"]


if __name__ == "__main__":
    sys.exit(asyncio.run(serve_codex()))
