"""Run the coding agent with a private filesystem and a single model endpoint."""

import asyncio
import json
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler
import os
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
from contextlib import redirect_stdout
from pathlib import Path
import select
import socket
import subprocess
import sys
from threading import Thread
from urllib.parse import urlsplit


ALLOWED_CHATGPT_DOMAINS = ("chatgpt.com", "openai.com")


def _host_allowed(host: str, allowed_domains=ALLOWED_CHATGPT_DOMAINS) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    return any(h == d or h.endswith("." + d) for d in allowed_domains)


class ConnectProxyHandler(StreamRequestHandler):
    """Domain-whitelisted HTTP CONNECT tunnel over Unix socket (supports HTTPS + WSS)."""

    def handle(self):
        self.connection.settimeout(30)
        try:
            line = self.rfile.readline(8192)
            if not line:
                return
            parts = line.decode("latin-1").strip().split()
            if len(parts) < 2 or parts[0].upper() != "CONNECT":
                self.wfile.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                self.wfile.flush()
                return
            target = parts[1]
            # Drain client request headers
            while True:
                hdr = self.rfile.readline(8192)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            host, sep, port_str = target.rpartition(":")
            if not sep or not port_str.isdigit():
                self.wfile.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                self.wfile.flush()
                return
            port = int(port_str)
            if port != 443 or not _host_allowed(host, self.server.allowed_domains):
                self.wfile.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                self.wfile.flush()
                return

            upstream_proxy = self.server.upstream_proxy
            if upstream_proxy is not None:
                upstream = socket.create_connection((upstream_proxy.hostname, upstream_proxy.port or 80), timeout=30)
                connect_req = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode("latin-1")
                upstream.sendall(connect_req)
                buf = b""
                while b"\r\n\r\n" not in buf and len(buf) < 16384:
                    chunk = upstream.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                status_line = buf.split(b"\r\n", 1)[0].decode("latin-1", "replace")
                if " 200 " not in status_line:
                    upstream.close()
                    self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                    self.wfile.flush()
                    return
                extra = buf.split(b"\r\n\r\n", 1)[1]
            else:
                upstream = socket.create_connection((host, port), timeout=30)
                extra = b""

            try:
                self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                self.wfile.flush()
                if extra:
                    self.connection.sendall(extra)
                self.connection.settimeout(None)
                upstream.settimeout(None)
                sockets = [self.connection, upstream]
                while True:
                    readable, _, _ = select.select(sockets, [], [], 180)
                    if not readable:
                        break
                    for sock in readable:
                        other = upstream if sock is self.connection else self.connection
                        data = sock.recv(65536)
                        if not data:
                            return
                        other.sendall(data)
            finally:
                upstream.close()
        except OSError:
            pass


def connect_gateway(socket_path, *, upstream_proxy_url=None, allowed_domains=ALLOWED_CHATGPT_DOMAINS):
    proxy_url = upstream_proxy_url if upstream_proxy_url is not None else (
        os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    )
    parsed = urlsplit(proxy_url) if proxy_url else None
    if parsed is not None and not parsed.hostname:
        parsed = None
    server = ThreadingUnixStreamServer(str(socket_path), ConnectProxyHandler)
    server.daemon_threads = True
    server.upstream_proxy = parsed
    server.allowed_domains = tuple(allowed_domains)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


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
            if self.server.views is not None and not self.headers.get("Content-Encoding"):
                from robodojo_rua.agent.image_history import trim_image_history
                payload = json.loads(body)
                if isinstance(payload, dict) and isinstance(payload.get("input"), list):
                    payload["input"] = trim_image_history(payload["input"], self.server.views, prefix="/views/",
                                                          instruction="Use view_image to reopen.")
                    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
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
        except (ConnectionError, TimeoutError, OSError, ValueError):
            self.close_connection = True
        finally:
            upstream.close()

    def log_message(self, *args):
        pass


def model_gateway(socket_path, base_url, key, *, views=None):
    endpoint = urlsplit(base_url)
    if endpoint.scheme not in ("https", "http") or not endpoint.hostname:
        raise ValueError("Expected an HTTP(S) Responses API base URL")
    server = ThreadingUnixStreamServer(str(socket_path), ResponsesHandler)
    server.daemon_threads = True
    server.endpoint, server.key, server.views = endpoint, key, views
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
            try:
                dst.write_eof()
            except OSError:
                pass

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


def sandbox_command(root, workspace, profile, frames, command_socket, model_socket,
                    perception_socket=None, views=None, *, proxy_mode=False):
    vendor = next((root / ".runtime/codex-runtime").glob("node_modules/@openai/codex-linux-*/vendor/*"))
    # Codex needs its own executable path. Expose that link without mounting host procfs.
    args = [str(vendor / "codex-resources/bwrap"), "--die-with-parent", "--new-session",
            "--unshare-all", "--cap-drop", "ALL", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--dev", "/dev", "--symlink", "/opt/codex/bin/codex", "/proc/self/exe", "--tmpfs", "/tmp",
            "--dir", "/home/agent", "--setenv", "HOME", "/home/agent",
            "--setenv", "CODEX_HOME", "/profile",
            "--dir", "/opt/robot/bin", "--symlink", "/usr/bin/python3", "/opt/robot/bin/python",
            "--setenv", "PATH", "/opt/robot/bin:/usr/bin:/bin:/opt/codex/codex-resources",
            "--setenv", "SHELL", "/bin/bash", "--setenv", "LANG", "C.UTF-8",
            "--bind", str(workspace), "/workspace", "--ro-bind", str(frames), "/frames",
            "--bind", str(profile), "/profile", "--ro-bind", str(command_socket), "/command.sock",
            "--ro-bind", str(model_socket), "/model.sock", "--ro-bind", str(vendor), "/opt/codex"]
    if proxy_mode:
        if Path("/etc/ssl").is_dir():
            args.extend(["--ro-bind", "/etc/ssl", "/etc/ssl"])
        if Path("/etc/ca-certificates").is_dir():
            args.extend(["--ro-bind", "/etc/ca-certificates", "/etc/ca-certificates"])
        args.extend([
            "--setenv", "HTTPS_PROXY", "http://127.0.0.1:8000",
            "--setenv", "HTTP_PROXY", "http://127.0.0.1:8000",
            "--setenv", "ALL_PROXY", "http://127.0.0.1:8000",
            "--setenv", "NO_PROXY", "localhost,127.0.0.1,::1",
            "--setenv", "SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt",
            "--setenv", "SSL_CERT_DIR", "/etc/ssl/certs",
        ])
    if views is not None:
        args.extend(["--ro-bind", str(views), "/views"])
    if perception_socket is not None:
        args.extend(["--ro-bind", str(perception_socket), "/perception.sock"])
    tag = subprocess.check_output(["/usr/bin/python3", "-c", "import sys; print(sys.implementation.cache_tag)"],
                                  text=True).strip()
    deps = root / ".runtime" / f"sandbox-{tag}"
    if deps.is_dir():
        args.extend(["--ro-bind", str(deps), "/opt/image-deps", "--setenv", "PYTHONPATH", "/opt/image-deps"])
    for name in ("robotctl", "robodojo_rua/bridge/ipc.py", "robodojo_rua/bridge/rpc.py", "robodojo_rua/bridge/robotctl_ipc.py",
                 "robodojo_rua/agent/sandbox.py"):
        args.extend(["--ro-bind", str(root / name), "/opt/robot/" + name])
    return [*args, "--chdir", "/workspace", "/usr/bin/python3", "/opt/robot/robodojo_rua/agent/sandbox.py",
            "app-server", "--listen", "stdio://", "-c", "features.apps=false"]


if __name__ == "__main__":
    sys.exit(asyncio.run(serve_codex()))
