#!/usr/bin/env python3
"""
gateway.py — serves the chat UI and switches between the two backends.

  * static files from this folder (index.html, app.js, style.css)
  * /api/*   backend management (start / stop / status / logs / defaults)
  * /v1/*    streamed proxy to whichever backend is active
             (fast_llama -> web/fast_server, llama.cpp -> llama.cpp/build/bin/llama-server)

Only one backend runs at a time: the model is ~28 GB and the laptop has 14 GB,
so switching stops the other one to give the page cache back.

Stdlib only.  Usage:  python3 web/gateway.py [--port 8080] [--host 127.0.0.1]
"""
import argparse
import collections
import http.client
import http.server
import json
import mimetypes
import os
import shlex
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(WEB_DIR)
MODELS_DIR = os.path.join(ROOT, "models")
FAST_BIN = os.path.join(WEB_DIR, "fast_server")
LLAMA_BIN = os.path.join(ROOT, "llama.cpp", "build", "bin", "llama-server")
DEFAULT_MODEL = os.path.join("models", "Qwen4-35B-A3B-Q4_K_M.gguf")

PORTS = {"fast": 8091, "llama": 8092}


def physical_cores():
    try:
        cores = set()
        phys = core = None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                    cores.add((phys, core))
        return len(cores) or os.cpu_count() or 4
    except OSError:
        return os.cpu_count() or 4


DEFAULTS = {
    "fast": {
        "model": DEFAULT_MODEL,
        "threads": physical_cores(),
        "ctx": 4096,
        "mtp": False,
        "ple_pread": True,
        "prefetch": True,
        "warm_dense": True,
        "snapshots": 3,
        "extra": "",
    },
    "llama": {
        "model": DEFAULT_MODEL,
        "threads": physical_cores(),
        "ctx": 4096,
        "batch": 2048,
        "ubatch": 512,
        "flash_attn": "auto",
        "load_mode": "auto",
        "lazy_mode": "auto",
        "cache_ram": -1,
        "extra": "",
    },
}


def _int(v, d):
    try:
        return int(v)
    except (TypeError, ValueError):
        return d


def build_cmd(name, cfg):
    port = PORTS[name]
    model = cfg.get("model") or DEFAULT_MODEL
    if name == "fast":
        cmd = [FAST_BIN, "-m", model, "--port", str(port),
               "-c", str(_int(cfg.get("ctx"), 4096)),
               "--snapshots", str(_int(cfg.get("snapshots"), 3))]
        if _int(cfg.get("threads"), 0) > 0:
            cmd += ["-t", str(_int(cfg.get("threads"), 0))]
        if cfg.get("mtp"):
            cmd.append("--mtp")
        if not cfg.get("ple_pread", True):
            cmd.append("--no-ple-pread")
        if not cfg.get("prefetch", True):
            cmd.append("--no-prefetch")
        if not cfg.get("warm_dense", True):
            cmd.append("--no-warm-dense")
    else:
        cmd = [LLAMA_BIN, "-m", model, "--host", "127.0.0.1", "--port", str(port),
               "-c", str(_int(cfg.get("ctx"), 4096)), "-ngl", "0", "--jinja",
               "-b", str(_int(cfg.get("batch"), 2048)), "-ub", str(_int(cfg.get("ubatch"), 512)),
               "-fa", str(cfg.get("flash_attn") or "auto"),
               "-lm", str(cfg.get("load_mode") or "auto"),
               "-lzm", str(cfg.get("lazy_mode") or "auto"),
               "--reasoning-format", "deepseek",
               "--parallel", "1", "--no-webui"]
        if _int(cfg.get("threads"), 0) > 0:
            cmd += ["-t", str(_int(cfg.get("threads"), 0))]
        if _int(cfg.get("cache_ram"), -1) >= 0:
            cmd += ["--cache-ram", str(_int(cfg.get("cache_ram"), -1))]
    extra = (cfg.get("extra") or "").strip()
    if extra:
        cmd += shlex.split(extra)
    return cmd


class Backend:
    """One child process + its log ring buffer."""

    def __init__(self):
        self.lock = threading.RLock()
        self.name = None          # "fast" | "llama" | None
        self.proc = None
        self.state = "stopped"    # stopped | starting | ready | error
        self.error = ""
        self.cfg = {}
        self.cmd = []
        self.started_at = 0.0
        self.ready_at = 0.0
        self.log = collections.deque(maxlen=600)
        self.gen = 0              # bumps on every start, so stale threads exit

    def _log(self, line):
        self.log.append(line.rstrip("\n"))

    def status(self):
        with self.lock:
            return {
                "active": self.name,
                "state": self.state,
                "error": self.error,
                "config": self.cfg,
                "cmd": " ".join(shlex.quote(c) for c in self.cmd),
                "pid": self.proc.pid if self.proc else None,
                "uptime_s": round(time.time() - self.started_at, 1) if self.proc else 0,
                "load_s": round(self.ready_at - self.started_at, 1) if self.ready_at else None,
                "port": PORTS.get(self.name) if self.name else None,
            }

    def stop(self):
        with self.lock:
            proc, self.proc = self.proc, None
            self.gen += 1
            self.state = "stopped"
            self.name = None
            self.ready_at = 0.0
        if proc and proc.poll() is None:
            self._log("[gateway] stopping pid %d" % proc.pid)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                proc.wait()

    def start(self, name, cfg):
        if name not in PORTS:
            raise ValueError("unknown backend %r" % name)
        merged = dict(DEFAULTS[name])
        merged.update({k: v for k, v in (cfg or {}).items() if k in DEFAULTS[name]})
        binary = FAST_BIN if name == "fast" else LLAMA_BIN
        if not os.path.exists(binary):
            hint = "run `make -C web`" if name == "fast" else "run `make -C web llama-server`"
            raise RuntimeError("%s not found (%s)" % (os.path.relpath(binary, ROOT), hint))
        model = merged["model"]
        if not os.path.exists(os.path.join(ROOT, model) if not os.path.isabs(model) else model):
            raise RuntimeError("model not found: %s" % model)
        cmd = build_cmd(name, merged)
        self.stop()
        with self.lock:
            self.gen += 1
            gen = self.gen
            self.name, self.cfg, self.cmd = name, merged, cmd
            self.state, self.error = "starting", ""
            self.started_at, self.ready_at = time.time(), 0.0
            self.log.clear()
            self._log("[gateway] $ " + " ".join(shlex.quote(c) for c in cmd))
            env = dict(os.environ)
            if name == "llama":
                libdir = os.path.dirname(LLAMA_BIN)
                env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
            self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, text=True, errors="replace", bufsize=1,
                                         env=env, start_new_session=True)
            proc = self.proc
        threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
        threading.Thread(target=self._watch, args=(proc, gen, name), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self._log(line)

    def _watch(self, proc, gen, name):
        port = PORTS[name]
        while True:
            with self.lock:
                if gen != self.gen:
                    return
            rc = proc.poll()
            if rc is not None:
                with self.lock:
                    if gen == self.gen:
                        self.state = "error"
                        self.error = "backend exited with code %s (see logs)" % rc
                        self.proc = None
                        self._log("[gateway] process exited with code %s" % rc)
                return
            if self.state == "starting":
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                    c.request("GET", "/health")
                    r = c.getresponse()
                    r.read()
                    c.close()
                    if r.status == 200:
                        with self.lock:
                            if gen == self.gen:
                                self.state = "ready"
                                self.ready_at = time.time()
                                self._log("[gateway] %s ready after %.1fs" % (name, self.ready_at - self.started_at))
                except OSError:
                    pass
            time.sleep(0.5)


BACKEND = Backend()


def list_models():
    out = []
    try:
        for f in sorted(os.listdir(MODELS_DIR)):
            if f.endswith(".gguf"):
                p = os.path.join(MODELS_DIR, f)
                out.append({"path": os.path.join("models", f), "size_gb": round(os.path.getsize(p) / 2**30, 2)})
    except OSError:
        pass
    return out


def mem_info():
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "Cached", "SwapTotal", "SwapFree"):
                    info[k] = round(int(v.split()[0]) / 2**20, 2)
    except OSError:
        pass
    return info


def proc_rss_gb(pid):
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 2**20, 2)
    except (OSError, TypeError):
        pass
    return None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fast-llama-gateway/1.0"

    def log_message(self, fmt, *args):
        if "/api/status" in (self.path or ""):
            return
        sys.stderr.write("[gateway] %s %s\n" % (self.address_string(), fmt % args))

    # ---------------- helpers ----------------
    def _send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _json_body(self):
        raw = self._body()
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return {}

    # ---------------- routing ----------------
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/"):
            return self._api_get(path)
        if path.startswith("/v1/") or path in ("/props", "/health"):
            return self._proxy("GET", path, b"")
        return self._static(path)

    do_HEAD = do_GET

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/"):
            return self._api_post(path)
        if path.startswith("/v1/") or path in ("/abort", "/reset", "/tokenize", "/props"):
            return self._proxy("POST", path, self._body())
        self._send(404, {"error": "not found"})

    # ---------------- api ----------------
    def _api_get(self, path):
        if path == "/api/status":
            st = BACKEND.status()
            st["rss_gb"] = proc_rss_gb(st["pid"]) if st["pid"] else None
            st["mem"] = mem_info()
            return self._send(200, st)
        if path == "/api/defaults":
            return self._send(200, {
                "defaults": DEFAULTS,
                "models": list_models(),
                "binaries": {"fast": os.path.exists(FAST_BIN), "llama": os.path.exists(LLAMA_BIN)},
                "cores": physical_cores(),
            })
        if path == "/api/logs":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            n = _int((q.get("n") or ["300"])[0], 300)
            return self._send(200, {"lines": list(BACKEND.log)[-n:]})
        self._send(404, {"error": "not found"})

    def _api_post(self, path):
        body = self._json_body()
        if path == "/api/start":
            try:
                BACKEND.start(body.get("backend"), body.get("config") or {})
            except (ValueError, RuntimeError, OSError) as e:
                return self._send(400, {"error": str(e)})
            return self._send(200, BACKEND.status())
        if path == "/api/stop":
            BACKEND.stop()
            return self._send(200, BACKEND.status())
        if path == "/api/abort":
            # fast_server has an explicit abort; llama-server aborts when the client disconnects
            if BACKEND.name == "fast" and BACKEND.state == "ready":
                try:
                    c = http.client.HTTPConnection("127.0.0.1", PORTS["fast"], timeout=3)
                    c.request("POST", "/abort", body=b"{}", headers={"Content-Type": "application/json"})
                    c.getresponse().read()
                    c.close()
                except OSError:
                    pass
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})

    # ---------------- proxy ----------------
    def _proxy(self, method, path, body):
        st = BACKEND.status()
        if st["state"] != "ready":
            msg = {"stopped": "no backend running - pick one with the toggle",
                   "starting": "backend is still loading the model",
                   "error": "backend failed: " + st["error"]}.get(st["state"], st["state"])
            return self._send(503, {"error": {"message": msg, "code": 503}})
        port = st["port"]
        qs = urllib.parse.urlparse(self.path).query
        try:
            up = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
            up.request(method, path + ("?" + qs if qs else ""), body=body or None,
                       headers={"Content-Type": self.headers.get("Content-Type", "application/json"),
                                "Accept": self.headers.get("Accept", "*/*")})
            resp = up.getresponse()
        except OSError as e:
            return self._send(502, {"error": {"message": "backend unreachable: %s" % e, "code": 502}})

        self.send_response(resp.status)
        ctype = resp.getheader("Content-Type", "application/json")
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Backend", st["active"])
        streaming = "event-stream" in ctype
        if streaming:
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            try:
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(1)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass  # browser hit "stop" -> drop upstream, which aborts generation
            finally:
                try:
                    up.sock and up.sock.shutdown(2)
                except OSError:
                    pass
                up.close()
        else:
            data = resp.read()
            up.close()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    # ---------------- static ----------------
    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        rel = os.path.normpath(urllib.parse.unquote(path).lstrip("/"))
        full = os.path.join(WEB_DIR, rel)
        if rel.startswith("..") or not os.path.isfile(full) or not full.startswith(WEB_DIR + os.sep):
            return self._send(404, "not found", "text/plain")
        ext = os.path.splitext(full)[1]
        if ext not in (".html", ".js", ".css", ".svg", ".png", ".ico", ".json", ".woff2"):
            return self._send(404, "not found", "text/plain")
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ext == ".js":
            ctype += "; charset=utf-8"
        with open(full, "rb") as f:
            self._send(200, f.read(), ctype)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description="fast_llama / llama.cpp chat gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--backend", choices=["fast", "llama"], help="start this backend right away")
    ap.add_argument("--fast-port", type=int, default=PORTS["fast"])
    ap.add_argument("--llama-port", type=int, default=PORTS["llama"])
    args = ap.parse_args()
    PORTS["fast"], PORTS["llama"] = args.fast_port, args.llama_port

    srv = Server((args.host, args.port), Handler)

    def shutdown(*_):
        print("\n[gateway] shutting down, stopping backend...", file=sys.stderr)
        BACKEND.stop()
        os._exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    if args.backend:
        try:
            BACKEND.start(args.backend, {})
        except (ValueError, RuntimeError) as e:
            print("[gateway] could not start %s: %s" % (args.backend, e), file=sys.stderr)

    print("[gateway] chat UI on http://%s:%d  (fast_llama:%d, llama.cpp:%d)"
          % (args.host, args.port, PORTS["fast"], PORTS["llama"]), file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()
