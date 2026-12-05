"""Local web interface for the weld models. Run python code/app.py."""
import json
import argparse
import tempfile
import webbrowser
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from features import MODES, extract
from model import predict
from train import BUNDLE, HERE


class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, content_type="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def bundle(self):
        if not BUNDLE.exists():
            self.send(503, {"error": "Training results are unavailable. Run train.py with the project workbook."})
            return None
        data = json.loads(BUNDLE.read_text(encoding="utf8"))
        if data.get("schema") != 3:
            self.send(503, {"error": "Regenerate the five splits with py code/train.py, then refresh."})
            return None
        return data

    def do_GET(self):
        if self.path == "/":
            self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/evaluation":
            data = self.bundle()
            if data:
                self.send(200, {k: data[k] for k in ("cases", "stats", "train_count", "folds")})
        else:
            self.send(404, {"error": "Unknown route"})

    def do_POST(self):
        if self.path != "/predict":
            return self.send(404, {"error": "Unknown route"})
        data = self.bundle()
        if not data:
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 256 * 1024 ** 2:
                raise ValueError("Upload up to 256 MB per request")
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data;"):
                raise ValueError("Expected a file upload")
            message = BytesParser(policy=default).parsebytes(
                ("Content-Type: " + content_type + "\r\n\r\n").encode() + self.rfile.read(length))
            inputs = {}
            with tempfile.TemporaryDirectory() as directory:
                for part in message.iter_parts():
                    mode = part.get_param("name", header="content-disposition")
                    if mode in MODES and part.get_filename():
                        path = Path(directory) / mode
                        path.write_bytes(part.get_payload(decode=True))
                        inputs[mode] = extract(mode, path)
            if not inputs:
                raise ValueError("Select at least one input")
            result = predict(data["model"], inputs)
            if not result["fusion"]:
                raise ValueError("No trained model covers these inputs")
            self.send(200, result)
        except Exception as exc:
            self.send(400, {"error": str(exc)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0, help="Use a specific port (default: any available port)")
    port = parser.parse_args().port
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Weld Strength Lab: {url}\nPress Ctrl+C to stop.", flush=True)
        try:
            webbrowser.open_new_tab(url)
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nWeld Strength Lab stopped.")

