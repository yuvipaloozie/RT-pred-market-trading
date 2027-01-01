"""Serve only the research guide, published reports and their notebook downloads."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from research_layout import BOOKS, notebook_path, report_path

ROOT = Path(__file__).resolve().parents[1]
REDIRECTS = {"/": "/research_guide.html"}
FILES = {"/research_guide.html": ROOT / "research_guide.html"}
for key in BOOKS:
    for path in (report_path(key), notebook_path(key)):
        url = "/" + path.as_posix()
        FILES[url] = ROOT / path
        # Preserve the original local URLs for saved bookmarks and notebook downloads.
        if path.name.startswith("em_"):
            REDIRECTS["/notebooks/02_entertainment_mentions/" + path.name] = url
        elif path.name.startswith("mn_"):
            REDIRECTS["/notebooks/03_combined_mentions/cm_" + path.name[3:]] = url


class Reports(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        route = urlsplit(self.path).path
        if route in REDIRECTS:
            self.send_response(302)
            self.send_header("Location", REDIRECTS[route])
            self.end_headers()
            return
        path = FILES.get(route)
        if not path or not path.is_file():
            self.send_error(404)
            return
        content = path.read_bytes()
        self.send_response(200)
        if path.suffix == ".ipynb":
            self.send_header("Content-Type", "application/x-ipynb+json")
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        else:
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(content)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Reports) as server:
        print("http://127.0.0.1:8765/research_guide.html", flush=True)
        server.serve_forever()
