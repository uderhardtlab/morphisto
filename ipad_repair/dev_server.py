"""
ipad_repair/dev_server.py
Serve the app with a local exchange folder instead of Google Drive -- for
testing in a desktop browser, or for an iPad on the same network (no offline
install there: that needs https).

    python ipad_repair/dev_server.py --exchange "G:/My Drive/MORPHISTO repair"
    open http://localhost:8765/?store=local

``/exchange/<path>``: GET a folder -> JSON ``[{name, dir}]``, GET a file,
PUT a file (folders are created).  Everything else is the app folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

APP = Path(__file__).resolve().parent
TYPES = {'.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
         '.html': 'text/html', '.json': 'application/json', '.py': 'text/plain',
         '.webmanifest': 'application/manifest+json', '.whl': 'application/octet-stream',
         '.tif': 'image/tiff', '.png': 'image/png', '.svg': 'image/svg+xml'}


class Handler(SimpleHTTPRequestHandler):
    exchange: Path = APP / 'exchange'

    def guess_type(self, path):
        return TYPES.get(Path(str(path)).suffix.lower(), 'application/octet-stream')

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def _exchange_path(self):
        rel = self.path.split('?', 1)[0][len('/exchange/'):]
        target = (self.exchange / unquote(rel)).resolve()
        if self.exchange.resolve() not in (target, *target.parents):
            raise PermissionError(rel)
        return target

    def do_GET(self):
        if not self.path.startswith('/exchange/'):
            return super().do_GET()
        try:
            target = self._exchange_path()
        except PermissionError:
            return self.send_error(403)
        if target.is_dir():
            body = json.dumps([{'name': p.name, 'dir': p.is_dir()}
                               for p in sorted(target.iterdir())]).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
        elif target.is_file():
            body = target.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', self.guess_type(target))
        else:
            return self.send_error(404)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        if not self.path.startswith('/exchange/'):
            return self.send_error(405)
        try:
            target = self._exchange_path()
        except PermissionError:
            return self.send_error(403)
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.send_response(201)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def log_message(self, fmt, *args):
        if '/exchange/' in self.path or self.command != 'GET':
            sys.stderr.write(f'{self.command} {self.path}\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    ap.add_argument('--exchange', default=str(APP / 'exchange'))
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()
    sys.path.insert(0, str(APP))
    import build
    build.build()
    Handler.exchange = Path(args.exchange)
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(APP)))
    print(f'app:      http://{args.host}:{args.port}/?store=local')
    print(f'exchange: {Handler.exchange}')
    server.serve_forever()


if __name__ == '__main__':
    main()
