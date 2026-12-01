"""Static file server with HTTP Range support (for local testing of the site).
usage: python serve.py SITE_DIR [PORT]   then ssh -L PORT:localhost:PORT linnunrata
"""
import os, re, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial


class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        rng = self.headers.get('Range')
        path = self.translate_path(self.path)
        if not rng or os.path.isdir(path) or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r'bytes=(\d+)-(\d*)$', rng.strip())
        size = os.path.getsize(path)
        if not m:
            self.send_error(416); return None
        s = int(m.group(1)); e = int(m.group(2)) if m.group(2) else size - 1
        e = min(e, size - 1)
        if s > e:
            self.send_error(416); return None
        f = open(path, 'rb'); f.seek(s)
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Content-Range', f'bytes {s}-{e}/{size}')
        self.send_header('Content-Length', str(e - s + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        self._remaining = e - s + 1
        return f

    def copyfile(self, src, dst):
        n = getattr(self, '_remaining', None)
        if n is None: return super().copyfile(src, dst)
        while n > 0:
            b = src.read(min(n, 1 << 16))
            if not b: break
            dst.write(b); n -= len(b)
        self._remaining = None

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()


if __name__ == '__main__':
    site = sys.argv[1]; port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    ThreadingHTTPServer(('127.0.0.1', port), partial(RangeHandler, directory=site)).serve_forever()
