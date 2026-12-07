"""人物复核工作台传输层 (纯标准库, 零新依赖)。

只保留四件事: 命令行入口、静态资源服务与 SPA 回退、请求解析、把 /api 请求
转交给 webapi.dispatch 并把结果序列化写出。全部领域逻辑已移入 webapi.py,
本文件不内嵌任何 HTML、CSS 或 JavaScript 字符串。
Usage:
    python src/webui.py                  # 浏览器打开 http://127.0.0.1:8766
    python src/webui.py --assign-codes   # 为历史遗留未命名组分配组编码
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
import db
import webapi

DIST_DIR = cfg.PROJECT_ROOT / "frontend" / "dist"   # 前端构建产物根目录
INDEX_FILE = DIST_DIR / "index.html"
LOG_FILE = Path(cfg.LOGS_DIR) / "webui.log"
CHUNK_SIZE = 256 * 1024                 # 二进制分块写出的单块字节数
HASHED_PREFIX = "/assets/"              # Vite 构建产物带内容哈希, 可长缓存
IMMUTABLE = "max-age=31536000, immutable"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".gif": "image/gif"}
STATIC_MIME = {
    **MIME,
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".woff": "font/woff", ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
}
NON_SPA_PREFIXES = ("/api", "/thumbs", "/image")   # 这些路径不回退 index.html
MISSING_DIST_TEXT = (
    "前端产物不存在: 未找到 frontend/dist 目录。\n"
    "请先执行前端构建命令后刷新本页:\n"
    "    cd frontend\n"
    "    pnpm install\n"
    "    pnpm build\n"
    "后端接口 (以 /api 开头) 不受影响, 可直接访问。\n"
)


def dist_file(url_path: str) -> Path | None:
    """把 URL 路径映射为 dist 内的真实文件; 越界路径与目录返回 None。"""
    rel = url_path.lstrip("/")
    if not rel:
        return None                      # 根路径交给 SPA 回退
    root = DIST_DIR.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        return None                      # 防目录穿越
    return target if target.is_file() else None


def static_ctype(f: Path) -> str:
    """按扩展名给出内容类型; 未登记的类型交给标准库推断。"""
    ext = f.suffix.lower()
    if ext in STATIC_MIME:
        return STATIC_MIME[ext]
    return mimetypes.guess_type(f.name)[0] or "application/octet-stream"


class Handler(BaseHTTPRequestHandler):
    server_version = "ReviewUI/1.0"
    protocol_version = "HTTP/1.1"   # keep-alive; 大 JSON 对浏览器 fetch 更友好

    def log_message(self, *args):
        """关闭 http.server 的 stderr 日志; 访问日志只写 logs/webui.log。"""

    def _log(self, code):
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"{self.command} {self.path} -> {code}\n")
        except OSError:
            pass

    def _send(self, code, body, ctype="application/json", cache="no-store"):
        data = body if isinstance(body, bytes) else json.dumps(
            body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)
        self._log(code)

    def _send_file(self, f: Path, ctype: str, cache: str, limit=None):
        """分块写出文件, 不把整份内容读进内存; limit 为单次大小上限。"""
        try:
            size = f.stat().st_size
        except OSError:
            self._send(404, {"error": "not found"})
            return
        if limit is not None and size > limit:
            self._send(413, {"error": "payload too large"})
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        with open(f, "rb") as fh:
            while True:
                chunk = fh.read(CHUNK_SIZE)
                if not chunk:
                    break
                self.wfile.write(chunk)
        self._log(200)

    def _api(self, method, path, raw_query, body):
        """把请求交给领域层; 异常在本层转成 500, 领域层不吞异常。"""
        conn = db.connect()
        try:
            code, payload = webapi.dispatch(
                conn, method, path, parse_qs(raw_query), body)
        except Exception as e:          # 领域异常不静默, 统一转为 500 并回传原因
            code, payload = 500, {"error": str(e)}
        finally:
            conn.close()
        self._send(code, payload)

    def _thumb(self, path):
        f = Path(cfg.THUMBS_DIR) / Path(path).name
        ctype = MIME.get(f.suffix.lower())
        if not ctype or not f.is_file():
            self._send(404, {"error": "not found"})
            return
        # 文件名取自内容哈希, 内容永不变更, 故可永久缓存
        self._send_file(f, ctype, IMMUTABLE)

    def _image(self, path):
        uid = path.rsplit("/", 1)[-1]
        conn = db.connect()
        try:
            f = webapi.image_file(conn, uid)
        except Exception as e:
            self._send(500, {"error": str(e)})
            return
        finally:
            conn.close()
        if f is None:
            self._send(404, {"error": "not found"})
            return
        self._send_file(f, MIME.get(f.suffix.lower(), "application/octet-stream"),
                        IMMUTABLE, limit=webapi.IMAGE_MAX_BYTES)

    def _static(self, path):
        """dist 内真实文件优先; 未命中且非 API 与二进制前缀时回退 index.html。"""
        if not DIST_DIR.is_dir():
            self._send(200, MISSING_DIST_TEXT.encode("utf-8"),
                       "text/plain; charset=utf-8")
            return
        f = dist_file(path)
        if f is not None:
            if f.name == "index.html":
                cache = "no-store"
            elif path.startswith(HASHED_PREFIX):
                cache = IMMUTABLE
            else:
                cache = "no-cache"
            self._send_file(f, static_ctype(f), cache)
            return
        if path.startswith(NON_SPA_PREFIXES) or not INDEX_FILE.is_file():
            self._send(404, {"error": "not found"})
            return
        self._send_file(INDEX_FILE, "text/html; charset=utf-8", "no-store")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path.startswith("/thumbs/"):
            self._thumb(path)
        elif path.startswith("/image/"):
            self._image(path)
        elif path.startswith("/api"):
            self._api("GET", path, parsed.query, {})
        else:
            self._static(path)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            ln = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(ln) if ln > 0 else b""
            body = json.loads(raw or b"{}")
        except Exception:
            self._send(400, {"error": "bad json"})
            return
        self._api("POST", unquote(parsed.path), parsed.query, body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", metavar="CSV",
                    help="导出人工分组快照 (复核完成后执行)")
    ap.add_argument("--import-assignments", metavar="CSV",
                    help="按 image_uid 恢复人工分组 (重聚后/迁移后执行)")
    ap.add_argument("--checkpoint", action="store_true",
                    help="将 WAL 落盘合并进 photos.db (备份前执行)")
    ap.add_argument("--assign-codes", action="store_true",
                    help="为历史遗留未命名组分配组编码后退出 (维护动作)")
    args = ap.parse_args()

    conn = db.connect()
    db.init_db(conn)
    webapi.migrate_legacy_group_names(conn)
    try:
        if args.export:
            return webapi.export_assignments(conn, Path(args.export))
        if args.import_assignments:
            return webapi.import_assignments(conn, Path(args.import_assignments))
        if args.checkpoint:
            webapi.checkpoint(conn)
            print("WAL checkpoint done")
            return 0
        if args.assign_codes:
            print(f"assigned {webapi.ensure_group_codes(conn)} group code(s)")
            return 0
    finally:
        conn.close()                    # 服务模式不持有命令行用的连接

    addr = ("127.0.0.1", cfg.WEBUI_PORT)
    httpd = ThreadingHTTPServer(addr, Handler)
    print(f"人物复核工作台: http://127.0.0.1:{cfg.WEBUI_PORT}  (Ctrl+C 停止)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("bye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
