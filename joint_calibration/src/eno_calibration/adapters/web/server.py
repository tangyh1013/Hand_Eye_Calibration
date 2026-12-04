"""Terminal-selected, LAN-accessible calibration preview and workflow."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import signal
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

from eno_web.network import default_ipv4
from ...workflow import TERMINAL

STATIC = Path(__file__).resolve().parent/'static'
VIDEO_ENDED = TERMINAL | {'review'}


def handler(session, token, closing):
    files = {'/': ('index.html', 'text/html; charset=utf-8'),
             '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
             '/style.css': ('style.css', 'text/css; charset=utf-8')}
    if getattr(session, 'group', None) == 'head-front':
        files['/'] = ('head_front.html', 'text/html; charset=utf-8')
        files['/app.js'] = ('head_front.js', 'text/javascript; charset=utf-8')

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_):
            pass

        def reply(self, code, body, mime='application/json', filename=None):
            if mime == 'application/json':
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            if filename:
                self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/api/state':
                self.reply(200, dict(session.snapshot(), token=token))
            elif url.path in files:
                name, mime = files[url.path]
                self.reply(200, (STATIC/name).read_bytes(), mime)
            elif url.path == '/config.json':
                state = session.snapshot()
                if state['state'] != 'complete':
                    self.reply(409, {'error': '本次标定配置尚未保存'})
                    return
                name, data = session.configuration()
                self.reply(200, data, 'application/octet-stream', name)
            elif url.path == '/video.mjpg':
                default_camera = session.names[2] if len(session.names) > 2 else session.names[0]
                camera = parse_qs(url.query).get('camera', [default_camera])[0]
                if camera not in session.names and not (session.spec.simulation_only and camera=='scene'):
                    self.reply(404, {'error': '不属于当前相机组'})
                    return
                if session.state in VIDEO_ENDED:
                    frame = session.image(camera)
                    if frame is None:
                        self.reply(404, {'error': '本次会话没有该相机的画面'})
                    else:
                        self.reply(200, frame[1], 'image/jpeg')
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
                last = None
                while not closing.is_set():
                    try:
                        frame = session.wait_image(camera,last,.5)
                        if frame is None:
                            if session.state in VIDEO_ENDED:
                                self.wfile.write(b'--frame--\r\n')
                                break
                            continue
                        stamp, jpeg = frame
                        if stamp != last:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                            self.wfile.flush()
                            last = stamp
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
                self.close_connection = True
            else:
                self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if not secrets.compare_digest(self.headers.get('X-Calibration-Token', ''), token):
                self.reply(403, {'error': '请在本机启动的标定网页操作'})
                return
            path = urlsplit(self.path).path
            try:length=int(self.headers.get('Content-Length','0'))
            except ValueError:length=-1
            if self.headers.get('Transfer-Encoding') or not 0<=length<=4096 or (path!='/api/manual' and length):
                self.close_connection = True
                self.reply(400, {'error': 'Unexpected request body'})
                return
            path = urlsplit(self.path).path
            try:
                if path == '/api/manual':
                    message=json.loads(self.rfile.read(length))
                    if not isinstance(message,dict):raise ValueError('Invalid manual message')
                    session.manual_command(message)
                elif path == '/api/manual/enable':
                    session.manual_command()
                elif path == '/api/start':
                    session.request_start()
                elif path == '/api/stop':
                    session.cancel()
                elif path == '/api/result/save' and getattr(session, 'group', None) != 'head-front':
                    session.save_result()
                elif path == '/api/result/discard' and getattr(session, 'group', None) != 'head-front':
                    session.discard_result()
                else:
                    self.reply(404, {'error': 'Not found'})
                    return
                self.reply(200, session.snapshot())
            except (ValueError,KeyError,TypeError) as exc:
                self.reply(409, {'error': str(exc)})
            except OSError as exc:
                self.reply(500, {'error': str(exc)})

    return Handler


def serve(session, config, *, host=None, port=None, run_pending=None):
    group = session.group
    cfg = config
    closing = threading.Event()
    try:
        interface, host = ('explicit', host) if host else default_ipv4()
        server = ThreadingHTTPServer((host, port if port is not None else cfg['port']), handler(session, secrets.token_urlsafe(24), closing))
    except Exception as exc:
        session._set('error', str(exc))
        session.close()
        raise
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .1}, daemon=True)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        server_thread.start()
        session.start_preview()
        if group == 'head-front':
            automatic = session.snapshot().get('automatic', False)
            label = '头部前双目 · 自动拍摄' if automatic else '头部前双目 · 逐组采集'
            instruction = ('固定底盘及标定板，到 pose2 后在网页点击「开始自动拍摄」。' if automatic
                           else '左右画面均看到完整棋盘后，在网页点击「保存一组」。')
        else:
            label = f'{"前向" if group == "front" else "后向"}四目 · {"仿真" if session.spec.simulation_only else "真机预览"}'
            instruction = '先检查标定板位于引导框，再在网页点击「开始标定」。'
        print(f'\n已选择：{label}\n网页：http://{host}:{server.server_port}/\n网络：{interface}\n'
              f'{instruction}\n结果目录：{session.output}\nCtrl-C 关闭。', flush=True)
        while True:
            if run_pending is not None:
                run_pending()
            time.sleep(.25)
    except KeyboardInterrupt:
        print('\n正在停止本次会话，已采集数据会保留。', flush=True)
    finally:
        closing.set()
        try:
            session.close()
        finally:
            server.shutdown()
            server_thread.join(timeout=3)
            server.server_close()
