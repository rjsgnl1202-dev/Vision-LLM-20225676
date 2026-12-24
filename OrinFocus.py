#!/usr/bin/env python3
"""OrinFocus | CSI 영상의 사람 영역 유지 및 배경 압축 실험
python3 OrinFocus.py
python3 OrinFocus.py --sensor 1 --flip 2
python3 OrinFocus.py --video sample.mp4 --headless --csv experiment.csv
브라우저 수신 http://127.0.0.1:8080/ (이 기기에서만 접속 가능)
모델 출처 https://huggingface.co/opencv/human_segmentation_pphumanseg
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2 as cv
import numpy as np

MODEL = 'human_segmentation_pphumanseg_2023mar.onnx'
URL = 'https://huggingface.co/opencv/human_segmentation_pphumanseg/resolve/main/' + MODEL
DIGEST = '552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24'
W, H = 640, 360


def load_model(path, cuda):
    # 첫 실행 이후에는 로컬 모델만 사용한다.
    if not path.exists():
        print('처음 한 번 사람 분할 모델을 내려받습니다...', flush=True)
        with urllib.request.urlopen(URL, timeout=45) as response:
            data = response.read(7000000)
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise RuntimeError('모델 다운로드 검증 실패')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise RuntimeError(f'모델 파일을 확인하세요: {path}')
    net = cv.dnn.readNetFromONNX(str(path))
    if cuda:
        net.setPreferableBackend(cv.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv.dnn.DNN_TARGET_CUDA)
    segment(net, np.zeros((H, W, 3), np.uint8))
    return net


def segment(net, frame):
    # BGR -> RGB, 픽셀 범위 0~255 -> -1~1
    blob = cv.dnn.blobFromImage(frame, 1/127.5, (192, 192), (127.5,)*3, swapRB=True)
    net.setInput(blob)
    score = net.forward()[0, 1]
    mask = (score >= 0.45).astype(np.uint8) * 255
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    # 경계에 여유를 주어 머리카락과 손이 잘리는 현상을 완화
    return cv.resize(cv.dilate(mask, kernel), (W, H), interpolation=cv.INTER_LINEAR)


def render(frame, mask, level):
    # 축소한 배경에 블러를 적용한 뒤 원본 크기로 복원한다.
    scale = (4, 10, 20)[level-1]
    small = cv.resize(frame, (W//scale, H//scale), interpolation=cv.INTER_AREA)
    bg = cv.resize(cv.GaussianBlur(small, (5, 5), 0), (W, H))
    alpha = cv.GaussianBlur(mask, (9, 9), 0).astype(np.float32) / 255
    return cv.blendLinear(frame, bg, alpha, 1-alpha)


def encode(img, quality):
    ok, buf = cv.imencode('.jpg', img, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('JPEG 압축 실패')
    return buf.tobytes()


def frames(args):
    if args.video:
        cap = cv.VideoCapture(args.video)
        try:
            if not cap.isOpened():
                raise RuntimeError('영상 파일을 열 수 없습니다.')
            while True:
                ok, img = cap.read()
                if not ok:
                    return
                yield cv.resize(img, (W, H))
        finally:
            cap.release()
    else:
        # OpenCV에 GStreamer가 포함되지 않은 경우에도 별도 프로세스로 캡처.
        if not shutil.which('gst-launch-1.0'):
            raise RuntimeError('sudo apt install gstreamer1.0-tools 를 실행하세요.')
        pipeline = (
            f'gst-launch-1.0 -q nvarguscamerasrc sensor-id={args.sensor} ! '
            'video/x-raw(memory:NVMM),format=NV12 ! '
            f'nvvidconv flip-method={args.flip} ! video/x-raw,width={W},height={H},format=BGRx ! '
            'videoconvert ! video/x-raw,format=BGR ! queue max-size-buffers=1 leaky=downstream ! '
            'fdsink fd=1 sync=false')
        # Argus의 콘솔 출력이 픽셀 데이터에 섞이지 않게 전용 파이프 사용
        read_fd, write_fd = os.pipe()
        stream = os.fdopen(read_fd, 'rb')
        try:
            pipeline = pipeline.replace('fd=1 ', f'fd={write_fd} ')
            proc = subprocess.Popen(pipeline.split(), pass_fds=(write_fd,))
        except BaseException:
            stream.close()
            raise
        finally:
            os.close(write_fd)
        try:
            while True:
                data = stream.read(W*H*3)
                if len(data) != W*H*3:
                    raise RuntimeError('CSI 입력 실패. Argus 지원, 케이블, --sensor 0 또는 1 확인')
                yield np.frombuffer(data, np.uint8).reshape(H, W, 3)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            stream.close()


class Stream(BaseHTTPRequestHandler):
    # 원본과 마스크는 전송하지 않는다. 느린 수신자는 최신 프레임만 받는다.
    def do_GET(self):
        if self.path != '/':
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        prev = None
        try:
            while True:
                with self.server.ready:
                    if not self.server.ready.wait_for(lambda: self.server.jpeg is not prev, 10):
                        return
                    prev = self.server.jpeg
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(prev))
                self.wfile.write(prev + b'\r\n')
        except OSError:
            return


def server(port):
    srv = ThreadingHTTPServer(('127.0.0.1', port), Stream)
    srv.ready = threading.Condition()
    srv.jpeg = None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f'수신 화면 http://127.0.0.1:{srv.server_port}/', flush=True)
    return srv


def preview(frame, jpg, mask, stats, show_mask, level):
    right = cv.imdecode(np.frombuffer(jpg, np.uint8), cv.IMREAD_COLOR)
    left = cv.cvtColor(mask, cv.COLOR_GRAY2BGR) if show_mask else frame
    panel = np.full((H+112, W*2, 3), (32, 23, 16), np.uint8)
    panel[48:H+48] = np.hstack((left, right))
    def label(s, x, y, color=(208, 225, 235)):
        cv.putText(panel, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, .61, color, 1, cv.LINE_AA)
    label('01   /   PERSON MASK' if show_mask else '01   /   CAMERA', 20, 31)
    label(f'02   /   RECEIVER PREVIEW     BLUR {level}', W+20, 31, (168, 238, 70))
    label(stats, 20, H+76)
    label('1 2 3  blur       M  mask       Q  quit', 20, H+100, (164, 145, 133))
    cv.imshow('OrinFocus', panel)
    return cv.waitKey(1) & 255


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensor', type=int, default=0)
    p.add_argument('--flip', type=int, choices=range(8), default=0)
    p.add_argument('--video', help='CSI 대신 동영상 파일로 실험')
    p.add_argument('--model', type=Path, default=Path.home()/'.cache'/'OrinFocus'/MODEL)
    p.add_argument('--cuda', action='store_true', help='CUDA DNN 지원 OpenCV 필요')
    p.add_argument('--quality', type=int, default=85)
    p.add_argument('--level', type=int, choices=(1, 2, 3), default=2)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--port', type=int, default=8080, help='0이면 수신 서버 끄기')
    p.add_argument('--csv', help='새 CSV 파일명 (기존 파일 덮어쓰기 금지)')
    args = p.parse_args()
    if not 1 <= args.quality <= 100:
        p.error('quality 범위는 1~100')
    net = load_model(args.model, args.cuda)
    with ExitStack() as stack:
        writer = None
        if args.csv:
            writer = csv.writer(stack.enter_context(open(args.csv, 'x', newline='')))
            writer.writerow(['frame','seconds','blur','quality','person_percent','base_bytes','roi_bytes','processing_ms'])
        if args.port:
            srv = server(args.port)
            stack.callback(srv.server_close)
            stack.callback(srv.shutdown)
        if not args.headless:
            stack.callback(cv.destroyAllWindows)
        source = frames(args)
        stack.callback(source.close)
        level, show_mask = args.level, False
        stats = 'Measuring JPEG payload...'
        count = base = roi = 0
        start = tick = None
        for idx, frame in enumerate(source, 1):
            t = time.perf_counter()
            if start is None:
                start = tick = t
            mask = segment(net, frame)
            result = render(frame, mask, level)
            jpg = encode(result, args.quality)
            ms = (time.perf_counter()-t)*1000
            if args.port:
                with srv.ready:
                    srv.jpeg = jpg
                    srv.ready.notify_all()
            # 기준 영상은 동일 프레임, 동일 JPEG 품질로 인코딩하고 크기만 기록한다.
            size = len(encode(frame, args.quality))
            base += size
            roi += len(jpg)
            count += 1
            if writer:
                writer.writerow([idx, round(t-start, 4), level, args.quality,
                                 round(float((mask>127).mean()*100), 2), size, len(jpg), round(ms, 2)])
            now = time.perf_counter()
            dt = now-tick
            if dt >= 1:
                stats = (f'{count/dt:.1f} FPS     JPEG {base*8/dt/1e6:.2f} -> {roi*8/dt/1e6:.2f} Mbps'
                         f'     SAVED {100*(1-roi/base):+.1f}%     PROCESS {ms:.0f} ms')
                print(stats, flush=True)
                count = base = roi = 0
                tick = now
            if not args.headless:
                key = preview(frame, jpg, mask, stats, show_mask, level)
                if key in (27, ord('q')):
                    break
                if key == ord('m'):
                    show_mask = not show_mask
                if key in (49, 50, 51):
                    level = key-48
                    count = base = roi = 0
                    tick = time.perf_counter()
        if start is None:
            raise RuntimeError('읽을 수 있는 프레임이 없습니다.')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, cv.error) as error:
        raise SystemExit(f'OrinFocus: {error}')
