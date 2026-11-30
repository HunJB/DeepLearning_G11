"""1순위: 카메라 영상 받기 (F0)

현장 시연은 실제 로봇이 아닌 조원 노트북으로 한다(교수님 코멘트). 그래서 입력은 노트북 웹캠이다.

- 별도 스레드가 웹캠을 계속 읽고 가장 최근 프레임 하나만 들고 있는다.
  분석이 카메라보다 느려도 밀린 프레임이 쌓이지 않아 지연이 늘어나지 않는다.
- read()는 이미 돌려준 프레임을 다시 주지 않는다. MediaPipe VIDEO 모드는 시각이 계속 커져야 한다.
- 영상·사진은 저장하지 않는다(F10).

완료 기준(문서 0-1): 초당 10장 이상, 지연 0.5초 이하.
이 파일을 직접 실행하면 해상도·초당 장수·프레임 지연을 화면에 보여 주고, 끝날 때 기준 통과 여부를 출력한다.
    python camera.py [카메라 번호]
"""
import sys
import threading
import time

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720  # 2 m 발표에서 눈 판정에 필요한 해상도(문서 4장). 웹캠이 못 주면 낮은 값으로 열린다
MIN_FPS = 10
MAX_LATENCY_S = 0.5


class Camera:
    def __init__(self, index=0, width=WIDTH, height=HEIGHT):
        # 윈도우 기본 백엔드(MSMF)는 여는 데 몇 초씩 걸려서 DirectShow를 쓴다
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"카메라 {index}번을 열 수 없습니다.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # 압축 없이(YUY2) 720p를 받으면 초당 5장까지 떨어진다(이 노트북에서 측정). 그래서 MJPG를 요청한다.
        # DirectShow는 해상도를 바꾸면 형식이 YUY2로 돌아가므로 반드시 해상도 다음에 설정한다.
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        ok, frame = self._cap.read()
        if not ok:
            self._cap.release()
            raise RuntimeError("카메라에서 프레임을 받지 못했습니다.")
        self.height, self.width = frame.shape[:2]  # 실제로 열린 해상도

        self._cond = threading.Condition()
        self._frame, self._t = frame, time.monotonic()
        self._seq, self._last_seq = 1, 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            t = time.monotonic()
            with self._cond:
                if ok:
                    self._frame, self._t, self._seq = frame, t, self._seq + 1
                else:
                    self._running = False  # 카메라가 끊겼다
                self._cond.notify_all()

    def read(self, timeout=1.0):
        """새 프레임을 기다려 (frame, t)를 돌려준다. t: 받은 시각(time.monotonic, 초).
        카메라가 끊겼거나 timeout 안에 새 프레임이 없으면 None."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._last_seq or not self._running, timeout)
            if self._seq == self._last_seq:
                return None
            self._last_seq = self._seq
            return self._frame, self._t

    def close(self):
        self._running = False
        self._thread.join(timeout=2.0)
        self._cap.release()


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cam = Camera(index)
    print(f"카메라 {index}번: {cam.width}x{cam.height}")
    latencies, times = [], []
    try:
        while True:
            got = cam.read()
            if got is None:
                print("카메라에서 프레임이 끊겼습니다.")
                break
            frame, t = got
            latency = time.monotonic() - t  # 프레임을 받은 뒤 여기서 쓰기까지 걸린 시간
            latencies.append(latency)
            times.append(t)

            recent = [x for x in times if x > t - 1.0]  # 최근 1초 동안 받은 장수
            lines = [f"{cam.width}x{cam.height}",
                     f"fps     {len(recent):3d}",
                     f"latency {latency * 1000:5.1f} ms",
                     "q: quit"]
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("camera (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()

    if len(times) < 2:
        return
    fps = (len(times) - 1) / (times[-1] - times[0])
    p95 = float(np.percentile(latencies, 95))
    print(f"초당 장수 {fps:.1f} (기준 {MIN_FPS} 이상): {'통과' if fps >= MIN_FPS else '미달'}")
    print(f"지연 95% {p95 * 1000:.0f} ms (기준 {MAX_LATENCY_S * 1000:.0f} ms 이하): "
          f"{'통과' if p95 <= MAX_LATENCY_S else '미달'}")
    print("※ 지연은 프레임을 받은 뒤부터 잰 값이다. 렌즈에서 드라이버까지의 지연(보통 수십 ms)은 포함되지 않는다.")


if __name__ == "__main__":
    main()
