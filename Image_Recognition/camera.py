"""1순위: 카메라 입력 (F0)

시연은 노트북 웹캠으로 한다. 분석·Reachy Mini 시뮬레이터 모두 같은 노트북에서 돈다.
OpenCV는 따로 정하지 않으면 640×480으로 받는 경우가 많아 1280×720을 요청한다(눈 판정 정밀도, 문서 4장).
웹캠이 요청한 해상도를 못 주면 실제 해상도를 알려 준다.

시연 거리: 노트북에서 약 0.8∼1 m(문서 4.1).
  - 더 멀면: 얼굴 폭이 화면 가로의 약 10%보다 작아져 얼굴을 아예 못 찾는다. 해상도를 높여도 같다 [시험]
  - 더 가까우면: 어깨가 화면 아래로 잘려 자세 판정이 꺼진다 [추정]
"""
import cv2

WIDTH, HEIGHT = 1280, 720
MIN_WIDTH = 1280  # 이보다 작으면 경고(눈 판정 여유가 줄어든다)
DISTANCE_HINT = "sit 0.8-1 m from laptop, shoulders in view"  # 화면 안내(OpenCV 글꼴은 영어만)
FIRST_FRAME_TRIES = 30  # 열린 직전 몇 프레임은 비어 올 수 있다


class CameraError(RuntimeError):
    """웹캠을 쓸 수 없다. 메시지는 사용자에게 그대로 보여 줄 수 있는 원인 설명이다(장치 점검)."""


def open_camera(index=0, width=WIDTH, height=HEIGHT):
    """웹캠을 열고 (cap, (실제 가로, 세로))를 돌려준다. 열 수 없거나 영상이 오지 않으면 CameraError."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise CameraError("웹캠을 열 수 없습니다. 다른 프로그램(Reachy Mini daemon --mockup-sim 등)이 쓰고 있는지 확인하세요.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 쌓인 옛 프레임 때문에 생기는 지연을 줄인다(지원하는 백엔드에서만)
    # macOS에서 카메라 권한이 없으면 열리기는 해도 영상이 오지 않는다. 첫 프레임까지 받아야 성공으로 본다
    if not any(cap.read()[0] for _ in range(FIRST_FRAME_TRIES)):
        cap.release()
        raise CameraError("웹캠에서 영상이 오지 않습니다. macOS면 시스템 설정 > 개인정보 보호 및 보안 > 카메라에서 "
                          "터미널(또는 실행 중인 앱)의 권한을 켜 주세요.")
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print(f"카메라 {index}: {size[0]}x{size[1]}")
    if size[0] < MIN_WIDTH:
        print(f"경고: 가로 {size[0]} px. 1 m보다 멀면 시선 판정이 불안할 수 있습니다(문서 4장).")
    return cap, size
