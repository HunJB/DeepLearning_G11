"""맥 시연용 MuJoCo 데몬 실행기. demo.sh가 시뮬레이터 가상환경의 mjpython으로 실행한다.

reachy_mini(1.15.1·1.16.0)는 --no-media여도 화면을 띄우면 로봇 눈 카메라를 1280x720, 초당 25장으로
GPU에서 그려 압축 없이 UDP로 보낸다(초당 약 70MB). 면접 앱은 노트북 웹캠을 쓰므로 이 영상은 아무도 받지 않는다.
맥에서는 이 작업이 GPU를 쓰는 Qwen과 겹치면서 mjpython 메모리가 불어나므로, 눈 카메라 송출만 끄고
나머지 인자는 그대로 데몬에 넘긴다. MuJoCo 화면과 로봇 움직임은 그대로다.
"""
import runpy

from reachy_mini.daemon.backend.mujoco.backend import MujocoBackend

MujocoBackend.rendering_loop = lambda self, camera_name, port: None
runpy.run_module("reachy_mini.daemon.app.main", run_name="__main__", alter_sys=True)
