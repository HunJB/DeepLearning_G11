"""면접 로봇 통합 모듈 (기획안 5절: 단일 Python 프로세스)

  flow.py   : 면접 흐름(기획안 'MVP 사용자 흐름' 1∼10단계)과 예외 처리. 아래 네 연동부만 부른다
  llm.py    : LLM 연동부(인터페이스, SafeLLM, 모의 LLM). LLM은 create_llm()에 등록한다
  llm_local.py   : 음성 모듈의 로컬 Qwen 연결(--llm qwen)
  voice.py  : 음성 연동부(인터페이스, 콘솔 대역). 음성 모듈은 create_voice()에 등록한다
  voice_local.py : 음성 모듈(Voice_Interview) 연결(--voice local)
  motion.py : 모션 연동부. 별도 스레드에서 재생, 겹침 규칙, Reachy Mini 데몬 연결
  image.py  : 이미지 모듈(Image_Recognition/vision.py) 연결
  keys.py   : 콘솔 입력(Enter = 답변 종료, q = 면접 종료)
실행은 레포 최상위의 main.py.
"""
