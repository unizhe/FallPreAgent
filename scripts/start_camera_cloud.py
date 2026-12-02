"""Launch the live camera service with the shared 1000-send Aliyun budget."""
import fcntl
import os
from pathlib import Path
import sys
from datetime import datetime
from uuid import uuid4


def main():
    root = Path(__file__).resolve().parents[1]
    python = root / '.venv/bin/python'
    if Path(sys.prefix).resolve() != (root / '.venv').resolve():
        os.execv(str(python), [str(python), str(Path(__file__).resolve())])
    directory = root / 'runs' / 'camera-aliyun-live-20261201'
    directory.mkdir(parents=True, exist_ok=True)
    # The decision worker recovers unfinished runs at startup. Only one
    # service may own this journal, including during model initialization.
    with (directory / 'service.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('此预算库已有服务在运行，请复用 http://127.0.0.1:8796/?cameraAcceptance=1')
        trace = directory / f'trace-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.jsonl'
        os.environ.update(FALLPRE_DECISION_MIN_INTERVAL_S='5',
                          FALLPRE_DECISION_MAX_RETRIES='0', FALLPRE_DECISION_TIMEOUT_S='5')
        os.chdir(root)
        print('Safari 摄像头真实云复核 http://127.0.0.1:8796/?cameraAcceptance=1', flush=True)
        sys.argv = ['scripts/webcam_pose_demo.py', '--port', '8796',
                          '--device', 'cpu', '--pose-model', 'yolo26n-pose', '--fall-mode', 'rgb',
                          '--agent-enabled', '--provider', 'aliyun', '--enable-network',
                          '--agent-http-budget', '1000', '--agent-db', str(directory / 'agent.sqlite3'),
                          '--agent-trace', str(trace), '--agent-queue-policy', 'baseline']
        # Spawned HTTP workers re-import this lightweight entry point. Import
        # the visual runtime only in the parent to avoid loading Torch per call.
        from webcam_pose_demo import main as serve
        serve()


if __name__ == '__main__':
    main()
