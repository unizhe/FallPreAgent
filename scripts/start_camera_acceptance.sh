#!/bin/sh
# Start the local mock service. Camera access begins from the Safari page.
set -eu

usage() {
    echo "用法：$0 [端口]（默认 8780）"
}

if [ "$#" -eq 1 ] && { [ "$1" = '-h' ] || [ "$1" = '--help' ]; }; then
    usage
    exit 0
fi
if [ "$#" -gt 1 ]; then
    usage >&2
    exit 2
fi
port=${1-8780}
case "$port" in
    ''|*[!0-9]*|??????*) usage >&2; exit 2 ;;
esac
if [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
    usage >&2
    exit 2
fi

cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then
    echo '缺少项目的 .venv/bin/python。请按 README 的环境和视觉资源说明准备本机环境。' >&2
    exit 1
fi
mkdir -p runs
run_dir=$(mktemp -d "$PWD/runs/camera-acceptance-mock-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "本次记录目录：$run_dir"
echo "看到 Ready 后，请用 Safari 打开 http://127.0.0.1:$port/?cameraAcceptance=1"
exec .venv/bin/python scripts/webcam_pose_demo.py \
    --port "$port" --device cpu --imgsz 640 --pose-model yolo26n-pose --fall-mode rgb \
    --agent-enabled --provider mock --agent-http-budget 0 --agent-queue-policy baseline \
    --agent-db "$run_dir/agent.sqlite3" --agent-trace "$run_dir/service.jsonl"
