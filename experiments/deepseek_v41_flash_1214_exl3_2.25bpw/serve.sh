# usage: serve.sh <config> <log> ; replaces the running test server on 8091
p=$(ss -ltnp 'sport = :8091' | grep -oP 'pid=\K[0-9]+' | head -1); [ -n "$p" ] && kill -TERM $p && while kill -0 $p 2>/dev/null; do sleep 1; done
sleep 4; cd ~/src/ds41/tabbyAPI; nohup .venv/bin/python main.py --config "$1" > "$2" 2>&1 &
pid=$!; for i in $(seq 200); do curl -sf localhost:8091/v1/models >/dev/null && { echo ready; exit 0; }; kill -0 $pid 2>/dev/null || { echo DIED; tail -15 "$2"; exit 1; }; sleep 2; done; echo TIMEOUT; exit 1
