#!/usr/bin/env bash
# One CADET run with CARLA (port W12_PORT) and the client on this machine's A6000, in the cadet image.
# usage: ch3_run.sh <config> <app-module> [--set k=v ...]
# With ORIN_SSH set the server is started on the Orin (an `external` node) and fetched back afterwards.
# The caller holds the A6000 lock, and the Orin lock for an Orin run.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CADET_IMAGE=${CADET_IMAGE:-cadet:w1} CADET_GPUS='"device=1"'
export CADET_SCENARIO_RUNNER_DIR=${CADET_SCENARIO_RUNNER_DIR:?} CADET_CARLA_PYTHONAPI_DIR=${CADET_CARLA_PYTHONAPI_DIR:?}
export PYTHONPATH=$CADET_CARLA_PYTHONAPI_DIR/carla:$CADET_SCENARIO_RUNNER_DIR${W12_PYLIBS:+:$W12_PYLIBS}
PORT=${W12_PORT:-2100}
cfg=$1 mod=$2
shift 2
sets=("$@" --set source.carla.port=$PORT --set source.carla.gpu_index=0 --set nodes.1.gpu_index=0
      --set source.scenario.runner.image=$CADET_IMAGE)
if [ -n "${ORIN_SSH:-}" ]; then
    # shellcheck disable=SC2016  # expanded on the Orin
    remote='source ~/claspr/env.sh; cd ~/claspr/w12/code; export PYTHONPATH=$PWD:$HOME/claspr/w12/pylibs:$PYTHONPATH YOLO_AUTOINSTALL=False PYTHONUNBUFFERED=1'
    sets+=(--set nodes.1.launcher=external --set nodes.1.host="${ORIN_HOST:?}")
    serve=$(printf '%q ' "$cfg" --app-module "$mod" "${sets[@]}" --run 0 --node server --rep 0 --bind-host 0.0.0.0)
    ssh -o BatchMode=yes "$ORIN_SSH" "$remote; rm -rf outputs; nohup \$CLASPR_PY -m cadet serve $serve --model-dir ~/claspr/models \
        < /dev/null > ~/claspr/w12/server.log 2>&1 & echo \$! > ~/claspr/w12/server.pid"
    for _ in $(seq 60); do
        ssh -o BatchMode=yes "$ORIN_SSH" 'grep -q "Waiting for connection" ~/claspr/w12/server.log' && break
        sleep 2
    done
fi
scripts/cadet run "$cfg" --app-module "$mod" --model-dir "${CADET_MODELS:?}" "${sets[@]}"
rc=$?
docker ps -aq --filter publish=$PORT | xargs -r docker rm -f >/dev/null
if [ -n "${ORIN_SSH:-}" ]; then
    ssh -o BatchMode=yes "$ORIN_SSH" 'kill $(cat ~/claspr/w12/server.pid) 2>/dev/null; sleep 1'
    run=$(ls -td outputs/*/*/*-r0 | head -1)
    scp -q -o BatchMode=yes "$ORIN_SSH:claspr/w12/code/outputs/*/*/*-r0/server_metrics_server.csv" "$run/"
    scp -q -o BatchMode=yes "$ORIN_SSH:claspr/w12/server.log" "$run/logs/server_server.log"
fi
exit $rc
