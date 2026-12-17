#!/usr/bin/env bash
# One Class C run of the Ch3 comparison, with the device tier on a separate machine.
#
# usage: run_ch3_c.sh <combo> <rep> <out_dir> [extra cadet --set arguments]
#   combo   dd, dc, cd or cc: where perception and control run (d = device, c = cloud)
#   rep     repetition number; also the run's seed
#   out_dir where the run's directory is copied (the run itself writes under outputs/)
#
# The device tier is a venv on the machine named by ORIN_HOST and ORIN_USER (its
# CADET source and libraries under ~/w13, see docs of this example); the cloud tier
# is a local process on the GPU named by CH3_GPU. Environment:
#   ORIN_HOST, ORIN_USER   the device machine (the caller sources its own settings)
#   CH3_TAG                suffix for the run name, to tell a variant from the base cell
#   CLASPR_SSD            fast scratch disk root (defaults build on it)
#   CH3_ROOT               scratch tree: deps/ (DeepSORT), ssh/ (config, ctl/ master socket)
#   CH3_MODELS             directory holding yolov8s.pt, yolov8x.pt
#   CH3_CARLA_PORT         CARLA rpc port (default 2200)
#   CH3_GPU                host GPU index the cloud tier runs on (default 1); CARLA uses 0
#   CADET_SCENARIO_RUNNER_DIR, CADET_CARLA_PYTHONAPI_DIR   as scripts/cadet
# An ssh master connection to the device machine must be open at $CH3_ROOT/ssh/ctl/<device>.sock
# (the run reaches the machine through it and holds no key).
set -euo pipefail

combo=$1; rep=$2; out=$3; shift 3
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
root=${CH3_ROOT:-$CLASPR_SSD/cadet_ch3}
port=${CH3_CARLA_PORT:-2200}
case $combo in
    dd) perception=device; control=device ;;
    dc) perception=device; control=cloud ;;
    cd) perception=cloud; control=device ;;
    cc) perception=cloud; control=cloud ;;
    *) echo "combo must be dd, dc, cd or cc" >&2; exit 2 ;;
esac

# Device machine: the current source, then this run. The cloud tier is reached from it
# at this machine's address on the route to it.
rsync -a --delete --exclude __pycache__ --exclude outputs -e "ssh -F $root/ssh/config" \
    "$repo/cadet" "$repo/examples" "$repo/configs" "$repo/pyproject.toml" "$ORIN_USER@$ORIN_HOST:w13/src/"
here=$(ip route get "$ORIN_HOST" | sed -n 's/.* src \([0-9.]*\).*/\1/p')

export CADET_IMAGE=${CADET_IMAGE:-cadet:w1} CADET_GPUS="\"device=${CH3_GPU:-1}\""
export PYTHONPATH=$CADET_CARLA_PYTHONAPI_DIR/carla:$CADET_SCENARIO_RUNNER_DIR:$root/deps:$root/deps/py38
export CADET_DOCKER_ARGS="-v $root/deps:$root/deps:ro -e CADET_DEPS_DIR=$root/deps -v $root/ssh/ctl:/ssh/ctl -v $root/ssh/config:$HOME/.ssh/config:ro -v /etc/passwd:/etc/passwd:ro"

# A fresh simulator per run, and none left behind: only the container publishing this port.
drop_carla() { docker ps -aq --filter publish="$port" | xargs -r docker rm -f >/dev/null; }
trap drop_carla EXIT
drop_carla

name=ch3_c_${combo}${CH3_TAG:-}_r${rep}
cd "$repo"
rc=0
rm -rf "outputs/$name"
scripts/cadet run examples/leader_follower/ch3_c.yaml --app-module examples.leader_follower.app \
    --rep "$rep" --model-dir "${CH3_MODELS:-$CLASPR_SSD/claspr_models}" \
    --set source.carla.port="$port" --set source.carla.gpu_index=0 --set source.scenario.runner.image="$CADET_IMAGE" \
    --set nodes.1.launcher=ssh_venv --set nodes.1.host="$ORIN_HOST" --set nodes.1.user="$ORIN_USER" \
    --set nodes.1.venv="/home/$ORIN_USER/w13/w13_venv" --set nodes.2.host="$here" --set nodes.2.gpu_index=0 \
    --set app.params.placement.perception=$perception --set app.params.placement.control=$control \
    "$@" --set experiment.name="$name" --set experiment.seed="$rep" || rc=$?
mkdir -p "$out"
cp -r outputs/"$name"/leader_follower/* "$out"/ 2>/dev/null || true
exit $rc
