#!/bin/bash
# On-start script for the vast.ai "strata-lmcache 2x3090" template.
#
# One box, three processes: the LMCache store and two engines (one card each) over a shared /data.  Everything is
# printed to stdout as well as to /data/logs/onstart.log, so the instance's own log in the vast console shows the
# progress; the script never returns, because a container whose main process exits is taken offline.
#
# Environment (from the template): MODEL, FAMILY, CONTEXT, L1_GB, NS, TRACE, API_KEY, ENGINES.
set -u

mkdir -p /data/logs /data/l2 /data/Strata-data
exec > >(tee -a /data/logs/onstart.log) 2>&1

step() { echo "[onstart $(date +%H:%M:%S)] $*"; }

# The container's own disk is the NVMe; /data on these hosts is a loop image (556 MB/s against 3.1 GB/s), so the model
# files belong on the former.  Done before the first download, so nothing is ever copied twice; a second start finds the
# link and skips it.
if [ ! -L /data/Strata-data ]; then
  mkdir -p /models
  [ -d /data/Strata-data ] && cp -a /data/Strata-data/. /models/Strata-data/ && rm -rf /data/Strata-data
  mkdir -p /models/Strata-data
  ln -sfn /models/Strata-data /data/Strata-data
fi

step "host: $(nproc) cpus, $(awk '/MemTotal/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB RAM"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[onstart] gpu /'

# ---- 1. the store.  The engine image carries no python, so it is provisioned once into /data.
if [ ! -x /data/lmcache-venv/bin/lmcache ]; then
  step "installing python3 + lmcache into /data/lmcache-venv (2-3 minutes)"
  apt-get update -qq && apt-get install -y -qq python3 python3-venv
  python3 -m venv /data/lmcache-venv
  /data/lmcache-venv/bin/pip install -q --upgrade pip
  /data/lmcache-venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch
  /data/lmcache-venv/bin/pip install -q lmcache==0.5.7.post1
fi

step "starting the store on :8085 (http :8086, L1 ${L1_GB:-8} GiB, L2 /l2)"
LMCACHE_DISABLE_BANNER=1 /data/lmcache-venv/bin/lmcache server \
  --host 0.0.0.0 --port 8085 --http-host 0.0.0.0 --http-port 8086 \
  --transport zmq --supported-transfer-mode engine_driven \
  --l1-size-gb "${L1_GB:-8}" --eviction-policy LRU \
  --l2-adapter '{"type":"fs","base_path":"/l2"}' \
  > /data/logs/lmcache.log 2>&1 &
for i in $(seq 1 90); do curl -sf http://127.0.0.1:8086/healthcheck >/dev/null && break; sleep 2; done
step "store health: $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8086/healthcheck)"

# ---- 2. the engines: own PORT, PRESET, card and state dir; the model folder is shared.
engine() {   # port preset gpu
  env PORT="$1" PRESET="$2" GPUS="$3" \
      MODEL="${MODEL:-}" FAMILY="${FAMILY:-}" CONTEXT="${CONTEXT:-32768}" VISION="${VISION:-gpu}" \
      XDG_STATE_HOME="/data/state-$2" XDG_CONFIG_HOME="/data/config-$2" HOME="/data/home-$2" \
      STRATA_KEY_FILE="/data/state-$2/api-key" API_KEY="${API_KEY:-sk-strata-test-0000000001}" \
      STRATA_ROUTE_TAIL_SKIP=7 \
      STRATA_LMCACHE=tcp://127.0.0.1:8085 STRATA_LMCACHE_HTTP=http://127.0.0.1:8086 \
      STRATA_LMCACHE_NAMESPACE="${NS:-strata}" \
      STRATA_LMCACHE_HEAD_CHECKPOINTS="${HEAD_CHECKPOINTS:-1}" STRATA_LMCACHE_HEAD_EVERY="${HEAD_EVERY:-16384}" \
      STRATA_LMCACHE_REPLACE_RAM=1 STRATA_LMCACHE_TRACE="${TRACE:-1}" \
      nohup /opt/strata/entrypoint.sh run > "/data/logs/strata-$1.log" 2>&1 &
}

step "engine 8087 on gpu 0 (model ${MODEL:-<recommended>}, context ${CONTEXT:-32768})"
engine 8087 a 0
for i in $(seq 1 1080); do curl -sf http://127.0.0.1:8087/health >/dev/null && break; sleep 5; done
step "8087 health: $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8087/health)"
tail -5 /data/logs/strata-8087.log 2>/dev/null | sed 's/^/[8087] /'

if [ "${ENGINES:-2}" != "1" ]; then
  step "engine 8088 on gpu 1"
  engine 8088 b 1
fi

step "up: store :8086, engines :8087 and :8088, logs under /data/logs - this script now sleeps forever"
sleep infinity
