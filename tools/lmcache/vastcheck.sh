#!/bin/bash
# Strata + LMCache 验证脚本：在 vast 实例里（root）直接跑。
#   用法:  bash /data/vastcheck.sh
# 前提: 模板的 onstart 已经把 store(8086) 和两个引擎(8087/8088) 拉起来。
set -u

say() { printf '\n===== %s =====\n' "$*"; }

say "0. 容器与内存"
ps -eo pid,rss,etime,args --sort=-rss | head -6
free -g | head -2
df -h /data | tail -1

say "1. store"
curl -s -m 5 http://127.0.0.1:8086/healthcheck; echo
curl -s -m 5 http://127.0.0.1:8086/status \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); m=d["storage_manager"]; l=m["l1_managers"]["_default"]; print("L1 objects:", l["total_object_count"], "used MiB:", l["memory_used_bytes"]//1048576, "l2:", [a.get("type") for a in m.get("l2_adapters",[])])' 2>/dev/null \
  || curl -s -m 5 http://127.0.0.1:8086/status | head -c 300

say "2. 两个引擎"
for p in 8087 8088; do
  printf 'port %s health: ' "$p"; curl -s -m 5 "http://127.0.0.1:$p/health" || echo "(no answer)"
  echo
done
MODEL=$(curl -s -m 5 http://127.0.0.1:8087/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
echo "model id: ${MODEL:-<未取到>}"

say "3. 同一段长 prompt 打两个实例（这是核心测试）"
P="$(seq 1 1400 | sed 's/^/Sentence number /' | paste -sd' ')"
post() { # $1 port
  printf '{"model":"%s","messages":[{"role":"user","content":"%s"}],"max_tokens":24}' "${MODEL:-x}" "$P" > /tmp/req.json
  curl -s -m 600 -o /tmp/resp-$1.json -w "port $1: http=%{http_code} time=%{time_total}s\n" \
    -H 'Content-Type: application/json' -H "Authorization: Bearer ${API_KEY:-sk-strata-test-0000000001}" \
    --data @/tmp/req.json "http://127.0.0.1:$1/v1/chat/completions"
}
post 8087
sleep 5
post 8088

say "4. 关键日志"
grep -hE "published .*tokens|handed .*tokens|head (end|kept|skipped)|head found at|read .* tokens back|no hit|dropped a restored|lmcache_state" \
  /data/logs/strata-8087.log /data/logs/strata-8088.log 2>/dev/null | tail -40

say "5. trace（如果 TRACE=1）"
grep -hE "probe end=|window probe" /data/logs/strata-8088.log 2>/dev/null | tail -20

say "完成"
echo "把第 1/2/3/4 节的输出贴回来即可。"
