#!/usr/bin/env bash
# One GPU session for the agent arms: start vLLM on the VM, tunnel it to this laptop, read its metrics, stop.
# B.Sc. official run (2026-11-18). MIMIC stays on the laptop; the VM only serves the model (no request logging).
#
#   tools/vllm_session.sh setup   student@HOST      # once per VM disk and profile: vLLM into its venv (uv, Python 3.12)
#   tools/vllm_session.sh start   student@HOST      # serve + tunnel 127.0.0.1:8000, waits until the model is up
#   tools/vllm_session.sh metrics                   # prefix-cache hit rate, tokens, MTP acceptance -> src/raw/logs/
#   tools/vllm_session.sh stop    student@HOST      # metrics, stop vLLM, fetch its log, close the tunnel
#   tools/vllm_session.sh stop    student@HOST --poweroff   # ... and shut the VM down instead of 60 min idle (EUR 5.30)
#   tools/vllm_session.sh tunnel  student@HOST [--watch]    # reopen the tunnel if it is down (--watch: every minute)
#   tools/vllm_session.sh describe                  # the profile's model, revision and vLLM (no VM)
#
# VLLM_PROFILE picks the model (2026-12-07: both new models into probe runs; default qwen4):
#   qwen4      Qwen4-35B-A3B-FP8            nightly vLLM (no release knows it yet), venv ~/vllm-qwen4
#   medgemma2  MedGemma 2 26B-A4B (BF16)    vLLM 0.34.0, venv ~/vllm; gated: needs HF_TOKEN
#   qwen38     Qwen3.8-27B-FP8              vLLM 0.34.0, venv ~/vllm (the model of the 19.11. pilot)
# One model per session on the one GPU: stop, then start the next profile (the venvs stay on the home disk).
# Needs VLLM_API_KEY (any secret; MIRA sends it). medgemma2 also needs a Hugging Face read token (accept Google's HAI-DEF
# terms on huggingface.co/google/medgemma-2-26B-A4B-it first): HF_TOKEN, or the file ~/.cache/huggingface/token that
# `hf auth login` writes; it travels on stdin like the key and is deleted on the VM at stop.
# SSH key: VLLM_SSH_KEY (default the IU .pem in ~/.ssh). DRY_RUN=1 prints the remote commands instead of running them
# (no VM, no cost). Switches for the pilot's comparison: MTP=0 (no speculative decoding), APC=0 (no prefix cache),
# KV=<dtype> (KV cache type instead of the profile's: auto, fp8, nvfp4), RUST=1 (vLLM's Rust frontend, which the
# Qwen4 recipe sets; default is the Python frontend every earlier run used).
# No align switch (removed 2026-12-07): vLLM 0.34.0 ignores --mamba-cache-mode ("deprecated ... It has no effect: Mamba
# prefix caching follows --enable-prefix-caching", engine/arg_utils.py), and the nightly of the qwen4 profile no longer
# accepts the flag, so it would stop that server from starting. The prefix cache of the linear-attention layers is on
# whenever --enable-prefix-caching is.
# --poweroff runs `sudo shutdown -h now` (GCP); the IU VM has no sudo, so there press Stop in the portal.
# The laptop side (2026-12-07, before the probe session; the tools and the tunnel run here, so the laptop must stay up
# while the GPU is billed): the tunnel sends keepalives, so a dead line closes it within about two minutes instead of
# leaving requests hanging until their timeout, and `tunnel --watch` reopens it until `stop`. On WSL, `start` keeps
# Windows awake (SetThreadExecutionState through powershell.exe: no sleep, screen stays on) until `stop`, 12 hours at
# most, the VM's cap; KEEPAWAKE=0 leaves that out. The lid stays open. vLLM's log goes to the VM's local NVMe, which a
# stop of the VM wipes; `stop` copies it to src/raw/logs/ and deletes it there, so no log stays on the IU disk.
set -euo pipefail

PROFILE=${VLLM_PROFILE:-qwen4}
SERVE_ENV=()          # environment of `vllm serve`, per profile
case $PROFILE in
qwen4)
  # Qwen4-35B-A3B in the official FP8 build (Apache 2.0; 35B parameters, 3B active per token), the repo's commit of
  # 2026-12-04 (HF API). vLLM 0.34.0, the latest release, does not know the architecture (Qwen4MoeForConditional-
  # Generation, added to vLLM's main branch on 2026-12-04, #71659), so the setup installs the nightly wheel of main at
  # 8a2b2f0 (2026-12-06), which also has the NVFP4 KV cache of the sparse-attention layers on SM12x GPUs such as the
  # RTX PRO 6000 (#72087). Flags as vLLM's recipe for one RTX PRO 6000 (recipes.vllm.ai/Qwen/Qwen4-35B-A3B, read
  # 2026-12-07), with our fixed context and parallelism; --disable-flashinfer-autotune is left out (the recipe: it only
  # shortens the start and costs prefill speed). The 20.5 GB N-gram table sits in the VM's RAM (vLLM's default).
  MODEL=Qwen/Qwen4-35B-A3B-FP8
  REVISION=4d35041fcd017a5608bd83bb65388757919d029c
  VENV=vllm-qwen4
  VLLM_SPEC='vllm==0.35.0rc1.dev354+g8a2b2f0de'
  VLLM_INDEX=https://wheels.vllm.ai/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1
  MODEL_FLAGS=(--trust-remote-code --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
               --attention-config.indexer_kv_dtype fp8)
  KV_DEFAULT=nvfp4          # trained for it (quantisation-aware), per the recipe
  MTP_CONFIG='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
  APC_FLAGS=(--enable-prefix-caching)
  # The nightly's strict tool calling (xgrammar structural tags for tools marked "strict", on by default through
  # VLLM_ENFORCE_STRICT_TOOL_CALLING; openai.pydantic_function_tool marks every agent tool strict) often leaves the
  # model unable to end its turn after a tool call: the call is parsed, then it writes on to max_tokens. 2026-12-07:
  # 17 of 140 agent calls without thinking ran to 32,768 tokens (about 3.6 min each); a synthetic test without record
  # data, 2 of 4 calls with strict tools, 0 of 8 without. Off here, so the forced close rests on the agent's own guard
  # (mimic_assistants._force_finish, 9d52adc), as with MedGemma 2, whose vLLM 0.34.0 parser enforces no tool choice.
  SERVE_ENV=(VLLM_ENFORCE_STRICT_TOOL_CALLING=0)
  GATED=0 ;;
medgemma2)
  # MedGemma 2 26B-A4B (Google, HAI-DEF terms; Gemma 4 mixture of experts, 25.2B parameters, 3.8B active), the
  # repo's commit of 2026-12-03 (HF API). Released in BF16 only and served as released: no recipe, so the KV cache
  # keeps the weights' precision. Gemma 4 and its tool and reasoning parsers are in vLLM 0.34.0, so it shares the
  # pinned venv of the 19.11. setup. Context 262,144, the architecture's limit; the model card validates 128K (131,072) -
  # runs above that are counted in the run health. No speculative decoding: MedGemma 2 has no draft head of its own.
  # Gemma 4's separate draft model (google/gemma-4-26B-A4B-it-assistant, trained for the base model) was in the profile
  # for a few hours on 2026-12-07 and was taken out before any run (models are served as released).
  MODEL=google/medgemma-2-26B-A4B-it
  REVISION=7b3cfd24a9016d61812993108993b225c840f38e
  VENV=vllm
  VLLM_SPEC='vllm==0.34.0'
  VLLM_INDEX=
  MODEL_FLAGS=(--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4)
  KV_DEFAULT=auto
  MTP_CONFIG=
  APC_FLAGS=(--enable-prefix-caching)
  GATED=1 ;;
qwen38)
  # Pinned 2026-12-02: the model repo's commit of 2026-11-07 (HF API) and the vLLM version of the 19.11. setup log.
  MODEL=Qwen/Qwen3.8-27B-FP8
  REVISION=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
  VENV=vllm
  VLLM_SPEC='vllm==0.34.0'
  VLLM_INDEX=
  MODEL_FLAGS=(--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml)
  KV_DEFAULT=fp8
  MTP_CONFIG='{"method":"mtp","num_speculative_tokens":3}'
  APC_FLAGS=(--enable-prefix-caching)   # the 19.11. start also passed --mamba-cache-mode align, which 0.34.0 ignores
  GATED=0 ;;
*)
  echo "VLLM_PROFILE must be qwen4, medgemma2 or qwen38 (got $PROFILE)"; exit 2 ;;
esac
KEY_FILE=${VLLM_SSH_KEY:-$(ls ~/.ssh/student-compute-env-*.pem 2>/dev/null | head -1 || true)}
RUN_DIR=${XDG_RUNTIME_DIR:-/tmp}; RUN_DIR=${RUN_DIR%/}
SOCK=$RUN_DIR/vllm-tunnel.sock
WATCH_PID=$RUN_DIR/vllm-tunnel-watch.pid
AWAKE_PID=$RUN_DIR/vllm-keepawake.winpid
TUNNEL_OPTS=(-o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -L 8000:127.0.0.1:8000)
PORT_DIR=$(cd "$(dirname "$0")/.." && pwd)
LOGDIR=$PORT_DIR/src/raw/logs
cmd=${1:-}; host=${2:-}

# --max-num-batched-tokens 16384 (2026-12-07): vLLM 0.34.0's default for an API server on a GPU of 70-160 GiB is 8192
# (engine/arg_utils.py), and vLLM's tuning guide recommends more than 8192 for throughput, "especially for smaller models
# on large GPUs" - both models are 3-4B active parameters on 96 GB. The 19.11. pilot (qwen38) ran with the default.
flags() {
  local kv=${KV:-$KV_DEFAULT}
  local f=(--host 127.0.0.1 --port 8000 --served-model-name "$MODEL" --revision "$REVISION" --max-model-len 262144
           --max-num-seqs 32 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.92 --language-model-only
           "${MODEL_FLAGS[@]}")
  if [[ $kv != auto ]]; then f+=(--kv-cache-dtype "$kv"); fi
  if [[ ${APC:-1} == 1 ]]; then
    f+=("${APC_FLAGS[@]}")
  fi
  if [[ ${MTP:-1} == 1 && -n $MTP_CONFIG ]]; then f+=(--speculative-config "$MTP_CONFIG"); fi
  printf '%q ' "${f[@]}"
}

remote() {   # run a script on the VM; keys travel on stdin, never on a command line
  if [[ ${DRY_RUN:-0} == 1 ]]; then echo "--- on $host:"; sed -E 's/(printf %s ).* > ~\/\.(vllm_key|hf_token)/\1*** > ~\/.\2/'; return; fi
  ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "$host" bash -s
}

metrics() {
  mkdir -p "$LOGDIR"
  local out=$LOGDIR/vllm_metrics_${PROFILE}_$(date +%Y%m%d_%H%M%S).prom
  [[ ${DRY_RUN:-0} == 1 ]] && { echo "--- curl /metrics -> $out"; return; }
  # without the key, say so instead of dying on set -u, which would stop `stop` before it stops vLLM
  [[ -n ${VLLM_API_KEY:-} ]] || { echo "no metrics: VLLM_API_KEY is not set"; return 0; }
  # --max-time: on 2026-12-07 a hung server held `stop` here for good; without metrics the stop goes on
  curl -sf --max-time 20 -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/metrics > "$out" || { rm -f "$out"; echo "no metrics (server down or hung?)"; return; }
  python3 - "$out" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
def total(name):
    return sum(float(v) for v in re.findall(rf"^{name}(?:{{[^}}]*}})?\s+([0-9.eE+-]+)$", text, re.M))
hits, queries = total("vllm:prefix_cache_hits_total"), total("vllm:prefix_cache_queries_total")
acc, drafts = total("vllm:spec_decode_num_accepted_tokens_total"), total("vllm:spec_decode_num_draft_tokens_total")
print(f"prompt tokens {total('vllm:prompt_tokens_total'):,.0f}, generated {total('vllm:generation_tokens_total'):,.0f}, "
      f"prefix-cache hit rate {hits / queries:.0%}" if queries else "prefix cache: no queries yet",
      f", MTP acceptance {acc / drafts:.0%}" if drafts else "")
PY
  echo "-> $out"
}

tunnel_up() { ssh -S "$SOCK" -O check "$host" 2>/dev/null; }

open_tunnel() {   # the control-master tunnel to vLLM on the VM, unless it is up already
  if [[ ${DRY_RUN:-0} == 1 ]]; then echo "--- tunnel: ssh -M -S $SOCK -fnNT ${TUNNEL_OPTS[*]} $host"; return; fi
  tunnel_up && return 0
  rm -f "$SOCK"   # left behind by a tunnel that died
  ssh -i "$KEY_FILE" -M -S "$SOCK" -fnNT "${TUNNEL_OPTS[@]}" "$host"
}

keep_awake() {   # WSL: Windows must not sleep while the GPU is billed (ends at stop, or by itself after 12 h)
  [[ ${KEEPAWAKE:-1} == 1 ]] && command -v powershell.exe >/dev/null || return 0
  if [[ ${DRY_RUN:-0} == 1 ]]; then echo "--- keep-awake: powershell.exe, SetThreadExecutionState until stop (12 h at most)"; return; fi
  if [[ -s $AWAKE_PID ]] && tasklist.exe /FI "PID eq $(cat "$AWAKE_PID")" /FI "IMAGENAME eq powershell.exe" /NH 2>/dev/null \
       | grep -qi powershell; then return 0; fi
  local out=$RUN_DIR/vllm-keepawake.out ps
  ps=$(cat <<'PS'
$k = Add-Type -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -Name KeepAwake -Namespace Win32 -PassThru
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED: no sleep, and no Modern Standby through the screen going dark
if ($k::SetThreadExecutionState([uint32]'0x80000003') -eq 0) { 'SetThreadExecutionState failed'; exit 1 }
"winpid=$PID"
Start-Sleep -Seconds 43200
PS
)
  setsid nohup powershell.exe -NoProfile -NonInteractive \
    -EncodedCommand "$(printf %s "$ps" | iconv -f UTF-8 -t UTF-16LE | base64 -w0)" > "$out" 2>&1 < /dev/null &
  for _ in $(seq 1 40); do grep -q 'winpid=' "$out" 2>/dev/null && break; sleep 0.5; done
  tr -d '\r' < "$out" | sed -n 's/^winpid=//p' > "$AWAKE_PID"
  if [[ -s $AWAKE_PID ]]; then
    echo "laptop kept awake until stop (Windows pid $(cat "$AWAKE_PID")): lid open, screen not locked"
  else
    rm -f "$AWAKE_PID"; echo "keep-awake did not start ($(tr -d '\r' < "$out" | head -1)): set Windows never to sleep by hand"
  fi
}

release_awake() {
  [[ ${DRY_RUN:-0} != 1 && -s $AWAKE_PID ]] || return 0
  # by pid and image name, so that a reused pid of another program is never hit
  taskkill.exe /FI "PID eq $(cat "$AWAKE_PID")" /FI "IMAGENAME eq powershell.exe" /F >/dev/null 2>&1 || true
  rm -f "$AWAKE_PID"; echo "keep-awake ended: the laptop may sleep again"
}

fetch_logs() {   # vLLM's logs to this laptop, then off the VM: no log stays on the IU disk
  local dest=$LOGDIR/vllm_serve_$(date +%Y%m%d_%H%M%S) files f ok=1
  if [[ ${DRY_RUN:-0} == 1 ]]; then echo "--- logs: vllm_serve_*.log (NVMe and ~) -> $dest/, then deleted on the VM"; return; fi
  files=$(ssh -i "$KEY_FILE" "$host" 'ls -1 /opt/dlami/nvme/vllm_serve_*.log ~/vllm_serve*.log 2>/dev/null' || true)
  [[ -n $files ]] || { echo "no vLLM log on the VM"; return 0; }
  mkdir -p "$dest"
  for f in $files; do scp -q -i "$KEY_FILE" "$host:$f" "$dest/" || ok=0; done
  if [[ $ok == 1 ]]; then
    ssh -i "$KEY_FILE" "$host" "rm -f $(printf '%q ' $files)" && echo "vLLM logs -> $dest/ (deleted on the VM)"
  else
    echo "not every vLLM log could be copied; left on the VM: $(echo $files)"
  fi
}

case $cmd in
describe)
  echo "profile=$PROFILE model=$MODEL revision=$REVISION vllm=${VLLM_SPEC#vllm==} venv=~/$VENV"
  echo "flags: $(flags)" ;;
setup)
  # Once per VM disk and profile: vLLM in its own venv. The IU image is Ubuntu 22.04 (Python 3.10, no sudo, own venvs
  # allowed), so uv brings Python 3.12 into the home directory; nothing system-wide changes.
  [[ -n $host ]] || { echo "usage: VLLM_PROFILE=$PROFILE $0 setup student@HOST"; exit 2; }
  { printf 'VENV=%q VLLM_SPEC=%q VLLM_INDEX=%q\n' "$VENV" "$VLLM_SPEC" "$VLLM_INDEX"; cat <<'EOF'
set -e
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h ~ | tail -1
free -g | head -2
export PATH=$HOME/.local/bin:$PATH
# The home disk is small (IU: 97 GB, ~33 GB free); uv's download cache goes to the local NVMe when there is one.
if [ -d /opt/dlami/nvme ]; then export UV_CACHE_DIR=/opt/dlami/nvme/uv-cache UV_LINK_MODE=copy; fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x ~/$VENV/bin/python ] || uv venv ~/$VENV --python 3.12 --seed
if [ -n "$VLLM_INDEX" ]; then
  # A nightly wheel lives on vLLM's own index, one directory per commit; the exact version pins the commit.
  uv pip install --python ~/$VENV/bin/python "$VLLM_SPEC" tiktoken --extra-index-url "$VLLM_INDEX"
else
  uv pip install --python ~/$VENV/bin/python "$VLLM_SPEC"
fi
~/$VENV/bin/python -c "import torch, transformers, vllm; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| GPU', torch.cuda.get_device_name(0))"
df -h ~ | tail -1
EOF
  } | remote
  ;;
start)
  [[ -n $host && -n ${VLLM_API_KEY:-} ]] || { echo "usage: VLLM_API_KEY=... VLLM_PROFILE=$PROFILE $0 start student@HOST"; exit 2; }
  # The token: HF_TOKEN, else the file `hf auth login` writes on this laptop (never in the repo).
  if [[ $GATED == 1 && -z ${HF_TOKEN:-} && -s ~/.cache/huggingface/token ]]; then HF_TOKEN=$(< ~/.cache/huggingface/token); fi
  [[ $GATED == 0 || -n ${HF_TOKEN:-} ]] || { echo "$MODEL is gated: set HF_TOKEN or run 'hf auth login' (read token, terms accepted on its HF page)"; exit 2; }
  run_env=""
  if [[ ${RUST:-0} == 1 ]]; then run_env=" VLLM_USE_RUST_FRONTEND=1"; fi
  for e in "${SERVE_ENV[@]}"; do run_env+=" $e"; done
  { printf 'umask 077; printf %%s %q > ~/.vllm_key\n' "$VLLM_API_KEY"
    if [[ $GATED == 1 ]]; then printf 'umask 077; printf %%s %q > ~/.hf_token\n' "$HF_TOKEN"; fi
    cat <<EOF
set -e
if [ -d /opt/dlami/nvme ]; then export HF_HOME=/opt/dlami/nvme/hf; fi   # local NVMe: fast, gone after a stop
[ -f ~/.hf_token ] && export HF_TOKEN=\$(cat ~/.hf_token)
source ~/$VENV/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import vllm; print('vllm', vllm.__version__, '| profile $PROFILE | model $MODEL @ $REVISION')"
if [ -f ~/vllm.pid ] && kill -0 \$(cat ~/vllm.pid) 2>/dev/null; then echo "vLLM already running (stop it before another profile)"; exit 0; fi
# right after a stop the previous server may still hold the GPU memory, and vLLM would refuse to start
for i in \$(seq 1 45); do [ -z "\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; [ \$i = 1 ] && echo "waiting for the GPU to be free"; sleep 2; done
SERVE_LOG=\$HOME/vllm_serve_$PROFILE.log
if [ -d /opt/dlami/nvme ]; then SERVE_LOG=/opt/dlami/nvme/vllm_serve_$PROFILE.log; fi
VLLM_API_KEY=\$(cat ~/.vllm_key)$run_env nohup vllm serve $MODEL $(flags) > \$SERVE_LOG 2>&1 < /dev/null &
echo \$! > ~/vllm.pid
echo "vLLM started (pid \$(cat ~/vllm.pid)), log \$SERVE_LOG"
EOF
  } | remote
  open_tunnel
  keep_awake
  [[ ${DRY_RUN:-0} == 1 ]] && exit 0
  echo -n "waiting for the model (download + load can take 10-20 min) "
  for _ in $(seq 1 240); do
    if curl -sf --max-time 10 http://127.0.0.1:8000/health >/dev/null; then echo; echo "ready: http://127.0.0.1:8000/v1 ($MODEL)"; exit 0; fi
    echo -n .; sleep 10
  done
  echo; echo "not up after 40 min; see vllm_serve_$PROFILE.log on the VM (/opt/dlami/nvme or ~)"; exit 1 ;;
tunnel)
  [[ -n $host ]] || { echo "usage: $0 tunnel student@HOST [--watch]"; exit 2; }
  if [[ ${3:-} != --watch || ${DRY_RUN:-0} == 1 ]]; then open_tunnel && echo "tunnel up: http://127.0.0.1:8000/v1"; exit; fi
  echo $$ > "$WATCH_PID"
  echo "watching the tunnel every minute until stop (pid $$)"
  while :; do
    if ! tunnel_up; then
      if open_tunnel; then echo "[$(date +%T)] tunnel reopened"
      else echo "[$(date +%T)] tunnel down: VM running? laptop on the network the portal was opened from?"; fi
    fi
    sleep 60
  done ;;
metrics)
  metrics ;;
stop)
  [[ -n $host ]] || { echo "usage: $0 stop student@HOST [--poweroff]"; exit 2; }
  if [[ ${DRY_RUN:-0} != 1 && -s $WATCH_PID ]]; then   # the watcher first, or it would reopen the tunnel
    w=$(cat "$WATCH_PID"); grep -q vllm_session "/proc/$w/cmdline" 2>/dev/null && kill "$w" 2>/dev/null || true
    rm -f "$WATCH_PID"
  fi
  metrics || true
  # waits until vLLM has exited, so that its log is complete and the GPU free for the next profile
  remote <<'EOF' || echo "VM not reachable (stopped already?)"
if [ -f ~/vllm.pid ]; then
  pid=$(cat ~/vllm.pid); kill -INT $pid 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  rm -f ~/vllm.pid
fi
rm -f ~/.hf_token
tail -3 /opt/dlami/nvme/vllm_serve_*.log ~/vllm_serve*.log 2>/dev/null || true
EOF
  fetch_logs
  [[ ${DRY_RUN:-0} == 1 ]] || ssh -S "$SOCK" -O exit "$host" 2>/dev/null || true
  release_awake
  if [[ ${3:-} == --poweroff ]]; then
    remote <<< "if sudo -n true 2>/dev/null; then echo 'VM shutting down'; sudo -n shutdown -h now; else echo 'no sudo here: press Stop in the portal'; fi" || true
  else
    echo "vLLM stopped. Press Stop in the portal now (otherwise the VM idles 60 min at EUR 5.30/h)."
  fi ;;
*)
  awk 'NR > 1 && /^set -euo/ {exit} NR > 1' "$0"; exit 2 ;;
esac
