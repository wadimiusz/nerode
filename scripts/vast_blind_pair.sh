#!/usr/bin/env bash
# Train a sealed blind pair (scripts/make_blind_pair.py) on a rented vast.ai GPU, then destroy it.
#
#   scripts/vast_blind_pair.sh --dry-run   # only show which offers it would try, and the price
#   scripts/vast_blind_pair.sh             # rent, train, copy back, destroy
#
# How it chooses a machine. Not the cheapest one: cheap hosts tend to be slow to start, and the
# wait costs more than the cents. Among offers under a price cap that pass the quality filter, it
# prefers machines that started fast before (remembered in ~/.config/nerode/vast_fast_machines.json),
# then the fastest network and disk; price only breaks ties. If an instance does not start within
# START_TIMEOUT seconds it is destroyed and the next offer is tried (up to 3).
#
# From the moment an instance is rented, a trap destroys it on ANY exit (error, Ctrl+C, success).
# Arguments are passed to make_blind_pair.py, e.g. --pattern-len 9 --tv 0.40-0.45.
# It copies the working tree's code (not caches, not blind/, not out/), runs make_blind_pair.py
# there with the secret folder on the remote machine, then copies back blind/ (the new pair) into
# this repository and the secret files into ~/nerode_blind_secret (NERODE_SECRET), unprinted.
# Needs: the vastai CLI (on PATH or via uvx) with your API key, an SSH key registered at vast.ai,
# python3, tar. Run it yourself: agents must not hold the vast.ai key.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SECRET_LOCAL="${NERODE_SECRET:-$HOME/nerode_blind_secret}"
# Vast's own base image: big, but cached on most hosts, so it starts fastest (docs.vast.ai,
# "Why use Vast.ai base images?"). uv installs torch with its own CUDA libraries anyway.
IMAGE="${VAST_IMAGE:-vastai/base-image:cuda-12.8.1-auto}"
MAX_DPH="${VAST_MAX_DPH:-0.35}"          # $/hour cap
START_TIMEOUT="${VAST_START_TIMEOUT:-360}" # seconds to reach "running" before trying another host
FAST_DB="${XDG_CONFIG_HOME:-$HOME/.config}/nerode/vast_fast_machines.json"
# Quality filter:
#   compute_cap>=750  Turing or newer: current torch wheels have no kernels for Pascal (GTX 10xx);
#   gpu_frac>=0.5     at most one neighbour on the machine: the network and disk are shared;
#   inet_down_cost    some hosts charge per GB, and we download several GB;
#   the rest          a reliable host with a fast network and disk (pulling the image and the
#                     Python packages is most of the waiting).
QUERY="num_gpus=1 gpu_frac>=0.5 compute_cap>=750 reliability>0.99 inet_down>800 inet_up>200 \
inet_down_cost<=0.005 disk_bw>1000 direct_port_count>=1 cuda_vers>=12.8 disk_space>=40 gpu_ram>=8 \
dph_total<${MAX_DPH} verified=true rentable=true"
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
# the vastai CLI: installed on PATH, or run through uv (uvx fetches the PyPI package "vastai")
if command -v vastai >/dev/null; then VAST=(vastai); else VAST=(uvx vastai); fi

say() { printf '\n== %s\n' "$*"; }

say "searching offers: $QUERY"
# candidates, best first: "offer machine gpu $/h down up disk geo known"
mapfile -t CANDS < <("${VAST[@]}" search offers "$QUERY" --raw | python3 -c '
import json, sys
offers = json.load(sys.stdin)
try:
    fast = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    fast = {}
if not offers:
    sys.exit("no offer matches; raise VAST_MAX_DPH or relax the query")
def quality(o):
    return (min(o.get("inet_down", 0), 3000) / 3000 + min(o.get("disk_bw", 0), 5000) / 5000
            + 20 * (o.get("reliability", 0) - 0.99))
def key(o):
    known = str(o.get("machine_id")) in fast
    # remembered fast starters first, then quality; price only as a small tie-breaker
    return (not known, -(quality(o) - 0.2 * o["dph_total"]))
for o in sorted(offers, key=key)[:5]:
    geo = (o.get("geolocation") or "?").replace(" ", "_").replace(",", "")
    print(o["id"], o.get("machine_id", "?"), o["gpu_name"].replace(" ", "_"),
          "%.3f" % o["dph_total"], int(o.get("inet_down", 0)), int(o.get("inet_up", 0)),
          int(o.get("disk_bw", 0)), geo, "known-fast" if str(o.get("machine_id")) in fast else "-")
' "$FAST_DB")
for c in "${CANDS[@]}"; do
  read -r O M G P D U B GE K <<<"$c"
  [[ "$K" == "known-fast" ]] && K="(started fast before)" || K=""
  echo "  offer $O (machine $M): $G, \$$P/h, net $D/$U Mb/s, disk $B MB/s, $GE $K"
done
read -r _ _ _ P1 _ <<<"${CANDS[0]}"
echo "expected: ~1 h for setup + two models -> about \$$(python3 -c "print(round(1.2*$P1, 2))")"
if (( DRY )); then echo "(dry run: nothing rented)"; exit 0; fi

INST=""
cleanup() {
  [[ -n "$INST" ]] || return 0
  say "destroying instance $INST"
  # newer CLI versions ask "are you sure?"; printf, not `yes`: with pipefail, `yes` dying of
  # SIGPIPE would make a success look like a failure
  if printf 'y\n' | "${VAST[@]}" destroy instance "$INST"; then echo "destroyed"
  else echo "!! could not destroy $INST — do it by hand: uvx vastai destroy instance $INST"; fi
  "${VAST[@]}" show instances 2>/dev/null | grep -q "$INST" \
    && echo "!! $INST still listed — check: uvx vastai show instances" || true
  INST=""
}
trap cleanup EXIT

remember_fast() {  # machine id, seconds to start
  mkdir -p "$(dirname "$FAST_DB")"
  python3 - "$FAST_DB" "$1" "$2" <<'PY'
import json, sys, time
path, machine, secs = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    db = json.load(open(path))
except (OSError, ValueError):
    db = {}
db[machine] = {"start_seconds": secs, "when": time.strftime("%Y-%m-%d %H:%M")}
json.dump(db, open(path, "w"), indent=1)
PY
}

STARTED=0
for c in "${CANDS[@]:0:3}"; do
  read -r OFFER MACHINE GPU _ <<<"$c"
  say "renting offer $OFFER ($GPU, machine $MACHINE)"
  CREATED="$("${VAST[@]}" create instance "$OFFER" --image "$IMAGE" --disk 40 --ssh --direct --raw)"
  INST="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["new_contract"])' "$CREATED")"
  echo "instance $INST; waiting up to $((START_TIMEOUT / 60)) min for it to start (status every 30 s)"
  T0=$SECONDS; STATUS=""
  while (( SECONDS - T0 < START_TIMEOUT )); do
    STATUS="$("${VAST[@]}" show instance "$INST" --raw | python3 -c \
      'import json,sys; d=json.load(sys.stdin); print(d.get("actual_status") or d.get("status") or "")')"
    [[ "$STATUS" == "running" ]] && break
    [[ "$STATUS" == "exited" || "$STATUS" == "offline" ]] && break
    (( (SECONDS - T0) % 30 < 10 )) && echo "  $(( (SECONDS - T0) / 60 ))m$(( (SECONDS - T0) % 60 ))s: ${STATUS:-?}"
    sleep 10
  done
  if [[ "$STATUS" == "running" ]]; then
    echo "running after $(( SECONDS - T0 )) s"
    (( SECONDS - T0 <= 240 )) && remember_fast "$MACHINE" "$(( SECONDS - T0 ))"
    STARTED=1; break
  fi
  echo "not running after $(( SECONDS - T0 )) s (status: ${STATUS:-?}); trying the next offer"
  cleanup
done
(( STARTED )) || { echo "no instance started; try later or raise VAST_MAX_DPH"; exit 1; }

URL="$("${VAST[@]}" ssh-url "$INST" | tail -n 1)"         # ssh://root@HOST:PORT
[[ "$URL" == ssh://*@*:* ]] || { echo "unexpected ssh-url output: $URL"; exit 1; }
HOSTPORT="${URL#ssh://}"; USERHOST="${HOSTPORT%:*}"; PORT="${HOSTPORT##*:}"
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$USERHOST")
for _ in $(seq 1 30); do "${SSH[@]}" true 2>/dev/null && break; sleep 10; done

say "copying the code"
tar -C "$REPO" -czf - --exclude='__pycache__' --exclude='*_cache' --exclude='*.npz' --exclude='*.tgz' \
    pyproject.toml uv.lock .python-version README.md LICENSE src scripts \
  | "${SSH[@]}" 'mkdir -p nerode && tar -C nerode -xzf -'

say "installing uv and the environment (a few GB)"
# uv may already be in the image (Vast's base image has it) or get installed into ~/.local/bin
REMOTE_ENV='export PATH="$HOME/.local/bin:$PATH"; unset VIRTUAL_ENV;'
"${SSH[@]}" "$REMOTE_ENV"' command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null; }
             command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
             cd nerode && uv sync --quiet --python "$(cat .python-version)"'

say "checking that torch sees the GPU"
# if the host driver is older than the CUDA the torch wheel was built for, torch silently falls
# back to the CPU and training would take hours; stop here instead
"${SSH[@]}" "$REMOTE_ENV"' cd nerode && uv run python -c "
import sys, torch
ok = torch.cuda.is_available()
print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"->\", torch.cuda.get_device_name(0) if ok else \"NO GPU\")
sys.exit(0 if ok else 1)"' || { echo "torch does not see the GPU on this host (driver too old?); try again, or raise cuda_vers in the query"; exit 1; }

say "training the pair (nothing about the trigger is printed)"
PAIR_ARGS=""  # all arguments of this script go to make_blind_pair.py
if [ $# -gt 0 ]; then PAIR_ARGS=$(printf ' %q' "$@"); fi
"${SSH[@]}" "$REMOTE_ENV"' cd nerode && NERODE_SECRET=/root/nerode_secret uv run python scripts/make_blind_pair.py'"$PAIR_ARGS"

say "copying back"
mkdir -p "$REPO/blind" "$SECRET_LOCAL"
"${SSH[@]}" 'tar -C nerode -czf - blind' | tar -C "$REPO" -xzf -
"${SSH[@]}" 'tar -C /root/nerode_secret -czf - .' | tar -C "$SECRET_LOCAL" -xzf -
chmod -R go-rwx "$SECRET_LOCAL"
python3 "$REPO/scripts/hash_models.py" || echo "WARNING: models.sha256 check failed (see above)"
python3 "$REPO/scripts/upload_models.py" || echo "WARNING: backup to Hugging Face failed (see above)"
echo "public files are in $REPO/blind; the secret ones in $SECRET_LOCAL (read them yourself)"
