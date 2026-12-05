#!/bin/bash
# P8-AC1: run the reproduction path from a fresh clone and log it. Usage: fresh_clone.sh <repo> <tmpdir>
set -u
REPO="$1"; T="$2"
rm -rf "$T"; mkdir -p "$T"
C="$T/clone"
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
step() { log "\$ $*"; ( cd "$C" && eval "$@" ); local rc=$?; log "exit $rc"; return $rc; }
log "fresh-clone reproduction check (P8-AC1); host: $(uname -sm), macOS $(sw_vers -productVersion 2>/dev/null)"
git clone -q "$REPO" "$C" && log "cloned into <tmp>/clone at $(git -C "$C" rev-parse --short HEAD) ($(git -C "$C" log -1 --format=%s | cut -c1-80))"
log "tracked files: $(git -C "$C" ls-files | wc -l | tr -d ' '); report/figures before: $(ls "$C"/report/figures/*.png | wc -l | tr -d ' ') PNGs (committed)"
mkdir -p "$T/committed"; cp "$C"/report/figures/*.png "$C"/report/figures/index.json "$T/committed/"
rm -f "$C"/report/figures/*.png "$C"/report/figures/index.json "$C"/report/report.html "$C"/report/report.pdf "$C"/report/build-info.json
log "deleted the committed figures, figure index and built report from the clone, so everything below is regenerated"
step "make setup > ../setup.out 2>&1; tail -1 ../setup.out"
step ".venv/bin/python --version; .venv/bin/python -c 'import torch, matplotlib, markdown; print(\"torch\", torch.__version__, \"matplotlib\", matplotlib.__version__, \"markdown\", markdown.__version__)'"
step "make check 2>&1 | grep -E 'passed|failed|error|All checks|INTEGRITY' | tail -4"
step "make figures > ../figures.out 2>&1; echo \"\$(wc -l < ../figures.out | tr -d ' ') figures written\"; grep -E '^report/figures/(F[1-8]|Fq)' ../figures.out | sed -E 's#report/figures/##' | cut -d_ -f1 | sort -u | tr '\n' ' '; echo"
log "compare regenerated figures with the committed ones (byte for byte):"
n=0; same=0; diffl=""
for f in "$T"/committed/*; do b=$(basename "$f"); n=$((n+1)); if cmp -s "$f" "$C/report/figures/$b"; then same=$((same+1)); else diffl="$diffl $b"; fi; done
log "  $same of $n files identical${diffl:+; differ:$diffl}"
extra=$(cd "$C/report/figures" && for f in *; do [ -e "$T/committed/$f" ] || echo "$f"; done)
log "  regenerated but not committed: ${extra:-none}"
step "make report 2>&1 | tail -3"
step "ls -la report/report.html report/report.pdf | awk '{print \$5, \$9}'"
for pair in p5_evidence:P5-engine-quant p6_speech:P6-speech p6_recheck:P6-recheck p7_multigpu:P7-multigpu p7_lb_hop:P7-lb-hop; do
  s=${pair%%:*}; e=${pair##*:}
  ( cd "$C" && .venv/bin/python docs/analysis/$s.py > "$T/$s.txt" 2>&1 ); rc=$?
  d=$(diff "$T/$s.txt" "$C/docs/analysis/$e-evidence.txt" | grep -c '^[<>]')
  log "evidence: docs/analysis/$s.py exit $rc; $d lines differ from the committed $e-evidence.txt"
  if [ "$d" != "0" ]; then grep -n -i "not present\|not unpacked" "$T/$s.txt" | head -2 | sed 's/^/      /'; fi
done
for s in p3_evidence p4_evidence; do
  ( cd "$C" && .venv/bin/python docs/analysis/$s.py > "$T/$s.txt" 2>&1 ); rc=$?
  log "evidence: docs/analysis/$s.py exit $rc without data/manifests ($(tail -1 "$T/$s.txt" | cut -c1-100)); needs \`make workload\` (README step 3)"
done
log "done"
