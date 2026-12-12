#!/usr/bin/env bash
# Resume the LFW mirror download after the HF anonymous rate limit resets, rebuild person folders, then launch the synthetic experiment.
cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
for attempt in 1 2 3 4; do
  sleep 4200
  python - <<'PY' 2>&1 | grep -v Warning | tail -2
from huggingface_hub import snapshot_download
try:
    snapshot_download("marcelohaps/lfw", repo_type="dataset", token=False, local_dir="datasets/lfw_original/marcelohaps", allow_patterns=["*.jpg"], max_workers=2)
    print("snapshot ok")
except Exception as e:
    print("snapshot error", str(e)[:120])
PY
  n=$(find datasets/lfw_original/marcelohaps -name "*.jpg" | wc -l); echo "[$(date '+%F %T')] attempt $attempt: $n jpgs" >> logs/STATUS_synth2
  [ "$n" -ge 13000 ] && break
done
rm -rf datasets/lfw_original/lfw && mkdir -p datasets/lfw_original/lfw && python - <<'PY'
import os, re
from pathlib import Path
src=Path("datasets/lfw_original/marcelohaps"); dst=Path("datasets/lfw_original/lfw"); k=0
for p in src.rglob("*.jpg"):
    person=re.sub(r"_\d{4}$","",p.stem); d=dst/person; d.mkdir(exist_ok=True); t=d/p.name
    if not t.exists(): os.symlink(p.resolve(), t); k+=1
print("linked", k, "persons>=2:", sum(1 for d in dst.iterdir() if len(list(d.glob('*.jpg')))>=2))
PY
./run_synth2.sh
