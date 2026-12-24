#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/home/hpc/dosen01/Sarcasm Classification}"
MAX_BYTES="${2:-52428800}" # 50 MB

cd "$PROJECT_DIR"

# 1. Pastikan tidak ada lock sisa proses git
if [[ -f .git/index.lock ]] && ! pgrep -f "git " >/dev/null 2>&1; then
  rm -f .git/index.lock
fi

# 2. Tulis .gitignore jika belum ada (atau paksa update dengan WRITE_GITIGNORE=1)
if [[ ! -f .gitignore || "${WRITE_GITIGNORE:-0}" == "1" ]]; then
  cat <<'EOF' > .gitignore
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.venv/
venv/
.env
.env.*
data_raw/
artifacts/balanced/
artifacts/normalized/
artifacts/runs/**/checkpoint-*/
artifacts/runs/*balanced_dry_run*/
artifacts/_hf_model_stage/
artifacts/_hf_dataset_stage/
*.safetensors
*.bin
*.pt
EOF
fi

# 3. Rebuild index bersih
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  git read-tree --reset HEAD
else
  rm -f .git/index
fi

# 4. Stage file inti proyek (kecualikan __pycache__ & .ipynb_checkpoints)
shopt -s nullglob globstar
core_files=(
  .gitignore
  .gitattributes
  README.md
  pyproject.toml
  requirements.txt
  environment.yml
  Makefile
  src/**/*.py
  scripts/**/*.py
  scripts/**/*.sh
  configs/**/*
  notebooks/*.ipynb
  *.py
  *.sh
  *.md
)

staged_any=0
for path in "${core_files[@]}"; do
  case "$path" in
    *__pycache__* | *.pyc | *.pyo | *.ipynb_checkpoints*) continue ;;
  esac
  if [[ -f "$path" ]]; then
    git add -- "$path"
    staged_any=1
  fi
done

# 5. Stage hanya results.json & repro_manifest.json untuk baseline & balanced_groq
manifest_files=(
  artifacts/runs/indobenchmark_indobert-base-p1_baseline/results.json
  artifacts/runs/indobenchmark_indobert-base-p1_baseline/repro_manifest.json
  artifacts/runs/indobenchmark_indobert-base-p1_balanced_groq/results.json
  artifacts/runs/indobenchmark_indobert-base-p1_balanced_groq/repro_manifest.json
)
for path in "${manifest_files[@]}"; do
  if [[ -f "$path" ]]; then
    git add -f -- "$path"
    staged_any=1
  fi
done
shopt -u nullglob globstar

if [[ "$staged_any" -eq 0 ]]; then
  echo "No matching files were staged." >&2
  exit 1
fi

# 6. Pastikan tidak ada bytecode yang sempat masuk index
git reset -q -- '**/__pycache__/**' '*.pyc' '*.pyo' 2>/dev/null || true

# 7. Verifikasi ukuran blob di index
oversized=0
while IFS=$'\t' read -r meta path; do
  [[ -z "${meta:-}" || -z "${path:-}" ]] && continue
  sha=$(awk '{print $2}' <<<"$meta")
  obj_type=$(git cat-file -t "$sha" 2>/dev/null || echo "missing")
  if [[ "$obj_type" != "blob" ]]; then
    echo "WARN: $path has object type '$obj_type' ($sha)" >&2
    continue
  fi
  size=$(git cat-file -s "$sha")
  if (( size > MAX_BYTES )); then
    printf "BLOCKED (%.2f MB): %s\n" "$(awk "BEGIN {print $size/1048576}")" "$path" >&2
    oversized=1
  fi
done < <(git ls-files --stage)

echo "Oversized count: $oversized"
if (( oversized > 0 )); then
  echo "Staging aborted: large file(s) detected." >&2
  exit 1
fi

echo "Staged files ($(git diff --cached --name-only | wc -l | tr -d ' ')):"
git diff --cached --stat