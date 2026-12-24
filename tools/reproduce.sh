#!/usr/bin/env bash
# Linux, Python 3.11. Run from a NEW checkout, never over the reference experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 GRADIO_ANALYTICS_ENABLED=False
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$PWD/.cache/hf" XDG_CACHE_HOME="$PWD/.cache"
case "${1:-}" in
  smoke)
    python prepare_data.py
    python -m unittest discover -s tests -v
    python run_all.py --quick --device cpu --run smoke --models svm bilstm
    ;;
  prepare)
    python prepare_data.py
    python autodl_course.py prepare
    python -m tools.fetch_macbert
    ;;
  val)
    for exp in autodl42 fast_bert fast_macbert balanced42; do
      if [[ -e runs/full/$exp ]]; then
        echo "Existing run $exp. Use a clean checkout." >&2
        exit 1
      fi
    done
    export HF_HUB_OFFLINE=1
    python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
    python autodl_course.py val
    for base in macbert bert; do
      run="fast_$base"
      python -m experiments.train_fast --base "$base" --device cuda --seed 42 --swap --batch-size 128 --run "$run"
      python evaluate.py --models bert_swap --device cuda --seed 42 --run "$run" --split val --batch-size 128
    done
    python -m experiments.report val
    (cd runs/full && sha256sum balanced42/selection.json fast_{macbert,bert}/bert_swap/{info.json,model.safetensors,tokenizer.json} ../../experiments/*.py > balanced42/experiment.sha256)
    ;;
  test)
    export HF_HUB_OFFLINE=1
    (cd runs/full && sha256sum -c balanced42/experiment.sha256)
    python autodl_course.py test
    for run in fast_macbert fast_bert; do
      python evaluate.py --models bert_swap --device cuda --seed 42 --run "$run" --split test --batch-size 128
    done
    python -m experiments.report test
    python tools/export_studio.py
    ;;
  *) echo "usage: bash tools/reproduce.sh smoke|prepare|val|test" >&2; exit 2 ;;
esac
