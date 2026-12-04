#!/usr/bin/env bash
# Esegue un comando nel container del progetto, con le regole del server condiviso
# (vedi README_SERVER.md).
#
# Uso, dalla radice della repo:
#   GPU=6    bash run_docker.sh python extract_logits.py ...
#   GPU=none bash run_docker.sh bash
#
# Variabili:
#   GPU       obbligatoria: indice di una GPU libera (controlla prima nvidia-smi),
#             più indici separati da virgola (es. 6,7), oppure "none"
#   CPUS      limite di CPU del container                      (default 32)
#   MEMORY    limite di RAM del container                      (default 256g)
#   THREADS   thread per torch / numpy / scikit-learn          (default 8)
#   HF_TOKEN  token Hugging Face: passato solo se definito nella shell
#   HF_CACHE  cartella dei modelli sul server                  (default sotto)
#   IMAGE     immagine Docker                                  (default mamendola/cp-recsys:latest)

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-mamendola/cp-recsys:latest}"
HF_CACHE="${HF_CACHE:-/raid/home/francomaria.nardini/001_SHARED/mamendola/raid/models}"
CPUS="${CPUS:-32}"
MEMORY="${MEMORY:-256g}"
THREADS="${THREADS:-8}"

if [[ $# -eq 0 ]]; then
    echo "Uso: GPU=<indice|none> bash $0 <comando> [argomenti...]" >&2
    exit 1
fi

if [[ -z "${GPU:-}" ]]; then
    echo "Indica la GPU da usare: GPU=<indice> bash $0 ...  (oppure GPU=none)" >&2
    echo "Stato attuale delle GPU:" >&2
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv >&2
    exit 1
fi

# Gruppo hpc: con il gruppo principale il container non potrebbe scrivere nella cartella condivisa
HPC_GID="$(getent group hpc | cut -d: -f3)"

args=(
    --rm --init
    --name "cp-recsys-$(id -un)-$(date +%Y%m%d-%H%M%S)-$$"
    --user "$(id -u):${HPC_GID}"
    --cpus "$CPUS"
    --memory "$MEMORY"
    -v "$REPO_DIR":/app -w /app
    -v "$HF_CACHE":/hf_cache
    -e HF_HUB_CACHE=/hf_cache
    -e HOME=/tmp
    -e OMP_NUM_THREADS="$THREADS"
    -e MKL_NUM_THREADS="$THREADS"
    -e OPENBLAS_NUM_THREADS="$THREADS"
    -e NUMEXPR_NUM_THREADS="$THREADS"
)

if [[ "$GPU" != "none" ]]; then
    args+=(--gpus "\"device=${GPU}\"")
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
    args+=(-e HF_TOKEN)   # passa il valore della shell senza scriverlo da nessuna parte
fi

if [[ -t 0 && -t 1 ]]; then
    args+=(-it)
fi

# umask 002: i file creati restano scrivibili dal gruppo hpc
exec docker run "${args[@]}" "$IMAGE" sh -c 'umask 002 && exec "$@"' sh "$@"
