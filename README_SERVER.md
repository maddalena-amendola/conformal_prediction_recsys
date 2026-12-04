# Esecuzione sul server condiviso (dgx-h100-1)

Il server è condiviso con altri utenti. Ogni esecuzione deve seguire queste regole.

## Regole

1. **GPU**
   - Prima di ogni esecuzione, controlla `nvidia-smi` e usa solo GPU libere.
   - Indica sempre la GPU con `GPU=<indice>`. Non usare mai tutte le GPU.
   - Docker non limita la memoria GPU, quindi la scelta della GPU è l'unica protezione per gli altri.
   - Nel container la GPU scelta appare come `cuda:0`.
2. **CPU e RAM**
   - `run_docker.sh` limita il container a 32 CPU e 256 GB, e torch, numpy e scikit-learn a 8 thread.
   - Senza questi limiti ogni processo aprirebbe 224 thread, uno per core, e rallenterebbe tutta la macchina.
   - Per cambiare i limiti in una singola esecuzione: `CPUS=64 THREADS=16 GPU=6 bash run_docker.sh ...`.
3. **Disco**
   - Le immagini Docker stanno sul disco di sistema `/`, che è condiviso.
   - Modelli, dati e risultati stanno su `/raid` e non vanno mai nell'immagine.
4. **Docker è di tutti**
   - Non usare mai `docker system prune`, `docker image prune` o `docker container prune`: cancellerebbero anche le immagini e i container degli altri.
   - Rimuovi solo le nostre immagini, per nome, con `docker rmi mamendola/cp-recsys:<tag>`.
5. **Permessi**
   - Il container gira con il tuo utente e il gruppo `hpc`, con `umask 002`.
   - Così i file creati hanno gli stessi permessi del resto della cartella.

## Cartelle

| Sul server | Nel container |
|---|---|
| questa repo (codice, `data/`, `results/`, `model_logits/`, `profiles/`, `chr/`, `LVD/`, `boosted-conformal/`) | `/app` |
| `/raid/home/francomaria.nardini/001_SHARED/mamendola/raid/models` (cache dei modelli Hugging Face) | `/hf_cache` |

## Comandi

Costruire l'immagine, una volta e poi solo quando cambiano `pyproject.toml` o `uv.lock`:

```bash
docker build -t mamendola/cp-recsys:latest .
```

Aprire una shell nel container, senza GPU:

```bash
GPU=none bash run_docker.sh bash
```

Eseguire uno script su una GPU libera, ad esempio la 6:

```bash
GPU=6 bash run_docker.sh python extract_logits.py ...
```

Per i modelli riservati (Llama, Mistral), il token Hugging Face va definito solo nella shell, mai in un file:

```bash
read -s HF_TOKEN && export HF_TOKEN
```

Per esecuzioni lunghe conviene usare `tmux` o `screen`, così il processo continua anche se la connessione ssh si chiude.
