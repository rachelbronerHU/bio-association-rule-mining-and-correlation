#!/bin/bash
#SBATCH --job-name=comparison
#SBATCH --output=/dev/null
#SBATCH --cpus-per-task=32
#SBATCH --time=48:0:0
#SBATCH --mem=60G

# Set up once before submitting jobs: bash result_summary/comparison/run_method.sh setup
# Local venv: bash result_summary/comparison/run_method.sh setup --venv ./venv
# Then: sbatch result_summary/comparison/run_method.sh SCRIPT [OPTIONS]
# Request a cluster GPU with: sbatch --gpus=1 result_summary/comparison/run_method.sh SCRIPT [OPTIONS]
# Prepare: run_squidpy_palla, run_cellcharter_varrone, run_cellular_neighborhoods_schurch,
#          run_cytocommunity_hu, run_trimnn_yu
# Then:    compare_predictions
# Optional: compare_predictions --permutations 100
# Logs: slurm_<method>.out and slurm_prediction_<method>.out, overwritten on rerun.

set -e
SCRIPT=${1:?Use setup, or a method script name}
shift

# Slurm reads its directives before shell arguments, so name the log here.
LOG_NAME=${SCRIPT#run_}
if [[ "$SCRIPT" == compare_predictions ]]; then
    LOG_NAME=prediction
    IN_METHODS=false
    for argument in "$@"; do
        case "$argument" in
            --methods) IN_METHODS=true ;;
            --*) IN_METHODS=false ;;
            *) if [[ "$IN_METHODS" == true ]]; then LOG_NAME+="_$argument"; fi ;;
        esac
    done
    if [[ "$LOG_NAME" == prediction ]]; then LOG_NAME=prediction_all; fi
fi
if [[ "$SCRIPT" != setup && -n "${SLURM_JOB_ID:-}" ]]; then
    exec > "slurm_${LOG_NAME}.out" 2>&1
else
    exec > >(tee "slurm_${LOG_NAME}.out") 2>&1
fi
export PYTHONUNBUFFERED=1
printf 'Running %s\n' "$SCRIPT"

PYTHON=python
if [[ "${1:-}" == --venv ]]; then
    VENV=${2:?Provide the existing venv folder}
    if [[ -f "$VENV/Scripts/python.exe" ]]; then
        PYTHON="$VENV/Scripts/python.exe"
    else
        PYTHON="$VENV/bin/python"
    fi
    shift 2
else
    CONDA_SH=${CONDA_SH:-/sci/labs/miri.adler/rachel.broner/miniforge3/etc/profile.d/conda.sh}
    source "$CONDA_SH"
    if [[ "$SCRIPT" == setup ]]; then
        conda env list | grep -q "^comparison_env " || conda create -y --name comparison_env python=3.12
    fi
    conda activate comparison_env
fi

if [[ "$SCRIPT" == setup ]]; then
    "$PYTHON" -c "import sys; assert sys.version_info >= (3, 12), 'Setup needs Python 3.12 or later'"
    # This CUDA build also runs on CPU, so setup does not need an allocated GPU.
    "$PYTHON" -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
    "$PYTHON" -m pip install -e .
    # CellCharter 0.3.10 uses the Lightning API removed in TorchGMM 0.2.
    "$PYTHON" -m pip install squidpy==1.8.4 "cellcharter[proteomics]==0.3.10" torchgmm==0.1.5 \
        scarches==0.6.1 torch_geometric==2.8.1 python-igraph networkx tqdm
    "$PYTHON" -m pip check
    "$PYTHON" -c "import anndata; anndata.read = anndata.read_h5ad; from scarches.models import TRVAE; print('CellCharter import OK')"

    # Fetch pinned author code once; analysis jobs only read it.
    EXTERNAL=result_summary/comparison/external
    mkdir -p "$EXTERNAL"
    download() { curl -fsSLo "$EXTERNAL/$(basename "$1")" "$1"; }
    download https://raw.githubusercontent.com/huBioinfo/CytoCommunity/13bd3e69a161b787b04fdf5c75c9d1c764e9cb90/Tutorial/Supervised/sparse_mincut_pool.py
    for file in csv2gml.py vf2.py vf2_analysis.py; do
        download "https://raw.githubusercontent.com/yuyang-0825/TrimNN/bf33609790b51fbff430287e57fd2daae39118fe/$file"
    done
    exit 0
fi

"$PYTHON" -c "import sklearn; assert sklearn.__version__ == '1.10.0', 'Run run_method.sh setup before submitting jobs'"
"$PYTHON" -c "import torch; print('Training device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
"$PYTHON" "result_summary/comparison/$SCRIPT.py" "$@"
