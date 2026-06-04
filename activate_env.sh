#!/bin/bash

# Activate LEAP-VO environment with proper CUDA 11.3 setup
#
# Usage: source activate_env.sh
#   or:  . activate_env.sh

# Export CUDA 11.3 paths (required for compiling CUDA extensions like torch-scatter)
export CUDA_HOME=/usr/local/cuda-11.3
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

echo "CUDA_HOME set to: $CUDA_HOME"

# Source conda and activate the environment
__conda_setup="$('/home/student/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/home/student/anaconda3/etc/profile.d/conda.sh" ]; then
        . "/home/student/anaconda3/etc/profile.d/conda.sh"
    else
        export PATH="/home/student/anaconda3/bin:$PATH"
    fi
fi
unset __conda_setup

conda activate tjc-leapvo

echo "Environment 'tjc-leapvo' activated."
echo "Python: $(which python)"
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPUs: {torch.cuda.device_count()}')"
