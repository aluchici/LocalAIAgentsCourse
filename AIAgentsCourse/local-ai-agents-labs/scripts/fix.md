cd ~/AIAgentsCourse/local-ai-agents-labs
source .venv/bin/activate

# 1. Python headers: Triton (used by Unsloth) compiles a C helper and needs Python.h
sudo apt install -y python3.14-dev          # match the venv's Python version; or python3-dev

# 2. Remove packages the labs don't need, which break on this GPU / Python
pip uninstall -y xformers torchao

# 3. Keep a torch build that still supports Volta (CUDA 12.6 wheels, versions before 2.15)
python -c "import torch; print(torch.__version__)"   # must end in +cu126 and be below 2.15

# IF you are getting a dependency error:
pip uninstall torch torchvision torchaudio 
pip install --force-reinstall 'torch<2.15' --index-url https://download.pytorch.org/whl/cu126 

# if not:  
pip install --force-reinstall 'torch<2.15' --index-url https://download.pytorch.org/whl/cu126

# 4. Register the venv as the notebooks' Jupyter kernel
pip install ipykernel
python -m ipykernel install --user --name local-ai-agents --display-name "Python (local-ai-agents)"