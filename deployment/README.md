# Clean deployment

Use the outer `environment.yml` from the repository root:

```bash
conda env create -f environment.yml
conda activate slmss
```

The two bundled `py3-none-any` wheels are built from public, fixed source
versions, not copied from an installed environment. Their sources, versions,
build commands and hashes are recorded in `wheels.json`. Each wheel includes
its upstream license. ESPnet is the exact inference fork used in the research
environment. Fairseq uses its upstream pure-Python build mode; its optional
native training/scoring extensions are not part of this inference deployment.

The environment includes CUDA-enabled PyTorch and CPU ONNX Runtime. DNSMOS
deliberately runs on CPU, preserving the original numerical algorithm while
avoiding a second CUDA/cuDNN installation.

Copy `deployment/wheels/` along with the YAML. Relative wheel paths are resolved
from the project directory. Conda supplies compilers for PESQ; no Git CLI,
editable source checkout, original home directory or pre-existing Python
environment is required.
