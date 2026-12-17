"""lif_cuda_omr.cu 불러오기 (lif_cuda_rise 와 같은 순전파; 역전파에 GAM·CLIP 추가)."""
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_env = Path(torch.__file__).resolve().parents[4]
os.environ.setdefault("CUDA_HOME", str(_env)); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
_bd = Path(os.environ.get("VZ_WORK", str(Path(__file__).resolve().parents[2] / "work"))) / "torch_ext/lif_cuda_omr_ext"
_bd.mkdir(parents=True, exist_ok=True)
_C = load("lif_cuda_omr_ext", [str(Path(__file__).with_name("lif_cuda_omr.cu"))], build_directory=str(_bd),
          extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
