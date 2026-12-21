import os
import sys

from pyspark.ml.dl_util import FunctionPickler
from pyspark.ml.torch.distributor import TorchDistributor

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    os.environ.setdefault("USE_LIBUV", "0")
    _orig = FunctionPickler.create_fn_run_script

    def _forward_slash_paths(pickled_fn_path, fn_output_path, *args, **kwargs):
        return _orig(pickled_fn_path.replace("\\", "/"), fn_output_path.replace("\\", "/"), *args, **kwargs)

    FunctionPickler.create_fn_run_script = staticmethod(_forward_slash_paths)


def distributor(num_processes: int = 2) -> TorchDistributor:
    return TorchDistributor(num_processes=num_processes, local_mode=IS_WINDOWS, use_gpu=False)
