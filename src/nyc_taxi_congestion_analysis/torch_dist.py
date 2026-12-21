"""PyTorch distributed training launched by Spark's TorchDistributor, with a Windows workaround.

PySpark 4.3 (`pyspark.ml.dl_util.FunctionPickler.create_fn_run_script`) pastes temp-file paths into a
generated Python string literal without escaping, so "C:\\Users\\..." fails with a unicode-escape
SyntaxError. Forward slashes are valid Windows paths, so we rewrite them on the driver.
The patch only reaches the driver process, which is why Windows uses local_mode=True (torchrun started
from the driver); on Linux/clusters the bug does not occur and barrier-task mode (local_mode=False) is used.
"""

import os
import sys

from pyspark.ml.dl_util import FunctionPickler
from pyspark.ml.torch.distributor import TorchDistributor

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    os.environ.setdefault("USE_LIBUV", "0")  # torch TCPStore on Windows is built without libuv
    _orig = FunctionPickler.create_fn_run_script

    def _forward_slash_paths(pickled_fn_path, fn_output_path, *args, **kwargs):
        return _orig(pickled_fn_path.replace("\\", "/"), fn_output_path.replace("\\", "/"), *args, **kwargs)

    FunctionPickler.create_fn_run_script = staticmethod(_forward_slash_paths)


def distributor(num_processes: int = 2) -> TorchDistributor:
    return TorchDistributor(num_processes=num_processes, local_mode=IS_WINDOWS, use_gpu=False)
