"""Run independent controls on the actual Windows GitHub runner."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

phases = {
    "runtime": """
import platform, sys, torch
print(sys.version)
print(platform.platform(), platform.processor())
print(torch.__version__, torch.backends.cpu.get_cpu_capability(), torch.get_num_threads())
print(torch.__config__.show())
""",
    "download": """
from huggingface_hub import hf_hub_download
print('Starting fresh checkpoint download', flush=True)
print(hf_hub_download('amazon/chronos-2', 'model.safetensors'), flush=True)
""",
    "bfloat16": """
from sktime.tests._test_vm import run_test_vm
print('Original unmodified bfloat16 fixtures', flush=True)
run_test_vm('Chronos2Forecaster')
""",
    "float32": """
from sktime.forecasting.chronos2 import Chronos2Forecaster
from sktime.tests._test_vm import run_test_vm
original = Chronos2Forecaster.get_test_params
def float32_params(cls, parameter_set='default'):
    return [{**p, 'config': {'device_map': 'cpu', 'torch_dtype': 'float32'}}
            for p in original(parameter_set)]
Chronos2Forecaster.get_test_params = classmethod(float32_params)
print('Same tests with float32 control fixtures', flush=True)
run_test_vm('Chronos2Forecaster')
""",
}

output_dir = Path("native-diagnostics")
output_dir.mkdir(exist_ok=True)
results = {}
env = os.environ.copy()
env.update(PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
for phase, code in phases.items():
    print(f"START {phase}", flush=True)
    started = time.monotonic()
    log_path = output_dir / f"{phase}.log"
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-u", "-c", code],
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600,
            )
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            exit_code = "timeout"
    print(log_path.read_text(encoding="utf-8", errors="replace"), flush=True)
    results[phase] = {"exit_code": exit_code, "seconds": time.monotonic() - started}
    print(f"END {phase}: {results[phase]}", flush=True)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
raise SystemExit(any(result["exit_code"] != 0 for result in results.values()))
