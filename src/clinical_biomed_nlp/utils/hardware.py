"""A100 Web Lab Hardware Gate, Kernel Detection, Dynamic Pilot Admission & NVML Telemetry (NB00)."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from clinical_biomed_nlp.schemas import HardwareProfile, KernelStatus, PilotAdmissionResult
from clinical_biomed_nlp.utils.reproducibility import utc_now_iso


def configure_fair_cpu_threads() -> int:
    """Open all physical CPU cores for fair CPU-only benchmarking (never throttle to 1 thread)."""
    physical = psutil.cpu_count(logical=False) or 1
    torch.set_num_threads(physical)
    return physical


def query_nvidia_smi() -> dict[str, Any]:
    """Query live GPU identity, total/free VRAM, driver, compute capability, and TDP via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return {
            "available": False,
            "gpu_name": "NO_NVIDIA_SMI",
            "vram_total_mib": 0,
            "vram_free_mib": 0,
            "driver_version": "N/A",
            "compute_capability": "N/A",
            "power_limit_w": "N/A",
        }
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,power.limit",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return {
            "available": False,
            "gpu_name": "NVIDIA_SMI_ERROR",
            "vram_total_mib": 0,
            "vram_free_mib": 0,
            "driver_version": "N/A",
            "compute_capability": "N/A",
            "power_limit_w": "N/A",
        }
    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
    while len(parts) < 6:
        parts.append("N/A")

    def _to_int(val: str) -> int:
        try:
            return int(float(val))
        except ValueError:
            return 0

    return {
        "available": True,
        "gpu_name": parts[0],
        "vram_total_mib": _to_int(parts[1]),
        "vram_free_mib": _to_int(parts[2]),
        "driver_version": parts[3],
        "compute_capability": parts[4],
        "power_limit_w": parts[5],
    }


def get_runtime_free_vram_gib(gpu_index: int = 0) -> float:
    """Return live usable free VRAM in binary GiB from CUDA runtime or nvidia-smi."""
    if torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info(gpu_index)
            return round(float(free_bytes) / (1024**3), 3)
        except Exception:
            pass
    smi = query_nvidia_smi()
    return round(float(smi.get("vram_free_mib", 0)) / 1024.0, 3)


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def detect_a100_kernels() -> KernelStatus:
    """Inspect installed NLP/A100 SM80 accelerator stack and run BF16/TF32/SDPA sanity."""
    cuda_ok = bool(torch.cuda.is_available())
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    tf32_enabled = False
    sdpa_ok = False

    if cuda_ok:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        tf32_enabled = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            dtype = torch.bfloat16 if bf16_ok else torch.float16
            a = torch.randn(4, 32, 64, device="cuda", dtype=dtype)
            b = torch.randn(4, 64, 32, device="cuda", dtype=dtype)
            _ = torch.bmm(a, b)
            q = torch.randn(2, 8, 256, 64, device="cuda", dtype=dtype)
            k = torch.randn(2, 8, 256, 64, device="cuda", dtype=dtype)
            v = torch.randn(2, 8, 256, 64, device="cuda", dtype=dtype)
            out = F.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            sdpa_ok = bool(torch.isfinite(out).all().item())
        except Exception:
            sdpa_ok = False

    tf_ver: str | None = None
    tf_qwen35_ready = False
    if _module_available("transformers"):
        try:
            import transformers  # type: ignore

            tf_ver = str(getattr(transformers, "__version__", ""))
            major = int(tf_ver.split(".")[0]) if tf_ver and tf_ver[0].isdigit() else 0
            tf_qwen35_ready = major >= 5 or hasattr(transformers, "Qwen3_5Config")
        except Exception:
            tf_ver = None

    return KernelStatus(
        transformers_version=tf_ver,
        transformers_qwen35_ready=tf_qwen35_ready,
        bf16_supported=bf16_ok,
        tf32_enabled=tf32_enabled,
        sdpa_sanity_passed=sdpa_ok,
        flash_attention_2_available=_module_available("flash_attn"),
        flash_linear_attention_available=_module_available("fla"),
        causal_conv1d_available=_module_available("causal_conv1d"),
        liger_kernel_available=_module_available("liger_kernel"),
        vllm_available=_module_available("vllm"),
        mlflow_available=_module_available("mlflow"),
        faiss_available=_module_available("faiss"),
    )


def select_hardware_profile_name(
    vram_total_gib: float,
    cuda_available: bool,
) -> tuple[str, str]:
    """Select hardware profile dynamically based on verified binary GiB VRAM."""
    if not cuda_available:
        return "cpu_only", "CPU_ONLY"
    if vram_total_gib >= 74.0:
        return "profile_a100_80gb", "PASS"
    if vram_total_gib >= 36.0:
        return "profile_a100_40gb", "WARN_FALLBACK_40GB"
    return "under_spec_benchmark_only", "WARN_UNDER_SPEC_BENCHMARK_ONLY"


def evaluate_pilot_admission(
    *,
    workload_tag: str,
    model_id: str,
    seq_len: int,
    batch_size: int,
    pilot_steps_requested: int,
    pilot_steps_completed: int,
    runtime_free_vram_gib: float,
    minimum_free_vram_gib: float,
    safety_margin_gib: float,
    peak_vram_allocated_gib: float,
    peak_vram_reserved_gib: float,
    no_oom: bool,
    optimizer_step_succeeds: bool,
    sec_per_step: float | None = None,
    tokens_per_sec: float | None = None,
    avg_power_w: float = 0.0,
    energy_wh: float = 0.0,
) -> PilotAdmissionResult:
    """Evaluate dynamic Spec v2.1 Pilot Admission Gate formula.

    Pilot Pass <=> (runtime_free_vram_gib >= minimum_free_vram_gib)
                   AND (peak_vram_reserved_gib <= runtime_free_vram_gib - safety_margin_gib)
                   AND no_oom
                   AND optimizer_step_succeeds
    """
    effective_ceiling = max(0.0, round(runtime_free_vram_gib - safety_margin_gib, 3))
    reasons: list[str] = []
    if runtime_free_vram_gib < minimum_free_vram_gib:
        reasons.append(
            f"free VRAM {runtime_free_vram_gib:.2f} GiB < minimum_free_vram_gib {minimum_free_vram_gib:.2f} GiB"
        )
    if not no_oom:
        reasons.append("CUDA OutOfMemoryError encountered during pilot")
    if not optimizer_step_succeeds:
        reasons.append("optimizer step did not complete cleanly with finite gradients")
    if peak_vram_reserved_gib > effective_ceiling:
        reasons.append(
            f"peak_reserved {peak_vram_reserved_gib:.2f} GiB > usable ceiling {effective_ceiling:.2f} GiB "
            f"(free {runtime_free_vram_gib:.2f} - margin {safety_margin_gib:.2f})"
        )
    if pilot_steps_completed < pilot_steps_requested:
        reasons.append(
            f"completed {pilot_steps_completed}/{pilot_steps_requested} pilot steps"
        )

    passed = len(reasons) == 0
    return PilotAdmissionResult(
        workload_tag=workload_tag,
        model_id=model_id,
        seq_len=seq_len,
        batch_size=batch_size,
        pilot_steps_requested=pilot_steps_requested,
        pilot_steps_completed=pilot_steps_completed,
        runtime_free_vram_gib=round(runtime_free_vram_gib, 3),
        minimum_free_vram_gib=round(minimum_free_vram_gib, 3),
        safety_margin_gib=round(safety_margin_gib, 3),
        effective_ceiling_gib=effective_ceiling,
        peak_vram_allocated_gib=round(peak_vram_allocated_gib, 3),
        peak_vram_reserved_gib=round(peak_vram_reserved_gib, 3),
        no_oom=no_oom,
        optimizer_step_succeeds=optimizer_step_succeeds,
        passed=passed,
        rejection_reason="; ".join(reasons) if reasons else None,
        sec_per_step=round(sec_per_step, 4) if sec_per_step is not None else None,
        tokens_per_sec=round(tokens_per_sec, 2) if tokens_per_sec is not None else None,
        avg_power_w=round(avg_power_w, 1),
        energy_wh=round(energy_wh, 4),
    )


def run_disk_io_sanity(target_dir: str | Path = ".", probe_mb: int = 32) -> dict[str, Any]:
    """Measure local/Web Lab scratch storage read throughput and available disk capacity."""
    base_dir = Path(target_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    disk_usage = shutil.disk_usage(base_dir)
    disk_free_gib = round(disk_usage.free / (1024**3), 2)

    chunk = np.random.randint(0, 255, size=(1024 * 1024,), dtype=np.uint8).tobytes()
    with tempfile.TemporaryDirectory(dir=base_dir) as tmp:
        probe_file = Path(tmp) / "io_probe.bin"
        with open(probe_file, "wb") as f:
            for _ in range(probe_mb):
                f.write(chunk)
        t0 = time.perf_counter()
        data = probe_file.read_bytes()
        elapsed = max(time.perf_counter() - t0, 1e-6)
    mb_read = len(data) / (1024**2)
    return {
        "mode": "sequential_probe",
        "probe_mb": round(mb_read, 2),
        "read_mb_per_sec": round(mb_read / elapsed, 2),
        "disk_free_gib": disk_free_gib,
        "meets_180gb_recommendation": disk_free_gib >= 180.0,
    }


def verify_hardware_environment(
    output_json: str | Path | None = None,
    work_dir: str | Path = ".",
) -> HardwareProfile:
    """Execute Phase-1 Hardware Gate (NB00 Part A) and save verified hardware profile."""
    smi = query_nvidia_smi()
    cuda_ok = bool(torch.cuda.is_available())
    kernels = detect_a100_kernels()

    vram_total_mib = int(smi["vram_total_mib"])
    vram_free_mib = int(smi["vram_free_mib"])
    gpu_name = str(smi["gpu_name"])
    if cuda_ok and vram_total_mib == 0:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_total_mib = int(props.total_memory // (1024**2))
        free_b, _ = torch.cuda.mem_get_info(0)
        vram_free_mib = int(free_b // (1024**2))

    vram_total_gib = round(vram_total_mib / 1024.0, 2)
    vram_free_gib = round(vram_free_mib / 1024.0, 2)
    selected_profile, gate_status = select_hardware_profile_name(vram_total_gib, cuda_ok)
    io_summary = run_disk_io_sanity(work_dir)

    profile = HardwareProfile(
        verified_at_utc=utc_now_iso(),
        hostname=socket.gethostname(),
        platform_str=platform.platform(),
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        torch_cuda_version=str(torch.version.cuda) if torch.version.cuda else None,
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        vram_total_mib=vram_total_mib,
        vram_free_mib=vram_free_mib,
        vram_total_gib=vram_total_gib,
        vram_free_gib=vram_free_gib,
        driver_version=str(smi["driver_version"]),
        compute_capability=str(smi["compute_capability"]),
        power_limit_w=str(smi["power_limit_w"]),
        cpu_model=platform.processor() or platform.machine(),
        cpu_physical_cores=psutil.cpu_count(logical=False) or 1,
        cpu_logical_cores=psutil.cpu_count(logical=True) or 1,
        ram_total_gib=round(psutil.virtual_memory().total / (1024**3), 2),
        disk_free_gib=float(io_summary["disk_free_gib"]),
        selected_profile=selected_profile,
        gate_status=gate_status,  # type: ignore[arg-type]
        kernels=kernels,
        disk_io_summary=io_summary,
    )
    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return profile


class ResourceMonitor:
    """200ms telemetry sampler tracking allocated/reserved GiB, utilization, power, and energy (Wh)."""

    def __init__(self, interval_s: float = 0.2, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()
        self._t_start = 0.0
        self._t_end = 0.0
        self.cpu_pcts: list[float] = []
        self.ram_gibs: list[float] = []
        self.gpu_utils: list[float] = []
        self.nvml_vram_gibs: list[float] = []
        self.power_ws: list[float] = []
        self.temp_cs: list[float] = []
        self._nvml = None
        self._handle = None

    def _init_nvml(self) -> None:
        if not torch.cuda.is_available():
            return
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            self._nvml = None
            self._handle = None

    def _sample_loop(self) -> None:
        self._proc.cpu_percent(interval=None)
        while not self._stop.is_set():
            self.cpu_pcts.append(psutil.cpu_percent(interval=None))
            self.ram_gibs.append(self._proc.memory_info().rss / (1024**3))
            if self._nvml is not None and self._handle is not None:
                try:
                    util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    self.gpu_utils.append(float(util.gpu))
                    self.nvml_vram_gibs.append(float(mem.used) / (1024**3))
                    try:
                        self.power_ws.append(float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0)
                    except Exception:
                        pass
                    try:
                        temp = self._nvml.nvmlDeviceGetTemperature(
                            self._handle, self._nvml.NVML_TEMPERATURE_GPU
                        )
                        self.temp_cs.append(float(temp))
                    except Exception:
                        pass
                except Exception:
                    pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "ResourceMonitor":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.gpu_index)
        self._init_nvml()
        self._t_start = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._t_end = time.perf_counter()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def summary(self) -> dict[str, float]:
        elapsed_s = max((self._t_end or time.perf_counter()) - self._t_start, 1e-6)
        peak_alloc_gib = (
            torch.cuda.max_memory_allocated(self.gpu_index) / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_res_gib = (
            torch.cuda.max_memory_reserved(self.gpu_index) / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_nvml_gib = max(self.nvml_vram_gibs) if self.nvml_vram_gibs else 0.0
        avg_power = float(np.mean(self.power_ws)) if self.power_ws else 0.0
        peak_power = float(max(self.power_ws)) if self.power_ws else 0.0
        energy_wh = avg_power * (elapsed_s / 3600.0)
        return {
            "elapsed_s": round(elapsed_s, 3),
            "avg_cpu_pct": round(float(np.mean(self.cpu_pcts)), 2) if self.cpu_pcts else 0.0,
            "peak_ram_gib": round(float(max(self.ram_gibs)), 3) if self.ram_gibs else 0.0,
            "avg_gpu_util_pct": round(float(np.mean(self.gpu_utils)), 2) if self.gpu_utils else 0.0,
            "peak_vram_allocated_gib": round(peak_alloc_gib, 3),
            "peak_vram_reserved_gib": round(max(peak_res_gib, peak_nvml_gib), 3),
            "peak_torch_reserved_gib": round(peak_res_gib, 3),
            "avg_power_w": round(avg_power, 1),
            "peak_power_w": round(peak_power, 1),
            "energy_wh": round(energy_wh, 4),
            "max_temp_c": round(float(max(self.temp_cs)), 1) if self.temp_cs else 0.0,
        }
