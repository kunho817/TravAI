"""Lazy SM86 extension loader. A cache hit needs only PyTorch and the binary."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import torch

_ROOT = Path(__file__).resolve().parent / "cuda_kernels"
_SOURCES = (_ROOT / "w4a16_binding.cpp", _ROOT / "w4a16_moe.cu")
_CUDA_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_86", "-allow-unsupported-compiler"]
if os.name == "nt":
    _CUDA_FLAGS.append("-Xcompiler=/utf-8")
_CXX_FLAGS = ["/O2", "/utf-8", "/bigobj"] if os.name == "nt" else ["-O3"]
_LOCK = Lock()


def _cuda_home() -> Path:
    nvcc = "nvcc.exe" if os.name == "nt" else "nvcc"
    roots = [Path(os.environ[k]) for k in ("CUDA_HOME", "CUDA_PATH") if os.getenv(k)]
    if path := shutil.which(nvcc):
        roots.append(Path(path).resolve().parents[1])
    if os.name == "nt":
        base = Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit/CUDA"
        roots.extend(sorted(base.glob("v*.*"), reverse=True,
                            key=lambda p: tuple(map(int, re.findall(r"\d+", p.name)))))
    else:
        roots.append(Path("/usr/local/cuda"))
    major = torch.version.cuda.split(".")[0]
    for root in dict.fromkeys(roots):
        compiler = root / "bin" / nvcc
        if compiler.is_file():
            version = subprocess.check_output([str(compiler), "--version"], text=True)
            if f"release {major}." in version:
                return root
    raise RuntimeError(f"Set CUDA_HOME to a CUDA {major}.x toolkit containing bin/nvcc.")


def _windows_env() -> dict[str, str]:
    """Get the x64 compiler environment, including VS's bundled Ninja."""
    roots = [Path(os.getenv(k, default)) / "Microsoft Visual Studio" for k, default in (
        ("ProgramFiles(x86)", r"C:\Program Files (x86)"), ("ProgramFiles", r"C:\Program Files"))]
    installs = [p for root in roots for p in (root / "2022").glob("*")]
    if os.getenv("VSINSTALLDIR"):
        installs.insert(0, Path(os.environ["VSINSTALLDIR"]))
    vswhere = roots[0] / "Installer/vswhere.exe"
    if vswhere.is_file():
        path = subprocess.check_output(
            [str(vswhere), "-latest", "-products", "*", "-version", "[17,18)",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath", "-utf8"], encoding="utf-8-sig").strip()
        if path:
            installs.insert(0, Path(path))
    env = {"DISTUTILS_USE_SDK": "1"}
    if not (shutil.which("cl.exe") and os.getenv("INCLUDE") and os.getenv("LIB")
            and os.getenv("VSCMD_ARG_TGT_ARCH", "x64") == "x64"):
        for install in installs:
            script = install / "VC/Auxiliary/Build/vcvars64.bat"
            if script.is_file():
                output = subprocess.check_output(
                    ["cmd.exe", "/d", "/u", "/c", "call", str(script), ">nul", "&&", "set"],
                    encoding="utf-16-le")
                for line in output.splitlines():
                    key, sep, value = line.partition("=")
                    if key and sep and os.getenv(key) != value:
                        env[key.upper()] = value
                break
    path = env.get("PATH", os.environ["PATH"])
    if not shutil.which("cl.exe", path=path):
        raise RuntimeError("Install Visual Studio 2022 Build Tools with the x64 C++ workload.")
    if not shutil.which("ninja.exe", path=path):
        for install in installs:
            ninja = install / "Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja"
            if (ninja / "ninja.exe").is_file():
                env["PATH"] = str(ninja) + os.pathsep + path
                break
    return env


def _build(name, directory, verbose):
    import warnings

    cuda = _cuda_home()
    env = _windows_env() if os.name == "nt" else {}
    env.update(CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), TORCH_CUDA_ARCH_LIST="8.6",
               PATH=str(cuda / "bin") + os.pathsep + env.get("PATH", os.environ["PATH"]))
    directory.mkdir(parents=True, exist_ok=True)
    previous = {key: os.getenv(key) for key in env}
    try:
        os.environ.update(env)
        from torch.utils import cpp_extension

        if not cpp_extension.is_ninja_available():
            raise RuntimeError("Ninja is required for the first build. Install it with python -m pip install ninja.")
        # cpp_extension may have been imported before toolkit discovery.
        original = cpp_extension.CUDA_HOME
        try:
            cpp_extension.CUDA_HOME = str(cuda)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The detected CUDA version .*minor version mismatch.*",
                                        module=r"torch\.utils\.cpp_extension")
                return cpp_extension.load(
                    name=name, sources=list(map(str, _SOURCES)), build_directory=str(directory),
                    extra_cflags=_CXX_FLAGS, extra_cuda_cflags=_CUDA_FLAGS, with_cuda=True,
                    verbose=verbose)
        finally:
            cpp_extension.CUDA_HOME = original
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@lru_cache(maxsize=1)
def load_extension():
    """Build once per source/Python/Torch ABI, bypassing the JIT on warm starts."""
    if not torch.version.cuda:
        raise RuntimeError(f"CUDA-enabled PyTorch required, found torch {torch.__version__} in {sys.executable}")
    abi = (sys.implementation.cache_tag, sys.platform, torch.__version__, torch.version.cuda,
           torch._C._GLIBCXX_USE_CXX11_ABI, _CXX_FLAGS, _CUDA_FLAGS)
    key = hashlib.sha256(repr(abi).encode())
    for source in _SOURCES:
        key.update(source.read_bytes())
    name = "travai_w4a16_" + key.hexdigest()[:16]
    directory = _ROOT / "build" / name
    binary = directory / (name + (".pyd" if os.name == "nt" else ".so"))
    with _LOCK:
        lock = directory / "lock"
        deadline = monotonic() + 300
        while lock.exists():
            if monotonic() >= deadline:
                raise TimeoutError(f"Check for an interrupted PyTorch extension build at {lock}")
            sleep(0.1)
        if binary.is_file():
            spec = importlib.util.spec_from_file_location(name, binary)
            try:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            except ImportError as exc:
                raise ImportError(f"Cannot load {binary}. Check CUDA DLLs or clear {directory} to rebuild.") from exc
            return module
        return _build(name, directory, os.getenv("TRAVAI_W4A16_VERBOSE") == "1")


def fused_w4a16_moe_forward(x, slot_ids, router_weights, pool_gu_q, pool_gu_s, pool_dn_q, pool_dn_s):
    """Inference on the current CUDA stream. Returns [T,2048] in x.dtype.

    x is FP16/BF16 [T,2048]. Routes are [T,8] or flat in token-major order,
    with int32/int64 slot IDs and float32 or x.dtype weights. Supply routes
    in ascending expert order for Phase 12B accumulation. Slots must be valid
    int32 indices into dense or interleaved TravAI group-128 cache views.
    """
    return load_extension().forward(x, slot_ids, router_weights, pool_gu_q, pool_gu_s,
                                    pool_dn_q, pool_dn_s)
