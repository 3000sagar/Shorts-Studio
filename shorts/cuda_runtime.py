"""Find and register optional NVIDIA CUDA DLLs on Windows."""
from __future__ import annotations

import os
import logging
from pathlib import Path

_DLL_HANDLES = []
_REGISTERED: set[str] = set()
_LOG = logging.getLogger("shorts.cuda")


def configure_cuda_dll_path() -> str | None:
    """Add a CUDA 12/cuDNN 9 DLL directory to this process when available.

    Shorts Studio checks its project-local runtime, the common NVIDIA Toolkit
    location, and the CUDA 12 bundle downloaded to the user's Downloads folder.
    This removes the need to edit PATH in every PowerShell session.
    """
    if os.name != "nt":
        return None

    candidates: list[Path] = []
    configured = os.environ.get("CUDA_RUNTIME_DLL_DIR")
    if configured:
        candidates.append(Path(configured).expanduser())

    project_root = Path(__file__).resolve().parent.parent
    candidates.extend((
        project_root / "cuda-runtime",
        project_root / "cuda-libs",
        project_root / "runtime" / "cuda12",
    ))

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
    toolkit_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if toolkit_root.is_dir():
        candidates.extend(sorted(toolkit_root.glob("v12.*/bin"), reverse=True))

    downloads = Path.home() / "Downloads"
    candidates.append(downloads / "cuBLAS.and.cuDNN_CUDA12_win_v3")
    if downloads.is_dir():
        candidates.extend(sorted(downloads.glob("cuBLAS.and.cuDNN_CUDA12*"), reverse=True))

    seen: set[str] = set()
    for candidate in candidates:
        try:
            path = candidate.resolve()
        except OSError:
            continue
        key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        if not (path / "cublas64_12.dll").is_file() or not (path / "cudnn64_9.dll").is_file():
            continue

        if key not in _REGISTERED:
            # add_dll_directory is needed by modern Python's DLL loader. Keep
            # its handle alive for as long as CTranslate2 may load CUDA libs.
            handle = os.add_dll_directory(str(path))
            _DLL_HANDLES.append(handle)
            os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")
            _REGISTERED.add(key)
            _LOG.info("Using CUDA libraries from %s", path)
        return str(path)
    return None
