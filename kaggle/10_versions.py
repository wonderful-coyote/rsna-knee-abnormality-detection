# =============================================================================
# 10 VERSIONS  -  library versions for the paper (CLAIM item 23)
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  Accelerator GPU T4 (the SAME accelerator type as training:
#   Kaggle's CPU and GPU images are built separately and ship different
#   PyTorch builds, so a CPU run reports the wrong image),  Internet off,
#   no inputs needed. It runs in seconds.
#
# Before running, open Settings -> Environment in the TRAINING notebook
# (train_windows) and note what it says:
#   "Pin to original environment (<date>)": set this scratch notebook to the
#       same pinned environment, so the versions printed are the ones T9 used.
#   "Always use latest environment": run as it is, and keep the date this
#       printed. The versions are then those of today's Kaggle image, which is
#       only the image the runs used if Kaggle has not updated it since; the
#       paper must say "Kaggle Python image as of <date>".
# bitsandbytes was pip-installed at run time by labels_llm (Qwen3-14B, the
# 4-bit secondary analysis), so its version is whatever pip served then; this
# script can only report it if this image happens to include it.
#
# Prints package versions only. It reads no competition data, and prints no
# environment variable values (Kaggle keeps tokens in some of them).
# =============================================================================
SCRIPT_VERSION = "10_versions.py  v2  (2026-10-25)"

import datetime
import platform
import sys
from importlib import metadata

# (name in the paper, distribution names to try, in order)
PACKAGES = [
    ("PyTorch", ["torch"]),
    ("torchvision", ["torchvision"]),
    ("timm", ["timm"]),
    ("Transformers", ["transformers"]),
    ("Accelerate", ["accelerate"]),
    ("bitsandbytes", ["bitsandbytes"]),
    ("pydicom", ["pydicom"]),
    ("pylibjpeg", ["pylibjpeg"]),
    ("pylibjpeg-libjpeg", ["pylibjpeg-libjpeg"]),
    ("pylibjpeg-openjpeg", ["pylibjpeg-openjpeg"]),
    ("GDCM", ["python-gdcm", "gdcm"]),
    ("NumPy", ["numpy"]),
    ("pandas", ["pandas"]),
    ("scikit-learn", ["scikit-learn"]),
    ("OpenCV", ["opencv-python", "opencv-python-headless", "opencv-contrib-python"]),
]

# Shown in the line pasted into the paper; the rest are printed for the record.
IN_PAPER = ["PyTorch", "timm", "Transformers", "pydicom", "NumPy", "pandas", "scikit-learn", "OpenCV"]


def find_versions(packages, lookup=metadata.version):
    """{paper name: version or None} for each package, trying each distribution name."""
    found = {}
    for name, dists in packages:
        found[name] = None
        for dist in dists:
            try:
                found[name] = lookup(dist)
                break
            except metadata.PackageNotFoundError:
                continue
    return found


def paper_line(python_version, versions, cuda=None, names=IN_PAPER):
    """The sentence for Materials and Methods; packages not installed are left out."""
    parts = [f"Python {python_version}"]
    for name in names:
        v = versions.get(name)
        if v is None:
            continue
        if name == "PyTorch" and cuda:
            parts.append(f"PyTorch {v} (CUDA {cuda})")
        else:
            parts.append(f"{name} {v}")
    return ", ".join(parts)


def main():
    print(SCRIPT_VERSION)
    print(f"run at {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC")
    py = platform.python_version()
    print(f"Python {py} ({sys.implementation.name}) on {platform.platform()}")
    versions = find_versions(PACKAGES)
    cuda = None
    try:
        import torch
        cuda = torch.version.cuda
        print(f"torch built with CUDA {cuda}, cuDNN {torch.backends.cudnn.version()}")
        if cuda is None:
            print("WARNING: CPU build of torch. This is Kaggle's CPU image, not the GPU image\n"
                  "         training ran on. Rerun with Accelerator GPU T4.")
    except Exception as e:  # report and carry on: the version table matters more
        print(f"torch details unavailable: {type(e).__name__}")
    print()
    width = max(len(n) for n, _ in PACKAGES)
    for name, _ in PACKAGES:
        print(f"  {name:<{width}}  {versions[name] or 'not installed'}")
    print()
    print("For the manuscript (Software and compute):")
    print("  " + paper_line(py, versions, cuda))


if __name__ == "__main__":
    main()
