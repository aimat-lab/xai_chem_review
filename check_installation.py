"""Checks that the tutorial environment is installed correctly.

Run it from the repository folder, inside the virtual environment:

    python check_installation.py

Every package is imported separately, so a problem is reported with the package it belongs to and,
where we know the cause, with what to do about it.
"""
import importlib
import re
import sys
import warnings

warnings.filterwarnings("ignore")

# torch comes first so that a broken PyTorch is reported as such and not as a failure of xai_chem_review.
PACKAGES = [
    "torch", "torch_geometric", "lightning", "pytorch_lightning", "rdkit", "shap", "captum", "exmol",
    "zorrito", "graph_attention_student", "visual_graph_datasets", "vgd_counterfactuals", "xai_chem_review",
]

# First matching pattern wins. The order matters: a missing Python package is checked first.
HINTS = [
    (r"No module named",
     "This package is not installed in the active Python environment. Activate the virtual environment "
     "(.venv) and run 'uv pip install -e .' again."),
    (r"cairo|pango|gobject|libXrender|harfbuzz",
     "The Cairo/Pango graphics libraries are missing or cannot be found. See 'Install the system "
     "libraries' in the README (on a Mac, open a new terminal after changing ~/.zshrc)."),
    (r"Visual C\+\+ Redistributable|WinError 126|c10\.dll",
     "Install the Microsoft Visual C++ Redistributable: https://aka.ms/vs/17/release/vc_redist.x64.exe"),
]


def hint_for(message: str) -> str:
    for pattern, hint in HINTS:
        if re.search(pattern, message, re.IGNORECASE):
            return hint
    return ""


def main() -> int:
    version = ".".join(map(str, sys.version_info[:3]))
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"Python {version} ({'virtual environment: ' + sys.prefix if in_venv else 'no virtual environment active'})")
    if not in_venv:
        print("  Note: no virtual environment is active. Run the 'activate' line from the README first.")
    if not (3, 10) <= sys.version_info[:2] < (3, 12):
        print("  Note: Python 3.10 or 3.11 is required.")

    failed = 0
    shown_hints = set()
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"  ok    {name} {getattr(module, '__version__', '')}".rstrip())
        except BaseException as error:  # noqa: BLE001 - a broken native library can raise more than ImportError
            failed += 1
            message = (str(error).strip().splitlines() or [""])[0]
            print(f"  FAIL  {name}: {type(error).__name__}: {message[:200]}")
            hint = hint_for(str(error))
            if hint:
                print(f"        -> {'(same fix as above)' if hint in shown_hints else hint}")
                shown_hints.add(hint)
            if name == "torch":
                # Almost everything else needs PyTorch, so the remaining errors would only repeat this one.
                print("\nPyTorch cannot be imported; fix this first, the other packages were not checked.")
                return 1

    print()
    if failed:
        print(f"{failed} of {len(PACKAGES)} packages could not be imported, see above.")
        return 1
    print("Installation successful!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
