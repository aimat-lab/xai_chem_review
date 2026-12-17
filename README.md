# Explainable AI for Molecules

This repository contains tutorial notebooks for applying Explainable AI (XAI) methods to molecular property prediction. The tutorials serve as a practical companion to our review paper, providing hands-on examples of various explanation methods.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads). Python 3.10 or 3.11 is installed automatically. A CUDA GPU speeds up model training but is optional.

**1. Install the system libraries** (once). The tutorials draw molecules with the Cairo and Pango graphics libraries. Open your system:

<details>
<summary><b>Linux / WSL</b></summary>

```bash
sudo apt install libcairo2 libpango-1.0-0 libpangocairo-1.0-0
```

</details>

<details>
<summary><b>macOS, Apple Silicon</b> (M1 or newer)</summary>

```bash
brew install cairo pango
echo 'export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib' >> ~/.zshrc
```

Then open a new terminal.

</details>

<details>
<summary><b>macOS, Intel</b></summary>

Homebrew has no pre-built packages for Intel Macs, so use [Miniforge](https://github.com/conda-forge/miniforge) (conda) for the libraries:

```bash
conda create -n cairo-libs -c conda-forge cairo pango
echo "export DYLD_FALLBACK_LIBRARY_PATH='$(conda info --base)/envs/cairo-libs/lib'" >> ~/.zshrc
```

Then open a new terminal. The `cairo-libs` environment never needs to be activated.

</details>

<details>
<summary><b>Windows</b></summary>

**Recommended: WSL.** Run `wsl --install` in an administrator PowerShell, restart, open *Ubuntu* from the Start menu and follow all steps (Linux / WSL) inside that window.

**Native Windows:** install [MSYS2](https://www.msys2.org), run `pacman -S mingw-w64-x86_64-pango` in the *MSYS2 MINGW64* app, then run the following in PowerShell and open a new PowerShell window afterwards:

```powershell
[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";C:\msys64\mingw64\bin", "User")
[Environment]::SetEnvironmentVariable("WEASYPRINT_DLL_DIRECTORIES", "C:\msys64\mingw64\bin", "User")
```

</details>

**2. Install the tutorials**

```bash
git clone https://github.com/aimat-lab/xai_chem_review.git
cd xai_chem_review
uv venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\activate
uv pip install -e .
```

**3. Check the installation and start Jupyter**

```bash
python check_installation.py
jupyter lab
```

<details>
<summary><b>Troubleshooting</b></summary>

| Message | Fix |
|---|---|
| `no library called "cairo-2" was found`, `libgobject`, `libXrender` | Do step 1 for your system, then open a new terminal. |
| `Microsoft Visual C++ Redistributable is not installed` | Windows: install the [redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| `No module named ...` | The virtual environment is not active: run the `activate` line from step 2. |

</details>

## Exercise Solutions

Worked solutions to the exercises of Tutorials 1 to 4 are provided as notebooks in the [`_solutions/`](_solutions/) folder. Please try each exercise yourself before looking at its solution.

## Changelog

### 0.1.0 - Initial version

Initial release of the tutorial notebooks.
