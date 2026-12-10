# Qwen4 AD107 Forge

**Hardware-bespoke local inference stack for `Qwen4-35B-A3B` on 6 GB VRAM / 16 GB RAM Windows laptops.**

Built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`sm_89`, `qwen4exp`), engineered and ABBA-verified specifically for an **NVIDIA RTX 4050 Laptop GPU (AD107, 6 GB GDDR6, PCIe 4.0 x8)** + **Intel Core i5-13420H (4P + 4E, AVX-VNNI)** + **16 GB DDR5-5200** + **PCIe 4.0 NVMe SSD** — running a 35B MoE model with a **Q8_0 NVMe Engram** and **DFlash2 speculative decoding** at **45–89 tok/s** with zero Windows pagefile swap thrashing.

## Demo

https://github.com/user-attachments/assets/1859fc5d-1779-4ec1-804e-983adef8ef5b

---

## Headline Benchmarks

Measured on native Windows 11 x64 (`CUDA 13.4.59`, `MSVC 19.44`, `basalt-bench --seed 42`, live `0.5s` physical-RAM swap guard aborting below `1.20 GiB` free RAM):

| Stage | `pp4096` (`tok/s`) | `tg conv` (`tok/s`) | `tg struct` (`tok/s`) | VRAM Slots / Peak | RAM Experts / SSD Spill | Min Free RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 (Cold, no `.prof`)** | — | `33.0` | `73.7` | `~856` / `5,736 MiB` | `~4.5 GiB` / `5,224` SSD | `2.62 GiB` |
| **Checkpoint 1 (Stock `Basalt-Ada` + `.prof`)** | `489.8` | `37.64` | `81.72` | `856` / `5,700 MiB` | `4,864 MiB` / `5,164` SSD | `2.15 GiB` |
| **Final Tuned (`--compact-ram-floor`)** | **`507.1`** (`+3.5%`) | **`45.17`** (**`+20.0%`**) | **`89.38`** (**`+9.4%`**) | **`941`** / `5,757 MiB` | **`5,504 MiB`** / `4,518` SSD | **`1.88 GiB`** |

> **Live OpenAI API Verification (`http://127.0.0.1:8080/v1` via `chat_qwen4.py`, 8-turn stress test, `max_tokens=2048`, 0 stalls):**
> - **Greeting / short thinking (`/mode code`, `"hi"`):** **`357 ms`** TTFT · `43` tokens · **`104.8 tok/s`** (**`87.9%` VRAM hit**, `ssd=1.8%`)
> - **Coding (`/mode fast`, Python binary search):** `621 ms` TTFT · `250` tokens · **`53.2 tok/s`** (`acc=72%`, `dl=4.5`)
> - **Reasoning (`/mode code`, train distance word problem):** `672 ms` TTFT · `167` tokens · **`59.7 tok/s`** (`hit=70.1%`, `acc=70%`)
> - **Uncontested VRAM note:** When desktop/Electron apps are moved to the Intel UHD iGPU, `basalt` claims `4.2 GiB` VRAM (`~2,116` expert slots) with `440+ MiB` free VRAM (`--vram-reserve-mib 512`).

Full 4-arm ABBA patch matrix (including every reverted experiment) and sweep data live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

---

## Why This Stack Exists

Generic local-LLM configs assume 12–24 GB VRAM, 32–64 GB RAM, and PCIe x16. On a 6 GB / 16 GB laptop:

1. **Desktop RAM cushions spill half the MoE to SSD:** Upstream `Basalt-Ada` reserves `~3.5 GiB` of post-plan host buffers on top of `--ram-reserve-mib` plus a `4096 MiB` default `--checkpoint-pool-mib`. Our verified patch **[`patches/0001-compact-ram-floor.patch`](patches/0001-compact-ram-floor.patch)** adds `--compact-ram-floor` (`+7.12%` prefill, `+3.31%` structured decode, `+1.17%` conv decode in isolated ABBA testing) and pairs with `--checkpoint-pool-mib 256` to reclaim **~4.4 GiB** of DDR5 for hot experts while keeping `>= 1.88 GiB` free RAM.
2. **Windows WDDM spin-graph deadlock fix:** On Windows 11 WDDM (`CUDA 13.4`), upstream `Basalt-Ada` (`b79df2a0`) could deadlock `basalt serve` for 60s whenever CUDA work (`dflash2.commit_after` in `taps_hook_`, `ba_thr` adaptive `cudaMemcpyAsync`, or `early_sample`'s `sample_tokens_probe`) launched after `cudaGraphLaunch` while the verify graph was already spinning on `h_flag_`. **[`patches/0002-win32-wddm-deadlock-fix.patch`](patches/0002-win32-wddm-deadlock-fix.patch)** eliminates all three post-launch WDDM races on `#ifdef _WIN32` while preserving full `DFlash2` + adaptive swap throughput (`40–105 tok/s`, up to `87.9%` VRAM hit rate, zero stalls across 8+ back-to-back turns).
3. **Q8_0 NVMe Engram without RAM bloat:** Packs Unsloth's `UD-IQ2_S` backbone (`13.06 GiB`) with the standalone **`Q8_0` Engram** (`20.27 GiB`, 14× lower RMSE than bundled `IQ4_NL`) streamed directly from PCIe 4.0 NVMe, paired with `RadixArk/Qwen4-35B-A3B-Dflash2` speculative drafting (`spec=8`) and a read-only routing profile (`.prof`).
4. **Zero-dependency Windows tooling:** Everything in this repo (`ad107_forge.py`, `chat_qwen4.py`, `qwen4.ps1`) uses **Python 3.10+ stdlib only** + native PowerShell — no bloated wrappers, no WSL2 overhead, and automatic CUDA 13.x DLL path injection.
5. **Evidence-only engineering:** Every candidate C++/CUDA optimization was tested with deterministic greedy correctness checks and 4-arm cold ABBA benchmarks (`A1 → B1 → B2 → A2`). Ideas that regressed on real silicon (hard P/E thread pinning, forced 0%-PCIe `dm_` on `IQ3`, L2 `Streaming` persistence, and trailing hit-rate `spec_k` clamping) were **reverted** and documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Features & CLI Tools

- **`qwen4` (`qwen4.ps1` / `qwen4.cmd`)** — Single-word global toggle & controller (add repo folder to User `PATH`):
  - `qwen4` — Toggle server (starts in background if stopped; stops entire process tree & frees all VRAM/RAM if running)
  - `qwen4 start` | `qwen4 stop` | `qwen4 restart` | `qwen4 status` | `qwen4 logs`
  - `qwen4 chat` — Auto-starts server if needed and opens `chat_qwen4.py`
- **`ad107_forge.py`** — Stdlib-only hardware audit, swap-safe auto-tuner, and server launcher:
  - `python ad107_forge.py audit` — Live RTX 4050 VRAM processes, DDR5 DIMMs, RAM & Windows Commit Charge
  - `python ad107_forge.py tune` — Bounded swap-safe parameter sweep (hard abort `< 1.20 GiB` free RAM) writing `basalt_ad107.json`
  - `python ad107_forge.py serve` — Launches OpenAI-compatible server on `http://0.0.0.0:8080/v1` with read-only `.prof`
- **`chat_qwen4.py`** — Stdlib-only streaming terminal chat UI:
  - Cleanly separates `<think>...</think>` reasoning blocks from final answers
  - Prints live **TTFT (ms)**, output tokens, and **decode tok/s** after every turn
  - Slash commands: `/mode code` (thinking), `/mode fast` (non-thinking), `/bench`, `/status`, `/reset`, `/exit`
  - Automatic anti-looping guards (`min_p=0.01`, `presence_penalty=1.5`) when `IQ2_XXS` is detected
- **`try-qwen4.ps1` & `start-qwen4.ps1`** — One-command PowerShell launchers.

---

## Daily Usage

Once built and packed (or on an already-configured machine):

```powershell
# One-word toggle (if repo root is on your User PATH)
qwen4            # Starts server in background; run `qwen4` again to stop & free all VRAM/RAM
qwen4 chat       # Opens streaming terminal chat (auto-starts server if stopped)
qwen4 status     # Live server state, VRAM & RAM headroom

# Or directly from the repo directory
.\try-qwen4.ps1                      # Auto-start server + launch chat_qwen4.py
.\start-qwen4.ps1                    # Run server in foreground
python .\ad107_forge.py audit        # Hardware & memory headroom check
python .\ad107_forge.py tune         # Re-run swap-safe parameter sweep
```

### OpenAI-Compatible Endpoint

Connect any OpenAI-compatible client (Continue, Open WebUI, Cline, Python `openai` SDK, etc.):

- **Base URL:** `http://127.0.0.1:8080/v1`
- **API Key:** `not-needed` (any non-empty string)
- **Model ID:** query `GET http://127.0.0.1:8080/v1/models`

---

## Reproducing From Scratch (Windows 11 x64)

### 1. Prerequisites
- **OS:** Native Windows 11 x64 (do not run from WSL2)
- **GPU:** NVIDIA Ada Lovelace (`sm_89`, e.g., RTX 4050/4060/4070 Mobile) with current driver
- **Toolchain:**
  - Git for Windows
  - Visual Studio 2022 Build Tools (`Desktop development with C++`)
  - CUDA Toolkit 13.4+ (ensure `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.x\bin\x64` exists)
  - Python 3.10–3.12
- **Disk Space:** ~75 GB free on a PCIe NVMe SSD during conversion (~35 GB after optional raw GGUF cleanup)

### 2. Clone, Patch & Build `Basalt-Ada`

```powershell
git clone https://github.com/<your-username>/qwen4-ad107-forge.git
cd qwen4-ad107-forge

# Create isolated Python environment for build & conversion tools
python -m venv .venv
.\.venv\Scripts\pip install cmake ninja huggingface_hub hf_transfer

# Clone Basalt-Ada at the verified base commit and apply both verified patches
git clone https://github.com/KurrynDev13/Basalt-Ada.git
cd Basalt-Ada
git checkout b79df2a0
git apply ..\patches\0001-compact-ram-floor.patch
git apply ..\patches\0002-win32-wddm-deadlock-fix.patch
..\.venv\Scripts\pip install -r requirements.txt
```

Build with MSVC x64 + Ninja (important: set `.venv\Scripts` on `PATH` **before** calling `vcvars64.bat`, and cap `-j 3` on 16 GB RAM so parallel `ptxas` jobs do not OOM):

```cmd
set "PATH=%CD%\..\.venv\Scripts;%PATH%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp
cmake --build build-ada -j 3
```

Verify `Basalt-Ada\bin\basalt.exe` and `Basalt-Ada\bin\basalt-bench.exe` were produced.

### 3. Download & Pack `Qwen4-35B-A3B` (`UD-IQ2_S` + `Q8_0` Engram + `DFlash2`)

> **Low-SSD-wear tip:** Only download shard `00001-of-00002.gguf` of `UD-IQ2_S` (`13.06 GiB`), the standalone `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`20.27 GiB`), and `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.74 GiB`). If your `C:` drive is tight, create a directory junction `mklink /J models D:\Qwen4-models` first.

1. Download from Hugging Face into `models/gguf/` and `models/hf/Qwen4-35B-A3B-Dflash2`:
   - `unsloth/Qwen4-35B-A3B-GGUF`: `UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` + `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` + `engram/set_split.py`
   - `RadixArk/Qwen4-35B-A3B-Dflash2`
2. Stamp the standalone `Q8_0` Engram as split `2/2` matching shard 1's `split.tensors.count`, then convert with `Basalt-Ada/tools/convert/convert.py` (`--no-vision --compat-bf16` + DFlash2) into `models/Qwen4-35B-A3B-baseline.basalt`, and verify bitwise with `convert.py --verify`.
3. Generate a one-time routing profile `models/Qwen4-35B-A3B-baseline.prof` using `--expert-profile-save` (never enabled during daily serving).

### 4. Auto-Tune & Launch

```powershell
# Run swap-safe tuning sweep (generates basalt_ad107.json)
python .\ad107_forge.py tune

# Or copy the reference config directly if using the same hardware & paths
Copy-Item .\basalt_ad107.example.json .\basalt_ad107.json

# Optional: add repo folder to User PATH so `qwen4` works from any terminal
[Environment]::SetEnvironmentVariable("Path", "$([Environment]::GetEnvironmentVariable('Path','User'));$PWD", "User")

# Start chatting!
.\try-qwen4.ps1
```

---

## Repository Layout

```text
qwen4-ad107-forge/
├── README.md                          # Project overview, benchmarks & setup guide
├── LICENSE                            # MIT License
├── .gitignore                         # Excludes .venv/, models/, Basalt-Ada/, logs & local config
├── ad107_forge.py                     # Hardware audit, swap-safe auto-tuner & server launcher
├── chat_qwen4.py                      # Streaming terminal chat client (<think> + live telemetry)
├── basalt_ad107.example.json          # Portable reference config (relative paths + verified metrics)
├── qwen4.ps1                          # One-word toggle & server lifecycle controller
├── qwen4.cmd                          # PATH shim for `qwen4`
├── start-qwen4.ps1                    # Foreground server launcher
├── try-qwen4.ps1                      # One-command auto-start + chat launcher
├── patches/
│   ├── 0001-compact-ram-floor.patch       # Verified Basalt-Ada C++ patch (--compact-ram-floor)
│   └── 0002-win32-wddm-deadlock-fix.patch # Windows WDDM spin-graph deadlock fix (taps_hook + adaptive copies)
└── docs/
    ├── BENCHMARKS.md                  # Full ABBA matrix, tuner sweep & live API smoke tests
    ├── ARCHITECTURE_AUDIT.md          # C++/CUDA source audit of Basalt-Ada on AD107 + Raptor Lake
    └── CONTEXT.md                     # Engineering blueprint & hardware constraints
```

---

## Acknowledgments

- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by Jesús Gulfo (`KurrynDev13`) — the underlying Ada Lovelace (`sm_89`) inference engine (`MIT License`).
- **[Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** — `UD-IQ2_S` dynamic quant and standalone `Q8_0` Engram shards.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `DFlash2` 5-layer block-diffusion speculative drafter.
- **Qwen Team** — `Qwen4-35B-A3B`.

## License

Released under the [MIT License](LICENSE).
