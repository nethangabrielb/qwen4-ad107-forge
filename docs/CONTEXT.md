# Qwen4 AD107 Forge — Engineering Context & Blueprint

## 1. Mission & End Goal
Engineer, compile, pack, A/B-benchmark, and verify a hardware-bespoke **`Qwen4-35B-A3B`** (`qwen4exp`) local inference engine and tooling stack on **native Windows 11 x64**, custom-built for the exact silicon physics of this laptop rather than generic desktop assumptions.

### Final Deliverables
1. **Verified Native Binary (`Basalt-Ada/bin/basalt.exe`, `Basalt-Ada/bin/basalt-bench.exe`):** Compiled strictly for `sm_89` + `qwen4exp` on git branch `forge/ad107-raptorlake`, keeping **only** patches that pass both deterministic correctness (`temp=0`, `--seed 42`) and ABBA throughput/memory gates.
2. **Verified Model Pack (`models/`):** Self-contained `.basalt` v2 pack (`UD-IQ2_S` + swapped standalone `Q8_0` NVMe Engram + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter) with a calibrated coding/systems routing profile (`.prof`).
3. **Architecture Audit ([ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md)):** Full source-level audit of `Basalt-Ada` mapping what upstream already solves vs. net-new silicon wins.
4. **Hardware-Aware Auto-Tuner & Swap-Safe Launcher (`ad107_forge.py`, Python 3.10+ stdlib only):**
   - `audit`: Live RTX 4050 VRAM processes, DDR5 headroom, Windows commit charge / swap pressure.
   - `tune`: Bounded swap-safe parameter sweep (auto-aborts any run if live free physical RAM < `1.2 GiB`) writing the winning config to `basalt_ad107.json`.
   - `serve`: Launches tuned `basalt.exe` on `0.0.0.0:8080` (OpenAI-compatible `/v1/chat/completions`), auto-loading `.prof` read-only with live RAM safety warnings.
5. **Instant-Try Terminal Chat UI (`chat_qwen4.py`, stdlib only) & One-Command Launchers:**
   - Streams from `http://127.0.0.1:8080/v1/chat/completions`, separates `<think>...</think>` blocks from final answers, prints per-turn TTFT (ms), output tokens, and decode `tok/s`.
   - Commands: `/mode code` (thinking: `temp=1.0, top_p=0.95, top_k=20`), `/mode fast` (non-thinking: `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`), `/bench`, `/status`, `/reset`, `/exit`.
   - `start-qwen4.ps1` (starts `ad107_forge.py serve`) and `try-qwen4.ps1` (auto-starts server if `127.0.0.1:8080` is down, then opens `chat_qwen4.py`).
6. **Live API Verification:** Verified end-to-end against two real prompts (TypeScript O(1) generic LRU+TTL cache + multi-step reasoning/anti-loop test) and a full Checkpoint 1 vs. Final Build comparison report.

---

## 2. Verified Target Silicon & Physical Constraints

| Subsystem | Observed Hardware / State | Engineering Implication |
|---|---|---|
| **OS / Workspace** | Native Windows 11 x64 (`10.0.26300.0`), `<repo-root>` | Zero WSL2 paths; native Win32/WDDM/CUDA 13.4. |
| **GPU** | NVIDIA RTX 4050 Laptop GPU (AD107, `sm_89`, 20 SMs, 80 4th-gen Tensor Cores, **24 MiB L2** reported by CUDA, **6,141 MiB GDDR6** 96-bit 192 GB/s, PCIe 4.0 x8 ~11.9–12.6 GB/s H2D, Driver `617.42`, CUDA UMD `13.4`) | Desktop/DWM (`Disp.A: On`) used ~2.06 GiB at preflight (`3.86 GiB` free). Moving desktop apps to Intel UHD iGPU via Windows Graphics Settings reclaims ~1.5–1.8 GiB for hot MoE experts. |
| **CPU** | Intel Core i5-13420H (Raptor Lake-H, Family 6 Model 186 Stepping 2): **4 P-cores** (`EffClass 1`, LPs `0–7`, SMT on) + **4 E-cores** (`EffClass 0`, LPs `8–11`, no SMT), single L3, `AVX2 + AVX-VNNI + BMI2` (no AVX-512) | Dynamic lock-free work-stealing (`ExpertPool`) benefits from Gracemont E-cores' AVX-VNNI units under Windows 11 Intel Thread Director (hard pinning regressed `-1.7%` to `-12.3%` in ABBA testing). |
| **System RAM** | **1×16 GB DDR5-5600 @ 5200 MT/s** (single DIMM / single channel, **35.2 GB/s** measured read), `15.63 GiB` total, Commit Limit `22.88 GiB` | `2.96×` faster than PCIe 4.0 x8. Must enforce hard `>= 1.2 GiB` free RAM floor to avoid Windows `pagefile.sys` swap thrashing; `--compact-ram-floor` reclaims `+640 MiB` of pinned DDR5 for hot experts. |
| **Storage** | Primary OS NVMe + secondary 1 TB PCIe 4.0 NVMe (`models/` may be a directory junction to a secondary drive) | All raw GGUFs & `.basalt` packs live under `models/`. |
| **Toolchain** | `git 2.56.1`, `MSVC 19.44` (VS 2022 Build Tools), `CUDA 13.4.59`, `Python 3.12.10`, `.venv` (`cmake 4.5.1`, `ninja 1.13.2`, `huggingface_hub`, `hf_xet`, `Basalt-Ada/requirements.txt`) | Use `cmake --build build-ada -j 3` (not `-j 8`) so parallel `ptxas` jobs do not OOM 16 GB RAM. |

---

## 3. Source Architecture Audit & 5 Silicon-Native Engineering Plans

Full file/line details live in [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md), and full ABBA benchmark results live in [BENCHMARKS.md](BENCHMARKS.md).

### Goal 1: Minimal-Write Pack & Zipf-Tiered Mixed-Precision + `Q8_0` NVMe Engram
- **Checkpoint 1 Stage-1 Pack (`models/Qwen4-35B-A3B-baseline.basalt`):**
  - `UD-IQ2_S` backbone (`13.06 GiB`, `00001-of-00002.gguf`) + standalone **`Q8_0` Engram** (`20.27 GiB`, 14× lower RMSE than bundled `IQ4_NL`, stamped via `engram/set_split.py` as shard `2/2`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.74 GiB`), vision stripped (`--no-vision`).
  - Verified bitwise with `tools/convert/convert.py --verify`.
  - One-time coding/systems routing profile saved to `<model>.prof` (never overwritten during daily serving).
- **Patch 4 (Static Two-Tier Zipf Mixed-Precision):**
  - Upstream `.basalt` v2 `experts.layout` (v5/v7) assumes uniform quant per layer across all 256 experts.
  - **Shortcut:** If hot VRAM-resident experts in layer `l` share one uniform format (`UD-Q4_K_XL` / `IQ4_XS`) and cold RAM-resident experts share one uniform format (`UD-IQ2_S`) with cross-tier adaptive swaps disabled, GPU `dec_moe.cuh` kernels stay **untouched**; only `tools/zipf_pack.py`, `experts.layout` v8, `ExpertLayout`, `FileExpertSource`, `ExpertPool`, and prefill format dispatch need updates. Evaluated after Patches 1–3 are ABBA-verified.

### Goal 2: PCIe 4.0 x8 Bypass & CPU AVX-VNNI Cold-Miss Optimization
- **Audit finding:** In `Basalt-Ada`'s default Device-Planned MoE (`dm_`) mode, **100% of single-GPU VRAM misses already run on CPU** (zero PCIe weight transfer), and `IQ2_S` gate/up + `IQ4_NL` down already use AVX-VNNI + BMI2.
- **Net-new wins (Patch 2):**
  - Enable `iq_exact_256_rows` (AVX-VNNI) at `nt == 1` for `IQ2_S`/`IQ4_XS` down rows (`src/kernels/cpu/native_expert.cpp:424`, currently gated on `nt >= 2`).
  - Enable `__AVXVNNI__` / AVX-VNNI path for `Q4_K` CPU dots (`kq_avx2.cpp` / `ggml_dots_avx2`) if needed for mixed-precision or `Q4_K` layers.
  - Audit Windows `DirectFile` (`mapped_elsewhere=true` disables `FILE_FLAG_NO_BUFFERING`) to ensure 20.27 GiB `Q8_0` Engram reads do not cause Windows Standby List RAM creep / swap pressure on 16 GB RAM.

### Goal 3: Asymmetric Intel Hybrid 4P + 4E Core Pinning (Highest Immediate ROI — Patch 1)
- **Audit finding:** **Zero threads are pinned** in `qwen4exp` on Windows (`ExpertPool::split_by_groups()` is never called and no-ops on 1-L3 CPUs; `topo.host_core` is never applied). Default 5 compute workers + spinning host thread + 33 I/O/HTTP threads contend on 4 P-cores and spill onto E-cores.
- **Implementation (`--hybrid-pin` / `BASALT_HYBRID_PIN`):**
  - Use Win32 `GetSystemCpuSetInformation` / `EfficiencyClass` + `SetThreadGroupAffinity` in `src/platform/cpu.cpp`.
  - Pin `ExpertPool` compute workers strictly to distinct **P-core primary LPs** (ABBA-test `3 workers on P{2,4,6} + CUDA host on P{0}` vs `4 workers on P{0,2,4,6} + host on E{8..11}`).
  - Pin `DirectFile` (16+8+8 IOCP threads), `PleReader` worker, and HTTP/adapt threads strictly to **E-cores `{8,9,10,11}`**.
  - *(Note: Layer-0 async Engram prefetch is already implemented upstream in `Verifier::run_begin()` before `cudaGraphLaunch`.)*

### Goal 4: AD107 12 MB L2 Cache Persistence (`cudaAccessPropertyPersisting` — Patch 3a)
- **Audit finding:** Zero usage upstream. While 30 GDN recurrent states total ~66 MiB (too large to persist all layers at once), `Verifier::arena_`'s per-layer hot activation/residual/router/partial band (`R_, xn_, mixed_, bo_, shared_, inj_, inj2_, lo_, rs_, xq_, sh_xq_, nat_xq_, logits_, w_, ids_, parts_, hit_scratch_`) is **~1.8 MiB** and accessed **80× per decode step**.
- **Implementation (`--l2-persist`):** Reorder `Verifier::carve()` (`lifecycle.cpp:153-185`) to pack this ~1.8 MiB hot band contiguously at the front of `arena_` and apply `cudaStreamSetAttribute(cs_, cudaStreamAttributeAccessPolicyWindow, ...)` with `cudaAccessPropertyPersisting` (`hitRatio = 1.0`).

### Goal 5: Trailing 16-Token VRAM Hit-Rate-Coupled `DFlash2` Speculative Drafting (Patch 3b)
- **Audit finding:** `DraftPolicy` currently relies on a slow 10–64 round wall-clock EMA; `SessionRequest` already has per-step `rt_.session().expert_counts()` (`cache_hits`, `cache_refused`) available.
- **Implementation (`--hit-coupled-spec`):** Track a trailing 16-token hit-rate ring buffer in `src/program/serve/session_engine.cpp` and feed `hit_rate_16` into `src/spec/draft_policy.{hpp,cpp}` to widen `spec_k` to `6..8` during warm coding bursts and tighten to `2..3` during cold topic bursts within 1–2 rounds.

---

## 4. Strict Engineering & Verification Protocol
1. **Checkpoint 1 First:** Finish stock `Basalt-Ada` (`sm_89`, `qwen4exp`) build → pack `UD-IQ2_S` + `Q8_0` Engram + `DFlash2` → `--verify` → generate `.prof` → record baseline `basalt-bench.exe --seed 42` + live coding prompt metrics.
2. **Branch & Isolate (`forge/ad107-raptorlake`):** One clean commit + toggle flag per patch.
3. **Double Gate After Every Patch:**
   - Incremental compile (`cmake --build build-ada -j 3`).
   - **Correctness gate:** Deterministic greedy (`temp=0`, fixed seed) sanity + zero NaN/looping regressions vs. Checkpoint 1.
   - **Performance gate:** Cold ABBA benchmark (`baseline → patched → patched → baseline`) measuring prefill tok/s, cold decode tok/s, warm coding decode tok/s, peak VRAM, and minimum free RAM.
   - **Swap safety:** Abort early if live free physical RAM < `1.2 GiB`. Keep **only** verified wins.
4. **SSD Write Discipline:** Keep raw GGUF files under `models/gguf/` until bitwise `--verify` passes, then reclaim ~34 GiB optionally.

---

## 5. Directory Map
- `<repo-root>/` — Project root (`qwen4-ad107-forge`)
  - `README.md` — Quickstart, build instructions, benchmarks, and CLI reference
  - `LICENSE` — MIT License
  - `ad107_forge.py` — Stdlib-only hardware audit, swap-safe auto-tuner, and OpenAI server launcher
  - `chat_qwen4.py` — Stdlib-only streaming terminal chat UI (`<think>` separation + live tok/s telemetry)
  - `basalt_ad107.example.json` — Portable reference config (copy or generate `basalt_ad107.json` via `tune`)
  - `qwen4.ps1`, `qwen4.cmd` — One-word global toggle & server controller
  - `start-qwen4.ps1`, `try-qwen4.ps1` — PowerShell server & instant-chat launchers
  - `patches/0001-compact-ram-floor.patch` — Verified `--compact-ram-floor` patch for `Basalt-Ada` (`b79df2a0`)
  - `docs/` — `BENCHMARKS.md`, `ARCHITECTURE_AUDIT.md`, `CONTEXT.md`
  - *(Local, gitignored)* `.venv/`, `Basalt-Ada/`, `models/`, `basalt_ad107.json`
