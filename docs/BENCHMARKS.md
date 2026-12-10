# Qwen4 AD107 Forge — Benchmarks & ABBA Verification

Complete empirical telemetry recorded on native Windows 11 x64 (`10.0.26300.0`) with `Basalt-Ada` (`sm_89`, `qwen4exp`, CUDA `13.4.59`, MSVC `19.44`, Driver `617.42`). Every run below was executed under a live `0.5s` physical-RAM swap guard (hard abort `< 1.20 GiB` free RAM) with **zero lossy routing or relaxed-drafting flags**.

---

## 1. Hardware Roofline (`basalt-bench --hardware`)

| Component | Specification | Measured Live Performance |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (AD107, `sm_89`, 20 SMs, 6,141 MiB GDDR6, 24 MiB L2 reported by CUDA) | **PCIe 4.0 x8 H2D:** `11.9 GB/s` (engine probe: `12.6 GB/s`) |
| **CPU** | 13th Gen Intel Core i5-13420H (4P + 4E, 12T, AVX2 + AVX-VNNI + BMI2, no AVX-512) | 8 physical cores (`EffClass 1`: LPs `0–7`; `EffClass 0`: LPs `8–11`) |
| **System RAM** | `1×16 GB` DDR5-5600 @ `5200 MT/s` (single DIMM, `15.63 GiB` usable) | **DDR5 Read:** **`35.2 GB/s`** (`2.96×` faster than PCIe 4.0 x8) |
| **NVMe SSD (`D:`)** | Kingston NV3 `SNV3S1000G` 1 TB PCIe 4.0 NVMe (`models/` directory) | Direct-streamed `20.27 GiB` `Q8_0` Engram + cold expert spill |

---

## 2. Pack Specification

- **File:** `models/Qwen4-35B-A3B-baseline.basalt` (**`34.50 GiB`**, `37,041,808,626` bytes, 13 sections)
- **Bitwise Verification (`convert.py --verify`):** **`1022/1022` tensors checked, `0` differ** (`OK in 121 s`)
- **Composition:**
  - Backbone: `UD-IQ2_S` (`10.672 GiB` routed experts — `IQ2_S`/`IQ3_XXS` gate & up, `IQ3_XXS`/`IQ3_S` down; `0.754 GiB` dense; `0.339 GiB` `hc8`)
  - Engram Table: Standalone **`Q8_0`** (`20.266 GiB`, `160,003,584 × 128`, relative RMSE `0.0053` vs. `0.0758` bundled `IQ4_NL`)
  - Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (`514.9 MiB`, 5-layer block-diffusion drafter)
  - Routing Profile: `models/Qwen4-35B-A3B-baseline.prof` (`81,940 B`, loaded read-only at serve time)

---

## 3. Headline Progress: Checkpoint 1 Baseline vs. Final Tuned Build

All `basalt-bench` runs use `--seed 42`, `--drafter dflash2`, `--checkpoint-pool-mib 256`, and read-only `.prof` (except the initial cold profile-generation run). Measured while desktop/Antigravity held `~2,057 MiB` VRAM.

| Stage | Config / Commit | `pp4096` (`tok/s`) | `tg conv` (`tok/s`) | `tg struct` (`tok/s`) | VRAM Slots / Peak VRAM | RAM Experts / SSD Spill | Min Free RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 (Cold, no `.prof`)** | Stock `b79df2a0`, `k8v4`, `vram-res 384`, `ram-res 1024`, `spec 8` | — | `33.0` (`59.5%` acc, `dl 2.88`) | `73.7` (`96.8%` acc, `dl 6.82`) | `~856` / `5,736 MiB` | `~4.5 GiB` / `5,224` SSD | `2.62 GiB` |
| **Checkpoint 1 Baseline (`.prof`)** | Stock `b79df2a0`, `k8v4`, `vram-res 384`, `ram-res 1024`, `spec 8` | `489.8` | `37.64` (`55.5%` hit, `71.28 ms/win`) | `81.72` (`65.2%` hit, `93.18 ms/win`) | `856` / `5,700 MiB` | `4,864 MiB` / `5,164` SSD | `2.15 GiB` |
| **Final Custom AD107 Build** | `forge/ad107-raptorlake` `9a751b24` (`--compact-ram-floor`, `k8v4`, `vram-res 256`, `ram-res 768`, `spec 8`) | **`507.1`** (`+3.5%`) | **`45.17`** (**`+20.0%`**, `55.4%` hit, `68.29 ms/win`) | **`89.38`** (**`+9.4%`**, `68.8%` hit, `84.86 ms/win`) | **`941`** (`+85`) / `5,757 MiB` | **`5,504 MiB`** (`+640 MiB`) / **`4,518` SSD** | **`1.88 GiB`** |

---

## 4. Custom Patch ABBA Verification Matrix (`A1 → B1 → B2 → A2`, `--seed 42`)

Every custom patch on `forge/ad107-raptorlake` was gated by:
1. Deterministic greedy TypeScript LRU coding correctness check (zero NaN/looping regressions).
2. Symmetric 4-arm cold ABBA benchmark (`A1_base`, `B1_patch`, `B2_patch`, `A2_base`) to cancel thermal drift.

| Patch Experiment | Base Arm | Patch Arm | `tg conv` Mean (A → B) | `tg struct` Mean (A → B) | `pp4096` (A → B) | Min Free RAM (B) | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Patch 1a:** `--hybrid-pin` (5 workers: `P[2,4,6,1,3]`, `io=E[8..11]`) | Stock | `--hybrid-pin` | `39.72 → 38.27` (`-3.63%`) | `81.39 → 79.98` (`-1.73%`) | `455.4 → 441.6` (`-3.03%`) | `2.06 GiB` | **REVERTED** (SMT sibling contention) |
| **Patch 1b:** `--hybrid-pin --pool-workers 3` (pure 4P: `LP[0,2,4,6]`, `io=E[8..11]`) | Stock | `--hybrid-pin --pool-workers 3` | `39.80 → 37.11` (`-6.73%`) | `81.13 → 77.20` (`-4.84%`) | `454.9 → 447.0` (`-1.74%`) | `2.06 GiB` | **REVERTED** (idling 4 Gracemont AVX-VNNI E-cores lost throughput) |
| **Patch 1c:** `--hybrid-pin` refined (4P+2E compute `LP[0,2,4,6,8,9]`, `io=E[10,11]`) | Stock | `--hybrid-pin` | `37.86 → 33.20` (`-12.32%`) | `77.79 → 72.16` (`-7.24%`) | `456.5 → 429.7` (`-5.87%`) | `2.45 GiB` | **REVERTED** (hard masks hindered Windows 11 Thread Director turbo rotation + NVMe I/O) |
| **Patch 2a:** `--dm-iq3` (Single-GPU fused `dm_` for `IQ3_XXS`/`IQ3_S`, 0% PCIe) | Stock | `--dm-iq3` | `40.36 → 38.00` (`-5.85%`) | `82.75 → 79.32` (`-4.14%`) | `462.8 → 461.2` (`-0.35%`) | `2.07 GiB` | **REVERTED** (`dm_` buffers cost ~50 VRAM slots & removed helpful `T=4..8` PCIe offload under SSD spill) |
| **Patch 2b:** **`--compact-ram-floor`** (16 GB DirectDecode RAM floor trim) | Stock | `--compact-ram-floor` | **`41.59 → 42.07` (`+1.17%`)** | **`83.81 → 86.58` (`+3.31%`)** | **`471.7 → 505.3` (`+7.12%`)** | **`2.13 GiB`** | **KEPT & COMMITTED** (`9a751b24`) |
| **Patch 3 (Combined):** `--l2-persist --hit-coupled-spec --iq-down-vnni` | `--compact-ram-floor` | `+ --l2-persist --hit-coupled-spec --iq-down-vnni` | `40.70 → 41.55` (`+2.09%`, `-9.0% ms/win`) | `86.17 → 82.72` (`-4.02%`) | `495.7 → 506.4` (`+2.16%`) | `2.00 GiB` | **SPLIT FOR ISOLATION** |
| **Patch 3a:** `--l2-persist --iq-down-vnni` (AD107 24 MiB L2 `accessPolicyWindow` + `nt==1` IQ down) | `--compact-ram-floor` | `+ --l2-persist --iq-down-vnni` | `41.66 → 36.52` (`-12.35%`) | `82.91 → 79.66` (`-3.92%`) | `454.1 → 468.3` (`+3.13%`) | `2.09 GiB` | **REVERTED** (`missProp=Streaming` evicted dense weights/KV/experts from L2) |
| **Patch 3b:** `--hit-coupled-spec` (16-token trailing VRAM hit-rate DFlash2 coupling) | `--compact-ram-floor` | `+ --hit-coupled-spec` | `41.66 → 41.53` (`-0.32%`, `-5.5% ms/win`, `+1.9%` hit) | `86.44 → 85.94` (`-0.58%`) | `498.8 → 494.5` (`-0.86%`) | `2.16 GiB` | **REVERTED** (throughput within noise vs. upstream `DraftPolicy`) |

### Key Architectural Takeaways from ABBA Gating
1. **Why `--compact-ram-floor` won across every metric:** Upstream `Basalt-Ada` was sized for 32–64 GB desktops and stacked `2.0 GiB` (`kPostPlanHostBytes`) + `0.5 GiB` (`cache_keep`) + `1.0 GiB` (`kPinRuntimeReserve`) on top of `--ram-reserve-mib`. On 16 GB RAM, that left `2.1–2.7 GiB` idle while forcing `5.4 GiB` of experts to SSD. Trimming those desktop cushions reclaimed `+640 MiB` of pinned DDR5 for hot experts while preserving a safe `1.88–2.13 GiB` free RAM floor.
2. **Why `UD-IQ2_S` + PCIe hybrid beat 0%-PCIe `dm_`:** With `~45–50%` of experts still on NVMe SSD on 16 GB RAM, DFlash2 verify batches (`T=4..8`) amortize PCIe 4.0 x8 transfers across multiple tokens; offloading ~`1.3–1.5` experts/layer to AD107 relieved the CPU+SSD bottleneck and preserved ~50 extra VRAM expert slots.
3. **Why hard thread pinning regressed on Raptor Lake-H:** `ExpertPool` uses dynamic lock-free work-stealing (`kTasksPerThreadAvx2 = 8`), so Gracemont E-cores' AVX-VNNI units contribute positive net compute without barrier stalls when scheduled by Windows 11 Intel Thread Director.

---

## 5. Auto-Tuner Swap-Safe Sweep (`ad107_forge.py tune`)

All 5 candidates ran on final commit `9a751b24` (`--compact-ram-floor`, `--checkpoint-pool-mib 256`, `--drafter dflash2`, `--expert-profile` read-only, live RAM abort `< 1.20 GiB`). Scoring formula: `0.55 * conv_tps + 0.45 * struct_tps`.

| Candidate | KV / Context | Reserves (VRAM / RAM) | Spec | `tg conv` (`tok/s`, hit%) | `tg struct` (`tok/s`, hit%) | VRAM Slots / RAM MiB / SSD Spill | Peak VRAM | Min Free RAM | Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k8v4_vram256_ram512_spec8` | `k8v4` / `16K` | `256` / `512 MiB` | `8` | `40.85` (`57.5%`) | `89.08` (`69.4%`) | `941` / `5,504` / `4,518` | `5,764 MiB` | `1.98 GiB` | `62.55` |
| **`k8v4_vram256_ram768_spec8` (WINNER)** | **`k8v4` / `16K`** | **`256` / `768 MiB`** | **`8`** | **`45.22`** (`55.4%`) | **`89.60`** (`68.8%`) | **`941` / `5,504` / `4,518`** | **`5,757 MiB`** | **`2.08 GiB`** | **`65.19`** |
| `k8v4_vram384_ram768_spec8` | `k8v4` / `16K` | `384` / `768 MiB` | `8` | `40.33` (`55.1%`) | `85.53` (`66.1%`) | `866` / `5,503` / `4,549` | `5,677 MiB` | `2.10 GiB` | `60.67` |
| `k8v4_vram256_ram768_spec6` | `k8v4` / `16K` | `256` / `768 MiB` | `6` | `41.55` (`57.6%`) | `84.10` (`69.2%`) | `949` / `5,504` / `4,510` | `5,765 MiB` | `2.10 GiB` | `60.70` |
| `int8_kvres20480_vram256_ram768_spec8` | `int8` + `kv-res 20480` / `32K` | `256` / `768 MiB` | `8` | `41.09` (`54.5%`) | `85.79` (`65.3%`) | `778` / `5,164` / `5,004` | `5,666 MiB` | `2.40 GiB` | `61.21` |

**Winner Final Verification Pass (with `pp4096`):**
- `pp4096`: **`507.1 tok/s`** | `tg conv`: **`45.17 tok/s`** (`55.4%` hit, `68.29 ms/win`) | `tg struct`: **`89.38 tok/s`** (`68.8%` hit, `84.86 ms/win`)
- Peak VRAM: `5,757 MiB` (`941` slots) | RAM Experts: `5,504 MiB` | Min Free RAM: **`1.88 GiB`**
- Reference config saved to [basalt_ad107.example.json](../basalt_ad107.example.json).

---

## 6. Live End-to-End OpenAI API Smoke Tests (`http://127.0.0.1:8080/v1`)

Measured live through [chat_qwen4.py](../chat_qwen4.py) streaming SSE from `ad107_forge.py serve`:

| Test | Mode | Prompt Summary | TTFT | Output Tokens | Live Decode | Server Telemetry | Quality Check |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Test 1 (Coding)** | `/mode fast` | Strict TypeScript O(1) generic `LRUCache<K, V>` with TTL eviction | `1,808 ms` | `760` | **`44.4 tok/s`** | `acc=66%`, `dl=3.5`, `hit=53.3%`, `pcie=9.2%`, `ssd=10.8%`, `end=stop` | **PASS** — clean generics, O(1) `Map`, lazy TTL, zero loops |
| **Test 2 (Reasoning)** | `/mode code` (`<think>`) | Two-train meeting time & distance (`08:15 @ 84 km/h` vs. `09:00 @ 96 km/h`, `315 km`) + sum verification | `2,169 ms` | `1,024` | **`61.0 tok/s`** | `acc=80%`, `dl=4.9`, `hit=61.2%`, `pcie=9.6%`, `ssd=6.1%` | **PASS** — exact `10:24`, `180.6 km`, verified `180.6 + 134.4 = 315.0 km`, `<think>` cleanly separated, zero repetition collapse |

### Post-Fix 8-Turn Continuous Stress Test (`patches/0002-win32-wddm-deadlock-fix.patch`, `--vram-reserve-mib 512`, `max_tokens=2048`)

Verified after fixing all three Windows WDDM spin-graph deadlock sites (`qfn_solo.cpp` `taps_hook_`, `batch.cpp`/`tiers.cpp` `ba_thr` adaptive copies, and `execution.cpp` `early_sample`) — **8/8 turns, 1,178 tokens in 46 s total (including model load), 0 stalls, 0 restarts**:

| Turn | Mode | Prompt | TTFT | Output Tokens | Live Decode | Server Telemetry |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | `/mode code` | `"Test. Hello Qwen!"` | `659 ms` | `137` | **`39.9 tok/s`** | `acc=47%`, `dl=2.6`, `hit=71.8%`, `ssd=6.1%` |
| **2** | `/mode code` | `"hi"` | **`357 ms`** | `43` | **`104.8 tok/s`** | `acc=97%`, `dl=5.4`, **`hit=87.9%`**, **`ssd=1.8%`** |
| **3** | `/mode code` | `"What is 2 + 2?"` | `443 ms` | `83` | **`50.5 tok/s`** | `acc=56%`, `dl=3.0`, `hit=77.9%`, `ssd=3.4%` |
| **4** | `/mode fast` | `"hello"` | **`331 ms`** | `9` | `32.8 tok/s` | `acc=23%`, `dl=1.5`, `hit=85.2%`, `ssd=2.0%` |
| **5** | `/mode code` | Explain spinlock (2 sentences) | `538 ms` | `200` | **`46.3 tok/s`** | `acc=59%`, `dl=2.4`, `hit=75.9%`, `ssd=3.1%` |
| **6** | `/mode fast` | 10-line Python binary search | `621 ms` | `250` | **`53.2 tok/s`** | `acc=72%`, `dl=4.5`, `hit=61.7%`, `ssd=8.8%` |
| **7** | `/mode code` | Train 90 km/h for 40 min | `672 ms` | `167` | **`59.7 tok/s`** | `acc=70%`, `dl=4.2`, `hit=70.1%`, `ssd=5.0%` |
| **8** | `/mode fast` | 3 tips for low-VRAM CUDA | `589 ms` | `289` | **`44.5 tok/s`** | `acc=57%`, `dl=2.6`, `hit=71.8%`, `ssd=4.0%` |

---

## 7. Capability Benchmarks — IFEval (541 Prompts)

Run the stock IFEval task from the repo root in PowerShell. Set up the isolated environment before loading the model to keep package installation out of the server's RAM budget. The runner also bootstraps `.venv-eval` if needed, and writes each attempt to a separate UTC-stamped directory.

```powershell
py -3.12 -m venv .venv-eval
.\.venv-eval\Scripts\python.exe -m pip install 'lm_eval[api,ifeval]==0.4.13'
.\qwen4.ps1 start
.\scripts\run_ifeval.ps1 -Limit 5
.\scripts\run_ifeval.ps1
```

- **Model and engine:** `Qwen4-35B-A3B UD-IQ2_S + Q8_0 Engram` at `http://127.0.0.1:8080/v1`; `UD-IQ2_S` backbone, NVMe `Q8_0` Engram and DFlash2 (`spec=8`). Basalt-Ada checkout `4ba72801` includes the WDDM fix on top of the tuned `9a751b24` commit. Live settings: `k8v4` KV, 16,384-token maximum context, single slot, 256 MiB checkpoint pool, 512 MiB VRAM reserve, 768 MiB RAM reserve, `--compact-ram-floor`, and the read-only baseline expert profile. The exact executable SHA-256 is in the run's `summary.json`.
- **Harness and data:** `lm-eval[api,ifeval]==0.4.13` on native Windows 11 build `26300` with Python `3.12.10`, `local-chat-completions`, stock zero-shot scorer and all 541 rows of [Google IFEval `train`](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84). One original user prompt per request, `batch_size=1`, `num_concurrent=1`, `temperature=0.0`, API seed `42`, `max_tokens=2048`.
- **Thinking:** The default API probe returned reasoning in `reasoning_content`. The benchmark explicitly sent `enable_thinking: false` and scored `message.content` verbatim. The runner checks for thinking leakage and verifies that the saved grading input matches the raw API content.
- **Artifacts and guard:** `eval_results/ifeval_smoke/` and `eval_results/ifeval/` retain API replies, scorer samples and result JSON, configuration, server and harness logs, and physical RAM/paging telemetry. The client checks available RAM every 0.5 seconds and aborts below 1.20 GiB.

**Smoke gate:** `eval_results/ifeval_smoke/20261210T045608.094864Z` retained all four scorer metrics and five complete replies. All five were inspected: five HTTP 200s, five `stop` finishes, zero thinking leakage and zero repetition loops. The run took 70.53 s with 1.761 GiB minimum free RAM.

On this machine, the server initially left too little headroom. For the accepted smoke gate and full run, startup temporarily held up to 3 GiB through Basalt's automatic expert RAM top-up, then released it before scoring. The engine flags were unchanged; the resulting startup reported 6.1 GiB of experts on SSD. Startup and guard traces are saved in `eval_results/ifeval_preflight/`.

### Full run results

Completed all **541 prompts / 834 instructions** on the RTX 4050 Laptop GPU (6 GiB), Core i5-13420H, and 16 GB single-channel DDR5. Raw artifacts: `eval_results/ifeval/20261210T045753.892080Z/`. The saved scores were independently tallied from the per-sample grading flags.

| IFEval metric | Passed / total | Accuracy |
| :--- | ---: | ---: |
| `prompt_level_strict_acc` | 442 / 541 | **81.70%** |
| `inst_level_strict_acc` | 727 / 834 | **87.17%** |
| `prompt_level_loose_acc` | 454 / 541 | **83.92%** |
| `inst_level_loose_acc` | 741 / 834 | **88.85%** |

- **Runtime:** 1 h 44 min 38 s (6,278.34 s); **39.87 tok/s** arithmetic mean of the 541 per-request server decode rates.
- **RAM and paging:** 1.739 GiB minimum available physical RAM. Pagefile usage stayed between 1.385% and 1.575%; the median page-out rate was zero and page-outs appeared in at most three consecutive half-second samples. No sustained swap thrashing was observed.
- **Reply integrity:** 541 HTTP 200s, 534 normal stops, seven replies at the 2,048-token cap, and zero thinking leakage. All scored responses matched the raw final API content.

### Failure audit

- **Strong formatting:** Wrapped titles passed 37/37, required endings 26/26, and JSON 16/17 under strict scoring. The JSON miss (key `1075`) was a valid JSON object followed by prose and a follow-up question.
- **Exact counts and grouping:** Letter frequency (20/33 strict) and sentence counts (40/52) were weaker. Key `1879` produced 45 sentences and 635 words against at least 60 sentences and fewer than 600 words. Key `2943` satisfied the lowercase and keyword requirements but omitted the `***` dividers.
- **Keyword misses and truncation:** An answer used a forbidden word four times while explaining that it should be avoided (`1675`), and another used “peace” nine times against a minimum of ten (`1203`). Seven replies hit the token ceiling; two failed both prompt scores, including the answer cut off before its required postscript (`2273`).
- **Scorer integrity:** Nine failed samples were reviewed, with no harness or thinking-leakage failure. Key `1174` has a source-label discrepancy: the prompt says “at least six” occurrences of `o`, while its scorer metadata says “less than six.” The stock grade was preserved; the answer also independently exceeded the sentence limit. These results characterize this pack; there was no higher-precision comparison to isolate the effect of quantization.
