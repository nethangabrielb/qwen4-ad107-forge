#!/usr/bin/env python3
"""
chat_qwen4.py — Streaming terminal chat client for local Qwen4-35B-A3B OpenAI-compatible server.

Python 3.10+ standard library only.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "basalt_ad107.json"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"

# ANSI helpers (enabled on Windows 10/11 VT terminals)
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BOLD = "\033[1m"
RESET = "\033[0m"


def enable_windows_ansi() -> None:
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        except Exception:
            pass


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    ]


def print_status(base_url: str) -> None:
    gib = float(1 << 30)
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    pi = PERFORMANCE_INFORMATION()
    pi.cb = ctypes.sizeof(pi)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)

    vram_str = "unknown"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=4,
        ).strip().splitlines()[0]
        used, total, free, temp = [p.strip() for p in out.split(",")]
        vram_str = f"{used}/{total} MiB used ({free} MiB free, {temp} C)"
    except Exception:
        pass

    server_str = "OFFLINE"
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            mids = [m.get("id", "?") for m in data.get("data", [])]
            server_str = f"ONLINE ({', '.join(mids) or 'ready'})"
    except Exception as e:
        server_str = f"OFFLINE ({e})"

    print(f"{CYAN}=== System & Server Status ==={RESET}")
    print(f"  Server : {server_str} @ {base_url}")
    print(f"  VRAM   : {vram_str}")
    print(f"  RAM    : {ms.ullAvailPhys / gib:.2f} GiB free / {ms.ullTotalPhys / gib:.2f} GiB total ({ms.dwMemoryLoad}% load)")
    print(f"  Commit : {(pi.CommitTotal * pi.PageSize) / gib:.2f} GiB / {(pi.CommitLimit * pi.PageSize) / gib:.2f} GiB limit")


def detect_iq2_xxs() -> bool:
    if CONFIG_PATH.is_file():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            blob = (cfg.get("quant_tag", "") + " " + cfg.get("model", "")).upper()
            return "IQ2_XXS" in blob
        except Exception:
            pass
    return False


def get_model_id(base_url: str) -> str:
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data", [])
            if items:
                return items[0]["id"]
    except Exception:
        pass
    return "qwen4"


def stream_turn(
    base_url: str,
    model_id: str,
    messages: list[dict],
    mode: str,
    iq2_xxs_guard: bool,
    max_tokens: int = 2048,
) -> tuple[str, dict]:
    if mode == "code":
        params = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
        }
    else:  # fast (non-thinking)
        params = {
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "presence_penalty": 1.5,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    if iq2_xxs_guard:
        params["min_p"] = 0.01
        params["presence_penalty"] = max(float(params.get("presence_penalty", 0.0)), 1.5)

    payload = {
        "model": model_id,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "stream_options": {"include_usage": True},
        **params,
    }

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: float | None = None
    chunks_seen = 0
    usage_completion_tokens = 0
    full_answer: list[str] = []
    full_think: list[str] = []

    in_think = False
    think_header_printed = False
    answer_header_printed = False
    pending_tag = ""

    def emit_text(text: str, is_reasoning_field: bool = False) -> None:
        nonlocal in_think, think_header_printed, answer_header_printed, pending_tag
        if is_reasoning_field:
            if not think_header_printed:
                sys.stdout.write(f"\n{DIM}[Thinking]{RESET}\n{DIM}")
                think_header_printed = True
            full_think.append(text)
            sys.stdout.write(text)
            sys.stdout.flush()
            return

        buf = pending_tag + text
        pending_tag = ""
        while buf:
            if not in_think:
                idx = buf.find("<think>")
                if idx != -1:
                    before = buf[:idx]
                    if before:
                        if think_header_printed and not answer_header_printed:
                            sys.stdout.write(f"{RESET}\n\n{BOLD}[Answer]{RESET}\n")
                            answer_header_printed = True
                        full_answer.append(before)
                        sys.stdout.write(before)
                    in_think = True
                    if not think_header_printed:
                        sys.stdout.write(f"\n{DIM}[Thinking]{RESET}\n{DIM}")
                        think_header_printed = True
                    buf = buf[idx + len("<think>"):]
                    continue
                # Check partial '<think>' prefix at tail
                for k in range(min(len("<think>") - 1, len(buf)), 0, -1):
                    if "<think>".startswith(buf[-k:]):
                        pending_tag = buf[-k:]
                        buf = buf[:-k]
                        break
                if buf:
                    if think_header_printed and not answer_header_printed:
                        sys.stdout.write(f"{RESET}\n\n{BOLD}[Answer]{RESET}\n")
                        answer_header_printed = True
                    elif not answer_header_printed and not think_header_printed:
                        sys.stdout.write("\n")
                        answer_header_printed = True
                    full_answer.append(buf)
                    sys.stdout.write(buf)
                break
            else:
                idx = buf.find("</think>")
                if idx != -1:
                    part = buf[:idx]
                    if part:
                        full_think.append(part)
                        sys.stdout.write(part)
                    in_think = False
                    sys.stdout.write(RESET)
                    buf = buf[idx + len("</think>"):].lstrip("\n")
                    continue
                for k in range(min(len("</think>") - 1, len(buf)), 0, -1):
                    if "</think>".startswith(buf[-k:]):
                        pending_tag = buf[-k:]
                        buf = buf[:-k]
                        break
                if buf:
                    full_think.append(buf)
                    sys.stdout.write(buf)
                break
        sys.stdout.flush()

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_completion_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_seen += 1
                    emit_text(rc, is_reasoning_field=True)
                content = delta.get("content")
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_seen += 1
                    emit_text(content, is_reasoning_field=False)
    except urllib.error.URLError as e:
        print(f"\n{YELLOW}[Connection Error] {e}{RESET}", file=sys.stderr)
        return "", {"ok": False, "error": str(e)}

    if pending_tag:
        sys.stdout.write(pending_tag)
        if not in_think:
            full_answer.append(pending_tag)
    if in_think:
        sys.stdout.write(RESET)
    sys.stdout.write("\n")
    sys.stdout.flush()

    t_end = time.perf_counter()
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else (t_end - t0) * 1000.0
    decode_s = max(1e-6, (t_end - (t_first or t0)))
    out_tokens = usage_completion_tokens if usage_completion_tokens > 0 else chunks_seen
    tok_s = out_tokens / decode_s if out_tokens > 0 else 0.0

    print(
        f"{GREEN}[TTFT: {ttft_ms:.0f} ms | Tokens: {out_tokens} | Decode: {tok_s:.1f} tok/s | Mode: {mode}]{RESET}\n"
    )
    return "".join(full_answer).strip(), {
        "ok": True,
        "ttft_ms": round(ttft_ms, 1),
        "tokens": out_tokens,
        "tok_s": round(tok_s, 2),
        "think_chars": sum(len(x) for x in full_think),
        "answer_chars": sum(len(x) for x in full_answer),
    }


def main() -> int:
    enable_windows_ansi()
    ap = argparse.ArgumentParser(description="Interactive streaming chat UI for local Qwen4-35B-A3B")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--mode", choices=("code", "fast"), default="code")
    ap.add_argument("--once", default=None, help="Run a single non-interactive prompt and exit")
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    mode = args.mode
    iq2_xxs = detect_iq2_xxs()
    model_id = get_model_id(base_url)

    if args.once is not None:
        _, stats = stream_turn(
            base_url,
            model_id,
            [{"role": "user", "content": args.once}],
            mode,
            iq2_xxs,
            max_tokens=args.max_tokens,
        )
        return 0 if stats.get("ok") else 1

    print(f"{BOLD}{CYAN}Qwen4-35B-A3B AD107 Local Chat{RESET} ({model_id} @ {base_url})")
    print(f"Mode: {BOLD}{mode}{RESET} | Anti-loop IQ2_XXS guard: {'ON' if iq2_xxs else 'OFF (UD-IQ2_S active)'}")
    print("Commands: /mode code | /mode fast | /bench | /status | /reset | /exit\n")

    history: list[dict] = []
    while True:
        try:
            user_input = input(f"{CYAN}you ({mode})> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/reset":
            history.clear()
            print(f"{YELLOW}Conversation history cleared.{RESET}\n")
            continue
        if user_input == "/status":
            print_status(base_url)
            print()
            continue
        if user_input.startswith("/mode"):
            parts = user_input.split()
            if len(parts) == 2 and parts[1] in ("code", "fast"):
                mode = parts[1]
                print(f"{YELLOW}Switched to /mode {mode}.{RESET}\n")
            else:
                print(f"{YELLOW}Usage: /mode code | /mode fast (current: {mode}){RESET}\n")
            continue
        if user_input == "/bench":
            bench_prompt = (
                "Write a clean, concise Python 3.12 implementation of a thread-safe token bucket rate limiter "
                "using only the standard library, with brief usage example."
            )
            print(f"{YELLOW}[Running live /bench in mode={mode}...]{RESET}")
            stream_turn(base_url, model_id, [{"role": "user", "content": bench_prompt}], mode, iq2_xxs, max_tokens=512)
            continue

        history.append({"role": "user", "content": user_input})
        answer, stats = stream_turn(base_url, model_id, history, mode, iq2_xxs, max_tokens=args.max_tokens)
        if stats.get("ok") and answer:
            history.append({"role": "assistant", "content": answer})
    return 0


if __name__ == "__main__":
    sys.exit(main())
