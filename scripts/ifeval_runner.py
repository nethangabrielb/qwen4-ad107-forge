"""Run the stock lm-eval IFEval task, retaining the API exchange and Windows telemetry."""

import argparse
import csv
import ctypes as ct
from ctypes import wintypes as win
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import msvcrt
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parent.parent
SERVER_URL = "http://127.0.0.1:8080"
CHAT_URL = SERVER_URL + "/v1/chat/completions"
MODEL = "Qwen4-35B-A3B UD-IQ2_S + Q8_0 Engram"
DATASET = "google/IFEval"
REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
FULL_COUNT = 541
SEED = 42
MAX_TOKENS = 2048
MIN_FREE_GIB = 1.20
SAMPLE_SECONDS = 0.5
METRICS = (
    "prompt_level_strict_acc",
    "inst_level_strict_acc",
    "prompt_level_loose_acc",
    "inst_level_loose_acc",
)
THINK_TAG = re.compile(r"</?think\s*>", re.IGNORECASE)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def final_choice(completion):
    choice, = completion["choices"]
    message = choice["message"]
    answer = message["content"]
    if not isinstance(answer, str) or message.get("reasoning_content") or THINK_TAG.search(answer):
        raise RuntimeError(f"Missing final content or thinking leakage in API response {completion.get('id')}.")
    return choice


class MemoryStatus(ct.Structure):
    _fields_ = [
        ("length", win.DWORD),
        ("memory_load", win.DWORD),
        ("total_phys", ct.c_uint64),
        ("avail_phys", ct.c_uint64),
        ("total_page_file", ct.c_uint64),
        ("avail_page_file", ct.c_uint64),
        ("total_virtual", ct.c_uint64),
        ("avail_virtual", ct.c_uint64),
        ("avail_extended_virtual", ct.c_uint64),
    ]


def free_physical_gib():
    status = MemoryStatus()
    status.length = ct.sizeof(status)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
        raise ct.WinError()
    return status.avail_phys / 2**30


class PdhDoubleValue(ct.Structure):
    _fields_ = [("status", win.DWORD), ("value", ct.c_double)]


class PagingCounters:
    paths = {
        "pagefile_usage_percent": r"\Paging File(_Total)\% Usage",
        "pages_out_per_sec": r"\Memory\Pages Output/sec",
        "page_reads_per_sec": r"\Memory\Page Reads/sec",
    }

    def __enter__(self):
        self.pdh = ct.WinDLL("pdh")
        self.query = win.HANDLE()
        self.counters = {}
        if self.pdh.PdhOpenQueryW(None, ct.c_size_t(0), ct.byref(self.query)) == 0:
            for name, path in self.paths.items():
                counter = win.HANDLE()
                if self.pdh.PdhAddEnglishCounterW(
                    self.query, ct.c_wchar_p(path), ct.c_size_t(0), ct.byref(counter)
                ) == 0:
                    self.counters[name] = counter
        return self

    def sample(self):
        values = dict.fromkeys(self.paths)
        if self.query and self.pdh.PdhCollectQueryData(self.query) == 0:
            for name, counter in self.counters.items():
                result = PdhDoubleValue()
                if self.pdh.PdhGetFormattedCounterValue(
                    counter, win.DWORD(0x200), None, ct.byref(result)  # PDH_FMT_DOUBLE
                ) == 0 and result.status in (0, 1):
                    values[name] = result.value
        return values

    def __exit__(self, *_):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)


class LowRamAbort(RuntimeError):
    """The worker must stop to preserve the machine's physical RAM floor."""


def fetch_server_state(directory):
    opener = build_opener(ProxyHandler({}))
    state = {}
    for name, path in (("models", "/v1/models"), ("health", "/health"), ("slots", "/slots")):
        with opener.open(SERVER_URL + path, timeout=5) as response:
            raw = response.read()
        (directory / f"{name}.json").write_bytes(raw)
        state[name] = json.loads(raw)
    models = [model["id"] for model in state["models"]["data"]]
    if MODEL not in models or state["health"].get("model") != MODEL:
        raise RuntimeError(f"Unexpected server model: {models}")
    if not state["health"].get("loaded") or state["health"].get("max_context") != 16384:
        raise RuntimeError("The model must be loaded with a 16,384-token context.")
    if len(state["slots"]) != 1 or state["slots"][0].get("is_processing"):
        raise RuntimeError("The server must have one idle inference slot.")


def run_worker(directory):
    from unittest.mock import patch

    import datasets
    import requests
    from lm_eval.__main__ import cli_evaluate
    from lm_eval import tasks

    load_dataset = datasets.load_dataset
    send = requests.Session.send

    class IFEvalTaskManager(tasks.TaskManager):
        def __init__(self, *, metadata=None, include_path=None):
            # Discover only the shipped IFEval YAML. The stock CLI would scan every suite.
            super().__init__(
                include_defaults=False, include_path=Path(tasks.__file__).parent / "ifeval",
                metadata=metadata,
            )

    def load_pinned_dataset(path, *args, **kwargs):
        if path != DATASET:
            raise RuntimeError(f"Unexpected evaluation dataset: {path}")
        dataset = load_dataset(path, *args, **{**kwargs, "revision": REVISION})
        if len(dataset["train"]) != FULL_COUNT:
            raise RuntimeError(f"Expected {FULL_COUNT} IFEval rows, got {len(dataset['train'])}.")
        save_json(directory / "dataset.json", {
            "repo": DATASET, "revision": REVISION, "split": "train", "rows": FULL_COUNT,
            "fingerprint": dataset["train"]._fingerprint,
        })
        return dataset

    with (directory / "api.jsonl").open("x", encoding="utf-8", buffering=1) as raw_log:
        def capture_response(session, request, **kwargs):
            if request.method != "POST" or request.url != CHAT_URL:
                return send(session, request, **kwargs)

            start = time.monotonic()
            payload = json.loads(request.body)
            messages = payload["messages"]
            if (
                len(messages) != 1 or messages[0]["role"] != "user"
                or payload["model"] != MODEL or payload["seed"] != SEED
                or payload["temperature"] != 0.0 or payload["max_tokens"] != MAX_TOKENS
                or payload.get("enable_thinking") is not False or payload.get("stream")
            ):
                raise RuntimeError(f"Unexpected inference payload: {payload}")

            exchange = {"request": payload}
            try:
                response = send(session, request, **kwargs)
                exchange["http_status"] = response.status_code
                response.encoding = "utf-8"
                exchange["response_body"] = response.text
                response.raise_for_status()
                final_choice(response.json())
                return response
            except requests.RequestException as error:
                exchange["error"] = str(error)
                raise
            finally:
                exchange["elapsed_seconds"] = time.monotonic() - start
                raw_log.write(json.dumps(exchange, ensure_ascii=False) + "\n")

        sys.argv = ["lm-eval", "run", "--config", str(directory / "config.json")]
        with (
            patch.object(tasks, "TaskManager", IFEvalTaskManager),
            patch.object(datasets, "load_dataset", load_pinned_dataset),
            patch.object(requests.Session, "send", capture_response),
        ):
            cli_evaluate()


def validate_results(directory, expected, smoke):
    exchanges = read_jsonl(directory / "api.jsonl")
    sample_path, = (directory / "scores").rglob("*samples_ifeval*.jsonl")
    results_path, = (directory / "scores").rglob("*results*.json")
    samples = read_jsonl(sample_path)
    if len(exchanges) != expected or len(samples) != expected:
        raise RuntimeError(f"Expected {expected} samples, got {len(exchanges)} API exchanges and {len(samples)} scores.")
    if len({sample["doc"]["key"] for sample in samples}) != expected:
        raise RuntimeError("Duplicate IFEval documents in scorer output.")

    api_by_prompt = {}
    for exchange in exchanges:
        if exchange.get("http_status") != 200:
            raise RuntimeError(f"API error in api.jsonl: {exchange.get('http_status')}")
        prompt = exchange["request"]["messages"][0]["content"]
        api_by_prompt[prompt] = json.loads(exchange["response_body"])
    if len(api_by_prompt) != expected:
        raise RuntimeError("Duplicate prompt in the inference transcript.")

    finish_reasons = {}
    for sample in samples:
        doc = sample["doc"]
        choice = final_choice(api_by_prompt[doc["prompt"]])
        answer = choice["message"]["content"]
        if sample["filtered_resps"] != [answer]:
            raise RuntimeError(f"The scored response differs from the API content for IFEval key {doc['key']}.")
        finish = choice["finish_reason"]
        finish_reasons[finish] = finish_reasons.get(finish, 0) + 1
        if smoke and (finish != "stop" or not answer.strip()):
            raise RuntimeError(f"Smoke response {doc['key']} was empty or ended with {finish}.")

    scores = json.loads(results_path.read_text(encoding="utf-8"))["results"]["ifeval"]
    return {
        "prompts": len(samples),
        "finish_reasons": finish_reasons,
        "metrics": {metric: scores[f"{metric},none"] for metric in METRICS},
        "samples_jsonl": str(sample_path.relative_to(directory)),
        "results_json": str(results_path.relative_to(directory)),
    }


def run_benchmark(directory, limit):
    config = {
        "model": "local-chat-completions",
        "model_args": {
            "model": MODEL, "base_url": CHAT_URL, "num_concurrent": 1, "seed": SEED,
            "max_length": 16384, "max_retries": 1, "timeout": 300,
        },
        "tasks": ["ifeval"],
        "apply_chat_template": True,
        "num_fewshot": 0,
        "batch_size": 1,
        "seed": [SEED] * 4,
        "gen_kwargs": {"temperature": 0.0, "max_tokens": MAX_TOKENS, "enable_thinking": False},
        "log_samples": True,
        "output_path": str(directory / "scores"),
    }
    if limit is not None:
        config["limit"] = limit
    save_json(directory / "config.json", config)
    fetch_server_state(directory)

    server_log = ROOT / "qwen4_server.log"
    log_offset = server_log.stat().st_size if server_log.is_file() else None
    checkout = subprocess.run(
        ["git", "-C", str(ROOT / "Basalt-Ada"), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    engine = ROOT / "Basalt-Ada" / "bin" / "basalt.exe"
    with engine.open("rb") as stream:
        engine_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {
        "harness": "lm-eval",
        "harness_version": version("lm_eval"),
        "python_version": sys.version.split()[0],
        "engine_checkout_commit": checkout.stdout.strip() or None,
        "engine_executable_sha256": engine_hash,
        "ram_abort_threshold_gib": MIN_FREE_GIB,
        "ram_sample_interval_seconds": SAMPLE_SECONDS,
        "status": "failed",
    }
    print(f"IFEval artifacts: {directory}", flush=True)
    start = time.monotonic()
    samples = []
    try:
        with (directory / "harness.log").open("x", encoding="utf-8") as harness_log, (
            directory / "memory.csv"
        ).open("x", encoding="utf-8", newline="", buffering=1) as memory_log, PagingCounters() as paging:
            writer = csv.DictWriter(memory_log, ["elapsed_seconds", "free_gib", *paging.paths])
            writer.writeheader()

            def sample_memory():
                row = {
                    "elapsed_seconds": time.monotonic() - start,
                    "free_gib": free_physical_gib(),
                    **paging.sample(),
                }
                writer.writerow(row)
                samples.append(row)
                if row["free_gib"] < MIN_FREE_GIB:
                    summary["status"] = "aborted_low_ram"
                    raise LowRamAbort(f"Free RAM {row['free_gib']:.3f} GiB fell below {MIN_FREE_GIB:.2f} GiB.")

            sample_memory()
            worker = subprocess.Popen(
                [sys.executable, "-u", "-X", "utf8", __file__, "--worker", str(directory)],
                cwd=ROOT, stdout=harness_log, stderr=subprocess.STDOUT,
            )
            try:
                while True:
                    try:
                        exit_code = worker.wait(timeout=SAMPLE_SECONDS)
                    except subprocess.TimeoutExpired:
                        sample_memory()
                    else:
                        sample_memory()
                        break
            finally:
                if worker.poll() is None:
                    # Windows venv python.exe launches the backing interpreter as a child.
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(worker.pid)], check=True)
                    worker.wait()
            if exit_code != 0:
                raise RuntimeError(f"lm-eval exited {exit_code}; see {directory / 'harness.log'}.")
        summary.update(validate_results(directory, limit or FULL_COUNT, smoke=limit == 5))
        summary["status"] = "complete"
    finally:
        summary["wall_seconds"] = time.monotonic() - start
        summary["min_free_ram_gib"] = min((row["free_gib"] for row in samples), default=None)
        for name in PagingCounters.paths:
            values = [row[name] for row in samples if row[name] is not None]
            summary[name] = {
                "samples": len(values), "min": min(values, default=None),
                "max": max(values, default=None), "median": statistics.median(values) if values else None,
                "nonzero_samples": sum(value > 0 for value in values),
            }
        if log_offset is not None:
            with server_log.open("rb") as stream:
                stream.seek(log_offset)
                log = stream.read()
            (directory / "server.log").write_bytes(log)
            rates = re.findall(rb"\[server\] s1 done\s+pp=.*?\btg=\d+\s+([\d.]+)t/s", log)
            summary["server_decode_samples"] = len(rates)
            summary["mean_server_decode_tok_s"] = (
                statistics.mean(map(float, rates)) if len(rates) == summary.get("prompts") else None
            )
        save_json(directory / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, FULL_COUNT + 1), metavar=f"1..{FULL_COUNT}")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker)
        return

    results = ROOT / "eval_results"
    results.mkdir(exist_ok=True)
    with (results / "ifeval.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise SystemExit("Another IFEval run already holds the local evaluation lock.") from error
        suffix = "" if args.limit is None else ("_smoke" if args.limit == 5 else f"_limit_{args.limit}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        directory = results / f"ifeval{suffix}" / stamp
        directory.mkdir(parents=True)
        run_benchmark(directory, args.limit)


if __name__ == "__main__":
    try:
        main()
    except LowRamAbort as error:
        raise SystemExit(str(error)) from None
