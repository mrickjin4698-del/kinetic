"""Measure a stored tool round with a stable or changing instructions prefix."""

import argparse
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time


TIMING = "kinetic: responses_timing "
TOOL = {
    "type": "function",
    "name": "read_gauge",
    "description": "Read the verification code from the selected gauge.",
    "parameters": {
        "type": "object",
        "properties": {"gauge": {"type": "string", "enum": ["east"]}},
        "required": ["gauge"],
        "additionalProperties": False,
    },
}
CODE = "COBALT-04-VIOLET"
RECORDS = "\n".join(
    f"Catalog record {i:02}: Bay {i % 7}, calibration completed, reference instrument archived."
    for i in range(60)
)


def request(port, route, body=None, timeout=30):
    payload = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
    start = time.perf_counter()
    first = None
    with closing(HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        connection.request("POST" if payload is not None else "GET", route, payload, headers)
        reply = connection.getresponse()
        if reply.getheader("Content-Type", "").startswith("text/event-stream"):
            for line in reply:
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    if first is None and event["type"] == "response.output_text.delta":
                        first = (time.perf_counter() - start) * 1000
                    if event["type"] in {"response.completed", "response.incomplete", "response.failed"}:
                        return reply.status, event["response"], first, (time.perf_counter() - start) * 1000
            raise RuntimeError("event stream ended without a Responses terminal event")
        data = json.load(reply)
        return reply.status, data, None, (time.perf_counter() - start) * 1000


@contextmanager
def server(args, out, *, parallel=1, rad1=False, cache_spacing=None):
    off = "zero-wait" if rad1 else "rad1,zero-wait"
    command = [
        str(args.binary.resolve()), "serve", str(args.model.resolve()), "--host", "127.0.0.1",
        "--port", "0", "--parallel", str(parallel), "--device", args.device, "--threads", str(args.threads),
        "--ctx-size", "16384", "--cache-dir", str(out / "warm-cache"),
        "--responses-store", str(out / "responses.sqlite3"), "--off", off,
    ]
    if args.timing:
        command.append("--responses-timing")
    if cache_spacing is not None:
        command.extend(["--cache-spacing", str(cache_spacing)])
    log_file = out / "server.log"
    with log_file.open("wb") as log:
        process = subprocess.Popen(command, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            until = time.monotonic() + 60
            while time.monotonic() < until and process.poll() is None:
                match = re.search(r"http://127\.0\.0\.1:(\d+)/v1", log_file.read_text(encoding="utf-8"))
                if match is not None:
                    port = int(match[1])
                    try:
                        status, _, _, _ = request(port, "/v1/health", timeout=2)
                        if status == 200:
                            break
                    except OSError:
                        pass
                time.sleep(.08)
            else:
                raise RuntimeError(f"Kinetic did not become ready. See {log_file}")
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)


def trial(port, label, number):
    # The short run identifier prevents caching across independent trials.
    # Both requests within a trial have exactly the same identifier.
    fixed = f"Fixture {number:04d}. Follow the current user's tool request. "
    initial = fixed + "Generation 1 of 8. "
    following = fixed + ("Generation 2 of 8. " if label == "changing" else "Generation 1 of 8. ")
    tail = "After reading a verification code from the tool result, reply with that exact code alone."
    common = {"temperature": 0, "max_output_tokens": 96, "reasoning": {"effort": "none"},
              "tools": [TOOL], "parallel_tool_calls": False, "stream": True, "store": True}
    status, parent, _, _ = request(port, "/v1/responses", {
        **common, "instructions": initial + tail,
        "tool_choice": {"type": "function", "name": TOOL["name"]},
        "input": [{"role": "user", "content": RECORDS + "\nRead gauge east with the tool and copy its code."}],
    })
    calls = [item for item in parent.get("output", []) if item["type"] == "function_call"]
    assert status == 200 and parent["status"] == "completed" and len(calls) == 1, parent
    call = calls[0]
    assert call["name"] == TOOL["name"] and json.loads(call["arguments"]) == {"gauge": "east"}, call
    status, child, first, elapsed = request(port, "/v1/responses", {
        **common, "instructions": following + tail, "previous_response_id": parent["id"],
        "input": [{"type": "function_call_output", "call_id": call["call_id"],
                   "output": json.dumps({"verification_code": CODE})}],
    })
    answer = "".join(part["text"] for item in child.get("output", []) if item["type"] == "message"
                     for part in item["content"] if part["type"] == "output_text")
    assert status == 200 and child["status"] == "completed" and answer.strip() == CODE, child
    assert child["previous_response_id"] == parent["id"] and first is not None, child
    return {"mode": label, "parent": parent["id"], "response": child["id"], "first_text_ms": first,
            "elapsed_ms": elapsed, "input_tokens": child["usage"]["input_tokens"],
            "cached_tokens": child["usage"]["input_tokens_details"]["cached_tokens"]}


def series(values):
    order = sorted(values)
    return {"n": len(order), "median": statistics.median(order), "p95": order[math.ceil(.95 * len(order)) - 1]}


def read_timings(log, expected):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        # The server logs after sending the terminal event. Keep it alive
        # until the matching lines are complete.
        lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
        timings = {}
        for line in lines:
            if line.startswith(TIMING) and line.endswith("\n"):
                row = json.loads(line.removeprefix(TIMING))
                timings[row["response_id"]] = row
        if expected <= timings.keys():
            return timings
        time.sleep(.025)
    raise TimeoutError("Responses timing records were not flushed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--threads", default=12, type=int)
    cli.add_argument("--pairs", default=12, type=int)
    cli.add_argument("--warmup-pairs", default=2, type=int)
    cli.add_argument("--timing", action="store_true")
    args = cli.parse_args()
    if args.pairs < 1 or args.warmup_pairs < 0:
        cli.error("the paired sample count must be positive and warmups must be nonnegative")
    out = args.out.resolve()
    out.mkdir()
    samples = []
    with server(args, out) as port:
        for pair in range(args.warmup_pairs + args.pairs):
            modes = ("changing", "stable") if pair % 2 == 0 else ("stable", "changing")
            for index, mode in enumerate(modes):
                sample = trial(port, mode, pair * 2 + index)
                if pair >= args.warmup_pairs:
                    samples.append(sample)
        if args.timing:
            expected = {row[key] for row in samples for key in ("parent", "response")}
            timings = read_timings(out / "server.log", expected)
    if args.timing:
        for row in samples:
            trace = timings[row["response"]]
            assert trace["cached_tokens"] == row["cached_tokens"] and trace["prompt_tokens"] == row["input_tokens"]
            assert trace["continued"] and trace["terminal_sent"] and trace["ms"]["persist"] is not None
            assert timings[row["parent"]]["first_output"]["kind"] == "tool"
            row["server"] = trace
    summary = {}
    for mode in ("changing", "stable"):
        selected = [row for row in samples if row["mode"] == mode]
        summary[mode] = {key: series([row[key] for row in selected])
                         for key in ("input_tokens", "cached_tokens", "first_text_ms", "elapsed_ms")}
        if args.timing:
            summary[mode]["server_ms"] = {key: series(values)
                for key in selected[0]["server"]["ms"]
                if (values := [row["server"]["ms"][key] for row in selected if row["server"]["ms"][key] is not None])}
    (out / "report.json").write_text(json.dumps({"summary": summary, "samples": samples}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
