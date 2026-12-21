"""Prefix-windows general-preset A/B on Colab L4 (run AFTER cierre_full_l4.py).

Reuses /content/tintero (build + Qwen4 IQ3 model) left by the cierre script;
clones/builds/downloads only if missing. Before = shipped general preset
docs/qwen4/native-iq3-xxs.json env as-is; after = same env + PREFIX_WINDOWS=3
+ PREFIX_BRANCH=1 + PREFIX_SPREAD=1 (fork PR #4). Cells, each a fresh bench
process (reference + MTP steps4, temp 0, seed 42, --prefix):
  workspace 16384 and 130048 (5 revisions, edits at 10/50/90% + return)
  append-only 32768 -> +256 -> +512 tokens (capture cost + turn reuse)
  exact-repeat edit 32768 repeat 2
Host RAM (sum RSS of engine+bench) and VRAM peaks sampled per cell.
Prints PREFIX_WINDOWS_DONE and a JSON summary with GO verdict.
"""
import json, os, subprocess, sys, threading, time

ROOT = "/content/tintero"
os.chdir("/content")
summary = {}
peak = {"vram": 0, "rss": 0, "stop": False}

def host_rss_mib():
    total = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            comm = open(f"/proc/{pid}/comm").read().strip()
            if comm not in ("tintero", "python3"):
                continue
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) // 1024
        except Exception:
            pass
    return total

def sampler():
    while not peak["stop"]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"], text=True, timeout=5)
            peak["vram"] = max(peak["vram"], int(out.strip().splitlines()[0]))
        except Exception:
            pass
        peak["rss"] = max(peak["rss"], host_rss_mib())
        time.sleep(0.5)

def run(name, cmd, env=None, timeout=2400, cwd=ROOT):
    print(f"\n=== CELL {name} ===", flush=True)
    print("+", " ".join(cmd), flush=True)
    peak["vram"] = peak["rss"] = 0
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout,
                           capture_output=True, text=True)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = -9
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = "TIMEOUT"
    el = time.time() - t0
    print(out[-4000:], flush=True)
    print("STDERR_TAIL:", err[-1500:], flush=True)
    print(f"CELL {name} rc={rc} elapsed_s={el:.0f} vram_peak_mib={peak['vram']} "
          f"host_rss_peak_mib={peak['rss']}", flush=True)
    summary[name] = {"rc": rc, "elapsed_s": round(el),
                     "vram_peak_mib": peak["vram"],
                     "host_rss_peak_mib": peak["rss"],
                     "stderr_tail": err[-1000:]}
    return rc, out, err

th = threading.Thread(target=sampler, daemon=True); th.start()

# --- setup only if cierre leftovers are absent ---
run("gpu", ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv"], cwd="/content", timeout=60)
if not os.path.isdir(ROOT):
    run("clone", ["git", "clone", "--quiet", "https://github.com/GodGMN/tintero.git", ROOT],
        cwd="/content", timeout=600)
run("checkout", ["git", "checkout", "--quiet",
                 "6507fcb86cc20f6a176b0fbfa422681dcd79008a"], timeout=120)
MODEL = "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if not os.path.exists(f"{ROOT}/{MODEL}"):
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"],
        cwd="/content", timeout=300)
    from huggingface_hub import hf_hub_download
    os.makedirs(f"{ROOT}/models/ngram", exist_ok=True)
    for fn in ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
               "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"):
        p = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", fn,
                            local_dir=f"{ROOT}/models")
        print("DL", fn, os.path.getsize(p), flush=True)
    link = f"{ROOT}/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
    if not os.path.exists(link):
        os.symlink("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", link)
if not os.path.exists(f"{ROOT}/build/tintero"):
    run("build_cfg", ["cmake", "-S", ".", "-B", "build", "-G", "Ninja",
                      "-DCMAKE_BUILD_TYPE=Release", "-DTINTERO_ENABLE_CUDA=ON",
                      "-DCMAKE_CUDA_ARCHITECTURES=89-real",
                      "-DTINTERO_BUILD_TESTS=OFF"], timeout=600)
    run("build", ["cmake", "--build", "build", "--target", "tintero",
                  "-j", str(os.cpu_count())], timeout=1800)

# --- before/after env from the shipped general preset itself ---
preset = json.load(open(f"{ROOT}/docs/qwen4/native-iq3-xxs.json"))
BEFORE = dict(os.environ); BEFORE.update(preset["env"])
for k in ("TINTERO_QWEN4_PREFIX_WINDOWS", "TINTERO_QWEN4_PREFIX_BRANCH",
          "TINTERO_QWEN4_PREFIX_SPREAD"):
    BEFORE.pop(k, None)
AFTER = dict(BEFORE, TINTERO_QWEN4_PREFIX_WINDOWS="3",
             TINTERO_QWEN4_PREFIX_BRANCH="1", TINTERO_QWEN4_PREFIX_SPREAD="1")
summary["preset_env_before"] = preset["env"]
ARMS = (("before", BEFORE), ("after", AFTER))

def bench(name, env, args, timeout=2400):
    rc, out, err = run(name, [sys.executable, "tools/qwen4_mtp_bench.py",
                              "./build/tintero", MODEL] + args,
                       env=env, timeout=timeout)
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try: rows.append(json.loads(line))
            except Exception: pass
    summary[name]["rows"] = [
        {k: r.get(k) for k in ("prompt", "repeat", "mode", "prompt_tokens",
                               "prompt_ms", "decode_ms", "tok_s", "reused",
                               "tokens", "workspace_correct", "finish")}
        for r in rows]
    return rows

COMMON = ["--steps", "4", "--min-p", "0.55", "--length", "128",
          "--repeat", "1", "--context", "131072", "--seed", "42", "--prefix"]

for arm, env in ARMS:
    bench(f"ws16k-{arm}", env, ["--workspace-tokens", "16384"] + COMMON)
for arm, env in ARMS:
    bench(f"ws130k-{arm}", env, ["--workspace-tokens", "130048"] + COMMON,
          timeout=3600)

# append-only: base prompt then strictly longer prompts sharing the prefix
sys.path.insert(0, f"{ROOT}/tools")
try:
    from qwen4_mtp_bench import edit_prompt
    base_ids = edit_prompt(f"{ROOT}/{MODEL}", 32768)
    os.makedirs("/content/append", exist_ok=True)
    files = []
    for i, extra in enumerate((0, 256, 512)):
        ids = base_ids + base_ids[:extra]
        path = f"/content/append/append-{i}.txt"
        open(path, "w").write(",".join(map(str, ids)))
        files.append(path)
    for arm, env in ARMS:
        bench(f"append-{arm}", env, files + COMMON)
except Exception as e:
    summary["append_error"] = repr(e)
    print("APPEND_ERROR", repr(e), flush=True)

for arm, env in ARMS:
    bench(f"exact-repeat-{arm}", env,
          ["--edit-tokens", "32768", "--steps", "4", "--min-p", "0.55",
           "--length", "64", "--repeat", "2", "--context", "131072",
           "--seed", "42", "--prefix"])

# --- verdict ---
def mtp_rows(cell):
    return [r for r in summary.get(cell, {}).get("rows", []) if r["mode"] == "mtp"]

def cell_stats(cell):
    rows = mtp_rows(cell)
    return {"n": len(rows),
            "prompt_ms_sum": round(sum(r["prompt_ms"] for r in rows), 1),
            "prompt_ms": [round(r["prompt_ms"], 1) for r in rows],
            "reused": [r["reused"] for r in rows],
            "workspace_correct": [r.get("workspace_correct") for r in rows],
            "host_rss_peak_mib": summary.get(cell, {}).get("host_rss_peak_mib"),
            "vram_peak_mib": summary.get(cell, {}).get("vram_peak_mib")}

stats = {c: cell_stats(c) for c in
         ("ws16k-before", "ws16k-after", "ws130k-before", "ws130k-after",
          "append-before", "append-after",
          "exact-repeat-before", "exact-repeat-after")}
summary["stats"] = stats

def tokens_identical(a, b):
    ra, rb = mtp_rows(a), mtp_rows(b)
    return len(ra) == len(rb) and len(ra) > 0 and \
        all(x["tokens"] == y["tokens"] for x, y in zip(ra, rb))

ident = {pair: tokens_identical(f"{pair}-before", f"{pair}-after")
         for pair in ("ws16k", "ws130k", "append", "exact-repeat")}
summary["tokens_identical_before_after"] = ident

def ratio(pair):
    b = stats[f"{pair}-before"]["prompt_ms_sum"]
    a = stats[f"{pair}-after"]["prompt_ms_sum"]
    return round(a / b, 3) if b else None

append_first = None
if stats["append-before"]["prompt_ms"] and stats["append-after"]["prompt_ms"]:
    append_first = round(stats["append-after"]["prompt_ms"][0] /
                         stats["append-before"]["prompt_ms"][0], 3)
rss_delta = None
if stats["ws130k-before"]["host_rss_peak_mib"] and \
        stats["ws130k-after"]["host_rss_peak_mib"]:
    rss_delta = (stats["ws130k-after"]["host_rss_peak_mib"] -
                 stats["ws130k-before"]["host_rss_peak_mib"])
verdict = {
    "ws16k_prompt_ratio_after_before": ratio("ws16k"),
    "ws130k_prompt_ratio_after_before": ratio("ws130k"),
    "append_first_prompt_ratio": append_first,
    "host_rss_delta_mib_ws130k": rss_delta,
    "go": bool(all(ident.values())
               and (ratio("ws16k") or 9) <= 0.75
               and (ratio("ws130k") or 9) <= 0.85
               and (append_first or 9) <= 1.02
               and (rss_delta is None or rss_delta <= 512)
               and all(v is not False for s in stats.values()
                       for v in s["workspace_correct"])),
}
summary["verdict"] = verdict
print("STATS", json.dumps(stats), flush=True)
print("IDENTICAL", json.dumps(ident), flush=True)
print("VERDICT", json.dumps(verdict), flush=True)

peak["stop"] = True
with open("/content/prefix-windows-summary.json", "w") as f:
    json.dump(summary, f)
print("\n=== SUMMARY_JSON_BEGIN ===")
print(json.dumps(summary)[:58000])
print("=== SUMMARY_JSON_END ===")
print("PREFIX_WINDOWS_DONE", flush=True)
