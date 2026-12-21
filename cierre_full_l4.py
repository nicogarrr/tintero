import json, math, os, subprocess, sys, threading, time, urllib.request

ROOT = "/content/tintero"
os.chdir("/content")
summary = {}
peak = {"mib": 0, "stop": False}

def sampler():
    while not peak["stop"]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=5)
            peak["mib"] = max(peak["mib"], int(out.strip().splitlines()[0]))
        except Exception:
            pass
        time.sleep(0.5)

def run(name, cmd, env=None, timeout=1800, cwd=ROOT, tail=5000):
    print(f"\n=== CELL {name} ===", flush=True)
    print("+", " ".join(map(str, cmd)), flush=True)
    peak["mib"] = 0
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout,
                           capture_output=True, text=True)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = -9
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = "TIMEOUT"
    except Exception as e:  # missing binary/cwd/etc: record, never abort the rest
        rc, out, err = -8, "", f"RUN_ERROR {e!r}"
    el = time.time() - t0
    print(out[-tail:], flush=True)
    print("STDERR_TAIL:", err[-2500:], flush=True)
    print(f"CELL {name} rc={rc} elapsed_s={el:.0f} vram_peak_mib={peak['mib']}", flush=True)
    summary[name] = {"rc": rc, "elapsed_s": round(el), "vram_peak_mib": peak["mib"],
                     "stdout_tail": out[-5000:], "stderr_tail": err[-1500:]}
    return rc, out, err

def section(name, fn):
    """Run one section; any failure is recorded and later sections still run."""
    try:
        return fn()
    except Exception as e:
        summary[f"{name}_error"] = repr(e)
        print(f"SECTION {name} ERROR {e!r} (continuing)", flush=True)
        return None

def skip(name, reason):
    summary[name] = {"rc": -7, "skipped": reason}
    print(f"CELL {name} SKIPPED: {reason}", flush=True)

th = threading.Thread(target=sampler, daemon=True); th.start()

# --- setup: upstream main 6507fcb (with #249), Qwen4 IQ3 only ---
run("gpu", ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv"], cwd="/content", timeout=60)
if not os.path.isdir(f"{ROOT}/.git"):
    run("clone", ["git", "clone", "--quiet", "https://github.com/GodGMN/tintero.git", ROOT],
        cwd="/content", timeout=600)
else:  # leftovers from a previous run (e.g. doctor cherry-pick) must not block checkout
    run("reset_dirty", ["git", "reset", "--hard", "--quiet"], timeout=120)
run("checkout", ["git", "checkout", "--quiet", "6507fcb86cc20f6a176b0fbfa422681dcd79008a"], timeout=120)
run("pip", [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "jinja2", "numpy"],
    cwd="/content", timeout=300)

def dl():
    from huggingface_hub import hf_hub_download
    os.makedirs(f"{ROOT}/models/ngram", exist_ok=True)
    jobs = [
        ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
        ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
        ("axteam/Qwen3.8-27B-GGUF", "Qwen3.8-27B-Q4_K_M.gguf"),
    ]
    errs = {}
    def one(repo, fn):
        try:
            p = hf_hub_download(repo, fn, local_dir=f"{ROOT}/models")
            print("DL", fn, os.path.getsize(p), flush=True)
        except Exception as e:
            errs[fn] = repr(e)
            print("DL_ERROR", fn, repr(e), flush=True)
    ts = [threading.Thread(target=one, args=j) for j in jobs]
    [t.start() for t in ts]; [t.join() for t in ts]
    summary["download_errors"] = errs
    link = f"{ROOT}/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
    if not os.path.exists(link) and os.path.exists(f"{ROOT}/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"):
        os.symlink("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", link)

t0 = time.time(); section("downloads", dl); print(f"downloads_s={time.time()-t0:.0f}", flush=True)
# Toolchain: fresh Colab VMs may lack ninja/g++/cmake (build_cfg failed rc=1
# with CMAKE_CXX_COMPILER not set). Install before configuring, never abort.
run("toolchain_apt", ["bash", "-lc",
    "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
    "ninja-build g++ cmake ccache >/dev/null 2>&1; "
    "which ninja g++ cmake; ninja --version; g++ --version | head -1; cmake --version | head -1"],
    cwd="/content", timeout=900)
run("toolchain_pip", [sys.executable, "-m", "pip", "install", "-q", "ninja", "cmake"],
    cwd="/content", timeout=300)
try:
    _cc = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True, timeout=30).strip().splitlines()[0].strip()
    ARCH = _cc.replace(".", "") + "-real"
except Exception:
    ARCH = "89-real"
print("CUDA_ARCH", ARCH, flush=True)
summary["cuda_arch"] = ARCH
run("build_cfg", ["cmake", "-S", ".", "-B", "build", "-G", "Ninja",
                  "-DCMAKE_BUILD_TYPE=Release", "-DTINTERO_ENABLE_CUDA=ON",
                  f"-DCMAKE_CUDA_ARCHITECTURES={ARCH}", "-DTINTERO_BUILD_TESTS=OFF"], timeout=600)
run("build", ["cmake", "--build", "build", "--target", "tintero", "-j", str(os.cpu_count())], timeout=1800)
summary["build_exists"] = os.path.exists(f"{ROOT}/build/tintero")
print("BUILD_EXISTS", summary["build_exists"], flush=True)
run("build_ls", ["ls", "-lh", "build/tintero"], timeout=60)

MODEL = "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
BASE = dict(os.environ,
            TINTERO_QWEN4_KV_Q8="1", TINTERO_QWEN4_PREFILL_WINDOW="8192",
            TINTERO_QWEN4_WIN_MOE_BM="8192", TINTERO_QWEN4_WIN_MOE_SLICE="256",
            TINTERO_QWEN4_LAZY_AFTER_PREFILL="0", TINTERO_QWEN4_PLE_READ_AHEAD="1")

def bench(name, extra_env, args, timeout=1500, base=None):
    if not os.path.exists(f"{ROOT}/build/tintero"):
        skip(name, "build/tintero missing (build failed earlier)")
        return []
    if not os.path.exists(f"{ROOT}/{MODEL}"):
        skip(name, f"{MODEL} missing (download failed earlier)")
        return []
    env = dict(base or BASE); env.update(extra_env)
    rc, out, err = run(name, [sys.executable, "tools/qwen4_mtp_bench.py", "./build/tintero", MODEL] + args,
                       env=env, timeout=timeout)
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try: rows.append(json.loads(line))
            except Exception: pass
    summary.setdefault(name, {})["rows"] = [
        {k: r.get(k) for k in ("prompt", "repeat", "mode", "steps", "prompt_tokens",
                               "prompt_ms", "decode_ms", "tok_s", "first_mismatch",
                               "finish_matches", "reused", "tokens")} for r in rows]
    return rows

# --- doctor: cherry-pick fork doctor commit onto 6507fcb, run its tests ---
run("doctor_fetch", ["git", "fetch", "--quiet", "https://github.com/nicogarrr/tintero.git",
                     "muse/doctor-ik2-env-benchmark-chunk"], timeout=300)
run("doctor_cherrypick", ["git", "cherry-pick", "--no-commit", "3047439c08887b01177a57189a809d7bc865839a"],
    timeout=120)
run("doctor_diffstat", ["git", "diff", "--cached", "--stat"], timeout=60)
run("doctor_help", [sys.executable, "tintero.py", "doctor", "--help"], timeout=120)
run("doctor_tests", [sys.executable, "-m", "pytest", "serve/test_doctor.py", "-q"], timeout=900)
run("doctor_reset", ["git", "reset", "--hard", "--quiet", "6507fcb86cc20f6a176b0fbfa422681dcd79008a"],
    timeout=120)

# --- 1) chunk 1024 vs 2048 at ~120K, prefix reuse on repeat ---
for chunk in ("1024", "2048"):
    bench(f"chunk{chunk}-120k-prefix", {"TINTERO_QWEN4_PREFILL_CHUNK": chunk},
          ["--edit-tokens", "120000", "--length", "64", "--repeat", "2", "--prefix",
           "--steps", "4", "--min-p", "0.55", "--context", "131072", "--seed", "42"])

# --- 2) K8V4 at ~120K (VRAM/prefill/decode vs Q8 chunk1024 above) ---
BASE_K8 = dict(BASE); BASE_K8.pop("TINTERO_QWEN4_KV_Q8", None)
bench("k8v4-120k-prefix", {"TINTERO_QWEN4_PREFILL_CHUNK": "1024", "TINTERO_QWEN4_KV": "k8v4"},
      ["--edit-tokens", "120000", "--length", "64", "--repeat", "2", "--prefix",
       "--steps", "4", "--min-p", "0.55", "--context", "131072", "--seed", "42"], base=BASE_K8)

# --- 3) code-suite cross-config token identity ---
bench("chunk1024-code256", {"TINTERO_QWEN4_PREFILL_CHUNK": "1024"},
      ["--code-suite", "--length", "256", "--repeat", "1", "--steps", "4",
       "--min-p", "0.55", "--context", "8192", "--seed", "42"], timeout=900)
bench("chunk2048-code256", {"TINTERO_QWEN4_PREFILL_CHUNK": "2048"},
      ["--code-suite", "--length", "256", "--repeat", "1", "--steps", "4",
       "--min-p", "0.55", "--context", "8192", "--seed", "42"], timeout=900)
bench("kv-q8-code512", {"TINTERO_QWEN4_PREFILL_CHUNK": "1024"},
      ["--code-suite", "--length", "512", "--repeat", "1", "--steps", "4",
       "--min-p", "0.55", "--context", "8192", "--seed", "42"], timeout=900)
bench("kv-k8v4-code512", {"TINTERO_QWEN4_PREFILL_CHUNK": "1024", "TINTERO_QWEN4_KV": "k8v4"},
      ["--code-suite", "--length", "512", "--repeat", "1", "--steps", "4",
       "--min-p", "0.55", "--context", "8192", "--seed", "42"], timeout=900, base=BASE_K8)
bench("kv-q8-agent8k", {"TINTERO_QWEN4_PREFILL_CHUNK": "1024"},
      ["--agent-tokens", "8192", "--length", "256", "--repeat", "1", "--steps", "4",
       "--min-p", "0.55", "--context", "16384", "--seed", "42"], timeout=900)
bench("kv-k8v4-agent8k", {"TINTERO_QWEN4_PREFILL_CHUNK": "1024", "TINTERO_QWEN4_KV": "k8v4"},
      ["--agent-tokens", "8192", "--length", "256", "--repeat", "1", "--steps", "4",
       "--min-p", "0.55", "--context", "16384", "--seed", "42"], timeout=900, base=BASE_K8)

# --- 4) logits parity: chunk2048 and K8V4 vs chunk1024/Q8 baseline ---
sys.path.insert(0, f"{ROOT}/tools")
logits_res = {}
try:
    import numpy as np
    from qwen4_mtp_bench import code_prompts
    prompts = dict(list(code_prompts(f"{ROOT}/{MODEL}").items())[:4])
    configs = {
        "base1024q8": (BASE, {"TINTERO_QWEN4_PREFILL_CHUNK": "1024"}),
        "chunk2048": (BASE, {"TINTERO_QWEN4_PREFILL_CHUNK": "2048"}),
        "k8v4": (BASE_K8, {"TINTERO_QWEN4_PREFILL_CHUNK": "1024", "TINTERO_QWEN4_KV": "k8v4"}),
    }
    dumps = {}
    for cname, (base, extra) in configs.items():
        for pname, ids in prompts.items():
            dump = f"/content/logits-{cname}-{pname}.f32"
            env = dict(base); env.update(extra)
            env.update(TINTERO_QWEN4_MTP="0", TINTERO_QWEN4_PREFIX="0",
                       TINTERO_QWEN4_DUMP_LOGITS=dump)
            rc, out, err = run(f"logits-{cname}-{pname}",
                               ["./build/tintero", "--model", MODEL, "--tokens",
                                ",".join(map(str, ids)), "--gen", "1", "--max-context", "8192"],
                               env=env, timeout=600)
            if os.path.exists(dump):
                dumps[(cname, pname)] = np.fromfile(dump, dtype=np.float32)
    for cname in ("chunk2048", "k8v4"):
        per = {}
        for pname in prompts:
            a, b = dumps.get(("base1024q8", pname)), dumps.get((cname, pname))
            if a is None or b is None or a.shape != b.shape:
                per[pname] = {"error": "missing/shape"}
                continue
            def logsm(x):
                x = x.astype(np.float64); x = x - x.max()
                return x - math.log(np.exp(x).sum())
            la, lb = logsm(a), logsm(b)
            pa = np.exp(la)
            per[pname] = {
                "vocab": int(a.size),
                "top1_same": bool(a.argmax() == b.argmax()),
                "kl_base_cand": float((pa * (la - lb)).sum()),
                "max_abs_diff": float(np.abs(a - b).max()),
                "mean_abs_diff": float(np.abs(a - b).mean()),
                "top10_overlap": int(len(set(np.argsort(a)[-10:]) & set(np.argsort(b)[-10:]))),
            }
        logits_res[cname] = per
        print("LOGITS", cname, json.dumps(per), flush=True)
except Exception as e:
    logits_res = {"error": repr(e)}
    print("LOGITS_ERROR", repr(e), flush=True)
summary["logits"] = logits_res

# --- 4b) batch MTP parity + Qwen3.8 (from cierre_l4.py) ---
# 4) batch paridad MTP width 4/8, y width4 con VERIFY_DECODE_MATH=1
for name, extra, widths in [
        ("batch-mtp-w48", {}, ["4", "8"]),
        ("batch-mtp-w4-verify", {"TINTERO_QWEN4_VERIFY_DECODE_MATH": "1"}, ["4"])]:
    if not os.path.exists(f"{ROOT}/build/tintero") or not os.path.exists(f"{ROOT}/{MODEL}"):
        skip(name, "build/tintero or model missing (earlier failure)")
        continue
    env = dict(BASE, TINTERO_QWEN4_PREFILL_CHUNK="1024"); env.update(extra)
    run(name, [sys.executable, "tools/qwen4_batch_bench.py", "--engine", "./build/tintero",
               "--model", MODEL, "--mtp", "--tokens", "128", "--context", "8192",
               "--widths"] + widths + ["--logs", f"batch-logs-{name}"],
        env=env, timeout=900)

# 5) Qwen3.8-27B: header + servidor preset draft MTP=0
run("qwen38-sha", ["sha256sum", "models/Qwen3.8-27B-Q4_K_M.gguf"], timeout=300)
run("qwen38-header", [sys.executable, "-c",
    "from collections import Counter; from tools.gguf_reader import GGUFFile; "
    "m=GGUFFile('models/Qwen3.8-27B-Q4_K_M.gguf'); "
    "print('arch', m.metadata.get('general.architecture')); "
    "print('block_count', m.metadata.get('qwen35.block_count')); "
    "print('nextn', m.metadata.get('qwen35.nextn_predict_layers')); "
    "print('tensors', len(m.tensors)); print(Counter(t.type_name for t in m.tensors)); "
    "print('blk64', [t.name for t in m.tensors if t.name.startswith('blk.64')][:20]); "
    "print('output', any(t.name=='output.weight' for t in m.tensors))"], timeout=300)

preset = {"backend": "cuda", "exe": "build/tintero",
          "args": ["--model", "models/Qwen3.8-27B-Q4_K_M.gguf", "--max-context", "131072"],
          "tokenizer_from_model": True, "model_name": "qwen3.8-27b",
          "reasoning_effort": "xhigh",
          "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                       "presence_penalty": 0.0, "repetition_penalty": 1.0},
          "thinking_budget": 0,
          "env": {"TINTERO_QWEN4_KV_Q8": "1", "TINTERO_QWEN4_MTP": "0",
                  "TINTERO_QWEN4_PREFILL_CHUNK": "1024", "TINTERO_QWEN4_PREFIX": "1",
                  "TINTERO_QWEN4_PREFIX_TRIM": "1"}}
try:
    os.makedirs(f"{ROOT}/docs/qwen38", exist_ok=True)
    with open(f"{ROOT}/docs/qwen38/cuda-24gb-q4-k-m.json", "w") as f:
        json.dump(preset, f)
except Exception as e:
    summary["qwen38_preset_error"] = repr(e)
    print("Q38_PRESET_ERROR", repr(e), flush=True)

peak["mib"] = 0
q38 = {"prompts": []}
srv = None
try:
    srv = subprocess.Popen(["./tintero.sh", "--config", "docs/qwen38/cuda-24gb-q4-k-m.json"],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
except Exception as e:
    q38["server_error"] = repr(e)
    print("Q38_SERVER_ERROR", repr(e), flush=True)
try:
    if srv is None:
        raise RuntimeError(q38.get("server_error", "server not started"))
    deadline = time.time() + 600
    up = False
    while time.time() < deadline:
        if srv.poll() is not None:
            break
        try:
            urllib.request.urlopen("http://127.0.0.1:8085/v1/models", timeout=3)
            up = True; break
        except Exception:
            time.sleep(3)
    q38["server_up"] = up
    print("qwen38 server_up", up, flush=True)
    if up:
        for prompt in ["Explica en dos frases qué es un MoE.",
                       "Write a Python function that reverses a linked list.",
                       "¿Cuánto es 17*24? Responde solo el número."]:
            body = json.dumps({"model": "qwen3.8-27b", "temperature": 0,
                               "max_tokens": 256,
                               "messages": [{"role": "user", "content": prompt}]}).encode()
            req = urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions",
                                         data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    resp = json.load(r)
                el = time.time() - t0
                usage = resp.get("usage", {})
                text = resp["choices"][0]["message"]["content"]
                ct = usage.get("completion_tokens", 0)
                q38["prompts"].append({"prompt": prompt, "elapsed_s": round(el, 2),
                                       "completion_tokens": ct,
                                       "tok_s_wall": round(ct / el, 1) if el else None,
                                       "text_head": text[:300]})
                print("Q38", prompt, el, ct, text[:200], flush=True)
            except Exception as e:
                q38["prompts"].append({"prompt": prompt, "error": repr(e)})
                print("Q38_PROMPT_ERROR", prompt, repr(e), flush=True)
except Exception as e:
    q38.setdefault("error", repr(e))
    print("Q38_ERROR", repr(e), " (continuing)", flush=True)
finally:
    out = ""
    if srv is not None:
        try:
            srv.terminate()
            out, _ = srv.communicate(timeout=30)
        except Exception:
            try:
                srv.kill(); out, _ = srv.communicate(timeout=30)
            except Exception:
                out = ""
    q38["vram_peak_mib"] = peak["mib"]
    q38["server_log_tail"] = (out or "")[-4000:]
    print("Q38_LOG_TAIL:", q38["server_log_tail"], flush=True)
summary["qwen38"] = q38


# --- 5) preset L4 candidate vs native via doctor (managed server, free port) ---
# Upstream doctor --config launches its own temporary server on a free loopback
# port; it needs cwd/exe/model resolvable, so pin cwd=ROOT and absolute model.
def preset_doctor():
    native = json.load(open(f"{ROOT}/docs/qwen4/native-iq3-xxs.json"))
    cand = json.loads(json.dumps(native))
    cand["env"].update({"TINTERO_QWEN4_PREFILL_CHUNK": "2048", "TINTERO_QWEN4_MTP_STEPS": "4",
                        "TINTERO_QWEN4_MTP_MIN_P": "0.55"})
    cand["env"].pop("TINTERO_QWEN4_KV_Q8", None)
    cand["env"]["TINTERO_QWEN4_KV"] = "k8v4"
    for cfg in (native, cand):
        cfg["cwd"] = ROOT
        cfg["exe"] = f"{ROOT}/build/tintero"
        cfg["args"] = ["--model", f"{ROOT}/{MODEL}", "--max-context", "131072"]
    os.makedirs("/content/preset", exist_ok=True)
    json.dump(native, open("/content/preset/native.json", "w"))
    json.dump(cand, open("/content/preset/candidate.json", "w"))
    summary["candidate_preset"] = cand
    for name in ("native", "candidate"):
        if not os.path.exists(f"{ROOT}/build/tintero"):
            skip(f"doctor-{name}", "build/tintero missing (build failed earlier)")
            continue
        if not os.path.exists(f"{ROOT}/{MODEL}"):
            skip(f"doctor-{name}", f"{MODEL} missing (download failed earlier)")
            continue
        run(f"doctor-{name}", [sys.executable, "tintero.py", "doctor", "--config",
                               f"/content/preset/{name}.json", "--model", f"{ROOT}/{MODEL}",
                               "--depths", "8k,32k", "--gen", "128", "--repeats", "2",
                               "--startup-timeout", "600", "--timeout", "600",
                               "--out", f"/content/preset/doctor-{name}"], timeout=1800)
        try:
            rep = json.load(open(f"/content/preset/doctor-{name}.json"))
            summary[f"doctor-{name}"]["report_keys"] = list(rep.keys())
            summary[f"doctor-{name}"]["report"] = json.dumps(rep)[:12000]
        except Exception as e:
            summary[f"doctor-{name}"]["report_error"] = repr(e)

section("preset_doctor", preset_doctor)

# --- 6) chained prefix-windows A/B in the same session (reuses build+model) ---
def prefix_windows():
    dst = "/content/prefix_windows_l4.py"
    url = "https://raw.githubusercontent.com/nicogarrr/tintero/muse/cierre-full/prefix_windows_l4.py"
    try:
        urllib.request.urlretrieve(url, dst)
        print("PREFIX_WINDOWS_FETCHED", url, os.path.getsize(dst), flush=True)
    except Exception as e:
        summary["prefix_windows_fetch_error"] = repr(e)
        print("PREFIX_WINDOWS_FETCH_ERROR", repr(e), flush=True)
    if not os.path.exists(dst):
        skip("prefix-windows", "prefix_windows_l4.py not fetched and not present")
        return
    rc, out, err = run("prefix-windows", [sys.executable, dst],
                       cwd="/content", timeout=7200, tail=20000)
    summary["prefix-windows"]["done_marker"] = "PREFIX_WINDOWS_DONE" in out
    try:
        pw = json.load(open("/content/prefix-windows-summary.json"))
        summary["prefix-windows"]["verdict"] = pw.get("verdict")
        summary["prefix-windows"]["stats"] = pw.get("stats")
        summary["prefix-windows"]["tokens_identical"] = pw.get("tokens_identical_before_after")
        print("PREFIX_WINDOWS_VERDICT", json.dumps(pw.get("verdict")), flush=True)
    except Exception as e:
        summary["prefix-windows"]["summary_error"] = repr(e)

section("prefix_windows", prefix_windows)

peak["stop"] = True
try:
    with open("/content/cierre2-summary.json", "w") as f:
        json.dump(summary, f)
except Exception as e:
    print("SUMMARY_WRITE_ERROR", repr(e), flush=True)
compact = {k: ({kk: vv for kk, vv in v.items()
                if kk not in ("stdout_tail", "stderr_tail")} if isinstance(v, dict) else v)
           for k, v in summary.items()}
print("\n=== SUMMARY_JSON_BEGIN ===")
print(json.dumps(compact)[:58000])
print("=== SUMMARY_JSON_END ===")
print("CIERRE2_DONE", flush=True)
