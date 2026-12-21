"""Reproducible fresh-VM bench for Colab G4 (sm_120, 96GB) or A100 (sm_80, 40/80GB).

DO NOT hammer G4: one attempt; if allocation is refused (503) stop and report.
Usage (single attempt, auto-release, prints everything):
  export PATH=$HOME/.local/bin:$PATH
  uv tool run --with keyrings.alt --from google-colab-cli colab usage
  uv tool run --with keyrings.alt --from google-colab-cli colab run --gpu G4 \
      --session tintero-g4 --timeout 0 ~/workspace/tintero-colab/g4_a100_bench.py
  # A100: --gpu A100 --session tintero-a100
Optional env: TINTERO_GLM=1 also runs Glimmer build+bench after Qwen.
Qwen4 first: IQ3_XXS doctor ladder (comparable with L4) + Q4_K_M doctor with
131072 context override + MTP sweep with parity. Prefill/decode separated.
"""
import subprocess, time, os, json, sys

T0 = time.time()
def run(cmd, timeout=5400, cwd=None):
    print(f"\n+ {cmd}", flush=True)
    try:
        r = subprocess.run(cmd, shell=True, text=True, capture_output=True,
                           timeout=timeout, cwd=cwd)
        print(r.stdout[-14000:], flush=True)
        if r.stderr.strip():
            print("STDERR:", r.stderr[-4000:], flush=True)
        print("rc", r.returncode, "elapsed_s", round(time.time() - T0), flush=True)
        return r.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT", timeout, flush=True)
        return 124

run("date -Is; nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv; "
    "nvcc --version | tail -1; nproc; free -g | head -2; df -h / | tail -1")
cap = subprocess.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader",
                     shell=True, text=True, capture_output=True).stdout.strip()
ARCH = {"12.0": "120", "8.0": "80", "8.9": "89", "9.0": "90a"}.get(cap, "native")
print("compute_cap", cap, "-> CMAKE_CUDA_ARCHITECTURES", ARCH, flush=True)
run("pip -q install ninja cmake huggingface_hub 2>&1 | tail -1")
run("rm -rf /content/tintero && git clone --depth 1 https://github.com/nicogarrr/tintero /content/tintero "
    "&& cd /content/tintero && git log --oneline -1")
R = "/content/tintero"
run(f"cmake -S . -B build -G Ninja -DTINTERO_BUILD_TESTS=OFF -DTINTERO_ENABLE_CUDA=ON "
    f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={ARCH} 2>&1 | tail -3 && "
    "cmake --build build --target tintero --parallel 4 2>&1 | tail -3; ls -lh build/tintero", cwd=R)
run("pip -q install -r docker/requirements.txt 2>&1 | tail -1", cwd=R)
os.makedirs(f"{R}/results-big", exist_ok=True)
run("mkdir -p models && python3 -c \"from huggingface_hub import hf_hub_download; "
    "[print(hf_hub_download('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', f, local_dir='models')) "
    "for f in ['Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',"
    "'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf']]\" && "
    "ln -sf ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf && "
    "ls -lh models/*.gguf", cwd=R)
IQ3 = "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
run(f"python3 tintero.py doctor --config docs/qwen4/native-iq3-xxs.json --model {IQ3} "
    "--depths 1k,8k,32k,64k,128k --gen 128 --repeats 3 --out results-big/doctor-iq3", cwd=R)
run("TINTERO_QWEN4_KV_Q8=1 timeout 1800 python3 tools/qwen4_mtp_bench.py ./build/tintero "
    f"{IQ3} --code-suite --steps 2 3 5 7 --min-p 0.55 --length 256 --repeat 2 "
    "> results-big/mtp-iq3.jsonl 2>results-big/mtp-iq3.err; echo mtp_rc:$?; "
    "cat results-big/mtp-iq3.jsonl; tail -5 results-big/mtp-iq3.err", cwd=R)
# Q4_K_M (3 shards, ggml-org) - the big-card preset gap: shipped preset is 8k/no env
run("python3 -c \"from huggingface_hub import hf_hub_download; "
    "[print(hf_hub_download('ggml-org/Qwen4-35B-A3B-GGUF', f, local_dir='models')) for f in "
    "['Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf','Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf',"
    "'Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf']]\" && ls -lh models/*Q4_K_M*", cwd=R)
Q4 = "models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
run(f"python3 tintero.py doctor --config docs/qwen4/native-q4-k-m.json --model {Q4} "
    "--max-context 131072 --depths 1k,8k,32k,64k,128k --gen 128 --repeats 3 "
    "--out results-big/doctor-q4km-stockpreset-128k", cwd=R)
run("ls -lh results-big/; for f in results-big/*.md; do echo \"== $f\"; cat \"$f\"; done; "
    "nvidia-smi --query-gpu=memory.used --format=csv", cwd=R)
if os.environ.get("TINTERO_GLM") == "1":
    print("Glimmer: run phase3_glimmer.py logic with arch", ARCH, "(adapt build dir)", flush=True)
print("BIG_BENCH_DONE total_s", round(time.time() - T0), flush=True)
