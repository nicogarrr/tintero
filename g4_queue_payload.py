"""Payload que corre DENTRO de la VM Colab (G4 si entra, L4 fallback).

Orden: 1) tintero Blackwell Qwen4/Glimmer bench, 2) Math verificador
independiente CPU en VM (port CUDA solo si valida hashes vs CPU; aqui se
valida primero en CPU y se deja el hueco), 3) solver premio #64 anneal.
Marcadores: G4Q_STAGE1_DONE / G4Q_STAGE2_DONE / G4Q_STAGE3_DONE / G4Q_DONE.
Ningun fallo aborta el resto.
"""
import subprocess, time, os, json

T0 = time.time()
SUMMARY = {}

def run(name, cmd, timeout=5400, cwd=None):
    print(f"\n=== G4Q {name} ===", flush=True)
    try:
        r = subprocess.run(cmd, shell=True, text=True, capture_output=True,
                           timeout=timeout, cwd=cwd)
        print(r.stdout[-12000:], flush=True)
        if r.stderr.strip():
            print("STDERR:", r.stderr[-3000:], flush=True)
        SUMMARY[name] = {"rc": r.returncode, "elapsed_s": round(time.time() - T0)}
        return r.returncode
    except Exception as e:  # noqa: BLE001 - nunca abortar la cola
        print("G4Q_ERROR", name, repr(e), flush=True)
        SUMMARY[name] = {"rc": -8, "elapsed_s": round(time.time() - T0)}
        return -8

run("gpu", "date -Is; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv; nproc; free -g | head -2")

# Toolchain first: fresh VMs may lack ninja/g++/cmake (cierre build failed).
run("toolchain",
    "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
    "ninja-build g++ cmake ccache >/dev/null 2>&1; pip install -q ninja cmake; "
    "which ninja g++ cmake gcc; ninja --version; g++ --version | head -1",
    timeout=900)

# 0) Cierre completo (chunk/K8V4/batch/Qwen3.8/preset/prefix-windows)
run("stage0_cierre",
    "curl -sL https://raw.githubusercontent.com/nicogarrr/tintero/muse/cierre-full/cierre_full_l4.py "
    "-o /content/cierre_full_l4.py && python3 /content/cierre_full_l4.py 2>&1 | tee /content/cierre-full.log; "
    "grep -E 'BUILD_EXISTS|PREFIX_WINDOWS_VERDICT|CIERRE2_DONE' /content/cierre-full.log",
    timeout=9000)
print("G4Q_STAGE0_DONE", flush=True)

# 1) Tintero Blackwell: bench existente del fork (Qwen4 IQ3 + Q4_K_M 128K, MTP)
run("stage1_tintero",
    "curl -sL https://raw.githubusercontent.com/nicogarrr/tintero/muse/cierre-full/g4_a100_bench.py "
    "-o /content/g4_a100_bench.py && TINTERO_GLM=1 python3 /content/g4_a100_bench.py",
    timeout=7200)
print("G4Q_STAGE1_DONE", flush=True)

# 2) Math: verificador independiente (fuente en el fork junto a este payload).
#    Validacion cruzada: capa pequena conocida contra Burnside/hashes CPU.
#    Port CUDA: solo se intentaria tras esta validacion; queda como hueco
#    declarado si no hay fuente .cu publicada.
run("stage2_math_verify",
    "curl -sL https://raw.githubusercontent.com/nicogarrr/tintero/muse/cierre-full/verify_independent.cpp "
    "-o /content/verify_independent.cpp && g++ -O3 -march=native -o /content/verify_independent "
    "/content/verify_independent.cpp && /content/verify_independent 41 27 --no-witness --shard 0/8",
    timeout=3600)
print("G4Q_STAGE2_DONE", flush=True)

# 3) Premio top actual (#64 anneal) si la fuente esta publicada en el fork;
#    si la auditoria elige otro, sustituir URL antes de lanzar.
run("stage3_prize64",
    "curl -sL https://raw.githubusercontent.com/nicogarrr/tintero/muse/cierre-full/anneal64v3.c "
    "-o /content/anneal64v3.c && gcc -O3 -march=native -o /content/anneal64 /content/anneal64v3.c "
    "&& for n in 54 56 58 60 62; do echo \"n=$n\"; timeout 600 /content/anneal64 $n 12000 777; done",
    timeout=3600)
print("G4Q_STAGE3_DONE", flush=True)

print("G4Q_SUMMARY_JSON", json.dumps(SUMMARY), flush=True)
print("G4Q_DONE total_s", round(time.time() - T0), flush=True)
