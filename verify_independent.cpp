// Independent verifier for Erdos #475 (Graham rearrangement), p prime.
//
// Why this exists: the production sweep (../enumerator.c) was run twice with
// different sharding, but both passes are the SAME implementation, and
// ../verify_shards.py only re-checks sampled witnesses plus Burnside /
// partition arithmetic. That detects accidental errors; it is not an
// independent re-enumeration. This program is the independent check:
//
//   * Different representation: F_p^* is cyclic of order n = p-1. Fix a
//     primitive root g and work in discrete-log coordinates Z_n, where
//     dilation by c becomes translation by log_g(c). A subset B containing 1
//     is a subset S of Z_n containing 0; the dilation (1/a)B, a in B, is the
//     translate S - log_g(a). Canonicality (bitmask of B minimal among those
//     dilations) is tested by comparing characteristic vectors in decreasing
//     value order v = p-1 .. 1, with membership in the translate read off
//     the log-mask. No byte-table dilation, no colex ranks, no Gosper hack.
//   * Different enumeration: lexicographic combinations of log-indices
//     (iterative next-combination with incremental mask updates), sharded
//     by the smallest log-index -- not interleaved colex rank blocks.
//   * Witness search: randomized greedy with PCG-style RNG and multiply-shift k-th-bit
//     selection (production: xorshift64* + PDEP multiply-shift pick). The
//     witness search is NOT part of the trust base -- every ordering found
//     is re-checked from the definition -- so its similarity to any other
//     greedy does not weaken the verification. Seed is a pure function of
//     the mask, so re-runs reproduce the aggregate hashes exactly.
//   * Every combination is visited, canonicality of EVERY representative is
//     re-derived here (not sampled), a witness ordering is found and checked
//     from the definition for every representative, and the representative
//     count must equal the Burnside orbit count computed below with exact
//     big-integer arithmetic.
//
// Modes:
//   verify_independent <p> <t> [--complement] [--shard i/N]
//       [--limit-combos K] [--no-witness] [--max-restarts R]
//       [--only-s S] [--expect-orbits N] [--expect-mask-sum HEX] [--expect-mask-xor HEX]
//       [--json receipt.json]
//   --complement enumerates canonical complements B (size p-1-t, containing
//   1) and witnesses A = complement of B, as in the production sweep.
//   --limit-combos is a timing slice only; counts are then meaningless.
//   --no-witness re-enumerates canonicality/count only (faster; the witness
//   claim then still rests on the production sweep).
//
// Author: Nicolas Iglesias Garcia (@nicogarrr). AI-assisted (Muse).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#ifdef __BMI2__
#include <immintrin.h>
#endif

typedef unsigned __int128 u128;
static int P, N;                 // prime, n = p-1
static int val_of_log[64];       // g^x mod p
static int log_of_val[64];       // discrete log base g
static uint8_t trans_pos[64][64]; // trans_pos[x][v] = (log_g(v) + x) mod n
static uint64_t perm_tab[8][256]; // logmask byte chunk -> value-mask bits
static int perm_chunks;

static uint64_t mix64(uint64_t z) {  // SplitMix64 finalizer
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static uint64_t rng_next(uint64_t &s) {  // PCG-style LCG, distinct from
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;  // production
    uint64_t x = s;                                           // xorshift64*
    x ^= x >> 29; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 32;
    return x;
}

static u128 binom_big(int n, int k) {
    if (k < 0 || k > n) return (u128)0;
    if (k > n - k) k = n - k;
    u128 r = 1;
    for (int i = 1; i <= k; i++) { r *= (n - k + i); r /= i; }
    return r;
}
static int phi_small(int n) {
    int r = n, x = n;
    for (int d = 2; d * d <= x; d++) if (x % d == 0) {
        while (x % d == 0) x /= d;
        r -= r / d;
    }
    if (x > 1) r -= r / x;
    return r;
}
static u128 burnside_orbits(int p, int t) {
    u128 total = 0;
    for (int d = 1; d < p; d++)
        if ((p - 1) % d == 0 && t % d == 0)
            total += (u128)phi_small(d) * binom_big((p - 1) / d, t / d);
    return total / (p - 1);
}
static std::string to_str(u128 x) {
    if (x == 0) return "0";
    std::string s;
    while (x > 0) { s = char('0' + (int)(x % 10)) + s; x /= 10; }
    return s;
}

static int primitive_root(int p) {
    int n = p - 1;
    std::vector<int> fac;
    int x = n;
    for (int d = 2; d * d <= x; d++) if (x % d == 0) {
        fac.push_back(d);
        while (x % d == 0) x /= d;
    }
    if (x > 1) fac.push_back(x);
    for (int g = 2; g < p; g++) {
        bool ok = true;
        for (int q : fac) {
            long long r = 1, b = g;
            for (int e = n / q; e; e >>= 1) { if (e & 1) r = r * b % p; b = b * b % p; }
            if (r == 1) { ok = false; break; }
        }
        if (ok) return g;
    }
    return -1;
}

// Canonicality in log coordinates. S (logmask, contains 0) is canonical iff
// for every x in S, x != 0, the value-mask of the translate S - x is >= the
// value-mask of S. The translate's log-mask is logmask rotated right by x
// within n bits; perm_tab maps a log-mask to its value-mask byte-chunkwise.
static inline uint64_t permute_logmask(uint64_t logmask) {
    uint64_t out = 0;
    for (int c = 0; c < perm_chunks; c++) out |= perm_tab[c][(logmask >> (8 * c)) & 255];
    return out;
}
static inline bool is_canonical_log(uint64_t logmask, uint64_t valuemask,
                                    const int *idx, int m) {
    uint64_t n_mask = (N == 64) ? ~0ULL : ((1ULL << N) - 1);
    for (int i = m - 1; i >= 0; i--) {           // largest log-index first
        int x = idx[i];
        uint64_t rot = ((logmask >> x) | (logmask << (N - x))) & n_mask;
        if (permute_logmask(rot) < valuemask) return false;
    }
    return true;
}

// Witness search: randomized greedy over bitmasks. Candidate next elements
// are rem minus the forbidden set {a : s+a already a partial sum}, which is
// the seen-mask rotated by -s. PCG-style RNG choice, multiply-shift k-th set bit.
// Returns restarts used (1-based), 0 on failure within the cap. Not part of
// the trust base: verify_ordering_def below checks the result definitionally.
static int witness_greedy(uint64_t Amask, int t, uint64_t seed,
                          int max_restarts, int *out) {
    uint64_t rng = seed;
    uint64_t full = (1ULL << P) - 1;
    for (int r = 1; r <= max_restarts; r++) {
        uint64_t rem = Amask, seen = 0;
        int s = 0, placed = 0;
        while (rem) {
            uint64_t rot = s ? ((seen >> s) | (seen << (P - s))) & full : seen;
            uint64_t cand = rem & ~rot;
            if (!cand) break;
            int nc = __builtin_popcountll(cand);
            int k = (int)(((rng_next(rng) >> 32) * (uint64_t)nc) >> 32);
#ifdef __BMI2__
            uint64_t bit = _pdep_u64(1ULL << k, cand);
#else
            uint64_t bit = cand;
            while (k--) bit &= bit - 1;
            bit &= ~(bit - 1);
#endif
            int a = __builtin_ctzll(bit);
            rem &= ~bit;
            s += a; if (s >= P) s -= P;
            seen |= 1ULL << s;
            out[placed++] = a;
        }
        if (placed == t) return r;
    }
    return 0;
}

// Verify an ordering from the definition (permutation + distinct sums).
static bool verify_ordering_def(uint64_t Amask, const int *ord, int t) {
    uint64_t got = 0, seen = 0;
    int s = 0;
    for (int i = 0; i < t; i++) {
        if (ord[i] < 1 || ord[i] >= P) return false;
        got |= 1ULL << ord[i];
        s += ord[i]; if (s >= P) s -= P;
        if (seen >> s & 1ULL) return false;
        seen |= 1ULL << s;
    }
    return got == Amask;
}

static double now_sec() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: verify_independent <p> <t> [--complement] "
                        "[--shard i/N] [--limit-combos K] [--no-witness] "
                        "[--max-restarts R] [--only-s S] [--expect-orbits N] "
                        "[--expect-mask-sum HEX] [--expect-mask-xor HEX] "
                        "[--json receipt.json]\n");
        return 2;
    }
    P = atoi(argv[1]);
    int t = atoi(argv[2]);
    N = P - 1;
    if (P < 3 || P > 62 || t < 1 || t > P - 1) { fprintf(stderr, "bad p/t\n"); return 2; }
    bool complement = false, witness = true;
    int shard = 0, shards = 1, max_restarts = 10000, only_s = -1;
    uint64_t limit = 0;
    const char *json_path = nullptr;
    std::string expect_orbits, expect_mask_sum, expect_mask_xor;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--complement")) complement = true;
        else if (!strcmp(argv[i], "--no-witness")) witness = false;
        else if (!strcmp(argv[i], "--shard") && i + 1 < argc)
            sscanf(argv[++i], "%d/%d", &shard, &shards);
        else if (!strcmp(argv[i], "--limit-combos") && i + 1 < argc)
            limit = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--only-s") && i + 1 < argc)
            only_s = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-restarts") && i + 1 < argc)
            max_restarts = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--expect-orbits") && i + 1 < argc)
            expect_orbits = argv[++i];
        else if (!strcmp(argv[i], "--expect-mask-sum") && i + 1 < argc)
            expect_mask_sum = argv[++i];
        else if (!strcmp(argv[i], "--expect-mask-xor") && i + 1 < argc)
            expect_mask_xor = argv[++i];
        else if (!strcmp(argv[i], "--json") && i + 1 < argc)
            json_path = argv[++i];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (shards < 1 || shard < 0 || shard >= shards) { fprintf(stderr, "bad shard\n"); return 2; }

    int g = primitive_root(P);
    if (g < 0) { fprintf(stderr, "no primitive root (p not prime?)\n"); return 2; }
    {
        long long cur = 1;
        for (int x = 0; x < N; x++) {
            val_of_log[x] = (int)cur;
            log_of_val[(int)cur] = x;
            cur = cur * g % P;
        }
        for (int x = 0; x < N; x++)
            for (int v = 1; v < P; v++)
                trans_pos[x][v] = (uint8_t)((log_of_val[v] + x) % N);
        perm_chunks = (N + 7) / 8;
        for (int c = 0; c < 8; c++)
            for (int b = 0; b < 256; b++) {
                uint64_t o = 0;
                for (int i = 0; i < 8; i++) if (b >> i & 1) {
                    int x = c * 8 + i;
                    if (x < N) o |= 1ULL << val_of_log[x];
                }
                perm_tab[c][b] = o;
            }
    }

    int k = complement ? (P - 1 - t) : t;   // enumerated set size (contains 1)
    int m = k - 1;                          // log-indices chosen from 1..n-1
    u128 total_combos = binom_big(N - 1, m);
    u128 expected_orbits = burnside_orbits(P, t);

    uint64_t combos = 0, orbits = 0, failures = 0, restarts_sum = 0, max_r = 0;
    uint64_t mask_sum = 0, mask_xor = 0, full_sum = 0, full_xor = 0;
    uint64_t full_mask = (P == 64) ? ~0ULL : ((1ULL << P) - 2);  // bits 1..p-1
    bool stopped_early = false;
    double t0 = now_sec();
    uint64_t next_progress = 100000000ULL;

    auto process = [&](uint64_t logmask, uint64_t valuemask, const int *idx) {
        if (!is_canonical_log(logmask, valuemask, idx, m)) return;
        orbits++;
        uint64_t mh = mix64(valuemask ^ 0x9e3779b97f4a7c15ULL);
        mask_sum += mh; mask_xor ^= mh;
        if (!witness) return;
        uint64_t Amask = complement ? (full_mask & ~valuemask) : valuemask;
        int ord[64];
        int r = (__builtin_popcountll(Amask) == t)
                    ? witness_greedy(Amask, t, mix64(valuemask ^ 0x475475475ULL),
                                     max_restarts, ord)
                    : 0;
        restarts_sum += (uint64_t)r;
        if ((uint64_t)r > max_r) max_r = r;
        uint64_t h = mix64(valuemask);
        h = mix64(h ^ Amask);
        if (!r || !verify_ordering_def(Amask, ord, t)) {
            failures++;
            fprintf(stderr, "FAILURE enum_mask=%llu (no witness within cap; "
                            "needs adjudication -- do not claim)\n",
                    (unsigned long long)valuemask);
            h = mix64(h ^ 0xFA11ULL);
        } else {
            for (int i = 0; i < t; i++) { h ^= (uint64_t)(ord[i] + 0x100); h *= 0x100000001b3ULL; }
        }
        full_sum += h; full_xor ^= h;
    };

    if (m == 0) {
        if (shard == 0) { combos = 1; int dummy[1] = {0}; process(1ULL, 0b10ULL, dummy); }
    } else {
        // Shard by smallest chosen log-index s: shard i owns s % shards == i.
        for (int s = 1; s <= N - m && !stopped_early; s++) {
            if (s % shards != shard) continue;
            if (only_s >= 0 && s != only_s) continue;
            int idx[64];
            for (int i = 0; i < m; i++) idx[i] = s + i;
            uint64_t logmask = 1ULL, valuemask = 0b10ULL;
            for (int i = 0; i < m; i++) {
                logmask |= 1ULL << idx[i];
                valuemask |= 1ULL << val_of_log[idx[i]];
            }
            while (true) {
                combos++;
                process(logmask, valuemask, idx);
                if (limit && combos >= limit) { stopped_early = true; break; }
                if (combos >= next_progress) {
                    double dt = now_sec() - t0;
                    fprintf(stderr, "shard %d/%d combos=%llu orbits=%llu "
                                    "rate=%.0f combos/s elapsed=%.0fs\n",
                            shard, shards, (unsigned long long)combos,
                            (unsigned long long)orbits, combos / dt, dt);
                    next_progress += 100000000ULL;
                }
                // Lexicographic next combination, keeping idx[0] == s.
                int i = m - 1;
                while (i >= 1 && idx[i] == (N - 1) - (m - 1 - i)) i--;
                if (i < 1) {
                    if (m == 1) break;             // single index exhausted
                    if (idx[0] != s) break;
                    // m >= 2 and suffix exhausted for this s
                    break;
                }
                for (int j = i; j < m; j++) {
                    logmask &= ~(1ULL << idx[j]);
                    valuemask &= ~(1ULL << val_of_log[idx[j]]);
                }
                idx[i]++;
                for (int j = i + 1; j < m; j++) idx[j] = idx[j - 1] + 1;
                for (int j = i; j < m; j++) {
                    logmask |= 1ULL << idx[j];
                    valuemask |= 1ULL << val_of_log[idx[j]];
                }
            }
        }
    }

    double dt = now_sec() - t0;
    bool complete = !stopped_early && only_s < 0;  // stratum != layer
    bool count_ok = complete && shards == 1 &&
                    (u128)orbits == expected_orbits &&
                    (u128)combos == total_combos;
    printf("independent p=%d t=%d complement=%d shard=%d/%d only_s=%d complete=%d "
           "combos=%llu orbits=%llu failures=%llu max_restarts=%llu "
           "mean_restarts=%.4f mask_sum=%016llx mask_xor=%016llx "
           "full_sum=%016llx full_xor=%016llx seconds=%.3f "
           "combos_per_sec=%.0f orbits_per_sec=%.0f burnside=%s%s\n",
           P, t, complement ? 1 : 0, shard, shards, only_s, complete ? 1 : 0,
           (unsigned long long)combos, (unsigned long long)orbits,
           (unsigned long long)failures, (unsigned long long)max_r,
           orbits ? (double)restarts_sum / (double)orbits : 0.0,
           (unsigned long long)mask_sum, (unsigned long long)mask_xor,
           (unsigned long long)full_sum, (unsigned long long)full_xor, dt,
           dt > 0 ? combos / dt : 0.0, dt > 0 ? orbits / dt : 0.0,
           to_str(expected_orbits).c_str(),
           stopped_early ? " [LIMITED: counts meaningless]" : "");
    if (complete && shards == 1 && !count_ok)
        printf("MISMATCH: orbits/combos != Burnside/total -- coverage NOT certified\n");

    if (json_path) {
        FILE *f = fopen(json_path, "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", json_path); return 2; }
        fprintf(f, "{\n  \"verifier\": \"verify_independent.cpp (discrete-log "
                   "Z_{p-1} translation canonicality, lexicographic "
                   "log-index enumeration, PCG greedy witness)\",\n");
        fprintf(f, "  \"p\": %d, \"t\": %d, \"complement\": %s, \"witness\": %s,\n",
                P, t, complement ? "true" : "false", witness ? "true" : "false");
        fprintf(f, "  \"shard\": %d, \"shards\": %d, \"complete\": %s,\n",
                shard, shards, complete ? "true" : "false");
        fprintf(f, "  \"combos\": %llu, \"total_combos\": %s,\n",
                (unsigned long long)combos, to_str(total_combos).c_str());
        fprintf(f, "  \"orbits\": %llu, \"burnside_orbits\": %s,\n",
                (unsigned long long)orbits, to_str(expected_orbits).c_str());
        fprintf(f, "  \"failures\": %llu, \"max_restarts\": %llu,\n",
                (unsigned long long)failures, (unsigned long long)max_r);
        fprintf(f, "  \"mask_sum\": \"%016llx\", \"mask_xor\": \"%016llx\",\n",
                (unsigned long long)mask_sum, (unsigned long long)mask_xor);
        fprintf(f, "  \"full_sum\": \"%016llx\", \"full_xor\": \"%016llx\",\n",
                (unsigned long long)full_sum, (unsigned long long)full_xor);
        fprintf(f, "  \"seconds\": %.3f,\n", dt);
        fprintf(f, "  \"author\": \"Nicolas Iglesias Garcia (@nicogarrr)\"\n}\n");
        fclose(f);
    }

    if (failures) return 1;
    if (!expect_orbits.empty()) {
        u128 want = 0;
        for (char c : expect_orbits) if (c >= '0' && c <= '9') want = want * 10 + (c - '0');
        if ((u128)orbits != want) { printf("MISMATCH expect-orbits\n"); return 1; }
    }
    if (!expect_mask_sum.empty() &&
        mask_sum != strtoull(expect_mask_sum.c_str(), nullptr, 16)) {
        printf("MISMATCH expect-mask-sum\n"); return 1;
    }
    if (!expect_mask_xor.empty() &&
        mask_xor != strtoull(expect_mask_xor.c_str(), nullptr, 16)) {
        printf("MISMATCH expect-mask-xor\n"); return 1;
    }
    if (complete && shards == 1 && !count_ok) return 1;
    return 0;
}
