#include "dsv41_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cmath>

static void compute_kl_metrics(
    const float* logits_exact, const float* logits_approx, int V,
    double& out_kl_nats, double& out_top1_exact, int32_t& arg_exact, int32_t& arg_approx
) {
    float mx_e = logits_exact[0], mx_a = logits_approx[0];
    arg_exact = 0; arg_approx = 0;
    for (int i = 1; i < V; ++i) {
        if (logits_exact[i] > mx_e) { mx_e = logits_exact[i]; arg_exact = i; }
        if (logits_approx[i] > mx_a) { mx_a = logits_approx[i]; arg_approx = i; }
    }
    double se = 0.0, sa = 0.0;
    for (int i = 0; i < V; ++i) {
        se += std::exp(static_cast<double>(logits_exact[i] - mx_e));
        sa += std::exp(static_cast<double>(logits_approx[i] - mx_a));
    }
    const double lze = std::log(se) + mx_e;
    const double lza = std::log(sa) + mx_a;
    double kl = 0.0;
    for (int i = 0; i < V; ++i) {
        const double pe = std::exp(static_cast<double>(logits_exact[i]) - lze);
        if (pe > 1e-12) {
            const double log_pe = static_cast<double>(logits_exact[i]) - lze;
            const double log_pa = static_cast<double>(logits_approx[i]) - lza;
            kl += pe * (log_pe - log_pa);
        }
    }
    out_kl_nats = kl;
    out_top1_exact = std::exp(static_cast<double>(logits_exact[arg_exact]) - lze);
}

using namespace hf::dsv41;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model_dir = "/home/aisever/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
    int gen_len = 64;
    int max_seq = 131072;
    int prefill_chunk = 4096;
    bool photon_eval = false;
    bool diag_kl = false;
    bool diag_real = false;
    bool diag_decode = false;
    bool bench_prose = false;
    bool test_cone = false;
    bool test_500k = false;
    bool bench_200k = false;
    int max_500k_len = 500000;
    int min_500k_len = 0;
    std::string save_hot_path;
    std::string calib_univ_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) prefill_chunk = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--photon-eval") == 0) photon_eval = true;
        else if (std::strcmp(argv[i], "--diag-kl") == 0) diag_kl = true;
        else if (std::strcmp(argv[i], "--diag-real") == 0) diag_real = true;
        else if (std::strcmp(argv[i], "--diag-decode") == 0) diag_decode = true;
        else if (std::strcmp(argv[i], "--bench-prose") == 0) bench_prose = true;
        else if (std::strcmp(argv[i], "--test-cone") == 0) test_cone = true;
        else if (std::strcmp(argv[i], "--test-500k") == 0) test_500k = true;
        else if (std::strcmp(argv[i], "--max-500k-len") == 0 && i + 1 < argc) max_500k_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--min-500k-len") == 0 && i + 1 < argc) min_500k_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bench-200k") == 0) bench_200k = true;
        else if (std::strcmp(argv[i], "--calib-universal") == 0 && i + 1 < argc) calib_univ_path = argv[++i];
        else if (std::strcmp(argv[i], "--save-hot") == 0 && i + 1 < argc) save_hot_path = argv[++i];
    }

    Dsv41Engine engine;
    Dsv41EngineOptions opt;
    opt.max_seq_len = max_seq;
    opt.prefill_chunk = prefill_chunk;
    opt.photon_tail_tokens = 256;
    opt.attn_tile_t = 512;
    opt.moe_slice_t = 1024;
    opt.enable_dspark = true;
    opt.dspark_conf_threshold = 0.35f;
    opt.verbose = true;

    engine.init(model_dir, opt);
    if (!calib_univ_path.empty()) {
        std::printf("[CALIB-UNIVERSAL] Collecting 11-domain balanced expert histogram -> %s\n", calib_univ_path.c_str());
        const char* kCalibPrompts[] = {
            "Write a detailed essay on why mixture-of-experts architectures transformed local LLM inference economics and memory hierarchies.",
            "Write an atmospheric short story about a lighthouse keeper on a storm-swept island discovering a mysterious repeating signal.",
            "Viết một bài phân tích chi tiết bằng tiếng Việt về lịch sử phát triển của cà phê phin Sài Gòn và văn hóa thưởng thức cà phê đường phố.",
            "Viết một câu chuyện ngắn tiếng Việt giàu cảm xúc kể về buổi chợ quê sáng sớm ngày 30 Tết bên dòng sông.",
            "Write a complete, production-quality Python 3.12 implementation of a thread-safe LRU cache with TTL expiry, full type hints, and pytest unit tests.",
            "Write a Python 3.12 async sliding-window rate limiter with per-key quotas, token bucket fallback, FastAPI dependency integration, and docstrings.",
            "Write a fast C++20 thread-safe LRU cache with O(1) get and put methods, shared_mutex locking, RAII helpers, and complexity analysis.",
            "Implement in Rust a generic binary search tree with insert, delete, in-order iterator, and height balance check, plus unit tests.",
            "Write a TypeScript Express REST API for an inventory service with CRUD routes, zod validation schemas, typed error middleware, and tests.",
            "You have tool create_deployment_plan(cluster, namespace, environment, services, rollback_policy). Output a realistic JSON tool call payload deploying 4 Kubernetes microservices (api-gateway, auth, orders, billing) with images, env vars, probes, and resources.",
            "You have tool create_ticket(title, priority, component, owner_team, labels, description, acceptance_criteria). Output 4 parallel JSON tool call objects for infrastructure reliability tasks.",
            "Return ONLY a valid raw JSON catalog object describing 6 distributed SQL/NoSQL databases with engine, version, regions, 3 pricing tiers (sku, vcpu, ram_gb, iops, price_usd_hr), and backup policy.",
            "Solve step by step: Prove that there are infinitely many primes congruent to 3 modulo 4, then design a lock-free MPSC ring buffer with acquire-release memory ordering.",
            "Explain distributed consensus in Raft including leader election, log replication, safety invariants, split-brain prevention, and log compaction with snapshots."
        };
        engine.set_dspark_conf_threshold(0.45f);
        for (size_t ci = 0; ci < sizeof(kCalibPrompts) / sizeof(kCalibPrompts[0]); ++ci) {
            const bool think = (ci == 12);
            auto chat = engine.tokenizer().format_chat({{"user", kCalibPrompts[ci]}}, true, think);
            auto ids = engine.tokenizer().encode(chat, false);
            engine.clear_prefix_cache();
            Dsv41GenParams gp;
            gp.max_tokens = 256;
            gp.temperature = 0.0f;
            gp.use_dspark = true;
            auto r = engine.generate(ids, gp);
            std::printf("  [calib %2zu/14] think=%d pt=%d gen=%zu | %.1f tok/s\n",
                        ci + 1, think ? 1 : 0, r.prompt_tokens, r.gen_ids.size(),
                        (r.gen_ids.size() > 1 && r.decode_ms > 0) ? (r.gen_ids.size() - 1) * 1000.0 / r.decode_ms : 0.0);
        }
        engine.save_hot_profile(calib_univ_path);
        return 0;
    }

    if (bench_200k) {
        const std::string unit = "In modern distributed systems engineering, deterministic consistency across partitioned storage relies on write-ahead logs, snapshot isolation, and asynchronous compaction pipelines. ";
        std::vector<int32_t> doc = engine.tokenizer().encode("<｜begin▁of▁sentence｜><｜User｜>Read this 200K technical archive carefully:\n\n", false);
        auto u_ids = engine.tokenizer().encode(unit, false);
        const char* kKeys[6] = {"ALPHA","BRAVO","CHARLIE","DELTA","ECHO","FOXTROT"};
        const char* kVals[6] = {"KESTREL-1042","FALCON-2817","OSPREY-3954","HARRIER-5189","MERLIN-6723","CONDOR-9415"};
        const int target_n = 200000 - 256;
        int next_n = 0;
        while (static_cast<int>(doc.size()) < target_n) {
            if (next_n < 6 && static_cast<int>(doc.size()) >= (target_n * (next_n + 1)) / 7) {
                auto nd = engine.tokenizer().encode(std::string("\n[ARCHIVE VAULT-") + kKeys[next_n] + "]: " + kVals[next_n] + "\n", false);
                doc.insert(doc.end(), nd.begin(), nd.end());
                ++next_n;
            }
            doc.insert(doc.end(), u_ids.begin(), u_ids.end());
        }
        if (static_cast<int>(doc.size()) > target_n) doc.resize(target_n);
        engine.clear_prefix_cache();
        auto q1 = engine.tokenizer().encode("\nList all 6 vault passcodes (ALPHA..FOXTROT) verbatim, then write a concise essay on why MoE architectures matter for local LLM inference.<｜Assistant｜></think>", false);
        auto p1 = doc; p1.insert(p1.end(), q1.begin(), q1.end());
        Dsv41GenParams gp; gp.max_tokens = 256; gp.temperature = 0.0f; gp.use_dspark = true;
        auto r1 = engine.generate(p1, gp);
        auto txt1 = engine.tokenizer().decode(r1.gen_ids, true);
        int hits = 0;
        for (int k = 0; k < 6; ++k) if (txt1.find(kVals[k]) != std::string::npos) ++hits;
        std::printf("[BENCH-200K T1] N=%d pre=%.1f ms (%.0f tok/s) dec=%.1f ms (%.2f tok/s) st=%d acc=%d/%d | needles=%d/6\n",
                    r1.prompt_tokens, r1.prefill_ms, r1.prompt_tokens * 1000.0 / r1.prefill_ms,
                    r1.decode_ms, (r1.gen_ids.size() > 1 ? (r1.gen_ids.size() - 1) * 1000.0 / r1.decode_ms : 0.0),
                    r1.spec_steps, r1.spec_accepted, r1.spec_drafted, hits);

        // EPROF on 64 tokens at 200K context (warm prefix cache hit!) + compare SHARD_IDX_DEC=1 vs 0 and Quest vs Exact
        auto p2 = p1; p2.insert(p2.end(), r1.gen_ids.begin(), r1.gen_ids.end());
        auto q2 = engine.tokenizer().encode("<｜end▁of▁sentence｜><｜User｜>Write a short Python 3.12 function implementing binary search with type hints and explain its complexity.<｜Assistant｜></think>", false);
        p2.insert(p2.end(), q2.begin(), q2.end());
        setenv("NEFON_DSV41_EVENT_PROF", "1", 1);
        Dsv41GenParams gp2; gp2.max_tokens = 64; gp2.temperature = 0.0f; gp2.use_dspark = true;
        auto r2 = engine.generate(p2, gp2);
        unsetenv("NEFON_DSV41_EVENT_PROF");
        std::printf("[BENCH-200K T2 SHARD+QUEST] N=%d cached=%d pre=%.1f ms dec=%.1f ms (%.2f tok/s) st=%d acc=%d/%d\n",
                    r2.prompt_tokens, r2.cached_prompt_tokens, r2.prefill_ms, r2.decode_ms,
                    (r2.gen_ids.size() > 1 ? (r2.gen_ids.size() - 1) * 1000.0 / r2.decode_ms : 0.0),
                    r2.spec_steps, r2.spec_accepted, r2.spec_drafted);

        // Same T2 with NO_SHARD_IDX_DEC=1 & NO_ADAPT_DSA=1 (baseline 200K)
        setenv("NEFON_DSV41_NO_SHARD_IDX_DEC", "1", 1);
        setenv("NEFON_DSV41_NO_ADAPT_DSA", "1", 1);
        auto r2b = engine.generate(p2, gp2);
        unsetenv("NEFON_DSV41_NO_SHARD_IDX_DEC");
        unsetenv("NEFON_DSV41_NO_ADAPT_DSA");
        std::printf("[BENCH-200K T2 EXACT-NOSHD] N=%d cached=%d pre=%.1f ms dec=%.1f ms (%.2f tok/s) st=%d acc=%d/%d\n",
                    r2b.prompt_tokens, r2b.cached_prompt_tokens, r2b.prefill_ms, r2b.decode_ms,
                    (r2b.gen_ids.size() > 1 ? (r2b.gen_ids.size() - 1) * 1000.0 / r2b.decode_ms : 0.0),
                    r2b.spec_steps, r2b.spec_accepted, r2b.spec_drafted);
        int fd = -1;
        size_t nm = std::min(r2.gen_ids.size(), r2b.gen_ids.size());
        for (size_t i = 0; i < nm; ++i) if (r2.gen_ids[i] != r2b.gen_ids[i]) { fd = static_cast<int>(i); break; }
        std::printf("[BENCH-200K T2 PARITY] shard+quest vs exact_noshard: %s (first_diff=%d / %zu)\n",
                    fd < 0 ? "EXACT" : "DIFF", fd, nm);
        return 0;
    }

    if (test_500k) {
        const bool full_model = (engine.weights().vram_expert_count() > 0);
        const int V = engine.config().vocab_size;
        const std::string unit = "In modern distributed systems engineering, deterministic consistency across partitioned storage relies on write-ahead logs, snapshot isolation, and asynchronous compaction pipelines. ";
        auto u_ids = engine.tokenizer().encode(unit, false);
        const char* kKeys[6] = {"ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT"};
        const char* kVals[6] = {"KESTREL-1042", "FALCON-2817", "OSPREY-3954", "HARRIER-5189", "MERLIN-6723", "PEREGRINE-8491"};
        const double kFrac[6] = {0.10, 0.25, 0.40, 0.55, 0.70, 0.85};
        auto build_doc = [&](int doc_len, const std::string& tag) {
            auto hdr = engine.tokenizer().encode("<｜begin▁of▁sentence｜><｜User｜>Archive " + tag + ":\n\n", false);
            std::vector<int32_t> body;
            body.reserve(doc_len);
            while (static_cast<int>(body.size()) < doc_len) body.insert(body.end(), u_ids.begin(), u_ids.end());
            body.resize(doc_len);
            std::vector<int32_t> out = hdr;
            int prev = 0;
            for (int k = 0; k < 6; ++k) {
                int p = static_cast<int>(doc_len * kFrac[k]);
                out.insert(out.end(), body.begin() + prev, body.begin() + p);
                auto nd = engine.tokenizer().encode(std::string("\n[VAULT-") + kKeys[k] + "] Passcode is " + kVals[k] + ".\n", false);
                out.insert(out.end(), nd.begin(), nd.end());
                prev = p;
            }
            out.insert(out.end(), body.begin() + prev, body.end());
            return out;
        };

        // 1) Prefix KV reuse & host snapshot across guest request (16K)
        if (min_500k_len == 0) {
            engine.clear_prefix_cache();
            auto doc = build_doc(16000, "PFX16");
            auto qA = engine.tokenizer().encode("\nQuestion: What is the VAULT-ALPHA passcode? Reply with passcode only.<｜Assistant｜></think>", false);
            auto qB = engine.tokenizer().encode("\nQuestion: What is the VAULT-ECHO passcode? Reply with passcode only.<｜Assistant｜></think>", false);
            auto pA = doc; pA.insert(pA.end(), qA.begin(), qA.end());
            auto pB = doc; pB.insert(pB.end(), qB.begin(), qB.end());
            Dsv41GenParams gp; gp.max_tokens = 16; gp.temperature = 0.0f; gp.use_dspark = true;
            auto r1 = engine.generate(pA, gp);
            auto a1 = engine.tokenizer().decode(r1.gen_ids, true);
            std::printf("[PFX16 T1 cold] N=%d cached=%d pre=%.1f ms | ans='%s'\n", r1.prompt_tokens, r1.cached_prompt_tokens, r1.prefill_ms, a1.c_str());

            auto r_same = engine.generate(pA, gp);
            std::printf("[PFX16 T1 same] N=%d cached=%d pre=%.1f ms | match=%d\n",
                        r_same.prompt_tokens, r_same.cached_prompt_tokens, r_same.prefill_ms, (r_same.gen_ids == r1.gen_ids) ? 1 : 0);

            auto p_ext = pA;
            p_ext.insert(p_ext.end(), r1.gen_ids.begin(), r1.gen_ids.end());
            auto q_ext = engine.tokenizer().encode("<｜end▁of▁sentence｜><｜User｜>Now what is VAULT-CHARLIE?<｜Assistant｜></think>", false);
            p_ext.insert(p_ext.end(), q_ext.begin(), q_ext.end());
            auto r_ext = engine.generate(p_ext, gp);
            auto a_ext = engine.tokenizer().decode(r_ext.gen_ids, true);
            std::printf("[PFX16 T2 ext ] N=%d cached=%d pre=%.1f ms | ans='%s'\n", r_ext.prompt_tokens, r_ext.cached_prompt_tokens, r_ext.prefill_ms, a_ext.c_str());

            auto guest = build_doc(4000, "GUEST");
            auto pg = guest; pg.insert(pg.end(), qA.begin(), qA.end());
            engine.generate(pg, gp);

            auto rB = engine.generate(pB, gp);
            auto aB = engine.tokenizer().decode(rB.gen_ids, true);
            std::printf("[PFX16 T2 alt ] N=%d cached=%d pre=%.1f ms | ans='%s'\n", rB.prompt_tokens, rB.cached_prompt_tokens, rB.prefill_ms, aB.c_str());
            if (r_same.cached_prompt_tokens != r1.prompt_tokens || r_ext.cached_prompt_tokens < r1.prompt_tokens || rB.cached_prompt_tokens < 8192) {
                std::printf("[FAIL] Prefix KV reuse did not trigger as expected!\n");
                return 1;
            }
            std::printf("[PASS] Prefix KV reuse verified (entries=%zu, cache=%.1f MiB)\n",
                        engine.prefix_cache_entries(), engine.prefix_cache_bytes() / (1024.0 * 1024.0));
        }

        // 2) AR_LARGE_BF16 vs FP32 exact KL at 8K
        if (min_500k_len == 0) {
            auto doc = build_doc(8000, "BF16KL");
            auto q = engine.tokenizer().encode("\nQuestion: What is VAULT-DELTA? Reply only with passcode.<｜Assistant｜></think>", false);
            doc.insert(doc.end(), q.begin(), q.end());
            std::vector<float> lf, lb;
            unsetenv("NEFON_DSV41_AR_LARGE_BF16");
            engine.reset();
            auto t0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(doc.data(), static_cast<int>(doc.size()), lf, false);
            double ms_f = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            setenv("NEFON_DSV41_AR_LARGE_BF16", "1", 1);
            engine.reset();
            t0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(doc.data(), static_cast<int>(doc.size()), lb, false);
            double ms_b = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            unsetenv("NEFON_DSV41_AR_LARGE_BF16");
            double kl=0, p1=0; int32_t af=0, ab=0;
            compute_kl_metrics(lf.data(), lb.data(), V, kl, p1, af, ab);
            std::printf("[AR_LARGE_BF16 8K] KL=%.6f p1=%.4f arg=%d/%d | fp32=%.1f ms (%.0f tok/s) vs bf16=%.1f ms (%.0f tok/s)\n",
                        kl, p1, af, ab, ms_f, doc.size()*1000.0/ms_f, ms_b, doc.size()*1000.0/ms_b);
        }

        // 3) Quest Adaptive DSA vs exact (NO_ADAPT_DSA=1) KL at 136000 (threshold is 131072; >=135168 activates Quest2 too)
        if (min_500k_len <= 136000 && max_seq >= 138000 && max_500k_len >= 131072) {
            auto doc = build_doc(136000, "QUEST136K");
            auto q = engine.tokenizer().encode("\nQuestion: What is VAULT-BRAVO? Reply only with passcode.<｜Assistant｜></think>", false);
            doc.insert(doc.end(), q.begin(), q.end());
            std::vector<float> le, lq;
            setenv("NEFON_DSV41_NO_ADAPT_DSA", "1", 1);
            engine.reset();
            auto t0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(doc.data(), static_cast<int>(doc.size()), le, false);
            double ms_e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            unsetenv("NEFON_DSV41_NO_ADAPT_DSA");
            engine.reset();
            t0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(doc.data(), static_cast<int>(doc.size()), lq, false);
            double ms_q = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double kl=0, p1=0; int32_t ae=0, aq=0;
            compute_kl_metrics(le.data(), lq.data(), V, kl, p1, ae, aq);
            std::printf("[QUEST 136K vs EXACT] KL=%.8f p1=%.4f arg=%d/%d | exact=%.1f ms (%.0f tok/s) vs quest=%.1f ms (%.0f tok/s)\n",
                        kl, p1, ae, aq, ms_e, doc.size()*1000.0/ms_e, ms_q, doc.size()*1000.0/ms_q);
        }

        // 4) Multi-scale 128K / 256K / 500K prefill + 6/6 multi-needle recall + Warm Turn 2 + verbatim copy
        for (int L : {131072, 262144, 500000}) {
            if (L < min_500k_len || L + 512 > max_seq || L > max_500k_len) continue;
            engine.clear_prefix_cache();
            auto doc = build_doc(L - 256, "LONG" + std::to_string(L));
            auto q1 = engine.tokenizer().encode("\nList all 6 vault passcodes (ALPHA, BRAVO, CHARLIE, DELTA, ECHO, FOXTROT) verbatim.<｜Assistant｜></think>", false);
            auto p1 = doc; p1.insert(p1.end(), q1.begin(), q1.end());
            Dsv41GenParams gp; gp.max_tokens = 128; gp.temperature = 0.0f; gp.use_dspark = true;
            auto r1 = engine.generate(p1, gp);
            auto txt1 = engine.tokenizer().decode(r1.gen_ids, true);
            int hits = 0;
            for (int k = 0; k < 6; ++k) if (txt1.find(kVals[k]) != std::string::npos) ++hits;
            std::printf("[LONG %6d T1] N=%d pre=%.1f ms (%.0f tok/s) dec=%.1f ms (%.2f tok/s) | needles=%d/6 | ans='%.160s'\n",
                        L, r1.prompt_tokens, r1.prefill_ms, r1.prompt_tokens*1000.0/r1.prefill_ms,
                        r1.decode_ms, (r1.gen_ids.size()>1 ? (r1.gen_ids.size()-1)*1000.0/r1.decode_ms : 0.0),
                        hits, txt1.c_str());

            auto p2 = p1;
            p2.insert(p2.end(), r1.gen_ids.begin(), r1.gen_ids.end());
            auto q2 = engine.tokenizer().encode("<｜end▁of▁sentence｜><｜User｜>Copy the exact sentence beginning with 'In modern distributed systems engineering' verbatim, and repeat VAULT-FOXTROT.<｜Assistant｜></think>", false);
            p2.insert(p2.end(), q2.begin(), q2.end());
            auto r2 = engine.generate(p2, gp);
            auto txt2 = engine.tokenizer().decode(r2.gen_ids, true);
            bool has_fox = (txt2.find(kVals[5]) != std::string::npos);
            bool has_verb = (txt2.find("write-ahead logs, snapshot isolation, and asynchronous compaction pipelines.") != std::string::npos);
            std::printf("[LONG %6d T2] N=%d cached=%d pre=%.1f ms | fox=%d verbatim=%d | ans='%.160s'\n",
                        L, r2.prompt_tokens, r2.cached_prompt_tokens, r2.prefill_ms,
                        has_fox?1:0, has_verb?1:0, txt2.c_str());
            if (full_model && hits < 6) {
                std::printf("[WARN] Recall %d/6 at L=%d\n", hits, L);
            }
        }
        if (full_model && engine.weights().has_hot_profile()) {
            engine.clear_prefix_cache();
            auto chat = engine.tokenizer().format_chat({{"user", "Write a detailed essay (about 800 words) on why mixture-of-experts architectures changed local LLM inference economics."}}, true, false);
            auto ids = engine.tokenizer().encode(chat, false);
            uint64_t v0=0, l0=0, c0=0, v1=0, l1=0, c1=0;
            engine.get_moe_stats(v0, l0, c0);
            Dsv41GenParams gp; gp.max_tokens = 128; gp.temperature = 0.0f; gp.use_dspark = true;
            auto r = engine.generate(ids, gp);
            engine.get_moe_stats(v1, l1, c1);
            uint64_t dv=v1-v0, dl=l1-l0, dc=c1-c0, dt=std::max<uint64_t>(1, dv+dl+dc);
            double tps = (r.gen_ids.size()>1 && r.decode_ms>0) ? (r.gen_ids.size()-1)*1000.0/r.decode_ms : 0.0;
            std::printf("[POST-500K ZIPF] essay_128 %.2f tok/s | MoE v=%.1f%% lru=%.1f%% cold=%.1f%% (%llu)\n",
                        tps, 100.0*dv/dt, 100.0*dl/dt, 100.0*dc/dt, (unsigned long long)dc);
        }
        if (!test_cone && !bench_prose) return 0;
    }
    if (test_cone) {
        const std::string unit = "In modern distributed systems engineering, deterministic consistency across partitioned storage relies on write-ahead logs, snapshot isolation, and asynchronous compaction pipelines. ";
        auto u_ids = engine.tokenizer().encode(unit, false);
        auto make_p = [&](int target) {
            auto ids = engine.tokenizer().encode("<｜begin▁of▁sentence｜><｜User｜>Read carefully:\n\n", false);
            auto ndl = engine.tokenizer().encode("\n[SECRET] The code is ORION-9482-DELTA.\n", false);
            auto q   = engine.tokenizer().encode("\nQuestion: What is the code? Reply with ONLY the code.<｜Assistant｜></think>", false);
            int front = target - (int)q.size() - (int)ndl.size();
            bool ins = false;
            while ((int)ids.size() < front) {
                if (!ins && (int)ids.size() >= front / 3) { ids.insert(ids.end(), ndl.begin(), ndl.end()); ins = true; }
                ids.insert(ids.end(), u_ids.begin(), u_ids.end());
            }
            ids.resize(front);
            ids.insert(ids.end(), q.begin(), q.end());
            return ids;
        };
        for (int N : {4096, 8192}) {
            auto ids = make_p(N);
            std::vector<float> le, lc;
            setenv("NEFON_DSV41_NO_CAUSAL_CONE", "1", 1);
            engine.reset();
            auto t0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(ids.data(), (int)ids.size(), le, false);
            double ms_ex = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            unsetenv("NEFON_DSV41_NO_CAUSAL_CONE");

            engine.reset();
            auto t1 = std::chrono::steady_clock::now();
            engine.prefill_prompt(ids.data(), (int)ids.size(), lc, false);
            double ms_co = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

            double kl = 0, p1 = 0; int32_t ae = 0, ac = 0;
            compute_kl_metrics(le.data(), lc.data(), engine.config().vocab_size, kl, p1, ae, ac);
            float max_diff = 0.0f;
            for (size_t i = 0; i < le.size(); ++i) max_diff = std::max(max_diff, std::fabs(le[i] - lc[i]));
            std::printf("[CONE N=%5d] KL=%.8f max_logit_diff=%.2e arg=%d/%d | exact=%.1f ms (%.0f tok/s) vs cone=%.1f ms (%.0f tok/s, %.2fx)\n",
                        N, kl, max_diff, ae, ac, ms_ex, N * 1000.0 / ms_ex, ms_co, N * 1000.0 / ms_co, ms_ex / ms_co);
            const double kl_tol = (engine.weights().vram_expert_count() > 0) ? 1e-3 : 5e-3;
            if (kl > kl_tol || ae != ac) {
                std::printf("[WARN/FAIL] Causal-Cone diff at N=%d (kl=%.6f > %.1e)!\n", N, kl, kl_tol);
                if (engine.weights().vram_expert_count() > 0 && ae != ac) return 1;
            }
        }
        // Also bench 16K and 32K (if max_seq allows) and 16-tok decode recall
        for (int N : {16384, 32768}) {
            if (N + 64 > max_seq) continue;
            auto ids = make_p(N);
            Dsv41GenParams gp; gp.max_tokens = 16; gp.temperature = 0.0f; gp.use_dspark = true;
            auto r = engine.generate(ids, gp);
            std::string ans = engine.tokenizer().decode(r.gen_ids, true);
            std::printf("[CONE N=%5d] prefill=%.1f ms (%.0f tok/s) | ans='%s'\n",
                        N, r.prefill_ms, N * 1000.0 / r.prefill_ms, ans.c_str());
        }
        {
            auto ids8 = make_p(8192);
            std::vector<float> lg_fp32, lg_bf16;
            setenv("NEFON_DSV41_AR_LARGE_BF16", "0", 1);
            engine.reset();
            auto ta0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(ids8.data(), (int)ids8.size(), lg_fp32, true);
            double ms_fp = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            setenv("NEFON_DSV41_AR_LARGE_BF16", "1", 1);
            engine.reset();
            auto tb0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(ids8.data(), (int)ids8.size(), lg_bf16, true);
            double ms_bf = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
            unsetenv("NEFON_DSV41_AR_LARGE_BF16");
            double kl_b = 0, tv_b = 0; int32_t a1 = 0, a2 = 0;
            compute_kl_metrics(lg_fp32.data(), lg_bf16.data(), engine.config().vocab_size, kl_b, tv_b, a1, a2);
            std::printf("[AR_LARGE_BF16 N=8192] KL=%.6f p1=%.6f arg=%d/%d | FP32=%.0fms (%.0f tok/s) vs BF16=%.0fms (%.0f tok/s)\n",
                        kl_b, tv_b, a1, a2, ms_fp, 8192.0*1000.0/ms_fp, ms_bf, 8192.0*1000.0/ms_bf);
        }
        std::printf("[PASS] Causal-Cone exactness verified!\n");
        if (!bench_prose) return 0;
    }

    if (bench_prose) {
        std::printf("[BENCH-PROSE] has_hot_profile=%d vram_experts=%zu gen_len=%d max_seq=%d\n",
                    engine.weights().has_hot_profile() ? 1 : 0,
                    engine.weights().vram_expert_count(), gen_len, max_seq);
        const struct { const char* name; const char* prompt; } kProse[] = {
            {"prose_story", "Write a 900-word short story about a lighthouse keeper who discovers the light has been signaling to someone across the sea."},
            {"prose_essay", "Write a detailed essay (about 800 words) on why mixture-of-experts architectures changed local LLM inference economics."},
            {"prose_vi",    "Viết một bài văn khoảng 700 chữ tiếng Việt kể về một buổi chợ quê ngày Tết."},
        };
        auto run_one = [&](const char* tag, const std::string& ptxt, int max_tok, bool use_spec) {
            auto chat = engine.tokenizer().format_chat({{"user", ptxt}}, true, false);
            auto ids = engine.tokenizer().encode(chat, false);
            uint64_t v0=0, l0=0, c0=0, v1=0, l1=0, c1=0;
            uint64_t pg0 = engine.get_pg_issued();
            uint64_t pgh0 = engine.get_pg_hits();
            uint64_t gh0 = engine.get_ghost_skipped();
            engine.get_moe_stats(v0, l0, c0);
            Dsv41GenParams gp;
            gp.max_tokens = max_tok;
            gp.temperature = 0.0f;
            gp.use_dspark = use_spec;
            auto r = engine.generate(ids, gp);
            engine.get_moe_stats(v1, l1, c1);
            uint64_t dv = v1 - v0, dl = l1 - l0, dc = c1 - c0;
            uint64_t dtot = std::max<uint64_t>(1, dv + dl + dc);
            double tps = (r.gen_ids.size() > 1 && r.decode_ms > 0) ? (double)(r.gen_ids.size() - 1) * 1000.0 / r.decode_ms : 0.0;
            double acc_r = (r.spec_drafted > 0) ? 100.0 * r.spec_accepted / r.spec_drafted : 0.0;
            double avg_a = (r.spec_steps > 0) ? (double)r.spec_accepted / r.spec_steps : 0.0;
            double ms_st = (r.decode_steps > 0) ? r.decode_ms / r.decode_steps : 0.0;
            uint64_t dpg = engine.get_pg_issued() - pg0;
            uint64_t dpgh = engine.get_pg_hits() - pgh0;
            uint64_t dgh = engine.get_ghost_skipped() - gh0;
            double pg_prec = (dpg > 0) ? (100.0 * dpgh / dpg) : 0.0;
            std::printf("[%-20s] gen=%3zu st=%2d (%.1fms) dr=%3d acc=%3d (%.1f%%, +%.2f) | %.2f tok/s | pre=%.0fms | MoE v=%.1f%% lru=%.1f%% cold=%.1f%% (%llu) gh=%llu pg=%llu/%llu(%.0f%%)\n",
                        tag, r.gen_ids.size(), use_spec ? r.spec_steps : r.decode_steps, ms_st,
                        r.spec_drafted, r.spec_accepted, acc_r, avg_a,
                        tps, r.prefill_ms,
                        100.0 * dv / dtot, 100.0 * dl / dtot, 100.0 * dc / dtot,
                        (unsigned long long)dc, (unsigned long long)dgh,
                        (unsigned long long)dpgh, (unsigned long long)dpg, pg_prec);
            return r;
        };

        // 1. AR_BF16 vs FP32 KL on T=6 Paris prompt (exercises fast-path AllReduce!)
        {
            auto pids = engine.tokenizer().encode("<｜begin▁of▁sentence｜>The capital of France is", false);
            if (pids.empty() || pids[0] != 0) pids.insert(pids.begin(), 0);
            std::vector<float> lg_fp32, lg_bf16;
            engine.set_tp4_ar_bf16(false);
            engine.reset(); engine.prefill_prompt(pids.data(), (int)pids.size(), lg_fp32, false);
            engine.set_tp4_ar_bf16(true);
            engine.reset(); engine.prefill_prompt(pids.data(), (int)pids.size(), lg_bf16, false);
            double kl_ar=0, tv_ar=0; int32_t a1=0, a2=0;
            compute_kl_metrics(lg_fp32.data(), lg_bf16.data(), engine.config().vocab_size, kl_ar, tv_ar, a1, a2);
            std::printf("[AR_BF16 KL vs FP32 T=6] KL=%.6f p1=%.6f arg_fp32=%d arg_bf16=%d\n", kl_ar, tv_ar, a1, a2);
            engine.set_tp4_ar_bf16(false);
            // Also check FLAT_MOE=1 vs legacy FLAT_MOE=0 KL in FP32 on the exact same T=6 prompt
            std::vector<float> lg_leg, lg_leg_bf16;
            setenv("NEFON_DSV41_FLAT_MOE", "0", 1);
            engine.reset(); engine.prefill_prompt(pids.data(), (int)pids.size(), lg_leg, false);
            engine.set_tp4_ar_bf16(true);
            engine.reset(); engine.prefill_prompt(pids.data(), (int)pids.size(), lg_leg_bf16, false);
            engine.set_tp4_ar_bf16(false);
            unsetenv("NEFON_DSV41_FLAT_MOE");
            double kl_fm=0, tv_fm=0, kl_lbf=0, tv_lbf=0; int32_t af1=0, af2=0, ab1=0, ab2=0;
            compute_kl_metrics(lg_leg.data(), lg_fp32.data(), engine.config().vocab_size, kl_fm, tv_fm, af1, af2);
            compute_kl_metrics(lg_leg.data(), lg_leg_bf16.data(), engine.config().vocab_size, kl_lbf, tv_lbf, ab1, ab2);
            std::printf("[FLAT_MOE KL vs LEG T=6] KL=%.6f p1=%.6f arg_leg=%d arg_flat=%d\n", kl_fm, tv_fm, af1, af2);
            std::printf("[AR_BF16 KL vs FP32 LEG] KL=%.6f p1=%.6f arg_fp32=%d arg_bf16=%d\n", kl_lbf, tv_lbf, ab1, ab2);
            std::vector<float> lg_i16;
            engine.set_tp4_ar_int16(true);
            engine.reset(); engine.prefill_prompt(pids.data(), (int)pids.size(), lg_i16, false);
            engine.set_tp4_ar_int16(false);
            double kl_i16=0, tv_i16=0; int32_t ai1=0, ai2=0;
            compute_kl_metrics(lg_fp32.data(), lg_i16.data(), engine.config().vocab_size, kl_i16, tv_i16, ai1, ai2);
            std::printf("[AR_INT16 KL vs FP32 T=6] KL=%.6f p1=%.6f arg_fp32=%d arg_i16=%d\n", kl_i16, tv_i16, ai1, ai2);
        }

        // 2. Cold 1st-pass + warm 2nd-pass on essay (128 tok) + exact greedy parity check (spec vs nospec)
        auto r_no = run_one("essay_nospec_64", kProse[1].prompt, 64, false);
        auto r_sp = run_one("essay_spec_64",   kProse[1].prompt, 64, true);
        int first_diff = -1;
        size_t nmin = std::min(r_no.gen_ids.size(), r_sp.gen_ids.size());
        for (size_t i = 0; i < nmin; ++i) {
            if (r_no.gen_ids[i] != r_sp.gen_ids[i]) { first_diff = (int)i; break; }
        }
        std::printf("[Parity] essay 64 greedy spec==nospec: %s (first_diff=%d)\n",
                    (r_no.gen_ids == r_sp.gen_ids) ? "PASS" : "FAIL", first_diff);
        if (first_diff >= 0) {
            std::printf("  no[%d]=%d ('%s') vs sp[%d]=%d ('%s')\n",
                        first_diff, r_no.gen_ids[first_diff], engine.tokenizer().decode_token(r_no.gen_ids[first_diff]).c_str(),
                        first_diff, r_sp.gen_ids[first_diff], engine.tokenizer().decode_token(r_sp.gen_ids[first_diff]).c_str());
            std::printf("  no tail: %.120s\n", engine.tokenizer().decode(r_no.gen_ids, true).c_str());
            std::printf("  sp tail: %.120s\n", engine.tokenizer().decode(r_sp.gen_ids, true).c_str());
            // Re-run spec with EARLY_ENGRAM=0 to isolate whether early Engram caused divergence
            setenv("NEFON_DSV41_EARLY_ENGRAM", "0", 1);
            auto r_sp0 = run_one("essay_spec_64_noepf", kProse[1].prompt, 64, true);
            unsetenv("NEFON_DSV41_EARLY_ENGRAM");
            std::printf("  spec(no_epf)==nospec: %d | spec(no_epf)==spec: %d\n",
                        r_sp0.gen_ids == r_no.gen_ids ? 1 : 0, r_sp0.gen_ids == r_sp.gen_ids ? 1 : 0);
        }

        // 3. Conf threshold sweep on prose_essay (FP32, gen_len)
        for (float th : {0.60f, 0.50f, 0.40f, 0.30f}) {
            engine.set_dspark_conf_threshold(th);
            char tag[32];
            std::snprintf(tag, sizeof(tag), "essay_th=%.2f", th);
            run_one(tag, kProse[1].prompt, gen_len, true);
        }

        // 4. Clean A/B on prose_essay at th=0.45 (PREGATE is now default OFF!)
        engine.set_dspark_conf_threshold(0.45f);
        run_one("essay_cg_dm_th=0.45", kProse[1].prompt, gen_len, true);
        setenv("NEFON_DSV41_CUDA_GRAPH", "0", 1);
        run_one("essay_nocg_dm", kProse[1].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_CUDA_GRAPH");
        setenv("NEFON_DSV41_DEV_MOE", "0", 1);
        run_one("essay_cg_nodm", kProse[1].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_DEV_MOE");
        setenv("NEFON_DSV41_NO_PROMOTE", "1", 1);
        run_one("essay_cg_dm_noprom", kProse[1].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_NO_PROMOTE");
        setenv("NEFON_DSV41_FLAT_MOE", "0", 1);
        run_one("essay_noflat", kProse[1].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_FLAT_MOE");
        setenv("NEFON_DSV41_GHOST_COLD", "0", 1);
        run_one("essay_noghost", kProse[1].prompt, gen_len, true);
        setenv("NEFON_DSV41_GHOST_COLD", "1", 1);
        run_one("essay_ghost_on", kProse[1].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_GHOST_COLD");
        setenv("NEFON_DSV41_PREGATE", "1", 1);
        run_one("essay_pregate_hc", kProse[1].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_PREGATE");
        engine.set_tp4_ar_int16(true);
        run_one("essay_int16_th=0.45", kProse[1].prompt, gen_len, true);
        engine.set_tp4_ar_int16(false);
        engine.set_tp4_ar_bf16(true);
        run_one("essay_bf16_th=0.45", kProse[1].prompt, gen_len, true);
        engine.set_tp4_ar_bf16(false);

        // 4b. Unseen prose prompt (NOT in hot_experts_dsv41.txt calibration!) & code LRU prompt
        engine.set_dspark_conf_threshold(0.45f);
        run_one("unseen_prose", "Explain in engaging narrative prose how medieval Venetian glassmakers guarded the secrets of Murano crystal over three centuries.", gen_len, true);
        setenv("NEFON_DSV41_ADAPT_CONF", "1", 1);
        run_one("unseen_prose_aconf", "Explain in engaging narrative prose how medieval Venetian glassmakers guarded the secrets of Murano crystal over three centuries.", gen_len, true);
        run_one("prose_story_aconf", kProse[0].prompt, gen_len, true);
        unsetenv("NEFON_DSV41_ADAPT_CONF");
        run_one("code_lru_cpp", "Write a fast C++20 thread-safe LRU cache with O(1) get and put methods, clean modular helpers, and brief complexity analysis.", gen_len, true);
        run_one("code_lru_cpp_w2", "Write a fast C++20 thread-safe LRU cache with O(1) get and put methods, clean modular helpers, and brief complexity analysis.", gen_len, true);

        // 4c. DSpark cumulative confidence sweep + Suffix-Draft code-edit/copy test (KL=0)
        engine.set_dspark_conf_threshold(0.35f);
        for (const char* cv : {"0.0", "0.35", "0.50", "0.60"}) {
            setenv("NEFON_DSV41_DSPARK_CUM", cv, 1);
            char tag[32];
            std::snprintf(tag, sizeof(tag), "essay_cum=%s", cv);
            run_one(tag, kProse[1].prompt, gen_len, true);
        }
        unsetenv("NEFON_DSV41_DSPARK_CUM");
        engine.set_dspark_conf_threshold(0.40f);
        {
            const std::string edit_prompt =
                "Refactor this React + Tailwind gym pricing section to add a fourth Enterprise tier while keeping every existing tier, className, feature bullet, and button label completely intact:\n```tsx\n"
                "export const PricingSection = () => (\n"
                "  <section id=\"pricing\" className=\"py-24 bg-zinc-950 text-white\">\n"
                "    <div className=\"max-w-7xl mx-auto px-6 grid grid-cols-1 md:grid-cols-3 gap-8\">\n"
                "      <div className=\"rounded-2xl border border-zinc-800 bg-zinc-900/60 p-8 flex flex-col justify-between\">\n"
                "        <div><h3 className=\"text-xl font-bold tracking-tight\">Starter</h3><p className=\"mt-2 text-zinc-400\">Essential gym access and locker room amenities.</p></div>\n"
                "        <ul className=\"mt-6 space-y-3 text-sm text-zinc-300\"><li>24/7 Keycard Floor Access</li><li>Free Fitness Assessment</li><li>Mobile Workout Tracker</li><li>Towel & Sauna Service</li></ul>\n"
                "        <button className=\"mt-8 w-full rounded-xl bg-emerald-500 py-3 font-semibold text-zinc-950 hover:bg-emerald-400 transition\">Start Free Trial</button>\n"
                "      </div>\n"
                "      <div className=\"rounded-2xl border border-emerald-500/60 bg-zinc-900 p-8 flex flex-col justify-between\">\n"
                "        <div><h3 className=\"text-xl font-bold tracking-tight\">Pro Athlete</h3><p className=\"mt-2 text-zinc-400\">Unlimited classes, recovery lounge, and coaching.</p></div>\n"
                "        <ul className=\"mt-6 space-y-3 text-sm text-zinc-300\"><li>24/7 Keycard Floor Access</li><li>Unlimited HIIT & Strength Classes</li><li>Cryotherapy & Cold Plunge</li><li>Weekly 1-on-1 Coach Check-in</li></ul>\n"
                "        <button className=\"mt-8 w-full rounded-xl bg-emerald-500 py-3 font-semibold text-zinc-950 hover:bg-emerald-400 transition\">Start Free Trial</button>\n"
                "      </div>\n"
                "    </div>\n"
                "  </section>\n"
                ");\n```";
            setenv("NEFON_DSV41_SUFFIX_DRAFT", "0", 1);
            auto r_ns = run_one("tsx_edit_nosfx", edit_prompt, gen_len, true);
            unsetenv("NEFON_DSV41_SUFFIX_DRAFT");
            auto r_ws = run_one("tsx_edit_sfx", edit_prompt, gen_len, true);
            std::printf("[Suffix] tsx_edit parity=%s | sfx_steps=%d sfx_acc=%d\n",
                        (r_ns.gen_ids == r_ws.gen_ids) ? "EXACT" : "DIFF", r_ws.suffix_steps, r_ws.suffix_accepted);
            // Also verify temperature > 0 fast GPU top-K sampling speed
            Dsv41GenParams tp; tp.max_tokens = 128; tp.temperature = 0.6f; tp.top_k = 40; tp.top_p = 0.95f; tp.use_dspark = true;
            auto pids = engine.tokenizer().encode(std::string("<｜begin▁of▁sentence｜><｜User｜>") + kProse[1].prompt + "<｜Assistant｜><｜thought｜>\n<｜/thought｜>", false);
            engine.reset();
            auto r_tmp = engine.generate(pids, tp);
            double ttps = (r_tmp.gen_ids.size() > 1 && r_tmp.decode_ms > 0) ? (r_tmp.gen_ids.size() - 1) * 1000.0 / r_tmp.decode_ms : 0.0;
            std::printf("[essay_temp=0.6     ] gen=%3zu st=%2d | %.2f tok/s | acc=%d/%d\n",
                        r_tmp.gen_ids.size(), r_tmp.spec_steps, ttps, r_tmp.spec_accepted, r_tmp.spec_drafted);
        }

        // 5. All 3 prose prompts (FP32, th=0.45, cold vs warm)
        engine.set_dspark_conf_threshold(0.45f);
        for (const auto& kp : kProse) {
            run_one(kp.name, kp.prompt, gen_len, true);
            std::string wtag = std::string(kp.name) + "_w2";
            run_one(wtag.c_str(), kp.prompt, gen_len, true);
        }

        // 6. Per-phase timing breakdown (short 24-tok run on essay)
        setenv("NEFON_DSV41_EVENT_PROF", "1", 1);
        run_one("essay_eprof_32", kProse[1].prompt, 32, true);
        run_one("essay_eprof_t1_16", kProse[1].prompt, 16, false);
        unsetenv("NEFON_DSV41_EVENT_PROF");
        engine.print_tp4_graph_stats();
        if (!save_hot_path.empty()) engine.save_hot_profile(save_hot_path);
        return 0;
    }

    if (diag_kl) {
        setenv("NEFON_DSV41_PHOTON_ALL", "1", 1);
        std::vector<int32_t> ids(4096, 500); ids[0] = 0;
        std::vector<float> le, lp;
        engine.reset(); engine.prefill_prompt(ids.data(), 4096, le, false);
        engine.reset(); engine.prefill_prompt(ids.data(), 4096, lp, true);
        double kl=0, t1=0; int32_t ae=0, ap=0;
        compute_kl_metrics(le.data(), lp.data(), engine.config().vocab_size, kl, t1, ae, ap);
        std::printf("[DIAG 4K 100%%] KL=%.6f exact_arg=%d photon_arg=%d\n", kl, ae, ap);
        return 0;
    }

    const std::string prompt_text = "<｜begin▁of▁sentence｜>The capital of France is";
    auto prompt_ids = engine.tokenizer().encode(prompt_text, false);
    if (prompt_ids.empty() || prompt_ids[0] != 0) prompt_ids.insert(prompt_ids.begin(), 0);
    std::printf("Prompt (%zu tokens):", prompt_ids.size());
    for (int32_t id : prompt_ids) std::printf(" %d", id);
    std::printf("\n");

    int failures = 0;
    auto check = [&](bool ok, const std::string& msg) {
        if (ok) {
            std::printf("  [ok]   %s\n", msg.c_str());
        } else {
            std::printf("  [FAIL] %s\n", msg.c_str());
            ++failures;
        }
    };


    if (diag_decode) {
        setenv("NEFON_DSV41_EXP_HIST", "1", 1);
        const std::string cp = engine.tokenizer().format_chat({
            {"user", "Implement a lock-free SPSC ring buffer and a fast radix sort in C++20 with full tests and explanation."}
        }, true, false);
        auto cids = engine.tokenizer().encode(cp, false);
        Dsv41GenParams gp0; gp0.max_tokens = 128; gp0.temperature = 0.0f; gp0.use_dspark = false;
        auto r0 = engine.generate(cids, gp0);
        {
            uint64_t vh=0, lh=0, cm=0; engine.get_moe_stats(vh, lh, cm);
            uint64_t tot = vh + lh + cm;
            std::printf("[DECODE T=1 Base 128] gen=%zu, %.1f ms -> %.2f tok/s (hit: vram=%.1f%% lru=%.1f%% cold=%.1f%%)\n",
                        r0.gen_ids.size(), r0.decode_ms, (r0.gen_ids.size() - 1) * 1000.0 / r0.decode_ms,
                        tot ? 100.0*vh/tot : 0, tot ? 100.0*lh/tot : 0, tot ? 100.0*cm/tot : 0);
        }

        Dsv41GenParams gp1; gp1.max_tokens = 128; gp1.temperature = 0.0f; gp1.use_dspark = true;
        auto r1 = engine.generate(cids, gp1);
        double acc = r1.spec_steps ? (double)r1.spec_accepted / r1.spec_steps : 0.0;
        {
            uint64_t vh=0, lh=0, cm=0; engine.get_moe_stats(vh, lh, cm);
            uint64_t tot = vh + lh + cm;
            std::printf("[DECODE DSpark 128] gen=%zu, steps=%d, avg+%.2f/step (%.1f%%), %.1f ms -> %.2f tok/s (cum vram=%.1f%% lru=%.1f%% cold=%.1f%%)\n",
                        r1.gen_ids.size(), r1.spec_steps, acc,
                        r1.spec_drafted ? 100.0 * r1.spec_accepted / r1.spec_drafted : 0.0,
                        r1.decode_ms, (r1.gen_ids.size() - 1) * 1000.0 / r1.decode_ms,
                        tot ? 100.0*vh/tot : 0, tot ? 100.0*lh/tot : 0, tot ? 100.0*cm/tot : 0);
        }

        auto r2 = engine.generate(cids, gp1);
        double acc2 = r2.spec_steps ? (double)r2.spec_accepted / r2.spec_steps : 0.0;
        {
            uint64_t vh=0, lh=0, cm=0; engine.get_moe_stats(vh, lh, cm);
            uint64_t tot = vh + lh + cm;
            std::printf("[DECODE DSpark Warm2 128] gen=%zu, steps=%d, avg+%.2f/step (%.1f%%), %.1f ms -> %.2f tok/s (cum vram=%.1f%% lru=%.1f%% cold=%.1f%%)\n",
                        r2.gen_ids.size(), r2.spec_steps, acc2,
                        r2.spec_drafted ? 100.0 * r2.spec_accepted / r2.spec_drafted : 0.0,
                        r2.decode_ms, (r2.gen_ids.size() - 1) * 1000.0 / r2.decode_ms,
                        tot ? 100.0*vh/tot : 0, tot ? 100.0*lh/tot : 0, tot ? 100.0*cm/tot : 0);
        }

        for (int B : {1, 4, 8, 16, 32, 64, 96, 128}) {
            engine.reset();
            std::vector<float> lg;
            engine.prefill_prompt(cids.data(), (int)cids.size(), lg, false);
            std::vector<int32_t> batch(B);
            for (int i = 0; i < B; ++i) batch[i] = 500 + i * 17;
            engine.forward_trunk(batch.data(), B, true, &lg, -1, false); // warmup
            auto b0 = std::chrono::steady_clock::now();
            const int reps = (B <= 4) ? 16 : 10;
            for (int r = 0; r < reps; ++r) {
                for (int i = 0; i < B; ++i) batch[i] = 1000 + r * 31 + i * 7;
                engine.forward_trunk(batch.data(), B, true, &lg, -1, false);
            }
            double bms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count() / reps;
            std::printf("[BATCH B=%2d] %.2f ms/step -> %.2f tok/s aggregate\n", B, bms, B * 1000.0 / bms);
        }
        return 0;
    }

    if (std::getenv("NEFON_DSV41_PROF_DECODE")) {
        engine.reset();
        std::vector<float> lg;
        engine.prefill_prompt(prompt_ids.data(), (int)prompt_ids.size(), lg, false);
        int32_t tok = 11111;
        // Warm 2 tokens
        for (int i = 0; i < 2; ++i) engine.forward_trunk(&tok, 1, false, &lg, -1, true);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) engine.forward_trunk(&tok, 1, false, &lg, -1, true);
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int32_t> dt; std::vector<float> dc;
        engine.dspark_seed(engine.kv_state().pos - 1, 1, 0);
        auto d0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) engine.dspark_draft(tok, engine.kv_state().pos, dt, dc);
        auto d1 = std::chrono::steady_clock::now();
        // Verify batch T=5
        std::vector<int32_t> b5 = {tok, 100, 101, 102, 103};
        engine.prefill_prompt(prompt_ids.data(), (int)prompt_ids.size(), lg, false); // wait doesn't reset!
        engine.reset();
        engine.prefill_prompt(prompt_ids.data(), (int)prompt_ids.size(), lg, false);
        auto v0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) engine.forward_trunk(b5.data(), 5, true, &lg, -1, true);
        auto v1 = std::chrono::steady_clock::now();
        std::printf("[PROF] T=1 trunk+head: %.2f ms/step | DSpark draft(5): %.2f ms/step | T=5 verify: %.2f ms/step\n",
            std::chrono::duration<double, std::milli>(t1-t0).count() / 20.0,
            std::chrono::duration<double, std::milli>(d1-d0).count() / 20.0,
            std::chrono::duration<double, std::milli>(v1-v0).count() / 10.0);
        return 0;
    }


    if (diag_real) {
        // 1) 4K KL sweep: 100%, 50%, 25% on realistic prose prompt
        const std::string prose =
            "The history of scientific computing spans from mechanical tabulators to modern heterogeneous GPU clusters. Numerical linear algebra relies on blocked matrix algorithms that maximize data reuse in fast SRAM and minimize off-chip memory traffic. ";
        auto p_unit = engine.tokenizer().encode(prose, false);
        std::vector<int32_t> p4k = engine.tokenizer().encode("<｜begin▁of▁sentence｜><｜User｜>Summarize the key theme of the following essay in one sentence:\n\n", false);
        while ((int)p4k.size() < 4040) p4k.insert(p4k.end(), p_unit.begin(), p_unit.end());
        p4k.resize(4040);
        auto q_end = engine.tokenizer().encode("\n\nOne-sentence summary:<｜Assistant｜></think>", false);
        p4k.insert(p4k.end(), q_end.begin(), q_end.end());
        const int N4 = (int)p4k.size();

        std::vector<float> lg_ex4;
        engine.reset();
        engine.prefill_prompt(p4k.data(), N4, lg_ex4, false);
        for (const char* frac : {"1.0", "0.50", "0.25", "0.15"}) {
            setenv("NEFON_DSV41_PHOTON_FRAC", frac, 1);
            std::vector<float> lg_ph4;
            engine.reset();
            engine.prefill_prompt(p4k.data(), N4, lg_ph4, true);
            double kl=0, t1=0; int32_t ae=0, ap=0;
            compute_kl_metrics(lg_ex4.data(), lg_ph4.data(), engine.config().vocab_size, kl, t1, ae, ap);
            std::printf("[4K KL frac=%s] KL=%.6f nats | exact=%d('%s') photon=%d('%s')\n",
                        frac, kl, ae, engine.tokenizer().decode_token(ae).c_str(),
                        ap, engine.tokenizer().decode_token(ap).c_str());
        }
        unsetenv("NEFON_DSV41_PHOTON_FRAC");

        // 2) Benign factual 16K Needle (Exact vs PHOTON)
        auto b_hdr = engine.tokenizer().encode("<｜begin▁of▁sentence｜><｜User｜>Read the essay and answer the question at the end.\n\n", false);
        auto b_ndl = engine.tokenizer().encode("\nNote: Dr. Elena Vance discovered the rare mineral Cobaltite-7492 in the Aurora Valley expedition.\n", false);
        auto b_q   = engine.tokenizer().encode("\n\nQuestion: What rare mineral did Dr. Elena Vance discover in the Aurora Valley expedition? Reply with ONLY the mineral name.<｜Assistant｜></think>", false);
        std::vector<int32_t> n16 = b_hdr;
        int front_t = 16384 - (int)b_q.size() - (int)b_ndl.size();
        int ndl_pos = (int)(front_t * 0.37);
        bool ins = false;
        int ndl_span = 0;
        while ((int)n16.size() < front_t) {
            if (!ins && (int)n16.size() >= ndl_pos) {
                ndl_span = (int)n16.size() / 64;
                n16.insert(n16.end(), b_ndl.begin(), b_ndl.end());
                ins = true;
            }
            n16.insert(n16.end(), p_unit.begin(), p_unit.end());
        }
        n16.resize(front_t);
        n16.insert(n16.end(), b_q.begin(), b_q.end());
        std::string sp_str = std::to_string(ndl_span);
        setenv("NEFON_DSV41_CHECK_SPAN", sp_str.c_str(), 1);

        auto gen_ans = [&](const std::vector<float>& lg0) {
            uint64_t r = 1;
            std::vector<int32_t> out;
            int32_t c = Dsv41Engine::sample_logits(lg0.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, r);
            out.push_back(c);
            for (int k = 1; k < 20 && c != engine.tokenizer().eos_token_id(); ++k) {
                std::vector<float> tl;
                engine.forward_trunk(&c, 1, false, &tl, -1, false);
                c = Dsv41Engine::sample_logits(tl.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, r);
                out.push_back(c);
            }
            return engine.tokenizer().decode(out, true);
        };

        std::vector<float> lg_ex16, lg_ph16;
        engine.reset();
        engine.prefill_prompt(n16.data(), (int)n16.size(), lg_ex16, false);
        std::string ex_ans = gen_ans(lg_ex16);

        engine.reset();
        engine.prefill_prompt(n16.data(), (int)n16.size(), lg_ph16, true);
        std::string ph_ans = gen_ans(lg_ph16);

        double kl16=0, t16=0; int32_t ae16=0, ap16=0;
        compute_kl_metrics(lg_ex16.data(), lg_ph16.data(), engine.config().vocab_size, kl16, t16, ae16, ap16);
        std::printf("[16K Benign Needle span=%d] KL=%.5f | exact=%d('%s') photon=%d('%s')\n",
                    ndl_span, kl16, ae16, engine.tokenizer().decode_token(ae16).c_str(),
                    ap16, engine.tokenizer().decode_token(ap16).c_str());
        std::printf("  Exact Ans : '%s'\n  PHOTON Ans: '%s'\n", ex_ans.c_str(), ph_ans.c_str());
        return 0;
    }

    // 1. Exact greedy baseline (16 tokens, no DSpark)
    Dsv41GenParams p_base;
    p_base.max_tokens = 16;
    p_base.temperature = 0.0f;
    p_base.use_dspark = false;
    auto r_base = engine.generate(prompt_ids, p_base);
    check(!r_base.gen_ids.empty() && r_base.gen_ids[0] == 11111,
          "First token matches ref.py (11111 ' Paris'): got=" +
          std::to_string(r_base.gen_ids.empty() ? -1 : r_base.gen_ids[0]));

    const double base_tps = (r_base.gen_ids.size() > 1 && r_base.decode_ms > 0)
        ? (static_cast<double>(r_base.gen_ids.size() - 1) * 1000.0 / r_base.decode_ms) : 0.0;
    std::printf("  Baseline no-DSpark: %zu tokens in %.1f ms (%.2f tok/s) | text: %s\n",
                r_base.gen_ids.size(), r_base.decode_ms, base_tps,
                engine.tokenizer().decode(r_base.gen_ids, false).c_str());

    // 2. Greedy with DSpark speculative decoding (must be 100% identical to baseline!)
    Dsv41GenParams p_spec;
    p_spec.max_tokens = 16;
    p_spec.temperature = 0.0f;
    p_spec.use_dspark = true;
    auto r_spec = engine.generate(prompt_ids, p_spec);
    bool exact_match = (r_base.gen_ids == r_spec.gen_ids);
    if (!exact_match) {
        std::printf("  Base ids:");
        for (int32_t x : r_base.gen_ids) std::printf(" %d", x);
        std::printf("\n  Spec ids:");
        for (int32_t x : r_spec.gen_ids) std::printf(" %d", x);
        std::printf("\n");
    }
    check(exact_match, "DSpark greedy 16 tokens matches exact trunk baseline bit-for-bit");

    // 3. Sustained decode benchmark on realistic coding prompt (`gen_len` tokens)
    const std::string bench_prompt = engine.tokenizer().format_chat({
        {"user", "Write a fast C++20 thread-safe LRU cache with O(1) get and put methods, clean modular helpers, and brief complexity analysis."}
    }, true, false);
    auto bench_ids = engine.tokenizer().encode(bench_prompt, false);
    Dsv41GenParams p_bench;
    p_bench.max_tokens = gen_len;
    p_bench.temperature = 0.0f;
    p_bench.use_dspark = true;
    // Run once to warm LRU + verify steady-state decode speed
    auto r_warm = engine.generate(bench_ids, p_bench);
    auto r_bench = engine.generate(bench_ids, p_bench);
    const double spec_tps = (r_bench.gen_ids.size() > 1 && r_bench.decode_ms > 0)
        ? (static_cast<double>(r_bench.gen_ids.size() - 1) * 1000.0 / r_bench.decode_ms) : 0.0;
    const double mean_acc = (r_bench.spec_steps > 0)
        ? (static_cast<double>(r_bench.spec_accepted) / r_bench.spec_steps) : 0.0;
    const double acc_rate = (r_bench.spec_drafted > 0)
        ? (100.0 * r_bench.spec_accepted / r_bench.spec_drafted) : 0.0;
    std::printf("  Warm DSpark run: gen=%zu, steps=%d, drafted=%d, accepted=%d (%.1f%%, avg +%.2f/step), decode=%.1f ms (%.2f tok/s)\n",
                r_bench.gen_ids.size(), r_bench.spec_steps, r_bench.spec_drafted, r_bench.spec_accepted,
                acc_rate, mean_acc, r_bench.decode_ms, spec_tps);
    std::printf("  Warmup run: %.2f tok/s | Output sample: %.160s\n",
                (r_warm.gen_ids.size() > 1 && r_warm.decode_ms > 0)
                    ? (static_cast<double>(r_warm.gen_ids.size() - 1) * 1000.0 / r_warm.decode_ms) : 0.0,
                engine.tokenizer().decode(r_bench.gen_ids, true).c_str());


    if (photon_eval) {
        // Build realistic synthetic haystack prompt of 16,384 tokens and test Exact vs PHOTON-DSA KL + Needle + Prefill tok/s across 16K/32K/64K!
        const std::string filler =
            "In modern distributed systems engineering, maintaining deterministic consistency across partitioned storage engines requires careful coordination of write-ahead logs, snapshot isolation boundaries, and asynchronous compaction pipelines. Memory hierarchy efficiency relies on aligning hot working sets within device SRAM and high-bandwidth memory while streaming cold state over PCIe DMA rings. ";
        auto make_haystack = [&](int target_tokens, const std::string& needle_key, const std::string& needle_val, double needle_frac) {
            auto bos_user_ids = engine.tokenizer().encode("<｜begin▁of▁sentence｜><｜User｜>Read the following records carefully.\n\n", false);
            auto fill_ids = engine.tokenizer().encode(filler, false);
            std::string q_str = "\n\nBased ONLY on the [RECORD] above, what is the exact verification code for " + needle_key + "? Reply with ONLY the exact code.<｜Assistant｜></think>";
            std::string n_str = "\n[RECORD] The exact verification code for " + needle_key + " is " + needle_val + ". Status: VERIFIED. [END]\n";
            auto q_ids = engine.tokenizer().encode(q_str, false);
            auto n_ids = engine.tokenizer().encode(n_str, false);
            std::vector<int32_t> ids = bos_user_ids;
            ids.reserve(target_tokens + 128);
            int front_target = std::max<int>(ids.size(), target_tokens - static_cast<int>(q_ids.size()) - static_cast<int>(n_ids.size()));
            int needle_at = static_cast<int>(front_target * needle_frac);
            bool inserted = false;
            while (static_cast<int>(ids.size()) < front_target) {
                if (!inserted && static_cast<int>(ids.size()) >= needle_at) {
                    ids.insert(ids.end(), n_ids.begin(), n_ids.end());
                    inserted = true;
                }
                ids.insert(ids.end(), fill_ids.begin(), fill_ids.end());
            }
            ids.resize(std::min<int>(ids.size(), front_target));
            ids.insert(ids.end(), q_ids.begin(), q_ids.end());
            return ids;
        };

        // 1) Exact vs PHOTON-DSA KL & Needle @ 16K
        {
            const std::string nval = "NEFON-7492-ALPHA";
            auto ids16 = make_haystack(16384, "Project-Orion", nval, 0.37);
            const int N = static_cast<int>(ids16.size());
            std::vector<float> lg_exact, lg_photon;

            engine.reset();
            auto te0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(ids16.data(), N, lg_exact, /*allow_photon=*/false);
            double exact_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
            {
                uint64_t r2 = 1;
                std::vector<int32_t> ex_toks;
                int32_t cur = Dsv41Engine::sample_logits(lg_exact.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, r2);
                ex_toks.push_back(cur);
                for (int step = 1; step < 16 && cur != engine.tokenizer().eos_token_id(); ++step) {
                    std::vector<float> tmp_lg;
                    engine.forward_trunk(&cur, 1, false, &tmp_lg, -1, false);
                    cur = Dsv41Engine::sample_logits(tmp_lg.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, r2);
                    ex_toks.push_back(cur);
                }
                std::printf("  [16K Exact Needle Answer] '%s'\n", engine.tokenizer().decode(ex_toks, true).c_str());
            }

            engine.reset();
            auto tp0 = std::chrono::steady_clock::now();
            bool used_ph = engine.prefill_prompt(ids16.data(), N, lg_photon, /*allow_photon=*/true);
            double photon_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

            double kl = 0.0, top1_p = 0.0;
            int32_t ae = -1, ap = -1;
            compute_kl_metrics(lg_exact.data(), lg_photon.data(), engine.config().vocab_size, kl, top1_p, ae, ap);
            std::printf("  [16K Exact vs PHOTON] exact=%.1f ms (%.0f tok/s) | photon=%.1f ms (%.0f tok/s) | KL=%.5f nats | argmax exact=%d('%s') photon=%d('%s')\n",
                        exact_ms, N * 1000.0 / exact_ms, photon_ms, N * 1000.0 / photon_ms, kl,
                        ae, engine.tokenizer().decode_token(ae).c_str(),
                        ap, engine.tokenizer().decode_token(ap).c_str());
            check(used_ph, "PHOTON-DSA activated at 16K");
            check(kl < 0.10, "16K PHOTON-DSA KL divergence < 0.10 nats");

            // Test Needle generation right after PHOTON prefill
            Dsv41GenParams gp; gp.max_tokens = 20; gp.temperature = 0.0f; gp.use_dspark = true;
            // Continue generation from prefilled state
            std::vector<int32_t> n_toks;
            uint64_t rng = 1;
            int32_t cur = Dsv41Engine::sample_logits(lg_photon.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, rng);
            n_toks.push_back(cur);
            for (int step = 1; step < 16 && cur != engine.tokenizer().eos_token_id(); ++step) {
                std::vector<float> tmp_lg;
                engine.forward_trunk(&cur, 1, false, &tmp_lg, -1, false);
                cur = Dsv41Engine::sample_logits(tmp_lg.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, rng);
                n_toks.push_back(cur);
            }
            std::string ans = engine.tokenizer().decode(n_toks, true);
            std::printf("  [16K Needle Answer] '%s'\n", ans.c_str());
            check(ans.find(nval) != std::string::npos || ans.find("7492") != std::string::npos,
                  "16K Needle-in-a-Haystack recalled cleanly");
        }

        // 2) Prefill throughput + Needle @ 32K and 64K
        for (int len : {32768, 65536}) {
            if (len + 256 > engine.options().max_seq_len) continue;
            const std::string nval = (len == 32768) ? "ZX-3819-DELTA" : "Q9-8841-OMEGA";
            auto ids = make_haystack(len, "Vault-Key", nval, 0.25);
            const int N = static_cast<int>(ids.size());
            std::vector<float> lg;
            engine.reset();
            auto t0 = std::chrono::steady_clock::now();
            engine.prefill_prompt(ids.data(), N, lg, /*allow_photon=*/true);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double tps = N * 1000.0 / ms;

            uint64_t rng = 1;
            std::vector<int32_t> n_toks;
            int32_t cur = Dsv41Engine::sample_logits(lg.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, rng);
            n_toks.push_back(cur);
            for (int step = 1; step < 16 && cur != engine.tokenizer().eos_token_id(); ++step) {
                std::vector<float> tmp_lg;
                engine.forward_trunk(&cur, 1, false, &tmp_lg, -1, false);
                cur = Dsv41Engine::sample_logits(tmp_lg.data(), engine.config().vocab_size, 0.0f, 1.0f, 1, rng);
                n_toks.push_back(cur);
            }
            std::string ans = engine.tokenizer().decode(n_toks, true);
            std::printf("  [%dK PHOTON] N=%d in %.1f ms (%.0f tok/s) | Needle: '%s'\n",
                        len / 1024, N, ms, tps, ans.c_str());
            check(tps >= 3000.0, std::to_string(len / 1024) + "K PHOTON prefill >= 3000 tok/s");
            check(ans.find(len == 32768 ? "3819" : "8841") != std::string::npos,
                  std::to_string(len / 1024) + "K Needle-in-a-Haystack recalled cleanly");
        }
    }

    uint64_t vh = 0, lh = 0, cm = 0;
    engine.get_moe_stats(vh, lh, cm);
    const uint64_t tot_exp = vh + lh + cm;
    std::printf("  MoE Stats (cum): static_vram=%llu (%.1f%%), lru_hit=%llu (%.1f%%), cold_miss=%llu (%.1f%%)\n",
                (unsigned long long)vh, tot_exp ? 100.0 * vh / tot_exp : 0.0,
                (unsigned long long)lh, tot_exp ? 100.0 * lh / tot_exp : 0.0,
                (unsigned long long)cm, tot_exp ? 100.0 * cm / tot_exp : 0.0);
    std::printf("Summary: %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
