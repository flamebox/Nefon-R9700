// GPU unit test for native BF16 DeepSeek-V4.1 Vision Encoder (planner + shard 41 load + image.png encode).
#include "dsv41_vision.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>

int main(int argc, char** argv) {
    using namespace hf::dsv41;
    const std::string model_dir = (argc > 1)
        ? argv[1]
        : "/home/aisever/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
    if (!Dsv41VisionEncoder::has_vision_weights(model_dir)) {
        std::printf("[skip] vision weights not present in %s\n", model_dir.c_str());
        return 0;
    }

    int fail = 0;
    auto check = [&](bool ok, const char* msg) {
        std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", msg);
        if (!ok) ++fail;
    };

    auto vc = Dsv41VisionConfig::load_from_model_dir(model_dir);
    check(vc.num_hidden_layers == 32 && vc.hidden_size == 1024 && vc.downsample_ratio == 3 && vc.min_pixels == 295936,
          "vision_config parsed (32L, 1024, 16H, r=3, min_px=295936)");

    auto pl = Dsv41VisionEncoder::plan_resize(1678, 937, vc);
    std::printf("  plan(1678x937): resize=%dx%d pad=%dx%d (%d,%d) vit=%dx%d llm=%dx%d tokens=%d\n",
                pl.resize_w, pl.resize_h, pl.best_w, pl.best_h, pl.left, pl.top,
                pl.n_vit_w, pl.n_vit_h, pl.n_llm_w, pl.n_llm_h, pl.num_tokens());
    check(pl.num_tokens() <= vc.max_image_tokens && pl.best_w % 14 == 0 && pl.best_h % 14 == 0,
          "plan_resize(1678x937) obeys max_image_tokens and patch_size=14");

    auto pl_sm = Dsv41VisionEncoder::plan_resize(64, 64, vc);
    check(pl_sm.best_w * pl_sm.best_h >= vc.min_pixels, "plan_resize upscales tiny 64x64 to >= min_pixels");

    Dsv41VisionEncoder enc;
    enc.load(model_dir);
    check(enc.loaded(), "vision encoder mmap-loaded shard 41 (0 permanent VRAM)");

    const std::string img_path = model_dir + "/image.png";
    if (std::filesystem::exists(img_path)) {
        hf::VisualSourcePolicy pol;
        pol.allow_local_file = true;
        auto t0 = std::chrono::steady_clock::now();
        auto ei = enc.encode_image(img_path, pol);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t finite_cnt = 0, nz_cnt = 0;
        double sum_sq = 0.0;
        for (const auto& v : ei.embeds) {
            float f = __bfloat162float(v);
            if (std::isfinite(f)) {
                ++finite_cnt;
                if (f != 0.0f) ++nz_cnt;
                sum_sq += static_cast<double>(f) * f;
            }
        }
        const double rms = std::sqrt(sum_sq / std::max<size_t>(1, finite_cnt));
        std::printf("  encoded image.png: %d tokens x %d in %.1f ms | finite=%zu/%zu nz=%zu rms=%.5f\n",
                    ei.plan.num_tokens(), vc.llm_hidden_size, ms, finite_cnt, ei.embeds.size(), nz_cnt, rms);
        check(ei.embeds.size() == static_cast<size_t>(ei.plan.num_tokens()) * vc.llm_hidden_size, "output shape exact");
        check(finite_cnt == ei.embeds.size() && nz_cnt > ei.embeds.size() / 2 && rms > 1e-4 && rms < 100.0,
              "all embeddings finite, non-zero, sane RMS");
    }
    std::printf("Summary: %s (failures=%d)\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail == 0 ? 0 : 1;
}
