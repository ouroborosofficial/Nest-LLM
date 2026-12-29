// src/models/hy4flash/model.cpp - loads a Hy4-flash pack: the dense tensors to the main card, the embedding to host memory,
// the routed experts to RAM.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/hy4flash/model.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/hy4flash/context_policy.hpp"
#include "models/hy4flash/session_bufs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <numeric>
#include <set>
#include <string_view>

namespace basalt::models::hy4flash {
namespace {
constexpr uint64_t kGiB = 1ull << 30;
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;   // ggml's BF16
constexpr std::string_view kRouterSuffix = "ffn_gate_inp.weight";
// CPU uses of a missed expert that earn it a slot on the card
constexpr int kAdmitUses = 2;
// copies a decode window may claim per row (a window's rows route to mostly different experts)
constexpr int kClaimsPerRow = 128;
// tokens after which the lookup counts that choose the main card's victims halve: the experts that recur over hundreds of
// tokens keep their slots through runs of experts that come once (core::ExpertTierSpec::victim_half_life; a prompt clears
// the counts, session.cpp)
constexpr int kVictimHalfLife = 256;
// how many more lookups an admitted miss needs over its victim before promoting (core::ExpertTierSpec::admit_margin)
constexpr int kAdmitMargin = 2;
// The main card's copies by layer (core::ExpertTierSpec::layer_weights) for the 41 layers of 512 experts: the early layers
// route more widely and miss far more often than layers 15, 27 and 31-33. Derived from plain decode routing traces of prose
// and code prompts: per layer, the misses an LRU of each size leaves, priced at what that layer's CPU share costs against the
// MoE's GPU share, and the copies given four at a time where they save the most. The table keeps half of that move
// (0.5 + 0.5 x copies over their mean): the whole of it favours short windows of repeated keys less than the half does.
constexpr float kLayerSlotWeights[41] = {1.380f, 1.420f, 1.410f, 1.310f, 1.195f, 1.155f, 1.080f, 1.195f, 1.065f, 1.195f, 1.295f,
                                         1.025f, 1.165f, 1.240f, 1.065f, 0.725f, 0.940f, 0.785f, 1.040f, 0.925f, 1.265f, 1.010f,
                                         0.910f, 0.800f, 0.995f, 0.925f, 0.840f, 0.725f, 0.770f, 0.925f, 0.870f, 0.725f, 0.725f,
                                         0.725f, 0.870f, 0.785f, 1.010f, 0.825f, 0.925f, 0.810f, 0.940f};
}  // namespace

Hy4Model::Hy4Model() = default;

size_t Hy4Model::expert_stride() const {
    size_t blob = 0, unit = 16;
    for (const ExpertLayer& el : pack_.experts) {
        blob = std::max<size_t>(blob, el.blob_bytes);
        if (!el.present) continue;
        std::vector<int> types{el.gu_type, el.d_type};
        for (size_t i = 0; i < el.expert_gu_type.size(); ++i) {   // v8: an expert's own types take part too
            types.push_back(el.expert_gu_type[i]);
            types.push_back(el.expert_d_type[i]);
        }
        for (int t : types) {
            const size_t ts = ggml_type_size((ggml_type) t);
            if (ts > 0) unit = std::lcm(unit, ts);
        }
    }
    return (blob + unit - 1) / unit * unit;
}

bool Hy4Model::all_stq_layers() const {
    bool any = false;
    for (const ExpertLayer& e : pack_.experts) {
        if (!e.present) continue;
        any = true;
        if (!layer_is_exl3(e)) return false;
    }
    return any;
}

Hy4Model::~Hy4Model() {
    {
        const core::OnDevice on(card_device(head_card()));
        dfly_.reset();
    }
    const core::OnDevice on(device_);
    vis_.release();
    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice dev(card_device(c));
        scratch_[(size_t) c].reset();
        shared_tier_[(size_t) c].tier.reset();
        if (shared_tier_[(size_t) c].h_x) {
            cudaFreeHost(shared_tier_[(size_t) c].h_x);
            shared_tier_[(size_t) c].h_x = nullptr;
        }
        if (shared_tier_[(size_t) c].h_rows) {
            cudaFreeHost(shared_tier_[(size_t) c].h_rows);
            shared_tier_[(size_t) c].h_rows = nullptr;
        }
    }
    for (auto& [name, t] : dev_) {
        if (t.in_arena) continue;
        void* p = t.q8_planes_base ? (t.q8_planes_row0 == 0 ? t.q8_planes_base : nullptr) : t.ptr;
        if (p) {
            const core::OnDevice dev(t.device >= 0 ? t.device : device_);
            cudaFree(p);
        }
    }
    for (auto [dev_id, ptr] : dense_arenas_) {
        if (ptr) {
            const core::OnDevice dev(dev_id >= 0 ? dev_id : device_);
            cudaFree(ptr);
        }
    }
    if (fd_ >= 0) platform::close_fd(fd_);
}

const DevTensor* Hy4Model::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool Hy4Model::embedding_row(int32_t token, float* out) const {
    const int n_embd = geo().n_embd;
    if (token < 0 || (int64_t) token >= geo().n_vocab || n_embd <= 0) return false;
    const uint64_t n = (uint64_t) n_embd;
    if (embd_type_ == kTypeBF16) {
        const uint64_t row_bytes = n * 2;
        if ((uint64_t) token >= embd_.size() / row_bytes) return false;
        const uint16_t* row = reinterpret_cast<const uint16_t*>(embd_.data()) + (uint64_t) token * n;
        for (uint64_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t) row[i] << 16;
            std::memcpy(out + i, &u, 4);
        }
        return true;
    }
    if (embd_type_ != kTypeQ8_0) return false;
    const uint64_t row_bytes = (n / 32) * 34;
    if (row_bytes == 0 || (uint64_t) token >= embd_.size() / row_bytes) return false;
    const uint8_t* row = embd_.data() + (uint64_t) token * row_bytes;
    for (uint64_t b = 0; b < n / 32; ++b) dequantize_q8_0(row + b * 34, out + b * 32);
    return true;
}

core::ExpertTierSpec Hy4Model::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo_[(size_t) card], n = tier_n_[(size_t) card];
    core::ExpertTierSpec s;
    s.area = "basalt hy4flash";
    s.name = "hy4flash";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;   // the experts run over the latent that routed_down makes
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer tl;
        tl.gu_type = e.gu_type;
        tl.d_type = e.d_type;
        tl.offset = e.offset;
        tl.blob_bytes = e.blob_bytes;
        tl.clamp = g.clamp_exp[(size_t) l];
        if (e.has_per_expert()) {   // v8: the expert's own type and place inside the layer (expert_tier.hpp)
            tl.expert_gu_type = e.expert_gu_type;
            tl.expert_up_type = e.expert_gu_type;
            tl.expert_d_type = e.expert_d_type;
            tl.expert_offset = e.expert_off;
            tl.expert_bytes = e.expert_bytes;
        }
        s.layers.push_back(std::move(tl));
    }
    s.path = path_;
    s.fd = fd_;
    s.range = pack_.experts_range;
    if (cards() == 1) {
        s.gpus = gpus_;
    } else {   // the card of a split runs its own tier alone: no peers, its homes on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = flags_.diag_tier_ram;
    s.diag_tier_vram = flags_.diag_tier_vram;
    s.diag_tier_frozen = flags_.diag_tier_frozen;
    s.route_tail_skip = flags_.route.tail_skip;
    s.route_prior = flags_.route.prior;
    s.vram_reserve_mib = vram_reserve().mib;
    s.kv_floor_bytes = kv_pool_[(size_t) card].reservoir.floor_bytes();   // held before the tier opens (plan)
    s.kv_floor_one_conv = kv_pool_[(size_t) card].floor_one_conv;
    s.peer_reserve_mib = flags_.peer_reserve_mib;
    s.peer_reserves_mib = flags_.peer_reserves_mib;
    s.expert_cache = flags_.expert_cache;
    s.resident_budget = flags_.resident_budget;
    if (cards() == 1) {
        s.pool_workers = flags_.pool_workers;
    } else {   // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join (below)
        const kernels::cpu::PoolAffinity aff =
            flags_.pool_affinity_given ? flags_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)   // the tier specs come in card order; the first one's pool is the shared one
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(flags_.pool_workers, flags_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = flags_.pool_affinity;
    s.pool_affinity_given = flags_.pool_affinity_given;
    // the profile ranks the 41 MoE layers; a split card's tier holds a slice of them and takes its slice of the ranking
    s.expert_profile = flags_.expert_profile;
    if (cards() > 1) {
        s.profile_layers = g.n_layers - g.n_dense;
        s.profile_layer_lo = lo - g.n_dense;
    }
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (n == 41 && s.n_expert == 512)
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::end(kLayerSlotWeights));
    else if (s.n_expert == 512 && g.n_layers - g.n_dense == 41 && n > 0 && n < 41)   // a split card: its slice of the weights
        s.layer_weights.assign(kLayerSlotWeights + (lo - g.n_dense), kLayerSlotWeights + (lo - g.n_dense) + n);
    // Value-per-byte weighting for heterogeneous mixed-bitwidth packs (e.g. GSQ-RCO Q1_0 early layers at 0.95 MiB vs
    // IQ2/IQ3 late layers at 1.74-2.37 MiB, or mixed STQ+IQ2 packs): each MB buys more GPU hits on smaller layers.
    if ((int) s.layer_weights.size() == n && n > 0) {
        uint64_t min_b = UINT64_MAX, max_b = 0, sum_b = 0;
        for (int i = 0; i < n; ++i) {
            const uint64_t b = s.layers[(size_t) i].blob_bytes;
            if (b > 0) { min_b = std::min(min_b, b); max_b = std::max(max_b, b); sum_b += b; }
        }
        if (min_b < max_b && sum_b > 0) {
            const double mean_b = (double) sum_b / (double) n;
            for (int i = 0; i < n; ++i) {
                const uint64_t b = s.layers[(size_t) i].blob_bytes;
                if (b > 0) s.layer_weights[(size_t) i] *= (float) std::sqrt(mean_b / (double) b);
            }
        }
    }
    s.share_max_tokens = kMaxChunk;
    s.share_stride = expert_stride();
    s.lend_segment = kExpertLendSegment;
    // Non-evicting PCIe fetch scratch lets cold RAM misses stream over PCIe to the GPU without thrashing warm LRU
    // slots (works across all GGML/IQ2/Q2_0/NVFP4/STQ expert formats; 16 blobs x 2 double-buffered banks ~ 76 MiB).
    s.fetch_scratch = 16;
    s.fetch_spill_hits = gpus_.cards.size() <= 1;
    if (has_stq_layers()) {
        // StqPeerPrefill's exact footprint on the peer at its largest chunk (2048 rows, 1536x1536): 99,237,440 B
        // beside the chunk's token rows and activations (6208 B per prompt row) -- 288.6 MiB at the 32768-row cap,
        // plus the 64 MiB its open() keeps back for streams and driver overhead: 384 MiB covers the worst chunk.
        s.peer_prefill_reserve_bytes = 384ull << 20;
    }
    if (card == 0) s.host.bytes = [this] { return engram_ ? engram_->ram_bytes() : 0; };
    return s;
}

// ---- gpu-mode split: the layer split (model/split_hooks.hpp)

namespace {

// The session's row constants (session_bufs.hpp): the rows of one attention step inside a chunk, and the indexer's raw ring.
constexpr int kSplitAttRows = 2048;
constexpr int kSplitRawRing = kSplitAttRows + 16;
constexpr int kSplitSwaStep = 256;   // a window layer's ring beside its window (session_bufs.hpp kSwaStep)
// what a card holds for the forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends)
constexpr uint64_t kSplitPromptFloor = 1ull << 30;

/// Makes `dev` the current card while it lives and puts the previous one back on the way out; reads the card wrong, it touches nothing.
class OnDevice {
public:
    explicit OnDevice(int dev) : dev_(dev) {
        got_ = cudaGetDevice(&prev_) == cudaSuccess;
        if (got_ && prev_ != dev_) (void) cudaSetDevice(dev_);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
    ~OnDevice() { if (got_ && prev_ != dev_) (void) cudaSetDevice(prev_); }

private:
    int prev_ = -1, dev_;
    bool got_ = false;
};

}  // namespace

uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t) {
    if (name == "output.weight" && t.shape.size() == 2) return t.shape[0] * t.shape[1] / 32 * 34;   // a broken pack: the tensor loop says so
    if (name.size() > kRouterSuffix.size() && name.compare(name.size() - kRouterSuffix.size(), kRouterSuffix.size(), kRouterSuffix) == 0 &&
        t.type == kTypeF32)
        return t.bytes / 2;
    return t.bytes;
}

model::SplitSpec Hy4Model::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    const int64_t want = req_->max_context > 0 ? req_->max_context : kDefaultContext;
    const int srow = kv_row_bytes(kv_row_);   // a sparse layer's latent row
    const uint64_t pools = (uint64_t) want / ctxp::kPoolSize + 1;
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t);
        if (g.swa[(size_t) l])
            bytes += (uint64_t) (g.window + kSplitSwaStep) * ctxp::kRowWidth * (cache_f32() ? 4 : 2);   // the window layer's ring
        else
            bytes += (uint64_t) want * srow + pools * ctxp::kPoolRowBytes + 2ull * kSplitRawRing * g.idx_dim * 4;   // caches, pool, raw rings
        s.layer.push_back(bytes);
    }
    // what each card holds whatever its layers: the head side's global tensors and the drafter on card 1, the prompt
    // buffers' floor on both
    uint64_t head_side = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
            head_side += tensor_dev_bytes(name, t);
    if (req_ && req_->draft) {   // the drafter rides with the head: count it before dfly_plan allocates it
        uint64_t dfly_b = 0;
        std::string derr;
        if (dfly_weight_bytes(pack_, dfly_b, derr)) head_side += dfly_b;   // a broken meta: dfly_plan refuses it with its words
    }
    s.fixed = {kSplitPromptFloor, kSplitPromptFloor + head_side};
    if (has_stq_layers()) {   // the STQ prompt path's per-card scratch: the FP16 dequant ring, the gate/up intermediate,
        const uint64_t stq_room = ctxp::stq_split_room_bytes(g.n_latent, g.n_ff_exp);   // the fused path and the staging (session's build_scratch)
        for (uint64_t& f : s.fixed) f += stq_room;
    }
    split_room_.clear();
    uint64_t room_total = 0;
    for (const model::GpuCards::Card& card : c.cards) {
        OnDevice here(card.device);
        size_t free_b = 0, total_b = 0;
        const uint64_t r = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        split_room_.push_back(r);
        room_total += r;
    }
    s.room = split_room_;
    split_spec_ = s;   // mandatory non-expert bytes: split_place validates moved cuts against these, not optional experts
    // Weight each routed-expert layer by its share of both cards' leftover expert VRAM for automatic cuts, scaled by
    // each layer's undamped routing-miss weight (the inverse of kLayerSlotWeights's half-damped table) so early layers
    // with wider routing receive proportionally more expert VRAM per layer across any GPU VRAM pairing.
    uint64_t base_total = s.fixed[0] + s.fixed[1];
    double wsum = 0.0;
    const bool use_weights = (g.n_layers - g.n_dense) == 41 && g.n_expert == 512;
    auto moe_weight = [&](int l) -> double {
        if (l < g.n_dense || (size_t) l >= pack_.experts.size() || !pack_.experts[(size_t) l].present) return 0.0;
        const double base_w =
            use_weights ? std::max(0.1, 2.0 * (double) kLayerSlotWeights[(size_t) (l - g.n_dense)] - 1.0) : 1.0;
        // Weight by real per-expert bytes so mixed-quant packs (e.g. Q6_K + NVFP4) balance VRAM bytes across cards;
        // for homogeneous packs blob_bytes is constant and cancels out identically in wl / wsum. A v8 layer's mean
        // expert (its exact blobs summed over the experts) takes the place of the uniform blob.
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const double exp_bytes =
            el.has_per_expert() ? (double) (el.total_bytes(g.n_expert) / (uint64_t) el.expert_bytes.size()) : (double) el.blob_bytes;
        return base_w * exp_bytes;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        wsum += moe_weight(l);
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device && wsum > 0.0 && room_total > base_total) {
        const double expert_budget = (double) ((room_total - base_total) * 3 / 4);
        for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
            const double wl = moe_weight(l);
            if (wl <= 0.0) continue;
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            const uint64_t want_e = (uint64_t) (expert_budget * (wl / wsum));
            if (full_e > 0) s.layer[(size_t) l] += std::min(want_e, full_e);
        }
    }
    return s;
}

bool Hy4Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    int cut_l = cut.first[1];
    if (cut_l <= g.n_dense) {   // card 0 keeps a layer its tier can serve its experts from
        cut_l = g.n_dense + 1;
        basalt::log::info("basalt hy4flash", "layer split: the cut moved to layer %d, so the first card holds an expert layer", cut_l);
    }
    if (req_ && req_->draft) {   // the drafter reads its target layers' caches and selections, which stand on its own card
        std::vector<int> kv, ix;
        if (!dfly_target_layers(pack_, kv, ix, err)) return false;
        int lo = g.n_layers;
        for (int l : kv) lo = std::min(lo, l);
        for (int l : ix) lo = std::min(lo, l);
        if (lo < cut_l) {
            err = "gpu-mode split: the drafter reads target layer " + std::to_string(lo) + ", which its card does not run; "
                  "cut the model at layer " + std::to_string(lo) + " or before, with --diag-gpu-cut (or use --spec 0)";
            return false;
        }
    }
    cut_ = cut_l;
    second_ = devices[1];
    if (cut_l >= g.n_layers) {   // a card that runs no layer is not a split (and its tier would divide by a zero layer count)
        err = "gpu-mode split: the cut leaves the second card no layer (layer " + std::to_string(cut_l) + " of " +
              std::to_string(g.n_layers) + ")";
        return false;
    }
    if (cut_l != cut.first[1] && !split_spec_.layer.empty()) {   // the driver approved the cut before the clamp: re-count this one
        uint64_t need[2] = {split_spec_.fixed.empty() ? 0 : split_spec_.fixed[0],
                            split_spec_.fixed.size() < 2 ? 0 : split_spec_.fixed[1]};
        for (int l = 0; l < g.n_layers; ++l) need[l >= cut_l] += split_spec_.layer[(size_t) l];
        for (int c = 0; c < 2; ++c)
            if (c < (int) split_room_.size() && need[c] > split_room_[c]) {
                err = "gpu-mode split: at the cut before layer " + std::to_string(cut_l) + ", card " + std::to_string(c) +
                      " holds " + model::gib(need[c]) + " and has only " + model::gib(split_room_[(size_t) c]);
                return false;
            }
        split_need_.assign(std::begin(need), std::end(need));   // the bytes as this cut counts them, not the driver's
    } else {
        split_need_ = cut.need;
    }
    tier_lo_[0] = g.n_dense;
    tier_n_[0] = cut_ - g.n_dense;
    tier_lo_[1] = std::max(cut_, g.n_dense);
    tier_n_[1] = g.n_layers - tier_lo_[1];
    basalt::log::info("basalt hy4flash", "layer split: layers 0..%d on CUDA%d, %d..%d with the head on CUDA%d", cut_ - 1, device_, cut_,
                      g.n_layers - 1, second_);
    return true;
}

std::string Hy4Model::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" + (card == 0 ? "" : ", head and drafter");
}

std::string Hy4Model::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) return split_report((size_t) card);
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

program::VramReserve Hy4Model::vram_reserve() const {
    return program::resolve_vram_reserve(flags_.vram_reserve_given, flags_.vram_reserve_mib, models::default_vram_reserve_mib(models::kHy4flashReserve, cards()), 0);
}

model::Result Hy4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                             std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "hy4flash: no model path"};
    if (!req.ple_io.empty() && req.ple_io != "direct" && req.ple_io != "ram")
        return {model::Status::Error, "hy4flash: --ple-io " + req.ple_io + ": direct or ram"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "hy4flash: " + err};
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    tier_lo_ = {g.n_dense, g.n_dense};
    tier_n_ = {g.n_layers - g.n_dense, g.n_layers - g.n_dense};
    desc_.arch = "hy4flash";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    // the grouped kernels take every layer's routed pair (and every per-expert pair in a v8 pack): refuse unsupported at load
    auto check_pair = [&](int l, int gu_t, int d_t, uint64_t want_bytes, int expert_idx) -> bool {
        const bool exl3 = is_exl3_type(gu_t);
        if (!(exl3 ? kernels::exl3_expert_supported(gu_t, d_t, g.n_latent, g.n_ff_exp)
                   : kernels::native_expert_supported(gu_t, d_t, g.n_latent, g.n_ff_exp))) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": no grouped expert kernels for gate/up " +
                  std::string(ggml_type_name((uint32_t) gu_t)) + " (" + std::to_string(gu_t) +
                  "), down " + std::string(ggml_type_name((uint32_t) d_t)) + " (" + std::to_string(d_t) + ")";
            return false;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(gu_t, d_t, g.n_latent, g.n_ff_exp);
        if (want_bytes > 0 && L.bytes != want_bytes) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": expert blob size " + std::to_string(want_bytes) + " does not match layout " + std::to_string(L.bytes);
            return false;
        }
        return true;
    };
    bool has_exl3 = false;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (e.present) {
            if (e.has_per_expert()) {
                // v8: a layer runs one path. Its experts are all EXL3/STQ (the grouped dispatch and the prompt
                // dequant take each expert's own rate) or all plain quant types sharing the layer line's pair
                // (every uniform launch and the MMQ prompt path read the layer-level types).
                const bool fam0 = is_exl3_type(e.gu_type_of(0));
                const bool pair0 = kernels::cpu::stq_pair_supported(e.gu_type_of(0));
                if (is_exl3_type(e.gu_type) != fam0 || is_exl3_type(e.d_type) != fam0 ||
                    (fam0 && (kernels::cpu::stq_pair_supported(e.gu_type) != pair0 ||
                              kernels::cpu::stq_pair_supported(e.d_type) != pair0)))
                    return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                             " layer-line types do not match its per-expert codebook family"};
                std::set<int> gu_types, d_types;
                for (int ex = 0; ex < g.n_expert; ++ex) {
                    gu_types.insert(e.gu_type_of(ex));
                    d_types.insert(e.d_type_of(ex));
                    if (!check_pair(l, e.gu_type_of(ex), e.d_type_of(ex), e.blob_size(ex), ex))
                        return {model::Status::Error, "hy4flash: " + err};
                    if (is_exl3_type(e.gu_type_of(ex)) != fam0)
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                                 " mixes EXL3/STQ and plain experts (one layer runs one family)"};
                    if (fam0 && kernels::cpu::stq_pair_supported(e.gu_type_of(ex)) != pair0)
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                                 " mixes EXL3-mul1 and STQ-PAIR1 experts (one layer runs one codebook)"};
                    if (!fam0 && (e.gu_type_of(ex) != e.gu_type || e.d_type_of(ex) != e.d_type))
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) + " expert " + std::to_string(ex) +
                                                 "'s types differ from the layer line, which the prompt path reads"};
                    if (!fam0 && e.blob_size(ex) != e.blob_bytes)
                        // the MMQ prompt products step expert to expert at the layer's stride: a plain layer's experts must
                        // all fill the layer's slot exactly
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) + " expert " + std::to_string(ex) +
                                                  "'s blob is smaller than the layer's slot, which the prompt path strides by"};
                }
                // the v8 grouped dispatch keeps one bucket per distinct rate in fixed-size arrays (session's
                // kStqMaxBuckets == kExl3MaxRateBuckets): covers all 11 EXL3 and 36 W16/sub-24/W18 PAIR1 rates
                if (fam0 && (gu_types.size() > (size_t) kernels::cpu::kExl3MaxRateBuckets ||
                             d_types.size() > (size_t) kernels::cpu::kExl3MaxRateBuckets))
                    return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                                  " mixes more expert rates than the grouped kernel runs"};
            } else if (!check_pair(l, e.gu_type, e.d_type, e.blob_bytes, -1)) {
                return {model::Status::Error, "hy4flash: " + err};
            }
            has_exl3 = has_exl3 || layer_is_exl3(e);
        }
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    stq_pack_ = has_exl3;
    diag_dump_ = req.diag_dump;
    if (!diag_dump_.empty()) basalt::log::info("basalt hy4flash", "--diag-dump: each layer's streams to %s", diag_dump_.c_str());

    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "hy4flash: cannot open " + path};
    const int file = reads.file_fd(fd_);
    kv_row_ = kv_row_format(req.kv);
    diag_rows_ = req.diag_rows;
    // gpu-mode split: the layer split cut before any tensor is placed, so every allocation below knows its card
    req_ = &req;
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() >= 2) {
        if (req.expert_cache > 0) {
            req_ = nullptr;
            return {model::Status::Error, "hy4flash: gpu-mode split does not run --expert-cache (both cards would cap their tiers)"};
        }
    }
    const bool split_ok = split_open(req.gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "hy4flash: " + err};

    struct StagedDense {
        std::string name;
        const TensorRef* ref = nullptr;
        DevTensor d;
        uint64_t past = 0;
        uint64_t arena_off = 0;
        bool head_bf16 = false;
        bool head_ggml_deq = false;
        bool router_bf16 = false;
    };
    std::vector<StagedDense> staged;
    staged.reserve(pack_.tensors.size());
    std::map<std::string, size_t> staged_idx;

    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") {
            const uint64_t row_bytes = t.type == kTypeBF16 ? (uint64_t) g.n_embd * 2
                                     : t.type == kTypeQ8_0 ? ((uint64_t) g.n_embd / 32) * 34 : 0;
            const uint64_t need_bytes = (uint64_t) g.n_vocab * row_bytes;
            if (row_bytes == 0 || t.shape.size() != 2 || t.shape[0] != (uint64_t) g.n_embd ||
                t.shape[1] < (uint64_t) g.n_vocab || t.bytes < need_bytes) {
                return {model::Status::Error, "hy4flash: token_embd.weight is not Q8_0 or BF16 [n_embd][vocab]"};
            }
            embd_type_ = t.type;
            embd_.resize(t.bytes);
            core::LoadItem it;
            it.file = file;
            it.off = t.offset;
            it.bytes = t.bytes;
            it.host = embd_.data();
            reads.add(it);
            continue;
        }
        if (name == "per_layer_token_embd.weight") continue;
        StagedDense sd;
        sd.name = name;
        sd.ref = &t;
        sd.d.type = t.type;
        sd.d.bytes = t.bytes;
        sd.d.shape = t.shape;
        const bool is_head = name == "output.weight";
        if (is_head) {
            if (t.shape.size() != 2 || t.shape[0] % 32 != 0)
                return {model::Status::Error, "hy4flash: output.weight is not 2D rows of whole Q8_0 blocks"};
            if (t.type == kTypeBF16) {
                sd.head_bf16 = true;
            } else if (t.type == kTypeQ8_0) {
                // already Q8_0: direct copy to GPU
            } else {
                const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t.type);
                if (!tr || !tr->to_float || tr->blck_size <= 0 || t.shape[0] % (uint64_t) tr->blck_size != 0)
                    return {model::Status::Error, "hy4flash: unsupported output.weight type " +
                                                  std::string(ggml_type_name((uint32_t) t.type))};
                sd.head_ggml_deq = true;
            }
            sd.d.type = kTypeQ8_0;
            sd.d.bytes = t.shape[0] * t.shape[1] / 32 * 34;
        }
        sd.router_bf16 = t.type == kTypeF32 && name.size() > kRouterSuffix.size() &&
                         name.compare(name.size() - kRouterSuffix.size(), kRouterSuffix.size(), kRouterSuffix) == 0;
        if (sd.router_bf16) {
            sd.d.type = kTypeBF16;
            sd.d.bytes = t.bytes / 2;
        }
        const int tl = model::pack_json::tensor_layer(name);
        sd.d.device = card_device(tl >= 0 ? card_of(tl) : head_card());
        sd.past = !t.shape.empty() && prefill::mmq::supported(sd.d.type) ? prefill::mmq::read_past_bytes(sd.d.type, (int64_t) t.shape[0]) : 0;
        staged_idx[name] = staged.size();
        staged.push_back(std::move(sd));
    }

    // Sub-allocate all dense tensors per card inside one contiguous 256-byte-aligned CUDA arena to eliminate WDDM/CUDA
    // 2 MiB page-granule fragmentation (~600 MiB saved on 16 GB cards -> +320 extra GPU expert slots!).
    // Place pack_pair Q8_0 siblings strictly adjacent (b.ptr == a.ptr + a.bytes) so attach() repacks them in-place.
    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    auto is_q8_pair_ok = [](const DevTensor& d) -> bool {
        if (d.type != kTypeQ8_0 || d.shape.size() != 2) return false;
        const uint64_t n_in = d.shape[0], n_out = d.shape[1];
        return n_in >= 256 && (n_in % 256) == 0 && n_out >= 2 && (n_out % 2) == 0 && d.bytes == n_out * (n_in / 32) * 34;
    };
    std::vector<bool> placed(staged.size(), false);
    std::map<int, uint64_t> arena_sizes;
    auto place_pair = [&](const std::string& na, const std::string& nb) {
        auto ia = staged_idx.find(na), ib = staged_idx.find(nb);
        if (ia == staged_idx.end() || ib == staged_idx.end()) return;
        size_t a = ia->second, b = ib->second;
        if (placed[a] || placed[b]) return;
        if (staged[a].d.device != staged[b].d.device || staged[a].d.shape[0] != staged[b].d.shape[0]) return;
        if (!is_q8_pair_ok(staged[a].d) || !is_q8_pair_ok(staged[b].d)) return;
        uint64_t& cur = arena_sizes[staged[a].d.device];
        cur = align256(cur);
        staged[a].arena_off = cur;
        cur += staged[a].d.bytes;
        staged[b].arena_off = cur;
        const uint64_t p_tail = std::max(staged[a].past, staged[b].past);
        cur += staged[b].d.bytes + p_tail;
        staged[a].past = 0;   // tail belongs at end of combined pair
        staged[b].past = p_tail;
        placed[a] = placed[b] = true;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        place_pair(p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight");
        if (l < g.n_dense) place_pair(p + "ffn_gate.weight", p + "ffn_up.weight");
        else place_pair(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight");
    }
    for (size_t i = 0; i < staged.size(); ++i) {
        if (placed[i]) continue;
        uint64_t& cur = arena_sizes[staged[i].d.device];
        cur = align256(cur);
        staged[i].arena_off = cur;
        cur += staged[i].d.bytes + staged[i].past;
        placed[i] = true;
    }
    std::map<int, uint8_t*> arena_ptrs;
    for (auto& [dev_id, total_b] : arena_sizes) {
        OnDevice here(dev_id);
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, (size_t) total_b) != cudaSuccess)
            return {model::Status::Error, "hy4flash: out of device memory allocating dense arena (" + std::to_string(total_b >> 20) + " MiB)"};
        dense_arenas_.emplace_back(dev_id, ptr);
        arena_ptrs[dev_id] = static_cast<uint8_t*>(ptr);
    }

    uint64_t dense = 0;
    for (auto& sd : staged) {
        sd.d.ptr = arena_ptrs[sd.d.device] + sd.arena_off;
        sd.d.in_arena = true;
        if (sd.past > 0) {
            OnDevice here(sd.d.device);
            if (cudaMemset(static_cast<uint8_t*>(sd.d.ptr) + sd.d.bytes, 0, (size_t) sd.past) != cudaSuccess)
                return {model::Status::Error, "hy4flash: cannot clear the tail of " + sd.name};
        }
        core::LoadItem it;
        it.file = file;
        it.off = sd.ref->offset;
        it.bytes = sd.ref->bytes;
        if (sd.head_ggml_deq) {
            head_raw_.resize(sd.ref->bytes);
            head_raw_type_ = sd.ref->type;
            head_raw_shape_ = sd.ref->shape;
            it.host = head_raw_.data();
        } else {
            it.dev = sd.d.ptr;
            it.device = sd.d.device;
            if (sd.head_bf16) it.conv = core::Conv::Bf16ToQ8_0;
            if (sd.router_bf16) it.conv = core::Conv::Bf16High;
        }
        reads.add(it);
        dense += sd.d.bytes;
        dev_.emplace(sd.name, std::move(sd.d));
    }
    // DFLY HOOK: the drafter's weights, with the dense ones so the context is sized after them (no pack drafter, or --spec 0: none)
    spec_ = req.spec;
    if (req.draft)
        if (model::Result r = dfly_plan(pack_, reads, file, card_device(head_card()), dfly_); !r.ok()) return r;
    if (dfly_) {
        const DevTensor* out_w = tensor("output.weight");
        if (!out_w || !out_w->ptr) return {model::Status::Error, "hy4flash: pack has no output.weight tensor"};
        dfly_->head_q8 = out_w->ptr;   // the drafts read the target's own Q8_0 head
    }
    // [vision] the image encoder staged before the context and the tier are sized: it holds no VRAM afterwards
    if (req.vision) {
        if (!vis_.stage(pack_.vision, g.n_embd, err)) return {model::Status::Error, "hy4flash: vision: " + err};
        basalt::log::info("basalt hy4flash", "image encoder staged: %.0f MiB of weights in pinned memory, an image borrows the "
                          "expert tier's slots while it is read", (double) vis_.weights_bytes() / 1048576.0);
    }
    // the Engram table before the context and the tier are sized: under --ple-io ram its RAM is taken and held here,
    // and its bytes are a part of the start's one pass
    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        const std::string& epath = e.file_path.empty() ? path : e.file_path;
        if (!e.file_path.empty()) {
            basalt::log::info("basalt hy4flash", "engram: split-drive E4M3 table -> %s (%.2f GiB, --ple-io %s)",
                              epath.c_str(), (double) (e.rows * (uint64_t) e.row_bytes) / (double) kGiB,
                              req.ple_io.empty() ? "direct" : req.ple_io.c_str());
        }
        if (req.ple_io == "ram") {
            if (!engram_ram_.open(epath, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, reads, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return {model::Status::Error, "hy4flash: " + err};
        } else if (!engram_->open(epath, e.file_offset, e.rows, 256, 1 << 20, err, e.row_bytes)) {
            return {model::Status::Error, "hy4flash: " + err};
        }
    }
    // the context: refused when its caches would take more than half of what the weights leave; with a split, per card, and
    // the run takes what both cards agree on (--diag-gpu-same puts both parts on one card, which sizes as a single card does)
    {
        const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
        if (cards() == 2 && !req.gpus.diag_same) {
            int64_t least = 0;
            for (int c = 0; c < 2; ++c) {
                int sparse = 0;
                for (int l = 0; l < g.n_layers; ++l)
                    if (card_of(l) == c && !g.swa[(size_t) l]) ++sparse;
                OnDevice here(card_device(c));
                size_t free_b = 0, total_b = 0;
                basalt::core::gpu_mem_info(&free_b, &total_b);
                const ctxp::Plan p = ctxp::plan_context(want, g.context_length, free_b, sparse, kv_row_);
                if (!p.error.empty())
                    return {model::Status::Error, "hy4flash: card " + std::to_string(c) + ": " + p.error};
                least = least == 0 ? p.context : std::min(least, p.context);
            }
            ctx_ = least;
        } else {
            size_t free_b = 0, total_b = 0;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            int sparse = 0;
            for (int l = 0; l < g.n_layers; ++l) sparse += !g.swa[(size_t) l];
            const ctxp::Plan p = ctxp::plan_context(want, g.context_length, free_b, sparse, kv_row_);
            if (!p.error.empty()) return {model::Status::Error, "hy4flash: " + p.error};
            ctx_ = p.context;
        }
    }
    basalt::log::info("basalt hy4flash", "%zu dense tensors, %.2f GiB on the GPU", dev_.size(), (double) dense / (double) kGiB);

    // the sessions first, then the expert tier, sized from what they leave and opened by the first session; its reads are
    // queued in the start's plan
    flags_ = req;
    path_ = path;
    gpus_ = req.gpus;
    planning_ = &reads;
    model::Result r;
    {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "hy4flash: " + err};
        else sessions.push_back(std::move(s));
    }
    // each card's KV pool: what the weights and the first session leave above the reserve, the kernel modules' and graphs'
    // room and a prompt chunk's buffers, which holds a whole-context conversation; the expert tier, sized next, gives its
    // copies way to the caches as they grow (a session's own memory is reserved address space until it backs a position)
    const auto card_free = [&](int c, uint64_t& free_b) {
        OnDevice here(card_device(c));
        size_t f = 0, t = 0;
        if (basalt::core::gpu_mem_info(&f, &t) != cudaSuccess) {
            r = {model::Status::Error, "hy4flash: cannot query the free device memory"};
            return false;
        }
        free_b = f;
        return true;
    };
    if (r.ok()) program::log_vram_reserve("basalt hy4flash", vram_reserve());
    for (int c = 0; r.ok() && c < cards(); ++c) {
        uint64_t free_b = 0;
        if (!card_free(c, free_b)) break;
        const uint64_t keep = ((uint64_t) vram_reserve().mib << 20) + kPoolKeep;
        kv_pool_[(size_t) c].pool.set_budget(free_b > keep ? free_b - keep : 0);
    }
    // --kv-pool full|N: each card's floor is held now, before the expert tier takes what the card has left
    // (a floor that does not fit is refused once the slots are made, with the count of tokens every card fits)
    for (int c = 0; r.ok() && c < cards() && req.kv_floor != 0; ++c) {
        OnDevice here(card_device(c));
        std::string e;
        if (!core::hold_kv_floor(kv_pool_[(size_t) c], req.kv_floor, kv_floor_shape(c), kv_pool_[(size_t) c].pool.budget(), e, true))
            r = {model::Status::Error, e};
    }
    const auto check_floors = [&] {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[(size_t) c], 0});
        if (std::string e; !core::check_kv_floors(floors, e)) r = {model::Status::Error, e};
    };
    // one slot: no slot's buffers come out of the budgets later, so the floors are checked before the tier opens
    if (r.ok() && req.sessions <= 1) check_floors();
    if (r.ok()) r = sessions.front()->prepare();
    // the slots beside the first, once the tier is placed: the start's placement is the one-slot placement, and what they
    // take now comes out of the pools' budget
    for (int i = 1; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "hy4flash: " + err};
        else sessions.push_back(std::move(s));
    }
    for (int c = 0; r.ok() && c < cards() && sessions.size() > 1; ++c) {
        core::KvPool& p = kv_pool_[(size_t) c].pool;
        const uint64_t took = (uint64_t) (sessions.size() - 1) * slot_buffer_bytes(c);
        p.set_budget(p.budget() > took ? p.budget() - took : 0);
    }
    if (r.ok() && sessions.size() > 1) check_floors();
    batch_.set_slots((int) sessions.size());
    planning_ = nullptr;
    return r;
}

model::Result Hy4Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const core::OnDevice on(device_);
    std::string err;
    if (!head_raw_.empty()) {
        // Dequantize a quantized GGML output.weight (e.g. IQ3_S or Q3_K from GSQ-RCO GGUFs) into GPU Q8_0 rows once.
        auto it = dev_.find("output.weight");
        if (it == dev_.end() || !it->second.ptr || head_raw_shape_.size() != 2)
            return {model::Status::Error, "hy4flash: missing output.weight device buffer for quantized head"};
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) head_raw_type_);
        if (!tr || !tr->to_float)
            return {model::Status::Error, "hy4flash: no dequantizer for output.weight type " + std::to_string(head_raw_type_)};
        const int64_t n_in = (int64_t) head_raw_shape_[0];
        const int64_t n_out = (int64_t) head_raw_shape_[1];
        const size_t src_row = ggml_row_size((ggml_type) head_raw_type_, n_in);
        const size_t dst_row = (size_t) (n_in / 32) * 34;
        if (src_row * (size_t) n_out != head_raw_.size() || dst_row * (size_t) n_out != it->second.bytes)
            return {model::Status::Error, "hy4flash: output.weight byte count mismatch during Q8_0 conversion"};
        constexpr int64_t kChunkRows = 2048;
        std::vector<float> fbuf((size_t) kChunkRows * (size_t) n_in);
        std::vector<uint8_t> qbuf((size_t) kChunkRows * dst_row);
        OnDevice here(it->second.device);
        for (int64_t r0 = 0; r0 < n_out; r0 += kChunkRows) {
            const int64_t nr = std::min(kChunkRows, n_out - r0);
            for (int64_t r = 0; r < nr; ++r)
                tr->to_float(head_raw_.data() + (size_t) (r0 + r) * src_row, fbuf.data() + (size_t) r * (size_t) n_in, n_in);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, fbuf.data(), qbuf.data(), 0, nr, n_in);
            if (basalt::core::device_copy(static_cast<uint8_t*>(it->second.ptr) + (size_t) r0 * dst_row, qbuf.data(),
                                          (size_t) nr * dst_row, cudaMemcpyHostToDevice) != cudaSuccess)
                return {model::Status::Error, "hy4flash: device copy failed uploading Q8_0 output.weight"};
        }
        basalt::log::info("basalt hy4flash", "output.weight: converted %s -> Q8_0 (%.1f MiB on GPU)",
                          ggml_type_name((uint32_t) head_raw_type_), (double) it->second.bytes / 1048576.0);
        head_raw_.clear();
        head_raw_.shrink_to_fit();
    }
    {   // Repack eligible 2D Q8_0 dense projections in-place to wgemm::q8_planes (0 extra persistent VRAM) for
        // native_q8_planes_mmvq in decode and prefill::q8 INT8 tensor-core GEMM in prompt chunks.
        auto ends_with = [](const std::string& s, std::string_view suf) {
            return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
        };
        auto eligible = [&](const std::string& name, const DevTensor& d) -> bool {
            if (d.q8_planes || d.type != kTypeQ8_0 || !d.ptr || d.shape.size() != 2) return false;
            if (name == "output.weight" || ends_with(name, "attn_k_b.weight") || ends_with(name, "attn_v_b.weight"))
                return false;
            const uint64_t n_in = d.shape[0], n_out = d.shape[1];
            return n_in >= 256 && (n_in % 256) == 0 && n_out >= 2 && (n_out % 2) == 0 &&
                   d.bytes == n_out * (n_in / 32) * 34;
        };
        for (int c = 0; c < cards(); ++c) {
            const int dev_id = card_device(c);
            uint64_t max_b = 0;
            for (const auto& [name, d] : dev_)
                if (d.device == dev_id && eligible(name, d)) max_b = std::max(max_b, d.bytes);
            for (int l = 0; l < pack_.geo.n_layers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                auto bump_pair = [&](const std::string& na, const std::string& nb) {
                    auto ia = dev_.find(na), ib = dev_.find(nb);
                    if (ia != dev_.end() && ib != dev_.end() && ia->second.device == dev_id && ib->second.device == dev_id)
                        max_b = std::max(max_b, ia->second.bytes + ib->second.bytes);
                };
                bump_pair(p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight");
                if (l < pack_.geo.n_dense) bump_pair(p + "ffn_gate.weight", p + "ffn_up.weight");
                else bump_pair(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight");
            }
            if (max_b == 0) continue;
            OnDevice here(dev_id);
            void* tmp = nullptr;
            if (cudaMalloc(&tmp, (size_t) max_b) != cudaSuccess) {
                cudaGetLastError();
                return {model::Status::Error, "hy4flash: out of device memory converting Q8_0 projections to planes"};
            }
            auto pack_pair = [&](const std::string& na, const std::string& nb) -> model::Result {
                auto ia = dev_.find(na), ib = dev_.find(nb);
                if (ia == dev_.end() || ib == dev_.end()) return {};
                DevTensor& a = ia->second;
                DevTensor& b = ib->second;
                if (a.device != dev_id || b.device != dev_id || !eligible(na, a) || !eligible(nb, b) ||
                    a.shape[0] != b.shape[0])
                    return {};
                const int64_t n_in = (int64_t) a.shape[0], n_a = (int64_t) a.shape[1], n_b = (int64_t) b.shape[1];
                const int64_t total = n_a + n_b;
                const size_t codes_a = (size_t) n_a * (size_t) n_in, codes_b = (size_t) n_b * (size_t) n_in;
                const size_t sc_a = (size_t) n_a * (size_t) (n_in / 32) * 2, sc_b = (size_t) n_b * (size_t) (n_in / 32) * 2;
                const bool inplace_arena = a.in_arena && b.in_arena &&
                                           (static_cast<uint8_t*>(a.ptr) + a.bytes == static_cast<uint8_t*>(b.ptr));
                if (inplace_arena) {
                    // Repack both siblings into tmp, then write combined [codes_a | codes_b | sc_a | sc_b] back into
                    // the contiguous arena slice (exact same byte count, zero cudaMalloc / cudaFree!).
                    auto* dst = static_cast<uint8_t*>(a.ptr);
                    auto* ta = static_cast<uint8_t*>(tmp);
                    auto* tb = ta + a.bytes;
                    kernels::wgemm::q8_planes(a.ptr, n_a, n_in, ta, nullptr);
                    kernels::wgemm::q8_planes(b.ptr, n_b, n_in, tb, nullptr);
                    bool ok = basalt::core::device_copy(dst, ta, codes_a, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                              basalt::core::device_copy(dst + codes_a, tb, codes_b, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                              basalt::core::device_copy(dst + codes_a + codes_b, ta + codes_a, sc_a, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                              basalt::core::device_copy(dst + codes_a + codes_b + sc_a, tb + codes_b, sc_b, cudaMemcpyDeviceToDevice) == cudaSuccess;
                    if (!ok) return {model::Status::Error, "hy4flash: device copy failed packing arena pair " + na + " + " + nb};
                    cudaDeviceSynchronize();
                    a.ptr = dst;
                    a.q8_planes = true;
                    a.q8_planes_base = dst;
                    a.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b);
                    a.q8_planes_row0 = 0;
                    a.q8_planes_total = (int) total;
                    b.ptr = dst + codes_a;
                    b.q8_planes = true;
                    b.q8_planes_base = dst;
                    b.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b + sc_a);
                    b.q8_planes_row0 = (int) n_a;
                    b.q8_planes_total = (int) total;
                    return {};
                }
                void* packed = nullptr;
                if (cudaMalloc(&packed, (size_t) (a.bytes + b.bytes)) != cudaSuccess) {
                    cudaGetLastError();
                    return {};   // fall back to standalone in-place conversion on tight VRAM
                }
                auto* dst = static_cast<uint8_t*>(packed);
                auto* src = static_cast<const uint8_t*>(tmp);
                kernels::wgemm::q8_planes(a.ptr, n_a, n_in, tmp, nullptr);
                bool ok = basalt::core::device_copy(dst, src, codes_a, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                          basalt::core::device_copy(dst + codes_a + codes_b, src + codes_a, sc_a, cudaMemcpyDeviceToDevice) == cudaSuccess;
                if (ok) {
                    kernels::wgemm::q8_planes(b.ptr, n_b, n_in, tmp, nullptr);
                    ok = basalt::core::device_copy(dst + codes_a, src, codes_b, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                         basalt::core::device_copy(dst + codes_a + codes_b + sc_a, src + codes_b, sc_b, cudaMemcpyDeviceToDevice) == cudaSuccess;
                }
                if (!ok) {
                    cudaFree(packed);
                    return {model::Status::Error, "hy4flash: device copy failed packing " + na + " + " + nb};
                }
                cudaDeviceSynchronize();
                if (!a.in_arena) cudaFree(a.ptr);
                if (!b.in_arena) cudaFree(b.ptr);
                a.ptr = dst;
                a.in_arena = false;
                a.q8_planes = true;
                a.q8_planes_base = packed;
                a.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b);
                a.q8_planes_row0 = 0;
                a.q8_planes_total = (int) total;
                b.ptr = dst + codes_a;
                b.in_arena = false;
                b.q8_planes = true;
                b.q8_planes_base = packed;
                b.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b + sc_a);
                b.q8_planes_row0 = (int) n_a;
                b.q8_planes_total = (int) total;
                return {};
            };
            for (int l = 0; l < pack_.geo.n_layers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                if (auto r = pack_pair(p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight"); !r.ok()) {
                    cudaFree(tmp);
                    return r;
                }
                const auto [ga, ub] = l < pack_.geo.n_dense
                    ? std::pair<std::string, std::string>{p + "ffn_gate.weight", p + "ffn_up.weight"}
                    : std::pair<std::string, std::string>{p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"};
                if (auto r = pack_pair(ga, ub); !r.ok()) {
                    cudaFree(tmp);
                    return r;
                }
            }
            for (auto& [name, d] : dev_) {
                if (d.device != dev_id || !eligible(name, d)) continue;
                const int64_t n_in = (int64_t) d.shape[0], n_out = (int64_t) d.shape[1];
                kernels::wgemm::q8_planes(d.ptr, n_out, n_in, tmp, nullptr);
                if (basalt::core::device_copy(d.ptr, tmp, (size_t) d.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    cudaFree(tmp);
                    return {model::Status::Error, "hy4flash: device copy failed converting " + name + " to planes"};
                }
                d.q8_planes = true;
            }
            cudaDeviceSynchronize();
            cudaFree(tmp);
        }
    }
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, "hy4flash: " + err};
    }
    if (dfly_) {   // the drafts' head screen, made from the head the reads placed
        OnDevice here(card_device(head_card()));
        if (!dfly_->pack_screen(nullptr, err)) return {model::Status::Error, "hy4flash: " + err};
    }
    return {};
}

model::PeerHooks* Hy4Model::peer() const { return cut_ > 0 ? nullptr : shared_tier_[0].tier.get(); }

}  // namespace basalt::models::hy4flash
