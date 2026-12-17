// Synthetic, backend-agnostic unit test for the SuperVRAM compact GPU expert cache
// (ggml_backend_sched_set_expert_cache et al., see ggml-backend.h / ggml-backend.cpp).
//
// This uses two fully synthetic "fake" backends (plain malloc'd memory, no real CPU/CUDA
// device involved) so the test is fast, portable, and isolates the *scheduler's* cache
// bookkeeping from any specific backend's kernels. The "dev" backend implements just enough
// of GGML_OP_MUL_MAT_ID (naively, in plain loops) to make the routed computation observable.
//
// It verifies:
//  1. a host-resident 3-D MoE expert weight, routed through a bounded 2-slot device cache
//     across 3 sequential decode-like steps, produces results that exactly match an
//     independently computed reference for whichever logical expert each step routes to
//     (i.e. the cache copies/serves the *correct* expert's bytes, and the id remap is correct)
//  2. cumulative hit/miss/eviction counters exactly match a hand-verified LRU trace
//  3. requesting more distinct experts in one step than there are cache slots fails loudly
//     (GGML_STATUS_FAILED) instead of corrupting memory or crashing

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-impl.h"
#include "../ggml/src/ggml-backend-expert-scheduler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

// identifies whether a fake buffer-type/device plays the "host" (CPU-typed, weight owning)
// or "dev" (GPU-typed, cache owning) role, and points back at its own buffer type so that
// ggml_backend_dev_buffer_type() has something to return
struct fake_role {
    bool is_host;
    ggml_backend_buffer_type_t buft = nullptr;
};

// ---- buffer (malloc-backed, both roles share the same trivial memcpy semantics) ----

void fake_buffer_free(ggml_backend_buffer_t buffer) {
    free(buffer->context);
}

void * fake_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

void fake_buffer_set_tensor(ggml_backend_buffer_t, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
}

void fake_buffer_get_tensor(ggml_backend_buffer_t, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
}

void fake_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

const char * fake_buft_name(ggml_backend_buffer_type_t buft) {
    return ((fake_role *) buft->context)->is_host ? "fake-host" : "fake-dev";
}

ggml_backend_buffer_t fake_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * mem = malloc(size);
    memset(mem, 0, size);
    ggml_backend_buffer_i iface{};
    iface.free_buffer = fake_buffer_free;
    iface.get_base    = fake_buffer_get_base;
    iface.set_tensor  = fake_buffer_set_tensor;
    iface.get_tensor  = fake_buffer_get_tensor;
    iface.clear       = fake_buffer_clear;
    return ggml_backend_buffer_init(buft, iface, mem, size);
}

size_t fake_buft_get_alignment(ggml_backend_buffer_type_t) {
    return 32;
}

bool fake_buft_is_host(ggml_backend_buffer_type_t buft) {
    return ((fake_role *) buft->context)->is_host;
}

// ---- device ----

const char * fake_dev_get_name(ggml_backend_dev_t dev) {
    return ((fake_role *) dev->context)->is_host ? "fake-host-dev" : "fake-dev-dev";
}

const char * fake_dev_get_description(ggml_backend_dev_t dev) {
    return fake_dev_get_name(dev);
}

void fake_dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free = 0;
    *total = 0;
}

enum ggml_backend_dev_type fake_dev_get_type_host(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

enum ggml_backend_dev_type fake_dev_get_type_dev(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

void fake_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = fake_dev_get_name(dev);
    props->description = fake_dev_get_name(dev);
}

bool fake_dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor *) {
    return true;
}

bool fake_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    // mirrors the real behavior of e.g. a CUDA backend: it only "supports" its own
    // buffer type, never the plain host buffer type of another backend
    return dev->context == buft->context;
}

ggml_backend_buffer_type_t fake_dev_get_buffer_type(ggml_backend_dev_t dev) {
    return ((fake_role *) dev->context)->buft;
}

// ---- backend (stream) ----

const char * fake_backend_get_name(ggml_backend_t backend) {
    return fake_dev_get_name(backend->device);
}

void fake_backend_free(ggml_backend_t) {}

enum ggml_status fake_host_graph_compute(ggml_backend_t, struct ggml_cgraph * cgraph) {
    // the host backend only ever owns leaves (weight / inputs) in this test, never a node
    if (cgraph->n_nodes != 0) {
        fprintf(stderr, "fake_host_graph_compute: unexpected node on host backend\n");
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

// c = ggml_mul_mat_id(as, b, ids); as[cols,rows,n_rows_avail], b[cols,n_used,n_tokens],
// ids[n_used,n_tokens] i32, c[rows,n_used,n_tokens]. Deliberately naive (no quantization,
// no SIMD): this test only cares about correctness of the *cache's* data placement and id
// remap, not about kernel performance.
void compute_mul_mat_id(struct ggml_tensor * node) {
    const struct ggml_tensor * as  = node->src[0];
    const struct ggml_tensor * b   = node->src[1];
    const struct ggml_tensor * ids = node->src[2];

    const int64_t cols    = as->ne[0];
    const int64_t rows    = as->ne[1];
    const int64_t n_used  = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    const char * as_data  = (const char *) as->data;
    const char * b_data   = (const char *) b->data;
    const char * ids_data = (const char *) ids->data;
    char *       dst_data = (char *) node->data;

    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = *(const int32_t *) (ids_data + t * ids->nb[1] + s * ids->nb[0]);
            const float * w_e   = (const float *) (as_data + e * as->nb[2]);
            const float * b_col = (const float *) (b_data + t * b->nb[2] + s * b->nb[1]);
            float *       out   = (float *) (dst_data + t * node->nb[2] + s * node->nb[1]);
            for (int64_t j = 0; j < rows; ++j) {
                const float * w_row = (const float *) ((const char *) w_e + j * as->nb[1]);
                double sum = 0.0;
                for (int64_t i = 0; i < cols; ++i) {
                    sum += (double) w_row[i] * (double) b_col[i];
                }
                out[j] = (float) sum;
            }
        }
    }
}

enum ggml_status fake_dev_graph_compute(ggml_backend_t, struct ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID) {
            compute_mul_mat_id(node);
        } else if (node->op != GGML_OP_NONE) {
            fprintf(stderr, "fake_dev_graph_compute: unexpected op %s\n", ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

// expected value of sum_i w[i,j,e] for the deterministic fill w[i,j,e] = e*100 + j*10 + i,
// with the test's all-ones activation vector (see fill_weights/run_step below)
double expected_row_sum(int64_t cols, int32_t e, int64_t j) {
    double sum = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        sum += (double) (e * 100 + j * 10 + i);
    }
    return sum;
}

struct step_result {
    enum ggml_status status;
    std::vector<float> out; // [rows * n_used], only valid if status == SUCCESS
};

step_result run_step(ggml_backend_sched_t sched, struct ggml_tensor * w, int64_t cols, int64_t rows,
                      const std::vector<int32_t> & ids_vals) {
    const int64_t n_used = (int64_t) ids_vals.size();

    ggml_init_params params{};
    params.mem_size = 16 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, n_used, 1);
    ggml_set_input(b);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
    ggml_set_input(ids);
    struct ggml_tensor * y = ggml_mul_mat_id(ctx, w, b, ids);
    ggml_set_output(y);

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, graph)) {
        ggml_free(ctx);
        return { GGML_STATUS_ALLOC_FAILED, {} };
    }

    std::vector<float> b_data(cols * n_used, 1.0f); // all-ones activations -> output is a row-sum
    ggml_backend_tensor_set(b, b_data.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(ids, ids_vals.data(), 0, ggml_nbytes(ids));

    const enum ggml_status status = ggml_backend_sched_graph_compute(sched, graph);

    step_result result;
    result.status = status;
    if (status == GGML_STATUS_SUCCESS) {
        result.out.resize((size_t) (rows * n_used));
        ggml_backend_tensor_get(y, result.out.data(), 0, ggml_nbytes(y));
    }

    ggml_free(ctx);
    return result;
}

void run(const char * name, void (*f)()) {
    printf("%s ", name);
    fflush(stdout);
    f();
    printf("PASSED\n");
}

// shared fixture: two fake backends (dev=priority 0, host=priority 1/last, CPU-typed as
// required by ggml_backend_sched_new), plus one persistent host-resident 3-D weight tensor
struct fixture {
    fake_role host_role{ true,  nullptr };
    fake_role dev_role { false, nullptr };

    ggml_backend_buffer_type host_buft{};
    ggml_backend_buffer_type dev_buft{};
    ggml_backend_device      host_device{};
    ggml_backend_device      dev_device{};
    ggml_backend             host_backend{};
    ggml_backend             dev_backend{};

    ggml_context * ctx_model = nullptr;
    ggml_tensor *  w = nullptr;
    ggml_backend_buffer_t w_buffer = nullptr;

    const int64_t cols;
    const int64_t rows;
    const int64_t n_expert;

    explicit fixture(int64_t cols_ = 4, int64_t rows_ = 3, int64_t n_expert_ = 6) : cols(cols_), rows(rows_), n_expert(n_expert_) {
        host_buft.iface.get_name      = fake_buft_name;
        host_buft.iface.alloc_buffer  = fake_buft_alloc_buffer;
        host_buft.iface.get_alignment = fake_buft_get_alignment;
        host_buft.iface.is_host       = fake_buft_is_host;
        host_buft.device              = &host_device;
        host_buft.context             = &host_role;
        host_role.buft                = &host_buft;

        dev_buft.iface = host_buft.iface; // identical vtable, only context differs
        dev_buft.device  = &dev_device;
        dev_buft.context = &dev_role;
        dev_role.buft    = &dev_buft;

        host_device.iface.get_name        = fake_dev_get_name;
        host_device.iface.get_description = fake_dev_get_description;
        host_device.iface.get_memory      = fake_dev_get_memory;
        host_device.iface.get_type        = fake_dev_get_type_host;
        host_device.iface.get_props       = fake_dev_get_props;
        host_device.iface.get_buffer_type = fake_dev_get_buffer_type;
        host_device.iface.supports_op     = fake_dev_supports_op;
        host_device.iface.supports_buft   = fake_dev_supports_buft;
        host_device.context               = &host_role;

        dev_device.iface = host_device.iface;
        dev_device.iface.get_type = fake_dev_get_type_dev;
        dev_device.context        = &dev_role;

        host_backend.iface.get_name      = fake_backend_get_name;
        host_backend.iface.free          = fake_backend_free;
        host_backend.iface.graph_compute = fake_host_graph_compute;
        host_backend.device              = &host_device;
        host_backend.context             = &host_role;

        dev_backend.iface = host_backend.iface;
        dev_backend.iface.graph_compute = fake_dev_graph_compute;
        dev_backend.device              = &dev_device;
        dev_backend.context             = &dev_role;

        ggml_init_params params{};
        params.mem_size = 4 * ggml_tensor_overhead();
        params.no_alloc = true;
        ctx_model = ggml_init(params);

        w = ggml_new_tensor_3d(ctx_model, GGML_TYPE_F32, cols, rows, n_expert);
        ggml_set_name(w, "expert_weight");
        w_buffer = ggml_backend_buft_alloc_buffer(&host_buft, ggml_nbytes(w));
        GGML_ASSERT(ggml_backend_tensor_alloc(w_buffer, w, ggml_backend_buffer_get_base(w_buffer)) == GGML_STATUS_SUCCESS);
        ggml_backend_buffer_set_usage(w_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // deterministic fill: w[i,j,e] = e*100 + j*10 + i
        std::vector<float> host_w((size_t) (cols * rows * n_expert));
        for (int64_t e = 0; e < n_expert; ++e) {
            for (int64_t j = 0; j < rows; ++j) {
                for (int64_t i = 0; i < cols; ++i) {
                    host_w[(size_t) (e * rows * cols + j * cols + i)] = (float) (e * 100 + j * 10 + i);
                }
            }
        }
        ggml_backend_tensor_set(w, host_w.data(), 0, ggml_nbytes(w));
    }

    ~fixture() {
        ggml_backend_buffer_free(w_buffer);
        ggml_free(ctx_model);
    }

    ggml_backend_sched_t new_sched(int n_slots_min, bool direct_io = false) {
        const size_t expert_size = (size_t) (cols * rows) * sizeof(float);
        ggml_backend_t backends[2] = { &dev_backend, &host_backend };
        ggml_backend_buffer_type_t bufts[2] = { &dev_buft, &host_buft };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 64, /*parallel=*/false, /*op_offload=*/true);

        ggml_backend_sched_expert_cache_params xc_params{};
        xc_params.capacity_bytes = (size_t) n_slots_min * expert_size;
        xc_params.policy         = GGML_SCHED_EXPERT_CACHE_LRU;
        xc_params.n_slots_min    = n_slots_min;
        xc_params.direct_io      = direct_io ? 1 : 0;
        xc_params.io_threads     = 3;
        ggml_backend_sched_set_expert_cache(sched, &xc_params);

        return sched;
    }
};

void test_cache_correctness_and_stats() {
    fixture fx;
    ggml_backend_sched_t sched = fx.new_sched(/*n_slots_min=*/2);
    GGML_ASSERT(ggml_backend_sched_expert_cache_enabled(sched));

    // hand-verified LRU trace (see comment block below) against the real
    // ggml_backend_sched_expert_cache_load implementation:
    //   step1 ids={0,1}: cold, 2 misses, 0 hits, 0 evictions -> slot0=e0, slot1=e1
    //   step2 ids={0,2}: e0 hit, e2 miss evicting e1 (LRU)   -> slot0=e0, slot1=e2
    //   step3 ids={1,2}: e2 hit, e1 miss evicting e0 (LRU)   -> slot0=e1, slot1=e2
    // cumulative: accesses=6, hits=2, misses=4, evictions=2
    const std::vector<std::vector<int32_t>> steps = { {0, 1}, {0, 2}, {1, 2} };

    for (const auto & ids_vals : steps) {
        step_result result = run_step(sched, fx.w, fx.cols, fx.rows, ids_vals);
        GGML_ASSERT(result.status == GGML_STATUS_SUCCESS);
        for (size_t s = 0; s < ids_vals.size(); ++s) {
            for (int64_t j = 0; j < fx.rows; ++j) {
                const double expected = expected_row_sum(fx.cols, ids_vals[s], j);
                const double actual   = result.out[s * (size_t) fx.rows + (size_t) j];
                if (expected != actual) {
                    fprintf(stderr, "mismatch at expert=%d row=%lld: expected=%f actual=%f\n",
                            ids_vals[s], (long long) j, expected, actual);
                    GGML_ABORT("expert cache output mismatch");
                }
            }
        }
    }

    struct ggml_backend_sched_expert_cache_stats stats {};
    ggml_backend_sched_get_expert_cache_stats(sched, &stats);
    GGML_ASSERT(stats.accesses  == 6);
    GGML_ASSERT(stats.hits      == 2);
    GGML_ASSERT(stats.misses    == 4);
    GGML_ASSERT(stats.evictions == 2);
    GGML_ASSERT(stats.n_slots_total == 2);

    ggml_backend_sched_reset_expert_cache_stats(sched);
    struct ggml_backend_sched_expert_cache_stats stats_after_reset {};
    ggml_backend_sched_get_expert_cache_stats(sched, &stats_after_reset);
    GGML_ASSERT(stats_after_reset.accesses == 0);
    GGML_ASSERT(stats_after_reset.hits == 0);
    GGML_ASSERT(stats_after_reset.n_slots_total == 2); // layout-only counters survive a stats reset

    ggml_backend_sched_set_expert_cache(sched, nullptr);
    GGML_ASSERT(!ggml_backend_sched_expert_cache_enabled(sched));

    ggml_backend_sched_free(sched);
}

void test_cache_disabled_is_noop() {
    fixture fx;
    ggml_backend_t backends[2] = { &fx.dev_backend, &fx.host_backend };
    ggml_backend_buffer_type_t bufts[2] = { &fx.dev_buft, &fx.host_buft };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 64, false, true);
    GGML_ASSERT(!ggml_backend_sched_expert_cache_enabled(sched));

    struct ggml_backend_sched_expert_cache_stats stats {};
    ggml_backend_sched_get_expert_cache_stats(sched, &stats);
    GGML_ASSERT(stats.accesses == 0 && stats.n_slots_total == 0);

    ggml_backend_sched_free(sched);
}

// requesting more distinct experts in one step than the configured cache has slots for must
// fail loudly (a documented v1 limitation - see docs/IMPLEMENTATION_STATUS.md), not crash or
// silently corrupt the output
void test_oversized_step_fails_cleanly() {
    fixture fx;
    ggml_backend_sched_t sched = fx.new_sched(/*n_slots_min=*/2);

    // warm the cache up first so we know a real failure path is exercised, not just a cold start
    step_result warm = run_step(sched, fx.w, fx.cols, fx.rows, { 0, 1 });
    GGML_ASSERT(warm.status == GGML_STATUS_SUCCESS);

    step_result oversized = run_step(sched, fx.w, fx.cols, fx.rows, { 3, 4, 5 }); // 3 distinct > 2 slots
    GGML_ASSERT(oversized.status == GGML_STATUS_FAILED);
    GGML_ASSERT(oversized.out.empty());

    // the scheduler must remain usable afterwards for a step that fits again
    step_result recovered = run_step(sched, fx.w, fx.cols, fx.rows, { 0, 1 });
    GGML_ASSERT(recovered.status == GGML_STATUS_SUCCESS);
    for (int64_t j = 0; j < fx.rows; ++j) {
        GGML_ASSERT(recovered.out[0 * (size_t) fx.rows + (size_t) j] == (float) expected_row_sum(fx.cols, 0, j));
        GGML_ASSERT(recovered.out[1 * (size_t) fx.rows + (size_t) j] == (float) expected_row_sum(fx.cols, 1, j));
    }

    ggml_backend_sched_free(sched);
}

// ---- ASS: SpeculativeGate (svram::SpeculativeGate, ggml-backend-expert-scheduler.h) ----
//
// Phase 2 of the ASS port (see docs/SPEC plan / writer_handoff/EVIDENCE_LEDGER.md "ASS"
// sections): the confidence-gate logic in isolation, no ggml_backend_sched involved. Reference
// values below were generated by running the actual Python implementation
// (supervram/predictors.py::ConfidencePredictor, supervram/scheduler.py::plan_window) on the
// identical input sequence -- not hand-derived -- specifically because a first hand-derivation
// attempt here caught a real bug (float vs double precision: two confidence values that are
// conceptually both "2/3" land on different doubles depending on their EMA update path, and
// that residual difference is what plan_window's p_use tie-break actually keys off in practice).

// exact bit patterns of the Python reference's final confidence table (see hex() dump), so
// these tests catch a precision regression (e.g. float used instead of double), not just a
// "close enough" logic bug.
void test_gate_confidence_matches_python_reference() {
    svram::SpeculativeGate gate;

    // mirrors AdaptiveSpeculativeScheduler.record_and_observe's rhythm: observe() against
    // whatever was pending, THEN set_pending() for the next visit.
    const struct { std::vector<int32_t> candidates; std::vector<int32_t> chosen; } steps[] = {
        { {1, 2, 3}, {1, 2} },
        { {1, 2, 4}, {1, 4} },
        { {1, 2, 4}, {1, 2, 4} },
        { {1, 2, 4}, {2} },
    };
    for (const auto & step : steps) {
        gate.observe(/*layer=*/0, step.chosen);
        gate.set_pending(/*layer=*/0, step.candidates);
    }

    const double expected[5] = { 0.0, 0.6666666666666666, 0.6666666666666667, 0.0, 0.5 }; // index 1..4
    for (int32_t e = 1; e <= 4; e++) {
        const double actual = gate.confidence_of(0, e);
        if (actual != expected[e]) {
            fprintf(stderr, "expert=%d: expected=%.17g actual=%.17g (bit-exact mismatch vs Python reference)\n",
                    e, expected[e], actual);
            GGML_ABORT("SpeculativeGate confidence diverged from the Python reference");
        }
    }
    // expert 3 was only ever a candidate once (step 1) and missed -> single observation, hit=0,
    // effective_alpha = min(alpha, 0/1) = 0, so confidence = 0*default + 1*0 = 0.0 exactly.
    GGML_ASSERT(gate.confidence_of(0, 3) == 0.0);
    // never-seen expert must return the neutral default, not 0 or some other fallback.
    GGML_ASSERT(gate.confidence_of(0, 99) == 0.5);
}

// Reproduces the exact fire/no-fire pattern computed by the real
// AdaptiveSpeculativeScheduler.plan_window on the same confidence table + a fixed candidate
// pool, including the floating-point-noise-driven tie-break order documented above (Python:
// expert=2 sorts before expert=1 among p_use~=0.6667 ties, NOT the "larger t_read first" the
// plan-window docstring's stated tie-break rule alone would suggest -- confirmed against the
// real Python run, not assumed).
void test_gate_plan_window_matches_python_reference() {
    const struct { std::vector<int32_t> candidates; std::vector<int32_t> chosen; } steps[] = {
        { {1, 2, 3}, {1, 2} },
        { {1, 2, 4}, {1, 4} },
        { {1, 2, 4}, {1, 2, 4} },
        { {1, 2, 4}, {2} },
    };
    // sizes chosen to deliberately vary t_read across experts (bytes / (2.4 GB/s)):
    // expert1: 300MB->0.125s, expert2: 150MB->0.0625s, expert3: 900MB->0.375s, expert4: 150MB->0.0625s
    const std::vector<svram::SpeculativeCandidate> pool = {
        {0, 1, 0.125}, {0, 2, 0.0625}, {0, 3, 0.375}, {0, 4, 0.0625},
        {0, 1, 0.125}, {0, 2, 0.0625}, {0, 3, 0.375}, {0, 4, 0.0625},
    };
    svram::SpeculativeGateConfig cfg;
    cfg.compute_ms_per_layer = 0.19;
    cfg.gate_threshold = 0.3;
    cfg.top_k = 4;
    svram::SpeculativeGate gate2(cfg);
    // re-run the same observe/set_pending trace on gate2 (fresh instance with the target config)
    for (const auto & step : steps) {
        gate2.observe(0, step.chosen);
        gate2.set_pending(0, step.candidates);
    }

    const auto decisions = gate2.plan_window(pool, /*window_steps=*/2);
    // budget_seconds = 0.19/1000 * 2 = 0.00038; top_k=4 keeps only the highest-(p_use,t_read)
    // 4 of the 8 pooled entries -- per the Python reference run, that is expert=2 (x2) then
    // expert=1 (x2), all of which fail the budget (0.0625s and 0.125s both exceed 0.00038s).
    GGML_ASSERT(decisions.size() == 4);
    const int32_t expected_order[4] = { 2, 2, 1, 1 };
    for (size_t i = 0; i < decisions.size(); i++) {
        if (decisions[i].key.expert != expected_order[i]) {
            fprintf(stderr, "position %zu: expected expert=%d actual expert=%d\n", i, expected_order[i], decisions[i].key.expert);
            GGML_ABORT("SpeculativeGate::plan_window pool order diverged from the Python reference");
        }
        GGML_ASSERT(decisions[i].fire == false); // every candidate's t_read exceeds the tiny 2-step budget
    }
}

// A candidate whose confidence clears the gate_threshold AND whose read fits the remaining
// budget must fire; once the budget is spent, a later (lower-priority) candidate that would
// still individually fit is correctly refused if an earlier, higher-confidence candidate
// already consumed the budget it needed -- this is the actual point of "budget-pooled" (a
// per-candidate-independent gate would fire both).
void test_gate_budget_is_shared_not_per_candidate() {
    svram::SpeculativeGateConfig cfg;
    cfg.compute_ms_per_layer = 100.0; // generous budget in ms so the numbers are easy to reason about
    cfg.gate_threshold = 0.3;
    cfg.top_k = 8;
    svram::SpeculativeGate gate(cfg);
    gate.observe(0, {});               // no-op, nothing pending yet
    gate.set_pending(0, {1, 2});
    gate.observe(0, {1, 2});           // both hit -> confidence(1)=confidence(2)=1.0 after 1 observation

    // budget_seconds = 100/1000 * 1 = 0.1s. Two candidates at 0.06s each: the first fits, the
    // second does not (0.06 + 0.06 = 0.12 > 0.1), even though each individually is well under
    // the total budget and both have maximal confidence.
    const std::vector<svram::SpeculativeCandidate> pool = { {0, 1, 0.06}, {0, 2, 0.06} };
    const auto decisions = gate.plan_window(pool, /*window_steps=*/1);
    GGML_ASSERT(decisions.size() == 2);
    GGML_ASSERT(decisions[0].fire == true);
    GGML_ASSERT(decisions[1].fire == false);
}

// A second observe() for the same layer without an intervening set_pending() must be a no-op
// (matches Python's dict.pop(..., None) semantics) -- confirms the pending-set consumption
// behavior, not just the EMA math.
void test_gate_observe_without_pending_is_noop() {
    svram::SpeculativeGate gate;
    gate.set_pending(0, {5});
    gate.observe(0, {5}); // consumes the pending set: confidence(0,5) becomes 1.0
    GGML_ASSERT(gate.confidence_of(0, 5) == 1.0);
    gate.observe(0, {});  // nothing pending anymore -> must not touch confidence(0,5)
    GGML_ASSERT(gate.confidence_of(0, 5) == 1.0);
}

// ---- direct I/O read path (patch 0011: SVRAM_IO_PIPELINE / SVRAM_IO_CHUNK_KIB) ----
//
// Misses read with O_DIRECT from a real file must give exactly the same outputs and the same
// hit/miss/eviction statistics as the plain host-memory path. The weight is written behind a
// 1000-byte header so that no expert starts on a 4 KiB boundary (exercises the head/tail
// alignment handling), and experts are 32 KiB so that a 4 KiB chunk size really splits every
// expert into several reads that complete out of order across the I/O threads.

#if defined(__linux__)
struct direct_case_result {
    std::vector<std::vector<float>> outs;
    ggml_backend_sched_expert_cache_stats stats;
};

direct_case_result run_direct_case(fixture & fx, bool direct, const char * pipeline, const char * chunk_kib,
                                   const std::vector<std::vector<int32_t>> & steps) {
    if (pipeline)  { setenv("SVRAM_IO_PIPELINE", pipeline, 1); }  else { unsetenv("SVRAM_IO_PIPELINE"); }
    if (chunk_kib) { setenv("SVRAM_IO_CHUNK_KIB", chunk_kib, 1); } else { unsetenv("SVRAM_IO_CHUNK_KIB"); }
    ggml_backend_sched_t sched = fx.new_sched(/*n_slots_min=*/3, direct);
    unsetenv("SVRAM_IO_PIPELINE");
    unsetenv("SVRAM_IO_CHUNK_KIB");

    direct_case_result r;
    for (const auto & ids_vals : steps) {
        step_result step = run_step(sched, fx.w, fx.cols, fx.rows, ids_vals);
        GGML_ASSERT(step.status == GGML_STATUS_SUCCESS);
        for (size_t s = 0; s < ids_vals.size(); ++s) {
            for (int64_t j = 0; j < fx.rows; ++j) {
                if ((double) step.out[s * (size_t) fx.rows + (size_t) j] != expected_row_sum(fx.cols, ids_vals[s], j)) {
                    fprintf(stderr, "direct-io mismatch: expert=%d row=%lld\n", ids_vals[s], (long long) j);
                    GGML_ABORT("direct I/O output mismatch");
                }
            }
        }
        r.outs.push_back(std::move(step.out));
    }
    ggml_backend_sched_get_expert_cache_stats(sched, &r.stats);
    ggml_backend_sched_free(sched);
    return r;
}

void test_direct_io_paths_match_host_path() {
    fixture fx(/*cols=*/1024, /*rows=*/8, /*n_expert=*/8); // 32 KiB per expert

    const char * tmpdir = getenv("TMPDIR");
    std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/test-expert-cache-XXXXXX";
    std::vector<char> path_buf(path.begin(), path.end());
    path_buf.push_back('\0');
    const int wfd = mkstemp(path_buf.data());
    GGML_ASSERT(wfd >= 0);
    path = path_buf.data();

    const size_t header = 1000;
    std::vector<uint8_t> file_bytes(header + ggml_nbytes(fx.w), 0xAB);
    ggml_backend_tensor_get(fx.w, file_bytes.data() + header, 0, ggml_nbytes(fx.w));
    GGML_ASSERT(write(wfd, file_bytes.data(), file_bytes.size()) == (ssize_t) file_bytes.size());
    close(wfd);

    const int probe = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (probe < 0) {
        printf("(SKIPPED: O_DIRECT not supported in %s) ", path.c_str());
        unlink(path.c_str());
        return;
    }
    close(probe);
    ggml_backend_expert_source_register(fx.w, path.c_str(), header);

    // 3 slots, 8 experts: misses, hits and LRU evictions, several misses per step
    const std::vector<std::vector<int32_t>> steps = {
        {0, 1, 2}, {0, 3}, {4, 5, 6}, {7, 0}, {1, 2, 3}, {3, 2}, {6, 5, 4}, {0, 7},
    };

    const direct_case_result ref = run_direct_case(fx, /*direct=*/false, nullptr, nullptr, steps);
    GGML_ASSERT(ref.stats.bytes_ssd == 0);

    struct cfg { const char * pipeline; const char * chunk; };
    const cfg cases[] = { {nullptr, nullptr}, {"1", nullptr}, {nullptr, "4"}, {"1", "4"}, {"1", "12"} };
    for (const cfg & c : cases) {
        const direct_case_result got = run_direct_case(fx, /*direct=*/true, c.pipeline, c.chunk, steps);
        GGML_ASSERT(got.outs == ref.outs);
        GGML_ASSERT(got.stats.accesses  == ref.stats.accesses);
        GGML_ASSERT(got.stats.hits      == ref.stats.hits);
        GGML_ASSERT(got.stats.misses    == ref.stats.misses);
        GGML_ASSERT(got.stats.evictions == ref.stats.evictions);
        GGML_ASSERT(got.stats.bytes_ssd >= got.stats.misses * (uint64_t) (fx.cols * fx.rows * sizeof(float)));
    }

    unlink(path.c_str());
}

// ---- prefill read-ahead (patch 0012: SVRAM_PREFILL_READAHEAD_MIB) ----
//
// Prompt batches (more tokens than the slot cache takes) stream the used experts of each weight
// straight from the file. With read-ahead the next weight in the learned stream order is read in
// the background and the copy is served from that buffer. Two weights with different contents
// (so that serving the wrong buffer cannot go unnoticed) are used by a batch of 16 tokens.
bool fake_dev_offload_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT_ID;
}

struct prefill_result {
    std::vector<std::vector<float>> outs;
    ggml_backend_sched_expert_cache_stats stats;
};

prefill_result run_prefill_case(fixture & fx, ggml_tensor * w2, const char * ra_mib, int n_steps) {
    if (ra_mib) { setenv("SVRAM_PREFILL_READAHEAD_MIB", ra_mib, 1); } else { unsetenv("SVRAM_PREFILL_READAHEAD_MIB"); }
    setenv("SVRAM_PREFILL_READAHEAD_MIN_TOKENS", "8", 1);
    ggml_backend_sched_t sched = fx.new_sched(/*n_slots_min=*/3, /*direct_io=*/true);
    unsetenv("SVRAM_PREFILL_READAHEAD_MIB");
    unsetenv("SVRAM_PREFILL_READAHEAD_MIN_TOKENS");

    const int64_t n_used = 2, n_tokens = 16;
    prefill_result r;
    for (int step = 0; step < n_steps; ++step) {
        ggml_init_params params{};
        params.mem_size = 16 * ggml_tensor_overhead() + ggml_graph_overhead();
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, fx.cols, n_used, n_tokens);
        ggml_set_input(b);
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_set_input(ids);
        struct ggml_tensor * y1 = ggml_mul_mat_id(ctx, fx.w, b, ids);
        struct ggml_tensor * y2 = ggml_mul_mat_id(ctx, w2, b, ids);
        ggml_set_output(y1);
        ggml_set_output(y2);
        struct ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y1);
        ggml_build_forward_expand(graph, y2);

        ggml_backend_sched_reset(sched);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
        std::vector<float> b_data((size_t) (fx.cols * n_used * n_tokens), 1.0f);
        std::vector<int32_t> ids_data((size_t) (n_used * n_tokens));
        for (int64_t t = 0; t < n_tokens; ++t) { // every expert used, varying per step
            ids_data[(size_t) (t * n_used + 0)] = (int32_t) ((t + step) % fx.n_expert);
            ids_data[(size_t) (t * n_used + 1)] = (int32_t) ((t + step + 3) % fx.n_expert);
        }
        ggml_backend_tensor_set(b, b_data.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, ids_data.data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);

        for (int which = 0; which < 2; ++which) {
            struct ggml_tensor * y = which == 0 ? y1 : y2;
            std::vector<float> out((size_t) ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t s = 0; s < n_used; ++s) {
                    const int32_t e = ids_data[(size_t) (t * n_used + s)];
                    for (int64_t j = 0; j < fx.rows; ++j) {
                        const double expected = expected_row_sum(fx.cols, e, j) + (which == 1 ? 1000.0 * fx.cols : 0.0);
                        if ((double) out[(size_t) ((t * n_used + s) * fx.rows + j)] != expected) {
                            fprintf(stderr, "read-ahead mismatch: weight=%d token=%lld expert=%d row=%lld\n",
                                    which, (long long) t, e, (long long) j);
                            GGML_ABORT("prefill read-ahead output mismatch");
                        }
                    }
                }
            }
            r.outs.push_back(std::move(out));
        }
        ggml_free(ctx);
    }
    ggml_backend_sched_get_expert_cache_stats(sched, &r.stats);
    ggml_backend_sched_free(sched);
    return r;
}

void test_prefill_readahead_matches_direct() {
    fixture fx(/*cols=*/1024, /*rows=*/8, /*n_expert=*/8);
    fx.dev_device.iface.offload_op = fake_dev_offload_op;

    // second weight, w2[i,j,e] = w[i,j,e] + 1000, in its own host buffer
    ggml_init_params params{};
    params.mem_size = 2 * ggml_tensor_overhead();
    params.no_alloc = true;
    ggml_context * ctx2 = ggml_init(params);
    ggml_tensor * w2 = ggml_new_tensor_3d(ctx2, GGML_TYPE_F32, fx.cols, fx.rows, fx.n_expert);
    ggml_set_name(w2, "expert_weight_2");
    ggml_backend_buffer_t w2_buffer = ggml_backend_buft_alloc_buffer(&fx.host_buft, ggml_nbytes(w2));
    GGML_ASSERT(ggml_backend_tensor_alloc(w2_buffer, w2, ggml_backend_buffer_get_base(w2_buffer)) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(w2_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> host_w((size_t) ggml_nelements(w2));
    ggml_backend_tensor_get(fx.w, host_w.data(), 0, ggml_nbytes(fx.w));
    for (float & v : host_w) {
        v += 1000.0f;
    }
    ggml_backend_tensor_set(w2, host_w.data(), 0, ggml_nbytes(w2));

    // one file, both weights, neither 4 KiB aligned
    const char * tmpdir = getenv("TMPDIR");
    std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/test-expert-cache-ra-XXXXXX";
    std::vector<char> path_buf(path.begin(), path.end());
    path_buf.push_back('\0');
    const int wfd = mkstemp(path_buf.data());
    GGML_ASSERT(wfd >= 0);
    path = path_buf.data();
    const size_t off1 = 1000, off2 = off1 + ggml_nbytes(fx.w) + 300;
    std::vector<uint8_t> file_bytes(off2 + ggml_nbytes(w2), 0xAB);
    ggml_backend_tensor_get(fx.w, file_bytes.data() + off1, 0, ggml_nbytes(fx.w));
    ggml_backend_tensor_get(w2, file_bytes.data() + off2, 0, ggml_nbytes(w2));
    GGML_ASSERT(write(wfd, file_bytes.data(), file_bytes.size()) == (ssize_t) file_bytes.size());
    close(wfd);
    const int probe = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (probe < 0) {
        printf("(SKIPPED: O_DIRECT not supported) ");
    } else {
        close(probe);
        ggml_backend_expert_source_register(fx.w, path.c_str(), off1);
        ggml_backend_expert_source_register(w2, path.c_str(), off2);

        const prefill_result ref = run_prefill_case(fx, w2, nullptr, 6);
        GGML_ASSERT(ref.stats.ra_served == 0 && ref.stats.ra_bytes_read == 0);
        GGML_ASSERT(ref.stats.bytes_ssd > 0); // the prompt-batch copies really went through the direct-read path

        const prefill_result got = run_prefill_case(fx, w2, "1", 6); // 1 MiB: 3 buffers of ~268 KiB
        GGML_ASSERT(got.outs == ref.outs);
        printf("[ra_served=%llu ra_bytes_read=%llu ssd %llu->%llu] ", (unsigned long long) got.stats.ra_served, (unsigned long long) got.stats.ra_bytes_read, (unsigned long long) ref.stats.bytes_ssd, (unsigned long long) got.stats.bytes_ssd);
        GGML_ASSERT(got.stats.ra_served >= 6);       // steady state: every copy after the first two splits
        GGML_ASSERT(got.stats.ra_bytes_read > 0);
        GGML_ASSERT(got.stats.bytes_ssd < ref.stats.bytes_ssd); // reads moved off the critical path

        const prefill_result small = run_prefill_case(fx, w2, "0", 6); // budget too small / off: plain direct reads
        GGML_ASSERT(small.outs == ref.outs && small.stats.ra_served == 0);
    }

    unlink(path.c_str());
    ggml_backend_buffer_free(w2_buffer);
    ggml_free(ctx2);
}
#endif

} // namespace

int main() {
    run("test_cache_correctness_and_stats", test_cache_correctness_and_stats);
    run("test_cache_disabled_is_noop", test_cache_disabled_is_noop);
    run("test_oversized_step_fails_cleanly", test_oversized_step_fails_cleanly);
    run("test_gate_confidence_matches_python_reference", test_gate_confidence_matches_python_reference);
    run("test_gate_plan_window_matches_python_reference", test_gate_plan_window_matches_python_reference);
    run("test_gate_budget_is_shared_not_per_candidate", test_gate_budget_is_shared_not_per_candidate);
    run("test_gate_observe_without_pending_is_noop", test_gate_observe_without_pending_is_noop);
#if defined(__linux__)
    run("test_direct_io_paths_match_host_path", test_direct_io_paths_match_host_path);
    run("test_prefill_readahead_matches_direct", test_prefill_readahead_matches_direct);
#endif
    return 0;
}
