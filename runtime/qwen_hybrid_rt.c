/*
 * Hybrid Qwen3-Embedding runtime for Allwinner A733 NPU (VIPLite):
 *   - Linear projections & attention matmuls run on NPU int16 NN engine (56 half-block NBGs).
 *   - Residual Add, RMSNorm, and int16 quantization/dequant run on CPU in float32 (OpenMP).
 */
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vip_lite.h"

typedef struct {
    vip_buffer buf;
    void *ptr;
    uint32_t bytes, count;
    vip_enum fmt, qf;
    int32_t fp;
} Tensor;

typedef struct {
    vip_network net;
    int nin;
    Tensor in0, in1, out;
} HalfNet;

typedef struct {
    int nl, seq;
    float eps;
    HalfNet *attn, *mlp;
    float *ln1_w, *ln2_w, *final_w;
    float *x, *x1, *tmp_h;
    uint16_t *mask_h;
    double last_npu_ms;
} Ctx;

static int g_init = 0;

static uint16_t f2h(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static int make_tensor(vip_network net, int is_out, int idx, Tensor *t) {
    vip_buffer_create_params_t p;
    memset(&p, 0, sizeof(p));
    vip_status_e (*q)(vip_network, vip_uint32_t, vip_enum, void *) =
        is_out ? vip_query_output : vip_query_input;
    uint32_t dims = 0, sizes[6] = {0};
    if (q(net, (uint32_t)idx, VIP_BUFFER_PROP_NUM_OF_DIMENSION, &dims) != VIP_SUCCESS) return -1;
    if (q(net, (uint32_t)idx, VIP_BUFFER_PROP_SIZES_OF_DIMENSION, sizes) != VIP_SUCCESS) return -1;
    if (q(net, (uint32_t)idx, VIP_BUFFER_PROP_DATA_FORMAT, &t->fmt) != VIP_SUCCESS) return -1;
    if (q(net, (uint32_t)idx, VIP_BUFFER_PROP_QUANT_FORMAT, &t->qf) != VIP_SUCCESS) return -1;
    t->fp = 0;
    if (t->qf == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT)
        q(net, (uint32_t)idx, VIP_BUFFER_PROP_FIXED_POINT_POS, &t->fp);
    p.num_of_dims = dims;
    uint32_t cnt = 1, esz = 2;
    for (uint32_t i = 0; i < dims; i++) { p.sizes[i] = sizes[i]; cnt *= sizes[i]; }
    if (t->fmt == VIP_BUFFER_FORMAT_FP32) esz = 4;
    else if (t->fmt == VIP_BUFFER_FORMAT_UINT8 || t->fmt == VIP_BUFFER_FORMAT_INT8) esz = 1;
    p.data_format = t->fmt;
    p.quant_format = t->qf;
    if (t->qf == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT) p.quant_data.dfp.fixed_point_pos = t->fp;
    p.memory_type = VIP_BUFFER_MEMORY_TYPE_DEFAULT;
    if (vip_create_buffer(&p, sizeof(p), &t->buf) != VIP_SUCCESS) return -1;
    t->count = cnt;
    t->bytes = cnt * esz;
    t->ptr = vip_map_buffer(t->buf);
    return t->ptr ? 0 : -1;
}

static HalfNet *load_half(const char *path, int expect_in1) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *nb = malloc((size_t)sz);
    if (!nb || fread(nb, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(nb); return NULL; }
    fclose(f);

    HalfNet *h = (HalfNet *)calloc(1, sizeof(HalfNet));
    if (vip_create_network(nb, (uint32_t)sz, VIP_CREATE_NETWORK_FROM_MEMORY, &h->net) != VIP_SUCCESS) {
        fprintf(stderr, "vip_create_network fail %s\n", path); free(nb); free(h); return NULL;
    }
    free(nb);
    uint32_t nin = 0, nout = 0;
    vip_query_network(h->net, VIP_NETWORK_PROP_INPUT_COUNT, &nin);
    vip_query_network(h->net, VIP_NETWORK_PROP_OUTPUT_COUNT, &nout);
    if ((int)nin != (expect_in1 ? 2 : 1) || nout != 1) {
        fprintf(stderr, "unexpected io count %s (%u,%u)\n", path, nin, nout); return NULL;
    }
    h->nin = (int)nin;
    if (make_tensor(h->net, 0, 0, &h->in0)) return NULL;
    if (h->nin == 2 && make_tensor(h->net, 0, 1, &h->in1)) return NULL;
    if (make_tensor(h->net, 1, 0, &h->out)) return NULL;
    if (vip_prepare_network(h->net) != VIP_SUCCESS) { fprintf(stderr, "prepare fail %s\n", path); return NULL; }
    for (uint32_t i = 0; i < nin; i++)
        if (vip_set_input(h->net, i, i == 0 ? h->in0.buf : h->in1.buf) != VIP_SUCCESS) return NULL;
    if (vip_set_output(h->net, 0, h->out.buf) != VIP_SUCCESS) return NULL;
    return h;
}

void *qh_load(const char *dir, int nl, int seq, char *info, int info_len) {
    if (!g_init) {
        if (vip_init() != VIP_SUCCESS) { snprintf(info, info_len, "vip_init failed"); return NULL; }
        g_init = 1;
    }
    Ctx *c = (Ctx *)calloc(1, sizeof(Ctx));
    c->nl = nl; c->seq = seq;
    c->eps = 1e-6f;
    c->attn = (HalfNet *)calloc(nl, sizeof(HalfNet));
    c->mlp = (HalfNet *)calloc(nl, sizeof(HalfNet));
    c->x = (float *)malloc(sizeof(float) * seq * 1024);
    c->x1 = (float *)malloc(sizeof(float) * seq * 1024);
    c->tmp_h = (float *)malloc(sizeof(float) * seq * 1024);
    c->mask_h = (uint16_t *)malloc(sizeof(uint16_t) * seq * seq);
    if (!c->x || !c->x1 || !c->tmp_h || !c->mask_h) { free(c); return NULL; }

    char path[1024];
    for (int i = 0; i < nl; i++) {
        snprintf(path, sizeof(path), "%s/attn_l%d.nb", dir, i);
        HalfNet *ha = load_half(path, 1);
        if (!ha) { snprintf(info, info_len, "load attn_l%d failed", i); return NULL; }
        c->attn[i] = *ha; free(ha);

        snprintf(path, sizeof(path), "%s/mlp_l%d.nb", dir, i);
        HalfNet *hm = load_half(path, 0);
        if (!hm) { snprintf(info, info_len, "load mlp_l%d failed", i); return NULL; }
        c->mlp[i] = *hm; free(hm);
    }
    int max_in0_fp = -999, min_in0_fp = 999;
    for (int i = 0; i < nl; i++) {
        if (c->attn[i].in0.fp > max_in0_fp) max_in0_fp = c->attn[i].in0.fp;
        if (c->attn[i].in0.fp < min_in0_fp) min_in0_fp = c->attn[i].in0.fp;
    }
    snprintf(info, info_len, "ok nl=%d seq=%d attn_in0_fp_range=[%d,%d] out0_fp=%d",
             nl, seq, min_in0_fp, max_in0_fp, c->attn[0].out.fp);
    return c;
}

void qh_set_weights(void *ctx, const float *ln1_w, const float *ln2_w, const float *final_w, float eps) {
    Ctx *c = (Ctx *)ctx;
    c->ln1_w = (float *)ln1_w; c->ln2_w = (float *)ln2_w; c->final_w = (float *)final_w;
    c->eps = eps;
}

static void rmsnorm_rows(float *dst, const float *src, const float *w, int rows, int cols, float eps) {
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < rows; r++) {
        const float *s = src + (size_t)r * cols;
        float *d = dst + (size_t)r * cols;
        double ss = 0.0;
        for (int j = 0; j < cols; j++) ss += (double)s[j] * (double)s[j];
        float inv = (float)(1.0 / sqrt(ss / (double)cols + (double)eps));
        for (int j = 0; j < cols; j++) d[j] = s[j] * inv * w[j];
    }
}

static void quant_f32_to_i16(int16_t *dst, const float *src, uint32_t n, int32_t fp) {
    double sc = (double)(1ULL << fp);
    #pragma omp parallel for num_threads(8) schedule(static)
    for (uint32_t i = 0; i < n; i++) {
        double v = rint((double)src[i] * sc);
        if (v > 32767.0) v = 32767.0;
        if (v < -32768.0) v = -32768.0;
        dst[i] = (int16_t)v;
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* Returns raw (unnormalized) final-norm last-token hidden vector of length 1024 into out_hidden. */
int qh_forward(void *ctx, const float *emb_in, int pad_len, float *out_hidden) {
    Ctx *c = (Ctx *)ctx;
    if (!c->ln1_w) return -10;
    const int S = c->seq, H = 1024;
    const size_t N = (size_t)S * H;
    memcpy(c->x, emb_in, sizeof(float) * N);

    /* build left-padded causal additive mask (-128 / 0) in fp16 bits once per call */
    uint16_t h0 = f2h(0.0f), hneg = f2h(-128.0f);
    for (int r = 0; r < S; r++) {
        uint16_t *mr = c->mask_h + (size_t)r * S;
        for (int k = 0; k < S; k++) {
            int allow = (r >= pad_len && k >= pad_len && k <= r) || (r < pad_len && k >= pad_len);
            mr[k] = allow ? h0 : hneg;
        }
    }

    double npu_ms = 0.0;
    for (int i = 0; i < c->nl; i++) {
        HalfNet *a = &c->attn[i], *m = &c->mlp[i];
        /* attention half */
        rmsnorm_rows(c->tmp_h, c->x, c->ln1_w + (size_t)i * H, S, H, c->eps);
        if (a->in0.fmt == VIP_BUFFER_FORMAT_INT16) {
            quant_f32_to_i16((int16_t *)a->in0.ptr, c->tmp_h, a->in0.count, a->in0.fp);
        } else {
            memcpy(a->in0.ptr, c->tmp_h, a->in0.bytes);
        }
        memcpy(a->in1.ptr, c->mask_h, a->in1.bytes);
        double t0 = now_ms();
        for (uint32_t q = 0; q < 2; q++) vip_flush_buffer(q == 0 ? a->in0.buf : a->in1.buf, VIP_BUFFER_OPER_TYPE_FLUSH);
        if (vip_run_network(a->net) != VIP_SUCCESS) return -1;
        vip_flush_buffer(a->out.buf, VIP_BUFFER_OPER_TYPE_INVALIDATE);
        double t1 = now_ms();

        const float *ao_ptr = (const float *)a->out.ptr;
        int16_t *ao_i16 = (int16_t *)a->out.ptr;
        float ao_scale = a->out.fp >= 0 ? (float)(1.0 / (double)(1ULL << a->out.fp)) : (float)(1ULL << (-a->out.fp));
        #pragma omp parallel for num_threads(8) schedule(static)
        for (size_t k = 0; k < N; k++) {
            float av = (a->out.fmt == VIP_BUFFER_FORMAT_INT16) ? (float)ao_i16[k] * ao_scale : ao_ptr[k];
            c->x1[k] = c->x[k] + av;
        }

        /* mlp half */
        rmsnorm_rows(c->tmp_h, c->x1, c->ln2_w + (size_t)i * H, S, H, c->eps);
        if (m->in0.fmt == VIP_BUFFER_FORMAT_INT16) {
            quant_f32_to_i16((int16_t *)m->in0.ptr, c->tmp_h, m->in0.count, m->in0.fp);
        } else {
            memcpy(m->in0.ptr, c->tmp_h, m->in0.bytes);
        }
        double t2 = now_ms();
        vip_flush_buffer(m->in0.buf, VIP_BUFFER_OPER_TYPE_FLUSH);
        if (vip_run_network(m->net) != VIP_SUCCESS) return -2;
        vip_flush_buffer(m->out.buf, VIP_BUFFER_OPER_TYPE_INVALIDATE);
        double t3 = now_ms();

        int16_t *mo_i16 = (int16_t *)m->out.ptr;
        const float *mo_ptr = (const float *)m->out.ptr;
        float mo_scale = m->out.fp >= 0 ? (float)(1.0 / (double)(1ULL << m->out.fp)) : (float)(1ULL << (-m->out.fp));
        #pragma omp parallel for num_threads(8) schedule(static)
        for (size_t k = 0; k < N; k++) {
            float mv = (m->out.fmt == VIP_BUFFER_FORMAT_INT16) ? (float)mo_i16[k] * mo_scale : mo_ptr[k];
            c->x[k] = c->x1[k] + mv;
        }
        npu_ms += (t1 - t0) + (t3 - t2);
    }

    /* final RMSNorm on last token row (position S-1) */
    float *last = c->x + (size_t)(S - 1) * H;
    double ss = 0.0;
    for (int j = 0; j < H; j++) ss += (double)last[j] * (double)last[j];
    float inv = (float)(1.0 / sqrt(ss / (double)H + (double)c->eps));
    for (int j = 0; j < H; j++) out_hidden[j] = last[j] * inv * c->final_w[j];
    c->last_npu_ms = npu_ms;
    return 0;
}

double qh_last_npu_ms(void *ctx) { return ((Ctx *)ctx)->last_npu_ms; }
