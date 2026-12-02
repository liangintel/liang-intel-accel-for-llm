// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DSA <-> GPU memory copy benchmark (H2D / D2H) using GDRCopy BAR mappings.
// GPU memory is pinned and mapped into the process with gdr_map(); DSA memmove descriptors then
// copy between host DDR and the mapped BAR virtual address (IOMMU SVA translates it to the BAR).
// Also has a CUDA copy-engine baseline (cuMemcpyHtoDAsync / DtoHAsync on pinned host memory).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/idxd.h>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#include "gdrapi.h"

#define MAX_DEV 16
#define REG (32ul << 20)       // per (DSA, GPU) device slice and per-DSA host buffer
#define LAT_SAMPLES 65536
#define MAX_QD 256

static size_t g_gpu_alloc = REG;  // one REG slice per DSA on every GPU

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;
static CUresult (*cuInit)(unsigned);
static CUresult (*cuDeviceGet)(CUdevice *, int);
static CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*cuCtxSetCurrent)(CUcontext);
static CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
static CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
static CUresult (*cuMemHostRegister)(void *, size_t, unsigned);
static CUresult (*cuStreamCreate)(CUstream *, unsigned);
static CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
static CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
static CUresult (*cuStreamSynchronize)(CUstream);
static CUresult (*cuPointerSetAttribute)(const void *, int, CUdeviceptr);
static CUresult (*cuDeviceGetPCIBusId)(char *, int, CUdevice);

#define CK(x)                                                                                      \
    do {                                                                                           \
        CUresult _r = (x);                                                                         \
        if (_r) {                                                                                  \
            fprintf(stderr, "FATAL %s = %d (line %d)\n", #x, _r, __LINE__);                        \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)

static void load_cuda(void) {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "FATAL dlopen libcuda\n"); exit(2); }
#define L(sym, name) *(void **)&sym = dlsym(h, name); if (!sym) { fprintf(stderr, "FATAL dlsym %s\n", name); exit(2); }
    L(cuInit, "cuInit"); L(cuDeviceGet, "cuDeviceGet"); L(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    L(cuCtxSetCurrent, "cuCtxSetCurrent"); L(cuMemAlloc, "cuMemAlloc_v2"); L(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    L(cuMemcpyDtoH, "cuMemcpyDtoH_v2"); L(cuMemHostRegister, "cuMemHostRegister_v2");
    L(cuStreamCreate, "cuStreamCreate"); L(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
    L(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2"); L(cuStreamSynchronize, "cuStreamSynchronize");
    L(cuPointerSetAttribute, "cuPointerSetAttribute"); L(cuDeviceGetPCIBusId, "cuDeviceGetPCIBusId");
#undef L
    CK(cuInit(0));
}

static inline uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}

static int read_int(const char *path) {
    FILE *f = fopen(path, "r");
    int v = -1;
    if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); }
    return v;
}

// ---------------- GPU side ----------------
typedef struct {
    int id, node;
    CUcontext ctx;
    CUdeviceptr dptr;
    uint8_t *bar;  // CPU VA of the BAR mapping of dptr
    char busid[32];
} gpu_t;
static gpu_t G[MAX_DEV];
static gdr_t g_gdr;

static void gpu_init(gpu_t *g, int need_bar) {
    CUdevice d;
    CK(cuDeviceGet(&d, g->id));
    CK(cuDevicePrimaryCtxRetain(&g->ctx, d));
    CK(cuCtxSetCurrent(g->ctx));
    CK(cuDeviceGetPCIBusId(g->busid, sizeof(g->busid), d));
    for (char *p = g->busid; *p; p++) *p = (*p >= 'A' && *p <= 'F') ? *p - 'A' + 'a' : *p;
    char path[128];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", g->busid);
    if (access(path, R_OK)) snprintf(path, sizeof(path), "/sys/bus/pci/devices/0000%s/numa_node", g->busid + 8);
    g->node = read_int(path);
    if (g->node < 0) g->node = 0;
    CK(cuMemAlloc(&g->dptr, g_gpu_alloc));
    if (!need_bar) return;
    int one = 1;
    cuPointerSetAttribute(&one, 6 /* CU_POINTER_ATTRIBUTE_SYNC_MEMOPS */, g->dptr);
    gdr_mh_t mh;
    void *bar;
    gdr_info_v2_t info;
    if (gdr_pin_buffer(g_gdr, g->dptr, g_gpu_alloc, 0, 0, &mh)) { fprintf(stderr, "FATAL gdr_pin gpu%d\n", g->id); exit(2); }
    if (gdr_map(g_gdr, mh, &bar, g_gpu_alloc)) { fprintf(stderr, "FATAL gdr_map gpu%d\n", g->id); exit(2); }
    if (gdr_get_info_v2(g_gdr, mh, &info)) { fprintf(stderr, "FATAL gdr_info gpu%d\n", g->id); exit(2); }
    g->bar = (uint8_t *)bar + (g->dptr - info.va);
}

// ---------------- DSA side ----------------
typedef struct {
    int id, node, cpu;
    void *portal;
    uint8_t *host;  // REG bytes on the DSA's NUMA node
    int ntgt;
    int tgt[MAX_DEV];  // indices into G[]
    int slot;          // which REG slice of each GPU this DSA uses
} dsa_t;
static dsa_t D[MAX_DEV];
static int nd, ng;
static int g_wq;  // WQ index used on every DSA: /dev/dsa/wq<dsa>.<g_wq>

static void dsa_open(dsa_t *d) {
    char path[64];
    snprintf(path, sizeof(path), "/sys/bus/dsa/devices/dsa%d/numa_node", d->id);
    d->node = read_int(path);
    if (d->node < 0) d->node = 0;
    snprintf(path, sizeof(path), "/dev/dsa/wq%d.%d", d->id, g_wq);
    int fd = open(path, O_RDWR);
    if (fd < 0) { fprintf(stderr, "FATAL open %s: %s\n", path, strerror(errno)); exit(2); }
    d->portal = mmap(NULL, 0x1000, PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    close(fd);
    if (d->portal == MAP_FAILED) { fprintf(stderr, "FATAL mmap portal\n"); exit(2); }
    d->host = numa_alloc_onnode(REG, d->node);
    madvise(d->host, REG, MADV_HUGEPAGE);
    memset(d->host, 0x5a, REG);
    mlock(d->host, REG);
}

static inline void movdir64b(const void *desc, volatile void *portal) {
    asm volatile(".byte 0x66, 0x0f, 0x38, 0xf8, 0x02\t\n" : : "a"(portal), "d"(desc) : "memory");
}

static inline void dsa_fill(struct dsa_hw_desc *desc, struct dsa_completion_record *comp, void *dst,
                            const void *src, size_t n) {
    memset(desc, 0, sizeof(*desc));
    desc->opcode = DSA_OPCODE_MEMMOVE;
    desc->flags = IDXD_OP_FLAG_CRAV | IDXD_OP_FLAG_RCR | IDXD_OP_FLAG_CC | IDXD_OP_FLAG_BOF;
    desc->completion_addr = (uint64_t)comp;
    desc->src_addr = (uint64_t)src;
    desc->dst_addr = (uint64_t)dst;
    desc->xfer_size = (uint32_t)n;
    comp->status = 0;
}

static int dsa_sync_copy(dsa_t *d, void *dst, const void *src, size_t n) {
    static __thread struct dsa_completion_record comp __attribute__((aligned(32)));
    struct dsa_hw_desc desc __attribute__((aligned(64)));
    dsa_fill(&desc, &comp, dst, src, n);
    _mm_sfence();
    movdir64b(&desc, d->portal);
    uint64_t t0 = now_ns();
    while (((volatile struct dsa_completion_record *)&comp)->status == 0) {
        _mm_pause();
        if (now_ns() - t0 > 5000000000ull) { fprintf(stderr, "FATAL dsa timeout\n"); exit(3); }
    }
    if (comp.status != DSA_COMP_SUCCESS) {
        fprintf(stderr, "dsa%d copy failed status 0x%x fault 0x%lx\n", d->id, comp.status, (unsigned long)comp.fault_addr);
        return -1;
    }
    return 0;
}

// ---------------- benchmark ----------------
static atomic_int g_phase;
static int g_h2d = 1;
static size_t g_bs;
static int g_qd = 64;

typedef struct {
    dsa_t *d;
    uint64_t bytes, ops, lat_sum;
    uint64_t gbytes[MAX_DEV];
    uint32_t *lat;
    size_t nlat;
    pthread_t th;
} worker_t;

static void pin_cpu(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

static void *dsa_worker(void *arg) {
    worker_t *w = arg;
    dsa_t *d = w->d;
    pin_cpu(d->cpu);
    int qd = g_qd;
    struct dsa_hw_desc *desc = aligned_alloc(64, sizeof(*desc) * qd);
    struct dsa_completion_record *comp = aligned_alloc(32, sizeof(*comp) * qd);
    uint64_t *t0 = calloc(qd, 8);
    int *tg = calloc(qd, sizeof(int));
    size_t nblk = REG / g_bs, seq = 0;
    unsigned portal_off = 0;
    for (int i = 0; i < qd; i++) {
        int gi = d->tgt[seq % d->ntgt];
        size_t off = ((seq / d->ntgt) % nblk) * g_bs;
        uint8_t *gp = G[gi].bar + (size_t)d->slot * REG + off;
        uint8_t *hp = d->host + off;
        seq++;
        tg[i] = gi;
        if (g_h2d) dsa_fill(&desc[i], &comp[i], gp, hp, g_bs);
        else dsa_fill(&desc[i], &comp[i], hp, gp, g_bs);
        _mm_sfence();
        t0[i] = now_ns();
        movdir64b(&desc[i], (uint8_t *)d->portal + portal_off);
        portal_off = (portal_off + 64) & 0xfff;
    }
    for (;;) {
        int ph = atomic_load_explicit(&g_phase, memory_order_relaxed);
        if (ph == 2) break;
        for (int i = 0; i < qd; i++) {
            uint8_t st = ((volatile struct dsa_completion_record *)&comp[i])->status;
            if (!st) continue;
            uint64_t t1 = now_ns();
            if (st != DSA_COMP_SUCCESS) {
                fprintf(stderr, "FATAL dsa%d status 0x%x fault 0x%lx\n", d->id, st, (unsigned long)comp[i].fault_addr);
                exit(3);
            }
            if (ph == 1) {
                w->bytes += g_bs;
                w->gbytes[tg[i]] += g_bs;
                w->ops++;
                uint32_t l = (uint32_t)(t1 - t0[i]);
                w->lat_sum += l;
                if (w->nlat < LAT_SAMPLES) w->lat[w->nlat++] = l;
                else { size_t r = (t1 * 2654435761u) % w->ops; if (r < LAT_SAMPLES) w->lat[r] = l; }
            }
            int gi = d->tgt[seq % d->ntgt];
            size_t off = ((seq / d->ntgt) % nblk) * g_bs;
            uint8_t *gp = G[gi].bar + (size_t)d->slot * REG + off;
            uint8_t *hp = d->host + off;
            seq++;
            tg[i] = gi;
            if (g_h2d) dsa_fill(&desc[i], &comp[i], gp, hp, g_bs);
            else dsa_fill(&desc[i], &comp[i], hp, gp, g_bs);
            _mm_sfence();
            t0[i] = now_ns();
            movdir64b(&desc[i], (uint8_t *)d->portal + portal_off);
            portal_off = (portal_off + 64) & 0xfff;
        }
    }
    // drain in-flight descriptors before buffers are reused
    for (int i = 0; i < qd; i++) {
        uint64_t ts = now_ns();
        while (((volatile struct dsa_completion_record *)&comp[i])->status == 0) {
            _mm_pause();
            if (now_ns() - ts > 5000000000ull) { fprintf(stderr, "FATAL drain timeout\n"); exit(3); }
        }
    }
    free(desc); free(comp); free(t0); free(tg);
    return NULL;
}

// Copy-engine baseline: one thread per GPU, NS streams, each stream gets batches of async copies.
typedef struct {
    gpu_t *g;
    uint8_t *host;
    uint64_t bytes, ops;
    uint64_t gbytes[MAX_DEV];
    pthread_t th;
} ce_worker_t;

static void *ce_worker(void *arg) {
    ce_worker_t *w = arg;
    gpu_t *g = w->g;
    CK(cuCtxSetCurrent(g->ctx));
    enum { NS = 4 };
    CUstream s[NS];
    for (int i = 0; i < NS; i++) CK(cuStreamCreate(&s[i], 1));
    size_t nblk = REG / g_bs;
    size_t per = 4ul << 20;  // bytes per stream batch
    size_t cnt = per / g_bs ? per / g_bs : 1;
    if (cnt > 256) cnt = 256;
    size_t seq = 0;
    int cur = 0;
    int batch_ph[NS] = {0};
    for (int i = 0; i < NS; i++) {
        batch_ph[i] = atomic_load(&g_phase);
        for (size_t k = 0; k < cnt; k++, seq++) {
            size_t off = (seq % nblk) * g_bs;
            if (g_h2d) CK(cuMemcpyHtoDAsync(g->dptr + off, w->host + off, g_bs, s[i]));
            else CK(cuMemcpyDtoHAsync(w->host + off, g->dptr + off, g_bs, s[i]));
        }
    }
    for (;;) {
        CK(cuStreamSynchronize(s[cur]));
        int ph = atomic_load(&g_phase);
        if (ph == 1 && batch_ph[cur] == 1) { w->bytes += cnt * g_bs; w->ops += cnt; }
        if (ph == 2) break;
        batch_ph[cur] = ph;
        for (size_t k = 0; k < cnt; k++, seq++) {
            size_t off = (seq % nblk) * g_bs;
            if (g_h2d) CK(cuMemcpyHtoDAsync(g->dptr + off, w->host + off, g_bs, s[cur]));
            else CK(cuMemcpyDtoHAsync(w->host + off, g->dptr + off, g_bs, s[cur]));
        }
        cur = (cur + 1) % NS;
    }
    for (int i = 0; i < NS; i++) CK(cuStreamSynchronize(s[i]));
    return NULL;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

static void parse_list(const char *s, int *out, int *n) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", s);
    *n = 0;
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) out[(*n)++] = atoi(t);
}

// Each DSA serves the GPUs on its own socket; GPUs with no same-socket DSA are served by every DSA.
static int assign(void) {
    int covered[MAX_DEV] = {0}, cross = 0;
    for (int i = 0; i < nd; i++) {
        D[i].ntgt = 0;
        for (int j = 0; j < ng; j++)
            if (G[j].node == D[i].node) { D[i].tgt[D[i].ntgt++] = j; covered[j] = 1; }
    }
    for (int i = 0; i < nd; i++)
        if (D[i].ntgt == 0)
            for (int j = 0; j < ng; j++) { D[i].tgt[D[i].ntgt++] = j; covered[j] = 1; cross++; }
    for (int j = 0; j < ng; j++)
        if (!covered[j])
            for (int i = 0; i < nd; i++) { D[i].tgt[D[i].ntgt++] = j; cross++; }
    return cross;
}

// k-th CPU of a NUMA node, skipping the first few cores (often busy with interrupts/housekeeping).
static int node_cpu(int node, int k) {
    struct bitmask *m = numa_allocate_cpumask();
    int skip = 4, cpu = -1, seen = 0, n = 0;
    numa_node_to_cpus(node, m);
    for (unsigned c = 0; c < m->size; c++)
        if (numa_bitmask_isbitset(m, c)) n++;
    if (n <= skip + k) skip = 0;
    for (unsigned c = 0; c < m->size && cpu < 0; c++)
        if (numa_bitmask_isbitset(m, c) && seen++ == skip + k) cpu = (int)c;
    numa_free_cpumask(m);
    return cpu < 0 ? 0 : cpu;
}

static void usage(void) {
    fprintf(stderr,
            "usage: dsa_gpu_bench [options]\n"
            "  --mode dsa|dsalat|ce|celat  DSA throughput, DSA QD=1 latency, CUDA copy-engine throughput / latency\n"
            "  --dir h2d|d2h|both          direction (default h2d)\n"
            "  --dsas 0,8,...              DSA device ids (dsa<N>), one submitting thread each\n"
            "  --gpus 0,4,...              CUDA device ids\n"
            "  --sizes 1,4,64,1024         block sizes in KiB (default 1..1024, powers of 2)\n"
            "  --qd N                      descriptors in flight per DSA (default 64, max 256)\n"
            "  --dur S --warm S            measurement / warm-up seconds per point (default 1.2 / 0.3)\n"
            "  --wq N                      WQ index on every DSA, i.e. /dev/dsa/wq<dsa>.<N> (default 0)\n"
            "  --csv FILE --tag TAG        append one CSV row per point (header written if FILE is new)\n");
    exit(1);
}

int main(int argc, char **argv) {
    const char *mode = "dsa", *dir = "h2d", *dsas = "0", *gpus = "0", *csvp = "out.csv", *tag = "";
    char sizes_s[256] = "1,2,4,8,16,32,64,128,256,512,1024";
    double dur = 1.2, warm = 0.3;
    for (int i = 1; i < argc; i += 2) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help") || i + 1 >= argc) usage();
        if (!strcmp(argv[i], "--mode")) mode = argv[i + 1];
        else if (!strcmp(argv[i], "--dir")) dir = argv[i + 1];
        else if (!strcmp(argv[i], "--dsas")) dsas = argv[i + 1];
        else if (!strcmp(argv[i], "--gpus")) gpus = argv[i + 1];
        else if (!strcmp(argv[i], "--sizes")) snprintf(sizes_s, sizeof(sizes_s), "%s", argv[i + 1]);
        else if (!strcmp(argv[i], "--qd")) g_qd = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--dur")) dur = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--warm")) warm = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--csv")) csvp = argv[i + 1];
        else if (!strcmp(argv[i], "--tag")) tag = argv[i + 1];
        else if (!strcmp(argv[i], "--wq")) g_wq = atoi(argv[i + 1]);
        else usage();
    }
    if (g_qd > MAX_QD) g_qd = MAX_QD;
    int is_ce = !strncmp(mode, "ce", 2), is_lat = strstr(mode, "lat") != NULL;
    int dirs_h2d[2], ndirs = 0;
    if (!strcmp(dir, "both")) { dirs_h2d[0] = 1; dirs_h2d[1] = 0; ndirs = 2; }
    else { dirs_h2d[0] = !strcmp(dir, "h2d"); ndirs = 1; }
    int dl[MAX_DEV], gl[MAX_DEV];
    parse_list(dsas, dl, &nd);
    parse_list(gpus, gl, &ng);
    if (is_ce) nd = 0;
    if (nd > MAX_DEV || ng > MAX_DEV) { fprintf(stderr, "FATAL at most %d DSAs / GPUs\n", MAX_DEV); exit(1); }
    g_gpu_alloc = (size_t)(nd ? nd : 1) * REG;

    load_cuda();
    if (!is_ce) {
        g_gdr = gdr_open();
        if (!g_gdr) { fprintf(stderr, "FATAL gdr_open\n"); exit(2); }
    }
    for (int j = 0; j < ng; j++) { G[j].id = gl[j]; gpu_init(&G[j], !is_ce); }
    int cpu_next[MAX_DEV] = {0};
    for (int i = 0; i < nd; i++) {
        D[i].id = dl[i];
        dsa_open(&D[i]);
        D[i].slot = i;
        D[i].cpu = node_cpu(D[i].node, cpu_next[D[i].node % MAX_DEV]++);
    }
    int cross = is_ce ? 0 : assign();
    if (nd) pin_cpu(D[0].cpu);

    // correctness check on every (DSA, GPU) pair, both directions
    if (!is_ce) {
        uint8_t *chk = malloc(1 << 20), *pat = malloc(1 << 20);
        for (int i = 0; i < nd; i++)
            for (int k = 0; k < D[i].ntgt; k++) {
                gpu_t *g = &G[D[i].tgt[k]];
                CK(cuCtxSetCurrent(g->ctx));
                uint8_t *gp = g->bar + (size_t)D[i].slot * REG;
                CUdeviceptr dp = g->dptr + (size_t)D[i].slot * REG;
                for (int b = 0; b < (1 << 20); b++) D[i].host[b] = (uint8_t)(b * 7 + i * 13 + k);
                if (dsa_sync_copy(&D[i], gp, D[i].host, 1 << 20)) exit(3);
                CK(cuMemcpyDtoH(chk, dp, 1 << 20));
                int bad_h2d = memcmp(chk, D[i].host, 1 << 20) != 0;
                for (int b = 0; b < (1 << 20); b++) pat[b] = (uint8_t)(b * 3 + 101 + k);
                CK(cuMemcpyHtoD(dp, pat, 1 << 20));
                if (dsa_sync_copy(&D[i], D[i].host, gp, 1 << 20)) exit(3);
                int bad_d2h = memcmp(pat, D[i].host, 1 << 20) != 0;
                fprintf(stderr, "verify dsa%d(n%d) <-> gpu%d(n%d): h2d %s d2h %s\n", D[i].id, D[i].node, g->id,
                        g->node, bad_h2d ? "FAIL" : "ok", bad_d2h ? "FAIL" : "ok");
                if (bad_h2d || bad_d2h) exit(4);
            }
        free(chk);
        free(pat);
    }

    FILE *csv = fopen(csvp, "a");
    if (!csv) { fprintf(stderr, "FATAL open %s: %s\n", csvp, strerror(errno)); exit(1); }
    if (ftell(csv) == 0)
        fprintf(csv, "tag,mode,dir,ndsa,ngpu,dsas,gpus,block,qd,gbps,avg_ns,p50_ns,p99_ns,ops,cross_pairs,per_gpu\n");
    int sizes[32], ns = 0;
    for (char *t = strtok(sizes_s, ","); t; t = strtok(NULL, ",")) sizes[ns++] = atoi(t);

    for (int di = 0; di < ndirs; di++) {
        g_h2d = dirs_h2d[di];
        for (int si = 0; si < ns; si++) {
            g_bs = (size_t)sizes[si] * 1024;
            uint64_t bytes = 0, ops = 0, lsum = 0, gbytes[MAX_DEV] = {0};
            uint32_t *all = NULL;
            size_t nl = 0;
            double secs;
            if (is_lat && !is_ce) {
                // unloaded latency: one descriptor at a time, DSA D[0] <-> first target GPU
                dsa_t *d = &D[0];
                gpu_t *g = &G[d->tgt[0]];
                size_t nblk = REG / g_bs, cap = 200000;
                all = malloc(cap * 4);
                uint64_t tend = now_ns() + (uint64_t)((warm + dur) * 1e9), tw = now_ns() + (uint64_t)(warm * 1e9);
                for (size_t s = 0; now_ns() < tend && nl < cap; s++) {
                    uint8_t *gp = g->bar + (size_t)d->slot * REG + (s % nblk) * g_bs, *hp = d->host + (s % nblk) * g_bs;
                    uint64_t a = now_ns();
                    if (g_h2d ? dsa_sync_copy(d, gp, hp, g_bs) : dsa_sync_copy(d, hp, gp, g_bs)) exit(3);
                    uint64_t b = now_ns();
                    if (a >= tw) { all[nl++] = (uint32_t)(b - a); lsum += b - a; bytes += g_bs; ops++; }
                }
                secs = lsum / 1e9;
            } else if (is_lat && is_ce) {
                gpu_t *g = &G[0];
                CK(cuCtxSetCurrent(g->ctx));
                static uint8_t *host;
                if (!host) {
                    host = numa_alloc_onnode(REG, g->node);
                    memset(host, 1, REG);
                    CK(cuMemHostRegister(host, REG, 0));
                }
                size_t nblk = REG / g_bs, cap = 200000;
                all = malloc(cap * 4);
                uint64_t tend = now_ns() + (uint64_t)((warm + dur) * 1e9), tw = now_ns() + (uint64_t)(warm * 1e9);
                for (size_t s = 0; now_ns() < tend && nl < cap; s++) {
                    size_t off = (s % nblk) * g_bs;
                    uint64_t a = now_ns();
                    if (g_h2d) CK(cuMemcpyHtoD(g->dptr + off, host + off, g_bs));
                    else CK(cuMemcpyDtoH(host + off, g->dptr + off, g_bs));
                    uint64_t b = now_ns();
                    if (a >= tw) { all[nl++] = (uint32_t)(b - a); lsum += b - a; bytes += g_bs; ops++; }
                }
                secs = lsum / 1e9;
            } else if (is_ce) {
                static uint8_t *hosts[MAX_DEV];
                ce_worker_t cw[MAX_DEV];
                memset(cw, 0, sizeof(cw));
                atomic_store(&g_phase, 0);
                for (int j = 0; j < ng; j++) {
                    if (!hosts[j]) {
                        hosts[j] = numa_alloc_onnode(REG, G[j].node);
                        memset(hosts[j], 1, REG);
                        CK(cuCtxSetCurrent(G[j].ctx));
                        CK(cuMemHostRegister(hosts[j], REG, 0));
                    }
                    cw[j].g = &G[j];
                    cw[j].host = hosts[j];
                    pthread_create(&cw[j].th, NULL, ce_worker, &cw[j]);
                }
                usleep((useconds_t)(warm * 1e6));
                uint64_t t0 = now_ns();
                atomic_store(&g_phase, 1);
                usleep((useconds_t)(dur * 1e6));
                atomic_store(&g_phase, 2);
                uint64_t t1 = now_ns();
                for (int j = 0; j < ng; j++) {
                    pthread_join(cw[j].th, NULL);
                    bytes += cw[j].bytes;
                    ops += cw[j].ops;
                    gbytes[j] = cw[j].bytes;
                }
                secs = (t1 - t0) / 1e9;
            } else {
                worker_t ws[MAX_DEV];
                memset(ws, 0, sizeof(ws));
                atomic_store(&g_phase, 0);
                for (int i = 0; i < nd; i++) {
                    ws[i].d = &D[i];
                    ws[i].lat = malloc(LAT_SAMPLES * 4);
                    pthread_create(&ws[i].th, NULL, dsa_worker, &ws[i]);
                }
                usleep((useconds_t)(warm * 1e6));
                uint64_t t0 = now_ns();
                atomic_store(&g_phase, 1);
                usleep((useconds_t)(dur * 1e6));
                atomic_store(&g_phase, 2);
                uint64_t t1 = now_ns();
                for (int i = 0; i < nd; i++) pthread_join(ws[i].th, NULL);
                all = malloc((size_t)LAT_SAMPLES * nd * 4);
                for (int i = 0; i < nd; i++) {
                    bytes += ws[i].bytes;
                    ops += ws[i].ops;
                    lsum += ws[i].lat_sum;
                    for (int j = 0; j < ng; j++) gbytes[j] += ws[i].gbytes[j];
                    memcpy(all + nl, ws[i].lat, ws[i].nlat * 4);
                    nl += ws[i].nlat;
                    free(ws[i].lat);
                }
                secs = (t1 - t0) / 1e9;
            }
            if (nl) qsort(all, nl, 4, cmp_u32);
            char per[512] = "";
            size_t pl = 0;
            for (int j = 0; j < ng; j++)
                pl += snprintf(per + pl, sizeof(per) - pl, "%sg%d:%.2f", j ? "|" : "", G[j].id,
                               is_lat ? 0.0 : gbytes[j] / secs / 1e9);
            char dl_s[64] = "", gl_s[64] = "";
            for (int i = 0; i < nd; i++) snprintf(dl_s + strlen(dl_s), 64 - strlen(dl_s), "%s%d", i ? " " : "", D[i].id);
            for (int j = 0; j < ng; j++) snprintf(gl_s + strlen(gl_s), 64 - strlen(gl_s), "%s%d", j ? " " : "", G[j].id);
            // tag,mode,dir,ndsa,ngpu,dsas,gpus,block,qd,gbps,avg_ns,p50_ns,p99_ns,ops,cross_pairs,per_gpu
            fprintf(csv, "%s,%s,%s,%d,%d,%s,%s,%zu,%d,%.4f,%.1f,%u,%u,%lu,%d,%s\n", tag, mode, g_h2d ? "h2d" : "d2h",
                    nd, ng, dl_s, gl_s, g_bs, is_lat ? 1 : g_qd, bytes / secs / 1e9, ops ? (double)lsum / ops : 0,
                    nl ? all[nl / 2] : 0, nl ? all[(size_t)(nl * 0.99)] : 0, (unsigned long)ops, cross, per);
            fflush(csv);
            fprintf(stderr, "%s %s nd=%d ng=%d bs=%zuK: %.2f GB/s avg %.1f us p99 %.1f us\n", mode,
                    g_h2d ? "h2d" : "d2h", nd, ng, g_bs >> 10, bytes / secs / 1e9, ops ? lsum / (double)ops / 1e3 : 0,
                    nl ? all[(size_t)(nl * 0.99)] / 1e3 : 0);
            free(all);
        }
    }
    fclose(csv);
    return 0;
}
