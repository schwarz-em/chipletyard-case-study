// Two-hart fork-join (plans/M3.md K4). See include/par.h.
#include <stdint.h>
#include "par.h"
#include "platform.h"

#if defined(LLM_BARE) && defined(LLM_PAR)
int par_hart(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return (int)h; }

typedef struct {
    int kind;                       // 1 matmul, 2 attention
    float *out; int ldo; QBuf x; QView w; int n, r0, r1, B, gs;
    const float *q, *kc, *vc; float *att; int ldq, ss, pos, nh, kvm, hs, kvd;
} Job;

static Job job;
static volatile uint64_t job_seq, done_seq;
#define FENCE() __asm__ volatile("fence" ::: "memory")

static void run(const Job *j) {
    if (j->kind == 1) k_matmul_q8(j->out, j->ldo, j->x, j->w, j->n, j->r0, j->r1, j->B, j->gs);
    else k_attention(j->out, j->ldo, j->q, j->ldq, j->kc, j->vc, j->ss, j->att, j->pos,
                     j->nh, j->kvm, j->hs, j->kvd, j->r0, j->r1, j->B);
}

// libgloss calls __main on every hart but 0. Hart 1 runs forked jobs; others park.
void __main(void) {
    if (par_hart() != 1) for (;;) __asm__ volatile("wfi");
#ifdef KVME
    __asm__ volatile("csrs mstatus, %0" : : "r"(0x60000000UL));   // matrix state, per hart
#endif
    uint64_t seen = 0;
    for (;;) {
        while (job_seq == seen) ;
        FENCE();
        run(&job);
        FENCE();
        done_seq = ++seen;
    }
}

static void fork_join(const Job *mine, const Job *theirs) {
    job = *theirs;
    FENCE();
    uint64_t want = job_seq + 1;
    job_seq = want;
    run(mine);
    while (done_seq != want) ;
    FENCE();
}

void par_matmul(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    int rows = r1 - r0, mid = r0 + ((rows / 2 + 31) & ~31);   // split on 32-row blocks
    if (rows < 64 || mid >= r1) { k_matmul_q8(out, ldo, x, w, n, r0, r1, B, gs); return; }
    Job a = { .kind = 1, .out = out, .ldo = ldo, .x = x, .w = w, .n = n, .r0 = r0, .r1 = mid, .B = B, .gs = gs };
    Job b = a; b.r0 = mid; b.r1 = r1;
    fork_join(&a, &b);
}

void par_attention(float *xb, int ldx, const float *q, int ldq,
                   const float *kcache, const float *vcache, int seq_stride,
                   float *att, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                   int h0, int h1, int B) {
    int mid = h0 + (h1 - h0) / 2;
    if (h1 - h0 < 2) { k_attention(xb, ldx, q, ldq, kcache, vcache, seq_stride, att, pos, n_heads, kv_mul, head_size, kv_dim, h0, h1, B); return; }
    Job a = { .kind = 2, .out = xb, .ldo = ldx, .q = q, .ldq = ldq, .kc = kcache, .vc = vcache, .ss = seq_stride,
              .att = att, .pos = pos, .nh = n_heads, .kvm = kv_mul, .hs = head_size, .kvd = kv_dim, .r0 = h0, .r1 = mid, .B = B };
    Job b = a; b.r0 = mid; b.r1 = h1;
    fork_join(&a, &b);
}
#else
int par_hart(void) { return 0; }
void par_matmul(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    k_matmul_q8(out, ldo, x, w, n, r0, r1, B, gs);
}
void par_attention(float *xb, int ldx, const float *q, int ldq,
                   const float *kcache, const float *vcache, int seq_stride,
                   float *att, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                   int h0, int h1, int B) {
    k_attention(xb, ldx, q, ldq, kcache, vcache, seq_stride, att, pos, n_heads, kv_mul, head_size, kv_dim, h0, h1, B);
}
#endif
