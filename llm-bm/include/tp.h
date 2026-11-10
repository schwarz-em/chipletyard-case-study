// Tensor parallelism across chips (plans/M5.md T2-T4).
//
// Backends:
//   bare, -DTP_D2D -DCHIP_ID=<k> -DNCHIP=<n>: UCIe remote stores (include/d2d.h)
//   hosted: N processes sharing a file mapping (-T N -R rank -M <file>), the gate-1
//           emulation; same protocol, memcpy instead of remote stores
// Every chip runs the same sequence of collectives; each kind keeps its own
// sequence number and alternates between two buffer sets.
#ifndef TP_H
#define TP_H
#include <stddef.h>
#include <stdint.h>

enum { TC_AR_ATT, TC_AR_FFN, TC_TOP1, TC_GATHER, TC_N };
typedef struct { uint64_t push, wait, red, n; } CollStat;   // cycles, summed over calls
extern CollStat tp_coll[TC_N];
extern const char *const tp_coll_names[TC_N];
extern int tp_n, tp_rank;

// Bare multi-chip builds: program this chip's D2D router (chip id register and
// routes) first thing in main. A peer's remote write that arrives before our chip id
// is set is not translated (testchipip OffchipRouter trimTag) and fails, wedging the
// sender, so the window between end-of-load and router init must be as short as
// possible (plans/M5.md results log, gate 7). No-op elsewhere.
void tp_early_init(void);
// slot_floats: the largest all-reduce payload (B * dim); max_b: batch (top-1 payload).
// shm_path: hosted backend only. Runs the startup handshake. 0 on success.
int tp_init(int n, int rank, size_t slot_floats, int max_b, const char *shm_path);
void tp_barrier(void);
// x[i] += p_0[i] + ... + p_{n-1}[i] for i < count, p_r = rank r's `part`, summed in
// rank order on every chip (so every chip's x stays bit-identical).
void tp_allreduce_add(int which, float *x, const float *part, size_t count);
// Global argmax per sequence of the row-sharded logits (ld floats per sequence, vl
// local rows starting at global row voff): first maximum, as k_argmax. All ranks.
void tp_argmax(const float *logits, int ld, int vl, int voff, int B, int *next);
// Rank 0 receives every rank's rows into full[b * V + voff ..]; returns full on rank 0.
float *tp_gather(const float *logits, int ld, int vl, int voff, int V, int B);
// Rank 0's gather buffer must hold B * V floats; bare builds use a fixed address.
uintptr_t tp_gather_addr(void);
void tp_reset_stats(void);
#ifdef TP_RING
// Ring versions (plans/M6.md D6; -DTP_RING): neighbour-only remote writes.
// scratch: count floats of local memory.
void tp_ring_allreduce_add(int which, float *x, const float *part, size_t count, float *scratch);
void tp_ring_barrier(void);
void tp_ring_argmax(const float *logits, int ld, int vl, int voff, int B, int *next);
#endif

#endif
