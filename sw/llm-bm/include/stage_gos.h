// GPT-OSS weight staging with a dynamic schedule (plans/M6.md; src/stage_gos.c).
//
// The llama schedule (stage.c) is the same every step. A MoE layer's experts are
// known only after the router, so here hart 0 posts matmul ids into a queue and
// hart 1 (the copy engine) streams their chunks through the TCM slots in queue
// order. Per step hart 0 posts: the step prefix (wq wk wv wo wr; -o 1: wq..wo;
// -o 2: wr), then, after the router, the chosen experts' gate_up and down
// (ascending id), a step marker, and the next step's prefix, so hart 1 runs
// into the next step's attention weights as soon as the experts are queued.
// The router's own chunks are queued before the router runs, so hart 1 never
// waits on the routing decision for more than the router GEMV.
#ifndef LLM_STAGE_GOS_H
#define LLM_STAGE_GOS_H
#include "gptoss.h"
#include "place.h"

// After the router: the experts this step uses (used[e] != 0); ends the step.
// No-op without staging.
void stage_post_experts(const unsigned char *used, int E);

#ifdef LLM_STAGE
int stage_init_gos(const GosModel *m, const Placement *pl, int only);
#ifdef GOS_PREFETCH
extern size_t gos_pf_bytes;     // E1-2 ring bytes for the next stage_init_gos (gptoss_main -F)
#endif
// Copy-engine totals of the step that just finished.
void stage_gos_step_dma(uint64_t *busy, uint64_t *bytes_sp, uint64_t *bytes_hbm);
#endif
#endif
