// Matmul dispatch and weight staging (plans/M4.md S3).
//
// stage_matmul runs matmul `id` (MAT_ID order, llm.h) for B sequences:
//   v1 blob:                     par_matmul on the QView (M3 path)
//   v2 blob, no LLM_STAGE:       k_matmul_q8_packed straight from the blob
//   v2 blob, LLM_STAGE:          chunk by chunk from the TCM slots
//
// LLM_STAGE (make STAGE=...): 1 memcpy (hart 1 copies with memcpy; Spike -p2),
// 2 mempress (hart 1 drives the mempress RoCC; RTL / FireSim study config),
// 3 sync (single hart: hart 0 copies with memcpy, then computes; debug only).
//
// The step schedule is every chunk of every matmul in forward() order, the same
// each step. Hart 1 walks it forever: chunk i goes to TCM slot i % STAGE_DEPTH
// once chunk i - STAGE_DEPTH has been consumed; hart 0 consumes chunk i once it
// is produced. Resident chunks come from the scratchpad, spilled ones from the
// blob (through the L2-bypass alias with mempress).
#ifndef LLM_STAGE_H
#define LLM_STAGE_H
#include <stdint.h>
#include "llm.h"
#include "place.h"

#ifndef STAGE_DEPTH
#define STAGE_DEPTH 2
#endif
#ifndef TCM_BASE
#define TCM_BASE 0x70000000UL
#endif
#ifndef TCM_BYTES
#define TCM_BYTES (128u * 1024u)
#endif
#ifndef SPAD_BASE
#include "iris_map.h"
#define SPAD_BASE IRIS_SPAD_BASE    // 0x5_8000_0000 (D1); 0x4000_0000 with MAP=n8
#endif
#ifndef SPAD_BYTES
#define SPAD_BYTES (8u << 20)       // IrisStudyRTLConfig; F2 builds: 4, 8 or 16 MiB
#endif
#ifndef HBM_ALIAS
#if defined(LLM_STAGE) && LLM_STAGE == 2
#define HBM_ALIAS 0x200000000UL     // L2-bypass alias of DRAM/HBM (plans/M1.md D5)
#else
#define HBM_ALIAS 0UL
#endif
#endif

void stage_matmul(const Model *m, int id, float *out, int ldo, QBuf x, int B);
// Chunk c of a weight (geometry g) from records at src (stage_direct.c).
void chunk_matmul(const MatPlace *g, int c, const void *src, float *out, int ldo, QBuf x, int B, int gs);
// Whole weight (records at pk, geometry g) chunk by chunk, straight from memory.
void stage_matmul_direct(const MatPlace *g, const uint8_t *pk, float *out, int ldo, QBuf x, int B, int gs);

// Chunking of every matmul (pl->mats must hold m->n_mats entries).
void stage_chunking(const Model *m, Placement *pl);

#ifdef LLM_STAGE
// After placement: build the schedule, copy resident chunks into the
// scratchpad (untimed) and start the copy engine. Returns 0 on success.
int stage_init(const Model *m, const Placement *pl);
// Hart 0 cycles spent waiting for staged chunks, per phase.
extern uint64_t stage_wait_cycles[];
// Copy-engine totals for decode step `step` (0-based): busy cycles and bytes
// from the scratchpad and from HBM. Valid once hart 0 has finished that step.
void stage_step_dma(int step, uint64_t *busy, uint64_t *bytes_sp, uint64_t *bytes_hbm);
#endif

#endif
