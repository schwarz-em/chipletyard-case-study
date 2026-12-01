// Per-phase cycle accounting. PHASE_BEGIN/END pairs must not nest.
#ifndef LLM_PHASE_H
#define LLM_PHASE_H

#include <stdint.h>
#include "platform.h"

typedef enum {
    PH_EMBED, PH_RMSNORM, PH_QUANT, PH_QKV, PH_ROPE, PH_ATTN, PH_WO,
    PH_W13, PH_W2, PH_ELTWISE, PH_CLS, PH_COMM, PH_N
} Phase;

extern const char *const phase_names[PH_N];
extern uint64_t phase_cycles[PH_N];
extern uint64_t phase_t0;
extern int phase_cur;           // phase of the open PHASE_BEGIN (WAIT accounting)

#ifndef LLM_NO_PHASES
#define PHASE_BEGIN(p) do { phase_cur = (p); phase_t0 = plat_cycles(); } while (0)
#define PHASE_END(p)   do { phase_cycles[p] += plat_cycles() - phase_t0; } while (0)
#else
#define PHASE_BEGIN(p) do { phase_cur = (p); } while (0)
#define PHASE_END(p)   do { } while (0)
#endif

#endif
