// Hang-hunt breadcrumbs (M6 gate 4 / gate 8): with -DGOS_BC, hart 0 records
// where it is (pos, phase, head, stage, t) in gos_bc, and hart 1 (stage_gos.c)
// prints them when hart 0 makes no progress for GOS_WD_CYCLES. Otherwise no-ops.
#pragma once
#include <stdint.h>
#ifdef GOS_BC
extern volatile uint64_t gos_bc[8];     // 0 pos, 1 phase, 2 b<<16|head, 3 stage, 4 t, 5 seq (bumped on every update)
#define BC(i, v) do { gos_bc[i] = (uint64_t)(v); gos_bc[5]++; } while (0)
#else
#define BC(i, v) do { } while (0)
#endif
