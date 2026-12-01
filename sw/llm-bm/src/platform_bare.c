// Bare-metal platform (libgloss-htif). The blob is linked into the ELF by
// src/blob_incbin.S (BLOB_PATH set at build time). The arena is free DRAM past
// the image, heap and hart stacks. It is not zeroed, and nothing in llm-bm
// relies on zero-initialized state (every buffer is written before it is read).
//
// htif.ld lays out: image, _end, 128K heap, then per-hart stacks of
// __stack_size bytes starting at __stack_start. It defines no end-of-stacks
// symbol, so reserve room for ARENA_MAX_HARTS stacks.
#include <stdint.h>
#include <stdlib.h>
#include "platform.h"

#define ARENA_MAX_HARTS 16

extern const unsigned char llm_blob_start[] __attribute__((weak));
extern char __stack_start[];
extern char __stack_size[];  // absolute symbol: its address is the size

const void *plat_load_blob(const char *path) {
    (void)path;
    return llm_blob_start;
}

void *plat_arena(size_t bytes) {
    (void)bytes;  // bounds are checked by the arena against its configured size
    uintptr_t p = (uintptr_t)__stack_start + ARENA_MAX_HARTS * (uintptr_t)__stack_size;
    p = (p + 4095) & ~(uintptr_t)4095;
    return (void *)p;
}

void plat_exit(int code) { exit(code); }

// --check blob (plans/M3.md K1): linked in when CHECK_PATH is defined.
#ifdef CHECK_PATH
extern const unsigned char llm_check_start[];
const void *plat_load_check(void) { return llm_check_start; }
#else
const void *plat_load_check(void) { return 0; }
#endif
