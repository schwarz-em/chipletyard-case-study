// Platform bindings. Two implementations:
//   src/platform_hosted.c  host x86 and Spike+pk: stdio, malloc, blob via fread
//   src/platform_bare.c    bare metal (libgloss-htif): blob linked into the ELF,
//                          arena = free DRAM after the image
#ifndef LLM_PLATFORM_H
#define LLM_PLATFORM_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define plat_printf printf

static inline uint64_t plat_cycles(void) {
#if defined(__riscv)
    uint64_t c;
    __asm__ volatile ("rdcycle %0" : "=r"(c));
    return c;
#else
    extern uint64_t plat_host_cycles(void);
    return plat_host_cycles();
#endif
}

// Weight blob for this run. Hosted: path from argv. Bare: linked-in symbol.
const void *plat_load_blob(const char *path);
// Memory for the arena (model table + State).
void *plat_arena(size_t bytes);
void plat_exit(int code);

#endif
