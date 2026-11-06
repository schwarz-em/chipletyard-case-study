// Hosted platform: native x86 and RISC-V under Spike + pk.
#include <stdlib.h>
#include <time.h>
#include "platform.h"

#if !defined(__riscv)
uint64_t plat_host_cycles(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;  // ns
}
#endif

const void *plat_load_blob(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("cannot open blob %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = NULL;
    // 64-byte alignment so tensor offsets in the blob stay aligned in memory.
    p = aligned_alloc(64, ((size_t)n + 63) & ~(size_t)63);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) { printf("cannot read blob %s\n", path); exit(1); }
    fclose(f);
    return p;
}

void *plat_arena(size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
    if (!p) { printf("cannot allocate arena of %lu bytes\n", (unsigned long)bytes); exit(1); }
    return p;
}

void plat_exit(int code) { exit(code); }
