// Gate 0b (plans/M6.md D2): verify a data image that was loaded into target
// DRAM at DATA_BASE by some host path (TSI as an ELF segment, or FireSim
// +loadmem), and report how long the target took to check it.
//
// Image layout (tools/mkimage.py, shared with the M6 layer binary):
//   [0, 4096)   header: magic 'LBMD' (u32), version (u32), payload bytes (u64),
//               block bytes (u64), n_blocks (u64), then n_blocks u64 block sums
//               (at most 500; see mkimage.py), rest zero
//   [4096, ..)  payload
// Block sum = rotl1-xor over the block's little-endian u64 words (s = rotl(s,1) ^ w).
//   LOADHDR magic ok bytes <n> blocks <k>
//   LOADBAD <block> <got> <want>       first few failing blocks
//   LOADCHK ok|FAIL bad <b> bytes <n> cycles <c>
#include <stdint.h>
#include <stdio.h>

#ifndef DATA_BASE
#define DATA_BASE 0x90000000UL
#endif
#define IMG_MAGIC 0x444d424cu       // 'LBMD'

typedef struct {
    uint32_t magic, version;
    uint64_t bytes, block, nblocks;
    uint64_t sums[];
} ImgHdr;

static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

int main(void) {
    const ImgHdr *h = (const ImgHdr *)DATA_BASE;
    if (h->magic != IMG_MAGIC) {
        printf("LOADHDR magic BAD %08x\n", h->magic);
        printf("LOADCHK FAIL bad -1 bytes 0 cycles 0\n");
        return 1;
    }
    printf("LOADHDR magic ok bytes %lu blocks %lu\n", (unsigned long)h->bytes, (unsigned long)h->nblocks);
    const uint64_t *p = (const uint64_t *)(DATA_BASE + 4096);
    uint64_t t0 = cyc(), bad = 0;
    for (uint64_t b = 0; b < h->nblocks; b++) {
        uint64_t n = h->block;
        if ((b + 1) * h->block > h->bytes) n = h->bytes - b * h->block;
        uint64_t s = 0;
        for (uint64_t k = 0; k < n / 8; k++) s = ((s << 1) | (s >> 63)) ^ p[k];
        p += n / 8;
        if (s != h->sums[b] && bad++ < 8)
            printf("LOADBAD %lu %016lx %016lx\n", (unsigned long)b, (unsigned long)s, (unsigned long)h->sums[b]);
    }
    printf("LOADCHK %s bad %lu bytes %lu cycles %lu\n", bad ? "FAIL" : "ok", (unsigned long)bad,
           (unsigned long)h->bytes, (unsigned long)(cyc() - t0));
    return bad != 0;
}
