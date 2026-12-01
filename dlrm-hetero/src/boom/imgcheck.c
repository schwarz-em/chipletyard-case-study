// D0(b): verify a +loadmem data image (sram-vs-bw-study/tools/mkimage.py format)
// preloaded above Linux's mem= limit, through /dev/mem.
//   imgcheck <phys_addr_hex> [-n blocks_to_check]
// Prints: IMGCHECK hdr payload <B> block <B> nblocks <n>
//         IMGCHECK block <i> OK|BAD ...   (BAD lines only, plus a summary)
//         IMGCHECK done ok <k> bad <m> bytes <B> cycles <c> rdtime <t>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static inline uint64_t rdcyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t rdtim(void) { uint64_t c; __asm__ volatile("rdtime %0" : "=r"(c)); return c; }

static uint64_t rotxor(const uint64_t *w, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++) s = ((s << 1) | (s >> 63)) ^ w[i];
    return s;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2) { fprintf(stderr, "usage: imgcheck <phys_hex> [-n blocks]\n"); return 2; }
    const uint64_t pa = strtoull(argv[1], 0, 16);
    long maxb = -1;
    if (argc > 3 && !strcmp(argv[2], "-n")) maxb = atol(argv[3]);
    int fd = open("/dev/mem", O_RDONLY);
    if (fd < 0) { perror("open /dev/mem"); return 1; }
    const uint32_t *h = mmap(0, 4096, PROT_READ, MAP_SHARED, fd, (off_t)pa);
    if (h == MAP_FAILED) { perror("mmap hdr"); return 1; }
    if (h[0] != 0x444d424cu) { printf("IMGCHECK bad magic %08x at %llx\n", h[0], (unsigned long long)pa); return 1; }
    const uint64_t payload = *(const uint64_t *)(h + 2), block = *(const uint64_t *)(h + 4),
                   nb = *(const uint64_t *)(h + 6);
    const uint64_t *sums = (const uint64_t *)(h + 8);
    printf("IMGCHECK hdr payload %llu block %llu nblocks %llu\n", (unsigned long long)payload,
           (unsigned long long)block, (unsigned long long)nb);
    const uint8_t *d = mmap(0, payload, PROT_READ, MAP_SHARED, fd, (off_t)(pa + 4096));
    if (d == MAP_FAILED) { perror("mmap payload"); return 1; }
    const uint64_t c0 = rdcyc(), t0 = rdtim();
    long ok = 0, bad = 0;
    uint64_t bytes = 0;
    for (uint64_t b = 0; b < nb && (maxb < 0 || (long)b < maxb); b++) {
        const uint64_t off = b * block, len = off + block <= payload ? block : payload - off;
        const uint64_t s = rotxor((const uint64_t *)(d + off), len / 8);
        if (s == sums[b]) ok++;
        else { bad++; printf("IMGCHECK block %llu BAD got %016llx want %016llx\n", (unsigned long long)b,
                             (unsigned long long)s, (unsigned long long)sums[b]); }
        bytes += len;
    }
    printf("IMGCHECK done ok %ld bad %ld bytes %llu cycles %llu rdtime %llu\n", ok, bad, (unsigned long long)bytes,
           (unsigned long long)(rdcyc() - c0), (unsigned long long)(rdtim() - t0));
    return bad != 0;
}
