// Prints "CYC <label> <rdcycle>" (BOOM core cycles = link cycles at 1 GHz).
// Needs user cycle access: kernel.perf_user_access=2 on kernels >= 6.6.
#include <stdio.h>
#include <stdint.h>
int main(int argc, char **argv) {
    uint64_t c;
    __asm__ volatile("rdcycle %0" : "=r"(c));
    printf("CYC %s %llu\n", argc > 1 ? argv[1] : "now", (unsigned long long)c);
    return 0;
}
