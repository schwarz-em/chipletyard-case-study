// Unit test (plans/M3.md gate 1): vexp_f32m8 vs libm expf over a dense sweep of
// [-87, 88]. Reports the max error in ulps of expf's result. Target <= 2 ulp.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/kernels_rvv.c"
void plat_exit(int c) { exit(c); }

static int64_t ord(float f) { int32_t i; memcpy(&i, &f, 4); return i < 0 ? -(int64_t)(i & 0x7fffffff) : i; }

int main(void) {
    const int N = 1 << 20;
    static float in[1 << 20], out[1 << 20];
    for (int i = 0; i < N; i++) in[i] = -87.0f + 175.0f * (float)i / (float)(N - 1);
    for (int i = 0; i < N;) {
        size_t vl = __riscv_vsetvl_e32m8(N - i);
        __riscv_vse32_v_f32m8(out + i, vexp_f32m8(__riscv_vle32_v_f32m8(in + i, vl), vl), vl);
        i += vl;
    }
    int64_t worst = 0; int wi = 0;
    for (int i = 0; i < N; i++) {
        int64_t d = ord(out[i]) - ord(expf(in[i]));
        if (d < 0) d = -d;
        if (d > worst) { worst = d; wi = i; }
    }
    printf("vexp: %d points in [-87, 88], max error %ld ulp at x=%.9g (got %.9g, expf %.9g)\n",
           N, (long)worst, in[wi], out[wi], expf(in[wi]));
    printf("%s\n", worst <= 2 ? "PASS" : "FAIL");
    return worst > 2;
}
