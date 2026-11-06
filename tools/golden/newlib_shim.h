/* Force-included (-include) when building upstream runq.c for Spike + pk.
 * newlib does not declare clock_gettime; runq.c uses it only for its tok/s
 * printout. Implement it with gettimeofday, which pk supports. */
#ifndef NEWLIB_SHIM_H
#define NEWLIB_SHIM_H
#include <time.h>
#include <sys/time.h>
static inline int shim_clock_gettime(int clk, struct timespec *ts) {
    (void)clk;
    struct timeval tv;
    gettimeofday(&tv, NULL);
    ts->tv_sec = tv.tv_sec;
    ts->tv_nsec = tv.tv_usec * 1000L;
    return 0;
}
#define clock_gettime(c, t) shim_clock_gettime((int)(c), (t))
#endif
