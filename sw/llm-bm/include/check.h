// --check (plans/M3.md K1): compare each step's logits with upstream runq.c's,
// and teacher-force the golden token stream so one near-tie can't derail a run.
//
// The check blob comes from tools/golden/pack_check.py (layout documented
// there). Hosted: -c <file>. Bare: linked in when CHECK_PATH is defined.
//
// Output, one line per (sequence, step):
//   CHK <b> <pos> <max_abs_err> <max_abs_golden> <top1> <golden_top1> <golden_margin>
// tools/golden/check.py applies the pass rule.
#ifndef LLM_CHECK_H
#define LLM_CHECK_H

#include <stdint.h>

typedef struct {
    int B, steps, vocab;
    const uint32_t *count;   // [B]
    const int32_t *next;     // [B][steps]
    const float *logits;     // [B][steps][vocab]
} CheckData;

// Returns 0 on success; prints a reason and returns -1 on a malformed blob or
// a mismatch with the run (B, vocab).
int check_bind(CheckData *c, const void *blob, int B, int vocab);

// Compare sequence b's logits at pos with the golden and print a CHK line.
void check_step(const CheckData *c, int b, int pos, const float *logits);

// Golden next token for sequence b at pos, or -1 past the golden's end.
int check_next(const CheckData *c, int b, int pos);

#endif
