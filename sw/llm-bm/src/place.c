// Scratchpad placement (plans/M4.md S4). See include/place.h. Pure C (host-
// buildable): tools/placement_check.py runs it through `llm -X 1` on the host.
#include "place.h"
#include "blob.h"

void place_chunking(MatPlace *mp, int d, int n) {
    mp->d = d; mp->n = n;
    if (d <= 0) {                   // absent tensor (reduced gptoss images): no chunks
        mp->nb = mp->nchunks = mp->resident = 0;
        mp->ng = mp->ns = n / 32; mp->nsl = 1; mp->P = 1;
        mp->rb_bytes = BLOB_PK_RB_BYTES(mp->ng); mp->bytes = 0; mp->spad_off = 0;
        return;
    }
    mp->nb = (d + 31) / 32;
    mp->ng = n / 32;
    mp->rb_bytes = BLOB_PK_RB_BYTES(mp->ng);
    int P;
    if (mp->rb_bytes <= CHUNK_SPLIT_RB) {
        P = (int)(CHUNK_MAX / mp->rb_bytes);
        if (P > CHUNK_P_MAX) P = CHUNK_P_MAX;
        if (P < 1) P = 1;
        mp->ns = mp->ng;
    } else {                        // split along n (plans/M6.md S1)
        P = mp->nb < CHUNK_P_MAX ? mp->nb : CHUNK_P_MAX;
        int ns = 1;
        while (ns < mp->ng && (size_t)P * BLOB_PK_RB_BYTES(ns + 1) <= CHUNK_MAX) ns++;
        mp->ns = ns;
    }
    mp->P = P;
    mp->nsl = (mp->ng + mp->ns - 1) / mp->ns;
    mp->nchunks = (mp->nb + P - 1) / P * mp->nsl;
    mp->bytes = 0;
    for (int c = 0; c < mp->nchunks; c++) mp->bytes += place_chunk_bytes(mp, c);
    mp->resident = mp->nchunks;
    mp->spad_off = 0;
}

void place_small_first(Placement *pl, size_t cap, size_t kv_bytes) {
    MatPlace *m = pl->mats;
    const int n = pl->n;
    size_t total = 0, cmax = 0;
    for (int i = 0; i < n; i++) {
        m[i].resident = m[i].nchunks;
        total += m[i].bytes;
        size_t c0 = place_chunk_bytes(&m[i], 0);
        if (c0 > cmax) cmax = c0;
    }
    if (total > cap) {
        // spill order: bytes ascending, then compute index descending
        int order[n];
        for (int i = 0; i < n; i++) order[i] = i;
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0; j--) {
                const MatPlace *a = &m[order[j - 1]], *b = &m[order[j]];
                int swap = a->bytes > b->bytes || (a->bytes == b->bytes && order[j - 1] < order[j]);
                if (!swap) break;
                int t = order[j - 1]; order[j - 1] = order[j]; order[j] = t;
            }
        size_t need = total - cap;
        for (int k = 0; k < n && need > 0; k++) {
            MatPlace *mp = &m[order[k]];
            size_t take = mp->bytes < need ? mp->bytes : need;
            size_t freed = 0;
            while (freed < take) freed += place_chunk_bytes(mp, --mp->resident);
            need -= take;
        }
    }
    size_t off = 0, res = 0;
    for (int i = 0; i < n; i++) {
        m[i].spad_off = off;
        for (int c = 0; c < m[i].resident; c++) off += place_chunk_bytes(&m[i], c);
    }
    res = off;
    pl->cap = cap;
    pl->weights = total;
    pl->resident = res;
    pl->spilled = total - res;
    pl->kv_bytes = kv_bytes;
    pl->kv_sp = total <= cap && kv_bytes <= cap - total;
    pl->kv_off = (off + 63) & ~(size_t)63;
    pl->spad_used = pl->kv_sp ? pl->kv_off + kv_bytes : res;
    pl->chunk_max_bytes = cmax;
}

void place_priority(Placement *pl, size_t cap, const int *order) {
    MatPlace *m = pl->mats;
    size_t total = 0, cmax = 0, used = 0;
    for (int i = 0; i < pl->n; i++) {
        m[i].resident = 0;
        total += m[i].bytes;
        for (int c = 0; c < m[i].nchunks; c++) {
            size_t b = place_chunk_bytes(&m[i], c);
            if (b > cmax) cmax = b;
        }
    }
    int full = 1;
    for (int k = 0; k < pl->n && full; k++) {
        MatPlace *mp = &m[order[k]];
        while (mp->resident < mp->nchunks) {
            size_t b = place_chunk_bytes(mp, mp->resident);
            if (used + b > cap) { full = 0; break; }
            used += b;
            mp->resident++;
        }
    }
    // scratchpad offsets in priority order
    size_t off = 0;
    for (int k = 0; k < pl->n; k++) {
        MatPlace *mp = &m[order[k]];
        mp->spad_off = off;
        for (int c = 0; c < mp->resident; c++) off += place_chunk_bytes(mp, c);
    }
    pl->cap = cap;
    pl->weights = total;
    pl->resident = used;
    pl->spilled = total - used;
    pl->kv_bytes = 0;
    pl->kv_sp = 0;
    pl->kv_off = 0;
    pl->spad_used = used;
    pl->chunk_max_bytes = cmax;
}
