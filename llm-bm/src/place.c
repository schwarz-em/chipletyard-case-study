// Scratchpad placement (plans/M4.md S4). See include/place.h. Pure C (host-
// buildable): tools/placement_check.py runs it through `llm -X 1` on the host.
#include "place.h"
#include "blob.h"

void place_chunking(MatPlace *mp, int d, int n) {
    mp->d = d; mp->n = n;
    mp->nb = (d + 31) / 32;
    mp->rb_bytes = BLOB_PK_RB_BYTES(n / 32);
    int P = (int)(CHUNK_MAX / mp->rb_bytes);
    if (P > CHUNK_P_MAX) P = CHUNK_P_MAX;
    if (P < 1) P = 1;
    mp->P = P;
    mp->nchunks = (mp->nb + P - 1) / P;
    mp->bytes = (size_t)mp->nb * mp->rb_bytes;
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
