/* Host harness:  nci_ref <session key, 64 hex digits> <steps> <lanes>  writes the keystream. */
#include <stdio.h>
#include <stdlib.h>
#include "nci_ref.c"

static void keccak(uint64_t s[25]) {
    static const int rot[24] = {1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};
    static const int pil[24] = {10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};
    static const uint64_t rc[24] = {
        0x1ULL,0x8082ULL,0x800000000000808aULL,0x8000000080008000ULL,0x808bULL,0x80000001ULL,
        0x8000000080008081ULL,0x8000000000008009ULL,0x8aULL,0x88ULL,0x80008009ULL,0x8000000aULL,
        0x8000808bULL,0x800000000000008bULL,0x8000000000008089ULL,0x8000000000008003ULL,
        0x8000000000008002ULL,0x8000000000000080ULL,0x800aULL,0x800000008000000aULL,
        0x8000000080008081ULL,0x8000000000008080ULL,0x80000001ULL,0x8000000080008008ULL};
    uint64_t bc[5], t;
    int r, i, j;
    for (r = 0; r < 24; r++) {
        for (i = 0; i < 5; i++) bc[i] = s[i] ^ s[i + 5] ^ s[i + 10] ^ s[i + 15] ^ s[i + 20];
        for (i = 0; i < 5; i++) {
            t = bc[(i + 4) % 5] ^ (bc[(i + 1) % 5] << 1 | bc[(i + 1) % 5] >> 63);
            for (j = 0; j < 25; j += 5) s[j + i] ^= t;
        }
        t = s[1];
        for (i = 0; i < 24; i++) {
            j = pil[i]; bc[0] = s[j]; s[j] = t << rot[i] | t >> (64 - rot[i]); t = bc[0];
        }
        for (j = 0; j < 25; j += 5) {
            for (i = 0; i < 5; i++) bc[i] = s[j + i];
            for (i = 0; i < 5; i++) s[j + i] = bc[i] ^ (~bc[(i + 1) % 5] & bc[(i + 2) % 5]);
        }
        s[0] ^= rc[r];
    }
}
static void shake256(const uint8_t *in, size_t n, uint8_t *out, size_t m) {
    uint64_t s[25] = {0};
    size_t i;
    for (i = 0; i < n; i++) s[i / 8] ^= (uint64_t)in[i] << (8 * (i % 8));       /* n < 136 */
    s[n / 8] ^= (uint64_t)0x1f << (8 * (n % 8));
    s[16] ^= 0x8000000000000000ULL;
    for (i = 0; i < m; i++) {
        if (i % 136 == 0) keccak(s);
        out[i] = (uint8_t)(s[(i % 136) / 8] >> (8 * (i % 8)));
    }
}
int main(int argc, char **argv) {
    uint8_t msg[42] = "NCI1-lanes";
    long steps, lanes, i, j, t;
    uint8_t *seed, *ks;
    if (argc != 4 || strlen(argv[1]) != 64) return 2;
    steps = atol(argv[2]); lanes = atol(argv[3]);
    for (i = 0; i < 32; i++) { unsigned v; sscanf(argv[1] + 2 * i, "%2x", &v); msg[10 + i] = (uint8_t)v; }
    seed = malloc(28 * lanes); ks = malloc(6 * steps * lanes);
    shake256(msg, 42, seed, 28 * lanes);
    for (i = 0; i < lanes; i++) {
        nci_lane l; uint32_t raw[7]; uint16_t o[3];
        for (j = 0; j < 7; j++) { const uint8_t *p = seed + 4 * (j * lanes + i); raw[j] = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
        nci_lane_init(&l, raw);
        for (t = 0; t < 64; t++) nci_lane_step(&l, o);
        for (t = 0; t < steps; t++) {
            nci_lane_step(&l, o);
            for (j = 0; j < 3; j++) { uint8_t *p = ks + 2 * ((t * 3 + j) * lanes + i); p[0] = (uint8_t)o[j]; p[1] = (uint8_t)(o[j] >> 8); }
        }
    }
    fwrite(ks, 1, 6 * steps * lanes, stdout);
    return 0;
}
