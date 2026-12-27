# NCI1 specification

This document fixes every operation that affects the bytes of an encrypted file, so that an
independent implementation can be written from it.  `c/nci_ref.c` is a second, integer-only
implementation of the keystream generator, and `tests/test_core.py` holds known-answer values.

All integers are two's complement.  `>>` on a signed value is an arithmetic shift (floor
division by a power of two).  Multi-byte values are little-endian.

## 1. Hyperchaotic systems (Q24 fixed point)

A state value `v` represents `v / 2^24`.  One lane holds seven int64 values

    s = (x, y, z, w,  x', y', z')        Lorenz (4-D, hyperchaotic)  +  Chen (3-D)

with the vector fields (`MUL(a, b) = (a * b) >> 24`, `B = floor(8 * 2^24 / 3)`)

    Lorenz:  dx = 10 (y - x) + w          Chen:  dx' = 35 (y' - x')
             dy = 28 x - y - MUL(x, z)           dy' = -7 x' - MUL(x', z') + 28 y'
             dz = MUL(x, y) - MUL(B, z)          dz' = MUL(x', y') - 3 z'
             dw = -MUL(y, z) - w

i.e. a = 10, b = 8/3, c = 28, r = -1 (Lorenz) and a = 35, b = 3, c = 28 (Chen).  Each system
takes one classical RK4 step per time step, with h = 2^-7 (Lorenz) and h = 2^-8 (Chen):

    k1 = f(s);  k2 = f(s + (k1 >> (e+1)));  k3 = f(s + (k2 >> (e+1)));  k4 = f(s + (k3 >> e))
    s  = s + (((k1 + 2 k2 + 2 k3 + k4) * S) >> 30)

where e = 7, S = floor(2^30 / 768) for Lorenz and e = 8, S = floor(2^30 / 1536) for Chen.
Every component is then clamped to `±L_i * 2^24` with L = (64, 64, 64, 512, 64, 64, 96).
With these limits no intermediate value needs more than 62 bits (`nci.chaos.worst_case_bits`).

**Seeding.**  Seven uint32 words `u_i` per lane are read as int32 `v_i`; then
`s_i = v_i >> 3` (`s_3 = v_3 >> 1`) and 24 * 2^24 is added to `z` and `z'`.

## 2. Integer LSTNet

Network inputs (six values in [-511, 511]):

    q = clamp((s_j - o_j) >> 20, -511, 511)  for j = x, y, z, x', y', z'  (o = 25 * 2^24 for z, z', else 0)

A history vector of 18 values holds q(t), q(t-1), q(t-2) (zeros at the start).  Weights are int8
(64 = 1.0), biases int32 (32768 = 1.0), activations integers in [-512, 512] (512 = 1.0).  With
`A @ W` an integer matrix product:

    conv:  c = clamp((hist @ Wc + bc) >> 6, 0, 511)
    GRU:   u = clamp(((c @ Wxu + h @ Whu + bu) >> 8) + 256, 0, 512)
           r = clamp(((c @ Wxr + h @ Whr + br) >> 8) + 256, 0, 512)
           k = clamp((c @ Wxc + ((r * h + 256) >> 9) @ Whc + bc) >> 6, -511, 511)
           h = h + ((u * (k - h) + 256) >> 9)
    out:   y = h @ Wo[:H] + hist @ War + bo   (+ s @ Wo[H:] with the skip GRU s, same equations)

The models shipped in `nci/models` are `full` (48 filters, 64 hidden, skip GRU, 44,745
parameters) and `light` (16 filters, 16 hidden, no skip, 1,993 parameters).  For both, every
partial sum is an integer of magnitude below 2^24, so the products may be evaluated in float32
(or any wider type) without changing the result.

## 3. Keystream

    raw  = SHAKE-256("NCI1-lanes" || session)[0 : 28 * lanes]   read as uint32, shape (7, lanes)
    step:  s = RK4(s);  y = LSTNet(s);
           x += y_0 >> 8;  y += y_1 >> 8;  x' += y_2 >> 8          (after the clamp)
           word_j = (((s_j mod 2^24) | 1) * ((s'_j mod 2^24) | 1) >> 16) + 40503 * y_j   (mod 2^16)

for j = 0, 1, 2 (s_j: x, y, z; s'_j: x', y', z').  The first 64 steps are discarded.  Step t
emits `word[t][j][lane]` as uint16 little-endian in the order (t, j, lane).  In hybrid mode the
result is XORed with `SHAKE-256("NCI1-xof" || session)`.

## 4. Key derivation (synthetic IV)

    Kmac = HMAC-SHA256(master, "NCI1-mac"),   Kenc = HMAC-SHA256(master, "NCI1-enc")
    tag  = HMAC-SHA256(Kmac, nonce || uint64(len(header)) || header || plaintext)
    session = HMAC-SHA256(Kenc, nonce || tag)

The master key is 32 bytes, the nonce 16 random bytes.

## 5. Cipher (TSSDD-AE)

The plaintext bytes are zero-padded to a multiple of 8 (length n).  The keystream of length
9n + 4096 is cut into disjoint parts: P = bytes [0, 4n), masks M1, M2, M3 = [4n, 5n), [5n, 6n),
[6n, 7n) (read as uint32), control bytes C = [7n, 8n), final mask F = [8n, 9n) and four S-boxes
from the last 4096 bytes (S-box i = stable argsort of 256 uint32 values, little-endian).

    perm  = stable argsort of P read as n uint32
    r1 = C & 7,  r2 = (C >> 3) & 7,  sel = C >> 6
    stage 1:  a = rotl8(T(rotl8(p[perm], r1)), r2)        T = 8x8 bit transpose of each 8-byte group
    stage 2:  for i = 0..3, on uint32 words w of a:
              w = w + (M_i or F for i = 3)
              w = prefix sums mod 2^32 (forward for even i, backward for odd i)
              for i < 3:  a = T(S_sel[a])

Decryption inverts each step in reverse order.

## 6. File

    "NCI1" | uint32 header length | header (UTF-8 JSON, sorted keys) | nonce (16) | tag (32) | ciphertext (n)

The header holds `shape`, `dtype` (little-endian NumPy code), `model`, `weights` (SHA-256 of the
parameters), `lanes`, `hybrid` and an `extra` object.  The header is authenticated but **not
encrypted**: never put confidential metadata (for example DICOM patient tags) in `extra`.

Tiled files (`NCIT`) contain a JSON index followed by one NCI1 message per tile.
