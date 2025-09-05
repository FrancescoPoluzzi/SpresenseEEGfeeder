#ifndef SIGNAL_PROC_H
#define SIGNAL_PROC_H

#include <math.h>

// Simple Box–Muller Gaussian RNG (mean=0, std=1)
static float gauss_rand() {
    static int hasSpare = 0;
    static float spare = 0.0f;
    if (hasSpare) { hasSpare = 0; return spare; }
    float u, v, s;
    do {
    // uniform in (-1, 1)
    u = (float)random(1, 0x7FFFFFFF) / 2147483647.0f * 2.0f - 1.0f;
    v = (float)random(1, 0x7FFFFFFF) / 2147483647.0f * 2.0f - 1.0f;
    s = u*u + v*v;
    } while (s >= 1.0f || s == 0.0f);
    s = sqrtf(-2.0f * logf(s) / s);
    spare = v * s;
    hasSpare = 1;
    return u * s;
}

#endif // SIGNAL_PROC_H