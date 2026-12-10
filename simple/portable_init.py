"""The seeded starting weights, bit for bit, on any OS.

torch's CPU `normal_` (normal_fill_16_AVX2 in aten/src/ATen/native/cpu/DistributionTemplates.h)
computes log, sin and cos with the polynomials in avx_mathfun.h, written as separate multiply and
add intrinsics. The Linux wheels of torch are built with GCC, which fuses those pairs into FMA
instructions; the Windows wheels (MSVC) don't. About 0.9% of the starting weights then differ by
one float32 ULP, and `verify`'s initialization check fails on Windows.

`fresh()` here runs `ovl.fresh()` with `normal_` replaced by that kernel redone in numpy, with the
fusions GCC makes. The uniform draws still come from torch's generator, which is the same on every
OS. Checked with torch 2.8.0 on Windows 11 and on Linux, with AVX2 and with
ATEN_CPU_CAPABILITY=default (where torch's own scalar path gives different weights on both): it
gives chain entry 0's model and state digests each time.
"""
import numpy as np
import torch

f32, i32 = np.float32, np.int32


def fma(a, b, c):
    """float32 a*b + c rounded once, as an FMA instruction does. a*b is exact in float64, and TwoSum
    gives s + t == a*b + c exactly. Rounding s to float32 is then right unless s lies exactly halfway
    between two float32 values (its 29 dropped bits are 100...0) and t pushes it to one side."""
    a, b, c = (np.atleast_1d(np.asarray(v, f32)).astype(np.float64) for v in (a, b, c))
    p = a * b
    s = p + c
    bb = s - p
    t = (p - (s - bb)) + (c - bb)
    r = s.astype(f32)
    tie = ((s.view(np.int64) & 0x1FFFFFFF) == 0x10000000) & (t != 0)
    if tie.any():  # rare: step off the midpoint towards the true value, then round
        r[tie] = np.nextafter(s[tie], np.copysign(np.inf, t[tie])).astype(f32)
    return r


def _log(x):
    """avx_mathfun.h log256_ps for x in (0, 1], with GCC's fusions."""
    imm0 = (x.view(i32) >> 23) - 0x7f
    x = ((x.view(i32) & ~0x7f800000) | f32(0.5).view(i32)).view(f32)
    e = imm0.astype(f32) + f32(1)
    mask = x < f32(0.707106781186547524)
    e = e - np.where(mask, f32(1), f32(0))
    x = (x - f32(1)) + np.where(mask, x, f32(0))
    z = x * x
    y = np.full_like(x, f32(7.0376836292E-2))
    for c in (-1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1, 1.4249322787E-1, -1.6668057665E-1,
              2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1):
        y = fma(y, x, c)
    y = fma(y * x, z, e * f32(-2.12194440e-4))
    y = fma(-z, f32(0.5), y)
    return fma(e, f32(0.693359375), x + y)


def _sincos(x):
    """avx_mathfun.h sincos256_ps for x >= 0, with GCC's fusions."""
    j = ((x * f32(1.27323954473516)).astype(i32) + 1) & ~1
    y = j.astype(f32)
    for dp in (-0.78515625, -2.4187564849853515625e-4, -3.77489497744594108e-8):
        x = fma(y, dp, x)
    z = x * x
    yc = fma(fma(np.full_like(x, f32(2.443315711809948E-005)), z, -1.388731625493765E-003), z, 4.166664568298827E-002)
    yc = fma(yc * z, z, -(z * f32(0.5))) + f32(1)
    ys = fma(fma(np.full_like(x, f32(-1.9515295891E-4)), z, 8.3321608736E-3), z, -1.6666654611E-1)
    ys = fma(ys * z, x, x)
    poly = (j & 2) == 0
    s, c = np.where(poly, ys, yc), np.where(poly, yc, ys)
    sign_sin, sign_cos = (j & 4) << 29, (~(j - 2) & 4) << 29
    return (s.view(i32) ^ sign_sin).view(f32), (c.view(i32) ^ sign_cos).view(f32)


def _normal16(u, std):
    """normal_fill_16_AVX2 on blocks of 16 uniforms, mean 0."""
    u = u.reshape(-1, 16)
    radius = np.sqrt(f32(-2) * _log(f32(1) - u[:, :8]))
    s, c = _sincos(f32(2.0 * np.pi) * u[:, 8:])
    return np.concatenate([fma(radius * c, std, 0), fma(radius * s, std, 0)], axis=1).reshape(-1)


def normal_(t, mean=0.0, std=1.0):
    """torch.nn.init.normal_ as the Linux build computes it, for the tensors `fresh()` fills."""
    n = t.numel()
    if t.dtype != torch.float32 or not t.is_contiguous() or n < 16 or mean != 0:
        raise ValueError("only contiguous float32 tensors of 16 or more values, with mean 0")
    u = torch.empty(n).uniform_().numpy()  # the same draws, in the same order, as torch's kernel
    out = u.copy()
    full = n - n % 16
    out[:full] = _normal16(u[:full], f32(std))
    if n % 16:  # torch draws 16 more uniforms and recomputes the last 16 values
        out[n - 16:] = _normal16(torch.empty(16).uniform_().numpy(), f32(std))
    with torch.no_grad():
        return t.copy_(torch.from_numpy(out).view_as(t))


def fresh():
    """ovl.fresh(), with the starting weights computed as on the machine that trained the release."""
    import ovl
    torch_normal = torch.nn.init.normal_
    torch.nn.init.normal_ = normal_
    try:
        return ovl.fresh()
    finally:
        torch.nn.init.normal_ = torch_normal
