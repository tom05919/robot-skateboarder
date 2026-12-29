"""Rotations in torch. Quaternions are wxyz and matrices act on column vectors.

Adapted from BlinkMimic (MIT, see LICENSE-blinkmimic). Products are written out so torch.compile can fuse them
and so reduced-precision matmul settings never touch geometry.
"""

import torch
import torch.nn.functional as F


def mm(a, b):
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def mv(a, v):
    return (a * v.unsqueeze(-2)).sum(-1)


def tv(a, v):
    """Transpose of a times v."""
    return (a * v.unsqueeze(-1)).sum(-2)


def quat_mat(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).unflatten(-1, (3, 3))


def mat_quat(m):
    """Matrix to quaternion with w >= 0. Uses whichever of four formulas is best conditioned."""
    a, b, c, d = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 2, 1] - m[..., 1, 2]
    e, f = m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    g, h, i = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    w = torch.sqrt((1 + a + b + c).clamp(min=1e-10)) / 2
    x = torch.sqrt((1 + a - b - c).clamp(min=1e-10)) / 2
    y = torch.sqrt((1 - a + b - c).clamp(min=1e-10)) / 2
    z = torch.sqrt((1 - a - b + c).clamp(min=1e-10)) / 2
    options = torch.stack((
        torch.stack((w, d / (4 * w), e / (4 * w), f / (4 * w)), -1),
        torch.stack((d / (4 * x), x, g / (4 * x), h / (4 * x)), -1),
        torch.stack((e / (4 * y), g / (4 * y), y, i / (4 * y)), -1),
        torch.stack((f / (4 * z), h / (4 * z), i / (4 * z), z), -1)), -2)
    best = torch.stack((w, x, y, z), -1).argmax(-1, keepdim=True)
    q = (options * (best == torch.arange(4, device=m.device)).unsqueeze(-1)).sum(-2)
    return F.normalize(q, dim=-1) * torch.where(q[..., :1] < 0, -1., 1.)


def axis_mat(axis, angle):
    """Rotation by angle (...) about a fixed unit axis (..., 3)."""
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    k = 1 - c
    return torch.stack((c + x * x * k, x * y * k - z * s, x * z * k + y * s,
                        y * x * k + z * s, c + y * y * k, y * z * k - x * s,
                        z * x * k - y * s, z * y * k + x * s, c + z * z * k), -1).unflatten(-1, (3, 3))


def exp(v):
    """Rotation vector to matrix, smooth at zero."""
    t2 = (v * v).sum(-1, keepdim=True)
    t = torch.sqrt(t2 + 1e-12)
    small = t2 < 1e-8
    a = torch.where(small, 1 - t2 / 6, torch.sin(t) / t)
    b = torch.where(small, .5 - t2 / 24, (1 - torch.cos(t)) / (t2 + 1e-12))
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))
    return torch.eye(3, device=v.device, dtype=v.dtype) + a[..., None] * k + b[..., None] * mm(k, k)


def log(m):
    """Matrix to rotation vector."""
    q = mat_quat(m)
    v = q[..., 1:]
    s = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-14)
    return v * torch.where(s < 1e-6, 2 / q[..., :1].clamp(min=1e-6), 2 * torch.atan2(s, q[..., :1]) / s)


def heading(m):
    """Yaw-only rotation of m, from its projected x axis."""
    x, y = m[..., 0, 0], m[..., 1, 0]
    n = torch.sqrt(x * x + y * y + 1e-9)
    c, s = x / n, y / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).unflatten(-1, (3, 3))


def six(m):
    """First two columns, a continuous rotation representation."""
    return m[..., :, :2].flatten(-2)


def gap2(a, b):
    """Squared angle between rotations for small angles, 2 - 2 cos in general, so its gradient is smooth."""
    return 3 - (a * b).sum((-1, -2))
