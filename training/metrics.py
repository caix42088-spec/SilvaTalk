import torch


def metric(y, d, b, g, data):
    ids, pos, m, ms, gap, p, w = data

    def avg(z, q):
        return round(((z * q).sum() / q.sum().clamp_min(1)).item(), 5)

    def corr(a, b, w):
        u = a - (a * w).sum() / w.sum()
        v = b - (b * w).sum() / w.sum()
        return round(
            (
                (u * v * w).sum() / ((u * u * w).sum() * (v * v * w).sum()).sqrt().clamp_min(0.0001)
            ).item(),
            5,
        )

    return {
        "f0_mae_st": avg((y - p).abs(), w),
        "f0_corr": corr(y, p, w),
        "duration_mae_ms": avg((ms - d).abs(), m),
        "tail_mae_ms": avg((ms - d).abs(), pos[:, :, 3]),
        "comma_gap_mae_ms": avg((g - gap).abs(), pos[:, :, 10] * pos[:, :, 1]),
        "gap_mae_ms": avg((g - gap).abs(), m * (1 - pos[:, :, 3])),
    }


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    ids, pos, m, *_ = data
    y, ld, br, lg = net(ids, pos, m)
    ms = (ld.exp() * 150).clamp(65, 360)
    boundary = pos[:, :, 10] * pos[:, :, 1]
    gap = torch.where(
        boundary.bool(),
        (lg.exp() * 270).clamp(110, 650),
        torch.where(br.sigmoid() > 0.85, (lg.exp() * 270).clamp(90, 300), 0.0),
    )
    return metric(y, ms, br, gap, data)
