"""Reserves from fitted patterns, and the simulated truth."""


from chainladder.projections import ultimate_losses


def reserves(triangle, factors):
    """Origin key -> ultimate minus latest observed, under the fitted pattern."""
    ultimates = ultimate_losses(triangle, factors)
    return {key: ultimates[key] - values[-1] for key, values in triangle.observed}


def true_reserves(triangle):
    """Origin key -> the simulated true outcome's reserve (0 where fully run off)."""
    future = dict(triangle.future)
    return {
        key: (future[key][-1] - values[-1]) if future.get(key) else 0.0
        for key, values in triangle.observed
    }


def true_ultimates(triangle):
    """Origin key -> the actual final cumulative value (observed where run off)."""
    future = dict(triangle.future)
    return {
        key: (future[key][-1] if future.get(key) else values[-1])
        for key, values in triangle.observed
    }


def ultimate_error(triangle, factors):
    """Total projected ultimate over the actual total ultimate, minus one.

    The reported run-off error of the worked example, on both the incurred
    and the paid stage. Deliberately not a reserve-relative error: incurred
    sits near ultimate, so incurred reserves are small and a reserve-relative
    error explodes on exactly the triangles the incurred stage studies.
    """
    projected = ultimate_losses(triangle, factors)
    true = true_ultimates(triangle)
    return sum(projected.values()) / sum(true.values()) - 1.0


def thirds(by_origin):
    """(oldest, middle, youngest, total) sums over equal thirds of the origins."""
    keys = sorted(by_origin)
    edge = len(keys) // 3
    oldest = sum(by_origin[key] for key in keys[:edge])
    middle = sum(by_origin[key] for key in keys[edge:2 * edge])
    youngest = sum(by_origin[key] for key in keys[2 * edge:])
    return oldest, middle, youngest, oldest + middle + youngest
