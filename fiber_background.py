"""Generate lightweight, projected 3D electrospinning fiber streams."""
import math
from functools import lru_cache


@lru_cache(maxsize=3)
def fiber_layer(index):
    paths = []
    for strand in range(9):
        phase = strand * 0.42 + index * 0.8
        points = []
        for step in range(181):
            t = step / 180
            angle = 20 * t + phase
            radius = 5 + 95 * t ** 1.7
            # A whipping jet expands as it approaches the collector.
            x = -520 + 1040 * t
            y = radius * math.sin(angle) + 55 * math.sin(t * math.pi)
            z = radius * math.cos(angle) + (strand - 4) * 5
            perspective = 760 / (760 + z)
            px = 800 + x * perspective
            py = 450 + (y + x * 0.38) * perspective + (index - 1) * 155
            points.append(f'{px:.1f},{py:.1f}')
        color = '#48d6bc' if strand % 3 else '#9692ff'
        paths.append(
            f'<polyline class="fiber-thread" points="{" ".join(points)}" '
            f'fill="none" stroke="{color}" stroke-width="{1.1 + strand % 3 * 0.35:.2f}" '
            f'stroke-linecap="round" pathLength="100" />'
        )
    return (
        f'<svg class="fiber-layer fiber-layer-{index}" viewBox="0 0 1600 900" '
        f'preserveAspectRatio="xMidYMid slice" aria-hidden="true">{"".join(paths)}</svg>'
    )


def background_html(intensity):
    strength = max(0, min(100, int(intensity))) / 100
    layers = ''.join(fiber_layer(index) for index in range(3))
    return (
        f'<div class="fiber-backdrop" style="--fiber-strength:{strength}" aria-hidden="true">'
        f'<div class="fiber-scene">{layers}</div></div>'
    )
