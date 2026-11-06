"""Drawing helpers for ray segments on the optical-table canvas."""

from math import hypot
from tkinter import Canvas
from typing import Callable

from laser_simulation import Bounds, PoweredBeamSegment, clip_segment_to_element
from optical_element import OpticalElement

Point = tuple[float, float]
ColorForPower = Callable[[float], str]
WorldToCanvas = Callable[[float, float], Point]


def combine_overlapping_beams(
    segments: list[PoweredBeamSegment],
) -> list[PoweredBeamSegment]:
    """Split collinear beam segments at overlap boundaries and add their powers."""
    groups: dict[
        tuple[float, float, float],
        tuple[float, float, float, list[tuple[float, float, float]]],
    ] = {}
    for start, end, power in segments:
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = hypot(dx, dy)
        if length <= 1e-9 or power <= 0:
            continue
        ux, uy = dx / length, dy / length
        if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0):
            ux, uy = -ux, -uy
        nx, ny = -uy, ux
        offset = start[0] * nx + start[1] * ny
        key = (round(ux, 6), round(uy, 6), round(offset, 3))
        if key not in groups:
            groups[key] = (ux, uy, offset, [])
        group_ux, group_uy, group_offset, intervals = groups[key]
        first = start[0] * group_ux + start[1] * group_uy
        second = end[0] * group_ux + end[1] * group_uy
        intervals.append((min(first, second), max(first, second), power))

    combined: list[PoweredBeamSegment] = []
    for ux, uy, offset, intervals in groups.values():
        boundaries = sorted(
            {point for low, high, _ in intervals for point in (low, high)}
        )
        nx, ny = -uy, ux
        base = (nx * offset, ny * offset)
        for low, high in zip(boundaries, boundaries[1:]):
            if high - low <= 1e-9:
                continue
            midpoint = (low + high) / 2
            power = sum(
                strength
                for interval_start, interval_end, strength in intervals
                if interval_start < midpoint < interval_end
            )
            if power <= 0:
                continue
            combined.append(
                (
                    (base[0] + ux * low, base[1] + uy * low),
                    (base[0] + ux * high, base[1] + uy * high),
                    power,
                )
            )
    return combined


class BeamRenderer:
    """Render traced beams independently of application input and UI state."""

    @staticmethod
    def draw_segments(
        canvas: Canvas,
        segments: list[PoweredBeamSegment],
        world_to_canvas: WorldToCanvas,
        zoom: float,
        beam_color: ColorForPower,
    ) -> None:
        for start, end, power in sorted(segments, key=lambda segment: segment[2]):
            screen_start = world_to_canvas(*start)
            screen_end = world_to_canvas(*end)
            canvas.create_line(
                *screen_start,
                *screen_end,
                fill=beam_color(power * 0.3),
                width=max(2, 4 * zoom),
                capstyle="round",
                joinstyle="round",
                tags=("beam",),
            )
            canvas.create_line(
                *screen_start,
                *screen_end,
                fill=beam_color(power),
                width=max(1, 1.5 * zoom),
                capstyle="round",
                joinstyle="round",
                tags=("beam",),
            )

    @staticmethod
    def draw_inside_optics(
        canvas: Canvas,
        elements: list[OpticalElement],
        segments: list[PoweredBeamSegment],
        world_to_canvas: WorldToCanvas,
        zoom: float,
        beam_color: ColorForPower,
    ) -> None:
        optic_kinds = {
            "Beam splitter",
            "Polarizing beam splitter",
            "Half-wave plate",
            "Quarter-wave plate",
            "Acousto-optic modulator",
            "Lens",
        }
        for optic in (element for element in elements if element.kind in optic_kinds):
            for start, end, power in segments:
                clipped = clip_segment_to_element(optic, start, end)
                if clipped is None:
                    continue
                canvas.create_line(
                    *world_to_canvas(*clipped[0]),
                    *world_to_canvas(*clipped[1]),
                    fill=beam_color(power * 0.75),
                    width=max(1, 1.5 * zoom),
                    capstyle="round",
                    joinstyle="round",
                    tags=("beam_inside_optic",),
                )


def beam_bounds(
    screen_to_world: Callable[[float, float], Point],
    table_left: float,
    canvas_width: float,
    canvas_height: float,
) -> Bounds:
    """Return world-space trace bounds corresponding to visible table margins."""
    return (
        *screen_to_world(table_left + 1, 11),
        *screen_to_world(canvas_width - 11, canvas_height - 11),
    )
