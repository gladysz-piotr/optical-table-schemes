"""Zoom and coordinate conversion for the table portion of the canvas."""

from dataclasses import dataclass

Point = tuple[float, float]


@dataclass
class TableViewTransform:
    """Map table-space coordinates to canvas pixels and zoom around a point."""

    origin_x: float
    zoom: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def screen_to_world(self, x: float, y: float) -> Point:
        return (
            self.origin_x + (x - self.origin_x - self.offset_x) / self.zoom,
            (y - self.offset_y) / self.zoom,
        )

    def world_to_screen(self, x: float, y: float) -> Point:
        return (
            self.origin_x + (x - self.origin_x) * self.zoom + self.offset_x,
            y * self.zoom + self.offset_y,
        )

    def zoom_at(
        self, x: float, y: float, factor: float, minimum: float, maximum: float
    ) -> bool:
        world_x, world_y = self.screen_to_world(x, y)
        new_zoom = min(maximum, max(minimum, self.zoom * factor))
        if new_zoom == self.zoom:
            return False
        self.zoom = new_zoom
        self.offset_x = x - self.origin_x - (world_x - self.origin_x) * self.zoom
        self.offset_y = y - world_y * self.zoom
        return True

    def reset(self) -> None:
        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
