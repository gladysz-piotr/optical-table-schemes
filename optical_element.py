"""Shared model for optical components represented by image sprites."""

from math import cos, floor, isfinite, radians, sin
from pathlib import Path
from tkinter import Canvas

from PIL import Image, ImageChops, ImageFilter, ImageTk


SPRITE_FOLDER = Path(__file__).parent / "assets" / "optical_elements"
JonesVector = tuple[complex, complex]


class OpticalElement:
    """One optical component with a type, position, and rotation."""

    MIRROR_REFLECTIVE_FACE_OFFSET = 7.0
    IRIS_HALF_LENGTH = 24.0
    IRIS_MAX_APERTURE = 40.0

    SPRITES = {
        "Laser": "laser.png",
        "Mirror": "mirror.png",
        "Lens": "lens.png",
        "Beam splitter": "beam_splitter.png",
        "Polarizing beam splitter": "beam_splitter.png",
        "Half-wave plate": "half_waveplate.png",
        "Quarter-wave plate": "quarter_waveplate.png",
        "Acousto-optic modulator": "acousto_optic_modulator.png",
        "Iris": "iris.png",
        "Detector": "detector.png",
    }

    _images: dict[str, Image.Image] = {}
    _display_images: dict[
        tuple[str, float, float, bool], ImageTk.PhotoImage
    ] = {}

    def __init__(
        self, kind: str, x: float, y: float, angle_degrees: float = 0
    ) -> None:
        if kind not in self.SPRITES:
            raise ValueError(f"Unknown optical element type: {kind}")

        self.kind = kind
        self.x = x
        self.y = y
        self.angle_degrees = angle_degrees % 360
        self.snapped_to_hole = False
        self.reflectivity = 0.5
        self.polarization: JonesVector = (1 + 0j, 0 + 0j)
        self.fast_axis_degrees = (
            45.0
            if kind in {"Half-wave plate", "Quarter-wave plate"}
            else 0.0
        )
        self.aperture = 16.0
        self.aom_deflection_degrees = 5.0
        self.aom_order_powers = {0: 10.0, 1: 80.0, -1: 10.0, 2: 0.0, -2: 0.0}
        self.focal_length = 100.0

    def set_polarization(self, horizontal: complex, vertical: complex) -> None:
        """Set a normalized Jones vector for this optical element."""
        magnitude = (abs(horizontal) ** 2 + abs(vertical) ** 2) ** 0.5
        if magnitude == 0:
            raise ValueError("Polarization vector cannot be zero.")
        self.polarization = (horizontal / magnitude, vertical / magnitude)

    def set_fast_axis_angle(self, degrees: float) -> None:
        """Set a waveplate's fast-axis angle relative to the Jones basis."""
        self.fast_axis_degrees = degrees % 360

    def set_aperture(self, aperture: float) -> None:
        """Set the iris opening width in canvas pixels."""
        if not isfinite(aperture) or not 0 <= aperture <= self.IRIS_MAX_APERTURE:
            raise ValueError(
                f"Iris aperture must be from 0 to {self.IRIS_MAX_APERTURE:g}."
            )
        self.aperture = aperture

    def set_aom_order_powers(self, powers: dict[int, float]) -> None:
        """Set AOM order powers as percentages with no more than 100% total."""
        expected_orders = {0, 1, -1, 2, -2}
        if set(powers) != expected_orders or any(
            not isfinite(power) or not 0 <= power <= 100
            for power in powers.values()
        ):
            raise ValueError("AOM order powers must be percentages from 0 to 100.")
        if sum(powers.values()) > 100 + 1e-9:
            raise ValueError("AOM order powers cannot total more than 100%.")
        self.aom_order_powers = dict(powers)

    def set_aom_deflection(self, degrees: float) -> None:
        """Set the first-order AOM deflection angle."""
        if not isfinite(degrees) or not 0 <= degrees <= 45:
            raise ValueError("AOM deflection must be from 0 to 45 degrees.")
        self.aom_deflection_degrees = degrees

    def set_focal_length(self, focal_length: float) -> None:
        """Set a lens focal length in canvas pixels; its sign selects convergence."""
        if not isfinite(focal_length) or abs(focal_length) <= 1e-6:
            raise ValueError("Lens focal length must be finite and nonzero.")
        self.focal_length = focal_length

    def rotate(self, degrees: float = 15) -> None:
        """Turn this element by the requested number of degrees."""
        self.set_angle(self.angle_degrees + degrees)

    def set_angle(self, degrees: float) -> None:
        """Set an angle while keeping the element's snap point fixed."""
        offset_x, offset_y = self.snap_point_offset
        pivot_x, pivot_y = self.x + offset_x, self.y + offset_y
        self.angle_degrees = degrees % 360
        offset_x, offset_y = self.snap_point_offset
        self.x, self.y = pivot_x - offset_x, pivot_y - offset_y

    @property
    def snap_point_offset(self) -> tuple[float, float]:
        """Return the offset from the element center to its table snap point."""
        if self.kind != "Mirror":
            return (0.0, 0.0)
        angle = radians(self.angle_degrees)
        distance = self.MIRROR_REFLECTIVE_FACE_OFFSET
        return -distance * cos(angle), -distance * sin(angle)

    @staticmethod
    def snap_angle(degrees: float, step: float = 22.5) -> float:
        """Snap an angle to the nearest step."""
        degrees %= 360
        return (floor(degrees / step + 0.5) * step) % 360

    def _image(self) -> Image.Image:
        """Load and cache this component's image file."""
        if self.kind not in self._images:
            path = SPRITE_FOLDER / self.SPRITES[self.kind]
            if not path.is_file():
                raise FileNotFoundError(f"Optical element sprite not found: {path}")
            with Image.open(path) as image:
                self._images[self.kind] = image.convert("RGBA")
        return self._images[self.kind]

    def _visible_bounds(self) -> tuple[float, float, float, float]:
        """Return the visible sprite bounds relative to its center."""
        image = self._image()
        bounds = image.getchannel("A").getbbox()
        if bounds is None:
            raise ValueError(f"Optical element sprite is empty: {self.kind}")
        left, top, right, bottom = bounds
        return (
            left - image.width / 2,
            top - image.height / 2,
            right - image.width / 2,
            bottom - image.height / 2,
        )

    def contains_point(self, x: float, y: float, padding: float = 6) -> bool:
        """Return whether a point is inside the rotated sprite's bounding box."""
        angle = radians(self.angle_degrees)
        dx, dy = x - self.x, y - self.y
        local_x = dx * cos(angle) + dy * sin(angle)
        local_y = -dx * sin(angle) + dy * cos(angle)
        left, top, right, bottom = self._visible_bounds()
        return (
            left - padding <= local_x <= right + padding
            and top - padding <= local_y <= bottom + padding
        )

    def center_in_rectangle(
        self, left: float, top: float, right: float, bottom: float
    ) -> bool:
        """Return whether this element's center is inside the selection box."""
        return left <= self.x <= right and top <= self.y <= bottom

    def rotation_handle_position(self) -> tuple[float, float]:
        """Return the canvas position of the rotation handle above the sprite."""
        _, top, _, bottom = self._visible_bounds()
        distance = max(abs(top), abs(bottom)) + 20
        angle = radians(self.angle_degrees)
        return (
            self.x + distance * sin(angle),
            self.y - distance * cos(angle),
        )

    def rotation_handle_contains(
        self, x: float, y: float, zoom: float = 1
    ) -> bool:
        """Return whether a canvas point is on the rotation handle."""
        handle_x, handle_y = self.rotation_handle_position()
        radius = 11 / zoom
        return (x - handle_x) ** 2 + (y - handle_y) ** 2 <= radius**2

    def draw(
        self,
        canvas: Canvas,
        selected: bool = False,
        scale: float = 1,
        hovered: bool = False,
        tag: str = "element",
        zoom: float = 1,
        view_offset: tuple[float, float] = (0, 0),
        view_origin_x: float = 0,
    ) -> None:
        """Display this component's rotated sprite on a Tkinter canvas."""
        visual_scale = scale * zoom
        offset_x, offset_y = view_offset

        def to_canvas(x: float, y: float) -> tuple[float, float]:
            return (
                view_origin_x + (x - view_origin_x) * zoom + offset_x,
                y * zoom + offset_y,
            )

        if self.kind == "Iris":
            angle = radians(self.angle_degrees)
            axis = (-sin(angle), cos(angle))
            half_length = self.IRIS_HALF_LENGTH * visual_scale
            half_aperture = (
                min(self.aperture, self.IRIS_HALF_LENGTH * 2) * visual_scale / 2
            )
            for start, end in (
                (-half_length, -half_aperture),
                (half_aperture, half_length),
            ):
                if end <= start:
                    continue
                start_world = (
                    self.x + axis[0] * start,
                    self.y + axis[1] * start,
                )
                end_world = (
                    self.x + axis[0] * end,
                    self.y + axis[1] * end,
                )
                start_point = to_canvas(*start_world)
                end_point = to_canvas(*end_world)
                if hovered:
                    canvas.create_line(
                        *start_point,
                        *end_point,
                        fill="#ffffff",
                        width=8 * visual_scale,
                        capstyle="butt",
                        tags=(tag,),
                    )
                canvas.create_line(
                    *start_point,
                    *end_point,
                    fill="#111111",
                    width=4 * visual_scale,
                    capstyle="butt",
                    tags=(tag,),
                )
        else:
            cache_key = (self.kind, self.angle_degrees, visual_scale, hovered)
            if cache_key not in self._display_images:
                sprite = self._image().rotate(
                    -self.angle_degrees,
                    expand=True,
                    resample=Image.Resampling.BICUBIC,
                )
                if visual_scale != 1:
                    new_size = (
                        max(1, round(sprite.width * visual_scale)),
                        max(1, round(sprite.height * visual_scale)),
                    )
                    sprite = sprite.resize(new_size, Image.Resampling.LANCZOS)
                if hovered:
                    sprite = self._add_hover_highlight(sprite)
                self._display_images[cache_key] = ImageTk.PhotoImage(
                    sprite, master=canvas
                )

            canvas.create_image(
                *to_canvas(self.x, self.y),
                image=self._display_images[cache_key],
                tags=(tag,),
            )

        if selected:
            _, top, _, bottom = self._visible_bounds()
            angle = radians(self.angle_degrees)
            start_distance = max(abs(top), abs(bottom)) + 4
            start_x, start_y = to_canvas(
                self.x + start_distance * sin(angle),
                self.y - start_distance * cos(angle),
            )
            handle_x, handle_y = to_canvas(*self.rotation_handle_position())
            canvas.create_line(
                start_x,
                start_y,
                handle_x,
                handle_y,
                fill="#1565c0",
                width=1.5,
                tags=(tag, "rotation_handle"),
            )
            canvas.create_oval(
                handle_x - 7,
                handle_y - 7,
                handle_x + 7,
                handle_y + 7,
                fill="#ffffff",
                outline="#1565c0",
                width=2,
                tags=(tag, "rotation_handle"),
            )

    @staticmethod
    def _add_hover_highlight(sprite: Image.Image) -> Image.Image:
        """Add a bright, softly blurred white edge to a hovered sprite."""
        padding = 4
        size = (sprite.width + padding * 2, sprite.height + padding * 2)
        expanded = Image.new("RGBA", size, (0, 0, 0, 0))
        expanded.alpha_composite(sprite, (padding, padding))

        original_alpha = expanded.getchannel("A")
        outer_alpha = original_alpha.filter(ImageFilter.MaxFilter(5))
        outline_alpha = ImageChops.subtract(outer_alpha, original_alpha)
        outline_alpha = outline_alpha.point(lambda alpha: round(alpha * 0.9))
        outline_alpha = outline_alpha.filter(ImageFilter.GaussianBlur(0.8))
        highlight = Image.new("RGBA", size, "#ffffff")
        highlight.putalpha(outline_alpha)
        highlight.alpha_composite(expanded)
        return highlight
