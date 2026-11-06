"""A small Tkinter optical-table layout editor."""

from __future__ import annotations

import tkinter as tk
from math import atan2, degrees, floor, isfinite
from tkinter import messagebox, ttk

from beam_renderer import BeamRenderer, beam_bounds, combine_overlapping_beams
from laser_simulation import (
    trace_laser_beams_with_power,
)
from optical_element import JonesVector, OpticalElement
from view_transform import TableViewTransform


class OpticalTableApp:
    HOLE_SPACING = 35
    PALETTE_WIDTH = 100
    TABLE_LEFT = 110
    TABLE_HOLE_LEFT = TABLE_LEFT + 26
    TABLE_HOLE_TOP = 26
    CTRL_MASK = 0x0004
    MIN_ZOOM = 0.5
    MAX_ZOOM = 4.0
    ZOOM_STEP = 1.2
    PALETTE_ITEM_TOP = 64
    PALETTE_ITEM_HEIGHT = 40
    PALETTE_ITEM_SPACING = 44

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Optical Table Layout")
        self.root.minsize(800, 520)
        self.root.geometry("1100x720")

        self.elements: list[OpticalElement] = []
        self.selected: OpticalElement | None = None
        self.selected_elements: list[OpticalElement] = []
        self._hovered: OpticalElement | None = None
        self._moving: OpticalElement | None = None
        self._move_press_position = (0.0, 0.0)
        self._movement_started = False
        self._move_offset = (0.0, 0.0)
        self._group_origins: dict[OpticalElement, tuple[float, float]] = {}
        self._group_anchor: OpticalElement | None = None
        self._group_anchor_was_snapped = False
        self._group_snap_states: dict[OpticalElement, bool] = {}
        self._selection_box_start: tuple[float, float] | None = None
        self._rotating: OpticalElement | None = None
        self._rotation_start_angle = 0.0
        self._rotation_start_pointer_angle = 0.0
        self._rotation_pivot = (0.0, 0.0)
        self._palette_elements: dict[str, OpticalElement] = {}
        self._palette_drag_element: OpticalElement | None = None
        self._palette_drag_origin = (0.0, 0.0)
        self.view_transform = TableViewTransform(self.TABLE_LEFT)
        self._copied_elements: list[
            tuple[
                str,
                float,
                float,
                float,
                float,
                JonesVector,
                float,
                float,
                float,
                dict[int, float],
                float,
            ]
        ] = []
        self._palette_elements = {
            kind: self._new_palette_element(kind, index)
            for index, kind in enumerate(OpticalElement.SPRITES)
        }

        self._build_ui()
        self.root.bind_all("<B1-Motion>", self._on_global_drag, add="+")
        self.root.bind_all("<ButtonRelease-1>", self._on_global_release, add="+")
        self.root.bind_all("<Control-c>", self._copy_selected)
        self.root.bind_all("<Control-v>", self._paste_selected)
        self.root.bind("<KeyPress-r>", lambda _event: self.rotate_selected())
        self.root.bind("<KeyPress-R>", lambda _event: self.rotate_selected())
        self.root.bind("<Delete>", lambda _event: self.delete_selected())

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=10)
        container.pack(fill="both", expand=True)

        workspace = ttk.Frame(container)
        workspace.pack(fill="both", expand=True)

        toolbar = ttk.Frame(workspace)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Button(toolbar, text="−", width=3, command=self.zoom_out).pack(
            side="left"
        )
        ttk.Button(toolbar, text="+", width=3, command=self.zoom_in).pack(
            side="left", padx=(2, 4)
        )
        self.zoom_value = tk.StringVar(value="100%")
        ttk.Button(toolbar, text="Reset zoom", command=self.reset_zoom).pack(
            side="left", padx=(0, 4)
        )
        ttk.Label(toolbar, textvariable=self.zoom_value, width=5).pack(
            side="left", padx=(0, 10)
        )
        self.delete_button = ttk.Button(
            toolbar, text="Delete", command=self.delete_selected, state="disabled"
        )
        self.delete_button.pack(side="left", padx=(0, 10))
        self.angle_value = tk.StringVar()
        ttk.Label(toolbar, text="Reflect %:").pack(side="left")
        self.reflectivity_value = tk.StringVar()
        self.reflectivity_entry = ttk.Entry(
            toolbar, textvariable=self.reflectivity_value, width=6, state="disabled"
        )
        self.reflectivity_entry.pack(side="left", padx=(4, 3))
        self.reflectivity_entry.bind("<Return>", self._apply_reflectivity_entry)
        self.reflectivity_button = ttk.Button(
            toolbar,
            text="Apply",
            command=self.apply_reflectivity,
            state="disabled",
        )
        self.reflectivity_button.pack(side="left", padx=(0, 10))
        ttk.Label(toolbar, text="Jones (Ex; Ey):").pack(side="left")
        self.polarization_value = tk.StringVar()
        self.polarization_entry = ttk.Entry(
            toolbar,
            textvariable=self.polarization_value,
            width=18,
            state="disabled",
        )
        self.polarization_entry.pack(side="left", padx=(4, 3))
        self.polarization_entry.bind("<Return>", self._apply_polarization_entry)
        self.polarization_button = ttk.Button(
            toolbar,
            text="Apply",
            command=self.apply_polarization,
            state="disabled",
        )
        self.polarization_button.pack(side="left", padx=(0, 10))
        ttk.Label(toolbar, text="Fast axis°:").pack(side="left")
        self.fast_axis_value = tk.StringVar()
        self.fast_axis_entry = ttk.Entry(
            toolbar,
            textvariable=self.fast_axis_value,
            width=7,
            state="disabled",
        )
        self.fast_axis_entry.pack(side="left", padx=(4, 3))
        self.fast_axis_entry.bind("<Return>", self._apply_fast_axis_entry)
        self.fast_axis_button = ttk.Button(
            toolbar,
            text="Apply",
            command=self.apply_fast_axis,
            state="disabled",
        )
        self.fast_axis_button.pack(side="left", padx=(0, 10))
        self.selection_label = ttk.Label(toolbar, text="No element selected")
        self.selection_label.pack(side="left")

        self.canvas = tk.Canvas(
            workspace,
            background="#d4d8da",
            highlightthickness=1,
            highlightbackground="#899397",
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._draw_table)
        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_mousewheel, add="+")
        self.element_controls = ttk.Frame(self.canvas, padding=3)
        angle_controls = ttk.Frame(self.element_controls)
        angle_controls.pack(anchor="w")
        ttk.Label(angle_controls, text="Angle").pack(side="left")
        self.angle_entry = ttk.Entry(
            angle_controls, textvariable=self.angle_value, width=6, state="disabled"
        )
        self.angle_entry.pack(side="left", padx=(4, 3))
        self.angle_entry.bind("<Return>", self._apply_typed_angle)
        self.angle_button = ttk.Button(
            angle_controls,
            text="Set",
            width=4,
            command=self.apply_typed_angle,
            state="disabled",
        )
        self.angle_button.pack(side="left")

        self.aperture_controls = ttk.Frame(self.element_controls)
        ttk.Label(self.aperture_controls, text="Gap").pack(side="left")
        self.aperture_value = tk.DoubleVar(value=16)
        self.aperture_scale = ttk.Scale(
            self.aperture_controls,
            from_=0,
            to=OpticalElement.IRIS_MAX_APERTURE,
            variable=self.aperture_value,
            command=self._on_aperture_changed,
            state="disabled",
            length=76,
        )
        self.aperture_scale.pack(side="left", padx=3)
        self.aperture_label_value = tk.StringVar(value="16px")
        ttk.Label(
            self.aperture_controls, textvariable=self.aperture_label_value, width=4
        ).pack(side="left")
        self.aperture_controls.pack(anchor="w", pady=(2, 0))
        self.aperture_controls.pack_forget()
        self.aom_controls = ttk.Frame(self.element_controls)
        deflection_controls = ttk.Frame(self.aom_controls)
        deflection_controls.pack(anchor="w")
        ttk.Label(deflection_controls, text="1st order°").pack(side="left")
        self.aom_deflection_value = tk.StringVar()
        self.aom_deflection_entry = ttk.Entry(
            deflection_controls,
            textvariable=self.aom_deflection_value,
            width=5,
        )
        self.aom_deflection_entry.pack(side="left", padx=(3, 2))
        self.aom_deflection_entry.bind("<Return>", self._apply_aom_deflection_entry)
        ttk.Button(
            deflection_controls,
            text="Set",
            width=4,
            command=self.apply_aom_deflection,
        ).pack(side="left")
        order_controls = ttk.Frame(self.aom_controls)
        order_controls.pack(anchor="w", pady=(2, 0))
        ttk.Label(order_controls, text="0,+1,-1,+2,-2 %").pack(side="left")
        self.aom_order_powers_value = tk.StringVar()
        self.aom_order_powers_entry = ttk.Entry(
            order_controls,
            textvariable=self.aom_order_powers_value,
            width=24,
        )
        self.aom_order_powers_entry.pack(side="left", padx=(3, 2))
        self.aom_order_powers_entry.bind(
            "<Return>", self._apply_aom_order_powers_entry
        )
        ttk.Button(
            order_controls,
            text="Set",
            width=4,
            command=self.apply_aom_order_powers,
        ).pack(side="left")
        self.aom_controls.pack(anchor="w", pady=(2, 0))
        self.aom_controls.pack_forget()
        self.lens_controls = ttk.Frame(self.element_controls)
        ttk.Label(self.lens_controls, text="Focal length px").pack(side="left")
        self.lens_focal_length_value = tk.StringVar()
        self.lens_focal_length_entry = ttk.Entry(
            self.lens_controls,
            textvariable=self.lens_focal_length_value,
            width=7,
        )
        self.lens_focal_length_entry.pack(side="left", padx=(3, 2))
        self.lens_focal_length_entry.bind(
            "<Return>", self._apply_lens_focal_length_entry
        )
        ttk.Button(
            self.lens_controls,
            text="Set",
            width=4,
            command=self.apply_lens_focal_length,
        ).pack(side="left")
        self.lens_controls.pack(anchor="w", pady=(2, 0))
        self.lens_controls.pack_forget()
        self.element_controls_window = self.canvas.create_window(
            0,
            0,
            window=self.element_controls,
            anchor="w",
            state="hidden",
            tags=("element_control",),
        )
        self.root.bind_class(
            "RotationHandlePriority", "<Button-1>", self._on_control_press
        )
        self._add_rotation_priority_bindtag(self.element_controls)
        self.rotation_handle_overlay = tk.Canvas(
            self.canvas,
            width=24,
            height=24,
            background="#c6cbcd",
            highlightthickness=0,
            cursor="hand2",
        )
        self.rotation_handle_overlay.create_oval(
            3,
            3,
            21,
            21,
            fill="#ffffff",
            outline="#1565c0",
            width=2,
        )
        self.rotation_handle_overlay.bind(
            "<Button-1>", self._on_control_press
        )
        self.rotation_handle_window = self.canvas.create_window(
            0,
            0,
            window=self.rotation_handle_overlay,
            state="hidden",
            tags=("rotation_handle_overlay",),
        )

        ttk.Label(
            workspace,
            text="Drag optics to place or move; drag empty space to select a group. Hold Ctrl to move freely; use the mouse wheel or +/− to zoom, then rotate with the handle or nearby angle control.",
        ).pack(anchor="w", pady=(6, 0))

    def _on_global_drag(self, event: tk.Event) -> None:
        if (
            self._palette_drag_element is None
            and self._moving is None
            and self._rotating is None
            and self._selection_box_start is None
        ):
            return
        x, y = self._canvas_coordinates(event.x_root, event.y_root)
        if self._selection_box_start is not None:
            self._draw_selection_box(x, y)
        elif self._palette_drag_element is not None:
            self._set_dragged_position(
                self._palette_drag_element,
                x,
                y,
                self._control_is_held(event),
                self._move_offset,
            )
            self._draw_palette()
            self._draw_elements()
        elif self._rotating is not None:
            self._rotate_to_pointer(x, y, self._control_is_held(event))
        elif self._moving is not None:
            if (x, y) != self._move_press_position:
                self._movement_started = True
            if self._movement_started:
                self._move_group(x, y, self._control_is_held(event))
                self._draw_elements()

    def _on_global_release(self, event: tk.Event) -> None:
        if self._palette_drag_element is not None:
            position = self._canvas_position(event.x_root, event.y_root)
            element = self._palette_drag_element
            kind = element.kind
            if position is not None and self._is_table_position(*position):
                self._set_dragged_position(
                    element,
                    position[0],
                    position[1],
                    self._control_is_held(event),
                    self._move_offset,
                )
                self.elements.append(element)
                palette_index = list(OpticalElement.SPRITES).index(kind)
                self._palette_elements[kind] = self._new_palette_element(
                    kind, palette_index
                )
                self._palette_drag_element = None
                self._draw_palette()
                self._select(element)
            else:
                element.x, element.y = self._palette_drag_origin
                element.snapped_to_hole = False
                self._palette_drag_element = None
                self._set_hovered(None)
                self._draw_palette()
                self._draw_elements()
            return
        if self._selection_box_start is not None:
            position = self._canvas_coordinates(event.x_root, event.y_root)
            self.canvas.delete("selection_box")
            left, right = sorted((self._selection_box_start[0], position[0]))
            top, bottom = sorted((self._selection_box_start[1], position[1]))
            group = [
                element
                for element in self.elements
                if element.center_in_rectangle(left, top, right, bottom)
            ]
            self._selection_box_start = None
            self._set_selection(group)
            return
        was_moving = self._moving
        was_rotating = self._rotating
        if was_rotating is not None:
            x, y = self._canvas_coordinates(event.x_root, event.y_root)
            self._rotate_to_pointer(x, y, self._control_is_held(event))
        self._rotating = None
        if was_rotating is not None:
            self._draw_elements()
        if was_moving:
            position = self._canvas_coordinates(event.x_root, event.y_root)
            if position != self._move_press_position:
                self._movement_started = True
            if self._movement_started:
                self._move_group(
                    position[0], position[1], self._control_is_held(event)
                )
            self._moving = None
            self._movement_started = False
            self._group_origins.clear()
            self._group_anchor = None
            position = self._canvas_position(event.x_root, event.y_root)
            if position is None:
                self._set_hovered(None)
            else:
                self._set_hovered(self._element_at(*position))
            self._draw_elements()

    def _canvas_coordinates(self, screen_x: int, screen_y: int) -> tuple[float, float]:
        left, top = self.canvas.winfo_rootx(), self.canvas.winfo_rooty()
        return self._canvas_to_world(
            self.canvas.canvasx(screen_x - left),
            self.canvas.canvasy(screen_y - top),
        )

    def _canvas_to_world(self, x: float, y: float) -> tuple[float, float]:
        if x < self.PALETTE_WIDTH:
            return x, y
        return self._screen_to_world(x, y)

    @property
    def zoom_factor(self) -> float:
        return self.view_transform.zoom

    @property
    def view_offset(self) -> tuple[float, float]:
        return self.view_transform.offset_x, self.view_transform.offset_y

    def _screen_to_world(self, x: float, y: float) -> tuple[float, float]:
        return self.view_transform.screen_to_world(x, y)

    def _world_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return self.view_transform.world_to_screen(x, y)

    def _on_mousewheel(self, event: tk.Event) -> str | None:
        left, top = self.canvas.winfo_rootx(), self.canvas.winfo_rooty()
        x, y = event.x_root - left, event.y_root - top
        if not (self.TABLE_LEFT <= x < self.canvas.winfo_width() and 0 <= y < self.canvas.winfo_height()):
            return None
        if getattr(event, "num", None) == 4:
            factor = self.ZOOM_STEP
        elif getattr(event, "num", None) == 5:
            factor = 1 / self.ZOOM_STEP
        else:
            factor = self.ZOOM_STEP if event.delta > 0 else 1 / self.ZOOM_STEP
        self._zoom_at(x, y, factor)
        return "break"

    def _zoom_at(self, x: float, y: float, factor: float) -> None:
        if not self.view_transform.zoom_at(
            x, y, factor, self.MIN_ZOOM, self.MAX_ZOOM
        ):
            return
        self.zoom_value.set(f"{self.zoom_factor:.0%}")
        self._draw_table()

    def zoom_in(self) -> None:
        self._zoom_at(
            self.TABLE_LEFT + (self.canvas.winfo_width() - self.TABLE_LEFT) / 2,
            self.canvas.winfo_height() / 2,
            self.ZOOM_STEP,
        )

    def zoom_out(self) -> None:
        self._zoom_at(
            self.TABLE_LEFT + (self.canvas.winfo_width() - self.TABLE_LEFT) / 2,
            self.canvas.winfo_height() / 2,
            1 / self.ZOOM_STEP,
        )

    def reset_zoom(self) -> None:
        self.view_transform.reset()
        self.zoom_value.set("100%")
        self._draw_table()

    @classmethod
    def snap_to_hole(cls, x: float, y: float) -> tuple[float, float]:
        """Return the nearest optical-table hole center to a canvas point."""
        snapped_x = cls.TABLE_HOLE_LEFT + cls.HOLE_SPACING * floor(
            (x - cls.TABLE_HOLE_LEFT) / cls.HOLE_SPACING + 0.5
        )
        snapped_y = cls.TABLE_HOLE_TOP + cls.HOLE_SPACING * floor(
            (y - cls.TABLE_HOLE_TOP) / cls.HOLE_SPACING + 0.5
        )
        return snapped_x, snapped_y

    @classmethod
    def snap_element_position(
        cls, element: OpticalElement, x: float, y: float
    ) -> tuple[float, float]:
        """Snap an element by its center, or its reflective face for mirrors."""
        offset_x, offset_y = element.snap_point_offset
        snapped_x, snapped_y = cls.snap_to_hole(x + offset_x, y + offset_y)
        return snapped_x - offset_x, snapped_y - offset_y

    @classmethod
    def _set_dragged_position(
        cls,
        element: OpticalElement,
        pointer_x: float,
        pointer_y: float,
        control_held: bool,
        offset: tuple[float, float],
    ) -> None:
        element.x = pointer_x - offset[0]
        element.y = pointer_y - offset[1]
        if not control_held:
            element.x, element.y = cls.snap_element_position(
                element, element.x, element.y
            )
            element.snapped_to_hole = True
        else:
            element.snapped_to_hole = False

    def _move_group(self, pointer_x: float, pointer_y: float, free: bool) -> None:
        if self._moving is None or self._group_anchor is None:
            return

        grabbed_origin = self._group_origins[self._moving]
        grabbed_position = (
            pointer_x - self._move_offset[0],
            pointer_y - self._move_offset[1],
        )
        delta_x = grabbed_position[0] - grabbed_origin[0]
        delta_y = grabbed_position[1] - grabbed_origin[1]
        anchor_origin = self._group_origins[self._group_anchor]
        anchor_target = (anchor_origin[0] + delta_x, anchor_origin[1] + delta_y)

        if free:
            group_delta = (delta_x, delta_y)
        else:
            snapped_anchor = self.snap_element_position(
                self._group_anchor, *anchor_target
            )
            group_delta = (
                snapped_anchor[0] - anchor_origin[0],
                snapped_anchor[1] - anchor_origin[1],
            )

        for element, (origin_x, origin_y) in self._group_origins.items():
            element.x = origin_x + group_delta[0]
            element.y = origin_y + group_delta[1]
            if free:
                element.snapped_to_hole = False
            elif self._group_anchor_was_snapped:
                element.snapped_to_hole = self._group_snap_states[element]
            else:
                element.snapped_to_hole = element is self._moving

    def _control_is_held(self, event: tk.Event) -> bool:
        return bool(event.state & self.CTRL_MASK)

    def _canvas_position(self, screen_x: int, screen_y: int) -> tuple[float, float] | None:
        left, top = self.canvas.winfo_rootx(), self.canvas.winfo_rooty()
        canvas_x, canvas_y = screen_x - left, screen_y - top
        if 0 <= canvas_x < self.canvas.winfo_width() and 0 <= canvas_y < self.canvas.winfo_height():
            return self._canvas_to_world(canvas_x, canvas_y)
        return None

    def _on_canvas_press(self, event: tk.Event) -> None:
        canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        palette_element = self._palette_element_at(canvas_x, canvas_y)
        if palette_element is not None:
            self._palette_drag_element = palette_element
            self._palette_drag_origin = (palette_element.x, palette_element.y)
            self._move_offset = (
                (canvas_x - palette_element.x) / self.zoom_factor,
                (canvas_y - palette_element.y) / self.zoom_factor,
            )
            x, y = self._canvas_to_world(canvas_x, canvas_y)
            self._set_dragged_position(
                palette_element,
                x,
                y,
                self._control_is_held(event),
                self._move_offset,
            )
            self._set_hovered(palette_element)
            self._draw_palette()
            self._draw_elements()
            return

        x, y = self._canvas_to_world(canvas_x, canvas_y)
        if (
            len(self.selected_elements) == 1
            and self.selected is not None
            and self.selected.rotation_handle_contains(x, y, self.zoom_factor)
        ):
            self._start_rotation(self.selected, x, y)
            return

        hit = self._element_at(x, y)
        if hit is not None:
            self._raise_element(hit)
            if hit not in self.selected_elements:
                self._set_selection([hit])
            self._moving = hit
            self._move_press_position = (x, y)
            self._movement_started = False
            self._move_offset = (x - hit.x, y - hit.y)
            self._group_origins = {
                element: (element.x, element.y)
                for element in self.selected_elements
            }
            snapped_elements = [
                element
                for element in self.selected_elements
                if element.snapped_to_hole
            ]
            self._group_anchor = snapped_elements[0] if snapped_elements else hit
            self._group_anchor_was_snapped = bool(snapped_elements)
            self._group_snap_states = {
                element: element.snapped_to_hole
                for element in self.selected_elements
            }
            self._set_hovered(hit)
            self._draw_elements()
        elif self._is_table_position(x, y):
            self._selection_box_start = (x, y)
            self._draw_selection_box(x, y)
        else:
            self._set_hovered(None)

    def _add_rotation_priority_bindtag(self, widget: tk.Misc) -> None:
        bindtags = widget.bindtags()
        if "RotationHandlePriority" not in bindtags:
            widget.bindtags(("RotationHandlePriority", *bindtags))
        for child in widget.winfo_children():
            self._add_rotation_priority_bindtag(child)

    def _on_control_press(self, event: tk.Event) -> str | None:
        if self.selected is None or len(self.selected_elements) != 1:
            return None
        x, y = self._canvas_coordinates(event.x_root, event.y_root)
        if not self.selected.rotation_handle_contains(x, y, self.zoom_factor):
            return None
        self._start_rotation(self.selected, x, y)
        return "break"

    def _start_rotation(
        self, element: OpticalElement, x: float, y: float
    ) -> None:
        self._raise_element(element)
        self._rotating = element
        self._moving = None
        self._set_hovered(element)
        self._rotation_start_angle = element.angle_degrees
        self._rotation_pivot = (
            element.x + element.snap_point_offset[0],
            element.y + element.snap_point_offset[1],
        )
        self._rotation_start_pointer_angle = degrees(
            atan2(
                y - self._rotation_pivot[1],
                x - self._rotation_pivot[0],
            )
        )

    def _raise_element(self, element: OpticalElement) -> None:
        """Move a clicked element to the top of the canvas stacking order."""
        if self.elements[-1] is not element:
            self.elements.remove(element)
            self.elements.append(element)

    def _rotate_to_pointer(self, x: float, y: float, free: bool = False) -> None:
        if self._rotating is None:
            return
        pointer_angle = degrees(
            atan2(
                y - self._rotation_pivot[1],
                x - self._rotation_pivot[0],
            )
        )
        pointer_change = (
            pointer_angle - self._rotation_start_pointer_angle + 180
        ) % 360 - 180
        angle = self._rotation_start_angle + pointer_change
        if free:
            self._rotating.set_angle(angle)
        else:
            self._rotating.set_angle(OpticalElement.snap_angle(angle))
        self._update_selection_display()
        self._draw_elements()

    def _on_canvas_motion(self, event: tk.Event) -> None:
        if (
            self._palette_drag_element is None
            and self._moving is None
            and self._rotating is None
            and self._selection_box_start is None
        ):
            canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
            x, y = self._canvas_to_world(canvas_x, canvas_y)
            self._set_hovered(
                self._palette_element_at(canvas_x, canvas_y) or self._element_at(x, y)
            )

    def _on_canvas_leave(self, _event: tk.Event) -> None:
        if (
            self._palette_drag_element is None
            and self._moving is None
            and self._rotating is None
            and self._selection_box_start is None
        ):
            self._set_hovered(None)

    def _palette_element_at(self, x: float, y: float) -> OpticalElement | None:
        if not (0 <= x < self.PALETTE_WIDTH):
            return None
        for index, kind in enumerate(OpticalElement.SPRITES):
            top = self.PALETTE_ITEM_TOP + index * self.PALETTE_ITEM_SPACING
            if top <= y < top + self.PALETTE_ITEM_HEIGHT:
                return self._palette_elements[kind]
        return None

    def _new_palette_element(self, kind: str, index: int) -> OpticalElement:
        return OpticalElement(
            kind,
            self.PALETTE_WIDTH / 2,
            self.PALETTE_ITEM_TOP + index * self.PALETTE_ITEM_SPACING
            + self.PALETTE_ITEM_HEIGHT / 2,
        )

    def _is_table_position(self, x: float, y: float) -> bool:
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        left, top = self._canvas_to_world(self.TABLE_LEFT, 10)
        right, bottom = self._canvas_to_world(width - 10, height - 10)
        return (
            left <= x < right and top <= y < bottom
        )

    def _element_at(self, x: float, y: float) -> OpticalElement | None:
        return next(
            (
                element
                for element in reversed(self.elements)
                if element.contains_point(x, y, padding=6 / self.zoom_factor)
            ),
            None,
        )

    def _set_hovered(self, element: OpticalElement | None) -> None:
        if self._hovered is element:
            return
        self._hovered = element
        self._draw_palette()
        self._draw_elements()

    def _draw_selection_box(self, x: float, y: float) -> None:
        if self._selection_box_start is None:
            return
        start = self._world_to_canvas(*self._selection_box_start)
        end = self._world_to_canvas(x, y)
        self.canvas.delete("selection_box")
        self.canvas.create_rectangle(
            *start,
            *end,
            fill="#7db9e8",
            stipple="gray25",
            outline="#2878b8",
            tags=("selection_box",),
        )

    def _draw_table(self, _event: tk.Event | None = None) -> None:
        self.canvas.delete("table")
        self.canvas.delete("palette")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.zoom_factor
        if width <= 1 or height <= 1:
            return
        table_left, table_top = self._world_to_canvas(self.TABLE_LEFT, 10)
        table_right, table_bottom = self._world_to_canvas(width - 10, height - 10)
        self.canvas.create_rectangle(
            table_left,
            table_top,
            table_right,
            table_bottom,
            fill="#c6cbcd",
            outline="#929a9d",
            width=max(1, 2 * zoom),
            tags=("table",),
        )

        visible_left, visible_top = self._screen_to_world(self.TABLE_LEFT, 0)
        visible_right, visible_bottom = self._screen_to_world(width, height)
        first_column = floor(
            (visible_left - self.TABLE_HOLE_LEFT) / self.HOLE_SPACING
        )
        last_column = floor(
            (visible_right - self.TABLE_HOLE_LEFT) / self.HOLE_SPACING
        )
        first_row = floor((visible_top - self.TABLE_HOLE_TOP) / self.HOLE_SPACING)
        last_row = floor((visible_bottom - self.TABLE_HOLE_TOP) / self.HOLE_SPACING)
        hole_radius = max(1, 3 * zoom)
        inner_radius = max(0.5, zoom)
        for column in range(first_column, last_column + 1):
            x, _ = self._world_to_canvas(
                self.TABLE_HOLE_LEFT + column * self.HOLE_SPACING, 0
            )
            for row in range(first_row, last_row + 1):
                _, y = self._world_to_canvas(
                    0, self.TABLE_HOLE_TOP + row * self.HOLE_SPACING
                )
                self.canvas.create_oval(
                    x - hole_radius,
                    y - hole_radius,
                    x + hole_radius,
                    y + hole_radius,
                    fill="#626b6f",
                    outline="#596165",
                    tags=("table",),
                )
                self.canvas.create_oval(
                    x - inner_radius,
                    y - inner_radius,
                    x + inner_radius,
                    y + inner_radius,
                    fill="#e0e3e4",
                    outline="",
                    tags=("table",),
                )
        self._draw_palette()
        self._draw_elements()

    def _draw_palette(self) -> None:
        self.canvas.delete("palette")
        self.canvas.create_rectangle(
            0,
            0,
            self.PALETTE_WIDTH,
            self.canvas.winfo_height(),
            fill="#f3f5f6",
            outline="",
            tags=("palette",),
        )
        self.canvas.create_text(
            12,
            22,
            text="Elements",
            anchor="w",
            font=("", 13, "bold"),
            fill="#263238",
            tags=("palette",),
        )
        self.canvas.create_text(
            12,
            46,
            text="Drag to place",
            anchor="w",
            font=("", 9),
            fill="#52616a",
            tags=("palette",),
        )
        self.canvas.create_line(
            self.PALETTE_WIDTH - 1,
            0,
            self.PALETTE_WIDTH - 1,
            self.canvas.winfo_height(),
            fill="#aeb8bd",
            tags=("palette",),
        )
        for index, (kind, element) in enumerate(self._palette_elements.items()):
            if element is self._palette_drag_element:
                continue
            top = self.PALETTE_ITEM_TOP + index * self.PALETTE_ITEM_SPACING
            self.canvas.create_rectangle(
                10,
                top,
                self.PALETTE_WIDTH - 10,
                top + self.PALETTE_ITEM_HEIGHT,
                fill="#ffffff",
                outline="#d1d9dd",
                tags=("palette",),
            )
            element.draw(
                self.canvas,
                scale=0.5,
                hovered=element is self._hovered,
                tag="palette",
            )

    def _draw_elements(self) -> None:
        self.canvas.delete("element")
        self.canvas.delete("beam")
        self.canvas.delete("beam_inside_optic")
        self.canvas.delete("palette_tooltip")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.zoom_factor
        view_offset = self.view_offset
        beam_segments = []
        if width > 1 and height > 1:
            bounds = beam_bounds(
                self._screen_to_world,
                self.TABLE_LEFT,
                width,
                height,
            )
            beam_segments = combine_overlapping_beams(
                trace_laser_beams_with_power(self.elements, bounds)
            )
            BeamRenderer.draw_segments(
                self.canvas,
                beam_segments,
                self._world_to_canvas,
                zoom,
                self._beam_color,
            )
        visible_elements = list(self.elements)
        if (
            self._palette_drag_element is not None
            and self._palette_drag_element not in visible_elements
        ):
            visible_elements.append(self._palette_drag_element)
        for element in visible_elements:
            is_dragged = element is self._moving or element is self._palette_drag_element
            scale = 1.12 if is_dragged else 1
            in_table = element in self.elements or (
                element is self._palette_drag_element and element.x >= self.TABLE_LEFT
            )
            element.draw(
                self.canvas,
                selected=(
                    len(self.selected_elements) == 1 and element is self.selected
                ),
                scale=scale,
                zoom=zoom if in_table else 1,
                view_offset=view_offset if in_table else (0, 0),
                view_origin_x=self.TABLE_LEFT,
                hovered=(
                    element is self._hovered
                    or element is self._palette_drag_element
                    or (
                        len(self.selected_elements) > 1
                        and element in self.selected_elements
                    )
                ),
            )
        BeamRenderer.draw_inside_optics(
            self.canvas,
            self.elements,
            beam_segments,
            self._world_to_canvas,
            zoom,
            self._beam_color,
        )
        if (
            self._palette_drag_element is None
            and self._hovered in self._palette_elements.values()
        ):
            kind = self._hovered.kind
            label_left = self.PALETTE_WIDTH + 8
            label_top = self._hovered.y - 12
            label_width = len(kind) * 7 + 12
            self.canvas.create_rectangle(
                label_left,
                label_top,
                label_left + label_width,
                label_top + 24,
                fill="#ffffff",
                outline="#aeb8bd",
                tags=("palette_tooltip",),
            )
            self.canvas.create_text(
                label_left + 6,
                self._hovered.y,
                text=kind,
                anchor="w",
                font=("", 10),
                fill="#263238",
                tags=("palette_tooltip",),
            )
        if hasattr(self, "element_controls_window"):
            if self.selected is not None and len(self.selected_elements) == 1:
                if self.selected.kind == "Iris":
                    self.aperture_controls.pack(anchor="w", pady=(2, 0))
                else:
                    self.aperture_controls.pack_forget()
                if hasattr(self, "aom_controls"):
                    if self.selected.kind == "Acousto-optic modulator":
                        self.aom_controls.pack(anchor="w", pady=(2, 0))
                    else:
                        self.aom_controls.pack_forget()
                if hasattr(self, "lens_controls"):
                    if self.selected.kind == "Lens":
                        self.lens_controls.pack(anchor="w", pady=(2, 0))
                    else:
                        self.lens_controls.pack_forget()
                anchor_offset = self.selected.snap_point_offset
                anchor_x, anchor_y = self._world_to_canvas(
                    self.selected.x + anchor_offset[0],
                    self.selected.y + anchor_offset[1],
                )
                control_width = self.element_controls.winfo_reqwidth()
                control_height = self.element_controls.winfo_reqheight()
                handle_x, handle_y = self._world_to_canvas(
                    *self.selected.rotation_handle_position()
                )
                control_gap = 34 * self.zoom_factor
                candidates = (
                    (anchor_x + control_gap, anchor_y, "w"),
                    (anchor_x - control_gap, anchor_y, "e"),
                    (anchor_x, anchor_y + 30 * self.zoom_factor, "n"),
                    (anchor_x, anchor_y - 30 * self.zoom_factor, "s"),
                )
                x, y, anchor = self._control_position(
                    candidates,
                    control_width,
                    control_height,
                    (self.canvas.winfo_width(), height),
                    (handle_x, handle_y),
                )
                self.canvas.coords(self.element_controls_window, x, y)
                self.canvas.itemconfigure(
                    self.element_controls_window, anchor=anchor, state="normal"
                )
                self.canvas.tag_raise(self.element_controls_window)
                self.canvas.tag_raise("rotation_handle")
                if hasattr(self, "rotation_handle_window"):
                    handle_x, handle_y = self._world_to_canvas(
                        *self.selected.rotation_handle_position()
                    )
                    self.canvas.coords(
                        self.rotation_handle_window, handle_x, handle_y
                    )
                    self.canvas.itemconfigure(
                        self.rotation_handle_window, state="normal"
                    )
                    self.canvas.tag_raise(self.rotation_handle_window)
                    tk.Misc.tkraise(self.rotation_handle_overlay)
            else:
                self.canvas.itemconfigure(self.element_controls_window, state="hidden")
                if hasattr(self, "rotation_handle_window"):
                    self.canvas.itemconfigure(
                        self.rotation_handle_window, state="hidden"
                    )
        self.canvas.tag_raise("palette")

    @staticmethod
    def _control_position(
        candidates: tuple[tuple[float, float, str], ...],
        control_width: float,
        control_height: float,
        canvas_size: tuple[float, float],
        handle_center: tuple[float, float],
    ) -> tuple[float, float, str]:
        canvas_width, canvas_height = canvas_size
        handle_x, handle_y = handle_center
        clearance_squared = 14**2
        for x, y, anchor in candidates:
            if anchor == "w":
                left, right = x, x + control_width
            elif anchor == "e":
                left, right = x - control_width, x
            else:
                left, right = x - control_width / 2, x + control_width / 2
            if anchor in {"w", "e"}:
                top, bottom = y - control_height / 2, y + control_height / 2
            elif anchor == "n":
                top, bottom = y, y + control_height
            else:
                top, bottom = y - control_height, y
            if (
                left < 8
                or top < 8
                or right > canvas_width - 8
                or bottom > canvas_height - 8
            ):
                continue
            dx = max(left - handle_x, 0, handle_x - right)
            dy = max(top - handle_y, 0, handle_y - bottom)
            if dx * dx + dy * dy >= clearance_squared:
                return x, y, anchor
        return candidates[0]

    @staticmethod
    def _beam_color(power: float) -> str:
        """Blend the beam red against the table color by relative power."""
        power = min(1.0, max(0.0, power))
        table_color = (198, 203, 205)
        beam_color = (229, 57, 53)
        channels = tuple(
            round(table * (1 - power) + beam * power)
            for table, beam in zip(table_color, beam_color)
        )
        return "#{:02x}{:02x}{:02x}".format(*channels)

    def _select(self, element: OpticalElement | None) -> None:
        self._set_selection([element] if element is not None else [])

    def _set_selection(self, elements: list[OpticalElement]) -> None:
        self.selected_elements = list(dict.fromkeys(elements))
        self.selected = self.selected_elements[-1] if self.selected_elements else None
        self._update_selection_display()
        self._draw_elements()

    def _update_selection_display(self) -> None:
        element = self.selected
        if element is None:
            self.selection_label.configure(text="No element selected")
            self.delete_button.configure(state="disabled")
            self.angle_entry.configure(state="disabled")
            self.angle_button.configure(state="disabled")
            self.angle_value.set("")
            self.reflectivity_entry.configure(state="disabled")
            self.reflectivity_button.configure(state="disabled")
            self.reflectivity_value.set("")
            self.polarization_entry.configure(state="disabled")
            self.polarization_button.configure(state="disabled")
            self.polarization_value.set("")
            self.fast_axis_entry.configure(state="disabled")
            self.fast_axis_button.configure(state="disabled")
            self.fast_axis_value.set("")
            self.aperture_scale.configure(state="disabled")
            self.aperture_label_value.set("")
            if hasattr(self, "aom_deflection_entry"):
                self.aom_deflection_entry.configure(state="disabled")
                self.aom_deflection_value.set("")
                self.aom_order_powers_entry.configure(state="disabled")
                self.aom_order_powers_value.set("")
            if hasattr(self, "lens_focal_length_entry"):
                self.lens_focal_length_entry.configure(state="disabled")
                self.lens_focal_length_value.set("")
        else:
            self.selection_label.configure(
                text=f"{element.kind} — {element.angle_degrees:g}°"
            )
            self.delete_button.configure(state="normal")
            rotation_state = (
                "normal" if len(self.selected_elements) == 1 else "disabled"
            )
            self.angle_entry.configure(state=rotation_state)
            self.angle_button.configure(state=rotation_state)
            self.angle_value.set(f"{element.angle_degrees:g}")
            reflectivity_state = (
                "normal"
                if len(self.selected_elements) == 1
                and element.kind == "Beam splitter"
                else "disabled"
            )
            self.reflectivity_entry.configure(state=reflectivity_state)
            self.reflectivity_button.configure(state=reflectivity_state)
            self.reflectivity_value.set(f"{element.reflectivity * 100:g}")
            polarization_state = (
                "normal"
                if len(self.selected_elements) == 1 and element.kind == "Laser"
                else "disabled"
            )
            self.polarization_entry.configure(state=polarization_state)
            self.polarization_button.configure(state=polarization_state)
            self.polarization_value.set(self._format_polarization(element.polarization))
            fast_axis_state = (
                "normal"
                if len(self.selected_elements) == 1
                and element.kind in {"Half-wave plate", "Quarter-wave plate"}
                else "disabled"
            )
            self.fast_axis_entry.configure(state=fast_axis_state)
            self.fast_axis_button.configure(state=fast_axis_state)
            self.fast_axis_value.set(f"{element.fast_axis_degrees:g}")
            aperture_state = (
                "normal"
                if len(self.selected_elements) == 1 and element.kind == "Iris"
                else "disabled"
            )
            self.aperture_scale.configure(state=aperture_state)
            self.aperture_value.set(element.aperture)
            self.aperture_label_value.set(f"{element.aperture:g}px")
            if hasattr(self, "aom_deflection_entry"):
                aom_state = (
                    "normal"
                    if len(self.selected_elements) == 1
                    and element.kind == "Acousto-optic modulator"
                    else "disabled"
                )
                self.aom_deflection_entry.configure(state=aom_state)
                self.aom_order_powers_entry.configure(state=aom_state)
                self.aom_deflection_value.set(
                    f"{element.aom_deflection_degrees:g}"
                )
                self.aom_order_powers_value.set(
                    ", ".join(
                        f"{element.aom_order_powers[order]:g}"
                        for order in (0, 1, -1, 2, -2)
                    )
                )
            if hasattr(self, "lens_focal_length_entry"):
                lens_state = (
                    "normal"
                    if len(self.selected_elements) == 1 and element.kind == "Lens"
                    else "disabled"
                )
                self.lens_focal_length_entry.configure(state=lens_state)
                self.lens_focal_length_value.set(f"{element.focal_length:g}")
            if len(self.selected_elements) > 1:
                self.selection_label.configure(
                    text=f"{len(self.selected_elements)} elements selected"
                )

    def rotate_selected(self) -> None:
        if self.selected is not None and len(self.selected_elements) == 1:
            self.selected.rotate(22.5)
            self._update_selection_display()
            self._draw_elements()

    def _apply_typed_angle(self, _event: tk.Event) -> str:
        self.apply_typed_angle()
        return "break"

    def apply_typed_angle(self) -> None:
        if self.selected is None or len(self.selected_elements) != 1:
            return
        try:
            angle = float(self.angle_value.get())
            if not isfinite(angle):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid angle",
                "Enter a finite number of degrees, such as 22.5 or -10.",
                parent=self.root,
            )
            self.angle_entry.focus_set()
            return
        self.selected.set_angle(angle)
        self._update_selection_display()
        self._draw_elements()

    def _apply_reflectivity_entry(self, _event: tk.Event) -> str:
        self.apply_reflectivity()
        return "break"

    def apply_reflectivity(self) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind != "Beam splitter"
        ):
            return
        try:
            percentage = float(self.reflectivity_value.get())
            if not isfinite(percentage) or not 0 <= percentage <= 100:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid reflectivity",
                "Enter a percentage from 0 to 100.",
                parent=self.root,
            )
            self.reflectivity_entry.focus_set()
            return
        self.selected.reflectivity = percentage / 100
        self._update_selection_display()
        self._draw_elements()

    @staticmethod
    def _format_polarization(polarization: JonesVector) -> str:
        horizontal, vertical = polarization
        return (
            f"{horizontal.real:g}{horizontal.imag:+g}j; "
            f"{vertical.real:g}{vertical.imag:+g}j"
        )

    def _apply_polarization_entry(self, _event: tk.Event) -> str:
        self.apply_polarization()
        return "break"

    def apply_polarization(self) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind != "Laser"
        ):
            return
        try:
            components = self.polarization_value.get().split(";")
            if len(components) != 2:
                raise ValueError
            horizontal, vertical = (complex(component.strip()) for component in components)
            if not all(
                isfinite(component.real) and isfinite(component.imag)
                for component in (horizontal, vertical)
            ):
                raise ValueError
            self.selected.set_polarization(horizontal, vertical)
        except ValueError:
            messagebox.showerror(
                "Invalid polarization",
                "Enter two complex Jones components separated by a semicolon, "
                "for example 1+0j; 0+1j.",
                parent=self.root,
            )
            self.polarization_entry.focus_set()
            return
        self._update_selection_display()
        self._draw_elements()

    def _apply_fast_axis_entry(self, _event: tk.Event) -> str:
        self.apply_fast_axis()
        return "break"

    def apply_fast_axis(self) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind not in {"Half-wave plate", "Quarter-wave plate"}
        ):
            return
        try:
            angle = float(self.fast_axis_value.get())
            if not isfinite(angle) or not 0 <= angle <= 360:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid fast-axis angle",
                "Enter a finite angle from 0 to 360 degrees.",
                parent=self.root,
            )
            self.fast_axis_entry.focus_set()
            return
        self.selected.set_fast_axis_angle(angle)
        self._update_selection_display()
        self._draw_elements()

    def _apply_aom_deflection_entry(self, _event: tk.Event) -> str:
        self.apply_aom_deflection()
        return "break"

    def apply_aom_deflection(self) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind != "Acousto-optic modulator"
        ):
            return
        try:
            degrees_value = float(self.aom_deflection_value.get())
            self.selected.set_aom_deflection(degrees_value)
        except ValueError:
            messagebox.showerror(
                "Invalid AOM deflection",
                "Enter a finite first-order deflection from 0 to 45 degrees.",
                parent=self.root,
            )
            self.aom_deflection_entry.focus_set()
            return
        self._update_selection_display()
        self._draw_elements()

    def _apply_aom_order_powers_entry(self, _event: tk.Event) -> str:
        self.apply_aom_order_powers()
        return "break"

    def apply_aom_order_powers(self) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind != "Acousto-optic modulator"
        ):
            return
        try:
            values = [
                float(value.strip())
                for value in self.aom_order_powers_value.get().split(",")
            ]
            if len(values) != 5:
                raise ValueError
            self.selected.set_aom_order_powers(
                dict(zip((0, 1, -1, 2, -2), values))
            )
        except ValueError:
            messagebox.showerror(
                "Invalid AOM order powers",
                "Enter five percentages in order 0, +1, -1, +2, -2. "
                "Each must be from 0 to 100 and their total cannot exceed 100%.",
                parent=self.root,
            )
            self.aom_order_powers_entry.focus_set()
            return
        self._update_selection_display()
        self._draw_elements()

    def _apply_lens_focal_length_entry(self, _event: tk.Event) -> str:
        self.apply_lens_focal_length()
        return "break"

    def apply_lens_focal_length(self) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind != "Lens"
        ):
            return
        try:
            focal_length = float(self.lens_focal_length_value.get())
            self.selected.set_focal_length(focal_length)
        except ValueError:
            messagebox.showerror(
                "Invalid focal length",
                "Enter a finite, nonzero focal length in canvas pixels. "
                "Positive values converge; negative values diverge.",
                parent=self.root,
            )
            self.lens_focal_length_entry.focus_set()
            return
        self._update_selection_display()
        self._draw_elements()

    def _on_aperture_changed(self, value: str) -> None:
        if (
            self.selected is None
            or len(self.selected_elements) != 1
            or self.selected.kind != "Iris"
        ):
            return
        self.selected.set_aperture(float(value))
        self.aperture_label_value.set(f"{self.selected.aperture:.0f}px")
        self._draw_elements()

    def delete_selected(self) -> None:
        if self.selected_elements:
            for element in self.selected_elements:
                self.elements.remove(element)
            self._select(None)

    def _copy_selected(self, event: tk.Event) -> str | None:
        if not self.selected_elements or event.widget in {
            self.angle_entry,
            self.reflectivity_entry,
            self.polarization_entry,
            self.fast_axis_entry,
            self.aperture_scale,
            getattr(self, "aom_deflection_entry", None),
            getattr(self, "aom_order_powers_entry", None),
            getattr(self, "lens_focal_length_entry", None),
        }:
            return None
        self._copied_elements = [
            (
                element.kind,
                element.x,
                element.y,
                element.angle_degrees,
                element.reflectivity,
                element.polarization,
                element.fast_axis_degrees,
                element.aperture,
                element.aom_deflection_degrees,
                dict(element.aom_order_powers),
                element.focal_length,
            )
            for element in self.selected_elements
        ]
        return "break"

    def _paste_selected(self, event: tk.Event) -> str | None:
        if not self._copied_elements or event.widget in {
            self.angle_entry,
            self.reflectivity_entry,
            self.polarization_entry,
            self.fast_axis_entry,
            self.aperture_scale,
            getattr(self, "aom_deflection_entry", None),
            getattr(self, "aom_order_powers_entry", None),
            getattr(self, "lens_focal_length_entry", None),
        }:
            return None
        copies = [
            OpticalElement(kind, x + 18, y + 18, angle)
            for kind, x, y, angle, _reflectivity, _polarization, _fast_axis, _aperture,
            _aom_deflection, _aom_powers, _focal_length
            in self._copied_elements
        ]
        for element, (
            _kind,
            _x,
            _y,
            _angle,
            reflectivity,
            polarization,
            fast_axis,
            aperture,
            aom_deflection,
            aom_powers,
            focal_length,
        ) in zip(copies, self._copied_elements):
            element.reflectivity = reflectivity
            element.polarization = polarization
            element.fast_axis_degrees = fast_axis
            element.aperture = aperture
            element.aom_deflection_degrees = aom_deflection
            element.aom_order_powers = dict(aom_powers)
            element.focal_length = focal_length
        self.elements.extend(copies)
        self._set_selection(copies)
        return "break"


def main() -> None:
    root = tk.Tk()
    OpticalTableApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
