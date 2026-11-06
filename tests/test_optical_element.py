import unittest
from math import cos, radians, sin
from unittest.mock import Mock

from PIL import Image

from app import OpticalTableApp, combine_overlapping_beams
from laser_simulation import (
    apply_waveplate,
    clip_segment_to_element,
    trace_laser_beams,
    trace_laser_beams_with_aom_orders,
    trace_laser_beams_with_power,
    trace_laser_beams_with_polarization,
)
from optical_element import SPRITE_FOLDER, OpticalElement
from view_transform import TableViewTransform


class OpticalElementTests(unittest.TestCase):
    def test_every_palette_component_uses_the_same_class(self) -> None:
        elements = [OpticalElement(kind, 0, 0) for kind in OpticalElement.SPRITES]

        self.assertTrue(all(type(element) is OpticalElement for element in elements))
        self.assertEqual({element.kind for element in elements}, set(OpticalElement.SPRITES))
        self.assertIn("Polarizing beam splitter", {element.kind for element in elements})
        self.assertIn("Acousto-optic modulator", {element.kind for element in elements})

    def test_waveplates_default_fast_axis_to_45_degrees(self) -> None:
        for kind in ("Half-wave plate", "Quarter-wave plate"):
            with self.subTest(kind=kind):
                self.assertEqual(
                    OpticalElement(kind, 0, 0).fast_axis_degrees,
                    45,
                )
        self.assertEqual(OpticalElement("Laser", 0, 0).fast_axis_degrees, 0)

    def test_every_component_has_a_sprite_file(self) -> None:
        sprite_sizes = set()
        for filename in OpticalElement.SPRITES.values():
            with self.subTest(filename=filename):
                path = SPRITE_FOLDER / filename
                self.assertTrue(path.is_file())
                with Image.open(path) as image:
                    self.assertGreater(image.width, 0)
                    self.assertGreater(image.height, 0)
                    sprite_sizes.add(image.size)
                    bounds = image.convert("RGBA").getchannel("A").getbbox()
                    self.assertIsNotNone(bounds)
                    left, top, right, bottom = bounds
                    self.assertGreaterEqual(left, 1)
                    self.assertGreaterEqual(top, 1)
                    self.assertGreaterEqual(image.width - right, 1)
                    self.assertGreaterEqual(image.height - bottom, 1)
        self.assertEqual(sprite_sizes, {(64, 64)})

    def test_hover_highlight_adds_a_subtle_soft_white_outline(self) -> None:
        sprite = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
        sprite.putpixel((10, 10), (255, 255, 255, 255))

        highlighted = OpticalElement._add_hover_highlight(sprite)

        self.assertEqual(highlighted.size, (28, 28))
        self.assertEqual(highlighted.getpixel((14, 14)), (255, 255, 255, 255))
        edge_pixel = highlighted.getpixel((13, 14))
        self.assertEqual(edge_pixel[:3], (255, 255, 255))
        self.assertGreater(edge_pixel[3], 100)
        self.assertLess(edge_pixel[3], 255)
        self.assertEqual(highlighted.getpixel((0, 0))[3], 0)

    def test_rotation_changes_hit_test_orientation(self) -> None:
        element = OpticalElement("Laser", 100, 100)
        self.assertTrue(element.contains_point(130, 100))
        self.assertFalse(element.contains_point(100, 130))

        element.rotate(90)

        self.assertFalse(element.contains_point(130, 100))
        self.assertTrue(element.contains_point(100, 130))

    def test_selection_rectangle_checks_element_center(self) -> None:
        element = OpticalElement("Laser", 100, 100, 90)
        self.assertTrue(element.center_in_rectangle(99, 99, 101, 101))
        self.assertFalse(element.center_in_rectangle(90, 65, 99, 135))

    def test_zoomed_element_draw_uses_view_transform_and_resizes_sprite(self) -> None:
        element = OpticalElement("Lens", 100, 80)
        canvas = Mock()
        sprite = Image.new("RGBA", (64, 64), (255, 255, 255, 255))

        with (
            unittest.mock.patch.object(element, "_image", return_value=sprite),
            unittest.mock.patch(
                "optical_element.ImageTk.PhotoImage", return_value=object()
            ),
        ):
            element.draw(
                canvas,
                zoom=2,
                view_offset=(5, 10),
                view_origin_x=110,
            )

        self.assertEqual(canvas.create_image.call_args.args[:2], (95, 170))

    def test_zoomed_rotation_handle_hit_area_stays_screen_sized(self) -> None:
        element = OpticalElement("Mirror", 100, 100)
        handle_x, handle_y = element.rotation_handle_position()

        self.assertTrue(element.rotation_handle_contains(handle_x + 10, handle_y, 1))
        self.assertFalse(element.rotation_handle_contains(handle_x + 10, handle_y, 2))
        self.assertTrue(element.rotation_handle_contains(handle_x + 5, handle_y, 2))

    def test_rotation_drag_snaps_or_uses_free_angle_and_redraws(self) -> None:
        element = OpticalElement("Mirror", 0, 0)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app._rotating = element
        app._rotation_start_pointer_angle = 0
        app._rotation_start_angle = 0
        app._rotation_pivot = (0, 0)
        app._update_selection_display = Mock()
        app._draw_elements = Mock()
        pointer_x = cos(radians(18))
        pointer_y = sin(radians(18))

        app._rotate_to_pointer(pointer_x, pointer_y, free=False)
        self.assertEqual(element.angle_degrees, 22.5)
        app._rotate_to_pointer(pointer_x, pointer_y, free=True)
        self.assertEqual(element.angle_degrees, 18)
        self.assertEqual(app._draw_elements.call_count, 2)

    def test_group_selection_highlights_every_member(self) -> None:
        elements = [
            OpticalElement("Mirror", 0, 0),
            OpticalElement("Lens", 100, 0),
        ]
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.elements = elements
        app._palette_drag_element = None
        app._moving = None
        app._hovered = None
        app._palette_elements = {}
        app.selected = elements[-1]
        app.selected_elements = elements

        with (
            unittest.mock.patch.object(elements[0], "draw") as first_draw,
            unittest.mock.patch.object(elements[1], "draw") as second_draw,
        ):
            app._draw_elements()

        self.assertTrue(first_draw.call_args.kwargs["hovered"])
        self.assertTrue(second_draw.call_args.kwargs["hovered"])
        self.assertFalse(first_draw.call_args.kwargs["selected"])
        self.assertFalse(second_draw.call_args.kwargs["selected"])

    def test_raising_clicked_element_makes_it_topmost(self) -> None:
        bottom = OpticalElement("Mirror", 100, 100)
        top = OpticalElement("Lens", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.elements = [bottom, top]

        app._raise_element(bottom)

        self.assertEqual(app.elements, [top, bottom])
        self.assertIs(app._element_at(100, 100), bottom)

    def test_group_selection_disables_individual_rotation(self) -> None:
        elements = [
            OpticalElement("Mirror", 0, 0),
            OpticalElement("Lens", 100, 0),
        ]
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = elements[-1]
        app.selected_elements = elements
        app.angle_value = Mock()
        app.angle_entry = Mock()
        app.angle_button = Mock()
        app.reflectivity_value = Mock()
        app.reflectivity_entry = Mock()
        app.reflectivity_button = Mock()
        app.polarization_value = Mock()
        app.polarization_entry = Mock()
        app.polarization_button = Mock()
        app.fast_axis_value = Mock()
        app.fast_axis_entry = Mock()
        app.fast_axis_button = Mock()
        app.aperture_scale = Mock()
        app.aperture_value = Mock()
        app.aperture_label_value = Mock()
        app.aperture_controls = Mock()
        app.selection_label = Mock()
        app.delete_button = Mock()
        app.root = Mock()

        app._update_selection_display()
        app.rotate_selected()
        app.apply_typed_angle()

        app.angle_entry.configure.assert_called_once_with(state="disabled")
        app.angle_button.configure.assert_called_once_with(state="disabled")
        app.reflectivity_entry.configure.assert_called_once_with(state="disabled")
        app.reflectivity_button.configure.assert_called_once_with(state="disabled")
        app.polarization_entry.configure.assert_called_once_with(state="disabled")
        app.polarization_button.configure.assert_called_once_with(state="disabled")
        app.fast_axis_entry.configure.assert_called_once_with(state="disabled")
        app.fast_axis_button.configure.assert_called_once_with(state="disabled")
        app.aperture_scale.configure.assert_called_once_with(state="disabled")
        self.assertEqual(elements[-1].angle_degrees, 0)

    def test_selected_beam_splitter_can_set_reflected_percentage(self) -> None:
        splitter = OpticalElement("Beam splitter", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = splitter
        app.selected_elements = [splitter]
        app.reflectivity_value = Mock()
        app.reflectivity_value.get.return_value = "30"
        app._update_selection_display = Mock()
        app._draw_elements = Mock()

        app.apply_reflectivity()

        self.assertAlmostEqual(splitter.reflectivity, 0.3)
        app._draw_elements.assert_called_once()

    def test_selected_laser_accepts_normalized_complex_polarization(self) -> None:
        laser = OpticalElement("Laser", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = laser
        app.selected_elements = [laser]
        app.polarization_value = Mock()
        app.polarization_value.get.return_value = "1; 0+1j"
        app._update_selection_display = Mock()
        app._draw_elements = Mock()

        app.apply_polarization()

        self.assertAlmostEqual(laser.polarization[0].real, 2**-0.5)
        self.assertEqual(laser.polarization[0].imag, 0)
        self.assertEqual(laser.polarization[1].real, 0)
        self.assertAlmostEqual(laser.polarization[1].imag, 2**-0.5)
        app._draw_elements.assert_called_once()

    def test_laser_rejects_zero_polarization(self) -> None:
        laser = OpticalElement("Laser", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = laser
        app.selected_elements = [laser]
        app.polarization_value = Mock()
        app.polarization_value.get.return_value = "0; 0"
        app.polarization_entry = Mock()
        app.root = Mock()

        with unittest.mock.patch("app.messagebox.showerror") as showerror:
            app.apply_polarization()

        showerror.assert_called_once()
        self.assertEqual(laser.polarization, (1 + 0j, 0 + 0j))

    def test_waveplate_fast_axis_accepts_smooth_angles_through_360(self) -> None:
        plate = OpticalElement("Quarter-wave plate", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = plate
        app.selected_elements = [plate]
        app.fast_axis_value = Mock()
        app.fast_axis_value.get.return_value = "37.25"
        app._update_selection_display = Mock()
        app._draw_elements = Mock()

        app.apply_fast_axis()

        self.assertEqual(plate.fast_axis_degrees, 37.25)
        app._draw_elements.assert_called_once()
        app.fast_axis_value.get.return_value = "360"
        app.apply_fast_axis()
        self.assertEqual(plate.fast_axis_degrees, 0)

    def test_waveplate_fast_axis_rejects_values_outside_full_turn(self) -> None:
        plate = OpticalElement("Half-wave plate", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = plate
        app.selected_elements = [plate]
        app.fast_axis_value = Mock()
        app.fast_axis_value.get.return_value = "360.1"
        app.fast_axis_entry = Mock()
        app.root = Mock()

        with unittest.mock.patch("app.messagebox.showerror") as showerror:
            app.apply_fast_axis()

        showerror.assert_called_once()
        self.assertEqual(plate.fast_axis_degrees, 45)

    def test_selected_aom_accepts_order_powers_and_deflection(self) -> None:
        aom = OpticalElement("Acousto-optic modulator", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = aom
        app.selected_elements = [aom]
        app.aom_deflection_value = Mock()
        app.aom_deflection_value.get.return_value = "7.5"
        app.aom_order_powers_value = Mock()
        app.aom_order_powers_value.get.return_value = "5, 80, 10, 3, 2"
        app._update_selection_display = Mock()
        app._draw_elements = Mock()

        app.apply_aom_deflection()
        app.apply_aom_order_powers()

        self.assertEqual(aom.aom_deflection_degrees, 7.5)
        self.assertEqual(aom.aom_order_powers, {0: 5, 1: 80, -1: 10, 2: 3, -2: 2})
        self.assertEqual(app._draw_elements.call_count, 2)

    def test_aom_selection_prefills_order_values_in_editable_format(self) -> None:
        aom = OpticalElement("Acousto-optic modulator", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = aom
        app.selected_elements = [aom]
        for attribute in (
            "selection_label",
            "delete_button",
            "angle_entry",
            "angle_button",
            "angle_value",
            "reflectivity_entry",
            "reflectivity_button",
            "reflectivity_value",
            "polarization_entry",
            "polarization_button",
            "polarization_value",
            "fast_axis_entry",
            "fast_axis_button",
            "fast_axis_value",
            "aperture_scale",
            "aperture_value",
            "aperture_label_value",
            "aom_deflection_entry",
            "aom_deflection_value",
            "aom_order_powers_entry",
            "aom_order_powers_value",
        ):
            setattr(app, attribute, Mock())

        app._update_selection_display()

        app.aom_deflection_entry.configure.assert_called_once_with(state="normal")
        app.aom_order_powers_entry.configure.assert_called_once_with(state="normal")
        app.aom_deflection_value.set.assert_called_once_with("5")
        app.aom_order_powers_value.set.assert_called_once_with("10, 80, 10, 0, 0")

    def test_selected_lens_accepts_signed_focal_length(self) -> None:
        lens = OpticalElement("Lens", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = lens
        app.selected_elements = [lens]
        app.lens_focal_length_value = Mock()
        app.lens_focal_length_value.get.return_value = "-75.5"
        app._update_selection_display = Mock()
        app._draw_elements = Mock()

        app.apply_lens_focal_length()

        self.assertEqual(lens.focal_length, -75.5)
        app._draw_elements.assert_called_once()

    def test_lens_focal_length_must_be_finite_and_nonzero(self) -> None:
        lens = OpticalElement("Lens", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = lens
        app.selected_elements = [lens]
        app.lens_focal_length_value = Mock()
        app.lens_focal_length_value.get.return_value = "0"
        app.lens_focal_length_entry = Mock()
        app.root = Mock()

        with unittest.mock.patch("app.messagebox.showerror") as showerror:
            app.apply_lens_focal_length()

        showerror.assert_called_once()
        self.assertEqual(lens.focal_length, 100)

    def test_waveplate_selection_enables_fast_axis_control(self) -> None:
        plate = OpticalElement("Quarter-wave plate", 100, 100)
        plate.set_fast_axis_angle(37.25)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = plate
        app.selected_elements = [plate]
        app.angle_value = Mock()
        app.angle_entry = Mock()
        app.angle_button = Mock()
        app.reflectivity_value = Mock()
        app.reflectivity_entry = Mock()
        app.reflectivity_button = Mock()
        app.polarization_value = Mock()
        app.polarization_entry = Mock()
        app.polarization_button = Mock()
        app.fast_axis_value = Mock()
        app.fast_axis_entry = Mock()
        app.fast_axis_button = Mock()
        app.aperture_scale = Mock()
        app.aperture_value = Mock()
        app.aperture_label_value = Mock()
        app.aperture_controls = Mock()
        app.selection_label = Mock()
        app.delete_button = Mock()

        app._update_selection_display()

        app.angle_entry.configure.assert_called_once_with(state="normal")
        app.angle_button.configure.assert_called_once_with(state="normal")
        app.angle_value.set.assert_called_once_with("0")
        app.fast_axis_entry.configure.assert_called_once_with(state="normal")
        app.fast_axis_button.configure.assert_called_once_with(state="normal")
        app.fast_axis_value.set.assert_called_once_with("37.25")
        app.aperture_scale.configure.assert_called_once_with(state="disabled")

    def test_selecting_iris_enables_aperture_slider(self) -> None:
        iris = OpticalElement("Iris", 100, 100)
        iris.set_aperture(24)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = iris
        app.selected_elements = [iris]
        app.angle_value = Mock()
        app.angle_entry = Mock()
        app.angle_button = Mock()
        app.reflectivity_value = Mock()
        app.reflectivity_entry = Mock()
        app.reflectivity_button = Mock()
        app.polarization_value = Mock()
        app.polarization_entry = Mock()
        app.polarization_button = Mock()
        app.fast_axis_value = Mock()
        app.fast_axis_entry = Mock()
        app.fast_axis_button = Mock()
        app.aperture_scale = Mock()
        app.aperture_value = Mock()
        app.aperture_label_value = Mock()
        app.aperture_controls = Mock()
        app.selection_label = Mock()
        app.delete_button = Mock()

        app._update_selection_display()

        app.aperture_scale.configure.assert_called_once_with(state="normal")
        app.aperture_value.set.assert_called_once_with(24)
        app.aperture_label_value.set.assert_called_once_with("24px")

    def test_element_controls_are_positioned_next_to_selected_element(self) -> None:
        iris = OpticalElement("Iris", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.element_controls_window = 17
        app.element_controls = Mock()
        app.element_controls.winfo_reqwidth.return_value = 150
        app.element_controls.winfo_reqheight.return_value = 48
        app.aperture_controls = Mock()
        app.elements = [iris]
        app.selected = iris
        app.selected_elements = [iris]
        app._palette_drag_element = None
        app._moving = None
        app._hovered = None
        app._palette_elements = {}

        with unittest.mock.patch.object(iris, "draw"):
            app._draw_elements()

        app.canvas.coords.assert_called_once_with(17, 134, 100)
        app.canvas.itemconfigure.assert_called_once_with(
            17, anchor="w", state="normal"
        )
        self.assertEqual(
            app.canvas.tag_raise.call_args_list,
            [
                unittest.mock.call(17),
                unittest.mock.call("rotation_handle"),
                unittest.mock.call("palette"),
            ],
        )
        app.aperture_controls.pack.assert_called_once_with(
            anchor="w", pady=(2, 0)
        )

    def test_control_panel_avoids_rotation_handle_position(self) -> None:
        position = OpticalTableApp._control_position(
            (
                (284, 100, "w"),
                (216, 100, "e"),
                (250, 130, "n"),
                (250, 70, "s"),
            ),
            150,
            48,
            (800, 600),
            (295, 107),
        )

        self.assertEqual(position, (216, 100, "e"))

    def test_rotation_handle_overlay_is_stacked_above_overlapping_controls(self) -> None:
        mirror = OpticalElement("Mirror", 93, 107, 90)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.element_controls_window = 17
        app.rotation_handle_window = 18
        app.rotation_handle_overlay = Mock()
        app.element_controls = Mock()
        app.element_controls.winfo_reqwidth.return_value = 150
        app.element_controls.winfo_reqheight.return_value = 48
        app.aperture_controls = Mock()
        app.elements = [mirror]
        app.selected = mirror
        app.selected_elements = [mirror]
        app._palette_drag_element = None
        app._moving = None
        app._hovered = None
        app._palette_elements = {}

        with (
            unittest.mock.patch.object(mirror, "draw"),
            unittest.mock.patch("tkinter.Misc.tkraise") as raise_widget,
        ):
            app._draw_elements()

        handle_position = mirror.rotation_handle_position()
        app.canvas.coords.assert_any_call(18, *handle_position)
        self.assertEqual(
            app.canvas.tag_raise.call_args_list[-1],
            unittest.mock.call("palette"),
        )
        self.assertEqual(
            app.canvas.itemconfigure.call_args_list[-1],
            unittest.mock.call(18, state="normal"),
        )
        raise_widget.assert_called_once_with(app.rotation_handle_overlay)

    def test_rotation_handle_click_takes_priority_over_control_widget(self) -> None:
        mirror = OpticalElement("Mirror", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.selected = mirror
        app.selected_elements = [mirror]
        app._canvas_coordinates = Mock(return_value=(123, 87))
        app._start_rotation = Mock()
        event = Mock(x_root=123, y_root=87)
        with unittest.mock.patch.object(
            mirror, "rotation_handle_contains", return_value=True
        ):
            result = app._on_control_press(event)

        self.assertEqual(result, "break")
        app._start_rotation.assert_called_once_with(mirror, 123, 87)

    def test_mirror_controls_use_pivot_and_avoid_rotation_handle(self) -> None:
        mirror = OpticalElement("Mirror", 300, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.element_controls_window = 17
        app.element_controls = Mock()
        app.element_controls.winfo_reqwidth.return_value = 150
        app.element_controls.winfo_reqheight.return_value = 48
        app.aperture_controls = Mock()
        app.elements = [mirror]
        app.selected = mirror
        app.selected_elements = [mirror]
        app._palette_drag_element = None
        app._moving = None
        app._hovered = None
        app._palette_elements = {}

        with unittest.mock.patch.object(mirror, "draw"):
            app._draw_elements()
            first_position = app.canvas.coords.call_args.args[1:]
            mirror.set_angle(90)
            app.canvas.coords.reset_mock()
            app._draw_elements()
            second_position = app.canvas.coords.call_args.args[1:]

        self.assertEqual(first_position, (327, 100))
        self.assertEqual(second_position, (259, 100))

    def test_element_controls_are_hidden_for_group_selection(self) -> None:
        elements = [
            OpticalElement("Iris", 100, 100),
            OpticalElement("Mirror", 200, 100),
        ]
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.element_controls_window = 17
        app.element_controls = Mock()
        app.element_controls.winfo_reqwidth.return_value = 150
        app.element_controls.winfo_reqheight.return_value = 48
        app.aperture_controls = Mock()
        app.elements = elements
        app.selected = elements[-1]
        app.selected_elements = elements
        app._palette_drag_element = None
        app._moving = None
        app._hovered = None
        app._palette_elements = {}

        with (
            unittest.mock.patch.object(elements[0], "draw"),
            unittest.mock.patch.object(elements[1], "draw"),
        ):
            app._draw_elements()

        app.canvas.itemconfigure.assert_called_once_with(17, state="hidden")

    def test_iris_slider_updates_opening_and_redraws(self) -> None:
        iris = OpticalElement("Iris", 100, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.selected = iris
        app.selected_elements = [iris]
        app.aperture_label_value = Mock()
        app._draw_elements = Mock()

        app._on_aperture_changed("31")

        self.assertEqual(iris.aperture, 31)
        app.aperture_label_value.set.assert_called_once_with("31px")
        app._draw_elements.assert_called_once()

    def test_iris_drawing_has_a_gap_matching_its_aperture(self) -> None:
        iris = OpticalElement("Iris", 100, 100)
        iris.set_aperture(20)
        canvas = Mock()

        iris.draw(canvas)

        self.assertEqual(canvas.create_line.call_count, 2)
        first_line = canvas.create_line.call_args_list[0].args
        second_line = canvas.create_line.call_args_list[1].args
        self.assertAlmostEqual(first_line[1], 76)
        self.assertAlmostEqual(first_line[3], 90)
        self.assertAlmostEqual(second_line[1], 110)
        self.assertAlmostEqual(second_line[3], 124)
        self.assertEqual(canvas.create_image.call_count, 0)

    def test_iris_aperture_must_be_within_slider_range(self) -> None:
        iris = OpticalElement("Iris", 100, 100)

        with self.assertRaises(ValueError):
            iris.set_aperture(OpticalElement.IRIS_MAX_APERTURE + 1)

    def test_half_wave_plate_rotates_linear_polarization(self) -> None:
        plate = OpticalElement("Half-wave plate", 100, 100)
        plate.set_fast_axis_angle(45)

        output = apply_waveplate((1 + 0j, 0j), plate)

        self.assertAlmostEqual(abs(output[0]), 0, places=12)
        self.assertAlmostEqual(abs(output[1]), 1, places=12)

    def test_quarter_wave_plate_converts_linear_to_circular_polarization(self) -> None:
        plate = OpticalElement("Quarter-wave plate", 100, 100)
        plate.set_fast_axis_angle(45)

        output = apply_waveplate((1 + 0j, 0j), plate)

        self.assertAlmostEqual(abs(output[0]), 2**-0.5)
        self.assertAlmostEqual(abs(output[1]), 2**-0.5)
        self.assertAlmostEqual((output[1] / output[0]).real, 0, places=12)
        self.assertAlmostEqual(abs((output[1] / output[0]).imag), 1, places=12)

    def test_waveplate_preserves_power_and_uses_independent_fast_axis(self) -> None:
        plate = OpticalElement("Half-wave plate", 100, 100)
        plate.set_fast_axis_angle(33.3)
        plate.set_angle(90)

        output = apply_waveplate((0.6 + 0.2j, 0.3 - 0.7j), plate)

        self.assertEqual(plate.fast_axis_degrees, 33.3)
        self.assertAlmostEqual(
            abs(output[0]) ** 2 + abs(output[1]) ** 2,
            abs(0.6 + 0.2j) ** 2 + abs(0.3 - 0.7j) ** 2,
        )

    def test_palette_names_appear_only_in_a_hover_tooltip(self) -> None:
        element = OpticalElement("Beam splitter", 50, 100)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app._palette_elements = {"Beam splitter": element}
        app._palette_drag_element = None
        app._hovered = None
        with unittest.mock.patch.object(element, "draw"):
            app._draw_palette()
        palette_texts = [
            call.kwargs.get("text") for call in app.canvas.create_text.call_args_list
        ]
        self.assertNotIn("Beam splitter", palette_texts)
        self.assertEqual(OpticalTableApp.PALETTE_WIDTH, 100)

        app.elements = []
        app._moving = None
        app.selected = None
        app.selected_elements = []
        app._hovered = element
        with unittest.mock.patch.object(element, "draw"):
            app._draw_elements()
        tooltip_texts = [
            call.kwargs.get("text") for call in app.canvas.create_text.call_args_list
        ]
        self.assertIn("Beam splitter", tooltip_texts)

    def test_copy_and_paste_duplicates_selected_group_and_selects_copies(self) -> None:
        original_group = [
            OpticalElement("Mirror", 256, 58, 45),
            OpticalElement("Lens", 320, 58, 90),
        ]
        original_group[0].snapped_to_hole = True
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = list(original_group)
        app.selected_elements = list(original_group)
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()

        self.assertEqual(app._copy_selected(Mock(widget=object())), "break")
        self.assertEqual(app._paste_selected(Mock(widget=object())), "break")

        copies = app.elements[2:]
        self.assertEqual(len(copies), 2)
        self.assertEqual(
            [
                (element.kind, element.x, element.y, element.angle_degrees)
                for element in copies
            ],
            [("Mirror", 274, 76, 45), ("Lens", 338, 76, 90)],
        )
        self.assertFalse(any(element.snapped_to_hole for element in copies))
        app._set_selection.assert_called_once_with(copies)
        self.assertEqual(
            [(element.x, element.y) for element in original_group],
            [(256, 58), (320, 58)],
        )

    def test_copy_and_paste_preserves_beam_splitter_ratio(self) -> None:
        splitter = OpticalElement("Beam splitter", 100, 100)
        splitter.reflectivity = 0.3
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = [splitter]
        app.selected_elements = [splitter]
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()
        event = Mock(widget=object())

        app._copy_selected(event)
        app._paste_selected(event)

        copied_splitter = app.elements[-1]
        self.assertIsNot(copied_splitter, splitter)
        self.assertAlmostEqual(copied_splitter.reflectivity, 0.3)

    def test_copy_and_paste_preserves_laser_polarization(self) -> None:
        laser = OpticalElement("Laser", 100, 100)
        laser.set_polarization(1, 1j)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = [laser]
        app.selected_elements = [laser]
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()
        event = Mock(widget=object())

        app._copy_selected(event)
        app._paste_selected(event)

        copied_laser = app.elements[-1]
        self.assertAlmostEqual(copied_laser.polarization[0].real, 2**-0.5)
        self.assertAlmostEqual(copied_laser.polarization[1].imag, 2**-0.5)

    def test_copy_and_paste_preserves_waveplate_fast_axis(self) -> None:
        plate = OpticalElement("Quarter-wave plate", 100, 100, 22.5)
        plate.set_fast_axis_angle(123.4)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = [plate]
        app.selected_elements = [plate]
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()
        event = Mock(widget=object())

        app._copy_selected(event)
        app._paste_selected(event)

        copied_plate = app.elements[-1]
        self.assertEqual(copied_plate.kind, "Quarter-wave plate")
        self.assertEqual(copied_plate.fast_axis_degrees, 123.4)

    def test_copy_and_paste_preserves_iris_aperture(self) -> None:
        iris = OpticalElement("Iris", 100, 100)
        iris.set_aperture(29)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = [iris]
        app.selected_elements = [iris]
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()
        event = Mock(widget=object())

        app._copy_selected(event)
        app._paste_selected(event)

        self.assertEqual(app.elements[-1].aperture, 29)

    def test_copy_and_paste_preserves_aom_settings(self) -> None:
        aom = OpticalElement("Acousto-optic modulator", 100, 100)
        aom.set_aom_deflection(8.5)
        aom.set_aom_order_powers({0: 5, 1: 85, -1: 10, 2: 0, -2: 0})
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = [aom]
        app.selected_elements = [aom]
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()
        event = Mock(widget=object())

        app._copy_selected(event)
        app._paste_selected(event)

        copied_aom = app.elements[-1]
        self.assertEqual(copied_aom.aom_deflection_degrees, 8.5)
        self.assertEqual(copied_aom.aom_order_powers, aom.aom_order_powers)

    def test_copy_and_paste_preserves_lens_focal_length(self) -> None:
        lens = OpticalElement("Lens", 100, 100)
        lens.set_focal_length(-125)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.elements = [lens]
        app.selected_elements = [lens]
        app._copied_elements = []
        app.angle_entry = Mock()
        app.reflectivity_entry = Mock()
        app.polarization_entry = Mock()
        app.fast_axis_entry = Mock()
        app.aperture_scale = Mock()
        app._set_selection = Mock()
        event = Mock(widget=object())

        app._copy_selected(event)
        app._paste_selected(event)

        self.assertEqual(app.elements[-1].focal_length, -125)

    def test_laser_beam_starts_at_emitter_and_reaches_table_edge(self) -> None:
        laser = OpticalElement("Laser", 100, 100)

        segments = trace_laser_beams([laser], (0, 0, 300, 200))

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0][0], (128, 100))
        self.assertAlmostEqual(segments[0][1][0], 300)
        self.assertAlmostEqual(segments[0][1][1], 100)

    def test_converging_lens_bends_parallel_ray_through_focal_point(self) -> None:
        laser = OpticalElement("Laser", 40, 110)
        lens = OpticalElement("Lens", 150, 100)
        lens.set_focal_length(50)

        segments = trace_laser_beams([laser, lens], (0, 0, 300, 200))

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0][1][0], 150)
        self.assertAlmostEqual(segments[0][1][1], 110)
        self.assertAlmostEqual(segments[1][0][0], 150, places=4)
        self.assertAlmostEqual(segments[1][0][1], 110, places=4)
        self.assertAlmostEqual(segments[1][1][0], 300)
        self.assertAlmostEqual(segments[1][1][1], 80, places=4)

    def test_diverging_lens_bends_parallel_ray_away_from_axis(self) -> None:
        laser = OpticalElement("Laser", 40, 110)
        lens = OpticalElement("Lens", 150, 100)
        lens.set_focal_length(-50)

        segments = trace_laser_beams([laser, lens], (0, 0, 300, 200))

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[1][1][1], 140, places=4)

    def test_lens_does_not_bend_ray_through_optical_center(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        lens = OpticalElement("Lens", 150, 100)
        lens.set_focal_length(50)

        segments = trace_laser_beams([laser, lens], (0, 0, 300, 200))

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[1][1][1], 100, places=4)

    def test_rotated_lens_bends_ray_in_its_local_axis(self) -> None:
        laser = OpticalElement("Laser", 160, 40, 90)
        lens = OpticalElement("Lens", 150, 150, 90)
        lens.set_focal_length(50)

        segments = trace_laser_beams([laser, lens], (0, 0, 300, 300))

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[1][1][0], 130, places=4)

    def test_waveplate_applies_jones_matrix_when_beam_passes_through(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        plate = OpticalElement("Half-wave plate", 150, 100)
        plate.set_fast_axis_angle(45)
        laser.set_polarization(1, 0)

        segments = trace_laser_beams_with_polarization(
            [laser, plate], (0, 0, 300, 200)
        )

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0][1][0], 174)
        self.assertAlmostEqual(segments[1][0][0], 174, places=4)
        self.assertAlmostEqual(abs(segments[0][2][0]), 1)
        self.assertAlmostEqual(abs(segments[1][2][0]), 0, places=12)
        self.assertAlmostEqual(abs(segments[1][2][1]), 1)

    def test_iris_transmits_beam_through_its_opening(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        iris = OpticalElement("Iris", 150, 100)
        iris.set_aperture(20)

        segments = trace_laser_beams([laser, iris], (0, 0, 300, 200))

        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][1][0], 300)

    def test_iris_absorbs_beam_that_hits_solid_part(self) -> None:
        laser = OpticalElement("Laser", 40, 116)
        iris = OpticalElement("Iris", 150, 100)
        iris.set_aperture(20)

        segments = trace_laser_beams([laser, iris], (0, 0, 300, 200))

        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][1][0], 150)
        self.assertAlmostEqual(segments[0][1][1], 116)

    def test_aom_splits_power_into_zero_first_and_second_orders(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        aom = OpticalElement("Acousto-optic modulator", 140, 100)
        aom.set_aom_order_powers({0: 10, 1: 70, -1: 10, 2: 5, -2: 5})

        segments = trace_laser_beams_with_power(
            [laser, aom], (0, 0, 350, 300)
        )
        order_segments = [segment for segment in segments if segment[0][0] >= 140]

        self.assertEqual(len(order_segments), 5)
        self.assertAlmostEqual(sum(segment[2] for segment in order_segments), 1)
        directions = {
            round((end[1] - start[1]) / (end[0] - start[0]), 6): power
            for start, end, power in order_segments
        }
        self.assertAlmostEqual(directions[0], 0.1)
        self.assertAlmostEqual(
            directions[round(sin(radians(5)) / cos(radians(5)), 6)], 0.7
        )
        self.assertAlmostEqual(
            directions[round(-sin(radians(5)) / cos(radians(5)), 6)], 0.1
        )
        self.assertAlmostEqual(
            directions[
                round(
                    2 * sin(radians(5))
                    / (1 - 4 * sin(radians(5)) ** 2) ** 0.5,
                    6,
                )
            ],
            0.05,
        )
        self.assertAlmostEqual(
            directions[
                round(
                    -2 * sin(radians(5))
                    / (1 - 4 * sin(radians(5)) ** 2) ** 0.5,
                    6,
                )
            ],
            0.05,
        )

    def test_double_pass_accumulates_aom_order_and_transverse_deflection(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        aom = OpticalElement("Acousto-optic modulator", 140, 100)
        aom.set_aom_order_powers({0: 20, 1: 80, -1: 0, 2: 0, -2: 0})
        return_mirror = OpticalElement("Mirror", 197, 102, 0)

        segments = trace_laser_beams_with_aom_orders(
            [laser, aom, return_mirror], (0, 0, 350, 250)
        )
        double_pass_output = next(
            segment
            for segment in segments
            if dict(segment[3]).get(aom) == 2 and segment[0][0] < aom.x
        )
        start, end, polarization, order_state = double_pass_output
        slope = (end[1] - start[1]) / (end[0] - start[0])

        self.assertEqual(dict(order_state)[aom], 2)
        self.assertAlmostEqual(
            abs(polarization[0]) ** 2 + abs(polarization[1]) ** 2, 0.64
        )
        self.assertAlmostEqual(
            slope,
            -2 * sin(radians(5)) / (1 - 4 * sin(radians(5)) ** 2) ** 0.5,
            places=6,
        )

    def test_aom_outputs_split_at_the_center_of_the_crystal(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        aom = OpticalElement("Acousto-optic modulator", 140, 100)

        segments = trace_laser_beams_with_power(
            [laser, aom], (0, 0, 350, 300)
        )
        incoming = next(segment for segment in segments if segment[1][0] == aom.x)
        outgoing = [
            segment
            for segment in segments
            if abs(segment[0][0] - aom.x) < 1e-4
        ]

        self.assertEqual(len(outgoing), 3)
        self.assertEqual(incoming[1], (aom.x, aom.y))
        self.assertTrue(all(abs(start[0] - aom.x) < 1e-4 for start, _, _ in outgoing))

    def test_aom_outputs_can_continue_to_downstream_optics(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        aom = OpticalElement("Acousto-optic modulator", 140, 100)
        iris_y = 100 + (480 - aom.x) * sin(radians(5)) / cos(radians(5))
        iris = OpticalElement("Iris", 480, iris_y)
        iris.set_aperture(0)

        segments = trace_laser_beams_with_power(
            [laser, aom, iris], (0, 0, 600, 400)
        )

        blocked_first_order = [
            segment
            for segment in segments
            if abs(segment[1][0] - 480) < 1e-6
            and abs(segment[1][1] - iris_y) < 1
        ]
        self.assertEqual(len(blocked_first_order), 1)
        self.assertAlmostEqual(blocked_first_order[0][2], 0.8)
        self.assertFalse(
            any(
                start[0] > 480 and abs((end[1] - start[1]) / (end[0] - start[0]) - sin(radians(5)) / cos(radians(5))) < 1e-6
                for start, end, _power in segments
            )
        )

    def test_aom_order_power_and_deflection_validation(self) -> None:
        aom = OpticalElement("Acousto-optic modulator", 100, 100)

        with self.assertRaises(ValueError):
            aom.set_aom_order_powers({0: 80, 1: 30, -1: 0, 2: 0, -2: 0})
        with self.assertRaises(ValueError):
            aom.set_aom_order_powers({0: 10, 1: float("nan"), -1: 0, 2: 0, -2: 0})
        with self.assertRaises(ValueError):
            aom.set_aom_deflection(46)

        aom.set_aom_order_powers({0: 0, 1: 100, -1: 0, 2: 0, -2: 0})
        aom.set_aom_deflection(3.5)
        self.assertEqual(aom.aom_order_powers[1], 100)
        self.assertEqual(aom.aom_deflection_degrees, 3.5)

    def test_closed_iris_absorbs_beam_at_center(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        iris = OpticalElement("Iris", 150, 100)
        iris.set_aperture(0)

        segments = trace_laser_beams([laser, iris], (0, 0, 300, 200))

        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][1][0], 150)

    def test_rotated_iris_rotates_its_opening_with_the_barrier(self) -> None:
        laser = OpticalElement("Laser", 150, 40, 90)
        iris = OpticalElement("Iris", 150, 130, 90)
        iris.set_aperture(16)

        segments = trace_laser_beams([laser, iris], (0, 0, 300, 240))

        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][1][0], 150)
        self.assertAlmostEqual(segments[0][1][1], 240)

    def test_laser_beam_reflects_from_the_mirror_front(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        mirror = OpticalElement("Mirror", 160, 100)

        segments = trace_laser_beams([laser, mirror], (0, 0, 300, 200))

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0][0][0], 68)
        self.assertAlmostEqual(segments[0][1][0], mirror.x - 7)
        self.assertAlmostEqual(segments[0][1][1], 100)
        self.assertAlmostEqual(segments[1][1][0], 0)
        self.assertAlmostEqual(segments[1][1][1], 100)

    def test_laser_beam_does_not_reflect_from_mirror_back(self) -> None:
        laser = OpticalElement("Laser", 240, 100, 180)
        mirror = OpticalElement("Mirror", 160, 100)

        segments = trace_laser_beams([laser, mirror], (0, 0, 300, 200))

        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][0][0], 212)
        self.assertAlmostEqual(segments[0][1][0], 0)

    def test_laser_beam_reflects_from_rotated_mirror(self) -> None:
        laser = OpticalElement("Laser", 50, 100)
        mirror = OpticalElement("Mirror", 150, 110, 45)

        segments = trace_laser_beams([laser, mirror], (0, 0, 300, 200))

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0][1][1], 100)
        self.assertAlmostEqual(segments[1][1][0], segments[1][0][0])
        self.assertAlmostEqual(segments[1][1][1], 0)

    def test_beam_splitter_transmits_and_reflects_beam(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Beam splitter", 150, 100)

        segments = trace_laser_beams([laser, splitter], (0, 0, 300, 200))

        self.assertEqual(len(segments), 3)
        self.assertAlmostEqual(segments[0][0][0], 68)
        self.assertAlmostEqual(segments[0][1][0], 150)
        self.assertAlmostEqual(segments[0][1][1], 100)
        endpoints = [segment[1] for segment in segments[1:]]
        self.assertTrue(
            any(abs(x - 300) < 1e-6 and abs(y - 100) < 1e-6 for x, y in endpoints)
        )
        self.assertTrue(
            any(abs(x - 150) < 1e-6 and abs(y) < 1e-6 for x, y in endpoints)
        )

    def test_beam_splitter_uses_configured_power_ratio(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Beam splitter", 150, 100)
        splitter.reflectivity = 0.3

        segments = trace_laser_beams_with_power(
            [laser, splitter], (0, 0, 300, 200)
        )

        self.assertEqual(len(segments), 3)
        outgoing_powers = sorted(power for _, _, power in segments[1:])
        self.assertAlmostEqual(outgoing_powers[0], 0.3)
        self.assertAlmostEqual(outgoing_powers[1], 0.7)
        self.assertAlmostEqual(sum(outgoing_powers), 1.0)

    def test_polarizing_splitter_transmits_horizontal_polarization(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Polarizing beam splitter", 150, 100)
        laser.set_polarization(1, 0)

        segments = trace_laser_beams_with_polarization(
            [laser, splitter], (0, 0, 300, 200)
        )

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[-1][1][0], 300)
        self.assertAlmostEqual(segments[-1][1][1], 100)
        self.assertEqual(segments[-1][2], (1 + 0j, 0j))

    def test_polarizing_splitter_reflects_vertical_polarization(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Polarizing beam splitter", 150, 100)
        laser.set_polarization(0, 1)

        segments = trace_laser_beams_with_polarization(
            [laser, splitter], (0, 0, 300, 200)
        )

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[-1][1][0], 150)
        self.assertAlmostEqual(segments[-1][1][1], 0)
        self.assertEqual(segments[-1][2], (0j, 1 + 0j))

    def test_polarizing_splitter_separates_circular_polarization(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Polarizing beam splitter", 150, 100)
        laser.set_polarization(1, 1j)

        segments = trace_laser_beams_with_polarization(
            [laser, splitter], (0, 0, 300, 200)
        )
        outgoing = segments[1:]
        powers = sorted(
            abs(polarization[0]) ** 2 + abs(polarization[1]) ** 2
            for _, _, polarization in outgoing
        )

        self.assertEqual(len(outgoing), 2)
        self.assertAlmostEqual(powers[0], 0.5)
        self.assertAlmostEqual(powers[1], 0.5)
        polarizations = [item[2] for item in outgoing]
        self.assertTrue(
            any(
                abs(horizontal.real - 2**-0.5) < 1e-12
                and abs(horizontal.imag) < 1e-12
                and abs(vertical) < 1e-12
                for horizontal, vertical in polarizations
            )
        )
        self.assertTrue(
            any(
                abs(horizontal) < 1e-12
                and abs(vertical.real) < 1e-12
                and abs(vertical.imag - 2**-0.5) < 1e-12
                for horizontal, vertical in polarizations
            )
        )

    def test_nonpolarizing_splitter_preserves_jones_vector(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Beam splitter", 150, 100)
        laser.set_polarization(1, 1j)

        segments = trace_laser_beams_with_polarization(
            [laser, splitter], (0, 0, 300, 200)
        )
        outgoing = [polarization for _, _, polarization in segments[1:]]

        self.assertEqual(len(outgoing), 2)
        for polarization in outgoing:
            self.assertAlmostEqual(polarization[0].real, 0.5)
            self.assertAlmostEqual(polarization[1].imag, 0.5)

    def test_power_is_multiplicative_across_multiple_splitters(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        first_splitter = OpticalElement("Beam splitter", 150, 100)
        first_splitter.reflectivity = 0.25
        second_splitter = OpticalElement("Beam splitter", 230, 100)
        second_splitter.reflectivity = 0.2

        segments = trace_laser_beams_with_power(
            [laser, first_splitter, second_splitter],
            (0, 0, 300, 200),
        )
        terminal_segments = [
            (start, end, power)
            for start, end, power in segments
            if not any(
                abs(end[0] - splitter.x) < 1e-4
                and abs(end[1] - splitter.y) < 1e-4
                for splitter in [first_splitter, second_splitter]
            )
        ]
        powers = sorted(power for _, _, power in terminal_segments)

        self.assertEqual(len(powers), 3)
        self.assertAlmostEqual(powers[0], 0.15)
        self.assertAlmostEqual(powers[1], 0.25)
        self.assertAlmostEqual(powers[2], 0.6)

    def test_beam_color_brightness_scales_with_relative_power(self) -> None:
        full = OpticalTableApp._beam_color(1.0)
        half = OpticalTableApp._beam_color(0.5)
        quarter = OpticalTableApp._beam_color(0.25)

        self.assertEqual(full, "#e53935")
        self.assertGreater(int(half[1:3], 16), int(quarter[1:3], 16))
        self.assertGreater(int(quarter[1:3], 16), 198)

    def test_overlapping_beams_add_power_only_on_shared_segment(self) -> None:
        combined = combine_overlapping_beams(
            [
                ((0, 0), (10, 0), 0.2),
                ((5, 0), (15, 0), 0.4),
            ]
        )

        self.assertEqual(
            [(start, end) for start, end, _power in combined],
            [
                ((0.0, 0.0), (5.0, 0.0)),
                ((5.0, 0.0), (10.0, 0.0)),
                ((10.0, 0.0), (15.0, 0.0)),
            ],
        )
        for actual, expected in zip(
            [power for _start, _end, power in combined], [0.2, 0.6, 0.4]
        ):
            self.assertAlmostEqual(actual, expected)

    def test_beams_traveling_in_opposite_directions_add_when_overlapped(self) -> None:
        combined = combine_overlapping_beams(
            [
                ((0, 0), (10, 0), 0.35),
                ((10, 0), (0, 0), 0.45),
            ]
        )

        self.assertEqual(len(combined), 1)
        self.assertEqual(combined[0][2], 0.8)

    def test_crossing_beams_do_not_combine_outside_their_intersection(self) -> None:
        combined = combine_overlapping_beams(
            [
                ((0, 0), (10, 0), 0.3),
                ((5, -5), (5, 5), 0.4),
            ]
        )

        self.assertEqual(len(combined), 2)
        self.assertCountEqual([segment[2] for segment in combined], [0.3, 0.4])

    def test_stronger_beams_are_drawn_after_weaker_beams(self) -> None:
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.elements = []
        app._palette_drag_element = None
        app._palette_elements = {}
        app._moving = None
        app._hovered = None
        app.selected_elements = []
        weakest = ((150, 100), (250, 100), 0.2)
        strongest = ((150, 200), (250, 200), 0.9)

        with unittest.mock.patch(
            "app.trace_laser_beams_with_power",
            return_value=[strongest, weakest],
        ):
            app._draw_elements()

        drawn_segments = [
            call.args[:4] for call in app.canvas.create_line.call_args_list
        ]
        self.assertEqual(
            drawn_segments,
            [
                (150.0, 100.0, 250.0, 100.0),
                (150.0, 100.0, 250.0, 100.0),
                (150.0, 200.0, 250.0, 200.0),
                (150.0, 200.0, 250.0, 200.0),
            ],
        )

    def test_sidebar_is_raised_above_table_elements_after_drawing(self) -> None:
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(app.TABLE_LEFT)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.elements = []
        app._palette_elements = {}
        app._palette_drag_element = None
        app._moving = None
        app._hovered = None
        app.selected = None
        app.selected_elements = []

        app._draw_elements()

        self.assertEqual(
            app.canvas.tag_raise.call_args,
            unittest.mock.call("palette"),
        )

    def test_rotated_beam_splitter_rotates_reflection_direction(self) -> None:
        laser = OpticalElement("Laser", 40, 100)
        splitter = OpticalElement("Beam splitter", 150, 100, 90)

        segments = trace_laser_beams([laser, splitter], (0, 0, 300, 200))

        self.assertEqual(len(segments), 3)
        self.assertTrue(
            any(
                abs(end[0] - 150) < 1e-6 and abs(end[1] - 200) < 1e-6
                for _, end in segments[1:]
            )
        )

    def test_beam_segment_is_clipped_to_beam_splitter_body(self) -> None:
        splitter = OpticalElement("Beam splitter", 100, 100)

        clipped = clip_segment_to_element(splitter, (50, 100), (150, 100))

        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertEqual(clipped, ((79.0, 100.0), (121.0, 100.0)))

    def test_beam_segment_is_clipped_to_polarizing_splitter_body(self) -> None:
        splitter = OpticalElement("Polarizing beam splitter", 100, 100)

        clipped = clip_segment_to_element(splitter, (50, 100), (150, 100))

        self.assertEqual(clipped, ((79.0, 100.0), (121.0, 100.0)))

    def test_beam_segment_is_clipped_to_lens_body(self) -> None:
        lens = OpticalElement("Lens", 100, 100)

        clipped = clip_segment_to_element(lens, (50, 100), (150, 100))

        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertAlmostEqual(clipped[0][0], 91)
        self.assertAlmostEqual(clipped[1][0], 109)
        self.assertAlmostEqual(clipped[0][1], 100)
        self.assertAlmostEqual(clipped[1][1], 100)

    def test_beam_segment_is_clipped_to_waveplate_body(self) -> None:
        plate = OpticalElement("Quarter-wave plate", 100, 100)

        clipped = clip_segment_to_element(plate, (50, 100), (150, 100))

        self.assertEqual(clipped, ((76.0, 100.0), (124.0, 100.0)))

    def test_beam_segment_is_clipped_to_aom_body(self) -> None:
        aom = OpticalElement("Acousto-optic modulator", 100, 100)

        clipped = clip_segment_to_element(aom, (50, 100), (150, 100))

        self.assertEqual(clipped, ((76.0, 100.0), (124.0, 100.0)))

    def test_dimmed_lens_beam_segment_rotates_with_lens(self) -> None:
        lens = OpticalElement("Lens", 100, 100, 90)

        clipped = clip_segment_to_element(lens, (100, 50), (100, 150))

        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertAlmostEqual(clipped[0][0], 100)
        self.assertAlmostEqual(clipped[1][0], 100)
        self.assertAlmostEqual(clipped[0][1], 91)
        self.assertAlmostEqual(clipped[1][1], 109)

    def test_rotating_laser_updates_beam_direction(self) -> None:
        laser = OpticalElement("Laser", 100, 100, 90)

        segments = trace_laser_beams([laser], (0, 0, 300, 200))

        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][0][0], 100, places=6)
        self.assertAlmostEqual(segments[0][0][1], 128)
        self.assertAlmostEqual(segments[0][1][0], 100, places=6)
        self.assertAlmostEqual(segments[0][1][1], 200)

    def test_rotation_wraps_and_accepts_negative_degrees(self) -> None:
        element = OpticalElement("Mirror", 0, 0, 350)
        element.rotate(15)
        self.assertEqual(element.angle_degrees, 5)

        element.rotate(-10)
        self.assertEqual(element.angle_degrees, 355)

    def test_exact_angles_and_drag_snap_step(self) -> None:
        element = OpticalElement("Mirror", 0, 0)
        element.set_angle(13.7)
        self.assertEqual(element.angle_degrees, 13.7)

        self.assertEqual(OpticalElement.snap_angle(13.7), 22.5)
        self.assertEqual(OpticalElement.snap_angle(357), 0)
        self.assertEqual(OpticalElement.snap_angle(-24), 337.5)

    def test_rotation_handle_moves_with_the_element_angle(self) -> None:
        element = OpticalElement("Mirror", 100, 100)
        handle_x, handle_y = element.rotation_handle_position()
        self.assertAlmostEqual(handle_x, 100)
        self.assertLess(handle_y, 100)
        self.assertTrue(element.rotation_handle_contains(handle_x, handle_y))

        element.set_angle(90)
        handle_x, handle_y = element.rotation_handle_position()
        self.assertGreater(handle_x, element.x)
        self.assertAlmostEqual(handle_y, element.y)

    def test_mirror_rotation_keeps_reflective_side_pivot_fixed(self) -> None:
        mirror = OpticalElement("Mirror", 100, 100)
        pivot_before = (
            mirror.x + mirror.snap_point_offset[0],
            mirror.y + mirror.snap_point_offset[1],
        )

        mirror.set_angle(90)

        pivot_after = (
            mirror.x + mirror.snap_point_offset[0],
            mirror.y + mirror.snap_point_offset[1],
        )
        self.assertAlmostEqual(pivot_after[0], pivot_before[0])
        self.assertAlmostEqual(pivot_after[1], pivot_before[1])
        self.assertAlmostEqual(mirror.x, 93)
        self.assertAlmostEqual(mirror.y, 107)

    def test_mirror_rotation_handle_is_anchored_to_sprite_center(self) -> None:
        mirror = OpticalElement("Mirror", 100, 100)
        handle_before = mirror.rotation_handle_position()
        radius_before = (
            (handle_before[0] - mirror.x) ** 2
            + (handle_before[1] - mirror.y) ** 2
        ) ** 0.5

        mirror.set_angle(90)
        handle_after = mirror.rotation_handle_position()
        radius_after = (
            (handle_after[0] - mirror.x) ** 2
            + (handle_after[1] - mirror.y) ** 2
        ) ** 0.5

        self.assertAlmostEqual(radius_after, radius_before)
        self.assertAlmostEqual(handle_after[0] - mirror.x, radius_before)
        self.assertAlmostEqual(handle_after[1] - mirror.y, 0)

    def test_mirror_rotation_guide_is_straight_from_sprite_center(self) -> None:
        mirror = OpticalElement("Mirror", 100, 100)
        canvas = Mock()
        sprite = Image.new("RGBA", (64, 64), (255, 255, 255, 255))

        with (
            unittest.mock.patch.object(mirror, "_image", return_value=sprite),
            unittest.mock.patch("optical_element.ImageTk.PhotoImage", return_value=object()),
        ):
            mirror.draw(canvas, selected=True)

        line_coords = canvas.create_line.call_args.args
        self.assertAlmostEqual(line_coords[0], 100)
        self.assertEqual(line_coords[0], line_coords[2])
        self.assertIn("rotation_handle", canvas.create_line.call_args.kwargs["tags"])
        self.assertIn("rotation_handle", canvas.create_oval.call_args.kwargs["tags"])

    def test_positions_snap_to_nearest_table_hole(self) -> None:
        self.assertEqual(OpticalTableApp.snap_to_hole(258, 27), (241, 26))
        self.assertEqual(OpticalTableApp.snap_to_hole(274, 43), (276, 26))
        self.assertEqual(OpticalTableApp.snap_to_hole(238, 20), (241, 26))

    def test_zoom_transform_round_trips_table_coordinates(self) -> None:
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(110, 2.5, -83, 47)
        point = (312.5, 178.25)

        screen_point = app._world_to_canvas(*point)
        recovered_point = app._canvas_to_world(*screen_point)

        self.assertAlmostEqual(recovered_point[0], point[0])
        self.assertAlmostEqual(recovered_point[1], point[1])

    def test_zoom_at_pointer_keeps_the_same_table_point_under_pointer(self) -> None:
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(110)
        app.zoom_value = Mock()
        app._draw_table = Mock()
        pointer = (420, 230)
        world_before = app._canvas_to_world(*pointer)

        app._zoom_at(*pointer, 1.5)

        self.assertEqual(app.zoom_factor, 1.5)
        self.assertEqual(app._canvas_to_world(*pointer), world_before)
        app._draw_table.assert_called_once()

    def test_zoom_is_clamped_to_supported_range(self) -> None:
        app = OpticalTableApp.__new__(OpticalTableApp)
        app.view_transform = TableViewTransform(110)
        app.zoom_value = Mock()
        app._draw_table = Mock()

        app._zoom_at(400, 200, 100)
        self.assertEqual(app.zoom_factor, app.MAX_ZOOM)
        app._zoom_at(400, 200, 0.001)
        self.assertEqual(app.zoom_factor, app.MIN_ZOOM)

    def test_mirror_snaps_its_reflective_side_to_a_table_hole(self) -> None:
        mirror = OpticalElement("Mirror", 276, 61)

        center = OpticalTableApp.snap_element_position(mirror, mirror.x, mirror.y)

        self.assertEqual(center, (283, 61))
        face_x, face_y = center[0] + mirror.snap_point_offset[0], center[1] + mirror.snap_point_offset[1]
        self.assertEqual((face_x, face_y), (276, 61))

    def test_rotated_mirror_snaps_reflective_side_at_its_rotation(self) -> None:
        mirror = OpticalElement("Mirror", 276, 61, 90)

        center = OpticalTableApp.snap_element_position(mirror, mirror.x, mirror.y)

        self.assertAlmostEqual(center[0], 276)
        self.assertAlmostEqual(center[1], 68)
        self.assertAlmostEqual(center[0] + mirror.snap_point_offset[0], 276)
        self.assertAlmostEqual(center[1] + mirror.snap_point_offset[1], 61)

    def test_control_modifier_allows_free_positioning(self) -> None:
        element = OpticalElement("Lens", 0, 0)
        offset = (3, 5)

        OpticalTableApp._set_dragged_position(
            element, 279, 47, True, offset
        )
        self.assertEqual((element.x, element.y), (276, 42))

        OpticalTableApp._set_dragged_position(
            element, 279, 47, False, offset
        )
        self.assertEqual((element.x, element.y), (276, 26))

    def test_group_drag_uses_snapped_member_as_anchor(self) -> None:
        anchor = OpticalElement("Mirror", 256, 58)
        grabbed = OpticalElement("Lens", 320, 58)
        anchor.snapped_to_hole = True
        app = object.__new__(OpticalTableApp)
        app._moving = grabbed
        app._move_offset = (0, 0)
        app._group_origins = {anchor: (256, 58), grabbed: (320, 58)}
        app._group_anchor = anchor
        app._group_anchor_was_snapped = True
        app._group_snap_states = {anchor: True, grabbed: False}

        app._move_group(337, 58, free=False)

        self.assertEqual((anchor.x, anchor.y), (283, 61))
        self.assertEqual((grabbed.x, grabbed.y), (347, 61))
        self.assertTrue(anchor.snapped_to_hole)
        self.assertFalse(grabbed.snapped_to_hole)

    def test_group_drag_falls_back_to_grabbed_element_for_snapping(self) -> None:
        other = OpticalElement("Mirror", 560, 200)
        grabbed = OpticalElement("Lens", 500, 200)
        app = object.__new__(OpticalTableApp)
        app._moving = grabbed
        app._move_offset = (0, 0)
        app._group_origins = {other: (560, 200), grabbed: (500, 200)}
        app._group_anchor = grabbed
        app._group_anchor_was_snapped = False
        app._group_snap_states = {other: False, grabbed: False}

        app._move_group(519, 207, free=False)

        self.assertEqual(
            (grabbed.x, grabbed.y), OpticalTableApp.snap_to_hole(519, 207)
        )
        self.assertEqual((other.x - grabbed.x, other.y - grabbed.y), (60, 0))
        self.assertTrue(grabbed.snapped_to_hole)
        self.assertFalse(other.snapped_to_hole)

    def test_control_drag_moves_group_without_snapping(self) -> None:
        anchor = OpticalElement("Mirror", 256, 58)
        grabbed = OpticalElement("Lens", 320, 58)
        anchor.snapped_to_hole = True
        app = object.__new__(OpticalTableApp)
        app._moving = grabbed
        app._move_offset = (0, 0)
        app._group_origins = {anchor: (256, 58), grabbed: (320, 58)}
        app._group_anchor = anchor
        app._group_anchor_was_snapped = True
        app._group_snap_states = {anchor: True, grabbed: False}

        app._move_group(331, 67, free=True)

        self.assertEqual((anchor.x, anchor.y), (267, 67))
        self.assertEqual((grabbed.x, grabbed.y), (331, 67))
        self.assertFalse(anchor.snapped_to_hole)
        self.assertFalse(grabbed.snapped_to_hole)

    def test_clicking_element_without_moving_does_not_snap_it(self) -> None:
        element = OpticalElement("Lens", 500, 200)
        app = OpticalTableApp.__new__(OpticalTableApp)
        app._palette_drag_element = None
        app._selection_box_start = None
        app._moving = element
        app._rotating = None
        app._movement_started = False
        app._move_press_position = (500, 200)
        app._group_origins = {element: (500, 200)}
        app._group_anchor = element
        app._canvas_coordinates = Mock(return_value=(500, 200))
        app._canvas_position = Mock(return_value=(500, 200))
        app._control_is_held = Mock(return_value=False)
        app._move_group = Mock()
        app._set_hovered = Mock()
        app._element_at = Mock(return_value=element)
        app._draw_elements = Mock()

        app._on_global_release(Mock(x_root=500, y_root=200))

        app._move_group.assert_not_called()
        self.assertEqual((element.x, element.y), (500, 200))
        self.assertFalse(element.snapped_to_hole)

    def test_unknown_component_type_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OpticalElement("Telescope", 0, 0)


if __name__ == "__main__":
    unittest.main()
