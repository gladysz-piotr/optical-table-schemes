"""Geometric tracing for laser beams and one-sided mirrors."""

from math import cos, pi, radians, sin

from optical_element import JonesVector, OpticalElement

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]
BeamSegment = tuple[Point, Point]
PoweredBeamSegment = tuple[Point, Point, float]
PolarizedBeamSegment = tuple[Point, Point, JonesVector]
AOMOrderState = tuple[tuple[OpticalElement, int], ...]
AOMOrderedPolarizedBeamSegment = tuple[Point, Point, JonesVector, AOMOrderState]

_EPSILON = 1e-6
_LASER_EMITTER_OFFSET = 28.0
_MIRROR_HALF_LENGTH = 24.0
_BEAM_SPLITTER_HALF_LENGTH = 20.0
_BEAM_SPLITTER_HALF_EXTENT = 21.0
_WAVEPLATE_HALF_WIDTH = 24.0
_WAVEPLATE_HALF_HEIGHT = 10.0
_AOM_HALF_WIDTH = 24.0
_AOM_HALF_HEIGHT = 10.0
_LENS_HALF_WIDTH = 9.0
_LENS_HALF_HEIGHT = 22.0
_MAX_BEAM_SEGMENTS = 512


def _cross(first: Point, second: Point) -> float:
    return first[0] * second[1] - first[1] * second[0]


def _first_interaction(
    origin: Point,
    direction: Point,
    mirrors: list[OpticalElement],
    lenses: list[OpticalElement],
    beam_splitters: list[OpticalElement],
    polarizing_splitters: list[OpticalElement],
    waveplates: list[OpticalElement],
    irises: list[OpticalElement],
    aoms: list[OpticalElement],
) -> tuple[float, OpticalElement, Point, Point, str] | None:
    nearest_hit = None
    for element, interaction in [
        *((mirror, "mirror") for mirror in mirrors),
        *((lens, "lens") for lens in lenses),
        *((splitter, "splitter") for splitter in beam_splitters),
        *((splitter, "polarizing_splitter") for splitter in polarizing_splitters),
        *((plate, "waveplate") for plate in waveplates),
        *((iris, "iris") for iris in irises),
        *((aom, "aom") for aom in aoms),
    ]:
        angle = radians(element.angle_degrees)
        if interaction == "lens":
            cosine, sine = cos(angle), sin(angle)
            dx, dy = origin[0] - element.x, origin[1] - element.y
            local_origin = (
                dx * cosine + dy * sine,
                -dx * sine + dy * cosine,
            )
            local_direction = (
                direction[0] * cosine + direction[1] * sine,
                -direction[0] * sine + direction[1] * cosine,
            )
            if abs(local_direction[0]) < _EPSILON:
                continue
            distance = -local_origin[0] / local_direction[0]
            if distance <= _EPSILON:
                continue
            local_height = (
                local_origin[1] + local_direction[1] * distance
            )
            if abs(local_height) > _LENS_HALF_HEIGHT:
                continue
            point = (
                origin[0] + direction[0] * distance,
                origin[1] + direction[1] * distance,
            )
            if nearest_hit is None or distance < nearest_hit[0]:
                nearest_hit = (distance, element, point, (0.0, 0.0), interaction)
            continue
        if interaction == "aom":
            cosine, sine = cos(angle), sin(angle)
            dx, dy = origin[0] - element.x, origin[1] - element.y
            local_origin = (
                dx * cosine + dy * sine,
                -dx * sine + dy * cosine,
            )
            local_direction = (
                direction[0] * cosine + direction[1] * sine,
                -direction[0] * sine + direction[1] * cosine,
            )
            if abs(local_direction[0]) < _EPSILON:
                continue
            distance = -local_origin[0] / local_direction[0]
            if distance <= _EPSILON:
                continue
            local_height = (
                local_origin[1] + local_direction[1] * distance
            )
            if abs(local_height) > _AOM_HALF_HEIGHT:
                continue
            point = (
                origin[0] + direction[0] * distance,
                origin[1] + direction[1] * distance,
            )
            if nearest_hit is None or distance < nearest_hit[0]:
                nearest_hit = (distance, element, point, (0.0, 0.0), interaction)
            continue
        if interaction == "waveplate":
            cosine, sine = cos(angle), sin(angle)
            dx, dy = origin[0] - element.x, origin[1] - element.y
            local_origin = (
                dx * cosine + dy * sine,
                -dx * sine + dy * cosine,
            )
            local_direction = (
                direction[0] * cosine + direction[1] * sine,
                -direction[0] * sine + direction[1] * cosine,
            )
            entry, exit = float("-inf"), float("inf")
            for position, velocity, half_extent in (
                (local_origin[0], local_direction[0], _WAVEPLATE_HALF_WIDTH),
                (local_origin[1], local_direction[1], _WAVEPLATE_HALF_HEIGHT),
            ):
                if abs(velocity) < _EPSILON:
                    if abs(position) > half_extent:
                        exit = float("-inf")
                        break
                    continue
                first = (-half_extent - position) / velocity
                second = (half_extent - position) / velocity
                entry = max(entry, min(first, second))
                exit = min(exit, max(first, second))
            if exit <= max(entry, _EPSILON):
                continue
            distance = exit
            point = (
                origin[0] + direction[0] * distance,
                origin[1] + direction[1] * distance,
            )
            normal = (0.0, 0.0)
            if nearest_hit is None or distance < nearest_hit[0]:
                nearest_hit = (
                    distance,
                    element,
                    point,
                    normal,
                    interaction,
                )
            continue
        elif interaction == "iris":
            tangent = (-sin(angle), cos(angle))
            normal = (cos(angle), sin(angle))
            face_center = (element.x, element.y)
            half_length = element.IRIS_HALF_LENGTH
        elif interaction in {"splitter", "polarizing_splitter"}:
            tangent_angle = angle - radians(45)
            tangent = (cos(tangent_angle), sin(tangent_angle))
            normal = (-tangent[1], tangent[0])
            face_center = (element.x, element.y)
            half_length = _BEAM_SPLITTER_HALF_LENGTH
        else:
            normal = (-cos(angle), -sin(angle))
            if direction[0] * normal[0] + direction[1] * normal[1] >= -_EPSILON:
                continue
            tangent = (-sin(angle), cos(angle))
            face_offset = element.snap_point_offset
            face_center = (element.x + face_offset[0], element.y + face_offset[1])
            half_length = _MIRROR_HALF_LENGTH

        offset = (face_center[0] - origin[0], face_center[1] - origin[1])
        denominator = _cross(direction, tangent)
        if abs(denominator) < _EPSILON:
            continue

        distance = _cross(offset, tangent) / denominator
        along_surface = _cross(offset, direction) / denominator
        if distance <= _EPSILON or abs(along_surface) > half_length:
            continue
        if (
            interaction == "iris"
            and element.aperture > _EPSILON
            and abs(along_surface) <= element.aperture / 2
        ):
            continue
        if nearest_hit is None or distance < nearest_hit[0]:
            point = (
                origin[0] + direction[0] * distance,
                origin[1] + direction[1] * distance,
            )
            nearest_hit = (
                distance,
                element,
                point,
                normal,
                interaction,
            )
    return nearest_hit


def _refract_at_thin_lens(
    direction: Point, point: Point, element: OpticalElement
) -> Point:
    """Apply the paraxial thin-lens slope change in the lens's local frame."""
    angle = radians(element.angle_degrees)
    cosine, sine = cos(angle), sin(angle)
    local_height = (
        -(point[0] - element.x) * sine
        + (point[1] - element.y) * cosine
    )
    local_dx = direction[0] * cosine + direction[1] * sine
    local_dy = -direction[0] * sine + direction[1] * cosine
    slope = local_dy / abs(local_dx) - local_height / element.focal_length
    normalization = (1 + slope * slope) ** 0.5
    local_outgoing = (
        (1 if local_dx > 0 else -1) / normalization,
        slope / normalization,
    )
    return (
        local_outgoing[0] * cosine - local_outgoing[1] * sine,
        local_outgoing[0] * sine + local_outgoing[1] * cosine,
    )


def _aom_output_direction(
    direction: Point, element: OpticalElement, order: int
) -> Point | None:
    """Apply a diffraction order as a signed transverse momentum change."""
    angle = radians(element.angle_degrees)
    cosine, sine = cos(angle), sin(angle)
    local_x = direction[0] * cosine + direction[1] * sine
    local_y = -direction[0] * sine + direction[1] * cosine
    output_y = local_y + order * sin(radians(element.aom_deflection_degrees))
    if abs(output_y) >= 1:
        return None
    output_x = (1 if local_x >= 0 else -1) * (1 - output_y * output_y) ** 0.5
    return (
        output_x * cosine - output_y * sine,
        output_x * sine + output_y * cosine,
    )


def clip_segment_to_element(
    element: OpticalElement,
    start: Point,
    end: Point,
) -> BeamSegment | None:
    """Clip a beam segment to the body of a lens or beam splitter."""
    angle = radians(element.angle_degrees)
    cosine, sine = cos(angle), sin(angle)

    def to_local(point: Point) -> Point:
        dx, dy = point[0] - element.x, point[1] - element.y
        return dx * cosine + dy * sine, -dx * sine + dy * cosine

    local_start, local_end = to_local(start), to_local(end)
    dx = local_end[0] - local_start[0]
    dy = local_end[1] - local_start[1]
    if element.kind in {"Beam splitter", "Polarizing beam splitter"}:
        lower, upper = 0.0, 1.0
        for p, q in (
            (-dx, local_start[0] + _BEAM_SPLITTER_HALF_EXTENT),
            (dx, _BEAM_SPLITTER_HALF_EXTENT - local_start[0]),
            (-dy, local_start[1] + _BEAM_SPLITTER_HALF_EXTENT),
            (dy, _BEAM_SPLITTER_HALF_EXTENT - local_start[1]),
        ):
            if abs(p) < _EPSILON:
                if q < 0:
                    return None
                continue
            ratio = q / p
            if p < 0:
                lower = max(lower, ratio)
            else:
                upper = min(upper, ratio)
            if lower > upper:
                return None
    elif element.kind in {
        "Half-wave plate",
        "Quarter-wave plate",
        "Acousto-optic modulator",
    }:
        half_width, half_height = (
            (_AOM_HALF_WIDTH, _AOM_HALF_HEIGHT)
            if element.kind == "Acousto-optic modulator"
            else (_WAVEPLATE_HALF_WIDTH, _WAVEPLATE_HALF_HEIGHT)
        )
        lower, upper = 0.0, 1.0
        for p, q in (
            (-dx, local_start[0] + half_width),
            (dx, half_width - local_start[0]),
            (-dy, local_start[1] + half_height),
            (dy, half_height - local_start[1]),
        ):
            if abs(p) < _EPSILON:
                if q < 0:
                    return None
                continue
            ratio = q / p
            if p < 0:
                lower = max(lower, ratio)
            else:
                upper = min(upper, ratio)
            if lower > upper:
                return None
    elif element.kind == "Lens":
        rx_squared = _LENS_HALF_WIDTH**2
        ry_squared = _LENS_HALF_HEIGHT**2
        quadratic = dx * dx / rx_squared + dy * dy / ry_squared
        linear = (
            2 * local_start[0] * dx / rx_squared
            + 2 * local_start[1] * dy / ry_squared
        )
        constant = (
            local_start[0] ** 2 / rx_squared
            + local_start[1] ** 2 / ry_squared
            - 1
        )
        discriminant = linear * linear - 4 * quadratic * constant
        if quadratic < _EPSILON or discriminant < 0:
            if constant > 0:
                return None
            lower, upper = 0.0, 1.0
        else:
            root = discriminant**0.5
            lower = max(0.0, (-linear - root) / (2 * quadratic))
            upper = min(1.0, (-linear + root) / (2 * quadratic))
            if lower > upper:
                return None
    else:
        return None

    def to_world(ratio: float) -> Point:
        local_x = local_start[0] + dx * ratio
        local_y = local_start[1] + dy * ratio
        return (
            element.x + local_x * cosine - local_y * sine,
            element.y + local_x * sine + local_y * cosine,
        )

    return to_world(lower), to_world(upper)


def _distance_to_bounds(origin: Point, direction: Point, bounds: Bounds) -> float:
    left, top, right, bottom = bounds
    distances = []
    if direction[0] > _EPSILON:
        distances.append((right - origin[0]) / direction[0])
    elif direction[0] < -_EPSILON:
        distances.append((left - origin[0]) / direction[0])
    if direction[1] > _EPSILON:
        distances.append((bottom - origin[1]) / direction[1])
    elif direction[1] < -_EPSILON:
        distances.append((top - origin[1]) / direction[1])
    positive_distances = [distance for distance in distances if distance >= 0]
    return min(positive_distances) if positive_distances else 0


def trace_laser_beams_with_aom_orders(
    elements: list[OpticalElement],
    bounds: Bounds,
    max_reflections: int = 32,
) -> list[AOMOrderedPolarizedBeamSegment]:
    """Trace beam paths with polarization and accumulated order per AOM."""
    mirrors = [element for element in elements if element.kind == "Mirror"]
    lenses = [element for element in elements if element.kind == "Lens"]
    beam_splitters = [
        element for element in elements if element.kind == "Beam splitter"
    ]
    waveplates = [
        element
        for element in elements
        if element.kind in {"Half-wave plate", "Quarter-wave plate"}
    ]
    polarizing_splitters = [
        element
        for element in elements
        if element.kind == "Polarizing beam splitter"
    ]
    irises = [element for element in elements if element.kind == "Iris"]
    aoms = [
        element for element in elements if element.kind == "Acousto-optic modulator"
    ]
    segments: list[AOMOrderedPolarizedBeamSegment] = []

    for laser in (element for element in elements if element.kind == "Laser"):
        angle = radians(laser.angle_degrees)
        direction = (cos(angle), sin(angle))
        origin = (
            laser.x + direction[0] * _LASER_EMITTER_OFFSET,
            laser.y + direction[1] * _LASER_EMITTER_OFFSET,
        )
        pending_rays = [(origin, direction, 0, laser.polarization, {})]

        while pending_rays and len(segments) < _MAX_BEAM_SEGMENTS:
            origin, direction, interactions, polarization, aom_orders = pending_rays.pop()
            while interactions <= max_reflections and len(segments) < _MAX_BEAM_SEGMENTS:
                hit = _first_interaction(
                    origin,
                    direction,
                    mirrors,
                    lenses,
                    beam_splitters,
                    polarizing_splitters,
                    waveplates,
                    irises,
                    aoms,
                )
                edge_distance = _distance_to_bounds(origin, direction, bounds)
                if hit is None or edge_distance < hit[0]:
                    end = (
                        origin[0] + direction[0] * edge_distance,
                        origin[1] + direction[1] * edge_distance,
                    )
                    segments.append(
                        (origin, end, polarization, tuple(aom_orders.items()))
                    )
                    break

                _, element, end, normal, interaction = hit
                segments.append(
                    (origin, end, polarization, tuple(aom_orders.items()))
                )
                projection = direction[0] * normal[0] + direction[1] * normal[1]
                reflected = (
                    direction[0] - 2 * projection * normal[0],
                    direction[1] - 2 * projection * normal[1],
                )
                reflected_origin = (
                    end[0] + reflected[0] * _EPSILON * 10,
                    end[1] + reflected[1] * _EPSILON * 10,
                )
                interactions += 1
                if interaction == "iris":
                    break
                if interaction == "waveplate":
                    polarization = apply_waveplate(polarization, element)
                    origin = (
                        end[0] + direction[0] * _EPSILON * 10,
                        end[1] + direction[1] * _EPSILON * 10,
                    )
                    continue
                if interaction == "lens":
                    direction = _refract_at_thin_lens(direction, end, element)
                    origin = (
                        end[0] + direction[0] * _EPSILON * 10,
                        end[1] + direction[1] * _EPSILON * 10,
                    )
                    continue
                if interaction == "aom":
                    for order, percentage in element.aom_order_powers.items():
                        if (
                            percentage <= 0
                            or len(segments) + len(pending_rays) >= _MAX_BEAM_SEGMENTS
                        ):
                            continue
                        output_direction = _aom_output_direction(
                            direction, element, order
                        )
                        if output_direction is None:
                            continue
                        output_origin = (
                            end[0] + output_direction[0] * _EPSILON * 10,
                            end[1] + output_direction[1] * _EPSILON * 10,
                        )
                        scale = (percentage / 100) ** 0.5
                        order_polarization = (
                            polarization[0] * scale,
                            polarization[1] * scale,
                        )
                        output_orders = dict(aom_orders)
                        output_orders[element] = output_orders.get(element, 0) + order
                        pending_rays.append(
                            (
                                output_origin,
                                output_direction,
                                interactions,
                                order_polarization,
                                output_orders,
                            )
                        )
                    break
                if interaction != "mirror":
                    if interaction == "polarizing_splitter":
                        reflected_polarization = (0j, polarization[1])
                        transmitted_polarization = (polarization[0], 0j)
                    else:
                        reflected_scale = element.reflectivity**0.5
                        transmitted_scale = (1 - element.reflectivity) ** 0.5
                        reflected_polarization = (
                            polarization[0] * reflected_scale,
                            polarization[1] * reflected_scale,
                        )
                        transmitted_polarization = (
                            polarization[0] * transmitted_scale,
                            polarization[1] * transmitted_scale,
                        )
                    transmitted_origin = (
                        end[0] + direction[0] * _EPSILON * 10,
                        end[1] + direction[1] * _EPSILON * 10,
                    )
                    if len(segments) + len(pending_rays) < _MAX_BEAM_SEGMENTS:
                        if polarization_power(reflected_polarization) > _EPSILON:
                            pending_rays.append(
                                (
                                    reflected_origin,
                                    reflected,
                                    interactions,
                                    reflected_polarization,
                                    dict(aom_orders),
                                )
                            )
                    if polarization_power(transmitted_polarization) > _EPSILON:
                        origin = transmitted_origin
                        polarization = transmitted_polarization
                    else:
                        break
                else:
                    origin, direction = reflected_origin, reflected

    return segments


def trace_laser_beams_with_polarization(
    elements: list[OpticalElement],
    bounds: Bounds,
    max_reflections: int = 32,
) -> list[PolarizedBeamSegment]:
    """Trace beam paths while retaining their Jones vector after each interaction."""
    return [
        (start, end, polarization)
        for start, end, polarization, _orders in trace_laser_beams_with_aom_orders(
            elements, bounds, max_reflections
        )
    ]


def apply_waveplate(
    polarization: JonesVector, element: OpticalElement
) -> JonesVector:
    """Apply the ideal Jones matrix for a plate with its fast axis at theta."""
    retardance = pi if element.kind == "Half-wave plate" else pi / 2
    theta = radians(element.fast_axis_degrees)
    cosine, sine = cos(theta), sin(theta)
    fast_component = cosine * polarization[0] + sine * polarization[1]
    slow_component = -sine * polarization[0] + cosine * polarization[1]
    phased_slow_component = complex(cos(retardance), sin(retardance)) * slow_component
    return (
        cosine * fast_component - sine * phased_slow_component,
        sine * fast_component + cosine * phased_slow_component,
    )


def polarization_power(polarization: JonesVector) -> float:
    """Return intensity relative to a unit-power source beam."""
    return abs(polarization[0]) ** 2 + abs(polarization[1]) ** 2


def trace_laser_beams_with_power(
    elements: list[OpticalElement],
    bounds: Bounds,
    max_reflections: int = 32,
) -> list[PoweredBeamSegment]:
    """Trace beam paths and relative power without returning polarization."""
    return [
        (start, end, polarization_power(polarization))
        for start, end, polarization in trace_laser_beams_with_polarization(
            elements, bounds, max_reflections
        )
    ]


def trace_laser_beams(
    elements: list[OpticalElement],
    bounds: Bounds,
    max_reflections: int = 32,
) -> list[BeamSegment]:
    """Trace beam paths without returning their relative power."""
    return [
        (start, end)
        for start, end, _ in trace_laser_beams_with_power(
            elements, bounds, max_reflections
        )
    ]
