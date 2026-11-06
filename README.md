# Optical Table Layout

A small desktop layout editor for arranging schematic optics on a perforated
optical breadboard. It uses Tkinter and Pillow.

The component sprites are separate PNG files in
[`assets/optical_elements/`](./assets/optical_elements/). To change how an
element looks, replace its PNG with another image of the same name. The image
filenames are listed in `OpticalElement.SPRITES` in
[`optical_element.py`](./optical_element.py).

Install the image dependency with:

```powershell
python -m pip install -r requirements.txt
```

## Run

From this directory, run:

```powershell
python app.py
```

The narrow palette shows component sprites only; hover over a sprite to see its
name. Drag an element directly from the palette onto the table. Drag placed
elements to move them; their centers snap to the nearest table hole by default,
except mirrors, whose reflective-side centers snap to holes.
Hold Ctrl while dragging or releasing to place an element freely. Drag on an empty
area of the table to draw a selection box; drag any selected element to move the
group. Group movement snaps using a selected element already snapped to a hole,
or the grabbed element if none are snapped. All selected elements highlight
while the group is dragged. A selection box selects elements whose centers are
inside it. Hovered elements are highlighted, and dragged elements grow slightly
until dropped. Use Ctrl+C and Ctrl+V to duplicate the selected element or group;
the copies are slightly offset and selected so they can be moved immediately.
Select a single element and drag its circular handle to rotate it in
22.5-degree steps; hold Ctrl while rotating for a free angle. To set a precise
angle directly, use the compact angle control shown beside the selected
element and press Enter or click Set. Press `R` to rotate by 22.5 degrees or
`Delete` to remove the selected element or group.
Use the mouse wheel over the table or the `+`/`−` toolbar buttons to zoom
between 50% and 400%. Wheel zoom stays centered on the pointer; `Reset zoom`
returns to the full-table view. Hold Ctrl while moving an element to place it
without snapping, which is especially useful when zoomed in.

Laser elements emit a red beam from their red end. The beam updates as elements
are moved or rotated, reflects from mirror fronts, and splits into transmitted
and reflected rays at beam splitters. The beam is slightly dimmer while passing
through lenses and beam splitters. Select one beam splitter and use the
`Reflect %` control to set the reflected fraction; the remaining power is
transmitted. Beam brightness tracks the power remaining relative to the laser
source. Mirrors rotate around the center of their reflective face.

Laser polarization is represented as a normalized complex Jones vector
`(Ex, Ey)`. Select a laser and enter its horizontal and vertical components in
the `Jones (Ex; Ey)` field, separated by a semicolon (for example
`1+0j; 0+1j` for circular polarization), then click Apply. A polarizing beam
splitter transmits the horizontal component and reflects the vertical
component; the resulting polarization and relative power are retained along
each outgoing path. Ordinary beam splitters preserve polarization while
applying their configured power ratio.

Lenses use a paraxial thin-lens model. Select a lens and set its signed focal
length in canvas pixels: positive values converge, negative values diverge, and
zero is not allowed. A ray passing through the optical center continues straight;
off-axis rays change slope by `-height / focal_length` in the lens's rotated
coordinate system. For example, a parallel ray 10 pixels above the axis focuses
50 pixels beyond a `+50 px` lens.

The iris is drawn as a solid, rotatable line with a central opening. Select it
to show the `Iris opening` slider; opening width ranges from 0 to 40 canvas
pixels. Rays through the opening continue, while rays striking the solid
portion are absorbed.

Half-wave and quarter-wave plates apply ideal Jones retarders to the beam.
Their schematic rectangles are labeled `λ/2` and `λ/4`. Select a plate and
set its `Fast axis°` independently from its table orientation; any angle from
0 to 360 degrees is accepted, including fractional degrees. The fast-axis angle
is measured relative to the Jones `(Ex, Ey)` basis, with 0 degrees along `Ex`;
360 degrees is equivalent to 0 degrees.

The acousto-optic modulator splits each incident beam into the 0, ±1, and ±2
diffraction orders. Select an AOM to set the first-order deflection angle; the
angle can be 0–45°. The model applies each signed order as a transverse
wave-vector shift, so higher orders and repeated passes accumulate naturally;
the ±2 order is approximately twice the first-order angle near the optical
axis. Set the order powers as five comma-separated percentages in the displayed
order `0, +1, -1, +2, -2`. The defaults are
`10, 80, 10, 0, 0`, favoring the +1 order. The percentages must total at most
100%; any remaining power is absorbed. Each output beam keeps its incident
polarization, and its brightness reflects its assigned power. This geometric
model records the accumulated signed order for each AOM along every ray, but
does not convert it to an optical frequency or simulate wavelength-dependent
refraction.

All components are instances of the shared `OpticalElement` class. It loads
the matching sprite, rotates it, and displays it on the canvas.

## Test

```powershell
python -m unittest discover -s tests -v
```
