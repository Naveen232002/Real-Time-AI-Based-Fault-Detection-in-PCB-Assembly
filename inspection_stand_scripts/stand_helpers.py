
import math

import adsk.core
import adsk.fusion

POINT = adsk.core.Point3D.create
VALUE = adsk.core.ValueInput.createByString
HORIZONTAL = adsk.fusion.DimensionOrientations.HorizontalDimensionOrientation
VERTICAL = adsk.fusion.DimensionOrientations.VerticalDimensionOrientation
NEW_BODY = adsk.fusion.FeatureOperations.NewBodyFeatureOperation
JOIN = adsk.fusion.FeatureOperations.JoinFeatureOperation
CUT = adsk.fusion.FeatureOperations.CutFeatureOperation
POSITIVE = adsk.fusion.ExtentDirections.PositiveExtentDirection
NEGATIVE = adsk.fusion.ExtentDirections.NegativeExtentDirection


def get_design():
    return adsk.fusion.Design.cast(adsk.core.Application.get().activeProduct)


def collection(items):
    result = adsk.core.ObjectCollection.create()
    for item in items:
        result.add(item)
    return result


def find_component(design, name):
    for component in design.allComponents:
        if component.name == name:
            return component
    raise RuntimeError('component not found: ' + name)


def new_component(parent, name):
    occurrence = parent.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    occurrence.component.name = name
    return occurrence


def offset_plane(component, base_plane, expression, name):
    plane_input = component.constructionPlanes.createInput()
    plane_input.setByOffset(base_plane, VALUE(expression))
    plane = component.constructionPlanes.add(plane_input)
    plane.name = name
    return plane


class Draft:
    """Sketch helper.

    Geometry is placed numerically from signed expressions in sketch coordinates (u, v) and is then
    driven by dimensions that carry the same expressions, so every size and position follows the
    user parameters. A negative coordinate is written as '-(expression)'.
    """

    def __init__(self, design, component, plane, name):
        self.units = design.unitsManager
        self.sketch = component.sketches.add(plane)
        self.sketch.name = name
        curves = self.sketch.sketchCurves
        self.lines = curves.sketchLines
        self.circles = curves.sketchCircles
        self.constraints = self.sketch.geometricConstraints
        self.dimensions = self.sketch.sketchDimensions
        self.origin = self.sketch.originPoint
        self.text_step = 0
        self.jitter_step = 0

    def value(self, expression):
        return self.units.evaluateExpression(expression, 'mm')

    def magnitude(self, expression):
        text = expression.strip()
        if not text.startswith('-'):
            return text
        inner = text[1:].strip()
        if abs(self.value(inner) + self.value(text)) > 1e-9:
            raise ValueError('write a negative coordinate as -(expression): ' + expression)
        return inner

    def _text_offset(self):
        # stagger dimension texts so that they stay readable when the sketch is edited
        self.text_step = (self.text_step + 1) % 4
        return 0.25 + 0.2 * self.text_step

    def _start_position(self, reference, u_expression, v_expression):
        """Initial numeric position, nudged a fraction of a millimetre away from the reference.

        Fusion refuses a second origin dimension for a point that is created exactly in line with an
        already dimensioned point, so geometry starts slightly off and the dimensions pull it into place.
        """
        self.jitter_step += 1
        nudge_u = 0.011 * (self.jitter_step % 4 + 1)
        nudge_v = 0.013 * (self.jitter_step % 3 + 1)
        offset_u = self.value(u_expression)
        offset_v = self.value(v_expression)
        u = reference.geometry.x + offset_u + (nudge_u if offset_u >= 0 else -nudge_u)
        v = reference.geometry.y + offset_v + (nudge_v if offset_v >= 0 else -nudge_v)
        return u, v

    def distance(self, point_a, point_b, orientation, expression):
        a = point_a.geometry
        b = point_b.geometry
        offset = self._text_offset()
        if orientation == HORIZONTAL:
            text_point = POINT((a.x + b.x) / 2, min(a.y, b.y) - offset, 0)
        else:
            text_point = POINT(min(a.x, b.x) - offset, (a.y + b.y) / 2, 0)
        dimension = self.dimensions.addDistanceDimension(point_a, point_b, orientation, text_point)
        dimension.parameter.expression = expression
        return dimension

    def locate(self, point, u_expression, v_expression, reference=None):
        """Drive a point from a reference point (default: sketch origin) with signed offsets."""
        reference = reference or self.origin
        if abs(self.value(u_expression)) < 1e-7:
            self.constraints.addVerticalPoints(reference, point)
        else:
            self.distance(reference, point, HORIZONTAL, self.magnitude(u_expression))
        if abs(self.value(v_expression)) < 1e-7:
            self.constraints.addHorizontalPoints(reference, point)
        else:
            self.distance(reference, point, VERTICAL, self.magnitude(v_expression))

    def rectangle(self, u_expression, v_expression, width_expression, height_expression, reference=None):
        """Axis-aligned rectangle from its lower-left corner; returns (bottom, right, top, left)."""
        reference = reference or self.origin
        u0, v0 = self._start_position(reference, u_expression, v_expression)
        u1 = u0 + self.value(width_expression)
        v1 = v0 + self.value(height_expression)
        created = self.lines.addTwoPointRectangle(POINT(u0, v0, 0), POINT(u1, v1, 0))
        bottom, right, top, left = (created.item(index) for index in range(4))
        self.constraints.addHorizontal(bottom)
        self.constraints.addHorizontal(top)
        self.constraints.addVertical(left)
        self.constraints.addVertical(right)
        self.distance(bottom.startSketchPoint, bottom.endSketchPoint, HORIZONTAL, width_expression)
        self.distance(left.startSketchPoint, left.endSketchPoint, VERTICAL, height_expression)
        self.locate(bottom.startSketchPoint, u_expression, v_expression, reference)
        return bottom, right, top, left

    def circle(self, u_expression, v_expression, diameter_expression=None, equal_to=None, reference=None):
        """Circle located from a reference point; sized by a diameter dimension or equal to another circle."""
        reference = reference or self.origin
        u, v = self._start_position(reference, u_expression, v_expression)
        if equal_to is not None:
            radius = equal_to.radius
        else:
            radius = self.value(diameter_expression) / 2
        circle = self.circles.addByCenterRadius(POINT(u, v, 0), radius)
        if equal_to is not None:
            self.constraints.addEqual(circle, equal_to)
        else:
            text_point = POINT(u + radius * 0.8, v + radius * 0.8 + 0.2, 0)
            dimension = self.dimensions.addDiameterDimension(circle, text_point)
            dimension.parameter.expression = diameter_expression
        self.locate(circle.centerSketchPoint, u_expression, v_expression, reference)
        return circle

    def concentric_circle(self, existing_circle, diameter_expression=None, equal_to=None):
        """Circle that shares the centre point of an existing circle or arc (a hole in a boss)."""
        if equal_to is not None:
            radius = equal_to.radius
        else:
            radius = self.value(diameter_expression) / 2
        circle = self.circles.addByCenterRadius(existing_circle.centerSketchPoint, radius)
        if equal_to is not None:
            self.constraints.addEqual(circle, equal_to)
        else:
            centre = existing_circle.centerSketchPoint.geometry
            text_point = POINT(centre.x + radius * 0.8, centre.y + radius * 0.8 + 0.15, 0)
            dimension = self.dimensions.addDiameterDimension(circle, text_point)
            dimension.parameter.expression = diameter_expression
        return circle

    def polyline(self, corners, reference=None):
        """Closed chain of lines through signed (u, v) expressions; returns (lines, points).

        Only the connectivity is created here; the caller adds the constraints and dimensions that
        express the intent of the shape.
        """
        reference = reference or self.origin
        positions = [self._start_position(reference, u, v) for u, v in corners]
        lines = []
        first_line = self.lines.addByTwoPoints(POINT(positions[0][0], positions[0][1], 0), POINT(positions[1][0], positions[1][1], 0))
        lines.append(first_line)
        for position in positions[2:]:
            lines.append(self.lines.addByTwoPoints(lines[-1].endSketchPoint, POINT(position[0], position[1], 0)))
        lines.append(self.lines.addByTwoPoints(lines[-1].endSketchPoint, first_line.startSketchPoint))
        points = [line.startSketchPoint for line in lines]
        return lines, points

    def profiles(self):
        return [self.sketch.profiles.item(index) for index in range(self.sketch.profiles.count)]

    def profiles_excluding(self, hole_circles):
        """All profiles except those lying inside one of the given circles (keeps holes open)."""
        kept = []
        for profile in self.profiles():
            box = profile.boundingBox
            inside_hole = False
            for circle in hole_circles:
                centre = circle.centerSketchPoint.geometry
                radius = circle.radius + 1e-6
                if (box.minPoint.x >= centre.x - radius and box.maxPoint.x <= centre.x + radius
                        and box.minPoint.y >= centre.y - radius and box.maxPoint.y <= centre.y + radius):
                    inside_hole = True
                    break
            if not inside_hole:
                kept.append(profile)
        return kept

    def profiles_except_discs(self, diameter_expression):
        """All profiles except plain discs of the given diameter (used to leave holes open)."""
        target_area = math.pi * (self.value(diameter_expression) / 2) ** 2
        kept = []
        for profile in self.profiles():
            area = profile.areaProperties(adsk.fusion.CalculationAccuracy.MediumCalculationAccuracy).area
            is_disc = abs(area - target_area) < 1e-4 * max(target_area, 1e-6) + 1e-7 and profile.profileLoops.count == 1
            if not is_disc:
                kept.append(profile)
        return kept

    def report(self):
        return '{}: profiles={} dims={} fully_constrained={}'.format(
            self.sketch.name, self.sketch.profiles.count, self.dimensions.count, self.sketch.isFullyConstrained
        )


def extrude(component, profiles, operation, name, distance=None, direction=POSITIVE, symmetric=False,
            through_all=False, both_sides=False, bodies=None):
    features = component.features.extrudeFeatures
    extrude_input = features.createInput(collection(profiles), operation)
    if through_all and both_sides:
        extrude_input.setTwoSidesExtent(
            adsk.fusion.ThroughAllExtentDefinition.create(),
            adsk.fusion.ThroughAllExtentDefinition.create(),
        )
    elif through_all:
        extrude_input.setOneSideExtent(adsk.fusion.ThroughAllExtentDefinition.create(), direction)
    elif symmetric:
        extrude_input.setSymmetricExtent(VALUE(distance), True)
    else:
        extrude_input.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(VALUE(distance)), direction)
    if bodies is not None:
        extrude_input.participantBodies = bodies
    feature = features.add(extrude_input)
    feature.name = name
    return feature


def vertical_edges_at(body, corners_mm, tolerance_mm=0.02):
    """Straight edges parallel to Z whose XY position matches one of the given points (mm)."""
    found = []
    for edge in body.edges:
        if edge.geometry.curveType != adsk.core.Curve3DTypes.Line3DCurveType:
            continue
        start = edge.startVertex.geometry
        end = edge.endVertex.geometry
        if abs(start.x - end.x) > 1e-6 or abs(start.y - end.y) > 1e-6:
            continue
        for corner_x, corner_y in corners_mm:
            if abs(start.x * 10 - corner_x) < tolerance_mm and abs(start.y * 10 - corner_y) < tolerance_mm:
                found.append(edge)
                break
    return found


def fillet(component, edges, radius_expression, name):
    features = component.features.filletFeatures
    fillet_input = features.createInput()
    fillet_input.edgeSetInputs.addConstantRadiusEdgeSet(collection(edges), VALUE(radius_expression), False)
    feature = features.add(fillet_input)
    feature.name = name
    return feature


def chamfer(component, edges, distance_expression, name):
    features = component.features.chamferFeatures
    chamfer_input = features.createInput2()
    chamfer_input.chamferEdgeSets.addEqualDistanceChamferEdgeSet(collection(edges), VALUE(distance_expression), False)
    feature = features.add(chamfer_input)
    feature.name = name
    return feature


def circular_edges_at(body, centres_mm, z_mm, radius_mm, tolerance_mm=0.02):
    """Circular edges with the given radius whose centre matches (x, y) at height z (all mm)."""
    found = []
    for edge in body.edges:
        geometry = edge.geometry
        if geometry.curveType not in (adsk.core.Curve3DTypes.Circle3DCurveType, adsk.core.Curve3DTypes.Arc3DCurveType):
            continue
        if abs(geometry.radius * 10 - radius_mm) > tolerance_mm:
            continue
        centre = geometry.center
        if abs(centre.z * 10 - z_mm) > tolerance_mm:
            continue
        for centre_x, centre_y in centres_mm:
            if abs(centre.x * 10 - centre_x) < tolerance_mm and abs(centre.y * 10 - centre_y) < tolerance_mm:
                found.append(edge)
                break
    return found


def body_report(body):
    box = body.boundingBox
    return '{}: volume={:.2f} cm3, faces={}, bbox mm=({:.2f},{:.2f},{:.2f})..({:.2f},{:.2f},{:.2f}), solid={}'.format(
        body.name,
        body.volume,
        body.faces.count,
        box.minPoint.x * 10, box.minPoint.y * 10, box.minPoint.z * 10,
        box.maxPoint.x * 10, box.maxPoint.y * 10, box.maxPoint.z * 10,
        body.isSolid,
    )


# ---------------------------------------------------------------------------------------------
# Additions for the B-CAMS-IMX inspection stand
# ---------------------------------------------------------------------------------------------

MARKER_GROUP = 'vector'
MARKER_NAME = 'design'
MARKER_VALUE = 'bcams-inspection-stand'
HEALTHY = adsk.fusion.FeatureHealthStates.HealthyFeatureHealthState


def get_stand_design():
    """Active design, verified to be the inspection stand (never another open document)."""
    app = adsk.core.Application.get()
    design = adsk.fusion.Design.cast(app.activeProduct)
    if design is None:
        raise RuntimeError('no active Fusion design')
    marker = design.rootComponent.attributes.itemByName(MARKER_GROUP, MARKER_NAME)
    if marker is None or marker.value != MARKER_VALUE:
        raise RuntimeError('active document is not the inspection stand: ' + app.activeDocument.name)
    return design


def negate(expression):
    """Signed expression in the '-( ... )' form the Draft helper expects for negative coordinates."""
    text = expression.strip()
    if text.startswith('-(') and text.endswith(')'):
        return text[2:-1].strip()
    return '-( {} )'.format(text)


class Frame:
    """Maps world-axis expressions to sketch (u, v) expressions for a sketch on a principal plane."""

    def __init__(self, sketch):
        self.axes = []
        for direction in (sketch.xDirection, sketch.yDirection):
            components = (direction.x, direction.y, direction.z)
            index = max(range(3), key=lambda item: abs(components[item]))
            length = math.sqrt(sum(value * value for value in components))
            if abs(abs(components[index]) / length - 1) > 1e-6:
                raise RuntimeError('sketch axes are not aligned with the model axes')
            self.axes.append((index, 1 if components[index] > 0 else -1))
        u_axis = sketch.xDirection
        v_axis = sketch.yDirection
        normal = u_axis.crossProduct(v_axis)
        normal.normalize()
        self.normal = (round(normal.x), round(normal.y), round(normal.z))

    def uv(self, x=None, y=None, z=None):
        world = (x, y, z)
        result = []
        for index, sign in self.axes:
            expression = world[index]
            if expression is None:
                raise ValueError('missing expression for model axis {}'.format('XYZ'[index]))
            result.append(expression if sign > 0 else negate(expression))
        return tuple(result)

    def sign(self, axis_letter):
        """Sign of the sketch axis that runs along the given model axis."""
        target = 'XYZ'.index(axis_letter)
        for index, sign in self.axes:
            if index == target:
                return sign
        raise ValueError('model axis {} is not in this sketch plane'.format(axis_letter))

    def direction_along(self, axis_letter, positive=True):
        """Extent direction that moves along +axis (or -axis) for a sketch whose normal is that axis."""
        target = 'XYZ'.index(axis_letter)
        component = self.normal[target]
        if component == 0:
            raise ValueError('sketch normal is not along model axis ' + axis_letter)
        return POSITIVE if (component > 0) == positive else NEGATIVE

    def describe(self):
        return 'u = {}{}, v = {}{}, normal = {}'.format(
            '+' if self.axes[0][1] > 0 else '-', 'XYZ'[self.axes[0][0]],
            '+' if self.axes[1][1] > 0 else '-', 'XYZ'[self.axes[1][0]], self.normal)


def axis_plane(component, base_plane, expression, name, axis_letter):
    """Offset plane that ends up at +expression along the given model axis, whatever the base normal is."""
    plane = offset_plane(component, base_plane, expression, name)
    origin = plane.geometry.origin
    actual = (origin.x, origin.y, origin.z)['XYZ'.index(axis_letter)]
    expected = get_design().unitsManager.evaluateExpression(expression, 'mm')
    if abs(actual - expected) > 1e-6:
        plane.definition.offset.expression = negate(expression)
        origin = plane.geometry.origin
        actual = (origin.x, origin.y, origin.z)['XYZ'.index(axis_letter)]
        if abs(actual - expected) > 1e-6:
            raise RuntimeError('could not place plane {} at {}'.format(name, expression))
    return plane


def symmetric_trapezoid(draft, back_v, back_width, front_width, thickness):
    """Isosceles trapezoid symmetric about the sketch v axis.

    The wide edge lies at v = back_v, the narrow edge 'thickness' below it. Symmetry is a
    constraint; the two widths, the thickness and the position are driving dimensions.
    Returns (lines, points): back, right flank, front, left flank.
    """
    half_back = '( {} ) / 2'.format(back_width)
    half_front = '( {} ) / 2'.format(front_width)
    front_v = '{} - ( {} )'.format(back_v, thickness)
    corners = [
        (negate(half_back), back_v),
        (half_back, back_v),
        (half_front, front_v),
        (negate(half_front), front_v),
    ]
    lines, points = draft.polyline(corners)
    back, right, front, left = lines
    centre = draft.lines.addByTwoPoints(draft.origin, POINT(0.003, draft.value(back_v) + 0.004, 0))
    centre.isConstruction = True
    draft.constraints.addVertical(centre)
    draft.constraints.addCoincident(centre.endSketchPoint, back)
    # symmetry acts on the two flank lines as infinite lines, so the two parallel edges are
    # also held horizontal to make their end points mirror images
    draft.constraints.addSymmetry(right, left, centre)
    draft.constraints.addHorizontal(back)
    draft.constraints.addHorizontal(front)
    draft.distance(points[0], points[1], HORIZONTAL, back_width)
    draft.distance(points[3], points[2], HORIZONTAL, front_width)
    draft.distance(points[3], points[0], VERTICAL, thickness)
    draft.distance(draft.origin, points[0], VERTICAL, back_v)
    return lines, points


def ring_profiles(draft):
    """Profiles bounded by more than one loop (an outline with openings in it)."""
    return [profile for profile in draft.profiles() if profile.profileLoops.count > 1]


def largest_profile(draft):
    best = None
    best_area = -1.0
    for profile in draft.profiles():
        area = profile.areaProperties(adsk.fusion.CalculationAccuracy.MediumCalculationAccuracy).area
        if area > best_area:
            best = profile
            best_area = area
    return best


def planar_faces_at(body, axis_letter, position_mm, tolerance_mm=0.01):
    """Planar faces perpendicular to a model axis at the given position (mm)."""
    index = 'XYZ'.index(axis_letter)
    found = []
    for face in body.faces:
        geometry = face.geometry
        if geometry.surfaceType != adsk.core.SurfaceTypes.PlaneSurfaceType:
            continue
        normal = (geometry.normal.x, geometry.normal.y, geometry.normal.z)
        if abs(abs(normal[index]) - 1) > 1e-6:
            continue
        origin = (geometry.origin.x, geometry.origin.y, geometry.origin.z)
        if abs(origin[index] * 10 - position_mm) < tolerance_mm:
            found.append(face)
    return found


def outer_loop_edges(face):
    for loop in face.loops:
        if loop.isOuter:
            return [edge for edge in loop.edges]
    return []


def cylinder_faces(body, diameter_mm, tolerance_mm=0.01):
    found = []
    for face in body.faces:
        geometry = face.geometry
        if geometry.surfaceType == adsk.core.SurfaceTypes.CylinderSurfaceType:
            if abs(geometry.radius * 20 - diameter_mm) < tolerance_mm:
                found.append(face)
    return found


def add_parameters(design, definitions):
    """definitions: (name, expression, unit, comment); existing names are left untouched."""
    created = []
    for name, expression, unit, comment in definitions:
        if design.userParameters.itemByName(name) is not None:
            continue
        design.userParameters.add(name, VALUE(expression), unit, comment)
        created.append(name)
    return created


def timeline_problems(design):
    problems = []
    timeline = design.timeline
    for index in range(timeline.count):
        item = timeline.item(index)
        if item.healthState != HEALTHY:
            problems.append('{} {}: {}'.format(index, item.name, item.errorOrWarningMessage))
    return problems


def sketch_report(component):
    lines = []
    for sketch in component.sketches:
        lines.append('{}: constrained={} profiles={}'.format(sketch.name, sketch.isFullyConstrained, sketch.profiles.count))
    return lines
