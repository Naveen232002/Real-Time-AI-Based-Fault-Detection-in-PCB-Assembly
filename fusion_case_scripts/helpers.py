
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
