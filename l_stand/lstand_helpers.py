"""Helpers for the Fusion build scripts of the PVC camera L stand.

Sketches are drawn at their final place in model millimetres and then dimensioned with expressions
of the design's user parameters: the geometry does not move when a dimension is added, and follows
the parameters afterwards. Extrusions take their start and their length as expressions too.

Only the XY and YZ origin planes are sketched on, so a sketch origin is always the model origin and
an extrusion runs along +Z or +X.
"""
import adsk.core
import adsk.fusion

MM = 0.1  # one millimetre in Fusion's internal length unit, the centimetre

HORIZONTAL = adsk.fusion.DimensionOrientations.HorizontalDimensionOrientation
VERTICAL = adsk.fusion.DimensionOrientations.VerticalDimensionOrientation
NEW_BODY = adsk.fusion.FeatureOperations.NewBodyFeatureOperation
JOIN = adsk.fusion.FeatureOperations.JoinFeatureOperation
CUT = adsk.fusion.FeatureOperations.CutFeatureOperation
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
PLANE_NORMALS = {"xy": "z", "yz": "x"}


def value_input(expression):
    return adsk.core.ValueInput.createByString(expression)


class Part:
    """One component of the design and the modelling steps used in it."""

    def __init__(self, design, component):
        self.design = design
        self.component = component

    def mm(self, expression):
        """Current value of a parameter expression, in millimetres."""
        return self.design.unitsManager.evaluateExpression(expression, "mm") / MM

    def drawing(self, name, plane_name):
        """New sketch on the XY or the YZ origin plane of the component."""
        planes = {"xy": self.component.xYConstructionPlane, "yz": self.component.yZConstructionPlane}
        return Drawing(self, name, planes[plane_name], PLANE_NORMALS[plane_name])

    def extrude(self, drawing, name, operation, distance, start=None, body=None, profiles=None):
        """Extrude along the sketch normal (+Z or +X).

        distance and start are expressions; start is the distance of the first face from the sketch
        plane. body is the only body a cut may change; a join merges with what it touches in the
        component.
        """
        extrudes = self.component.features.extrudeFeatures
        extrude_input = extrudes.createInput(profiles or drawing.profiles(), operation)
        if start is not None:
            extrude_input.startExtent = adsk.fusion.OffsetStartDefinition.create(value_input(start))
        extent = adsk.fusion.DistanceExtentDefinition.create(value_input(distance))
        extrude_input.setOneSideExtent(extent, adsk.fusion.ExtentDirections.PositiveExtentDirection)
        if operation == CUT:
            if body is None:
                raise RuntimeError(f"{name}: a cut needs its body")
            extrude_input.participantBodies = [body]
        feature = extrudes.add(extrude_input)
        feature.name = name
        return feature

    def fillet_outer_corners(self, name, body, radius):
        """Round the four vertical edges at the corners of a box-like body."""
        box = body.boundingBox
        corners = [(x, y) for x in (box.minPoint.x, box.maxPoint.x) for y in (box.minPoint.y, box.maxPoint.y)]
        edges = adsk.core.ObjectCollection.create()
        for edge in body.edges:
            if edge.geometry.curveType != adsk.core.Curve3DTypes.Line3DCurveType:
                continue
            start, end = edge.startVertex.geometry, edge.endVertex.geometry
            vertical = abs(start.x - end.x) < 1e-6 and abs(start.y - end.y) < 1e-6 and abs(start.z - end.z) > 1e-6
            if vertical and any(abs(start.x - x) < 1e-6 and abs(start.y - y) < 1e-6 for x, y in corners):
                edges.add(edge)
        if edges.count != 4:
            raise RuntimeError(f"{name}: expected 4 corner edges on {body.name}, found {edges.count}")
        fillets = self.component.features.filletFeatures
        fillet_input = fillets.createInput()
        fillet_input.edgeSetInputs.addConstantRadiusEdgeSet(edges, value_input(radius), False)
        feature = fillets.add(fillet_input)
        feature.name = name
        return feature


class Drawing:
    """A sketch drawn in model millimetres and dimensioned with parameter expressions."""

    def __init__(self, part, name, plane, normal_axis):
        self.part = part
        self.sketch = part.component.sketches.add(plane)
        self.sketch.name = name
        curves = self.sketch.sketchCurves
        self.lines = curves.sketchLines
        self.circles = curves.sketchCircles
        self.constraints = self.sketch.geometricConstraints
        self.dimensions = self.sketch.sketchDimensions
        self.origin = self.sketch.originPoint
        self.located = {}  # (axis, coordinate) -> the first point that was dimensioned there

        # Which model axis runs along the horizontal and the vertical direction of this sketch
        zero = self.to_sketch((0.0, 0.0, 0.0))
        self.orientation = {}
        for axis, step in AXES.items():
            moved = self.to_sketch(step)
            if abs(moved.x - zero.x) > 0.5 * MM:
                self.orientation[axis] = HORIZONTAL
            elif abs(moved.y - zero.y) > 0.5 * MM:
                self.orientation[axis] = VERTICAL

        # Part.extrude relies on the sketch normal pointing along the positive model axis
        normal = self.sketch.xDirection.crossProduct(self.sketch.yDirection)
        expected = adsk.core.Vector3D.create(*AXES[normal_axis])
        if normal.dotProduct(expected) < 0.999:
            raise RuntimeError(f"{name}: the sketch normal is not +{normal_axis.upper()}")

    def to_sketch(self, model_point):
        """Sketch-space position of a model point given in millimetres."""
        x, y, z = model_point
        return self.sketch.modelToSketchSpace(adsk.core.Point3D.create(x * MM, y * MM, z * MM))

    def _outline(self, targets):
        lines = []
        for index in range(len(targets)):
            start = lines[-1].endSketchPoint if lines else targets[0]
            end = lines[0].startSketchPoint if index == len(targets) - 1 else targets[index + 1]
            lines.append(self.lines.addByTwoPoints(start, end))
        for line in lines:
            start, end = line.startSketchPoint.geometry, line.endSketchPoint.geometry
            if abs(start.y - end.y) < 1e-7:
                self.constraints.addHorizontal(line)
            elif abs(start.x - end.x) < 1e-7:
                self.constraints.addVertical(line)
        return [line.startSketchPoint for line in lines]

    def polygon(self, model_points):
        """Closed outline through model points; returns its corner points in the same order.

        Sides that are parallel to a sketch axis get a horizontal or vertical constraint.
        """
        return self._outline([self.to_sketch(point) for point in model_points])

    def rectangle(self, corner_a, corner_c):
        """Rectangle with sides parallel to the sketch axes; returns the corners a, b, c, d."""
        a, c = self.to_sketch(corner_a), self.to_sketch(corner_c)
        b = adsk.core.Point3D.create(c.x, a.y, 0.0)
        d = adsk.core.Point3D.create(a.x, c.y, 0.0)
        return self._outline([a, b, c, d])

    def span(self, point_a, point_b, axis, expression):
        """Driving dimension between two sketch points, measured along a model axis."""
        a, b = point_a.geometry, point_b.geometry
        text = adsk.core.Point3D.create((a.x + b.x) / 2.0 + 0.3, (a.y + b.y) / 2.0 + 0.3, 0.0)
        dimension = self.dimensions.addDistanceDimension(point_a, point_b, self.orientation[axis], text)
        drawn = dimension.parameter.value
        dimension.parameter.expression = expression
        if abs(dimension.parameter.value - drawn) > 1e-6:
            raise RuntimeError(
                f"{self.sketch.name}: '{expression}' is {dimension.parameter.value / MM:.4f} mm, "
                f"the geometry was drawn at {drawn / MM:.4f} mm"
            )
        return dimension

    def locate(self, point, axis, expression):
        """Position of a sketch point along a model axis, measured from the origin.

        expression None keeps the point in line with the origin instead (coordinate zero). A point
        at a coordinate that another point of this sketch was already dimensioned to is kept in
        line with that point: Fusion refuses a second dimension to the same line as over
        constraining, and "in line with" is what is meant anyway.
        """
        model = self.sketch.sketchToModelSpace(point.geometry)
        coordinate = round(model.asArray()["xyz".index(axis)], 6)
        reference = self.origin if expression is None else self.located.get((axis, coordinate))
        if reference is not None:
            if self.orientation[axis] == HORIZONTAL:
                self.constraints.addVerticalPoints(reference, point)
            else:
                self.constraints.addHorizontalPoints(reference, point)
            return None
        self.located[(axis, coordinate)] = point
        return self.span(self.origin, point, axis, expression)

    def circle(self, center, diameter):
        """Circle at a model point with a driving diameter (expression)."""
        circle = self.circles.addByCenterRadius(self.to_sketch(center), self.part.mm(diameter) * MM / 2.0)
        position = circle.centerSketchPoint.geometry
        text = adsk.core.Point3D.create(position.x + 0.5, position.y + 0.5, 0.0)
        self.dimensions.addDiameterDimension(circle, text).parameter.expression = diameter
        return circle

    def centred_rectangle(self, center_point, center_model, axis_a, half_a, axis_b, half_b):
        """Rectangle centred on a sketch point, with half sizes (expressions) along two model axes."""
        size_a, size_b = self.part.mm(half_a), self.part.mm(half_b)

        def corner(sign):
            return tuple(
                center_model[index] + sign * (size_a * AXES[axis_a][index] + size_b * AXES[axis_b][index])
                for index in range(3)
            )

        corners = self.rectangle(corner(-1.0), corner(1.0))
        for point in (corners[0], corners[2]):
            self.span(center_point, point, axis_a, half_a)
            self.span(center_point, point, axis_b, half_b)
        return corners

    def pipe_bore(self, center_model, relief_axis, across_axis):
        """Bore for a pipe: a circle of bore_d plus a relief channel through its centre.

        The channel runs along relief_axis. On one side it leaves the pipe two lines to sit on
        (the edges of the channel), on the other side it makes room around the clamp screws.
        Returns the centre point of the circle; position it with locate().
        """
        circle = self.circle(center_model, "bore_d")
        center = circle.centerSketchPoint
        self.centred_rectangle(center, center_model, relief_axis, "bore_d / 2 + seat_relief", across_axis, "seat_width / 2")
        return center

    def profiles(self):
        """All closed regions of the sketch."""
        collection = adsk.core.ObjectCollection.create()
        for profile in self.sketch.profiles:
            collection.add(profile)
        return collection

    def ring(self):
        """The region between two concentric circles."""
        for profile in self.sketch.profiles:
            if profile.profileLoops.count == 2:
                return profile
        raise RuntimeError(f"{self.sketch.name}: no ring profile")


def report(design):
    """Text lines about the health of the timeline and the constraint state of every sketch."""
    lines = []
    timeline = design.timeline
    unhealthy = 0
    for index in range(timeline.count):
        item = timeline.item(index)
        if item.healthState != adsk.fusion.FeatureHealthStates.HealthyFeatureHealthState:
            unhealthy += 1
            lines.append(f"UNHEALTHY {item.name}: {item.errorOrWarningMessage}")
    lines.append(f"timeline: {timeline.count} items, {unhealthy} unhealthy")
    for component in design.allComponents:
        loose = [sketch.name for sketch in component.sketches if not sketch.isFullyConstrained]
        lines.append(
            f"{component.name}: {component.bRepBodies.count} bodies, {component.sketches.count} sketches, "
            f"not fully constrained: {loose or 'none'}"
        )
    return lines
