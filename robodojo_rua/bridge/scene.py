"""Wire format for the small geometry snapshot passed to the CPU executor."""

import math


def coordinates(values, count):
    if len(values) != count:
        raise ValueError(f"Expected {count} coordinates")
    result = [float(x) for x in values]
    if any(not math.isfinite(x) or abs(x) > 10 for x in result):
        raise ValueError("Invalid world coordinates")
    return result


def object_id(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 100 or any(c in value for c in "\r\n"):
        raise ValueError("Expected a nonempty scene ID")
    return value


def primitive(obj):
    id_, kind = object_id(obj["id"]), obj["kind"]
    if kind == "box":
        center, size = coordinates(obj["center_xyz"], 3), coordinates(obj["size_xyz"], 3)
        yaw, = coordinates([float(obj.get("yaw_deg", 0)) / 360], 1)
        if min(size) <= 0:
            raise ValueError("Box dimensions must be positive")
        return dict(id=id_, kind=kind, center_xyz=center, size_xyz=size, yaw_deg=yaw * 360)
    if kind in ("rod", "capsule"):
        radius, = coordinates([obj["radius_m"]], 1)
        if not 0 < radius <= 0.25:
            raise ValueError("Radius must be in (0, 0.25] m")
        return dict(id=id_, kind=kind, p0=coordinates(obj["p0"], 3), p1=coordinates(obj["p1"], 3), radius_m=radius)
    raise ValueError(f"Unknown obstacle primitive: {kind!r}")
