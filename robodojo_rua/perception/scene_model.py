"""Per-episode scene tracks with transactional manual overrides."""

from copy import deepcopy
import math
import threading

from robodojo_rua.bridge.scene import coordinates, object_id, primitive


class SceneModel:
    def __init__(self, sync=None):
        self._sync = sync
        self._lock = threading.Lock()
        self._track_version = 0
        self._version = 0
        self._next_id = 1
        self._tracks = {}
        self._manual = {}
        self._excluded = set()
        self._diff = {"added": [], "updated": [], "removed": []}
        self._pending = None

    @staticmethod
    def _primitives(tracks, manual, excluded):
        shapes = {id_: track["primitive"] for id_, track in tracks.items() if "primitive" in track}
        shapes.update(manual)
        return {key: shapes[key] for key in sorted(shapes) if key not in excluded}

    def _update(self, tracks, manual, excluded):
        if (tracks, manual, excluded) == (self._tracks, self._manual, self._excluded):
            return
        before = self._primitives(self._tracks, self._manual, self._excluded)
        after = self._primitives(tracks, manual, excluded)
        ver = self._version + int(before != after)
        diff = {
            "from_version": self._version,
            "added": sorted(set(after) - set(before)),
            "removed": sorted(set(before) - set(after)),
            "updated": sorted(id_ for id_ in before.keys() & after.keys() if before[id_] != after[id_]),
            "tracks_changed": sorted(k for k in self._tracks.keys() | tracks.keys()
                                     if self._tracks.get(k) != tracks.get(k)),
        }
        if len(after) > 100:
            raise ValueError("Scene geometry is limited to 100 active primitives")
        self._pending = (ver, tracks, manual, excluded, diff, list(after.values()))
        self._synchronize()

    def _synchronize(self):
        if self._pending is None:
            return
        version, tracks, manual, excluded, diff, shapes = self._pending
        if self._sync and version != self._version:
            try:
                self._sync(version=version, obstacles=shapes)
            except (OSError, EOFError):
                # Repeating the same scene version and payload is idempotent.
                self._sync(version=version, obstacles=shapes)
        self._version, self._tracks, self._manual, self._excluded = version, tracks, manual, excluded
        self._track_version += int(bool(diff["tracks_changed"]))
        self._diff = diff
        self._pending = None

    def _snapshot(self):
        return {"scene_version": self._version, "track_version": self._track_version, "tracks": deepcopy(list(self._tracks.values())),
                "obstacles": list(self._primitives(self._tracks, self._manual, self._excluded).values()),
                "manual_ids": sorted(self._manual), "excluded_ids": sorted(self._excluded),
                "diff": self._diff}

    def command(self, operation, params):
        with self._lock:
            self._synchronize()
            if operation == "scene":
                return self._snapshot()
            tracks, manual, excluded = self._tracks, dict(self._manual), set(self._excluded)
            if operation == "remove_manual":
                for id_ in params["ids"]:
                    manual.pop(object_id(id_), None)
            else:
                id_ = object_id(params["id"])
                if operation == "exclude":
                    (excluded.add if params.get("enabled", True) else excluded.discard)(id_)
                else:
                    obj = {**params, "kind": operation.removeprefix("upsert_")}
                    if operation == "upsert_points":
                        points = params["points_xyz"]
                        if not 1 <= len(points) <= 10000:
                            raise ValueError("Expected 1–10000 points")
                        points = [coordinates(p, 3) for p in points]
                        pad = float(params.get("padding_m", .008))
                        if not 0 <= pad <= .2:
                            raise ValueError("Invalid point padding")
                        bounds = [(min(axis), max(axis)) for axis in zip(*points)]
                        obj.update(kind="box", center_xyz=[(a + b) / 2 for a, b in bounds],
                                   size_xyz=[max(.002, b - a + 2 * pad) for a, b in bounds])
                    manual[id_] = primitive(obj)
                    excluded.discard(id_)
            self._update(tracks, manual, excluded)
            return self._snapshot()

    def associate(self, objects, observation_id, *, obstacles=False):
        """Associate detections one-to-one by label and world-space proximity."""
        if type(observation_id) is not int or observation_id < 0:
            raise ValueError("Invalid observation_id")
        with self._lock:
            self._synchronize()
            tracks = dict(self._tracks)
            usable = [(i, o) for i, o in enumerate(objects) if "center_xyz" in o]
            pairs = []
            for i, obj in usable:
                for id_, track in self._tracks.items():
                    if track["label"] != str(obj["label"]).strip().casefold():
                        continue
                    dt = observation_id - track["observation_id"]
                    if not 0 <= dt <= 100:
                        continue
                    dist = math.dist(track["center_xyz"], obj["center_xyz"])
                    if dist <= .10:
                        pairs.append((dist, i, id_))
            used_i, used_ids = set(), set()
            matches = {}
            for _, i, id_ in sorted(pairs):
                if i not in used_i and id_ not in used_ids:
                    used_i.add(i)
                    used_ids.add(id_)
                    matches[i] = id_
            # A late RPC may still use its own result but must not register
            # geometry from an old frame as current.
            if self._tracks and observation_id < max(x["observation_id"] for x in self._tracks.values()):
                return self._version
            for id_, track in list(tracks.items()):
                if observation_id - track["observation_id"] > 100 and id_ not in self._manual:
                    del tracks[id_]
            for i, obj in usable:
                id_ = matches.get(i)
                if id_ is None:
                    id_ = f"track-{self._next_id}"
                    self._next_id += 1
                tracks[id_] = {
                    "id": id_, "label": str(obj["label"]).strip().casefold(),
                    "center_xyz": coordinates(obj["center_xyz"], 3), "observation_id": observation_id,
                }
                obj["track_id"] = id_
                bounds = obj.get("bbox_world")
                if "primitive" in self._tracks.get(id_, {}):
                    tracks[id_]["primitive"] = self._tracks[id_]["primitive"]
                if (obstacles or "primitive" in tracks[id_]) and bounds:
                    tracks[id_]["primitive"] = primitive({
                        "id": id_, "kind": "box",
                        "center_xyz": [(a + b) / 2 for a, b in zip(bounds["min_xyz"], bounds["max_xyz"])],
                        "size_xyz": [max(.005, b - a + .01) for a, b in zip(bounds["min_xyz"], bounds["max_xyz"])],
                    })
            if len(tracks) > 180:
                discard = sorted((t["observation_id"], id_) for id_, t in tracks.items() if id_ not in self._manual and
                                 "primitive" not in t and id_ not in self._excluded)
                for _, id_ in discard[:len(tracks) - 180]:
                    del tracks[id_]
            self._update(tracks, self._manual, self._excluded)
            return self._version
