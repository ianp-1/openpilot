"""Unit tests for StarPilot 7.1.2 current-lane-only detection (no merge/side cut-in)."""
from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace as NS
import unittest

from openpilot.starpilot.ui.lane_position import (
  LanePositionEstimator,
  LanePositionInput,
  LanePositionSnapshot,
  build_lane_position_input,
)


class _NonSliceableList:
  """Mimics pycapnp _DynamicListReader which supports len()/index but forbids slicing."""

  def __init__(self, items):
    self._items = list(items)

  def __len__(self):
    return len(self._items)

  def __getitem__(self, idx):
    if isinstance(idx, slice):
      raise TypeError("_DynamicListReader cannot be sliced")
    return self._items[idx]


class _FakeSM:
  def __init__(self, data, *, recv_frame=10, valid=True, alive=True):
    self._data = data
    self.valid = {k: valid for k in data}
    self.alive = {k: alive for k in data}
    self.recv_frame = {k: recv_frame for k in data}

  def __getitem__(self, key):
    return self._data[key]


def _poly(y_val: float):
  return NS(x=_NonSliceableList([0.0, 12.0, 30.0]), y=_NonSliceableList([y_val, y_val, y_val]))


class TestLanePosition(unittest.TestCase):
  def test_snapshot_contains_only_current_lane_fields(self):
    names = {f.name for f in fields(LanePositionSnapshot)}
    self.assertEqual(names, {"valid", "current_lane", "total_lanes", "confidence", "source"})

  def test_non_sliceable_capnp_lists_and_map_cam_fusion(self):
    # 3-lane one-way highway, ego in center lane (L2/3): one lane left (-5.4..-1.8), one lane right (+1.8..+5.4)
    model = NS(
      meta=NS(laneChangeState="off"),
      laneLines=_NonSliceableList([_poly(-5.4), _poly(-1.8), _poly(1.8), _poly(5.4)]),
      laneLineProbs=_NonSliceableList([0.85, 0.95, 0.95, 0.85]),
      roadEdges=_NonSliceableList([_poly(-5.6), _poly(5.6)]),
      roadEdgeStds=_NonSliceableList([0.2, 0.2]),
    )
    mapd = NS(tileLoaded=True, lanes=3, oneWay=True, estimatedRoadWidth=11.0, distanceFromWayCenter=0.1)
    sm = _FakeSM({"modelV2": model})
    mapd_sm = _FakeSM({"mapdOut": mapd})

    inp = build_lane_position_input(sm, mapd_sm=mapd_sm, started_frame=1, timestamp_s=10.0)
    est = LanePositionEstimator()
    snap = est.update(inp)
    self.assertTrue(snap.valid)
    self.assertEqual((snap.current_lane, snap.total_lanes), (2, 3))
    self.assertEqual(snap.source, "MAP+CAM")

  def test_two_way_road_halves_map_lanes(self):
    # 4-lane two-way road -> 2 directional lanes; ego against right edge -> L2/2
    inp = LanePositionInput(
      timestamp_s=1.0,
      model_valid=True,
      lane_lines_x=((0.0, 20.0),) * 4,
      lane_lines_y=((-5.4, -5.4), (-1.8, -1.8), (1.8, 1.8), (5.4, 5.4)),
      lane_line_probs=(0.8, 0.9, 0.9, 0.05),
      road_edges_x=((0.0, 20.0), (0.0, 20.0)),
      road_edges_y=((-5.5, -5.5), (2.0, 2.0)),
      road_edge_stds=(0.2, 0.2),
      mapd_valid=True,
      tile_loaded=True,
      map_lanes=4,
      one_way=False,
    )
    snap = LanePositionEstimator().update(inp)
    self.assertTrue(snap.valid)
    self.assertEqual((snap.current_lane, snap.total_lanes), (2, 2))
    self.assertEqual(snap.source, "MAP+CAM")

  def test_camera_only_and_hysteresis(self):
    est = LanePositionEstimator()
    # Left lane of 2-lane road (L1/2)
    left_inp = LanePositionInput(
      timestamp_s=1.0,
      model_valid=True,
      lane_lines_x=((0.0, 20.0),) * 4,
      lane_lines_y=((-5.4, -5.4), (-1.8, -1.8), (1.8, 1.8), (5.4, 5.4)),
      lane_line_probs=(0.05, 0.9, 0.9, 0.8),
      road_edges_x=((0.0, 20.0), (0.0, 20.0)),
      road_edges_y=((-2.0, -2.0), (5.6, 5.6)),
      road_edge_stds=(0.2, 0.2),
    )
    s1 = est.update(left_inp)
    self.assertEqual((s1.current_lane, s1.total_lanes, s1.source), (1, 2, "CAM"))

    # Brief 0.1s flicker to L2/2 should be held at L1/2
    right_inp = LanePositionInput(
      timestamp_s=1.1,
      model_valid=True,
      lane_lines_x=((0.0, 20.0),) * 4,
      lane_lines_y=((-5.4, -5.4), (-1.8, -1.8), (1.8, 1.8), (5.4, 5.4)),
      lane_line_probs=(0.8, 0.9, 0.9, 0.05),
      road_edges_x=((0.0, 20.0), (0.0, 20.0)),
      road_edges_y=((-5.6, -5.6), (2.0, 2.0)),
      road_edge_stds=(0.2, 0.2),
    )
    s2 = est.update(right_inp)
    self.assertEqual((s2.current_lane, s2.total_lanes), (1, 2))

    # Sustained >= 0.40s commits to L2/2
    right_inp.timestamp_s = 1.55
    s3 = est.update(right_inp)
    self.assertEqual((s3.current_lane, s3.total_lanes), (2, 2))


if __name__ == "__main__":
  unittest.main()
