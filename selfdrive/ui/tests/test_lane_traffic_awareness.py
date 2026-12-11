"""Unit and scenario tests for lane_traffic_awareness (stdlib unittest compatible)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / "onroad" / "starpilot" / "lane_traffic_awareness.py"
SPEC = importlib.util.spec_from_file_location("lane_traffic_awareness", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
LTA = importlib.util.module_from_spec(SPEC)
sys.modules["lane_traffic_awareness"] = LTA
SPEC.loader.exec_module(LTA)


def _line_y(y_near: float, y_far: float | None = None, xs=(0.0, 12.0, 25.0, 38.0, 50.0)):
  if y_far is None:
    y_far = y_near
  ys = []
  x0, x1 = xs[0], xs[-1]
  span = max(1e-6, x1 - x0)
  for x in xs:
    t = (x - x0) / span
    ys.append(y_near + t * (y_far - y_near))
  return tuple(xs), tuple(ys)


def _make_cam_input(
  *,
  t: float = 10.0,
  v_ego: float = 25.0,
  gap_l_near: float = 0.0,
  gap_r_near: float = 0.0,
  gap_l_far: float | None = None,
  gap_r_far: float | None = None,
  outer_l_prob: float = 0.9,
  outer_r_prob: float = 0.9,
  edge_l_std: float = 0.1,
  edge_r_std: float = 0.1,
  plan_w_l: float = 0.0,
  plan_w_r: float = 0.0,
  curve_l: float = 0.0,
  **kwargs,
):
  if gap_l_far is None:
    gap_l_far = gap_l_near
  if gap_r_far is None:
    gap_r_far = gap_r_near

  ego_l_x, ego_l_y = _line_y(-1.8, -1.8 + curve_l)
  ego_r_x, ego_r_y = _line_y(1.8, 1.8 + curve_l)
  far_l_x, far_l_y = _line_y(-5.4, -5.4 + curve_l)
  far_r_x, far_r_y = _line_y(5.4, 5.4 + curve_l)
  re_l_x, re_l_y = _line_y(-1.8 - gap_l_near, -1.8 + curve_l - gap_l_far)
  re_r_x, re_r_y = _line_y(1.8 + gap_r_near, 1.8 + curve_l + gap_r_far)

  return LTA.AwarenessInput(
    timestamp_s=t,
    v_ego=v_ego,
    model_valid=True,
    lane_lines_x=(far_l_x, ego_l_x, ego_r_x, far_r_x),
    lane_lines_y=(far_l_y, ego_l_y, ego_r_y, far_r_y),
    lane_line_probs=(outer_l_prob, 0.95, 0.95, outer_r_prob),
    road_edges_x=(re_l_x, re_r_x),
    road_edges_y=(re_l_y, re_r_y),
    road_edge_stds=(edge_l_std, edge_r_std),
    plan_lane_width_left=plan_w_l,
    plan_lane_width_right=plan_w_r,
    **kwargs,
  )


class TestLaneTrafficAwareness(unittest.TestCase):
  def test_01_three_lane_one_way_freeway_positions(self):
    # Left lane (1/3)
    est = LTA.LaneTrafficAwareness()
    s1 = est.update(_make_cam_input(
      t=1.0, gap_l_near=0.2, gap_r_near=7.2, outer_l_prob=0.1, outer_r_prob=0.9, plan_w_l=0.0, plan_w_r=3.6,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True, road_context="freeway",
    ))
    self.assertTrue(s1.lane.valid)
    self.assertEqual(s1.lane.source, "MAP+CAM")
    self.assertEqual((s1.lane.current_lane, s1.lane.total_lanes), (1, 3))

    # Middle lane (2/3)
    est = LTA.LaneTrafficAwareness()
    s2 = est.update(_make_cam_input(
      t=1.0, gap_l_near=3.6, gap_r_near=3.6, plan_w_l=3.6, plan_w_r=3.6,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True, road_context="freeway",
    ))
    self.assertEqual((s2.lane.current_lane, s2.lane.total_lanes), (2, 3))
    self.assertEqual((s2.lane.left_lanes, s2.lane.right_lanes), (1, 1))

    # Right lane (3/3)
    est = LTA.LaneTrafficAwareness()
    s3 = est.update(_make_cam_input(
      t=1.0, gap_l_near=7.2, gap_r_near=0.2, outer_l_prob=0.9, outer_r_prob=0.1, plan_w_l=3.6, plan_w_r=0.0,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True, road_context="freeway",
    ))
    self.assertEqual((s3.lane.current_lane, s3.lane.total_lanes), (3, 3))

  def test_02_four_lane_two_way_arterial_splits_direction(self):
    est = LTA.LaneTrafficAwareness()
    s_left = est.update(_make_cam_input(
      t=1.0, gap_l_near=0.2, gap_r_near=3.6, outer_l_prob=0.1, plan_w_r=3.5,
      mapd_valid=True, tile_loaded=True, map_lanes=4, one_way=False, road_context="city",
    ))
    self.assertEqual((s_left.lane.current_lane, s_left.lane.total_lanes), (1, 2))

    est = LTA.LaneTrafficAwareness()
    s_right = est.update(_make_cam_input(
      t=1.0, gap_l_near=3.6, gap_r_near=0.2, outer_r_prob=0.1, plan_w_l=3.5,
      mapd_valid=True, tile_loaded=True, map_lanes=4, one_way=False, road_context="city",
    ))
    self.assertEqual((s_right.lane.current_lane, s_right.lane.total_lanes), (2, 2))

  def test_03_camera_only_fallback_when_map_unavailable(self):
    est = LTA.LaneTrafficAwareness()
    s = est.update(_make_cam_input(
      t=1.0, gap_l_near=3.6, gap_r_near=0.2, outer_r_prob=0.1, plan_w_l=3.6,
      mapd_valid=True, tile_loaded=False, map_lanes=0,
    ))
    self.assertTrue(s.lane.valid)
    self.assertEqual(s.lane.source, "CAM")
    self.assertEqual((s.lane.current_lane, s.lane.total_lanes), (2, 2))

  def test_04_lane_hysteresis_suppresses_glitch_and_accepts_sustained_shift(self):
    est = LTA.LaneTrafficAwareness()
    base = _make_cam_input(
      t=1.0, gap_l_near=3.6, gap_r_near=3.6, plan_w_l=3.6, plan_w_r=3.6,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True,
    )
    self.assertEqual(est.update(base).lane.current_lane, 2)

    # Single 0.1s glitch to lane 1 must not flip committed lane.
    glitch = _make_cam_input(
      t=1.1, gap_l_near=0.2, gap_r_near=7.2, outer_l_prob=0.1, plan_w_r=3.6,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True,
    )
    self.assertEqual(est.update(glitch).lane.current_lane, 2)

    # Sustained >= 0.40s shift commits to lane 1.
    for dt in (0.2, 0.4, 0.65):
      held = _make_cam_input(
        t=1.0 + dt, gap_l_near=0.2, gap_r_near=7.2, outer_l_prob=0.1, plan_w_r=3.6,
        mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True,
      )
      snap = est.update(held)
    self.assertEqual(snap.lane.current_lane, 1)

  def test_05_shoulder_rejection_does_not_add_fake_lane(self):
    est = LTA.LaneTrafficAwareness()
    # Paved 1.9m shoulder on right with low outer lane prob and no plan width.
    s = est.update(_make_cam_input(
      t=1.0, gap_l_near=0.2, gap_r_near=1.9, outer_l_prob=0.1, outer_r_prob=0.1, plan_w_l=0.0, plan_w_r=0.0,
      mapd_valid=False, tile_loaded=False, map_lanes=0,
    ))
    self.assertEqual((s.lane.current_lane, s.lane.total_lanes), (1, 1))

  def test_06_excludes_ego_leads_and_stationary_clutter(self):
    est = LTA.LaneTrafficAwareness()
    tracks = (
      LTA.RadarPointInput(track_id=10, d_rel=22.0, y_rel=1.2, v_rel=-2.0),   # ego leadOne by id
      LTA.RadarPointInput(track_id=11, d_rel=25.0, y_rel=2.6, v_rel=-24.8),  # stationary guardrail (vLead=0.2)
      LTA.RadarPointInput(track_id=12, d_rel=18.0, y_rel=-3.5, v_rel=0.0),   # real car right lane
    )
    s = est.update(_make_cam_input(
      t=1.0, v_ego=25.0, gap_l_near=3.6, gap_r_near=3.6,
      ego_leads=(LTA.LeadMatchInput(status=True, track_id=10, d_rel=22.0, y_rel=1.2),),
      live_tracks=tracks,
    ))
    self.assertEqual([v.track_id for v in s.side_vehicles], [12])

  def test_07_steady_adjacent_car_stays_low_probability(self):
    est = LTA.LaneTrafficAwareness()
    for step in range(10):
      t = 1.0 + step * 0.1
      s = est.update(_make_cam_input(
        t=t, v_ego=25.0, gap_l_near=3.6, gap_r_near=3.6,
        live_tracks=(LTA.RadarPointInput(track_id=5, d_rel=18.0, y_rel=3.6, v_rel=0.0, yv_rel=0.0),),
      ))
    self.assertEqual(len(s.side_vehicles), 1)
    self.assertEqual(s.side_vehicles[0].side, "left")
    self.assertLess(s.side_vehicles[0].cut_in_prob, 0.30)

  def test_08_bosch_a_inward_drift_with_zero_yvrel_ramps_above_70_pct(self):
    est = LTA.LaneTrafficAwareness()
    y_vals = [3.6, 3.45, 3.25, 3.05, 2.85, 2.65, 2.45, 2.25, 2.08, 1.95]
    snap = None
    for idx, y_rel in enumerate(y_vals):
      t = 1.0 + idx * 0.15
      snap = est.update(_make_cam_input(
        t=t, v_ego=25.0, gap_l_near=3.6, gap_r_near=3.6,
        live_tracks=(LTA.RadarPointInput(track_id=7, d_rel=15.0, y_rel=y_rel, v_rel=0.5, yv_rel=0.0),),
      ))
    assert snap is not None
    self.assertGreater(snap.side_vehicles[0].v_inward, 0.4)
    self.assertGreater(snap.side_vehicles[0].cut_in_prob, 0.70)

  def test_09_curved_road_constant_lat_gap_stays_low_prob(self):
    est = LTA.LaneTrafficAwareness()
    snap = None
    for step in range(12):
      t = 1.0 + step * 0.1
      # Road curvature shifts both ego lane and side vehicle together at dRel=25m:
      # curve_shift changes from 0 -> -4.0m at x=50 -> at x=25, shift is 0 -> -2.0m,
      # so ll1(25) moves -1.8 -> -3.8 and y_rel moves 3.6 -> 5.6 (constant 1.8m gap).
      curve_far = -0.35 * step
      ll1_25 = -1.8 + 0.5 * curve_far
      y_rel_adj = -(ll1_25 - 1.8)
      snap = est.update(_make_cam_input(
        t=t, v_ego=25.0, curve_l=curve_far, gap_l_near=3.6, gap_r_near=3.6,
        live_tracks=(LTA.RadarPointInput(track_id=9, d_rel=25.0, y_rel=y_rel_adj, v_rel=0.0, yv_rel=0.0),),
      ))
    assert snap is not None
    self.assertAlmostEqual(snap.side_vehicles[0].v_inward, 0.0, places=2)
    self.assertLess(snap.side_vehicles[0].cut_in_prob, 0.25)

  def test_10_car_moving_away_reduces_probability(self):
    est = LTA.LaneTrafficAwareness()
    y_vals = [2.6, 2.75, 2.9, 3.05, 3.2, 3.4, 3.6]
    snap = None
    for idx, y_rel in enumerate(y_vals):
      snap = est.update(_make_cam_input(
        t=1.0 + idx * 0.15, v_ego=25.0, gap_l_near=3.6, gap_r_near=3.6,
        live_tracks=(LTA.RadarPointInput(track_id=14, d_rel=18.0, y_rel=y_rel, v_rel=0.0, yv_rel=0.0),),
      ))
    assert snap is not None
    self.assertLess(snap.side_vehicles[0].v_inward, -0.3)
    self.assertLess(snap.side_vehicles[0].cut_in_prob, 0.20)

  def test_11_meb_nonzero_yvrel_boosts_immediately(self):
    est = LTA.LaneTrafficAwareness()
    # Right side track (yRel < 0) moving inward has positive yvRel (+0.85 m/s).
    s = est.update(_make_cam_input(
      t=1.0, v_ego=25.0, gap_l_near=3.6, gap_r_near=3.6,
      live_tracks=(LTA.RadarPointInput(track_id=21, d_rel=16.0, y_rel=-2.7, v_rel=0.2, yv_rel=0.85),),
    ))
    self.assertEqual(s.side_vehicles[0].side, "right")
    self.assertGreater(s.side_vehicles[0].v_inward, 0.35)
    self.assertGreater(s.side_vehicles[0].cut_in_prob, 0.65)

  def test_12_bsm_fallback_synthesizes_blindspot_vehicle(self):
    est = LTA.LaneTrafficAwareness()
    s = est.update(_make_cam_input(
      t=1.0, v_ego=20.0, left_blindspot=True, gap_l_near=3.6, gap_r_near=0.2,
    ))
    self.assertEqual(len(s.side_vehicles), 1)
    self.assertEqual(s.side_vehicles[0].source, "bsm")
    self.assertEqual(s.side_vehicles[0].side, "left")
    self.assertGreaterEqual(s.left_max_prob, 0.35)

  def test_13_osm_lane_drop_with_side_traffic_triggers_merge_warning(self):
    est = LTA.LaneTrafficAwareness()
    est.update(_make_cam_input(
      t=1.0, v_ego=25.0, gap_l_near=3.6, gap_r_near=3.6, plan_w_l=3.5, plan_w_r=3.5,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True, road_context="freeway",
    ))
    # Map lane count drops 3 -> 2 while ego has side traffic on right merging side.
    s = est.update(_make_cam_input(
      t=1.2, v_ego=25.0, gap_l_near=3.6, gap_r_near=2.2, plan_w_l=3.5, plan_w_r=2.0,
      mapd_valid=True, tile_loaded=True, map_lanes=2, one_way=True, road_context="freeway",
      live_tracks=(LTA.RadarPointInput(track_id=30, d_rel=18.0, y_rel=-3.0, v_rel=0.5),),
    ))
    self.assertTrue(s.merge_warning.active)
    self.assertEqual(s.merge_warning.reason, "lane_drop")
    self.assertEqual(s.merge_warning.side, "right")

  def test_14_osm_next_hazard_merge_with_traffic_triggers(self):
    est = LTA.LaneTrafficAwareness()
    s = est.update(_make_cam_input(
      t=1.0, v_ego=22.0, gap_l_near=3.6, gap_r_near=0.2, outer_r_prob=0.1,
      mapd_valid=True, tile_loaded=True, map_lanes=2, one_way=True,
      next_hazard="merge_left", next_hazard_distance=120.0,
      live_tracks=(LTA.RadarPointInput(track_id=31, d_rel=14.0, y_rel=2.8, v_rel=1.0),),
    ))
    self.assertTrue(s.merge_warning.active)
    self.assertEqual(s.merge_warning.reason, "map_merge")
    self.assertEqual(s.merge_warning.side, "left")

  def test_15_camera_taper_with_side_traffic_triggers(self):
    est = LTA.LaneTrafficAwareness()
    s = est.update(_make_cam_input(
      t=1.0, v_ego=22.0, gap_l_near=0.2, gap_r_near=3.6, gap_r_far=0.6,
      live_tracks=(LTA.RadarPointInput(track_id=32, d_rel=22.0, y_rel=-3.1, v_rel=0.0),),
    ))
    self.assertGreaterEqual(s.lane.right_taper_m, 1.5)
    self.assertTrue(s.merge_warning.active)
    self.assertEqual(s.merge_warning.reason, "taper")
    self.assertEqual(s.merge_warning.side, "right")

  def test_16_outer_freeway_lane_with_no_side_traffic_stays_quiet(self):
    est = LTA.LaneTrafficAwareness()
    s = est.update(_make_cam_input(
      t=1.0, v_ego=30.0, gap_l_near=7.2, gap_r_near=0.2, outer_r_prob=0.1, plan_w_l=3.6, plan_w_r=0.0,
      mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True, road_context="freeway",
    ))
    self.assertFalse(s.merge_warning.active)

  def test_17_steady_adjacent_car_without_taper_does_not_warn_merge(self):
    est = LTA.LaneTrafficAwareness()
    for step in range(8):
      s = est.update(_make_cam_input(
        t=1.0 + step * 0.1, v_ego=28.0, gap_l_near=3.6, gap_r_near=3.6, plan_w_l=3.6, plan_w_r=3.6,
        mapd_valid=True, tile_loaded=True, map_lanes=3, one_way=True, road_context="freeway",
        live_tracks=(LTA.RadarPointInput(track_id=40, d_rel=20.0, y_rel=-3.7, v_rel=0.0),),
      ))
    self.assertFalse(s.merge_warning.active)

  def test_18_standstill_suppresses_merge_warning(self):
    est = LTA.LaneTrafficAwareness()
    s = est.update(_make_cam_input(
      t=1.0, v_ego=0.0, gap_r_near=3.6, gap_r_far=1.4,
      mapd_valid=True, tile_loaded=True, map_lanes=2, one_way=True, hazard="merge",
      right_blindspot=True,
    ))
    self.assertFalse(s.merge_warning.active)

  def test_19_extract_inputs_from_sm_is_defensive(self):
    # Minimal / missing SubMaster never raises
    empty_sm = SimpleNamespace(valid={}, recv_frame={})
    inp0 = LTA.extract_inputs_from_sm(empty_sm, started_frame=5, now=1.0)
    self.assertFalse(inp0.model_valid)
    self.assertFalse(inp0.mapd_valid)

    # Full fake SubMaster
    fake_model = SimpleNamespace(
      meta=SimpleNamespace(laneChangeState="laneChangeStarting"),
      laneLines=[
        SimpleNamespace(x=[0.0, 12.0], y=[-5.4, -5.4]),
        SimpleNamespace(x=[0.0, 12.0], y=[-1.8, -1.8]),
        SimpleNamespace(x=[0.0, 12.0], y=[1.8, 1.8]),
        SimpleNamespace(x=[0.0, 12.0], y=[5.4, 5.4]),
      ],
      laneLineProbs=[0.8, 0.9, 0.9, 0.2],
      roadEdges=[
        SimpleNamespace(x=[0.0, 12.0, 38.0], y=[-5.4, -5.4, -5.4]),
        SimpleNamespace(x=[0.0, 12.0, 38.0], y=[2.0, 2.0, 2.0]),
      ],
      roadEdgeStds=[0.1, 0.1],
    )
    fake_sm = {
      "carState": SimpleNamespace(vEgo=22.0, leftBlindspot=False, rightBlindspot=True),
      "modelV2": fake_model,
      "starpilotPlan": SimpleNamespace(laneWidthLeft=3.6, laneWidthRight=0.0),
      "mapdOut": SimpleNamespace(
        tileLoaded=True, lanes=2, oneWay=True, estimatedRoadWidth=7.5,
        distanceFromWayCenter=1.6, roadContext="freeway",
        hazard="", nextHazard="merge", nextHazardDistance=80.0,
      ),
      "radarState": SimpleNamespace(
        leadOne=SimpleNamespace(status=True, radarTrackId=1, dRel=30.0, yRel=0.1),
        leadTwo=SimpleNamespace(status=False),
      ),
      "liveTracks": SimpleNamespace(points=[
        SimpleNamespace(trackId=1, dRel=30.0, yRel=0.1, vRel=-1.0, yvRel=0.0),
        SimpleNamespace(trackId=2, dRel=12.0, yRel=3.4, vRel=1.5, yvRel=-0.6),
      ]),
      "starpilotRadarState": SimpleNamespace(
        leadLeft=SimpleNamespace(status=True, radarTrackId=2, dRel=12.0, yRel=3.4, vRel=1.5),
        leadRight=SimpleNamespace(status=False),
      ),
    }

    class _FakeSM(dict):
      def __init__(self, data):
        super().__init__(data)
        self.valid = {k: True for k in data}
        self.recv_frame = {k: 10 for k in data}

    inp1 = LTA.extract_inputs_from_sm(_FakeSM(fake_sm), started_frame=5, now=2.0)
    self.assertTrue(inp1.model_valid)
    self.assertTrue(inp1.mapd_valid)
    self.assertTrue(inp1.lane_change_active)
    self.assertEqual(len(inp1.live_tracks), 2)
    snap = LTA.LaneTrafficAwareness().update(inp1)
    self.assertEqual((snap.lane.current_lane, snap.lane.total_lanes), (2, 2))
    self.assertEqual(len(snap.side_vehicles), 2)

  def test_20_extract_inputs_strict_capnp_list_no_slice_or_bool(self):
    class _StrictCapnpList:
      def __init__(self, items):
        self._items = list(items)

      def __len__(self):
        return len(self._items)

      def __getitem__(self, key):
        if isinstance(key, slice):
          raise TypeError("pycapnp _DynamicListReader does not support slicing")
        return self._items[key]

      def __bool__(self):
        raise TypeError("truth value of _StrictCapnpList is ambiguous")

      def __iter__(self):
        return iter(self._items)

    xs = _StrictCapnpList([0.0, 12.0, 38.0])
    fake_model = SimpleNamespace(
      meta=SimpleNamespace(laneChangeState="none"),
      laneLines=_StrictCapnpList([
        SimpleNamespace(x=xs, y=_StrictCapnpList([-5.4, -5.4, -5.4])),
        SimpleNamespace(x=xs, y=_StrictCapnpList([-1.8, -1.8, -1.8])),
        SimpleNamespace(x=xs, y=_StrictCapnpList([1.8, 1.8, 1.8])),
        SimpleNamespace(x=xs, y=_StrictCapnpList([5.4, 5.4, 5.4])),
        SimpleNamespace(x=xs, y=_StrictCapnpList([9.0, 9.0, 9.0])),
      ]),
      laneLineProbs=_StrictCapnpList([0.9, 0.95, 0.95, 0.9]),
      roadEdges=_StrictCapnpList([
        SimpleNamespace(x=xs, y=_StrictCapnpList([-5.4, -5.4, -5.4])),
        SimpleNamespace(x=xs, y=_StrictCapnpList([5.4, 5.4, 5.4])),
      ]),
      roadEdgeStds=_StrictCapnpList([0.1, 0.1]),
    )
    fake_sm = {
      "carState": SimpleNamespace(vEgo=25.0, leftBlindspot=False, rightBlindspot=False),
      "modelV2": fake_model,
      "starpilotPlan": SimpleNamespace(laneWidthLeft=3.6, laneWidthRight=3.6),
      "mapdOut": SimpleNamespace(
        tileLoaded=True, lanes=3, oneWay=True, estimatedRoadWidth=11.0,
        distanceFromWayCenter=0.0, roadContext="freeway",
        hazard="", nextHazard="merge_right", nextHazardDistance=100.0,
      ),
      "radarState": SimpleNamespace(
        leadOne=SimpleNamespace(status=False),
        leadTwo=SimpleNamespace(status=False),
      ),
      "liveTracks": SimpleNamespace(points=_StrictCapnpList([
        SimpleNamespace(trackId=5, dRel=18.0, yRel=-2.6, vRel=0.2, yvRel=0.7),
      ])),
      "starpilotRadarState": SimpleNamespace(
        leadLeft=SimpleNamespace(status=False),
        leadRight=SimpleNamespace(status=False),
      ),
    }

    class _FakeSM(dict):
      def __init__(self, data):
        super().__init__(data)
        self.valid = {k: True for k in data}
        self.recv_frame = {k: 10 for k in data}

    inp = LTA.extract_inputs_from_sm(_FakeSM(fake_sm), started_frame=5, now=3.0)
    self.assertTrue(inp.model_valid)
    self.assertEqual(len(inp.lane_lines_x), 4)
    self.assertEqual(len(inp.road_edges_x), 2)
    snap = LTA.LaneTrafficAwareness().update(inp)
    self.assertEqual((snap.lane.current_lane, snap.lane.total_lanes), (2, 3))
    self.assertEqual(len(snap.side_vehicles), 1)
    self.assertTrue(snap.merge_warning.active)


if __name__ == "__main__":
  unittest.main()
