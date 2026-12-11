"""Map+camera current lane detection, merge warnings, and side-vehicle cut-in probability."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence


DEFAULT_LANE_WIDTH_M = 3.6
MIN_LANE_WIDTH_M = 2.8
MAX_LANE_WIDTH_M = 4.6
NEAR_SAMPLE_X_M = 12.0
FAR_SAMPLE_X_M = 38.0
LANE_HYSTERESIS_S = 0.40
LANE_DROP_HOLD_S = 6.0
TRACK_STALE_S = 0.70
MERGE_HOLD_S = 1.0

_MERGE_KEYWORDS = ("merge", "lane_end", "narrow", "ramp", "zipper")


def _clamp(value: float, lo: float, hi: float) -> float:
  return lo if value < lo else (hi if value > hi else value)


def _finite(value: Any, default: float = 0.0) -> float:
  try:
    v = float(value)
  except (TypeError, ValueError):
    return default
  return v if math.isfinite(v) else default


def _interp(x_query: float, xs: Sequence[float], ys: Sequence[float], default: float) -> float:
  n = min(len(xs), len(ys))
  if n == 0:
    return default
  if n == 1:
    return _finite(ys[0], default)

  x0 = _finite(xs[0], 0.0)
  if x_query <= x0:
    return _finite(ys[0], default)

  for i in range(1, n):
    x_hi = _finite(xs[i], x0)
    if x_query <= x_hi or i == n - 1:
      x_lo = _finite(xs[i - 1], 0.0)
      y_lo = _finite(ys[i - 1], default)
      y_hi = _finite(ys[i], default)
      span = x_hi - x_lo
      if abs(span) < 1e-6:
        return y_hi
      t = _clamp((x_query - x_lo) / span, 0.0, 1.0)
      return y_lo + t * (y_hi - y_lo)
  return default


def _mean_in_window(xs: Sequence[float], ys: Sequence[float], lo: float, hi: float) -> float | None:
  total = 0.0
  count = 0
  for x_raw, y_raw in zip(xs, ys):
    x = _finite(x_raw, -1.0)
    if lo <= x <= hi:
      y = _finite(y_raw, math.nan)
      if math.isfinite(y):
        total += y
        count += 1
  return (total / count) if count > 0 else None


@dataclass(frozen=True)
class LaneState:
  current_lane: int = 1
  total_lanes: int = 1
  left_lanes: int = 0
  right_lanes: int = 0
  source: str = ""
  confidence: float = 0.0
  lane_width_m: float = DEFAULT_LANE_WIDTH_M
  one_way: bool = False
  road_context: str = "unknown"
  left_taper_m: float = 0.0
  right_taper_m: float = 0.0
  valid: bool = False


@dataclass(frozen=True)
class SideVehicle:
  track_id: int
  side: str
  d_rel: float
  y_rel: float
  v_rel: float
  v_lead: float
  lat_gap_m: float
  v_inward: float
  cut_in_prob: float
  source: str


@dataclass(frozen=True)
class MergeWarning:
  active: bool = False
  side: str = ""
  severity: float = 0.0
  reason: str = ""
  max_prob: float = 0.0


@dataclass(frozen=True)
class AwarenessSnapshot:
  lane: LaneState
  side_vehicles: tuple[SideVehicle, ...]
  left_max_prob: float
  right_max_prob: float
  merge_warning: MergeWarning


@dataclass(frozen=True)
class RadarPointInput:
  track_id: int
  d_rel: float
  y_rel: float
  v_rel: float
  yv_rel: float = 0.0
  source: str = "radar"


@dataclass(frozen=True)
class LeadMatchInput:
  status: bool = False
  track_id: int = -1
  d_rel: float = 0.0
  y_rel: float = 0.0


@dataclass
class AwarenessInput:
  timestamp_s: float = 0.0
  v_ego: float = 0.0
  lane_change_active: bool = False
  model_valid: bool = False
  lane_lines_x: tuple[tuple[float, ...], ...] = ()
  lane_lines_y: tuple[tuple[float, ...], ...] = ()
  lane_line_probs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
  road_edges_x: tuple[tuple[float, ...], ...] = ()
  road_edges_y: tuple[tuple[float, ...], ...] = ()
  road_edge_stds: tuple[float, ...] = (1.0, 1.0)
  plan_lane_width_left: float = 0.0
  plan_lane_width_right: float = 0.0
  mapd_valid: bool = False
  tile_loaded: bool = False
  map_lanes: int = 0
  one_way: bool = False
  estimated_road_width: float = 0.0
  distance_from_way_center: float = 0.0
  road_context: str = "unknown"
  hazard: str = ""
  next_hazard: str = ""
  next_hazard_distance: float = 0.0
  left_blindspot: bool = False
  right_blindspot: bool = False
  ego_leads: tuple[LeadMatchInput, ...] = ()
  live_tracks: tuple[RadarPointInput, ...] = ()
  adjacent_leads: tuple[RadarPointInput, ...] = ()


@dataclass
class _TrackHist:
  last_t: float
  lat_gap: float
  ema_inward: float = 0.0
  ema_prob: float = 0.0


def _sm_ready(sm: Any, key: str, started_frame: int, *, require_started_frame: bool = True) -> bool:
  if sm is None:
    return False
  try:
    valid_map = getattr(sm, "valid", None)
    if valid_map is not None and not valid_map.get(key, False):
      return False
    if require_started_frame and started_frame > 0:
      recv_map = getattr(sm, "recv_frame", None)
      if recv_map is not None and recv_map.get(key, -1) < started_frame:
        return False
    return True
  except Exception:
    return False


def _sm_get(sm: Any, key: str) -> Any:
  try:
    return sm[key]
  except (KeyError, IndexError, TypeError, AttributeError):
    return None


def _enum_lower(val: Any) -> str:
  if val is None:
    return ""
  return str(val).strip().lower()


def _is_lane_change_active(meta: Any) -> bool:
  if meta is None:
    return False
  raw = getattr(meta, "laneChangeState", None)
  if raw is None:
    return False
  if isinstance(raw, (int, float)):
    return int(raw) != 0
  name = _enum_lower(raw)
  return name not in ("", "none", "off", "0") and ("start" in name or "chang" in name or "finish" in name)


def _iter_seq(seq: Any, limit: int | None = None):
  """Iterate a Python sequence, numpy array, or pycapnp _DynamicListReader without slicing or bool()."""
  if seq is None:
    return ()
  n = len(seq)
  if limit is not None:
    n = min(n, limit)
  return (seq[i] for i in range(n))


def _xy_tuple(line: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
  if line is None:
    return (), ()
  xs = tuple(_finite(v) for v in _iter_seq(getattr(line, "x", None)))
  ys = tuple(_finite(v) for v in _iter_seq(getattr(line, "y", None)))
  n = min(len(xs), len(ys))
  return xs[:n], ys[:n]


def extract_inputs_from_sm(
  sm: Any,
  started_frame: int = 0,
  params_memory: Any = None,
  now: float | None = None,
) -> AwarenessInput:
  """Safely snapshot openpilot SubMaster topics into plain Python structures."""
  timestamp_s = time.monotonic() if now is None else float(now)
  inp = AwarenessInput(timestamp_s=timestamp_s)

  if _sm_ready(sm, "carState", started_frame):
    cs = _sm_get(sm, "carState")
    if cs is not None:
      inp.v_ego = max(0.0, _finite(getattr(cs, "vEgo", 0.0)))
      inp.left_blindspot = bool(getattr(cs, "leftBlindspot", False))
      inp.right_blindspot = bool(getattr(cs, "rightBlindspot", False))

  if params_memory is not None:
    try:
      from openpilot.starpilot.common.vision_bsm import get_fresh_vasm_state
      vasm_left, vasm_right = get_fresh_vasm_state(params_memory, now=timestamp_s)
      inp.left_blindspot = inp.left_blindspot or vasm_left
      inp.right_blindspot = inp.right_blindspot or vasm_right
    except Exception:
      pass

  if _sm_ready(sm, "modelV2", started_frame):
    model = _sm_get(sm, "modelV2")
    if model is not None:
      inp.model_valid = True
      inp.lane_change_active = _is_lane_change_active(getattr(model, "meta", None))

      ll_x: list[tuple[float, ...]] = []
      ll_y: list[tuple[float, ...]] = []
      for line in _iter_seq(getattr(model, "laneLines", None), 4):
        x_t, y_t = _xy_tuple(line)
        ll_x.append(x_t)
        ll_y.append(y_t)
      inp.lane_lines_x = tuple(ll_x)
      inp.lane_lines_y = tuple(ll_y)

      raw_probs = [_clamp(_finite(p, 0.0), 0.0, 1.0) for p in _iter_seq(getattr(model, "laneLineProbs", None), 4)]
      while len(raw_probs) < 4:
        raw_probs.append(0.0)
      inp.lane_line_probs = tuple(raw_probs[:4])

      re_x: list[tuple[float, ...]] = []
      re_y: list[tuple[float, ...]] = []
      for edge in _iter_seq(getattr(model, "roadEdges", None), 2):
        x_t, y_t = _xy_tuple(edge)
        re_x.append(x_t)
        re_y.append(y_t)
      inp.road_edges_x = tuple(re_x)
      inp.road_edges_y = tuple(re_y)

      raw_stds = [max(0.0, _finite(s, 1.0)) for s in _iter_seq(getattr(model, "roadEdgeStds", None), 2)]
      while len(raw_stds) < 2:
        raw_stds.append(1.0)
      inp.road_edge_stds = tuple(raw_stds[:2])

  if _sm_ready(sm, "starpilotPlan", started_frame):
    plan = _sm_get(sm, "starpilotPlan")
    if plan is not None:
      inp.plan_lane_width_left = max(0.0, _finite(getattr(plan, "laneWidthLeft", 0.0)))
      inp.plan_lane_width_right = max(0.0, _finite(getattr(plan, "laneWidthRight", 0.0)))

  if _sm_ready(sm, "mapdOut", started_frame, require_started_frame=False):
    mapd = _sm_get(sm, "mapdOut")
    if mapd is not None:
      inp.mapd_valid = True
      inp.tile_loaded = bool(getattr(mapd, "tileLoaded", False))
      inp.map_lanes = max(0, int(_finite(getattr(mapd, "lanes", 0), 0.0)))
      inp.one_way = bool(getattr(mapd, "oneWay", False))
      inp.estimated_road_width = max(0.0, _finite(getattr(mapd, "estimatedRoadWidth", 0.0)))
      inp.distance_from_way_center = _finite(getattr(mapd, "distanceFromWayCenter", 0.0))
      ctx = _enum_lower(getattr(mapd, "roadContext", "unknown"))
      inp.road_context = ctx or "unknown"
      inp.hazard = str(getattr(mapd, "hazard", "") or "")
      inp.next_hazard = str(getattr(mapd, "nextHazard", "") or "")
      inp.next_hazard_distance = max(0.0, _finite(getattr(mapd, "nextHazardDistance", 0.0)))

  ego_leads: list[LeadMatchInput] = []
  if _sm_ready(sm, "radarState", started_frame):
    rs = _sm_get(sm, "radarState")
    if rs is not None:
      for attr in ("leadOne", "leadTwo"):
        ld = getattr(rs, attr, None)
        if ld is not None and bool(getattr(ld, "status", False)):
          ego_leads.append(LeadMatchInput(
            status=True,
            track_id=int(_finite(getattr(ld, "radarTrackId", -1), -1.0)),
            d_rel=_finite(getattr(ld, "dRel", 0.0)),
            y_rel=_finite(getattr(ld, "yRel", 0.0)),
          ))
  inp.ego_leads = tuple(ego_leads)

  if _sm_ready(sm, "liveTracks", started_frame):
    lt = _sm_get(sm, "liveTracks")
    points = getattr(lt, "points", None) if lt is not None else None
    if points is not None:
      tracks: list[RadarPointInput] = []
      for idx, pt in enumerate(_iter_seq(points)):
        tid = int(_finite(getattr(pt, "trackId", idx), float(idx)))
        tracks.append(RadarPointInput(
          track_id=tid,
          d_rel=_finite(getattr(pt, "dRel", 0.0)),
          y_rel=_finite(getattr(pt, "yRel", 0.0)),
          v_rel=_finite(getattr(pt, "vRel", 0.0)),
          yv_rel=_finite(getattr(pt, "yvRel", 0.0)),
          source="radar",
        ))
      inp.live_tracks = tuple(tracks)

  if _sm_ready(sm, "starpilotRadarState", started_frame):
    srs = _sm_get(sm, "starpilotRadarState")
    if srs is not None:
      adj_list: list[RadarPointInput] = []
      for fallback_id, attr in ((-11, "leadLeft"), (-12, "leadRight")):
        ld = getattr(srs, attr, None)
        if ld is not None and bool(getattr(ld, "status", False)):
          tid = int(_finite(getattr(ld, "radarTrackId", fallback_id), float(fallback_id)))
          if tid < 0:
            tid = fallback_id
          adj_list.append(RadarPointInput(
            track_id=tid,
            d_rel=_finite(getattr(ld, "dRel", 0.0)),
            y_rel=_finite(getattr(ld, "yRel", 0.0)),
            v_rel=_finite(getattr(ld, "vRel", 0.0)),
            yv_rel=0.0,
            source="adj",
          ))
      inp.adjacent_leads = tuple(adj_list)

  return inp


class LaneTrafficAwareness:
  """Stateful fusion of mapdOut, camera modelV2, and radar/BSM side traffic."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._committed_lane: tuple[int, int] | None = None
    self._pending_lane: tuple[int, int] | None = None
    self._pending_since: float = 0.0

    self._prev_map_lanes: int = 0
    self._recent_lane_drop_until: float = -1.0

    self._prev_plan_time: float = -1.0
    self._prev_plan_width_l: float = 0.0
    self._prev_plan_width_r: float = 0.0
    self._plan_shrink_until_l: float = -1.0
    self._plan_shrink_until_r: float = -1.0

    self._track_hist: dict[int, _TrackHist] = {}

    self._last_merge_warning = MergeWarning()
    self._merge_hold_until: float = -1.0

  def _sample_camera_boundary(self, inp: AwarenessInput, is_edge: bool, idx: int, x_q: float, default: float) -> float:
    xs_list = inp.road_edges_x if is_edge else inp.lane_lines_x
    ys_list = inp.road_edges_y if is_edge else inp.lane_lines_y
    if idx >= len(xs_list) or idx >= len(ys_list):
      return default
    xs, ys = xs_list[idx], ys_list[idx]
    if not xs or not ys:
      return default
    val = _interp(x_q, xs, ys, math.nan)
    if math.isfinite(val):
      return val
    mean_v = _mean_in_window(xs, ys, 5.0, 25.0)
    return default if mean_v is None else mean_v

  def _estimate_lane(self, inp: AwarenessInput) -> tuple[LaneState, bool, bool]:
    now = inp.timestamp_s

    # Track starpilotPlan adjacent width shrink rate for taper backup.
    if self._prev_plan_time >= 0.0:
      dt_plan = now - self._prev_plan_time
      if 0.02 <= dt_plan <= 0.5:
        if 0.8 < inp.plan_lane_width_left < 3.0 and self._prev_plan_width_l > 0.0:
          if (inp.plan_lane_width_left - self._prev_plan_width_l) / dt_plan <= -0.30:
            self._plan_shrink_until_l = now + 1.5
        if 0.8 < inp.plan_lane_width_right < 3.0 and self._prev_plan_width_r > 0.0:
          if (inp.plan_lane_width_right - self._prev_plan_width_r) / dt_plan <= -0.30:
            self._plan_shrink_until_r = now + 1.5
    self._prev_plan_time = now
    self._prev_plan_width_l = inp.plan_lane_width_left
    self._prev_plan_width_r = inp.plan_lane_width_right

    has_cam = inp.model_valid and len(inp.lane_lines_x) >= 3 and len(inp.road_edges_x) >= 2
    y_l = self._sample_camera_boundary(inp, False, 1, NEAR_SAMPLE_X_M, -1.8) if has_cam else -1.8
    y_r = self._sample_camera_boundary(inp, False, 2, NEAR_SAMPLE_X_M, 1.8) if has_cam else 1.8
    ego_w = _clamp(y_r - y_l, MIN_LANE_WIDTH_M, MAX_LANE_WIDTH_M) if has_cam else DEFAULT_LANE_WIDTH_M

    edge_l_near = self._sample_camera_boundary(inp, True, 0, NEAR_SAMPLE_X_M, y_l) if has_cam else y_l
    edge_r_near = self._sample_camera_boundary(inp, True, 1, NEAR_SAMPLE_X_M, y_r) if has_cam else y_r

    gap_l_near = max(0.0, y_l - edge_l_near) if has_cam else 0.0
    gap_r_near = max(0.0, edge_r_near - y_r) if has_cam else 0.0

    # Far taper only when roadEdges reach far enough ahead.
    left_taper_m = 0.0
    right_taper_m = 0.0
    if has_cam and len(inp.road_edges_x[0]) > 0 and max(inp.road_edges_x[0]) >= 26.0 and inp.road_edge_stds[0] < 0.85 and gap_l_near >= 1.8:
      x_far_l = min(FAR_SAMPLE_X_M, max(inp.road_edges_x[0]))
      y_l_far = self._sample_camera_boundary(inp, False, 1, x_far_l, y_l)
      edge_l_far = self._sample_camera_boundary(inp, True, 0, x_far_l, edge_l_near)
      left_taper_m = max(0.0, gap_l_near - max(0.0, y_l_far - edge_l_far))

    if has_cam and len(inp.road_edges_x[1]) > 0 and max(inp.road_edges_x[1]) >= 26.0 and inp.road_edge_stds[1] < 0.85 and gap_r_near >= 1.8:
      x_far_r = min(FAR_SAMPLE_X_M, max(inp.road_edges_x[1]))
      y_r_far = self._sample_camera_boundary(inp, False, 2, x_far_r, y_r)
      edge_r_far = self._sample_camera_boundary(inp, True, 1, x_far_r, edge_r_near)
      right_taper_m = max(0.0, gap_r_near - max(0.0, edge_r_far - y_r_far))

    def _side_lanes(gap: float, outer_prob: float, plan_w: float) -> int:
      if not has_cam:
        return 0
      # Reject paved shoulder or collapsed <2.35m taper when no outer travel-lane is confirmed.
      if outer_prob < 0.25 and plan_w < 2.2 and gap < 2.3:
        return 0
      count = int(_clamp(round((gap - 0.55) / ego_w), 0, 4))
      if count == 0 and (plan_w >= 2.5 or (outer_prob >= 0.45 and gap >= 2.35)):
        count = 1
      return count

    cam_left = _side_lanes(gap_l_near, inp.lane_line_probs[0], inp.plan_lane_width_left)
    cam_right = _side_lanes(gap_r_near, inp.lane_line_probs[3], inp.plan_lane_width_right)

    conf_l = _clamp(1.0 - inp.road_edge_stds[0], 0.0, 1.0) if has_cam else 0.0
    conf_r = _clamp(1.0 - inp.road_edge_stds[1], 0.0, 1.0) if has_cam else 0.0

    # Extract map directional lane count and detect lane drop transitions.
    directional_lanes = 0
    if inp.mapd_valid and inp.tile_loaded and inp.map_lanes > 0:
      directional_lanes = int(inp.map_lanes) if inp.one_way else max(1, int(inp.map_lanes) // 2)
      directional_lanes = int(_clamp(directional_lanes, 1, 8))
      if self._prev_map_lanes > 0 and directional_lanes < self._prev_map_lanes:
        self._recent_lane_drop_until = now + LANE_DROP_HOLD_S
      self._prev_map_lanes = directional_lanes
    elif inp.mapd_valid and inp.tile_loaded and inp.map_lanes == 0:
      self._prev_map_lanes = 0

    lane_drop_active = now <= self._recent_lane_drop_until

    if directional_lanes == 0 and not has_cam:
      return LaneState(valid=False), lane_drop_active, False

    cam_usable = has_cam and (conf_l > 0.15 or conf_r > 0.15 or inp.lane_line_probs[1] > 0.2 or inp.lane_line_probs[2] > 0.2)

    if directional_lanes > 0:
      total_lanes = directional_lanes
      if cam_usable and conf_l >= 0.55 and conf_r >= 0.55 and (1 + cam_left + cam_right) > directional_lanes:
        total_lanes = int(_clamp(1 + cam_left + cam_right, 1, 8))

      lane_from_l = int(_clamp(1 + cam_left, 1, total_lanes))
      lane_from_r = int(_clamp(total_lanes - cam_right, 1, total_lanes))

      if cam_usable and cam_left == 0 and conf_l >= 0.35 and inp.plan_lane_width_left < 2.2:
        raw_lane = 1
      elif cam_usable and cam_right == 0 and conf_r >= 0.35 and inp.plan_lane_width_right < 2.2:
        raw_lane = total_lanes
      elif cam_usable and (conf_l + conf_r) > 0.1:
        weighted = (lane_from_l * conf_l + lane_from_r * conf_r) / (conf_l + conf_r)
        # Soft center/outer tie-breaker only when weights nearly tie and way width is plausible.
        if abs(conf_l - conf_r) < 0.12 and inp.one_way and inp.estimated_road_width > 2.5 and total_lanes >= 3:
          near_center = abs(inp.distance_from_way_center) < (inp.estimated_road_width * 0.25)
          center_lane = (total_lanes + 1) / 2.0
          if near_center and abs(lane_from_l - lane_from_r) >= 1:
            weighted = 0.5 * weighted + 0.5 * center_lane
        raw_lane = int(_clamp(round(weighted), 1, total_lanes))
      else:
        raw_lane = 1 if total_lanes == 1 else int(_clamp(round((total_lanes + 1) / 2.0), 1, total_lanes))

      source = "MAP+CAM" if cam_usable else "MAP"
      confidence = _clamp(0.45 + 0.45 * max(conf_l, conf_r) + (0.10 if cam_usable else 0.0), 0.3, 0.98)
    else:
      total_lanes = int(_clamp(1 + cam_left + cam_right, 1, 6))
      raw_lane = int(_clamp(1 + cam_left, 1, total_lanes))
      source = "CAM"
      confidence = _clamp(0.30 + 0.55 * max(conf_l, conf_r), 0.2, 0.90)

    # Hysteresis to prevent flicker unless changing lanes, initializing, or map lane count changed.
    cand = (raw_lane, total_lanes)
    if self._committed_lane is None or inp.lane_change_active or total_lanes != self._committed_lane[1]:
      self._committed_lane = cand
      self._pending_lane = None
    elif cand == self._committed_lane:
      self._pending_lane = None
    else:
      if self._pending_lane != cand:
        self._pending_lane = cand
        self._pending_since = now
      elif (now - self._pending_since) >= LANE_HYSTERESIS_S:
        self._committed_lane = cand
        self._pending_lane = None

    cur_lane, tot_lanes = self._committed_lane
    cur_lane = int(_clamp(cur_lane, 1, max(1, tot_lanes)))
    tot_lanes = max(1, tot_lanes)

    # Check camera-taper or plan-shrink activity.
    cam_taper_l = left_taper_m >= 0.85 or (now <= self._plan_shrink_until_l)
    cam_taper_r = right_taper_m >= 0.85 or (now <= self._plan_shrink_until_r)
    cam_taper_any = cam_taper_l or cam_taper_r

    state = LaneState(
      current_lane=cur_lane,
      total_lanes=tot_lanes,
      left_lanes=cur_lane - 1,
      right_lanes=tot_lanes - cur_lane,
      source=source,
      confidence=confidence,
      lane_width_m=ego_w,
      one_way=inp.one_way,
      road_context=inp.road_context,
      left_taper_m=left_taper_m,
      right_taper_m=right_taper_m,
      valid=True,
    )
    return state, lane_drop_active, cam_taper_any

  def _is_ego_lead(self, cand: RadarPointInput, ego_leads: Sequence[LeadMatchInput]) -> bool:
    for lead in ego_leads:
      if not lead.status:
        continue
      if lead.track_id >= 0 and cand.track_id == lead.track_id:
        return True
      if abs(cand.d_rel - lead.d_rel) < 2.5 and abs(cand.y_rel - lead.y_rel) < 1.0:
        return True
    return False

  @staticmethod
  def _proximity_score(lat_gap: float) -> float:
    if lat_gap >= 2.4:
      return 0.05
    if lat_gap >= 1.8:
      return 0.05 + (2.4 - lat_gap) / 0.6 * 0.07
    if lat_gap >= 1.1:
      return 0.12 + (1.8 - lat_gap) / 0.7 * 0.23
    if lat_gap >= 0.5:
      return 0.35 + (1.1 - lat_gap) / 0.6 * 0.33
    if lat_gap >= 0.1:
      return 0.68 + (0.5 - lat_gap) / 0.4 * 0.24
    return 0.92

  def _estimate_side_vehicles(
    self,
    inp: AwarenessInput,
    lane: LaneState,
    lane_drop_active: bool,
    map_merge_sides: set[str],
  ) -> tuple[tuple[SideVehicle, ...], float, float]:
    now = inp.timestamp_s

    # Merge radar tracks and adj leads (deduplicating adj against liveTracks).
    candidates: list[RadarPointInput] = []
    for pt in inp.live_tracks:
      candidates.append(pt)

    for adj in inp.adjacent_leads:
      dup = False
      for existing in candidates:
        if (adj.track_id >= 0 and adj.track_id == existing.track_id) or (
          abs(adj.d_rel - existing.d_rel) < 3.0 and abs(adj.y_rel - existing.y_rel) < 1.2
        ):
          dup = True
          break
      if not dup:
        candidates.append(adj)

    has_cam = inp.model_valid and len(inp.lane_lines_x) >= 3
    ll1_x = inp.lane_lines_x[1] if has_cam else ()
    ll1_y = inp.lane_lines_y[1] if has_cam else ()
    ll2_x = inp.lane_lines_x[2] if has_cam else ()
    ll2_y = inp.lane_lines_y[2] if has_cam else ()
    re0_x = inp.road_edges_x[0] if (inp.model_valid and len(inp.road_edges_x) >= 1) else ()
    re0_y = inp.road_edges_y[0] if (inp.model_valid and len(inp.road_edges_y) >= 1) else ()
    re1_x = inp.road_edges_x[1] if (inp.model_valid and len(inp.road_edges_x) >= 2) else ()
    re1_y = inp.road_edges_y[1] if (inp.model_valid and len(inp.road_edges_y) >= 2) else ()

    half_w = lane.lane_width_m * 0.5
    vehicles: list[SideVehicle] = []
    seen_ids: set[int] = set()

    min_v_lead = 1.0 if inp.v_ego < 3.0 else 1.8

    for cand in candidates:
      if cand.d_rel < 0.5 or cand.d_rel > 65.0:
        continue
      if abs(cand.y_rel) < 1.0 or abs(cand.y_rel) > 6.2:
        continue
      if self._is_ego_lead(cand, inp.ego_leads):
        continue
      v_lead = inp.v_ego + cand.v_rel
      if inp.v_ego < 1.0 and v_lead < min_v_lead:
        continue
      if v_lead < min_v_lead:
        continue

      model_y = -cand.y_rel
      ego_left_y = _interp(cand.d_rel, ll1_x, ll1_y, -half_w)
      ego_right_y = _interp(cand.d_rel, ll2_x, ll2_y, half_w)

      if model_y < ego_left_y or (cand.y_rel > 0.0 and (ego_left_y - model_y) >= (model_y - ego_right_y)):
        side = "left"
        lat_gap = ego_left_y - model_y
      else:
        side = "right"
        lat_gap = model_y - ego_right_y

      if lat_gap < -0.4 or lat_gap > 4.8:
        continue

      # Track lateral velocity history using curvature-compensated lat_gap.
      hist = self._track_hist.get(cand.track_id)
      ema_inward = 0.0
      dt = 0.0
      if hist is not None:
        dt = now - hist.last_t
        if 0.02 <= dt <= 0.5:
          raw_inward = _clamp(-(lat_gap - hist.lat_gap) / dt, -3.0, 3.0)
          alpha_v = dt / (0.25 + dt)
          ema_inward = hist.ema_inward + alpha_v * (raw_inward - hist.ema_inward)
        elif dt > 0.5:
          ema_inward = 0.0
        else:
          ema_inward = hist.ema_inward

      if abs(cand.yv_rel) > 1e-3:
        # yRel > 0 is left; moving inward decreases yRel on left, increases yRel on right.
        radar_inward = -cand.yv_rel if side == "left" else cand.yv_rel
        v_inward = 0.5 * radar_inward + 0.5 * ema_inward
      else:
        v_inward = ema_inward

      prox_score = self._proximity_score(lat_gap)

      lat_vel_score = 0.0
      if v_inward > 0.10:
        lat_vel_score += 0.50 * _clamp((v_inward - 0.10) / 0.90, 0.0, 1.0)
        ttlc = max(lat_gap, 0.05) / v_inward
        if ttlc < 2.2:
          lat_vel_score += 0.25 * (1.0 - ttlc / 2.2)
      elif v_inward < -0.15:
        lat_vel_score -= 0.22 * _clamp((-v_inward - 0.15) / 0.85, 0.0, 1.0)

      if cand.d_rel <= 32.0:
        long_factor = 1.0
      elif cand.d_rel <= 55.0:
        long_factor = 1.0 - (cand.d_rel - 32.0) / 23.0 * 0.45
      else:
        long_factor = 0.55 - (cand.d_rel - 55.0) / 10.0 * 0.20

      if -1.5 <= cand.v_rel <= 6.0 and cand.d_rel <= 25.0:
        long_factor *= 1.12
      elif cand.v_rel < -6.0 and cand.d_rel < 10.0:
        long_factor *= 0.70

      squeeze_boost = 0.0
      if side == "left":
        edge_squeezed = bool(re0_x) and inp.road_edge_stds[0] < 0.85 and (ego_left_y - _interp(cand.d_rel, re0_x, re0_y, ego_left_y - 4.0)) < 2.3
        if lane.left_taper_m >= 0.8 or lane_drop_active or "left" in map_merge_sides or (now <= self._plan_shrink_until_l) or edge_squeezed:
          squeeze_boost = 0.22
      else:
        edge_squeezed = bool(re1_x) and inp.road_edge_stds[1] < 0.85 and (_interp(cand.d_rel, re1_x, re1_y, ego_right_y + 4.0) - ego_right_y) < 2.3
        if lane.right_taper_m >= 0.8 or lane_drop_active or "right" in map_merge_sides or (now <= self._plan_shrink_until_r) or edge_squeezed:
          squeeze_boost = 0.22

      raw_prob = _clamp((prox_score + lat_vel_score + squeeze_boost) * long_factor, 0.02, 0.99)

      if hist is not None and 0.02 <= dt <= 0.5:
        alpha_p = dt / (0.22 + dt)
        smooth_prob = _clamp(hist.ema_prob + alpha_p * (raw_prob - hist.ema_prob), 0.0, 0.99)
      else:
        smooth_prob = raw_prob

      self._track_hist[cand.track_id] = _TrackHist(
        last_t=now,
        lat_gap=lat_gap,
        ema_inward=ema_inward,
        ema_prob=smooth_prob,
      )
      seen_ids.add(cand.track_id)

      vehicles.append(SideVehicle(
        track_id=cand.track_id,
        side=side,
        d_rel=cand.d_rel,
        y_rel=cand.y_rel,
        v_rel=cand.v_rel,
        v_lead=v_lead,
        lat_gap_m=lat_gap,
        v_inward=v_inward,
        cut_in_prob=smooth_prob,
        source=cand.source,
      ))

    # Prune stale tracks.
    stale_ids = [tid for tid, h in self._track_hist.items() if (now - h.last_t) > TRACK_STALE_S and tid not in seen_ids]
    for tid in stale_ids:
      del self._track_hist[tid]

    # BSM / V-ASM fallback when moving and no close radar track covers the fender.
    if inp.v_ego >= 1.0:
      if inp.left_blindspot and not any(v.side == "left" and v.d_rel < 10.0 for v in vehicles):
        left_merge_ctx = lane.left_taper_m >= 0.8 or lane_drop_active or "left" in map_merge_sides
        prob = 0.35 + (0.25 if left_merge_ctx else 0.0)
        vehicles.append(SideVehicle(
          track_id=-101,
          side="left",
          d_rel=1.5,
          y_rel=2.7,
          v_rel=0.0,
          v_lead=inp.v_ego,
          lat_gap_m=0.9,
          v_inward=0.0,
          cut_in_prob=_clamp(prob, 0.0, 0.99),
          source="bsm",
        ))
      if inp.right_blindspot and not any(v.side == "right" and v.d_rel < 10.0 for v in vehicles):
        right_merge_ctx = lane.right_taper_m >= 0.8 or lane_drop_active or "right" in map_merge_sides
        prob = 0.35 + (0.25 if right_merge_ctx else 0.0)
        vehicles.append(SideVehicle(
          track_id=-102,
          side="right",
          d_rel=1.5,
          y_rel=-2.7,
          v_rel=0.0,
          v_lead=inp.v_ego,
          lat_gap_m=0.9,
          v_inward=0.0,
          cut_in_prob=_clamp(prob, 0.0, 0.99),
          source="bsm",
        ))

    vehicles.sort(key=lambda v: v.cut_in_prob, reverse=True)
    left_top = [v for v in vehicles if v.side == "left"][:2]
    right_top = [v for v in vehicles if v.side == "right"][:2]
    combined = tuple(sorted(left_top + right_top, key=lambda v: v.cut_in_prob, reverse=True))

    left_max = max((v.cut_in_prob for v in vehicles if v.side == "left"), default=0.0)
    right_max = max((v.cut_in_prob for v in vehicles if v.side == "right"), default=0.0)
    return combined, left_max, right_max

  @staticmethod
  def _map_merge_context(inp: AwarenessInput, lane: LaneState) -> tuple[bool, set[str]]:
    text_parts = []
    if inp.hazard:
      text_parts.append(inp.hazard.lower())
    if inp.next_hazard and (inp.next_hazard_distance <= 0.0 or inp.next_hazard_distance <= 250.0):
      text_parts.append(inp.next_hazard.lower())
    joined = " ".join(text_parts)
    if not any(kw in joined for kw in _MERGE_KEYWORDS):
      return False, set()

    sides: set[str] = set()
    if "left" in joined:
      sides.add("left")
    if "right" in joined:
      sides.add("right")
    if not sides and lane.valid:
      if lane.current_lane == lane.total_lanes:
        sides.add("right")
      elif lane.current_lane == 1:
        sides.add("left")
    if not sides:
      sides.update(("left", "right"))
    return True, sides

  def _detect_merge_warning(
    self,
    inp: AwarenessInput,
    lane: LaneState,
    lane_drop_active: bool,
    map_merge_hazard: bool,
    map_merge_sides: set[str],
    vehicles: tuple[SideVehicle, ...],
  ) -> MergeWarning:
    now = inp.timestamp_s
    if inp.v_ego < 5.0:
      self._last_merge_warning = MergeWarning()
      self._merge_hold_until = -1.0
      return self._last_merge_warning

    best: MergeWarning | None = None

    for side in ("left", "right"):
      side_vehicles = [v for v in vehicles if v.side == side]
      bsm_side = inp.left_blindspot if side == "left" else inp.right_blindspot
      taper = lane.left_taper_m if side == "left" else lane.right_taper_m
      plan_w = inp.plan_lane_width_left if side == "left" else inp.plan_lane_width_right
      shrink_until = self._plan_shrink_until_l if side == "left" else self._plan_shrink_until_r

      cam_taper = taper >= 0.85 or (now <= shrink_until)
      map_side_active = map_merge_hazard and (side in map_merge_sides)
      drop_side = lane_drop_active and (
        not lane.valid or lane.total_lanes == 1 or
        (side == "right" and lane.current_lane == lane.total_lanes) or
        (side == "left" and lane.current_lane == 1)
      )
      outer_freeway = (
        lane.valid and
        (lane.road_context == "freeway" or (lane.one_way and lane.total_lanes >= 2 and inp.v_ego >= 18.0)) and
        ((side == "right" and lane.current_lane == lane.total_lanes) or (side == "left" and lane.current_lane == 1)) and
        (plan_w >= 1.5 or bool(side_vehicles) or bsm_side)
      )

      in_window = [v for v in side_vehicles if v.d_rel <= 45.0]
      max_side_prob = max((v.cut_in_prob for v in side_vehicles), default=0.0)
      direct_merging = any(v.cut_in_prob >= 0.55 and v.v_inward >= 0.15 for v in in_window)
      zone_traffic = bsm_side or any(v.cut_in_prob >= 0.30 for v in in_window)
      outer_merging = any(v.d_rel <= 40.0 and v.v_inward >= 0.12 and v.cut_in_prob >= 0.42 for v in side_vehicles)

      triggered = False
      reason = ""
      severity = 0.0

      if (drop_side or map_side_active or cam_taper) and (zone_traffic or direct_merging):
        triggered = True
        if drop_side:
          reason = "lane_drop"
          severity = max(0.70, max_side_prob)
        elif map_side_active:
          reason = "map_merge"
          severity = max(0.65, max_side_prob)
        else:
          reason = "taper"
          severity = max(0.65, max_side_prob)
      elif outer_freeway and outer_merging:
        triggered = True
        reason = "merge_traffic"
        severity = max(0.55, max_side_prob)
      elif direct_merging:
        triggered = True
        reason = "merge_traffic"
        severity = max(0.60, max_side_prob)

      if triggered:
        cand = MergeWarning(
          active=True,
          side=side,
          severity=_clamp(severity, 0.0, 1.0),
          reason=reason,
          max_prob=max_side_prob,
        )
        if best is None or cand.severity > best.severity:
          best = cand

    if best is not None:
      self._last_merge_warning = best
      self._merge_hold_until = now + MERGE_HOLD_S
      return best

    if self._last_merge_warning.active and now <= self._merge_hold_until:
      return self._last_merge_warning

    self._last_merge_warning = MergeWarning()
    return self._last_merge_warning

  def update(self, inp: AwarenessInput) -> AwarenessSnapshot:
    lane, lane_drop_active, _cam_taper_any = self._estimate_lane(inp)
    map_merge_hazard, map_merge_sides = self._map_merge_context(inp, lane)
    vehicles, left_max, right_max = self._estimate_side_vehicles(inp, lane, lane_drop_active, map_merge_sides)
    merge_warning = self._detect_merge_warning(
      inp, lane, lane_drop_active, map_merge_hazard, map_merge_sides, vehicles
    )
    return AwarenessSnapshot(
      lane=lane,
      side_vehicles=vehicles,
      left_max_prob=left_max,
      right_max_prob=right_max,
      merge_warning=merge_warning,
    )
