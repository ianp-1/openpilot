"""Map+camera current lane detection for StarPilot 7.1.2 UI (current lane only)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence


DEFAULT_LANE_WIDTH_M = 3.6
MIN_LANE_WIDTH_M = 2.8
MAX_LANE_WIDTH_M = 4.6
NEAR_SAMPLE_X_M = 12.0
LANE_HYSTERESIS_S = 0.40


def _clamp(value: float, lo: float, hi: float) -> float:
  return lo if value < lo else (hi if value > hi else value)


def _finite(value: Any, default: float = 0.0) -> float:
  try:
    v = float(value)
  except (TypeError, ValueError):
    return default
  return v if math.isfinite(v) else default


def _iter_seq(seq: Any, max_items: int | None = None) -> list[Any]:
  """Iterate index-by-index so pycapnp _DynamicListReader is never sliced."""
  if seq is None:
    return []
  try:
    n = len(seq)
  except TypeError:
    out: list[Any] = []
    for item in seq:
      out.append(item)
      if max_items is not None and len(out) >= max_items:
        break
    return out
  if max_items is not None:
    n = min(n, max_items)
  return [seq[i] for i in range(n)]


def _xy_tuple(poly: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
  xs = tuple(_finite(v, 0.0) for v in _iter_seq(getattr(poly, "x", None)))
  ys = tuple(_finite(v, 0.0) for v in _iter_seq(getattr(poly, "y", None)))
  n = min(len(xs), len(ys))
  return xs[:n], ys[:n]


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


def _sm_ready(sm: Any, key: str, started_frame: int, *, require_started_frame: bool = True) -> bool:
  if sm is None:
    return False
  try:
    if key not in sm.valid or not sm.valid[key]:
      return False
    if key in sm.alive and not sm.alive[key]:
      return False
    if require_started_frame and key in sm.recv_frame and sm.recv_frame[key] <= started_frame:
      return False
    return True
  except Exception:
    return False


def _sm_get(sm: Any, key: str) -> Any:
  try:
    return sm[key]
  except Exception:
    return None


def _is_lane_change_active(meta: Any) -> bool:
  if meta is None:
    return False
  state = getattr(meta, "laneChangeState", None)
  if state is None:
    return False
  text = str(state).lower()
  return text not in ("off", "0", "none", "")


@dataclass(frozen=True)
class LanePositionSnapshot:
  valid: bool = False
  current_lane: int = 1
  total_lanes: int = 1
  confidence: float = 0.0
  source: str = ""


@dataclass
class LanePositionInput:
  timestamp_s: float = 0.0
  model_valid: bool = False
  lane_change_active: bool = False
  lane_lines_x: tuple[tuple[float, ...], ...] = ()
  lane_lines_y: tuple[tuple[float, ...], ...] = ()
  lane_line_probs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
  road_edges_x: tuple[tuple[float, ...], ...] = ()
  road_edges_y: tuple[tuple[float, ...], ...] = ()
  road_edge_stds: tuple[float, ...] = (1.0, 1.0)
  mapd_valid: bool = False
  tile_loaded: bool = False
  map_lanes: int = 0
  one_way: bool = False
  estimated_road_width: float = 0.0
  distance_from_way_center: float = 0.0


def build_lane_position_input(
  sm: Any,
  *,
  mapd_sm: Any = None,
  started_frame: int = 0,
  timestamp_s: float | None = None,
) -> LanePositionInput:
  now = time.monotonic() if timestamp_s is None else float(timestamp_s)
  inp = LanePositionInput(timestamp_s=now)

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

      raw_stds = [max(0.05, _finite(s, 1.0)) for s in _iter_seq(getattr(model, "roadEdgeStds", None), 2)]
      while len(raw_stds) < 2:
        raw_stds.append(1.0)
      inp.road_edge_stds = tuple(raw_stds[:2])

  map_src = mapd_sm if mapd_sm is not None else sm
  if _sm_ready(map_src, "mapdOut", started_frame, require_started_frame=False):
    m = _sm_get(map_src, "mapdOut")
    if m is not None:
      inp.mapd_valid = True
      inp.tile_loaded = bool(getattr(m, "tileLoaded", False))
      inp.map_lanes = max(0, int(_finite(getattr(m, "lanes", 0), 0.0)))
      inp.one_way = bool(getattr(m, "oneWay", False))
      inp.estimated_road_width = max(0.0, _finite(getattr(m, "estimatedRoadWidth", 0.0), 0.0))
      inp.distance_from_way_center = _finite(getattr(m, "distanceFromWayCenter", 0.0), 0.0)

  return inp


class LanePositionEstimator:
  """Stateful map+camera current lane estimator with flicker hysteresis."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._committed_lane: tuple[int, int] | None = None
    self._pending_lane: tuple[int, int] | None = None
    self._pending_since: float = 0.0

  @staticmethod
  def _sample_boundary(inp: LanePositionInput, is_edge: bool, idx: int, x_query: float, default: float) -> float:
    xs_list = inp.road_edges_x if is_edge else inp.lane_lines_x
    ys_list = inp.road_edges_y if is_edge else inp.lane_lines_y
    if idx >= len(xs_list) or idx >= len(ys_list):
      return default
    return _interp(x_query, xs_list[idx], ys_list[idx], default)

  def update(self, inp: LanePositionInput) -> LanePositionSnapshot:
    now = inp.timestamp_s
    has_cam = inp.model_valid and len(inp.lane_lines_x) >= 3 and len(inp.road_edges_x) >= 2
    y_l = self._sample_boundary(inp, False, 1, NEAR_SAMPLE_X_M, -1.8) if has_cam else -1.8
    y_r = self._sample_boundary(inp, False, 2, NEAR_SAMPLE_X_M, 1.8) if has_cam else 1.8
    ego_w = _clamp(y_r - y_l, MIN_LANE_WIDTH_M, MAX_LANE_WIDTH_M) if has_cam else DEFAULT_LANE_WIDTH_M

    edge_l = self._sample_boundary(inp, True, 0, NEAR_SAMPLE_X_M, y_l) if has_cam else y_l
    edge_r = self._sample_boundary(inp, True, 1, NEAR_SAMPLE_X_M, y_r) if has_cam else y_r
    gap_l = max(0.0, y_l - edge_l) if has_cam else 0.0
    gap_r = max(0.0, edge_r - y_r) if has_cam else 0.0

    def _side_lanes(gap: float, outer_prob: float) -> int:
      if not has_cam:
        return 0
      if outer_prob < 0.25 and gap < 2.3:
        return 0
      count = int(_clamp(round((gap - 0.55) / ego_w), 0, 4))
      if count == 0 and outer_prob >= 0.45 and gap >= 2.35:
        count = 1
      return count

    cam_left = _side_lanes(gap_l, inp.lane_line_probs[0])
    cam_right = _side_lanes(gap_r, inp.lane_line_probs[3])

    conf_l = _clamp(1.0 - inp.road_edge_stds[0], 0.0, 1.0) if has_cam else 0.0
    conf_r = _clamp(1.0 - inp.road_edge_stds[1], 0.0, 1.0) if has_cam else 0.0

    directional_lanes = 0
    if inp.mapd_valid and inp.tile_loaded and inp.map_lanes > 0:
      directional_lanes = int(inp.map_lanes) if inp.one_way else max(1, int(inp.map_lanes) // 2)
      directional_lanes = int(_clamp(directional_lanes, 1, 8))

    if directional_lanes == 0 and not has_cam:
      return LanePositionSnapshot(valid=False)

    cam_usable = has_cam and (conf_l > 0.15 or conf_r > 0.15 or inp.lane_line_probs[1] > 0.2 or inp.lane_line_probs[2] > 0.2)

    if directional_lanes > 0:
      total_lanes = directional_lanes
      if cam_usable and conf_l >= 0.55 and conf_r >= 0.55 and (1 + cam_left + cam_right) > directional_lanes:
        total_lanes = int(_clamp(1 + cam_left + cam_right, 1, 8))

      lane_from_l = int(_clamp(1 + cam_left, 1, total_lanes))
      lane_from_r = int(_clamp(total_lanes - cam_right, 1, total_lanes))

      if cam_usable and cam_left == 0 and conf_l >= 0.35:
        raw_lane = 1
      elif cam_usable and cam_right == 0 and conf_r >= 0.35:
        raw_lane = total_lanes
      elif cam_usable and (conf_l + conf_r) > 0.1:
        weighted = (lane_from_l * conf_l + lane_from_r * conf_r) / (conf_l + conf_r)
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
    return LanePositionSnapshot(
      valid=True,
      current_lane=cur_lane,
      total_lanes=tot_lanes,
      confidence=confidence,
      source=source,
    )
