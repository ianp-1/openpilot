"""Shared Raylib overlay renderer for lane detection, merge warnings, and cut-in probability."""
from __future__ import annotations

import math
import time
import pyray as rl

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.onroad.starpilot.lane_traffic_awareness import (
  AwarenessInput,
  AwarenessSnapshot,
  LaneState,
  LaneTrafficAwareness,
  MergeWarning,
  SideVehicle,
  extract_inputs_from_sm,
)
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

_COLOR_CYAN = rl.Color(56, 189, 248, 255)
_COLOR_AMBER = rl.Color(251, 191, 36, 255)
_COLOR_RED = rl.Color(239, 68, 68, 255)
_COLOR_BG_DARK = rl.Color(12, 16, 22, 190)
_COLOR_BAR_DIM = rl.Color(255, 255, 255, 75)


def _prob_color(prob: float, alpha: int = 255) -> rl.Color:
  base = _COLOR_CYAN if prob < 0.40 else (_COLOR_AMBER if prob < 0.70 else _COLOR_RED)
  return rl.Color(base.r, base.g, base.b, max(0, min(255, alpha)))


def _point_in_rect(x: float, y: float, rect: rl.Rectangle) -> bool:
  return rect.x <= x <= (rect.x + rect.width) and rect.y <= y <= (rect.y + rect.height)


class LaneAwarenessRenderer:
  """Drives LaneTrafficAwareness from ui_state.sm and renders road/HUD overlays."""

  UPDATE_INTERVAL_S = 0.04

  def __init__(self, compact: bool = True) -> None:
    self._compact = compact
    self._estimator = LaneTrafficAwareness()
    self._snapshot = AwarenessSnapshot(
      lane=LaneState(),
      side_vehicles=(),
      left_max_prob=0.0,
      right_max_prob=0.0,
      merge_warning=MergeWarning(),
    )
    self._last_update_mono = -1.0
    self._last_error_log = -1.0
    self._projected_sides: set[str] = set()
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_semi = gui_app.font(FontWeight.SEMI_BOLD)

  def _log_error(self, context: str, exc: Exception) -> None:
    now = time.monotonic()
    if self._last_error_log < 0.0 or (now - self._last_error_log) >= 10.0:
      self._last_error_log = now
      cloudlog.exception(f"lane_awareness_renderer.{context} failed: {exc}")

  def _refresh(self) -> AwarenessSnapshot:
    now = time.monotonic()
    if self._last_update_mono < 0.0 or (now - self._last_update_mono) >= self.UPDATE_INTERVAL_S:
      try:
        inp: AwarenessInput = extract_inputs_from_sm(
          ui_state.sm,
          started_frame=getattr(ui_state, "started_frame", 0),
          params_memory=getattr(ui_state, "params_memory", None),
          now=now,
        )
        self._snapshot = self._estimator.update(inp)
      except Exception as exc:
        self._log_error("_refresh", exc)
      self._last_update_mono = now
    return self._snapshot

  def render_road_overlays(self, rect: rl.Rectangle, model_renderer) -> None:
    """Render merge-side glow bar and projected cut-in % badges on side vehicles."""
    try:
      self._render_road_overlays_inner(rect, model_renderer)
    except Exception as exc:
      self._log_error("render_road_overlays", exc)

  def _render_road_overlays_inner(self, rect: rl.Rectangle, model_renderer) -> None:
    snap = self._refresh()
    self._projected_sides.clear()

    # 1. Directional merge edge pulse glow inside the road overlay layer.
    mw = snap.merge_warning
    if mw.active and mw.side in ("left", "right"):
      pulse = 0.5 + 0.5 * math.sin(rl.get_time() * 8.0)
      bar_w = 14.0 if self._compact else 28.0
      base_col = _COLOR_RED if mw.severity >= 0.65 else _COLOR_AMBER
      alpha_solid = int((110 + 95 * pulse) * max(0.5, mw.severity))
      edge_solid = rl.Color(base_col.r, base_col.g, base_col.b, min(230, alpha_solid))
      edge_clear = rl.Color(base_col.r, base_col.g, base_col.b, 0)
      if mw.side == "left":
        rl.draw_rectangle_gradient_h(
          int(rect.x), int(rect.y), int(bar_w), int(rect.height), edge_solid, edge_clear
        )
      else:
        rl.draw_rectangle_gradient_h(
          int(rect.x + rect.width - bar_w), int(rect.y), int(bar_w), int(rect.height), edge_clear, edge_solid
        )

    # 2. Projected cut-in probability markers for radar/adjacent side vehicles.
    if model_renderer is None:
      return
    path_points = getattr(getattr(model_renderer, "_path", None), "raw_points", None)
    clip_region = getattr(model_renderer, "_clip_region", None)
    if (
      path_points is None
      or getattr(path_points, "ndim", 0) != 2
      or path_points.shape[0] <= 0
      or path_points.shape[1] < 3
      or clip_region is None
    ):
      return

    path_x = path_points[:, 0]
    offset_z = float(getattr(model_renderer, "_path_offset_z", 1.22))
    drawn_rects: list[rl.Rectangle] = []

    font = self._font_bold
    font_size = 18 if self._compact else 30
    pad_x = 7.0 if self._compact else 12.0
    pad_y = 3.0 if self._compact else 6.0
    dot_r = 4.5 if self._compact else 8.0

    for veh in snap.side_vehicles:
      if veh.source == "bsm" or veh.cut_in_prob < 0.15:
        continue

      idx = model_renderer._get_path_length_idx(path_x, veh.d_rel)
      z = float(path_points[idx, 2]) if idx < len(path_points) else 0.0
      pt = model_renderer._map_to_screen(veh.d_rel, -veh.y_rel, z + offset_z)
      if pt is None or not (math.isfinite(pt[0]) and math.isfinite(pt[1])) or not _point_in_rect(pt[0], pt[1], rect):
        continue

      self._projected_sides.add(veh.side)
      sx, sy = float(pt[0]), float(pt[1])
      col = _prob_color(veh.cut_in_prob)

      rl.draw_circle_v(rl.Vector2(sx, sy), dot_r + 2.0, rl.Color(0, 0, 0, 190))
      rl.draw_circle_v(rl.Vector2(sx, sy), dot_r, col)

      pct = round(veh.cut_in_prob * 100)
      if self._compact:
        label = f"{pct}%"
      else:
        label = f"L {pct}%" if veh.side == "left" else f"{pct}% R"

      tsize = measure_text_cached(font, label, font_size)
      box_w = tsize.x + pad_x * 2.0
      box_h = tsize.y + pad_y * 2.0

      bx = max(rect.x + 6.0, min(sx - box_w / 2.0, rect.x + rect.width - box_w - 6.0))
      by = max(rect.y + 6.0, min(sy - box_h - dot_r - 4.0, rect.y + rect.height - box_h - 6.0))
      badge_rect = rl.Rectangle(bx, by, box_w, box_h)

      if any(rl.check_collision_recs(badge_rect, prev) for prev in drawn_rects):
        continue
      drawn_rects.append(badge_rect)

      rl.draw_rectangle_rounded(badge_rect, 0.35, 8, _COLOR_BG_DARK)
      rl.draw_rectangle_rounded_lines_ex(badge_rect, 0.35, 8, 2.0 if self._compact else 3.0, col)
      rl.draw_text_ex(font, label, rl.Vector2(bx + pad_x, by + pad_y), font_size, 0, col)

  def render_hud_overlays(self, rect: rl.Rectangle) -> None:
    """Render top lane indicator pill, merge warning banner, and side-edge probability pills."""
    try:
      snap = self._refresh()
      lane_bottom = rect.y + (8.0 if self._compact else 22.0)

      # 1. Top-center Current Lane Pill
      if snap.lane.valid:
        lane_bottom = self._draw_lane_pill(rect, snap.lane, snap.merge_warning)

      # 2. Merge Warning Banner right beneath the lane pill
      if snap.merge_warning.active:
        self._draw_merge_banner(rect, snap.merge_warning, lane_bottom + (5.0 if self._compact else 10.0))

      # 3. Side-edge cut-in probability pills (when present >= 25%, BSM, or projected off-screen)
      self._draw_side_edge_pills(rect, snap)
    except Exception as exc:
      self._log_error("render_hud_overlays", exc)

  def _draw_lane_pill(self, rect: rl.Rectangle, lane: LaneState, mw: MergeWarning) -> float:
    total = max(1, min(8, lane.total_lanes))
    cur = max(1, min(total, lane.current_lane))

    font = self._font_bold
    font_small = self._font_semi
    font_size = 18 if self._compact else 32
    src_size = 13 if self._compact else 22

    lane_text = f"L{cur}/{total}" if self._compact else f"LANE {cur}/{total}"
    src_text = "M" if lane.source == "MAP+CAM" else ("MAP" if lane.source == "MAP" else "CAM")
    if self._compact and src_text != "M":
      src_text = "C" if lane.source == "CAM" else "M"
    elif not self._compact and lane.source == "MAP+CAM":
      src_text = "MAP+CAM"

    bar_w = 5.0 if self._compact else 10.0
    bar_gap = 3.0 if self._compact else 6.0
    bar_h = 16.0 if self._compact else 28.0
    bars_total_w = total * bar_w + max(0, total - 1) * bar_gap

    text_sz = measure_text_cached(font, lane_text, font_size)
    src_sz = measure_text_cached(font_small, src_text, src_size)

    pad_x = 9.0 if self._compact else 18.0
    inner_gap = 7.0 if self._compact else 14.0
    pill_w = pad_x * 2.0 + bars_total_w + inner_gap * 2.0 + text_sz.x + src_sz.x
    pill_h = 32.0 if self._compact else 56.0
    pill_x = rect.x + (rect.width - pill_w) / 2.0
    pill_y = rect.y + (8.0 if self._compact else 22.0)

    border_col = _COLOR_CYAN
    if mw.active:
      border_col = _COLOR_RED if mw.severity >= 0.65 else _COLOR_AMBER

    pill_rect = rl.Rectangle(pill_x, pill_y, pill_w, pill_h)
    rl.draw_rectangle_rounded(pill_rect, 0.45, 10, _COLOR_BG_DARK)
    rl.draw_rectangle_rounded_lines_ex(pill_rect, 0.45, 10, 2.0 if self._compact else 3.0, rl.Color(border_col.r, border_col.g, border_col.b, 195))

    bars_x = pill_x + pad_x
    bars_y = pill_y + (pill_h - bar_h) / 2.0
    for idx in range(1, total + 1):
      bx = bars_x + (idx - 1) * (bar_w + bar_gap)
      active_col = border_col if idx == cur else _COLOR_BAR_DIM
      rl.draw_rectangle_rounded(rl.Rectangle(bx, bars_y, bar_w, bar_h), 0.4, 4, active_col)

    text_x = bars_x + bars_total_w + inner_gap
    text_y = pill_y + (pill_h - text_sz.y) / 2.0
    rl.draw_text_ex(font, lane_text, rl.Vector2(text_x, text_y), font_size, 0, rl.WHITE)

    src_x = text_x + text_sz.x + inner_gap
    src_y = pill_y + (pill_h - src_sz.y) / 2.0
    rl.draw_text_ex(font_small, src_text, rl.Vector2(src_x, src_y), src_size, 0, rl.Color(175, 195, 215, 220))
    return pill_y + pill_h

  def _draw_merge_banner(self, rect: rl.Rectangle, mw: MergeWarning, top_y: float) -> None:
    pulse = 0.5 + 0.5 * math.sin(rl.get_time() * 9.0)
    bg_col = rl.Color(180, 32, 32, int(205 + 40 * pulse)) if mw.severity >= 0.65 else rl.Color(195, 110, 12, int(205 + 40 * pulse))
    border_col = rl.Color(255, 225, 180, 235)

    if mw.side == "left":
      text = "<< MERGE LEFT" if self._compact else "<< MERGE LEFT TRAFFIC"
    elif mw.side == "right":
      text = "MERGE RIGHT >>" if self._compact else "MERGE RIGHT TRAFFIC >>"
    else:
      text = "MERGE TRAFFIC"

    font = self._font_bold
    font_size = 18 if self._compact else 34
    tsize = measure_text_cached(font, text, font_size)
    pad_x = 12.0 if self._compact else 24.0
    pill_w = tsize.x + pad_x * 2.0
    pill_h = 30.0 if self._compact else 54.0
    pill_x = rect.x + (rect.width - pill_w) / 2.0

    banner_rect = rl.Rectangle(pill_x, top_y, pill_w, pill_h)
    rl.draw_rectangle_rounded(banner_rect, 0.45, 10, bg_col)
    rl.draw_rectangle_rounded_lines_ex(banner_rect, 0.45, 10, 2.0 if self._compact else 3.0, border_col)
    rl.draw_text_ex(font, text, rl.Vector2(pill_x + pad_x, top_y + (pill_h - tsize.y) / 2.0), font_size, 0, rl.WHITE)

  def _draw_side_edge_pills(self, rect: rl.Rectangle, snap: AwarenessSnapshot) -> None:
    left_vehs = [v for v in snap.side_vehicles if v.side == "left"]
    right_vehs = [v for v in snap.side_vehicles if v.side == "right"]

    pill_y = rect.y + rect.height * 0.52
    pill_h = 28.0 if self._compact else 48.0
    font = self._font_bold
    font_size = 18 if self._compact else 30
    pad_x = 9.0 if self._compact else 16.0

    for side, vehs, prob in (
      ("left", left_vehs, snap.left_max_prob),
      ("right", right_vehs, snap.right_max_prob),
    ):
      if not vehs:
        continue
      has_bsm = any(v.source == "bsm" for v in vehs)
      has_offscreen = side not in self._projected_sides
      if not (prob >= 0.25 or has_bsm or has_offscreen):
        continue

      pct = round(prob * 100)
      label = f"< {pct}%" if side == "left" else f"{pct}% >"
      tsize = measure_text_cached(font, label, font_size)
      pill_w = max(66.0 if self._compact else 124.0, tsize.x + pad_x * 2.0)
      pill_x = (rect.x + 10.0) if side == "left" else (rect.x + rect.width - pill_w - 10.0)

      col = _prob_color(prob)
      pill_rect = rl.Rectangle(pill_x, pill_y, pill_w, pill_h)
      rl.draw_rectangle_rounded(pill_rect, 0.42, 8, _COLOR_BG_DARK)
      rl.draw_rectangle_rounded_lines_ex(pill_rect, 0.42, 8, 2.0 if self._compact else 3.0, col)
      rl.draw_text_ex(
        font,
        label,
        rl.Vector2(pill_x + (pill_w - tsize.x) / 2.0, pill_y + (pill_h - tsize.y) / 2.0),
        font_size,
        0,
        col,
      )
