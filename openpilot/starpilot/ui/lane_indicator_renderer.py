"""Compact current-lane indicator pill for StarPilot 7.1.2 (Comma 4 & Big UI)."""
from __future__ import annotations

import time
from typing import Any

from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.ui.lane_position import (
  LanePositionEstimator,
  LanePositionSnapshot,
  build_lane_position_input,
)
from openpilot.starpilot.ui.raylib import rl

_LOG_INTERVAL_S = 30.0
_BG_COLOR = rl.Color(12, 16, 24, 180)
_BORDER_COLOR = rl.Color(255, 255, 255, 42)
_ACTIVE_BAR_COLOR = rl.Color(77, 214, 255, 245)
_INACTIVE_BAR_COLOR = rl.Color(255, 255, 255, 78)
_TEXT_COLOR = rl.Color(242, 247, 255, 245)


class LaneIndicatorRenderer:
  """Draws a minimal current-lane pill (visual lane slots + L<cur>/<tot>) without blocking HUD/alerts."""

  def __init__(self, fonts: Any = None, *, compact: bool = False, mapd_sm: Any = None) -> None:
    self._fonts = fonts
    self._compact = bool(compact)
    self._estimator = LanePositionEstimator()
    self._mapd_sm = mapd_sm
    self._mapd_init_attempted = mapd_sm is not None
    self._last_error_ts = -_LOG_INTERVAL_S

  def reset(self) -> None:
    self._estimator.reset()

  def _poll_mapd(self) -> Any:
    if not self._mapd_init_attempted:
      self._mapd_init_attempted = True
      try:
        import openpilot.cereal.messaging as messaging
        self._mapd_sm = messaging.SubMaster(["mapdOut"])
      except Exception:
        self._mapd_sm = None
    if self._mapd_sm is not None:
      try:
        self._mapd_sm.update(0)
      except Exception:
        pass
    return self._mapd_sm

  def _draw_pill(self, rect: rl.Rectangle, snap: LanePositionSnapshot) -> None:
    if not snap.valid or snap.total_lanes < 1:
      return
    compact = self._compact or rect.width < 900.0
    bar_w = 4.0 if compact else 7.0
    bar_h = 13.0 if compact else 24.0
    bar_gap = 3.0 if compact else 5.0
    pad_x = 8.0 if compact else 16.0
    inner_gap = 7.0 if compact else 13.0
    pill_h = 26.0 if compact else 48.0
    top_y = rect.y + (10.0 if compact else 24.0)
    font_size = 14 if compact else 26

    bars_count = min(max(snap.total_lanes, 1), 8)
    bars_total_w = bars_count * bar_w + max(0, bars_count - 1) * bar_gap
    label = f"L{snap.current_lane}/{snap.total_lanes}"

    if self._fonts is not None:
      from openpilot.starpilot.ui.presentation import FontRole
      text_size = self._fonts.measure(label, FontRole.SEMI_BOLD, font_size)
      text_w = float(text_size.width)
      text_h = float(text_size.height)
    else:
      text_w = float(rl.measure_text(label, font_size))
      text_h = float(font_size)

    pill_w = pad_x + bars_total_w + inner_gap + text_w + pad_x
    pill_x = rect.x + (rect.width - pill_w) * 0.5
    pill_rect = rl.Rectangle(pill_x, top_y, pill_w, pill_h)

    rl.draw_rectangle_rounded(pill_rect, 0.48, 8, _BG_COLOR)
    rl.draw_rectangle_rounded_lines_ex(pill_rect, 0.48, 8, 1.0 if compact else 1.5, _BORDER_COLOR)

    bx = pill_x + pad_x
    by = top_y + (pill_h - bar_h) * 0.5
    for idx in range(1, bars_count + 1):
      color = _ACTIVE_BAR_COLOR if idx == snap.current_lane else _INACTIVE_BAR_COLOR
      rl.draw_rectangle_rounded(rl.Rectangle(bx, by, bar_w, bar_h), 0.5, 4, color)
      bx += bar_w + bar_gap

    tx = pill_x + pad_x + bars_total_w + inner_gap
    ty = top_y + (pill_h - text_h) * 0.5
    if self._fonts is not None:
      from openpilot.starpilot.ui.presentation import FontRole
      self._fonts.draw(label, FontRole.SEMI_BOLD, font_size, tx, ty, _TEXT_COLOR)
    else:
      rl.draw_text(label, int(tx), int(ty), font_size, _TEXT_COLOR)

  def render(self, rect: rl.Rectangle, ui_state_obj: Any, state: Any = None) -> None:
    try:
      if state is not None:
        alert = getattr(state, "alert", None)
        if alert is not None and (getattr(alert, "critical", False) or str(getattr(alert, "size", "none")).lower() not in ("none", "alertsize.none", "0")):
          return
        if getattr(state, "reverse_driver_camera", False):
          return
      if ui_state_obj is None or not getattr(ui_state_obj, "started", False):
        return
      mapd_sm = self._poll_mapd()
      inp = build_lane_position_input(
        ui_state_obj.sm,
        mapd_sm=mapd_sm,
        started_frame=int(getattr(ui_state_obj, "started_frame", 0)),
        timestamp_s=time.monotonic(),
      )
      snap = self._estimator.update(inp)
      self._draw_pill(rect, snap)
    except Exception:
      now = time.monotonic()
      if (now - self._last_error_ts) >= _LOG_INTERVAL_S:
        self._last_error_ts = now
        cloudlog.exception("LaneIndicatorRenderer failed")
