"""Blindspot abort of a committed lane change: 3 s window, re-signal latch, and alert timer."""

from types import SimpleNamespace
import unittest

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper


def _toggles(**changes):
  vals = {
    "minimum_lane_change_speed": 20 * CV.MPH_TO_MS,
    "lane_changes": True,
    "lane_changes_require_cruise": False,
    "lane_change_delay": 0.0,
    "lane_detection_width": 0.0,
    "one_lane_change": True,
    "nudgeless_lane_change": False,
    "nudgeless_lane_change_only_when_engaged": False,
    "use_turn_desires": False,
    "abort_on_blindspot": True,
  }
  vals.update(changes)
  return SimpleNamespace(**vals)


def _car(**changes):
  vals = {
    "vEgo": 30 * CV.MPH_TO_MS,
    "leftBlinker": False,
    "rightBlinker": False,
    "steeringPressed": False,
    "steeringTorque": 0.0,
    "leftBlindspot": False,
    "rightBlindspot": False,
    "standstill": False,
    "cruiseState": SimpleNamespace(enabled=True),
  }
  vals.update(changes)
  return SimpleNamespace(**vals)


def _plan():
  return SimpleNamespace(laneWidthLeft=3.5, laneWidthRight=3.5)


def _starting(toggles, side="left"):
  helper = DesireHelper()
  blinker = {"leftBlinker": True} if side == "left" else {"rightBlinker": True}
  torque = 2000 if side == "left" else -2000
  helper.update(_car(**blinker), True, 1.0, _plan(), toggles)
  helper.update(_car(**blinker, steeringPressed=True, steeringTorque=torque), True, 1.0, _plan(), toggles)
  assert helper.lane_change_state == log.LaneChangeState.laneChangeStarting
  return helper


class DesireHelperBlindspotAbortTests(unittest.TestCase):
  def test_abort_inside_window_left_and_right(self):
    toggles = _toggles()
    for side, spot in (("left", "leftBlindspot"), ("right", "rightBlindspot")):
      with self.subTest(side=side):
        helper = _starting(toggles, side)
        for _ in range(10):
          helper.update(_car(leftBlinker=(side == "left"), rightBlinker=(side == "right")), True, 1.0, _plan(), toggles)
        helper.update(_car(leftBlinker=(side == "left"), rightBlinker=(side == "right"), **{spot: True}), True, 1.0, _plan(), toggles)
        self.assertAlmostEqual(helper.lane_change_timer, 0.0)
        self.assertEqual((helper.lane_change_state, helper.lane_change_direction, helper.desire),
                         (log.LaneChangeState.off, log.LaneChangeDirection.none, log.Desire.none))
        self.assertTrue(helper.abort_latched)
        self.assertTrue(helper.aborted_alert_active)

  def test_blindspot_past_abort_window_ignored(self):
    toggles = _toggles()
    helper = _starting(toggles, "left")
    for _ in range(64):  # 3.2 s at DT_MDL=0.05
      helper.update(_car(leftBlinker=True), True, 1.0, _plan(), toggles)
    helper.update(_car(leftBlinker=True, leftBlindspot=True), True, 1.0, _plan(), toggles)
    self.assertEqual(helper.lane_change_state, log.LaneChangeState.laneChangeStarting)
    self.assertFalse(helper.abort_latched)

  def test_opposite_side_blindspot_ignored(self):
    toggles = _toggles()
    helper = _starting(toggles, "left")
    for _ in range(5):
      helper.update(_car(leftBlinker=True), True, 1.0, _plan(), toggles)
    helper.update(_car(leftBlinker=True, rightBlindspot=True), True, 1.0, _plan(), toggles)
    self.assertEqual(helper.lane_change_state, log.LaneChangeState.laneChangeStarting)
    self.assertFalse(helper.abort_latched)

  def test_toggle_off_keeps_prior_behavior(self):
    toggles = _toggles(abort_on_blindspot=False)
    helper = _starting(toggles, "left")
    for _ in range(5):
      helper.update(_car(leftBlinker=True), True, 1.0, _plan(), toggles)
    helper.update(_car(leftBlinker=True, leftBlindspot=True), True, 1.0, _plan(), toggles)
    self.assertEqual(helper.lane_change_state, log.LaneChangeState.laneChangeStarting)
    self.assertFalse(helper.abort_latched)
    self.assertFalse(helper.aborted_alert_active)

  def test_held_signal_requires_full_release_before_retry(self):
    toggles = _toggles(one_lane_change=False)
    helper = _starting(toggles, "left")
    for _ in range(5):
      helper.update(_car(leftBlinker=True), True, 1.0, _plan(), toggles)
    helper.update(_car(leftBlinker=True, leftBlindspot=True), True, 1.0, _plan(), toggles)
    helper.update(_car(leftBlinker=True, rightBlinker=True), True, 1.0, _plan(), toggles)
    helper.update(_car(leftBlinker=True), True, 1.0, _plan(), toggles)
    self.assertEqual(helper.lane_change_state, log.LaneChangeState.off)
    helper.update(_car(), True, 1.0, _plan(), toggles)
    self.assertFalse(helper.abort_latched)
    helper.update(_car(leftBlinker=True), True, 1.0, _plan(), toggles)
    self.assertEqual(helper.lane_change_state, log.LaneChangeState.preLaneChange)
    self.assertFalse(helper.aborted_alert_active)


if __name__ == "__main__":
  unittest.main()
