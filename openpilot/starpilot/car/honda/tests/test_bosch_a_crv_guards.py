"""Tests for Wave 9/10 Honda Bosch-A acquisition and coasting guards."""
from __future__ import annotations

import math
from types import SimpleNamespace as NS
import unittest

from openpilot.starpilot.car.honda.radar import (
  HONDA_BOSCH_A_COAST_ACCEL_DECAY,
  Track,
  get_lead,
  honda_bosch_a_radar_acquisition_sane,
  honda_bosch_a_radar_coast_sane,
)


def _kalman_params():
  return NS(A=[[1.0, 0.05], [0.0, 1.0]], C=[1.0, 0.0], K=[[0.3], [0.2]])


def _vision_lead(d_rel: float, v_lead: float, prob: float = 0.96, y: float = 0.0):
  return NS(x=[d_rel + 1.52], y=[y], v=[v_lead], a=[0.0], xStd=[6.0], yStd=[0.6], vStd=[1.5], prob=prob)


class TestBoschACrvGuards(unittest.TestCase):
  def test_wave9_acquisition_defers_cold_start_phantom_and_admits_real_closure(self):
    tr = Track(10, 20.0, _kalman_params())
    # Cold-start phantom at highway speed: claims -12 m/s closing while range stays flat (~50 m)
    for i in range(6):
      tr.update(50.0, 0.0, -12.0, 20.0, True, True, t_now=100.0 + i * 0.07)
    vision = _vision_lead(50.0, 31.0, prob=0.96)
    self.assertFalse(honda_bosch_a_radar_acquisition_sane(tr, vision, v_ego=32.0, preferred_track_id=-1))

    lead = get_lead(
      v_ego=32.0,
      ready=True,
      tracks={10: tr},
      lead_msg=vision,
      model_v_ego=32.0,
      starpilot_toggles=NS(lead_detection_probability=0.35),
      low_speed_override=False,
      lead_prob=0.96,
      preferred_track_id=-1,
      vision_state=NS(prev_aLeadK=0.0),
    )
    self.assertTrue(lead['present'])
    self.assertFalse(lead['radar'])

    # Real closing lead: range physically drops >= 4.5 m matching vRel
    real_tr = Track(11, 20.0, _kalman_params())
    for i in range(6):
      t = 200.0 + i * 0.07
      d = 50.0 - 12.0 * (i * 0.07)
      real_tr.update(d, 0.0, -12.0, 20.0, True, True, t_now=t)
    # 5 * 0.07 * 12 = 4.2 m; add one more sweep -> 5.04 m drop
    real_tr.update(50.0 - 12.0 * 0.42, 0.0, -12.0, 20.0, True, True, t_now=200.42)
    self.assertTrue(honda_bosch_a_radar_acquisition_sane(real_tr, vision, v_ego=32.0, preferred_track_id=-1))

  def test_wave10_coast_decays_kf_accel_via_set_x_and_defers_contradicted_coast(self):
    tr = Track(20, 30.0, _kalman_params())
    # Establish track with negative accel via measurements
    for i in range(5):
      tr.update(45.0 - i * 0.4, 0.0, -5.0, 27.0 - i * 0.5, True, True, t_now=10.0 + i * 0.07)
    tr.kf.set_x([[25.0], [-2.5]])
    a0 = tr.kf.x[1][0]
    self.assertAlmostEqual(a0, -2.5, places=6)

    # Sustained m=0 coast sweeps where range actually opens (+1.5 m/s) while vRel stays frozen at -5.0 m/s
    for i in range(1, 6):
      t = 10.35 + i * 0.07
      d = 43.4 + 1.5 * (i * 0.07)
      tr.update(d, 0.0, -5.0, 25.0, False, False, t_now=t, coast_update=True)

    self.assertEqual(tr.coast_sweeps, 5)
    self.assertAlmostEqual(tr.aLeadK, a0 * (HONDA_BOSCH_A_COAST_ACCEL_DECAY ** 5), places=6)
    self.assertTrue(math.isfinite(tr.vRelRange) and tr.vRelRange > 0.5)
    self.assertFalse(honda_bosch_a_radar_coast_sane(tr, v_ego=30.0))

    # Real stopped car closing fast: range drops matching vRel -> coast_sane MUST stay True
    real_stop = Track(21, 0.0, _kalman_params())
    for i in range(6):
      t = 20.0 + i * 0.07
      d = 45.0 - 20.0 * (i * 0.07)
      real_stop.update(d, 0.0, -20.0, 0.0, False, False, t_now=t, coast_update=True)
    self.assertTrue(honda_bosch_a_radar_coast_sane(real_stop, v_ego=20.0))

  def test_close_range_cutin_never_delayed(self):
    tr = Track(30, 15.0, _kalman_params())
    tr.update(18.0, 0.0, -15.0, 15.0, True, True, t_now=1.0)
    vision = _vision_lead(18.0, 30.0, prob=0.99)
    self.assertTrue(honda_bosch_a_radar_acquisition_sane(tr, vision, v_ego=30.0))
    self.assertTrue(honda_bosch_a_radar_coast_sane(tr, v_ego=30.0))


if __name__ == "__main__":
  unittest.main()
