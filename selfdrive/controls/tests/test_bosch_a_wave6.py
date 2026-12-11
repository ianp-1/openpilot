from types import SimpleNamespace
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise_state import PCM_ENGAGE_GRACE_FRAMES, PcmEngagement
from openpilot.selfdrive.controls.lib import bosch_a_ghost as G
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib import long_mpc as m


def _lead(tid=22, d=20.0, v=-5.0, y=-0.8, v_lead=8.0, a_lead=-1.0, status=True):
  return SimpleNamespace(status=status, radarTrackId=tid, dRel=d, vRel=v, yRel=y, vLeadK=v_lead, aLeadK=a_lead)


GONE = _lead(status=False, tid=-1, d=0.0, v=0.0, y=0.0, v_lead=0.0, a_lead=0.0)
CAM_SEES = (0.9, 21.5)
CAM_CLEAR = (0.1, 80.0)


def test_ghost_lateral_exit_and_cause_gone():
  gl = G.GhostLetoff(DT_MDL)
  assert gl.update(_lead(), -3.0, 13.0, {22: -0.8}, CAM_SEES) == (None, None)
  assert gl.update(GONE, -3.0, 13.0, {22: -0.9}, CAM_SEES) == (None, None)
  assert gl.update(GONE, -2.5, 12.0, {22: -1.6}, CAM_SEES) == (G.FAST_JERK, 0.0)
  assert gl.no_gas
  gl.update(GONE, -1.0, 12.0, {22: -3.1}, CAM_SEES)
  assert not gl.no_gas

  # Cause-gone: braking target + aLead <= -2.0 while vLead rises >= 1.0 m/s
  gl_cg = G.GhostLetoff(DT_MDL)
  for _ in range(3):
    assert gl_cg.update(_lead(v_lead=8.0, a_lead=-1.0), -1.0, 13.0, {22: -0.8}, CAM_SEES) == (None, None)
  out = (None, None)
  for i in range(10):
    out = gl_cg.update(_lead(v_lead=8.0 + 0.15 * i, a_lead=-2.5), -2.5, 13.0, {22: -0.8}, CAM_SEES)
  assert out == (G.FAST_JERK, 0.0) and gl_cg.ghost is not None and gl_cg.lift == -1.0
  lifted = G.apply_ghost_letoff(gl_cg, -2.5, -2.5, DT_MDL, lead_one=_lead(v_lead=9.5, a_lead=-2.5), v_ego=13.0, raw_y={22: -0.8}, model_lead0=CAM_SEES)
  assert lifted == -2.5 + G.FAST_JERK * DT_MDL > -2.5


def test_radar_lead_accel_floor_and_rearm():
  class _Mpc(SimpleNamespace):
    radar_lead_accel = m.LongitudinalMpc.radar_lead_accel

  mpc = _Mpc(_radar_floored=False)
  n_young = int(round(m.RADAR_LEAD_FLOOR_S / DT_MDL))
  out = [mpc.radar_lead_accel(SimpleNamespace(aLeadK=-3.0, radarTrackId=7)) for _ in range(20)]
  assert out[:n_young] == [m.RADAR_LEAD_FLOOR] * n_young
  assert out[n_young:] == [-3.0] * (20 - n_young)
  assert mpc._radar_floored

  # Missing track id stays stock
  assert mpc.radar_lead_accel(SimpleNamespace(aLeadK=-3.0, radarTrackId=-1)) == -3.0

  # Single calm frame does not rearm; full calm duration rearms
  assert mpc.radar_lead_accel(SimpleNamespace(aLeadK=-0.3, radarTrackId=7)) == -0.3
  assert mpc.radar_lead_accel(SimpleNamespace(aLeadK=-3.0, radarTrackId=7)) == -3.0
  for _ in range(int(np.ceil(m.RADAR_LEAD_CALM_S / DT_MDL))):
    mpc.radar_lead_accel(SimpleNamespace(aLeadK=0.0, radarTrackId=7))
  assert mpc.radar_lead_accel(SimpleNamespace(aLeadK=-3.0, radarTrackId=7)) == m.RADAR_LEAD_FLOOR


def test_crash_check_asks_unfloored_plan_and_keeps_floored_plan(monkeypatch):
  def run_mpc(spare: bool):
    mpc = m.LongitudinalMpc()
    mpc.enable_radar_lead_floor = True
    mpc.set_cur_state(25.0, 0.0)
    solves = []
    orig_solve = mpc._solve
    monkeypatch.setattr(mpc, "_solve", lambda *a: solves.append(1) or orig_solve(*a))
    if not spare:
      monkeypatch.setattr(mpc, "_crash_hit", lambda *a: False)
    rs = SimpleNamespace(
      leadOne=SimpleNamespace(status=True, radar=True, radarTrackId=3, dRel=18.0, vLead=14.0, aLeadK=-3.0, aLeadTau=0.3, modelProb=0.95, yRel=0.0),
      leadTwo=SimpleNamespace(status=False, radar=False, radarTrackId=-1, dRel=0.0, vLead=0.0, aLeadK=0.0, aLeadTau=0.3, modelProb=0.0, yRel=0.0),
    )
    x = np.zeros(m.N + 1)
    v = np.zeros(m.N + 1)
    a = np.zeros(m.N + 1)
    j = np.zeros(m.N + 1)
    mpc.update(rs, 30.0, x.copy(), v.copy(), a.copy(), j.copy(), 1.0, 1.0)
    plan = mpc.x_sol.copy()
    mpc.update(rs, 30.0, x.copy(), v.copy(), a.copy(), j.copy(), 1.0, 1.0)
    return plan, mpc.x_sol.copy(), len(solves)

  p1, p2, n_spare = run_mpc(True)
  q1, q2, n_base = run_mpc(False)
  assert n_base == 2 and n_spare > n_base
  assert np.array_equal(p1, q1) and np.allclose(p2, q2, atol=1e-4)


def test_build_model_lead_trajectory_holds_stopped_radar_lead():
  model_lead = SimpleNamespace(prob=0.95, x=[5.0 + 0.5 * i for i in range(len(m.LEAD_T_IDXS_MODEL))], v=[2.0] * len(m.LEAD_T_IDXS_MODEL))
  stopped_radar = SimpleNamespace(status=True, radar=True, dRel=5.0, vLead=0.2, aLeadK=0.5)
  assert m.build_model_lead_trajectory(model_lead, stopped_radar, 0.0) is None
  moving_radar = SimpleNamespace(status=True, radar=True, dRel=12.0, vLead=5.0, aLeadK=0.5)
  assert m.build_model_lead_trajectory(model_lead, moving_radar, 5.0) is not None


def test_pcm_engagement_grace():
  pe = PcmEngagement()
  seq = [(False, False)] * 3 + [(True, False)] * PCM_ENGAGE_GRACE_FRAMES + [(True, True)] * 5
  assert not any(pe.declined(p, e) for p, e in seq)
  # Beyond grace window while still not enabled -> declined
  pe2 = PcmEngagement()
  out = [pe2.declined(True, False) for _ in range(PCM_ENGAGE_GRACE_FRAMES + 3)]
  assert out == [False] * PCM_ENGAGE_GRACE_FRAMES + [True] * 3
  assert not pe2.declined(False, False)


def test_radar_floor_shadow_crash_check_does_not_corrupt_filter_or_double_tick_duplicate_lead():
  mpc = m.LongitudinalMpc()
  mpc.enable_radar_lead_floor = True
  mpc.current_filter_time = m.LEAD_FILTER_TIME_HIGH
  mpc.lead_a_filter = m.FirstOrderFilter(0.0, m.LEAD_FILTER_TIME_HIGH, m.DT_MDL)
  mpc.lead_v_filter = m.FirstOrderFilter(30.0, m.LEAD_FILTER_TIME_HIGH, m.DT_MDL)
  mpc.set_cur_state(30.5, 0.0)

  lead_rad = SimpleNamespace(status=True, radar=True, radarTrackId=16, dRel=93.5, vRel=-5.5, vLead=25.0, aLeadK=-5.0, aLeadTau=0.1, modelProb=0.75, yRel=0.2)
  rs = SimpleNamespace(leadOne=lead_rad, leadTwo=lead_rad)
  x = np.zeros(m.N + 1)
  v = np.full(m.N + 1, 30.5)
  a = np.zeros(m.N + 1)
  j = np.zeros(m.N + 1)

  n_young = int(round(m.RADAR_LEAD_FLOOR_S / m.DT_MDL))
  for _ in range(n_young):
    mpc.update(rs, 31.0, x.copy(), v.copy(), a.copy(), j.copy(), 1.0, 1.45)
    assert mpc.lead_a_filter.x >= m.RADAR_LEAD_FLOOR - 1e-6

  # Transition from radar lead to calm vision lead: filter must release immediately instead of lagging at -1.0/-3.0
  lead_vis = SimpleNamespace(status=True, radar=False, radarTrackId=-1, dRel=108.0, vRel=-4.0, vLead=26.5, aLeadK=0.0, aLeadTau=0.3, modelProb=0.60, yRel=0.3)
  mpc.update(SimpleNamespace(leadOne=lead_vis, leadTwo=lead_vis), 31.0, x.copy(), v.copy(), a.copy(), j.copy(), 1.0, 1.45)
  assert mpc.lead_a_filter.x >= -0.05

  # Non-CR-V (enable_radar_lead_floor=False, e.g. MEB) keeps baseline unfloored behavior
  mpc_meb = m.LongitudinalMpc()
  mpc_meb.enable_radar_lead_floor = False
  mpc_meb.set_cur_state(30.5, 0.0)
  for _ in range(3):
    mpc_meb.update(rs, 31.0, x.copy(), v.copy(), a.copy(), j.copy(), 1.0, 1.45)
  assert mpc_meb.lead_a_filter.x < m.RADAR_LEAD_FLOOR
