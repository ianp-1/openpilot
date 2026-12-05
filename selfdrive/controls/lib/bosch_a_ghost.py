"""Bosch-A ghost brake let-off (ported from Biscuit-Labs PR #104 + PR #153 cause-gone tail lift).

Releases lingering brakes when a braking lead exits the lane, drops out cleanly, or shows rising
speed inconsistent with hard braking, without removing radar points or adding braking.
"""

from __future__ import annotations

from types import SimpleNamespace


FAST_JERK = 5.0
BRAKE_RELEASE_JERK = 2.5
TRIGGER_PREV_TARGET = -0.5
TRIGGER_JUMP_M = 10.0
TRIGGER_VREL = -0.5
STOP_GAP_M = 4.0
GHOST_MAX_S = 3.0
NOGAS_MAX_S = 1.5
MERGE_M = 6.0
CLOSE_D_M = 40.0
CLOSE_VREL = -1.0
CLEAR_DY = 0.3
CLEAR_Y_LETOFF = 1.5
CLEAR_Y_GAS = 3.0
CAM_CLEAR_PROB = 0.3
CAM_FAR_M = 15.0
CAM_CLEAR_S = 0.3
CAM_RADAR_DX = 1.5
CAM_RADAR_Y = 1.8

CG_ALEAD = -2.0
CG_REC = 1.0
CG_WIN_S = 0.4
CG_BACK_S = 0.5
CG_MAX_S = 1.5
CG_REFALL = 1.0
CG_LIFT = True


def ghost_a_req(d: float, v_ego: float, v_lead: float, a_lead: float) -> float:
  """Decel that stops us STOP_GAP_M behind a lead at gap d that brakes at a_lead (<= 0) to a stop."""
  v_ego, v_lead = max(v_ego, 0.0), max(v_lead, 0.0)
  a_lead = min(a_lead, 0.0)
  lead_stop = v_lead * v_lead / (2.0 * -a_lead) if a_lead < -0.05 else 1e6
  room = d + lead_stop - STOP_GAP_M
  if room <= 0.5 or d - STOP_GAP_M <= 0.5:
    return -10.0
  if v_ego <= v_lead and a_lead >= -0.05:
    return 0.0
  if a_lead >= -0.05:
    return -min(10.0, (v_ego - v_lead) ** 2 / (2.0 * max(d - STOP_GAP_M, 0.5)))
  return -min(10.0, v_ego * v_ego / (2.0 * room))


def _snap(lead):
  if lead is None:
    return None
  active = getattr(lead, "status", None)
  if active is None:
    active = getattr(lead, "present", False)
  if not bool(active):
    return None
  return SimpleNamespace(
    tid=int(getattr(lead, "radarTrackId", -1)),
    dRel=float(lead.dRel),
    vRel=float(getattr(lead, "vRel", 0.0)),
    vLead=float(getattr(lead, "vLeadK", getattr(lead, "vLead", 0.0))),
    aLead=float(getattr(lead, "aLeadK", 0.0)),
    yRel=float(getattr(lead, "yRel", 0.0)),
  )


class Ghost:
  def __init__(self, src, ttl: float):
    self.tid = src.tid
    self.d = src.dRel
    self.d0 = src.dRel
    self.v_lead = max(src.vLead, 0.0)
    self.a_lead = min(src.aLead, 0.0)
    self.y0 = abs(src.yRel)
    self.y_last = self.y0
    self.age = 0.0
    self.ttl = ttl
    self.letoff_clear = False
    self.gas_clear = False
    self.cam_clear_s = 0.0
    self.raw_seen = False
    self.counted = False

  def advance(self, dt: float, v_ego: float) -> None:
    self.age += dt
    v_next = max(0.0, self.v_lead + self.a_lead * dt)
    self.d += ((self.v_lead + v_next) / 2.0 - v_ego) * dt
    self.v_lead = v_next


class GhostLetoff:
  def __init__(self, dt: float):
    self.dt = dt
    self.prev = None
    self.ghost = None
    self.nogas_s = 0.0
    self.fired = 0
    self.cleared = 0
    self.hist: list[tuple[float | None, float]] = []
    self.lift: float | None = None
    self.end_reason = ""

  def reset(self) -> None:
    self.prev = None
    self.ghost = None
    self.nogas_s = 0.0
    self.hist = []
    self.lift = None

  @property
  def no_gas(self) -> bool:
    return self.nogas_s > 0.0

  def _cam_clear(self, g: Ghost, model_lead0) -> bool:
    if model_lead0 is None:
      return False
    prob, x = model_lead0[0], model_lead0[1]
    return prob < CAM_CLEAR_PROB or (x - CAM_RADAR_DX) > g.d + CAM_FAR_M

  def _cg_step(self, g: Ghost, cur, skip: bool):
    g.age += self.dt
    ended = skip or cur is None or cur.tid != g.tid or g.age >= CG_MAX_S or cur.vLead <= g.v_fire - CG_REFALL
    if ended:
      self.end_reason = "cg_end"
      self.ghost = None
      self.lift = None
      return None, None
    return FAST_JERK, 0.0

  def _cg_trigger(self, cur, prev_target: float, v_ego: float):
    n = int(round(CG_WIN_S / self.dt))
    vs = [h[0] for h in self.hist[-n:] if h[0] is not None]
    if not (cur is not None and prev_target < TRIGGER_PREV_TARGET and cur.aLead <= CG_ALEAD and vs and cur.vLead - min(vs) >= CG_REC):
      return None
    g = Ghost(cur, CG_MAX_S)
    g.cg = True
    g.v_fire = cur.vLead
    g.letoff_clear = True
    g.counted = True
    self.cleared += 1
    self.fired += 1
    b = int(round(CG_BACK_S / self.dt))
    t_back = self.hist[-b][1] if len(self.hist) >= b else prev_target
    self.lift = min(t_back, ghost_a_req(cur.dRel, v_ego, cur.vLead, 0.0)) if CG_LIFT else None
    return g

  def update(self, lead_one, prev_target: float, v_ego: float, raw_y: dict[int, float], model_lead0=None, skip: bool = False):
    """Returns (jerk, floor) for fast let-off up to `jerk` bounded by `floor`, else (None, None)."""
    prev, cur = self.prev, _snap(lead_one)
    self.prev = cur
    self.nogas_s = max(0.0, self.nogas_s - self.dt)
    g = self.ghost
    self.hist = (self.hist + [(cur.vLead if cur is not None else None, prev_target)])[-20:]
    if g is not None and getattr(g, "cg", False):
      return self._cg_step(g, cur, skip)

    if g is not None:
      g.advance(self.dt, v_ego)
      back = cur is not None and abs(cur.dRel - g.d) < MERGE_M and (g.tid < 0 or cur.tid == g.tid or cur.tid < 0)
      closing = cur is not None and cur.dRel < min(CLOSE_D_M, g.d0 + MERGE_M) and cur.vRel < CLOSE_VREL
      if back or closing or g.age >= g.ttl:
        self.end_reason = "back" if back else ("closing" if closing else "ttl")
        self.ghost = g = None
        self.nogas_s = 0.0 if (back or closing) else self.nogas_s

    if g is not None:
      if g.tid >= 0 and g.tid in raw_y:
        g.raw_seen = True
        y = abs(raw_y[g.tid])
        g.y_last = y
        if y >= max(g.y0 + CLEAR_DY, CLEAR_Y_LETOFF):
          g.letoff_clear = True
        if y >= CLEAR_Y_GAS:
          g.gas_clear = True
      elif g.raw_seen and g.y_last >= CLEAR_Y_LETOFF:
        g.gas_clear = True
      cam_ok = g.tid < 0 or g.y_last >= CAM_RADAR_Y
      g.cam_clear_s = g.cam_clear_s + self.dt if (cam_ok and self._cam_clear(g, model_lead0)) else 0.0
      if g.cam_clear_s >= CAM_CLEAR_S:
        g.letoff_clear = True
      if g.letoff_clear and not g.counted:
        g.counted = True
        self.cleared += 1
      if g.gas_clear:
        self.nogas_s = 0.0

    if skip:
      self.end_reason = "skip"
      self.ghost = g = None
      self.nogas_s = 0.0
    elif (
      g is None and prev is not None and prev.vRel < TRIGGER_VREL and prev_target < TRIGGER_PREV_TARGET and
      (cur is None or ((cur.tid != prev.tid or cur.tid < 0) and (cur.dRel > prev.dRel + TRIGGER_JUMP_M or cur.vRel >= TRIGGER_VREL)))
    ):
      self.ghost = g = Ghost(prev, GHOST_MAX_S)
      self.nogas_s = NOGAS_MAX_S
      self.fired += 1
      if g.tid >= 0 and g.tid in raw_y:
        g.raw_seen = True

    if g is None and not skip:
      g = self._cg_trigger(cur, prev_target, v_ego)
      if g is not None:
        self.ghost = g
        return FAST_JERK, 0.0

    if g is None or not g.letoff_clear:
      return None, None
    return FAST_JERK, 0.0


def apply_ghost_letoff(
  ghost: GhostLetoff,
  prev: float,
  target: float,
  dt: float,
  *,
  lead_one=None,
  v_ego: float = 0.0,
  raw_y: dict[int, float] | None = None,
  model_lead0=None,
  skip: bool = False,
  reset: bool = False,
) -> float:
  """Apply GhostLetoff gas hold, cause-gone tail lift, and bounded fast brake release."""
  if reset:
    ghost.reset()
    return float(target)
  jerk, floor = ghost.update(lead_one, float(prev), float(v_ego), raw_y or {}, model_lead0, skip=skip)
  out = float(target)
  if ghost.no_gas:
    out = min(out, 0.0)
  if jerk is not None and prev < 0.0:
    lift = getattr(ghost, "lift", None)
    if lift is not None:
      out = max(out, min(float(prev) + jerk * dt, float(lift)))
    elif out > prev and floor is not None:
      out = min(out, max(float(prev) + BRAKE_RELEASE_JERK * dt, min(float(prev) + jerk * dt, float(floor))))
  return float(out)
