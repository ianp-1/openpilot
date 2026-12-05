import os
import pytest

from openpilot.starpilot.common import home_wifi
from openpilot.starpilot.common.home_wifi import HomeWifiKeeper, NetworkError, candidate, choose, tend


DEVICE = "/dev/wlan0"


def _profile(ssid, timestamp=0, **connection):
  settings = {
    "connection": {"type": ("s", "802-11-wireless"), "id": ("s", f"openpilot connection {ssid}"), "timestamp": ("t", timestamp)},
    "802-11-wireless": {"ssid": ("ay", ssid.encode()), "mode": ("s", "infrastructure")},
  }
  for key, value in connection.items():
    settings["connection"][key.replace("_", "-")] = value
  return settings


class _FakeLease:
  def __init__(self, world):
    self.world, self.router = world, None

  def _wifi_devices(self):
    if self.world.failing:
      raise NetworkError("NetworkManager did not answer")
    return [(DEVICE, "wlan0")]

  def _get(self, path, _interface, name):
    world = self.world
    if path == DEVICE:
      return {"State": world.state, "Autoconnect": world.autoconnect, "LastScan": -1 if world.scanned_at is None else int(world.scanned_at * 1000)}[name]
    ssid, seen = world.access_points[path]
    return {"Ssid": ssid.encode(), "LastSeen": int(seen)}[name]

  def _call(self, path, _interface, member, _signature=None, body=(), _timeout=10.0):
    world = self.world
    world.calls.append(member)
    if member == "RequestScan":
      world.scanned_at = world.clock + 3
      world.access_points = {f"/ap/{i}": (ssid, world.scanned_at) for i, ssid in enumerate(world.in_range)}
      return ()
    if member == "ListConnections":
      return (list(world.profiles),)
    if member == "GetSettings":
      return (world.profiles[path],)
    if member == "GetAllAccessPoints":
      return (list(world.access_points),)
    if member == "ActivateConnection":
      world.activated.append(body[0])
      return ("/active/1",)
    raise AssertionError(member)


class _World:
  def __init__(self, in_range=("HomeNet",)):
    self.clock = 1000.0
    self.state = home_wifi.DEVICE_STATE_DISCONNECTED
    self.autoconnect = True
    self.scanned_at = None
    self.failing = False
    self.in_range = list(in_range)
    self.access_points = {}
    self.profiles = {"/settings/1": _profile("HomeNet", 50), "/settings/2": _profile("OfficeNet", 40)}
    self.calls, self.activated, self.events = [], [], []
    self.keeper = HomeWifiKeeper(
      lambda event, **_f: self.events.append(event),
      lease=lambda _log, _iface: _FakeLease(self),
      boottime=lambda: self.clock,
    )

  def run(self, seconds):
    for _ in range(int(seconds)):
      self.clock += 1
      self.keeper.step(self.clock)


def test_candidate_filters_non_autoconnect_and_ap():
  assert candidate(_profile("Home", 7), "wlan0") == (7, b"Home")
  assert candidate(_profile("Home", autoconnect=("b", False)), "wlan0") is None
  assert candidate(_profile("Home", interface_name=("s", "eth0")), "wlan0") is None
  hotspot = _profile("ap0")
  hotspot["802-11-wireless"]["mode"] = ("s", "ap")
  assert candidate(hotspot, "wlan0") is None


def test_choose_prefers_most_recent_visible():
  saved = [(40, b"A", "/a"), (50, b"B", "/b"), (60, b"C", "/c")]
  assert choose(saved, {b"A", b"B"}) == "/b"
  assert choose(saved, {b"Other"}) == ""


def test_rejoins_and_backs_off():
  world = _World()
  world.run(home_wifi.GRACE_S - 1)
  assert world.calls == []
  world.run(60)
  assert world.activated == ["/settings/1"] and world.events == ["home_wifi_rejoin"]

  world2 = _World()
  world2.run(3600)
  assert 6 <= len(world2.activated) <= 10


def test_dbus_failure_recovers_without_spam():
  world = _World()
  world.keeper._lease = lambda _log, _iface: (_ for _ in ()).throw(FileNotFoundError("no bus"))
  world.run(300)
  assert world.events == ["home_wifi_check_failed"]
  world.keeper._lease = lambda _log, _iface: _FakeLease(world)
  world.run(120)
  assert world.activated == ["/settings/1"]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs Linux /proc")
def test_closing_router_leaks_no_fd():
  import socket
  from jeepney.io.threading import DBusConnection, DBusRouter

  def cycle():
    ours, theirs = socket.socketpair()
    router = DBusRouter(DBusConnection(ours))
    home_wifi.close_router(router)
    theirs.close()

  cycle()
  before = len(os.listdir("/proc/self/fd"))
  for _ in range(30):
    cycle()
  assert len(os.listdir("/proc/self/fd")) == before


def test_tend_runs_only_parked_and_hotspot_down():
  steps, closed = [], []
  keeper = type("Keeper", (), {"step": lambda _s, now: steps.append(now), "close": lambda _s: closed.append(True)})()
  tend(keeper, 1.0, parked=lambda: False, hotspot_up=lambda: False)
  tend(keeper, 2.0, parked=lambda: True, hotspot_up=lambda: True)
  tend(keeper, 3.0, parked=lambda: True, hotspot_up=lambda: False)
  assert steps == [3.0] and len(closed) == 2
