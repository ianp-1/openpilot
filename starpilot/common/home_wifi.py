"""Rejoin a saved Wi-Fi network that NetworkManager stopped autoconnecting to while parked."""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable

from openpilot.system.ui.lib.networkmanager import (
  NM,
  NM_ACCESS_POINT_IFACE,
  NM_CONNECTION_IFACE,
  NM_DEVICE_IFACE,
  NM_DEVICE_TYPE_WIFI,
  NM_IFACE,
  NM_PATH,
  NM_SETTINGS_IFACE,
  NM_SETTINGS_PATH,
  NM_WIRELESS_IFACE,
  NMDeviceState,
)


CHECK_S = 30.0
GRACE_S = 45.0
SCAN_WAIT_S = 10.0
SCAN_FRESH_S = 60.0
SCAN_GAP_S = 60.0
SCAN_GAP_MAX_S = 300.0
RETRY_S = 60.0
RETRY_MAX_S = 600.0
DEVICE_STATE_DISCONNECTED = int(NMDeviceState.DISCONNECTED)
DEVICE_STATE_ACTIVATED = int(NMDeviceState.ACTIVATED)


class NetworkError(RuntimeError):
  pass


def close_router(router) -> None:
  """Close a D-Bus router with its connection and stop pipes without leaking FDs."""
  conn = getattr(router, "conn", None)
  try:
    router.close()
  finally:
    try:
      if conn is not None:
        conn.close()
    finally:
      for name in ("_stop_r", "_stop_w") if conn is not None else ():
        fd = getattr(conn, name, -1)
        setattr(conn, name, -1)
        try:
          if fd >= 0 and stat.S_ISFIFO(os.fstat(fd).st_mode):
            os.close(fd)
        except OSError:
          pass


class JeepneyNmLease:
  """Minimal single-connection NetworkManager D-Bus lease using jeepney."""

  def __init__(self, _log: Callable[..., None], _interface: str = "wlan0"):
    try:
      from jeepney import DBusAddress, new_method_call
      from jeepney.io.threading import open_dbus_connection
      from jeepney.wrappers import Properties
    except ImportError as exc:
      raise NetworkError(f"jeepney unavailable: {exc}") from exc

    self._DBusAddress = DBusAddress
    self._new_method_call = new_method_call
    self._Properties = Properties
    try:
      self.router = open_dbus_connection(bus="SYSTEM")
    except Exception as exc:
      raise NetworkError(f"dbus connect failed: {exc}") from exc

  def _call(self, path: str, interface: str, member: str, signature: str | None = None, body: tuple = (), timeout: float = 10.0):
    addr = self._DBusAddress(path, bus_name=NM, interface=interface)
    msg = self._new_method_call(addr, member, signature, body) if signature else self._new_method_call(addr, member)
    try:
      reply = self.router.send_and_get_reply(msg, timeout=timeout)
      return reply.body
    except Exception as exc:
      raise NetworkError(f"{interface}.{member} failed: {exc}") from exc

  def _get(self, path: str, interface: str, prop: str):
    addr = self._DBusAddress(path, bus_name=NM, interface=interface)
    try:
      reply = self.router.send_and_get_reply(self._Properties(addr).get(prop), timeout=10.0)
      return reply.body[0][1]
    except Exception as exc:
      raise NetworkError(f"{interface}.{prop} failed: {exc}") from exc

  def _wifi_devices(self) -> list[tuple[str, str]]:
    devices = []
    for path in self._call(NM_PATH, NM_IFACE, "GetDevices")[0]:
      try:
        if int(self._get(path, NM_DEVICE_IFACE, "DeviceType")) == NM_DEVICE_TYPE_WIFI:
          devices.append((str(path), str(self._get(path, NM_DEVICE_IFACE, "Interface"))))
      except NetworkError:
        continue
    return devices


def _boottime() -> float:
  return time.clock_gettime(time.CLOCK_BOOTTIME) if hasattr(time, "CLOCK_BOOTTIME") else time.monotonic()


def _value(settings: dict, section: str, key: str, default=None):
  entry = settings.get(section, {}).get(key)
  return entry[1] if entry is not None else default


def candidate(settings: dict, interface: str) -> tuple[int, bytes] | None:
  """Return (last_used, ssid) for a saved infrastructure Wi-Fi connection that autoconnects."""
  if _value(settings, "connection", "type") != "802-11-wireless":
    return None
  if not _value(settings, "connection", "autoconnect", True):
    return None
  if _value(settings, "connection", "interface-name", interface) not in ("", interface):
    return None
  if _value(settings, "802-11-wireless", "mode", "infrastructure") != "infrastructure":
    return None
  ssid = bytes(_value(settings, "802-11-wireless", "ssid", b""))
  return (int(_value(settings, "connection", "timestamp", 0)), ssid) if ssid else None


def choose(saved: list[tuple[int, bytes, str]], visible: set[bytes]) -> str:
  """Pick the most recently used saved network currently in range, or ''."""
  in_range = [entry for entry in saved if entry[1] in visible]
  return max(in_range, key=lambda entry: entry[0])[2] if in_range else ""


class HomeWifiKeeper:
  def __init__(
    self,
    log: Callable[..., None],
    interface: str = "wlan0",
    lease: Callable[..., object] = JeepneyNmLease,
    boottime: Callable[[], float] = _boottime,
  ):
    self.log = log
    self.interface = interface
    self._lease = lease
    self._boottime = boottime
    self._held = None
    self._check_at = 0.0
    self._idle_since: float | None = None
    self._attempt_at = 0.0
    self._retry = RETRY_S
    self._scan_at = 0.0
    self._scan_gap = SCAN_GAP_S
    self._judged_scan = -1
    self._last_error = ""

  def step(self, now: float) -> None:
    if now < self._check_at:
      return
    self._check_at = now + CHECK_S
    try:
      if self._held is None:
        self._held = self._lease(self.log, self.interface)
      self._step(self._held, now)
      self._last_error = ""
    except (NetworkError, OSError) as error:
      self.close()
      if str(error) != self._last_error:
        self._last_error = str(error)
        self.log("home_wifi_check_failed", error=str(error))

  def close(self) -> None:
    held, self._held = self._held, None
    if held is not None and getattr(held, "router", None) is not None:
      try:
        close_router(held.router)
      except OSError:
        pass

  def _step(self, lease, now: float) -> None:
    device = next((path for path, name in lease._wifi_devices() if name == self.interface), "")
    if not device:
      return
    state = int(lease._get(device, NM_DEVICE_IFACE, "State"))
    if state != DEVICE_STATE_DISCONNECTED or not lease._get(device, NM_DEVICE_IFACE, "Autoconnect"):
      self._idle_since = None
      if state == DEVICE_STATE_ACTIVATED:
        self._retry, self._attempt_at, self._scan_gap, self._scan_at = RETRY_S, 0.0, SCAN_GAP_S, 0.0
      return
    if self._idle_since is None:
      self._idle_since = now
    if now - self._idle_since < GRACE_S or now < self._attempt_at:
      return
    last_scan = int(lease._get(device, NM_WIRELESS_IFACE, "LastScan"))
    if last_scan < 0 or self._boottime() - last_scan / 1000.0 > SCAN_FRESH_S:
      if now >= self._scan_at:
        lease._call(device, NM_WIRELESS_IFACE, "RequestScan", "a{sv}", ({},))
        self._scan_at = now + self._scan_gap
        self._check_at = now + SCAN_WAIT_S
      return
    if last_scan == self._judged_scan:
      return
    self._judged_scan = last_scan
    profile = choose(self._saved(lease), self._visible(lease, device))
    if not profile:
      self._scan_gap = min(self._scan_gap * 2, SCAN_GAP_MAX_S)
      self._scan_at = now + self._scan_gap
      return
    lease._call(NM_PATH, NM_IFACE, "ActivateConnection", "ooo", (profile, device, "/"))
    self.log("home_wifi_rejoin", interface=self.interface, idle_s=round(now - self._idle_since, 1), retry_s=self._retry)
    self._attempt_at = now + self._retry
    self._retry = min(self._retry * 2, RETRY_MAX_S)

  def _saved(self, lease) -> list[tuple[int, bytes, str]]:
    saved = []
    for path in lease._call(NM_SETTINGS_PATH, NM_SETTINGS_IFACE, "ListConnections")[0]:
      try:
        found = candidate(lease._call(path, NM_CONNECTION_IFACE, "GetSettings")[0], self.interface)
      except NetworkError:
        continue
      if found is not None:
        saved.append((found[0], found[1], path))
    return saved

  def _visible(self, lease, device: str) -> set[bytes]:
    visible = set()
    for path in lease._call(device, NM_WIRELESS_IFACE, "GetAllAccessPoints")[0]:
      try:
        seen = int(lease._get(path, NM_ACCESS_POINT_IFACE, "LastSeen"))
        if seen >= 0 and self._boottime() - seen <= SCAN_FRESH_S + SCAN_WAIT_S:
          visible.add(bytes(lease._get(path, NM_ACCESS_POINT_IFACE, "Ssid")))
      except NetworkError:
        continue
    return visible


def tend(keeper: HomeWifiKeeper, now: float, parked: Callable[[], bool], hotspot_up: Callable[[], bool]) -> None:
  """Step the keeper only while parked and the hotspot is down."""
  if parked() and not hotspot_up():
    keeper.step(now)
  else:
    keeper.close()
