from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from openpilot.starpilot.common.per_car_calibration import (
  CRV_DEFAULT_CAMERA_OFFSET_M,
  CRV_DEFAULT_MOUNT_ROLL_OFFSET_DEG,
  ID4_DEFAULT_CAMERA_OFFSET_M,
  ID4_DEFAULT_MOUNT_ROLL_OFFSET_DEG,
  get_mount_roll_offset_deg,
  sync_per_car_calibration,
)


class _StrictParams:
  """Simulates StarPilot 7.1.2 Params where CameraOffset is not registered in params_keys.h."""

  def __init__(self, root: Path):
    self._root = root
    self._store: dict[str, bytes] = {}

  def get_param_path(self) -> str:
    return str(self._root / "d")

  def get(self, key: str):
    if key == "CameraOffset":
      raise KeyError("UnknownKeyName: CameraOffset")
    return self._store.get(key)

  def put(self, key: str, value: bytes):
    if key == "CameraOffset":
      raise KeyError("UnknownKeyName: CameraOffset")
    self._store[key] = bytes(value)

  def put_float(self, key: str, value: float):
    if key == "CameraOffset":
      raise KeyError("UnknownKeyName: CameraOffset")
    self._store[key] = str(value).encode("utf-8")

  def remove(self, key: str):
    self._store.pop(key, None)


class TestPerCarCalibration(unittest.TestCase):
  def test_swap_banks_and_restores_without_camera_offset_param(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      bank = root / "per_car_calibration.json"
      params = _StrictParams(root)
      crv = SimpleNamespace(carFingerprint="HONDA_CRV_5G", brand="honda")
      id4 = SimpleNamespace(carFingerprint="VOLKSWAGEN_ID4_MK1", brand="volkswagen")

      # Initial CR-V drive populates calibration blobs
      params.put("CalibrationParams", b"SPCACHE\x01crv-cal")
      params.put("LiveParametersV2", b"SPCACHE\x01crv-lp")
      eff = sync_per_car_calibration(params, crv, crv, bank_path=bank)
      self.assertIs(eff, crv)
      self.assertAlmostEqual(get_mount_roll_offset_deg(params, "HONDA_CRV_5G", bank_path=bank), CRV_DEFAULT_MOUNT_ROLL_OFFSET_DEG)

      # First swap to ID.4: CR-V banked, ID.4 starts clean (no banked blobs yet)
      eff = sync_per_car_calibration(params, crv, id4, bank_path=bank)
      self.assertIs(eff, crv)
      self.assertIsNone(params.get("CalibrationParams"))
      self.assertAlmostEqual(get_mount_roll_offset_deg(params, "VOLKSWAGEN_ID4_MK1", bank_path=bank), ID4_DEFAULT_MOUNT_ROLL_OFFSET_DEG)

      # ID.4 calibrates
      params.put("CalibrationParams", b"SPCACHE\x01id4-cal")
      params.put("LiveDelay", b"SPCACHE\x01id4-delay")

      # Swap back to CR-V: ID.4 banked, CR-V restored, effective_prev is CR-V so calibrationd does not wipe
      eff = sync_per_car_calibration(params, id4, crv, bank_path=bank)
      self.assertIs(eff, crv)
      self.assertEqual(params.get("CalibrationParams"), b"SPCACHE\x01crv-cal")
      self.assertEqual(params.get("LiveParametersV2"), b"SPCACHE\x01crv-lp")
      self.assertIsNone(params.get("LiveDelay"))

      # Swap back to ID.4: ID.4 restored
      eff = sync_per_car_calibration(params, crv, id4, bank_path=bank)
      self.assertIs(eff, id4)
      self.assertEqual(params.get("CalibrationParams"), b"SPCACHE\x01id4-cal")
      self.assertEqual(params.get("LiveDelay"), b"SPCACHE\x01id4-delay")
      self.assertIsNone(params.get("LiveParametersV2"))

      # Verify JSON bank stores camera offsets cleanly
      import json
      data = json.loads(bank.read_text(encoding="utf-8"))
      self.assertAlmostEqual(data["cars"]["HONDA_CRV_5G"]["camera_offset"], CRV_DEFAULT_CAMERA_OFFSET_M)
      self.assertAlmostEqual(data["cars"]["VOLKSWAGEN_ID4_MK1"]["camera_offset"], ID4_DEFAULT_CAMERA_OFFSET_M)


if __name__ == "__main__":
  unittest.main()
