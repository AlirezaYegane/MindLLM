import os
import sys
import time
import json
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ui_state import _make_initial_state
import ui_settings


class TestSettingsAdmin(unittest.TestCase):
    def setUp(self):
        self.app_state = _make_initial_state()

    def test_apply_backend_mode(self):
        new_state = ui_settings.apply_backend_mode(self.app_state, "API")
        self.assertEqual(new_state["settings"]["backend_mode"], "API")
        self.assertIn("Backend mode changed to: API", new_state["log_lines"][-1])

    def test_apply_api_settings(self):
        url = "http://localhost:5000"
        timeout = 2.5
        new_state = ui_settings.apply_api_settings(self.app_state, url, timeout)
        self.assertEqual(new_state["settings"]["api_base_url"], "http://localhost:5000")
        self.assertEqual(new_state["settings"]["api_timeout_s"], 2.5)

    def test_apply_checkpoint(self):
        new_state = ui_settings.apply_checkpoint(self.app_state, "dropdown.ckpt", "override_ft.ckpt", "custom")
        self.assertEqual(new_state["settings"]["checkpoint_path"], "override_ft.ckpt")
        self.assertEqual(new_state["settings"]["checkpoint_tag"], "custom")
        self.assertTrue(new_state["config"]["is_finetuned"])

        # Test fallback to dropdown
        new_state2 = ui_settings.apply_checkpoint(self.app_state, "dropdown.ckpt", "  ", "base")
        self.assertEqual(new_state2["settings"]["checkpoint_path"], "dropdown.ckpt")
        self.assertFalse(new_state2["config"]["is_finetuned"])

    def test_apply_safety_settings(self):
        new_state = ui_settings.apply_safety_settings(self.app_state, False, 1.5, 300)
        self.assertFalse(new_state["settings"]["safe_mode"])
        self.assertEqual(new_state["settings"]["decode_interval_s"], 1.5)
        self.assertEqual(new_state["settings"]["max_decodes_per_min"], 300)
        self.assertFalse(new_state["config"]["safe_mode"])

    def test_apply_logging(self):
        new_state = ui_settings.apply_logging(self.app_state, "DEBUG", True)
        self.assertEqual(new_state["settings"]["log_level"], "DEBUG")
        self.assertTrue(new_state["settings"]["verbose_ui_log"])

    def test_health_checks(self):
        stats = ui_settings.get_health_diagnostics(self.app_state)
        self.assertIn("cpu_percent", stats)
        self.assertIn("ram_gb", stats)
        self.assertIn("disk_free_gb", stats)
        self.assertIn("exports_writable", stats)
        self.assertEqual(stats["api_status"], "N/A (Not in API mode)")

    def test_export_env_snapshot(self):
        self.app_state["settings"]["backend_mode"] = "API"
        path = ui_settings.export_env_snapshot(self.app_state)
        
        self.assertTrue(os.path.exists(path))
        with open(path, "r") as f:
            data = json.load(f)
            self.assertIn("settings", data)
            self.assertEqual(data["settings"]["backend_mode"], "API")
            self.assertIn("env", data)
            self.assertIn("python_version", data["env"])
            
if __name__ == "__main__":
    unittest.main()
