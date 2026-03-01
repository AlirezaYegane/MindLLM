import os
import json
import zipfile
import tempfile
import unittest
from typing import Dict, Any

from runs_store import (
    RunSummary,
    list_runs,
    load_run,
    list_artifacts,
    create_bundle,
    save_notes,
    load_notes
)


class TestRunsStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.exports_dir = self.temp_dir.name
        
        self.run1_id = "test_run_1"
        self.run1_data = {
            "run_id": self.run1_id,
            "session_config": {"task": "QA", "subject": "S1"},
            "timestamps": {"created": 1000.0}
        }
        self.run2_id = "test_run_2"
        self.run2_data = {
            "run_id": self.run2_id,
            "session_config": {"task": "Caption", "subject": "S2", "sample_id": "123"},
            "timestamps": {"created": 2000.0}
        }
        
        self._write_json(f"{self.run1_id}.json", self.run1_data)
        self._write_json(f"{self.run2_id}.json", self.run2_data)
        
        # Add artifacts for run1
        self._write_json(f"{self.run1_id}_explain_0.json", {"foo": "bar"})
        self._write_file(f"{self.run1_id}_regions_0.png", b"fake_png_data")
        
    def tearDown(self):
        self.temp_dir.cleanup()
        
    def _write_json(self, filename: str, data: Dict[str, Any]):
        with open(os.path.join(self.exports_dir, filename), "w") as f:
            json.dump(data, f)
            
    def _write_file(self, filename: str, data: bytes):
        with open(os.path.join(self.exports_dir, filename), "wb") as f:
            f.write(data)

    def test_list_runs(self):
        runs = list_runs(self.exports_dir)
        self.assertEqual(len(runs), 2)
        
        # Should be sorted newest first (run 2 created at 2000.0)
        self.assertEqual(runs[0].run_id, self.run2_id)
        self.assertEqual(runs[0].mode, "Replay") # has sample_id
        
        self.assertEqual(runs[1].run_id, self.run1_id)
        self.assertEqual(runs[1].mode, "Live") # no sample_id
        self.assertEqual(runs[1].task, "QA")

    def test_list_runs_malformed(self):
        # Create a malformed JSON file
        bad_json = os.path.join(self.exports_dir, "bad_run.json")
        with open(bad_json, "w") as f:
            f.write("not valid json")
            
        runs = list_runs(self.exports_dir)
        # Should still parse the other two + the bad one as an Error run
        self.assertEqual(len(runs), 3)
        
        bad_run = next((r for r in runs if r.run_id == "bad_run"), None)
        self.assertIsNotNone(bad_run)
        self.assertEqual(bad_run.task, "Error")

    def test_load_run(self):
        data = load_run(self.run1_id, self.exports_dir)
        self.assertIsNotNone(data)
        self.assertEqual(data["run_id"], self.run1_id)
        
        missing = load_run("nonexistent", self.exports_dir)
        self.assertIsNone(missing)

    def test_list_artifacts(self):
        artifacts = list_artifacts(self.run1_id, self.exports_dir)
        # run1.json, run1_explain_0.json, run1_regions_0.png
        self.assertEqual(len(artifacts), 3)
        basenames = [os.path.basename(a) for a in artifacts]
        self.assertIn("test_run_1.json", basenames)
        self.assertIn("test_run_1_explain_0.json", basenames)
        self.assertIn("test_run_1_regions_0.png", basenames)

    def test_create_bundle(self):
        zip_path = create_bundle(self.run1_id, self.exports_dir)
        self.assertIsNotNone(zip_path)
        self.assertTrue(os.path.exists(zip_path))
        
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = zf.namelist()
            self.assertEqual(len(files), 3)
            self.assertIn("test_run_1.json", files)

    def test_notes(self):
        # Should start empty
        self.assertEqual(load_notes(self.run1_id, self.exports_dir), "")
        
        # Save notes
        success = save_notes(self.run1_id, "These are my seminar notes!", self.exports_dir)
        self.assertTrue(success)
        
        # Load notes
        self.assertEqual(load_notes(self.run1_id, self.exports_dir), "These are my seminar notes!")
        
        # Artifacts should now include notes json
        artifacts = list_artifacts(self.run1_id, self.exports_dir)
        basenames = [os.path.basename(a) for a in artifacts]
        self.assertIn("test_run_1_notes.json", basenames)

if __name__ == "__main__":
    unittest.main()
