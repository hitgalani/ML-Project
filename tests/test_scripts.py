import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ScriptSmokeTests(unittest.TestCase):
    def run_script(self, relative_path):
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        return subprocess.run(
            [sys.executable, str(ROOT / relative_path)],
            cwd=ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_pass_fail_example_runs_from_repository_root(self):
        result = self.run_script(Path("00-College") / "main.py")
        self.assertIn("Held-out test accuracy:", result.stdout)
        self.assertIn("Decision tree prediction", result.stdout)
        self.assertIn("Simple 5.5-hour threshold baseline", result.stdout)

    def test_student_tree_example_runs_and_saves_figure(self):
        result = self.run_script(Path("00-College") / "main2.py")
        self.assertIn("Predicted Result: Pass", result.stdout)
        self.assertTrue(
            (ROOT / "00-College" / "reports" / "student_decision_tree.png").is_file()
        )


if __name__ == "__main__":
    unittest.main()
