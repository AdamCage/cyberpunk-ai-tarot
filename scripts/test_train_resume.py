"""Resume points name one step and refuse an optimizer that does not belong to it."""

import json
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import train_flux3_edit as train


def write_checkpoint(path: Path, step: int, payload: bytes = b"\x01" * 8) -> None:
    header = {
        "__metadata__": {"training_info": json.dumps({"step": step})},
        "w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
    }
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + payload)


def write_optimizer(path: Path, payload: bytes) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.pkl", payload)


class ResumeTests(unittest.TestCase):
    def test_experiment_schedule_comes_from_the_stop_plan(self):
        text = train.CONFIG.read_text(encoding="utf-8")
        self.assertNotIn("\n        steps:", text)
        self.assertNotIn("save_every:", text)
        self.assertNotIn("sample_every:", text)
        review = train.load_config("review")
        process = review["config"]["process"][0]
        self.assertEqual(process["train"]["steps"], 100)
        self.assertEqual(process["save"]["save_every"], 100)
        continued = train.load_config("continue-10000")
        self.assertEqual(continued["config"]["process"][0]["train"]["steps"], 10000)
        self.assertNotEqual(continued["config"]["name"], train.load_experiment()["config"]["name"])
        self.assertFalse(hasattr(train, "verify_latest_saved_resume"))

    def test_named_step_ignores_a_newer_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            older = run / "job_000004000.safetensors"
            newer = run / "job_000007000.safetensors"
            write_checkpoint(older, 4000, b"old-step")
            write_checkpoint(newer, 7000, b"new-step")
            now = time.time()
            os.utime(older, (now - 100, now - 100))
            os.utime(newer, (now, now))
            self.assertEqual(train.named_checkpoint(run, "job", 4000), older)

    def test_incompatible_optimizer_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            point = Path(temp) / "step_4000"
            weights = Path(temp) / "weights.safetensors"
            optimizer = Path(temp) / "optimizer.pt"
            config = Path(temp) / "config.yaml"
            data = Path(temp) / "input" / "target"
            data.mkdir(parents=True)
            (data / "card.txt").write_text("caption", encoding="utf-8")
            write_checkpoint(weights, 4000, b"weights!")
            write_optimizer(optimizer, b"optimizer-a")
            config.write_text("job: extension\n", encoding="utf-8")
            train.seal_resume_point(
                point, step=4000, weights=weights, optimizer=optimizer, config=config,
                data_dir=data.parent, source_weights="weights.safetensors",
            )
            write_optimizer(point / "optimizer.pt", b"optimizer-b")
            with self.assertRaises(ValueError) as caught:
                train.verify_resume_point(point, 4000)
            self.assertIn("incompatible optimizer", str(caught.exception))

    def test_continue_10000_does_not_resume_the_shared_run(self):
        with self.assertRaises(ValueError) as caught:
            train.prepare_continue_10000(verify_model_weights=False)
        self.assertIn("optimizer", str(caught.exception))

    def test_step_4000_optimizer_is_not_sealed_from_the_shared_run(self):
        with self.assertRaises(ValueError) as caught:
            train.seal_numbered_step(4000)
        self.assertIn("incompatible optimizer", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
