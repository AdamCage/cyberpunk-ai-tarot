"""CPU regression tests for FLUX 3 generation and its queue evidence."""

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

import generate_cards_flux3 as flux


class GenerationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.pipeline = self.root / "pipeline"
        self.candidates = self.root / "candidates"
        self.enterContext(patch.multiple(flux, ROOT=self.root, CANDIDATES_DIR=self.candidates))
        self.state = self.pipeline / "state.json"
        self.identity = dict(stage="e2_pilot", card_id="style_lora", revision=1)
        self.directory = self.candidates / "e2_pilot" / "style_lora"
        self.image = self.directory / "r1.png"
        self.receipt = self.directory / "run.json"
        self.verdict = self.pipeline / "verdicts" / "style_lora" / "r1.json"
        self.lora = self.root / "style.safetensors"
        self.lora.write_bytes(b"test weights")
        # Request validation needs a readable reference, not the downloaded RWS deck.
        self.enterContext(patch.object(flux, "CLASSIC_DIR", self.root / "classic"))
        flux.CLASSIC_DIR.mkdir()
        self.classic = flux.CLASSIC_DIR / "RWS Tarot 1910 - 01 The Magician.png"
        Image.new("RGB", (4, 8)).save(self.classic)

    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_style_approval_binds_png_and_lora(self):
        self.directory.mkdir(parents=True)
        Image.new("RGB", (4, 8)).save(self.image)
        scores = dict.fromkeys(("style", "symbolism", "composition", "expression", "consistency"), 9)
        self.write_json(self.verdict, dict(
            **self.identity, decision="approve", scores=scores, weighted=90, hard_fails=[], deltas=[],
        ))
        self.write_json(self.receipt, dict(
            **self.identity, model=flux.ENGINE_MODEL, image=self.image.name, error=None,
            lora_scale=1.0, lora_sha256=flux.file_sha256(self.lora), image_sha256=flux.file_sha256(self.image),
        ))
        verdict = flux.require_style_approval()
        self.assertEqual(flux.require_approved_checkpoint(verdict, self.lora, 1.0), flux.file_sha256(self.lora))
        for path in (self.lora, self.image):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(b"substituted bytes")
                with self.assertRaises(flux.GenerationExit):
                    flux.require_approved_checkpoint(verdict, self.lora, 1.0)
                path.write_bytes(original)

    def test_engine_control_and_comfy_dry_run(self):
        with patch.object(flux, "request_deck_png", side_effect=AssertionError("network on dry run")), \
                patch.object(flux, "check_comfyui", side_effect=AssertionError("network on dry run")):
            brief_path, _ = self.prepare_style()
            code, payload, stderr = flux.capture_main(self.style_args(brief_path) + ["--dry-run"])
            self.assertEqual(code, 0, stderr)
            request = json.loads(payload)
            self.assertEqual(request["sample"]["ctrl_img"], str(self.classic.resolve()))
            self.assertEqual(request["model"]["loras"], [{"path": str(self.lora), "strength": 1.0}])
            self.assertNotIn("extra_kwargs", request["sample"])
            self.assertFalse(request["wait"])
            code, output, stderr = flux.capture_main(["--brief", str(flux.FIXTURE_PATH), "--dry-run"])
            self.assertEqual(code, 0, stderr)
            self.assertIn(flux.DISTILLED_UNET, output)
            self.assertNotIn("ctrl_img", output)
            self.assertFalse(self.candidates.exists())

    def prepare_style(self):
        state = dict(**self.identity, phase="generate", blocked=False, approved_cards=[])
        self.write_json(self.state, state)
        self.write_json(self.verdict, dict(
            **self.identity, decision="approve_spec", hard_fails=[], deltas=[],
        ))
        path = self.pipeline / "briefs" / "style_lora" / "r1.json"
        return self.write_json(path, dict(
            **self.identity, scene="A figure holding a wand", objects=[{
                "name": "wand", "count": 1, "placement": "raised",
            }], palette=["black"], references=[str(self.classic.resolve())],
            negatives=["gloss"], full_caption="LoraTrigger, one raised wand",
        )), state

    def style_args(self, brief_path):
        return [
            "--style-sample", "--brief", str(brief_path), "--card-id", "TarotCard_02_TheMagician",
            "--seed", "42", "--lora", str(self.lora),
        ]

    def test_ink_style_and_deck_use_same_schedule(self):
        brief_path, _ = self.prepare_style()
        code, output, error = flux.capture_main(
            self.style_args(brief_path) + ["--preset", "ink", "--dry-run"])
        self.assertEqual(code, 0, error)
        style = json.loads(output)
        plan = flux.build_deck_plan(card_id="cups_01", prompt="LoraTrigger, one raised wand",
                                    negative="gloss", preset="ink", iteration=None, seed=42,
                                    lora_path=self.lora, lora_scale=1.0, ref_path=self.classic)
        self.assertEqual(style, flux.deck_request(plan))
        self.assertEqual((plan["width"], plan["height"], plan["steps"]), (512, 1024, 20))
        self.assertFalse(self.candidates.exists())

    def test_engine_resume_uses_the_same_job_and_checks_replay(self):
        import requests

        brief_path, state = self.prepare_style()
        args = self.style_args(brief_path) + ["--timeout", "1"]
        request_id = "123456789abc"
        stream_path = f"{flux.ENGINE_URL}/stream/{request_id}"
        source = self.root / request_id / "output.png"
        source.parent.mkdir()
        Image.new("RGB", (512, 1024)).save(source)
        result = dict(path=str(source), relpath=f"{request_id}/output.png", ext="png",
                      bytes=source.stat().st_size, seed=42, width=512, height=1024, steps=50)
        posted = None
        server_status = "running"
        wrong_seed = False

        def fake_post(url, **options):
            nonlocal posted
            self.assertEqual(url, f"{flux.ENGINE_URL}/generate")
            self.assertTrue(options["stream"])
            self.assertFalse(options["json"]["wait"])
            posted = options["json"]
            return response(headers={"X-Request-Id": request_id})

        def response(body=None, headers=None, content=b""):
            result = requests.Response()
            result.status_code = 200
            result.headers.update(headers or {})
            result._content = json.dumps(body).encode() if body is not None else content
            result._content_consumed = True
            return result

        def frame(kind, **fields):
            data = json.dumps(dict(type=kind, request_id=request_id, **fields)).encode()
            return struct.pack("<I", len(data)) + data + struct.pack("<Q", 0)

        def fake_get(url, **options):
            if url == f"{flux.ENGINE_URL}/queue":
                return response(dict(queued=[], recent=[dict(
                    request_id=request_id, status=server_status, results=[result],
                )]))
            if url == stream_path:
                sample = {k: v for k, v in posted["sample"].items() if k not in ("ctrl_img", "output_ext")}
                if wrong_seed:
                    sample["seed"] += 1
                return response(headers={"X-Request-Id": request_id}, content=b"".join([
                    frame("start", model=posted["model"], sample=sample),
                    frame("result", **result), frame("end", status="done"),
                ]))
            self.assertEqual(url, f"{flux.ENGINE_URL}/health")
            return response(dict(active=dict(loras=[
                dict(path=str(self.lora), strength=1.0, modules=3, unmatched=0),
            ])))

        with patch.object(requests, "post", side_effect=fake_post) as post, \
                patch.object(requests, "get", side_effect=fake_get) as get, \
                patch.dict(os.environ, {"FLUX3_ENGINE_TOKEN": "fixture"}):
            legacy = args + ["--resume-engine-id", "e417baa764d6"]
            self.assertEqual(flux.capture_main(legacy)[0], 1)
            post.assert_not_called()
            get.assert_not_called()
            self.assertEqual(json.loads(self.state.read_text(encoding="utf-8")), state)
            with patch.object(flux.time, "monotonic", side_effect=[0, 0, 1, 1]):
                code, _, error = flux.capture_main(args)
            self.assertEqual(code, 1)
            self.assertIn("reattach", error)
            self.assertFalse(self.receipt.exists())
            wrong_seed = True
            server_status = "done"
            explicit = args + ["--resume-engine-id", request_id]
            self.assertEqual(flux.capture_main(explicit)[0], 1)
            self.assertFalse(self.image.exists())
            wrong_seed = False
            self.assertEqual(flux.capture_main(explicit)[0], 0)
            post.assert_called_once()
            self.assertEqual(self.image.read_bytes(), source.read_bytes())

    def test_timeout_without_post_headers_never_resubmits(self):
        import requests

        brief_path, _ = self.prepare_style()
        post = Mock(side_effect=requests.Timeout("response headers timed out"))
        with patch.object(requests, "post", post), \
                patch.object(requests, "get", side_effect=AssertionError("no known request ID")), \
                patch.dict(os.environ, {"FLUX3_ENGINE_TOKEN": "fixture"}):
            args = self.style_args(brief_path)
            self.assertEqual(flux.capture_main(args)[0], 1)
            code, _, error = flux.capture_main(args)
            self.assertEqual(code, 1)
            self.assertIn("Refusing to resubmit", error)
            post.assert_called_once()

    def test_existing_high_journal_resumes_its_batched_request(self):
        plan = dict(
            preset="high", prompt="LoraTrigger, caption", negative="gloss",
            width=768, height=1536, steps=50, seed=42, ref_path=self.classic,
            lora_path=self.lora, lora_scale=1.0,
        )
        request = flux.deck_request(plan)
        self.assertEqual(request["sample"]["extra_kwargs"], {"sequential_cfg": True})
        legacy = flux.deck_request({**plan, "preset": None})
        request_id = "123456abcdef"
        inputs = {"control_sha256": "fixture"}
        journal = self.write_json(self.root / "engine.json", {
            "engine": flux.ENGINE_URL, "request": legacy, "inputs": inputs,
            "request_id": request_id,
        })
        original = journal.read_bytes()
        requests = Mock()
        self.assertEqual(
            flux.engine_job_id(requests, {}, request, journal, inputs, request_id),
            (request_id, legacy),
        )
        wrong_seed = {**request, "sample": {**request["sample"], "seed": 43}}
        with self.assertRaises(flux.GenerationExit):
            flux.engine_job_id(requests, {}, wrong_seed, journal, inputs, request_id)
        requests.post.assert_not_called()
        self.assertEqual(journal.read_bytes(), original)

    def test_runtime_failure_and_retry(self):
        brief_path, state = self.prepare_style()
        args = self.style_args(brief_path)
        def disconnected(*args, **kwargs):
            raise OSError("CUDA out of memory")

        requests = SimpleNamespace(RequestException=OSError, post=disconnected)
        with patch.object(flux, "requests_module", return_value=requests), \
                patch.dict(os.environ, {"FLUX3_ENGINE_TOKEN": "fixture"}):
            self.assertEqual(flux.capture_main(args)[0], 1)
        failed = json.loads(self.receipt.read_text(encoding="utf-8"))
        self.assertEqual(failed["error"], "oom: FLUX 3 inference engine request failed: CUDA out of memory")
        self.assertFalse(self.image.exists())
        self.assertEqual(json.loads(self.state.read_text(encoding="utf-8")), dict(state, last_error=failed["error"]))

        source = self.root / "final.png"
        Image.new("RGB", (4, 8)).save(source)
        with patch.object(flux, "request_deck_png", return_value=source):
            self.assertEqual(flux.capture_main(args)[0], 0)
        success = json.loads(self.receipt.read_text(encoding="utf-8"))
        self.assertIsNone(success["error"])
        self.assertEqual(self.image.read_bytes(), source.read_bytes())
        self.assertEqual(json.loads(self.state.read_text(encoding="utf-8")), state)
        self.assertEqual(flux.capture_main(args)[0], 1)
        self.assertEqual(json.loads(self.receipt.read_text(encoding="utf-8")), success)

    def test_late_failure_leaves_current_queue_intact(self):
        brief_path, state = self.prepare_style()
        newer = dict(state, revision=2, phase="prompt")

        def late_failure(*args):
            self.write_json(self.state, newer)
            raise flux.GenerationExit(["CUDA out of memory"])

        with patch.object(flux, "request_deck_png", side_effect=late_failure):
            self.assertEqual(flux.capture_main(self.style_args(brief_path))[0], 1)
        self.assertEqual(json.loads(self.state.read_text(encoding="utf-8")), newer)
        self.assertFalse(self.receipt.exists())

    def test_dead_comfyui_records_failure(self):
        brief = flux.load_json(flux.FIXTURE_PATH)
        identity = {key: brief[key] for key in ("stage", "card_id", "revision")}
        state = dict(**identity, phase="generate", blocked=False)
        self.write_json(self.state, state)
        relative = Path(brief["card_id"]) / f"r{brief['revision']}.json"
        path = self.write_json(self.pipeline / "briefs" / relative, brief)
        self.write_json(self.pipeline / "verdicts" / relative, dict(
            **identity, decision="approve_spec", hard_fails=[], deltas=[],
        ))
        with patch.object(flux, "check_comfyui", return_value=False):
            self.assertEqual(flux.capture_main(["--brief", str(path)])[0], 1)
        directory = self.candidates / brief["stage"] / brief["card_id"]
        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(record["error"].startswith("comfyui_dead:"))
        self.assertEqual(json.loads(self.state.read_text(encoding="utf-8")), dict(state, last_error=record["error"]))
        self.assertFalse((directory / record["image"]).exists())
