"""The training loop: train/eval modes of frozen modules and the loader position stored in
checkpoints.
"""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torchdata.stateful_dataloader import StatefulDataLoader

import train
from irodori_tts.config import TrainConfig
from irodori_tts.lora import apply_lora
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.data import CudaPrefetchLoader, collect_dataloader_state
from irodori_tts.training.freezing import apply_train_mode_freeze
from irodori_tts.training.step import StepContext
from irodori_tts.training.validation import run_validation
from tests.support import batch, save_tiny_backbone, save_word_tokenizer, tiny_config, tiny_model


class TrainModeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_frozen_modules_stay_in_eval_mode_through_training_and_validation(self):
        def modes(model):
            return {name: module.training for name, module in model.named_children()}

        dit = {"cond_module", "delta_cond_module", "in_proj", "blocks", "out_norm", "out_proj"}
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        for train_mode, model, trained in (
            ("duration_only", tiny_model(use_duration_predictor=True), {"duration_predictor"}),
            (
                "meanflow_distill",
                TextToLatentRFDiT(tiny_config(flow_parameterization="meanflow")),
                dit,
            ),
        ):
            with self.subTest(train_mode=train_mode):
                cfg = TrainConfig(
                    train_mode=train_mode, teacher_steps=1, meanflow_cfg_tag_scale=3.0
                )
                apply_train_mode_freeze(model, cfg)
                model.train()
                expected = {name: name in trained for name in modes(model)}
                self.assertEqual(modes(model), expected)
                self.assertTrue(any(expected.values()) and not all(expected.values()))
                run_validation(
                    model,
                    [batch()],
                    StepContext(
                        train_cfg=cfg,
                        device=torch.device("cpu"),
                        use_bf16=False,
                        use_duration_predictor=train_mode == "duration_only",
                        teacher=teacher if train_mode == "meanflow_distill" else None,
                    ),
                    distributed=False,
                )
                # Validation returns the model to training mode, frozen modules excluded.
                self.assertTrue(model.training)
                self.assertEqual(modes(model), expected)
        # Plain RF training, and Speaker Inversion on top of it, keep every module in
        # training mode.
        model = tiny_model()
        self.assertIsNone(apply_train_mode_freeze(model, TrainConfig()))
        self.assertTrue(all(modes(model.train()).values()))
        # The mode reaches the model through a PEFT wrapper.
        wrapped = apply_lora(tiny_model(), TrainConfig(lora_enabled=True, lora_r=2))
        wrapped.set_train_mode("duration_only")
        self.assertEqual(wrapped.base_model.model._train_mode, "duration_only")
        self.assertNotIn("_train_mode", vars(wrapped))


class TrainRunTests(unittest.TestCase):
    """Short train.py runs of a tiny model on the CPU, in this process."""

    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        save_word_tokenizer(self.root / "tokenizer")
        save_tiny_backbone(self.root / "tokenizer", vocab_size=4)
        rows = []
        for index, frames in enumerate((30, 50, 90, 120, 60, 80)):
            torch.save(torch.randn(frames, 4), self.root / f"{index}.pt")
            rows.append({"text": "hello world", "latent_path": f"{index}.pt", "num_frames": frames})
        manifest = self.root / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        model = tiny_config(
            text_tokenizer_repo=str(self.root / "tokenizer"),
            text_vocab_size=4,
            text_add_bos=False,
            text_special_tokens=[],
        )
        self.config = self.root / "config.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "model": asdict(model),
                    "train": {
                        "manifest_path": str(manifest),
                        "batch_size": 2,
                        "num_workers": 0,
                        "max_steps": 5,
                        "save_every": 0,
                        "log_every": 100,
                        "precision": "fp32",
                        "progress": False,
                        "optimizer": "adamw",
                    },
                    "sampling": {"max_clip_frames": 120, "max_prefix_frames": 30},
                }
            ),
            encoding="utf-8",
        )

    def run_training(self, name, *options, **kwargs):
        argv = ["train.py", "--config", str(self.config), "--device", "cpu"]
        argv += ["--output-dir", str(self.root / name), *options]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            train.main(**kwargs)
        return self.root / name

    def load(self, path):
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_stop_file_ends_the_run_with_a_checkpoint_that_resumes(self):
        stop = self.root / "stop"
        stop.touch()
        output = self.run_training("stopped", "--stop-file", str(stop))
        self.assertEqual(
            sorted(path.name for path in output.glob("checkpoint_*")), ["checkpoint_0000001.pt"]
        )
        self.assertEqual(self.load(output / "checkpoint_0000001.pt")["step"], 1)
        stop.unlink()
        self.run_training(
            "stopped",
            "--stop-file",
            str(stop),
            "--resume",
            str(output / "checkpoint_0000001.pt"),
        )
        self.assertEqual(self.load(output / "checkpoint_final.pt")["step"], 5)

    def test_resumed_run_matches_an_uninterrupted_one(self):
        # The checkpoint resumed from is in the middle of an epoch (two steps each),
        # validation runs right after it, and a further epoch follows.
        options = ("--valid-ratio", "0.34", "--valid-every", "3", "--save-every", "3")
        text = self.config.read_text(encoding="utf-8")
        for length_buckets in (False, True):
            with self.subTest(length_buckets=length_buckets):
                config = yaml.safe_load(text)
                config["train"]["length_bucket_enabled"] = length_buckets
                self.config.write_text(yaml.safe_dump(config), encoding="utf-8")
                whole = self.run_training(f"whole-{length_buckets}", *options)
                resumed = self.run_training(
                    f"resumed-{length_buckets}",
                    *options,
                    "--resume",
                    str(whole / "checkpoint_0000003.pt"),
                )
                expected = self.load(whole / "checkpoint_final.pt")["model"]
                actual = self.load(resumed / "checkpoint_final.pt")["model"]
                for name, value in expected.items():
                    self.assertTrue(torch.equal(value, actual[name]), name)

    def test_events_follow_the_run(self):
        stop = self.root / "stop"
        events = []

        def callback(name, values):
            events.append((name, values))
            if name == "progress" and values["step"] == 3:
                stop.touch()

        output = self.run_training(
            "events",
            "--save-every",
            "2",
            "--stop-file",
            str(stop),
            event_callback=callback,
        )
        self.assertEqual(
            [(name, values["step"]) for name, values in events],
            [
                ("running", 0),
                ("progress", 1),
                ("progress", 2),
                ("saving", 2),
                ("saved", 2),
                ("progress", 3),
                ("saving", 3),
                ("saved", 3),
                ("stopped", 3),
            ],
        )
        self.assertEqual(events[0][1], {"step": 0, "total": 5})
        progress = events[1][1]
        self.assertEqual(set(progress), {"step", "total", "loss", "lr", "samples_per_second"})
        self.assertEqual(progress["total"], 5)
        self.assertGreater(progress["loss"], 0)
        self.assertGreater(progress["lr"], 0)
        self.assertGreater(progress["samples_per_second"], 0)
        periodic = str(output / "checkpoint_0000002.pt")
        stopped = str(output / "checkpoint_0000003.pt")
        self.assertEqual(events[4][1], {"step": 2, "checkpoint": periodic})
        self.assertEqual(events[7][1], {"step": 3, "checkpoint": stopped})
        self.assertEqual(events[8][1], {"step": 3, "checkpoint": stopped})


class LoaderStateTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_prefetch_loader_state_resumes_at_the_next_untrained_batch(self):
        rows = [{"id": torch.tensor(i)} for i in range(9)]

        def make_loader(workers):
            return StatefulDataLoader(
                rows,
                batch_size=2,
                shuffle=True,
                num_workers=workers,
                generator=torch.Generator().manual_seed(42),
                persistent_workers=workers > 0,
            )

        for workers in (0, 2):
            batches = CudaPrefetchLoader(make_loader(workers), torch.device("cuda"))
            sequence = []
            checkpoints = []
            for prefetched in batches:
                sequence.append(prefetched["id"].tolist())
                state = collect_dataloader_state(batches, distributed=False, rank=0, world_size=1)
                checkpoints.append(state["rank_states"][0])
            for consumed in (1, len(sequence) - 1, len(sequence)):
                with self.subTest(workers=workers, consumed=consumed):
                    resumed = make_loader(workers)
                    resumed.load_state_dict(checkpoints[consumed - 1])
                    remaining = [
                        b["id"].tolist() for b in CudaPrefetchLoader(resumed, torch.device("cuda"))
                    ]
                    self.assertEqual(remaining, sequence[consumed:])
