import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

from ml.training.train_lora_indian import (
    _validate_manifest_pair,
    parse_training_args,
)


def training_config():
    return {
        "model": {
            "base": None,
            "sam_checkpoint": None,
            "vision_tower": "openai/clip-vit-large-patch14",
        },
        "data": {"train_manifest": None, "val_manifest": None},
        "training_arguments": {
            "output_dir": "runs/config-test",
            "num_train_epochs": 5,
            "per_device_train_batch_size": 3,
            "learning_rate": 0.0001,
            "gradient_accumulation_steps": 6,
            "logging_steps": 4,
            "precision": "fp16",
            "quantization": "none",
            "lr_scheduler_type": "linear",
            "warmup_ratio": 0.1,
            "weight_decay": 0.02,
            "max_seg_num": 7,
            "seed": 123,
        },
        "lora_hyperparameters": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "target_modules": ["q_proj", "v_proj"],
        },
    }


class TestLoRATrainingConfig(unittest.TestCase):
    def test_yaml_applies_to_effective_args_and_cli_overrides_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "training.yaml"
            config_path.write_text(yaml.safe_dump(training_config()), encoding="utf-8")

            args = parse_training_args(["--config", str(config_path)])
            self.assertEqual(args.epochs, 5)
            self.assertEqual(args.batch_size, 3)
            self.assertEqual(args.lr, 0.0001)
            self.assertEqual(args.grad_accumulation_steps, 6)
            self.assertEqual(args.precision, "fp16")
            self.assertEqual(args.quantization, "none")
            self.assertEqual(args.lr_scheduler_type, "linear")
            self.assertEqual(args.warmup_ratio, 0.1)
            self.assertEqual(args.weight_decay, 0.02)
            self.assertEqual(args.lora_r, 8)
            self.assertEqual(args.lora_alpha, 16)
            self.assertEqual(args.lora_target_modules, ["q_proj", "v_proj"])

            overridden = parse_training_args(
                ["--config", str(config_path), "--epochs", "9", "--lora_r", "12"]
            )
            self.assertEqual(overridden.epochs, 9)
            self.assertEqual(overridden.lora_r, 12)
            self.assertEqual(overridden.batch_size, 3)

    def test_invalid_precision_quantization_and_target_modules_are_rejected(self):
        invalid_options = (
            ["--precision", "fp64"],
            ["--quantization", "8bit"],
            ["--lora_target_modules", "q_proj,not_a_model_module"],
        )
        for options in invalid_options:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_training_args(options)

    def test_gpu_preflight_rejects_smoke_size_train_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "meal.png"
            Image.new("RGB", (32, 32), color=(200, 150, 100)).save(image_path)
            sample = {
                "id": "sample-1",
                "image": str(image_path),
                "split": "train",
                "items": [{"mask_polygon": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]]}],
            }
            train_path = root / "train.json"
            val_path = root / "validation.json"
            train_path.write_text(json.dumps({"samples": [sample, {**sample, "id": "sample-2"}]}), encoding="utf-8")
            val_path.write_text(
                json.dumps(
                    {"samples": [{**sample, "id": "validation-1", "split": "validation"}]}
                ),
                encoding="utf-8",
            )

            errors = _validate_manifest_pair(str(train_path), str(val_path), for_gpu=True)
            self.assertTrue(any("at least 10 annotated training samples" in error for error in errors))
            self.assertFalse(any("does not exist" in error for error in errors))

    def test_gpu_runner_stops_before_model_loading_for_smoke_manifest(self):
        from ml.training import train_lora_indian

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "meal.png"
            Image.new("RGB", (32, 32), color=(200, 150, 100)).save(image_path)
            sample = {
                "id": "train-1",
                "image": str(image_path),
                "split": "train",
                "items": [{"mask_polygon": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]]}],
            }
            train_path = root / "train.json"
            val_path = root / "validation.json"
            sam_path = root / "sam.pth"
            sam_path.write_bytes(b"fixture")
            train_path.write_text(json.dumps({"samples": [sample]}), encoding="utf-8")
            val_path.write_text(
                json.dumps(
                    {
                        "samples": [
                            {**sample, "id": "validation-1", "split": "validation"}
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(train_lora_indian, "run_gpu_training") as run_training:
                result = train_lora_indian.main_cli(
                    [
                        "--model_base",
                        "example/lisa-model",
                        "--sam_ckpt_dir",
                        str(sam_path),
                        "--train_manifest",
                        str(train_path),
                        "--val_manifest",
                        str(val_path),
                    ]
                )

            self.assertEqual(result, 2)
            run_training.assert_not_called()

    def test_preflight_reports_missing_images_and_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            malformed = {
                "id": "bad-sample",
                "image": str(root / "missing.png"),
                "items": [{"canonical_id": "roti"}],
            }
            train_path = root / "train.json"
            val_path = root / "validation.json"
            train_path.write_text(json.dumps({"samples": [malformed]}), encoding="utf-8")
            val_path.write_text(json.dumps({"samples": [malformed]}), encoding="utf-8")

            errors = _validate_manifest_pair(str(train_path), str(val_path), for_gpu=False)
            self.assertTrue(any("image path does not exist" in error for error in errors))
            self.assertTrue(any("missing a polygon annotation" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
