"""Tests for the pure helpers behind the T4 experiments. No GPU, no model downloads."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tools._dish_data import (
    allowed_next_tokens,
    bootstrap_ci,
    build_token_trie,
    group_id,
    macro_f1,
    paths_sha1,
    recall_at_k,
    stratified_kfold,
    stratified_split,
    write_json_result,
)


def make_labels():
    names = {
        "dal": ["dal_a", "dal_b", "dal_c", "dal_d", "dal_e"],
        "roti": ["roti_a", "roti_b", "roti_c", "roti_d", "roti_e"],
    }
    rows = []
    for cls, recipes in names.items():
        for recipe in recipes:
            for suffix in ("", "-2"):  # two thumbnails per recipe
                rows.append({"path": f"x/{recipe}{suffix}_400x320.jpg", "canonical_id": cls})
    return rows


class TestGrouping(unittest.TestCase):
    def test_group_id_strips_list_numbers_and_suffixes(self):
        self.assertEqual(group_id("a/14-long-format-Spinach_Samosa-2_400x320.jpg"), "spinach_samosa")
        self.assertEqual(group_id("a/13-short-format-Spinach_Samosa-3_400x320.jpg"), "spinach_samosa")
        self.assertEqual(group_id("paneer_recipe_12.jpg"), "paneer")
        self.assertEqual(group_id("paneer_12.jpg"), "paneer")

    def test_different_recipes_stay_different(self):
        self.assertNotEqual(group_id("dal_a_400x320.jpg"), group_id("dal_b_400x320.jpg"))


class TestSplits(unittest.TestCase):
    def setUp(self):
        self.labels = make_labels()
        self.groups = [group_id(r["path"]) for r in self.labels]

    def test_split_disjoint_groups_and_every_class_in_train(self):
        train, test, _ = stratified_split(self.labels, self.groups, 0.2, 0)
        self.assertTrue({self.groups[i] for i in train}.isdisjoint({self.groups[i] for i in test}))
        self.assertTrue(test)
        self.assertEqual({self.labels[i]["canonical_id"] for i in train}, {"dal", "roti"})

    def test_split_is_deterministic(self):
        a = stratified_split(self.labels, self.groups, 0.2, 7)
        b = stratified_split(self.labels, self.groups, 0.2, 7)
        self.assertEqual(a, b)

    def test_seed_changes_test_set_fingerprint(self):
        test_a = stratified_split(self.labels, self.groups, 0.2, 0)[1]
        test_b = stratified_split(self.labels, self.groups, 0.2, 1)[1]
        self.assertNotEqual(paths_sha1(self.labels, test_a), paths_sha1(self.labels, test_b))

    def test_kfold_groups_never_leak_and_cover_everything(self):
        folds = stratified_kfold(self.labels, self.groups, 5, 0)
        tested = []
        for train, test in folds:
            self.assertTrue({self.groups[i] for i in train}.isdisjoint({self.groups[i] for i in test}))
            tested += test
        self.assertEqual(len(tested), len(set(tested)))

    def test_test_set_fingerprint_changes_with_set(self):
        self.assertNotEqual(paths_sha1(self.labels, [0, 1]), paths_sha1(self.labels, [0, 2]))
        self.assertEqual(paths_sha1(self.labels, [1, 0]), paths_sha1(self.labels, [0, 1]))


class TestMetrics(unittest.TestCase):
    def test_bootstrap_contains_mean(self):
        low, high = bootstrap_ci([True, True, False, True], seed=4)
        self.assertLessEqual(low, 0.75)
        self.assertGreaterEqual(high, 0.75)

    def test_recall_at_k(self):
        scores = np.array([[0.1, 0.8, 0.7], [0.9, 0.2, 0.1]])
        self.assertEqual(recall_at_k(scores, [1, 2], 1), 0.5)
        self.assertEqual(recall_at_k(scores, [1, 2], 3), 1.0)

    def test_macro_f1(self):
        self.assertEqual(macro_f1([0, 0, 1, 1], [0, 1, 1, 0], 2), 0.5)


class TestConstrainedDecoding(unittest.TestCase):
    def test_only_valid_continuations_allowed(self):
        end = 9
        trie = build_token_trie([[1, 2, end], [1, 3, end], [4, end]])
        self.assertEqual(sorted(allowed_next_tokens(trie, [], end)), [1, 4])
        self.assertEqual(sorted(allowed_next_tokens(trie, [1], end)), [2, 3])
        self.assertEqual(allowed_next_tokens(trie, [1, 2], end), [end])
        self.assertEqual(allowed_next_tokens(trie, [7], end), [end])  # off-tree: stop

    def test_prefix_dish_id_can_stop_or_continue(self):
        end = 9
        trie = build_token_trie([[1, end], [1, 5, end]])  # "dal" and "dal_makhani"
        self.assertEqual(sorted(allowed_next_tokens(trie, [1], end)), [5, end])


class TestResultWriting(unittest.TestCase):
    def test_smoke_result_does_not_overwrite_full_result(self):
        with tempfile.TemporaryDirectory() as directory:
            regular = Path(directory) / "results.json"
            smoke = Path(directory) / "smoke.json"
            regular.write_text('{"real": true}', encoding="utf-8")
            written = write_json_result({"smoke": True, "value": 1}, regular, smoke)
            self.assertEqual(written, smoke)
            self.assertEqual(json.loads(regular.read_text(encoding="utf-8")), {"real": True})
            self.assertEqual(json.loads(smoke.read_text(encoding="utf-8"))["value"], 1)

    def test_full_result_uses_real_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            regular = Path(directory) / "results.json"
            smoke = Path(directory) / "smoke.json"
            self.assertEqual(write_json_result({"smoke": False}, regular, smoke), regular)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class TestLabelMasking(unittest.TestCase):
    def test_prompt_builder_includes_all_ids_and_answer_instruction(self):
        from tools.finetune_qwen_qlora_dish import build_prompt

        prompt = build_prompt(["dal_tadka", "roti"])
        self.assertIn("dal_tadka", prompt)
        self.assertIn("roti", prompt)
        self.assertIn("Answer with the id only", prompt)

    def test_class_id_token_limit_includes_end_token(self):
        from types import SimpleNamespace

        from tools.finetune_qwen_qlora_dish import overlong_class_ids

        class SyntheticTokenizer:
            def __call__(self, class_id, add_special_tokens=False):
                return SimpleNamespace(input_ids=list(range(len(class_id))))

            def convert_tokens_to_ids(self, token):
                return 99

        self.assertEqual(overlong_class_ids(SyntheticTokenizer(), ["a" * 14, "b" * 15]), ["b" * 15])

    def test_build_labels_masks_only_the_prompt(self):
        import torch
        from tools.finetune_qwen_qlora_dish import build_labels

        labels = build_labels(torch.tensor([[1, 2, 3, 4, 5, 6]]), 3)
        self.assertEqual(labels.tolist()[0], [-100, -100, -100, 4, 5, 6])
        self.assertEqual(labels.tolist()[0][-1], 6)  # end-of-turn target remains supervised

    def test_warmup_and_decay_cover_optimizer_steps(self):
        from tools.finetune_qwen_qlora_dish import lr_scale, warmup_steps_for

        warmup = warmup_steps_for(100)
        self.assertEqual(warmup, 5)
        self.assertAlmostEqual(lr_scale(0, 100, warmup), 0.2)
        self.assertAlmostEqual(lr_scale(warmup - 1, 100, warmup), 1.0)
        self.assertAlmostEqual(lr_scale(99, 100, warmup), 0.0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class TestQwenConfig(unittest.TestCase):
    def test_yaml_matches_qwen_script_settings(self):
        from tools import finetune_qwen_qlora_dish as qwen

        config_path = Path(__file__).resolve().parents[1] / "configs" / "training" / "qwen_qlora_dish.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["model"], qwen.MODEL_NAME)
        self.assertEqual(config["quantization"]["load_in_4bit"], qwen.LOAD_IN_4BIT)
        self.assertEqual(config["quantization"]["bnb_4bit_quant_type"], qwen.QUANT_TYPE)
        self.assertEqual(config["quantization"]["bnb_4bit_use_double_quant"], qwen.DOUBLE_QUANT)
        self.assertEqual(config["quantization"]["bnb_4bit_compute_dtype"], str(qwen.COMPUTE_DTYPE).split(".")[-1])
        self.assertEqual(config["precision"], qwen.PRECISION)
        self.assertEqual(config["attention"], qwen.ATTENTION)
        self.assertEqual(config["min_pixels"], qwen.MIN_PIXELS)
        self.assertEqual(config["max_pixels"], qwen.MAX_PIXELS)
        self.assertEqual(config["lora"]["r"], qwen.LORA_R)
        self.assertEqual(config["lora"]["alpha"], qwen.LORA_ALPHA)
        self.assertEqual(config["lora"]["dropout"], qwen.LORA_DROPOUT)
        self.assertEqual(config["lora"]["target_modules"], qwen.LORA_TARGET_MODULES)
        self.assertEqual(config["training"]["lr"], qwen.LEARNING_RATE)
        self.assertEqual(config["training"]["epochs"], qwen.EPOCHS)
        self.assertEqual(config["training"]["gradient_accumulation"], qwen.GRAD_ACCUM)
        self.assertEqual(config["seed"], qwen.SEED)


if __name__ == "__main__":
    unittest.main()
