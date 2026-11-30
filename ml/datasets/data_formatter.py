"""Data Formatting and Annotation Utilities for Nutrify.

Converts Indian food image metadata, dish names, and portion annotations into:
1. Nutrify Stage 1 Multitask Instruction-Tuning JSON format (with [SEG] tokens).
2. Nutrify Stage 2 Conversational Reasoning JSON format.
3. Common dataset validation and splitting utilities (Train / Val / Test).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from nutrify.nutrition import NutritionCalculator
from nutrify.schemas import MealItem
from nutrify.taxonomy import resolve_food, get_food_by_id


def format_indian_meal_annotation(
    image_filename: str,
    dishes: List[Dict[str, Any]],
    conversation_type: str = "stage1_multitask",
) -> Dict[str, Any]:
    """Format raw dish annotations into Nutrify conversational JSON structure.
    
    Args:
        image_filename: Relative or absolute path to the meal image.
        dishes: List of dicts, each containing:
            - "name" or "canonical_id" (str)
            - "grams" (float)
            - "bbox" (optional list of [ymin, xmin, ymax, xmax])
            - "mask_rle" or "polygon" (optional)
        conversation_type: "stage1_multitask" or "stage2_reasoning"
        
    Returns:
        Structured sample dict ready for training manifest.
    """
    calc = NutritionCalculator()
    formatted_items = []
    seg_tokens = []
    gpt_response_parts = []

    total_cal = 0.0
    total_pro = 0.0
    total_fat = 0.0
    total_carb = 0.0

    for idx, d in enumerate(dishes, start=1):
        raw_name = d.get("name") or d.get("canonical_id", "")
        food_def = resolve_food(raw_name) or get_food_by_id(raw_name)
        cid = food_def.canonical_id if food_def else raw_name
        english_name = food_def.english_name if food_def else raw_name
        grams = float(d.get("grams", food_def.typical_serving_g if food_def else 150.0))

        # Calculate deterministic nutrition for targets
        temp_item = MealItem(
            canonical_id=cid,
            name=english_name,
            quantity_grams=grams,
            identification_confidence=1.0,
        )
        calculated = calc.calculate_item(temp_item)
        if calculated.nutrition:
            total_cal += calculated.nutrition.calories_kcal
            total_pro += calculated.nutrition.protein_g
            total_fat += calculated.nutrition.fat_g
            total_carb += calculated.nutrition.carbohydrates_g

        seg_tag = f"[SEG{idx}]"
        seg_tokens.append(seg_tag)
        
        desc = (
            f"{seg_tag} {english_name} (approx. {grams:.0f}g, "
            f"[CAL{idx}] {calculated.nutrition.calories_kcal if calculated.nutrition else 0} kcal, "
            f"[PRO{idx}] {calculated.nutrition.protein_g if calculated.nutrition else 0}g protein)"
        )
        gpt_response_parts.append(desc)

        formatted_items.append({
            "canonical_id": cid,
            "name": english_name,
            "grams": grams,
            "seg_token": seg_tag,
            "bbox": d.get("bbox"),
            "mask": d.get("mask_rle") or d.get("polygon"),
            "nutrition": (
                calculated.nutrition.model_dump()
                if hasattr(calculated.nutrition, "model_dump")
                else calculated.nutrition.dict()
            ) if calculated.nutrition else None,
        })

    if conversation_type == "stage1_multitask":
        human_prompt = "<image>\nCan you identify, segment each Indian food item in this meal, and estimate its nutrition?"
        gpt_response = "The meal contains:\n" + "\n".join(gpt_response_parts)
    else:
        human_prompt = (
            "<image>\nPlease analyze this Indian meal in detail. What dishes are present, what are their likely "
            "ingredients and cooking methods, and what is the total nutritional profile?"
        )
        item_names = ", ".join(d["name"] for d in formatted_items)
        gpt_response = (
            f"This meal consists of {item_names}. "
            f"Here are the segmented components:\n" + "\n".join(gpt_response_parts) + "\n"
            f"The total meal provides approximately {total_cal:.0f} kcal, {total_pro:.1f}g protein, "
            f"{total_carb:.1f}g carbohydrates, and {total_fat:.1f}g fat."
        )

    return {
        "image": image_filename,
        "conversations": [
            {"from": "human", "value": human_prompt},
            {"from": "gpt", "value": gpt_response},
        ],
        "items": formatted_items,
        "nutrition_totals": {
            "calories_kcal": round(total_cal, 1),
            "protein_g": round(total_pro, 2),
            "carbohydrates_g": round(total_carb, 2),
            "fat_g": round(total_fat, 2),
        },
    }


def split_dataset_manifest(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits dataset samples deterministically into train, val, and test splits."""
    import random
    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = [{**sample, "split": "train"} for sample in shuffled[:n_train]]
    val = [{**sample, "split": "validation"} for sample in shuffled[n_train : n_train + n_val]]
    test = [{**sample, "split": "test"} for sample in shuffled[n_train + n_val :]]
    return train, val, test
