"""CLI tool to audit Indian Food Composition and Nutrition data integrity.

Checks performed:
1. Macro non-negativity: calories, protein, carbs, fat, and fiber >= 0.
2. Atwater energy balance: 4*protein + 4*carbs + 9*fat ~= calories (reports outliers).
3. Fiber carbohydrate bounds: fiber <= carbohydrates.
4. Taxonomy coverage: every canonical dish in INDIAN_FOOD_TAXONOMY has a nutrition record.
5. IFCT reference code format: valid non-empty reference string.
6. Verification status: identifies records pending official human verification against IFCT 2017 tables.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nutrify.nutrition import IFCT_NUTRITION_DATABASE
from nutrify.taxonomy import INDIAN_FOOD_TAXONOMY


def audit_nutrition_records(atwater_tolerance_pct: float = 20.0) -> Dict[str, Any]:
    issues: List[str] = []
    outliers: List[Dict[str, Any]] = []
    total_records = len(IFCT_NUTRITION_DATABASE)
    taxonomy_dishes = {f.canonical_id: f for f in INDIAN_FOOD_TAXONOMY}

    # 1. Taxonomy completeness check
    missing_from_db = [cid for cid in taxonomy_dishes if cid not in IFCT_NUTRITION_DATABASE]
    if missing_from_db:
        issues.append(f"Missing nutrition records for taxonomy dishes: {missing_from_db}")

    verified_count = 0
    unverified_count = 0

    for cid, record in IFCT_NUTRITION_DATABASE.items():
        # 2. Non-negativity checks
        if record.calories_kcal < 0:
            issues.append(f"[{cid}] Negative calories: {record.calories_kcal}")
        if record.protein_g < 0:
            issues.append(f"[{cid}] Negative protein: {record.protein_g}")
        if record.carbohydrates_g < 0:
            issues.append(f"[{cid}] Negative carbohydrates: {record.carbohydrates_g}")
        if record.fat_g < 0:
            issues.append(f"[{cid}] Negative fat: {record.fat_g}")
        if record.fiber_g < 0:
            issues.append(f"[{cid}] Negative fiber: {record.fiber_g}")

        # 3. Fiber bound check
        if record.fiber_g > record.carbohydrates_g + 0.1:
            issues.append(
                f"[{cid}] Dietary fiber ({record.fiber_g}g) exceeds total carbohydrates ({record.carbohydrates_g}g)"
            )

        # 4. Atwater 4-4-9 calorie check
        atwater_est = 4.0 * record.protein_g + 4.0 * record.carbohydrates_g + 9.0 * record.fat_g
        if record.calories_kcal > 0:
            diff = abs(atwater_est - record.calories_kcal)
            pct_diff = (diff / record.calories_kcal) * 100.0
            if pct_diff > atwater_tolerance_pct and diff > 20.0:
                outliers.append({
                    "canonical_id": cid,
                    "food_name": record.food_name,
                    "recorded_calories": record.calories_kcal,
                    "atwater_calories": round(atwater_est, 1),
                    "difference_pct": round(pct_diff, 1),
                })

        # 5. IFCT reference code check
        if not record.official_code or len(record.official_code.strip()) == 0:
            issues.append(f"[{cid}] Missing or empty official IFCT reference code.")

        # 6. Verification status count
        if getattr(record, "code_verified", False):
            verified_count += 1
        else:
            unverified_count += 1

    passed = len(issues) == 0
    return {
        "status": "PASSED" if passed else "FAILED",
        "total_records_checked": total_records,
        "taxonomy_dishes_checked": len(taxonomy_dishes),
        "verified_records_count": verified_count,
        "unverified_records_count": unverified_count,
        "code_verified_policy": "All unverified records are marked as IFCT-based planning estimates",
        "atwater_outliers_count": len(outliers),
        "atwater_outliers": outliers,
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Nutrify IFCT Nutrition Composition Data.")
    parser.add_argument("--json", action="store_true", help="Output audit results as JSON.")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=20.0,
        help="Max percentage deviation for Atwater 4-4-9 calorie check (default: 20.0%%)",
    )
    args = parser.parse_args()

    results = audit_nutrition_records(atwater_tolerance_pct=args.tolerance)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("=" * 65)
        print("  Nutrify: IFCT Nutrition Data Integrity & Verification Audit")
        print("=" * 65)
        print(f"Total Composition Records:  {results['total_records_checked']}")
        print(f"Canonical Taxonomy Dishes:  {results['taxonomy_dishes_checked']}")
        print(f"Human-Verified Records:     {results['verified_records_count']}")
        print(f"Unverified Estimates:       {results['unverified_records_count']} (Honest default)")
        print(f"Atwater 4-4-9 Outliers:     {results['atwater_outliers_count']}")

        if results["atwater_outliers"]:
            print("\nAtwater Outlier Records (> tolerance):")
            for out in results["atwater_outliers"]:
                print(f"  - {out['canonical_id']}: stored={out['recorded_calories']} kcal, atwater={out['atwater_calories']} kcal (diff: {out['difference_pct']}%)")

        if results["issues"]:
            print("\nIntegrity Issues Found:")
            for issue in results["issues"]:
                print(f"  ❌ {issue}")
            print("\n[RESULT] Audit FAILED.")
            sys.exit(1)
        else:
            print("\n[SUCCESS] All nutrition integrity checks passed successfully.")
            sys.exit(0)


if __name__ == "__main__":
    main()
