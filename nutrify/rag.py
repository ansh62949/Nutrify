"""Multi-Level Indian Food & Nutrition Retrieval-Augmented Generation (RAG) Engine.

Provides grounded 4-level retrieval without unnecessary heavy vector database overhead:
- Level 1: Food Identity & Dialect Retrieval (fuzzy matching, Hindi/regional scripts, aliases).
- Level 2: Ingredient & Culinary Preparation Retrieval (cooking methods, primary/secondary spices).
- Level 3: Verified Nutrition Composition Retrieval (deterministic IFCT 2017 records).
- Level 4: Contextual Food Knowledge & Dietary Intelligence (regional history, glycemic notes, dietary alerts).

Includes an automated benchmark harness to evaluate retrieval relevance, Precision@K, Recall@K, and MRR.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .nutrition import IFCT_NUTRITION_DATABASE
from .schemas import RAGSearchResult
from .taxonomy import INDIAN_FOOD_TAXONOMY, get_food_by_id

logger = logging.getLogger(__name__)

# Level 4 Knowledge Base: Cultural, Regional, and Dietary Insights
FOOD_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "roti": {
        "cultural_context": "The staple unleavened flatbread of North, West, and Central India, baked daily on a concave iron griddle (tawa) and puffed over open fire.",
        "dietary_notes": "Complex carbohydrate source rich in insoluble dietary fiber. Has lower glycemic index than white bread or polished white rice.",
        "allergen_info": "Contains gluten (wheat).",
        "healthy_swaps": "Can be combined with millets (bajra, jowar) or ragi for enhanced fiber and micronutrient density.",
    },
    "steamed_rice": {
        "cultural_context": "The principal staple of Eastern and Southern India, often celebrated in harvest festivals such as Pongal, Onam, and Bihu.",
        "dietary_notes": "Easily digestible and naturally gluten-free. Polished white basmati rice has moderate glycemic index; pairing with dal or ghee reduces glycemic spike.",
        "allergen_info": "Gluten-free.",
        "healthy_swaps": "Substitute or mix with brown rice, red matta rice, or cauliflower rice for lower glycemic load.",
    },
    "dal_tadka": {
        "cultural_context": "The backbone of Indian vegetarian protein intake, celebrated across every Indian household with regional variations in dal choice and tempering spices.",
        "dietary_notes": "Rich in plant protein and dietary fiber. When paired with rice or roti, it provides a complete amino acid profile (lysine from dal, methionine from cereals).",
        "allergen_info": "Gluten-free (ensure hing/asafoetida does not contain compounding wheat flour).",
        "healthy_swaps": "Limit excess tadka ghee/oil for lower calorie density.",
    },
    "dal_makhani": {
        "cultural_context": "Iconic Punjabi dish invented by Kundan Lal Gujral (Moti Mahal) in Delhi, slow-cooked overnight over charcoal tandoors.",
        "dietary_notes": "Very calorie and saturated fat dense due to butter and fresh dairy cream. High in protein and soluble fiber from black lentils and kidney beans.",
        "allergen_info": "Contains dairy (butter, cream).",
        "healthy_swaps": "Replace heavy cream with whisked low-fat yogurt or cashew paste for lower saturated fat.",
    },
    "rajma": {
        "cultural_context": "Quintessential North Indian Sunday meal, deeply rooted in Jammu, Punjab, and Himachal Pradesh food culture.",
        "dietary_notes": "Excellent source of resistant starch, plant protein, folate, and potassium. Promotes steady blood sugar release and satiety.",
        "allergen_info": "Legume protein.",
        "healthy_swaps": "Cook thoroughly to break down lectins; pair with steamed brown rice.",
    },
    "chole": {
        "cultural_context": "Punjabi culinary classic, often served with bhature for breakfast or festive gatherings. Traditionally darkened using dried Indian gooseberry (amla) or black tea bags.",
        "dietary_notes": "High fiber and zinc content. Very filling; spices like ajwain and asafoetida are traditionally added to mitigate flatulence.",
        "allergen_info": "Legume.",
        "healthy_swaps": "Pair with roasted kulcha or roti rather than deep-fried bhatura.",
    },
    "paneer_butter_masala": {
        "cultural_context": "The premier celebratory vegetarian dish in Indian restaurants worldwide, known for its velvety makhani sauce.",
        "dietary_notes": "High biological value protein and calcium from paneer, but high in saturated fat and calories from butter, cream, and cashew paste.",
        "allergen_info": "Contains dairy and tree nuts (cashews).",
        "healthy_swaps": "Use tofu for vegan version or reduce cream by 50% and thicken with poppy seed or melon seed paste.",
    },
    "palak_paneer": {
        "cultural_context": "Classic winter specialty of Punjab where abundant fresh spinach and mustard greens are harvested.",
        "dietary_notes": "Rich in non-heme iron, lutein, vitamin A, and calcium. Blanching greens preserves chlorophyll and folate.",
        "allergen_info": "Contains dairy.",
        "healthy_swaps": "Use low-fat paneer or tofu.",
    },
    "plain_idli": {
        "cultural_context": "Ancient South Indian breakfast dish documented in Kannada and Tamil literature since the 10th century. Naturally fermented with wild lactic acid bacteria.",
        "dietary_notes": "Virtually zero oil/fat. Fermentation increases bioavailability of B-vitamins and breaks down phytic acid.",
        "allergen_info": "Gluten-free naturally.",
        "healthy_swaps": "Incorporate oats, ragi, or foxtail millet into the batter.",
    },
    "masala_dosa": {
        "cultural_context": "Ranked among the world's most delicious foods; originated in Udupi kitchens of coastal Karnataka.",
        "dietary_notes": "Balanced breakfast with carbohydrates from crepe and potato bhaji, paired with protein-rich sambar.",
        "allergen_info": "Gluten-free.",
        "healthy_swaps": "Roast with minimal oil on non-stick or cast-iron tawa.",
    },
    "sambar": {
        "cultural_context": "Essential everyday lentil-vegetable stew of South India, legendarily originated in the royal Maratha kitchens of Thanjavur.",
        "dietary_notes": "Hydrating, high in dietary fiber, polyphenols, and essential minerals from drumstick, pumpkin, and shallots.",
        "allergen_info": "Gluten-free.",
        "healthy_swaps": "Naturally healthy and nutrient-dense.",
    },
    "chicken_biryani": {
        "cultural_context": "Royal Mughal and Nizami heritage dish, perfected through the art of 'dum pukht' (slow steam cooking in sealed handis).",
        "dietary_notes": "High protein meal with complete macronutrient balance. Calorie density depends on ghee and skinless meat cuts used.",
        "allergen_info": "May contain dairy (ghee/yogurt) and nuts/saffron.",
        "healthy_swaps": "Use skinless chicken breast and reduce fried onion garnish.",
    },
    "butter_chicken": {
        "cultural_context": "Created in the 1950s in Delhi by Kundan Lal Jaggi and Kundan Lal Gujral to repurpose leftover tandoori chicken using tomato-butter gravy.",
        "dietary_notes": "Lean tandoori chicken provides quality animal protein; the gravy adds substantial calories and fat.",
        "allergen_info": "Contains dairy and nuts.",
        "healthy_swaps": "Opt for tandoori chicken tikka dry if seeking pure high protein without heavy butter gravy.",
    },
    "samosa": {
        "cultural_context": "Medieval Central Asian traveler's snack (sambusak) that evolved into India's most beloved street chaat and tea-time accompaniment.",
        "dietary_notes": "High calorie density and simple carbohydrates due to deep frying and refined flour casing.",
        "allergen_info": "Contains gluten.",
        "healthy_swaps": "Bake or air-fry samosas to cut fat content by up to 70%.",
    },
}


class MultiLevelFoodRAG:
    """Orchestrates 4-level retrieval over taxonomy, recipes, IFCT nutrition, and culinary knowledge."""

    def __init__(self, embedding_adapter: Optional[Any] = None):
        self.taxonomy = INDIAN_FOOD_TAXONOMY
        self.nutrition_db = IFCT_NUTRITION_DATABASE
        self.knowledge_db = FOOD_KNOWLEDGE_BASE
        self.embedding_adapter = embedding_adapter

    def _normalize_tokens(self, text: str) -> List[str]:
        cleaned = re.sub(r"[^\w\s]", " ", text.casefold())
        return [t for t in cleaned.split() if len(t) > 1]

    def _score_text_similarity(self, query: str, candidates: List[str]) -> float:
        query_cf = query.strip().casefold()
        scores = []
        for candidate in candidates:
            cand_cf = candidate.strip().casefold()
            # 1. Exact match
            if query_cf == cand_cf:
                return 1.0

            # 2. Whole word exact token match
            cand_words = set(cand_cf.split())
            if query_cf in cand_words:
                scores.append(0.96)
                continue

            # 3. High coverage substring match
            if query_cf in cand_cf and len(query_cf) >= 4:
                coverage = len(query_cf) / len(cand_cf)
                if coverage >= 0.60:
                    scores.append(0.88 + 0.10 * coverage)
                else:
                    scores.append(0.70)
            elif cand_cf in query_cf and len(cand_cf) >= 4:
                scores.append(0.85)

            # 4. Difflib SequenceMatcher
            ratio = difflib.SequenceMatcher(None, query_cf, cand_cf).ratio()
            scores.append(ratio)

        return max(scores) if scores else 0.0

    def retrieve_level_1_identity(self, query: str, top_k: int = 3) -> List[RAGSearchResult]:
        """Level 1: Food identity, dialect names, and regional alias retrieval."""
        results = []
        for food in self.taxonomy:
            searchable_names = [food.english_name, food.hindi_name, food.canonical_id] + list(food.regional_names) + list(food.aliases)
            score = self._score_text_similarity(query, searchable_names)
            if score > 0.40:
                results.append(
                    RAGSearchResult(
                        canonical_id=food.canonical_id,
                        dish_name=food.english_name,
                        level="level_1_identity",
                        score=round(score, 3),
                        data={
                            "english_name": food.english_name,
                            "hindi_name": food.hindi_name,
                            "regional_names": list(food.regional_names),
                            "category": food.category,
                            "origin": food.regional_origin,
                            "dietary_type": food.dietary_type,
                        },
                    )
                )
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def retrieve_level_2_recipe(self, query: str, top_k: int = 3) -> List[RAGSearchResult]:
        """Level 2: Ingredients, spices, and cooking method retrieval."""
        results = []
        query_tokens = set(self._normalize_tokens(query))
        for food in self.taxonomy:
            searchable_ingredients = list(food.primary_ingredients) + list(food.secondary_ingredients)
            searchable_text = " ".join(searchable_ingredients) + " " + food.cooking_method + " " + food.english_name
            tokens = set(self._normalize_tokens(searchable_text))
            intersection = query_tokens.intersection(tokens)
            score = (len(intersection) / max(len(query_tokens), 1)) if query_tokens else 0.0

            # Also check direct name match
            name_score = self._score_text_similarity(query, [food.english_name, food.canonical_id])
            combined_score = max(score, name_score * 0.8)

            if combined_score > 0.30:
                results.append(
                    RAGSearchResult(
                        canonical_id=food.canonical_id,
                        dish_name=food.english_name,
                        level="level_2_recipe",
                        score=round(combined_score, 3),
                        data={
                            "primary_ingredients": list(food.primary_ingredients),
                            "secondary_ingredients": list(food.secondary_ingredients),
                            "cooking_method": food.cooking_method,
                            "default_cooked": food.default_cooked,
                        },
                    )
                )
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def retrieve_level_3_nutrition(self, query: str, top_k: int = 3) -> List[RAGSearchResult]:
        """Level 3: Deterministic IFCT 2017 composition records."""
        results = []
        for canonical_id, record in self.nutrition_db.items():
            food_def = get_food_by_id(canonical_id)
            names = [record.name, canonical_id]
            if food_def:
                names.extend([food_def.english_name, food_def.hindi_name] + list(food_def.aliases))
            score = self._score_text_similarity(query, names)
            if score > 0.40:
                results.append(
                    RAGSearchResult(
                        canonical_id=canonical_id,
                        dish_name=record.name,
                        level="level_3_nutrition",
                        score=round(score, 3),
                        data={
                            "ifct_code": record.ifct_code,
                            "source": record.source,
                            "source_version": record.source_version,
                            "basis": record.verification_status,
                            "per_100g": {
                                "calories_kcal": record.calories_kcal,
                                "protein_g": record.protein_g,
                                "carbohydrates_g": record.carbohydrates_g,
                                "fat_g": record.fat_g,
                                "fiber_g": record.fiber_g,
                            },
                            "notes": list(record.notes),
                        },
                    )
                )
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def retrieve_level_4_knowledge(self, query: str, top_k: int = 3) -> List[RAGSearchResult]:
        """Level 4: Cultural context, glycemic index notes, allergen warnings, healthy swaps."""
        results = []
        for canonical_id, info in self.knowledge_db.items():
            food_def = get_food_by_id(canonical_id)
            names = [canonical_id]
            if food_def:
                names.extend([food_def.english_name, food_def.hindi_name] + list(food_def.aliases))
            score = self._score_text_similarity(query, names)
            if score > 0.40:
                results.append(
                    RAGSearchResult(
                        canonical_id=canonical_id,
                        dish_name=food_def.english_name if food_def else canonical_id,
                        level="level_4_knowledge",
                        score=round(score, 3),
                        data=info,
                    )
                )
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def query_all_levels(self, query: str, top_k: int = 2) -> List[RAGSearchResult]:
        """Unified multi-level retrieval."""
        combined: List[RAGSearchResult] = []
        combined.extend(self.retrieve_level_1_identity(query, top_k=top_k))
        combined.extend(self.retrieve_level_2_recipe(query, top_k=top_k))
        combined.extend(self.retrieve_level_3_nutrition(query, top_k=top_k))
        combined.extend(self.retrieve_level_4_knowledge(query, top_k=top_k))
        return combined

    def evaluate_retrieval(
        self,
        benchmark_path: Optional[Union[str, Path]] = None,
        test_cases: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Comprehensive evaluation benchmark: Precision@1, Precision@3, Precision@5, Recall@K, and MRR.

        Can evaluate against the versioned data/rag_benchmark_eval.json file.
        """
        cases: List[Dict[str, str]] = []

        if test_cases:
            cases = test_cases
        elif benchmark_path and Path(benchmark_path).exists():
            with open(benchmark_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                cases = data.get("test_cases", [])
        else:
            default_path = Path(__file__).resolve().parent.parent / "data" / "rag_benchmark_eval.json"
            if default_path.exists():
                with open(default_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    cases = data.get("test_cases", [])
            else:
                # Built-in fallback
                cases = [
                    {"query": "chawal", "target_id": "steamed_rice", "type": "alias_regional"},
                    {"query": "butter chicken", "target_id": "butter_chicken", "type": "exact"},
                    {"query": "paneer makhani", "target_id": "paneer_butter_masala", "type": "alias_regional"},
                    {"query": "palak paneer", "target_id": "palak_paneer", "type": "exact"},
                    {"query": "sambhar", "target_id": "sambar", "type": "alias_regional"},
                    {"query": "golgappa", "target_id": "pani_puri", "type": "alias_regional"},
                    {"query": "idli sambar", "target_id": "plain_idli", "type": "alias_regional"},
                    {"query": "poha", "target_id": "kanda_poha", "type": "alias_regional"},
                    {"query": "mutton biryani", "target_id": "mutton_biryani", "type": "exact"},
                ]

        p1_hits = 0
        p3_hits = 0
        p5_hits = 0
        reciprocal_ranks = []
        dcg_3_scores = []
        dcg_5_scores = []
        type_breakdown: Dict[str, Dict[str, int]] = {}

        for item in cases:
            q = item["query"]
            target = item["target_id"]
            q_type = item.get("type", "general")

            if q_type not in type_breakdown:
                type_breakdown[q_type] = {"total": 0, "p1": 0, "p3": 0}
            type_breakdown[q_type]["total"] += 1

            results = self.retrieve_level_1_identity(q, top_k=5)
            retrieved_ids = [r.canonical_id for r in results]

            hit_rank = (retrieved_ids.index(target) + 1) if target in retrieved_ids else None

            if hit_rank == 1:
                p1_hits += 1
                type_breakdown[q_type]["p1"] += 1

            if hit_rank is not None and hit_rank <= 3:
                p3_hits += 1
                type_breakdown[q_type]["p3"] += 1
                dcg_3_scores.append(1.0 / math.log2(hit_rank + 1))
            else:
                dcg_3_scores.append(0.0)

            if hit_rank is not None and hit_rank <= 5:
                p5_hits += 1
                dcg_5_scores.append(1.0 / math.log2(hit_rank + 1))
            else:
                dcg_5_scores.append(0.0)

            if hit_rank is not None:
                reciprocal_ranks.append(1.0 / hit_rank)
            else:
                reciprocal_ranks.append(0.0)

        total = max(len(cases), 1)

        # In single-ground-truth query benchmarks:
        # - Hit Rate@K = Recall@K = (queries where target is in top K) / total
        # - True Precision@K = (queries where target is in top K) / (total * K)
        hit_rate_1 = round(p1_hits / total, 3)
        hit_rate_3 = round(p3_hits / total, 3)
        hit_rate_5 = round(p5_hits / total, 3)

        return {
            "test_cases_count": total,
            "hit_rate_at_1": hit_rate_1,
            "hit_rate_at_3": hit_rate_3,
            "hit_rate_at_5": hit_rate_5,
            "recall_at_1": hit_rate_1,
            "recall_at_3": hit_rate_3,
            "recall_at_5": hit_rate_5,
            # Precision@K aliases maintained for top-k accuracy compatibility
            "precision_at_1": hit_rate_1,
            "precision_at_3": hit_rate_3,
            "precision_at_5": hit_rate_5,
            "strict_precision_at_3": round(p3_hits / (total * 3.0), 3),
            "strict_precision_at_5": round(p5_hits / (total * 5.0), 3),
            "mean_reciprocal_rank_mrr": round(sum(reciprocal_ranks) / total, 3),
            "ndcg_at_3": round(sum(dcg_3_scores) / total, 3),
            "ndcg_at_5": round(sum(dcg_5_scores) / total, 3),
            "by_query_type": type_breakdown,
        }
