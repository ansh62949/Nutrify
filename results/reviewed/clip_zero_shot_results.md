# CLIP zero-shot on 561 title-labeled thumbnails (34 dishes, 72 candidates)

Model `openai/clip-vit-large-patch14`, run 2026-12-02. Labels are keyword-derived from recipe titles and not human-verified.

| Metric | Value |
|---|---|
| recall@1 | 0.520 (95% CI 0.480-0.563) |
| recall@3 | 0.765 |
| recall@5 | 0.845 |
| macro recall@1 | 0.530 |
| chance recall@1 | 0.014 |

## Most common confusions

| True | Predicted | Count |
|---|---|---|
| pakora | medu_vada | 13 |
| chole | kala_chana | 10 |
| rasam | sambar | 7 |
| rava_upma | kanda_poha | 6 |
| moong_dal | dal_tadka | 6 |
| kheer | rava_upma | 6 |
| dal_tadka | masoor_dal | 5 |
| puri | thepla | 5 |
| aloo_paratha | thepla | 4 |
| sambar | rasam | 4 |
| puri | bhatura | 4 |
| plain_idli | undhiyu | 4 |
| uttapam | thepla | 3 |
| rava_upma | sabudana_khichdi | 3 |
| dhokla | thepla | 3 |

## Per class

| Dish | n | recall@1 | recall@5 |
|---|---|---|---|
| aloo_gobi | 7 | 0.86 | 1.00 |
| aloo_paratha | 6 | 0.17 | 0.83 |
| appam | 9 | 0.67 | 0.89 |
| bhindi_masala | 8 | 0.75 | 1.00 |
| chana_dal | 13 | 0.15 | 0.54 |
| chicken_biryani | 5 | 1.00 | 1.00 |
| chicken_curry | 19 | 0.74 | 1.00 |
| chole | 19 | 0.42 | 1.00 |
| coconut_chutney | 8 | 0.75 | 1.00 |
| curd_rice | 5 | 0.00 | 1.00 |
| dal_tadka | 7 | 0.14 | 1.00 |
| dhokla | 15 | 0.53 | 0.80 |
| egg_curry | 23 | 0.87 | 1.00 |
| fish_curry | 20 | 0.95 | 1.00 |
| kala_chana | 10 | 0.30 | 0.90 |
| kanda_poha | 20 | 0.35 | 0.70 |
| kheer | 39 | 0.64 | 0.95 |
| masoor_dal | 8 | 0.00 | 0.62 |
| matar_paneer | 6 | 0.67 | 0.67 |
| moong_dal | 34 | 0.26 | 0.68 |
| naan | 9 | 0.44 | 0.89 |
| pakora | 31 | 0.39 | 0.90 |
| pani_puri | 6 | 0.83 | 1.00 |
| pav_bhaji | 5 | 0.80 | 1.00 |
| plain_idli | 36 | 0.44 | 0.92 |
| puri | 23 | 0.26 | 0.65 |
| rajma | 12 | 0.58 | 0.83 |
| rasam | 49 | 0.67 | 0.88 |
| rava_upma | 29 | 0.28 | 0.55 |
| sambar | 35 | 0.40 | 0.66 |
| samosa | 20 | 0.85 | 0.90 |
| thepla | 11 | 0.82 | 1.00 |
| uttapam | 9 | 0.44 | 0.89 |
| ven_pongal | 5 | 0.60 | 1.00 |
