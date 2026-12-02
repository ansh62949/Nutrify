# CLIP zero-shot on 637 title-labeled thumbnails (40 dishes, 72 candidates)

Model `openai/clip-vit-large-patch14`, run 2026-12-02. Labels are keyword-derived from recipe titles and not human-verified.

| Metric | Value |
|---|---|
| recall@1 | 0.498 (95% CI 0.457-0.534) |
| recall@3 | 0.738 |
| recall@5 | 0.815 |
| macro recall@1 | 0.511 |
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
| sambar | rasam | 5 |
| dal_tadka | masoor_dal | 5 |
| puri | thepla | 5 |
| masoor_dal | dal_makhani | 4 |
| aloo_paratha | thepla | 4 |
| puri | bhatura | 4 |
| plain_idli | undhiyu | 4 |
| uttapam | thepla | 3 |
| rava_upma | sabudana_khichdi | 3 |

## Per class

| Dish | n | recall@1 | recall@5 |
|---|---|---|---|
| aloo_gobi | 7 | 0.86 | 1.00 |
| aloo_paratha | 6 | 0.17 | 0.83 |
| appam | 9 | 0.67 | 0.89 |
| bhindi_masala | 10 | 0.80 | 1.00 |
| butter_chicken | 5 | 0.00 | 0.40 |
| chana_dal | 16 | 0.19 | 0.56 |
| chicken_biryani | 5 | 1.00 | 1.00 |
| chicken_curry | 19 | 0.74 | 1.00 |
| chicken_tikka | 6 | 0.17 | 0.83 |
| chole | 20 | 0.40 | 0.95 |
| coconut_chutney | 8 | 0.75 | 1.00 |
| curd_rice | 5 | 0.00 | 1.00 |
| dal_tadka | 7 | 0.14 | 1.00 |
| dhokla | 16 | 0.56 | 0.81 |
| egg_curry | 23 | 0.87 | 1.00 |
| fish_curry | 20 | 0.95 | 1.00 |
| gulab_jamun | 6 | 0.67 | 0.67 |
| kala_chana | 11 | 0.27 | 0.91 |
| kanda_poha | 23 | 0.43 | 0.74 |
| kheer | 39 | 0.64 | 0.95 |
| masala_dosa | 6 | 0.33 | 1.00 |
| masoor_dal | 9 | 0.00 | 0.56 |
| matar_paneer | 6 | 0.67 | 0.67 |
| moong_dal | 40 | 0.23 | 0.57 |
| naan | 10 | 0.50 | 0.90 |
| pakora | 37 | 0.32 | 0.78 |
| paneer_tikka | 7 | 0.43 | 0.43 |
| pani_puri | 6 | 0.83 | 1.00 |
| pav_bhaji | 5 | 0.80 | 1.00 |
| plain_idli | 41 | 0.41 | 0.90 |
| puri | 29 | 0.28 | 0.62 |
| rajma | 12 | 0.58 | 0.83 |
| rasam | 50 | 0.66 | 0.88 |
| rava_upma | 30 | 0.27 | 0.53 |
| sambar | 37 | 0.38 | 0.62 |
| samosa | 20 | 0.85 | 0.90 |
| tamarind_rice | 5 | 0.80 | 1.00 |
| thepla | 11 | 0.82 | 1.00 |
| uttapam | 10 | 0.40 | 0.90 |
| ven_pongal | 5 | 0.60 | 1.00 |
