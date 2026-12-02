# Image to dish to nutrition demo (estimates)

Dish from zero-shot CLIP; nutrition = per-100 g record x typical serving. Portion is NOT estimated from the image.

Random sample of 12 images (seed 0), not hand-picked.

| Title | Label | Predicted | Serving g | kcal | Protein g | Carbs g | Fat g | Fiber g | Match |
|---|---|---|---|---|---|---|---|---|---|
| quinoa foxtail millet rice for dal rasam sambar video recipe | sambar | rava_upma | 180.0 | 266.4 | 6.5 | 42.3 | 8.1 | 3.2 | no |
| schezwan poha | kanda_poha | kanda_poha | 150.0 | 252.0 | 5.1 | 40.8 | 7.8 | 3.1 | yes |
| badam kheer recipe indian spiced almond milk 1 | kheer | kheer | 150.0 | 262.5 | 6.9 | 36.8 | 9.8 | 0.9 | yes |
| mangalore cucumber chana dal subzi recipe | chana_dal | sambar | 180.0 | 133.2 | 5.8 | 20.5 | 3.2 | 6.1 | no |
| vermicelli and oats kheer recipe 1 | kheer | kheer | 150.0 | 262.5 | 6.9 | 36.8 | 9.8 | 0.9 | yes |
| turai moong dal sabzi recipe 8 | moong_dal | moong_dal | 180.0 | 172.8 | 9.4 | 24.5 | 4.3 | 6.5 | yes |
| red chili coconut chutney | coconut_chutney | gajar_ka_halwa | 120.0 | 318.0 | 5.8 | 41.0 | 15.0 | 2.9 | no |
| mukkala pulusu andhra style mixed vegetable sambar | sambar | rasam | 150.0 | 63.0 | 1.8 | 10.2 | 1.6 | 1.8 | no |
| tomato basil chicken curry recipe | chicken_curry | kadai_paneer | 200.0 | 384.0 | 16.0 | 14.4 | 29.6 | 5.0 | no |
| paruppu rasam south indian dal rasam | rasam | rasam | 150.0 | 63.0 | 1.8 | 10.2 | 1.6 | 1.8 | yes |
| kathirikai pitlai south indian puli sambar with brinjal reci | sambar | baingan_bharta | 180.0 | 158.4 | 3.6 | 15.3 | 9.4 | 6.8 | no |
| vegetable rice upma | rava_upma | rava_upma | 180.0 | 266.4 | 6.5 | 42.3 | 8.1 | 3.2 | yes |

## Nutrition error caused by recognition (whole set)

| Nutrient | MAE using CLIP dish | MAE random dish |
|---|---|---|
| calories_kcal | 48.3 | 134.8 |
| protein_g | 1.8 | 8.7 |
| carbohydrates_g | 6.4 | 18.0 |
| fat_g | 2.7 | 8.8 |
| fiber_g | 1.3 | 3.3 |

Calories within 20% of the labeled dish's value: 64.2% of 561 images.
