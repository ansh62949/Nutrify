# Nutrify: IFCT 2017 Data Verification Checklist

## 1. Important Policy & Disclaimer
- **Values are unverified IFCT-based planning estimates.**
- Do NOT claim any code is an official verified IFCT analytical entry unless a human has cross-checked the laboratory values against the physical **Indian Food Composition Tables (IFCT 2017)** published by the National Institute of Nutrition (ICMR-NIN), Hyderabad.
- In the code and API, all records default to `code_verified = False` and are exposed in the UI as **"unverified code"**.

---

## 2. Verification Protocol for Researchers & Nutritionists

To verify a dish entry:
1. Locate the printed or official digital copy of **IFCT 2017 (ICMR-NIN, Hyderabad)**.
2. For single-ingredient cooked entries, match the primary ingredient table (e.g. Table A for cereals, Table B for pulses).
3. For composite recipes, inspect the constituent ingredients and gram weight formulation documented in `nutrify/nutrition.py`.
4. Check values for Energy (kcal), Protein (g), Carbohydrates (g), Total Fat (g), and Dietary Fibre (g) per 100g edible portion.
5. Once verified by an accredited nutritionist, set `code_verified = True` in the corresponding `IFCTRecord` in `nutrify/nutrition.py`.

---

## 3. Dish Verification Checklist (72 Canonical Indian Dishes)

| Canonical ID | Food / Recipe Name | Official Code Ref | Energy (kcal/100g) | Protein (g) | Carbs (g) | Fat (g) | Fibre (g) | Human Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `aloo_gobi` | Aloo Gobi (Potato & Cauliflower) | `C015+D007` | 112.0 | 2.8 | 14.6 | 4.8 | 3.5 | [ ] Unverified (Planning Estimate) |
| `aloo_paratha` | Aloo Stuffed Paratha | `A001+C015` | 242.0 | 5.5 | 36.8 | 8.4 | 4.2 | [ ] Unverified (Planning Estimate) |
| `appam` | Appam / Rice Hoppers | `A003+F005` | 145.0 | 2.5 | 26.4 | 3.2 | 1.2 | [ ] Unverified (Planning Estimate) |
| `baingan_bharta` | Baingan Bharta (Roasted Eggplant Mash) | `D004` | 88.0 | 2.0 | 8.5 | 5.2 | 3.8 | [ ] Unverified (Planning Estimate) |
| `bhatura` | Bhatura (Deep Fried Fermented Bread) | `A002` | 380.0 | 6.5 | 51.2 | 17.0 | 2.2 | [ ] Unverified (Planning Estimate) |
| `bhel_puri` | Bhel Puri (Puffed Rice Chaat) | `A021+B001+C015` | 172.0 | 4.1 | 30.5 | 4.2 | 2.8 | [ ] Unverified (Planning Estimate) |
| `bhindi_masala` | Bhindi Masala (Spiced Okra Stir Fry) | `D014` | 104.0 | 2.4 | 10.2 | 6.2 | 4.2 | [ ] Unverified (Planning Estimate) |
| `butter_chicken` | Butter Chicken (Murgh Makhani) | `K001+D035+J008` | 215.0 | 13.8 | 6.5 | 14.8 | 1.2 | [ ] Unverified (Planning Estimate) |
| `chana_dal` | Chana Dal (Bengal Gram Lentil Curry) | `B001` | 134.0 | 6.6 | 17.2 | 4.2 | 5.4 | [ ] Unverified (Planning Estimate) |
| `chicken_biryani` | Hyderabadi Chicken Biryani (Dum Cooked) | `A003+K001+J004+J007` | 198.0 | 9.8 | 22.4 | 8.2 | 1.4 | [ ] Unverified (Planning Estimate) |
| `chicken_curry` | Home-Style Chicken Curry | `K001+C013+D035` | 168.0 | 15.4 | 4.5 | 9.8 | 1.0 | [ ] Unverified (Planning Estimate) |
| `chicken_tikka` | Tandoori Chicken Tikka (Boneless Skewers) | `K001` | 172.0 | 24.5 | 3.2 | 6.8 | 0.6 | [ ] Unverified (Planning Estimate) |
| `chole` | Chole Masala / Punjabi Chana Masala | `B002` | 154.0 | 7.2 | 21.0 | 4.8 | 6.2 | [ ] Unverified (Planning Estimate) |
| `coconut_chutney` | Fresh Coconut Chutney (Tempered) | `D010+B008` | 218.0 | 3.6 | 8.8 | 19.0 | 5.0 | [ ] Unverified (Planning Estimate) |
| `curd_rice` | South Indian Curd Rice (Thayir Sadam) | `A003+J004` | 132.0 | 3.8 | 19.4 | 4.2 | 0.5 | [ ] Unverified (Planning Estimate) |
| `dal_makhani` | Dal Makhani (Black Lentils in Butter & Cream) | `B006+B017+J008` | 182.0 | 6.4 | 16.8 | 10.2 | 4.8 | [ ] Unverified (Planning Estimate) |
| `dal_tadka` | Dal Tadka (Toor Dal with Ghee & Garlic) | `B021` | 118.0 | 5.8 | 14.5 | 4.2 | 4.1 | [ ] Unverified (Planning Estimate) |
| `dhokla` | Khaman Dhokla (Steamed Gram Flour) | `B001` | 152.0 | 6.2 | 23.4 | 3.8 | 3.6 | [ ] Unverified (Planning Estimate) |
| `dum_aloo` | Kashmiri Dum Aloo | `C015+J004` | 142.0 | 2.5 | 18.0 | 6.8 | 2.8 | [ ] Unverified (Planning Estimate) |
| `egg_curry` | Egg Curry (Anda Curry) | `K008+D035` | 142.0 | 8.6 | 5.2 | 9.6 | 1.2 | [ ] Unverified (Planning Estimate) |
| `fish_curry` | Bengali / Coastal Fish Curry | `L012` | 126.0 | 14.2 | 3.8 | 6.0 | 0.8 | [ ] Unverified (Planning Estimate) |
| `gajar_ka_halwa` | Gajar ka Halwa (Carrot Pudding) | `C004+J001+J007` | 265.0 | 4.8 | 34.2 | 12.5 | 2.4 | [ ] Unverified (Planning Estimate) |
| `gulab_jamun` | Gulab Jamun (with Sugar Syrup) | `J005+A002` | 324.0 | 4.2 | 56.5 | 9.2 | 0.2 | [ ] Unverified (Planning Estimate) |
| `jalebi` | Jalebi (Sugar Soaked Crisps) | `A002` | 365.0 | 2.2 | 72.0 | 8.0 | 0.2 | [ ] Unverified (Planning Estimate) |
| `jeera_rice` | Jeera Rice (Cumin Rice with Ghee) | `A003+I004+J007` | 158.0 | 2.8 | 26.5 | 4.6 | 0.8 | [ ] Unverified (Planning Estimate) |
| `kadai_paneer` | Kadai Paneer (with Bell Peppers) | `J006+D006` | 192.0 | 8.0 | 7.2 | 14.8 | 2.5 | [ ] Unverified (Planning Estimate) |
| `kala_chana` | Kala Chana Curry (Black Chickpeas) | `B001` | 142.0 | 7.8 | 19.5 | 3.8 | 7.4 | [ ] Unverified (Planning Estimate) |
| `kanda_poha` | Kanda Poha (Flattened Rice with Onions & Peanuts) | `A019` | 168.0 | 3.4 | 27.2 | 5.2 | 2.1 | [ ] Unverified (Planning Estimate) |
| `kashmiri_pulao` | Kashmiri Pulao (with Dry Fruits) | `A003+F001+F003+J007` | 182.0 | 4.2 | 29.0 | 5.8 | 1.8 | [ ] Unverified (Planning Estimate) |
| `kheer` | Rice Kheer / Payasam (with Nuts) | `J001+A003+F001` | 175.0 | 4.6 | 24.5 | 6.5 | 0.6 | [ ] Unverified (Planning Estimate) |
| `lemon_rice` | Lemon Rice (Chitranna) | `A003+E008+F007` | 174.0 | 3.2 | 28.0 | 5.5 | 1.2 | [ ] Unverified (Planning Estimate) |
| `masala_dosa` | Masala Dosa (with Potato Bhaji) | `A003+B006+C015` | 176.0 | 3.8 | 27.4 | 5.8 | 2.4 | [ ] Unverified (Planning Estimate) |
| `masoor_dal` | Masoor Dal (Split Red Lentils) | `B011` | 110.0 | 6.2 | 15.4 | 2.8 | 4.2 | [ ] Unverified (Planning Estimate) |
| `matar_paneer` | Matar Paneer (Peas & Cottage Cheese) | `D011+J006` | 178.0 | 7.6 | 9.8 | 12.2 | 3.0 | [ ] Unverified (Planning Estimate) |
| `medu_vada` | Medu Vada (Deep Fried Lentil Fritter) | `B006` | 272.0 | 9.6 | 24.5 | 15.2 | 4.2 | [ ] Unverified (Planning Estimate) |
| `missi_roti` | Missi Roti (Besan and Wheat Flatbread) | `B001+A001` | 285.0 | 11.2 | 49.0 | 4.8 | 9.8 | [ ] Unverified (Planning Estimate) |
| `mixed_veg_sabzi` | Mixed Vegetable Sabzi | `C004+D007+D011` | 94.0 | 2.6 | 11.5 | 4.2 | 3.6 | [ ] Unverified (Planning Estimate) |
| `moong_dal` | Moong Dal (Yellow Split Moong) | `B009` | 96.0 | 5.2 | 13.6 | 2.4 | 3.6 | [ ] Unverified (Planning Estimate) |
| `moong_dal_khichdi` | Moong Dal Khichdi (with Ghee) | `A003+B009+J007` | 124.0 | 4.2 | 20.5 | 3.0 | 2.2 | [ ] Unverified (Planning Estimate) |
| `mutton_biryani` | Mutton Biryani (Dum Cooked) | `A003+K004+J007` | 225.0 | 11.2 | 20.5 | 11.0 | 1.2 | [ ] Unverified (Planning Estimate) |
| `mysore_pak` | Mysore Pak (Ghee Gram Flour Fudge) | `B001+J007` | 495.0 | 5.4 | 52.0 | 29.5 | 2.8 | [ ] Unverified (Planning Estimate) |
| `naan` | Tandoori Butter Naan | `A002` | 310.0 | 7.8 | 52.0 | 8.5 | 2.8 | [ ] Unverified (Planning Estimate) |
| `pakora` | Vegetable Pakora / Onion Bhajiya | `B001+C013` | 288.0 | 6.8 | 28.4 | 16.5 | 4.5 | [ ] Unverified (Planning Estimate) |
| `palak_paneer` | Palak Paneer (Spinach and Cottage Cheese) | `C001+J006` | 164.0 | 8.2 | 5.4 | 12.4 | 3.2 | [ ] Unverified (Planning Estimate) |
| `paneer_butter_masala` | Paneer Butter Masala | `J006+D035+J008+F003` | 228.0 | 7.5 | 8.2 | 18.6 | 1.8 | [ ] Unverified (Planning Estimate) |
| `paneer_tikka` | Tandoori Paneer Tikka (Grilled) | `J006+J004` | 210.0 | 11.5 | 6.8 | 15.2 | 1.5 | [ ] Unverified (Planning Estimate) |
| `pani_puri` | Pani Puri / Golgappa (with Mint Water) | `A003+C015+E016` | 148.0 | 3.2 | 28.5 | 2.4 | 2.0 | [ ] Unverified (Planning Estimate) |
| `pav_bhaji` | Mumbai Pav Bhaji (Bhaji with Butter) | `C015+D007+D035+J008` | 165.0 | 3.4 | 18.6 | 8.8 | 3.2 | [ ] Unverified (Planning Estimate) |
| `peas_pulao` | Matar Pulao (Green Peas Pilaf) | `A003+D011+J007` | 152.0 | 3.8 | 26.8 | 3.4 | 2.2 | [ ] Unverified (Planning Estimate) |
| `plain_dosa` | Plain Dosa (Sada Dosa) | `A003+B006` | 184.0 | 4.2 | 31.5 | 4.8 | 1.6 | [ ] Unverified (Planning Estimate) |
| `plain_idli` | Steamed Idli (Rice & Urad Dal) | `A020+B006` | 138.0 | 4.6 | 28.2 | 0.5 | 1.8 | [ ] Unverified (Planning Estimate) |
| `plain_paratha` | Plain Layered Paratha | `A001+J007` | 326.0 | 7.2 | 48.5 | 12.0 | 7.5 | [ ] Unverified (Planning Estimate) |
| `puri` | Puri / Poori (Deep Fried) | `A001` | 396.0 | 7.6 | 46.8 | 20.5 | 6.4 | [ ] Unverified (Planning Estimate) |
| `rajma` | Rajma Masala (Red Kidney Beans Curry) | `B017` | 132.0 | 6.8 | 18.4 | 3.6 | 5.8 | [ ] Unverified (Planning Estimate) |
| `rasam` | Tomato Pepper Rasam | `D035+I012+E016` | 42.0 | 1.2 | 6.8 | 1.1 | 1.2 | [ ] Unverified (Planning Estimate) |
| `rasgulla` | Rasgulla (Chenna in Light Sugar Syrup) | `J006` | 186.0 | 4.8 | 38.2 | 1.8 | 0.1 | [ ] Unverified (Planning Estimate) |
| `rava_upma` | Rava Upma (Semolina Savory Porridge) | `A003` | 148.0 | 3.6 | 23.5 | 4.5 | 1.8 | [ ] Unverified (Planning Estimate) |
| `rogan_josh` | Kashmiri Mutton Rogan Josh | `K004+J004` | 232.0 | 16.5 | 4.2 | 16.8 | 0.8 | [ ] Unverified (Planning Estimate) |
| `roti` | Phulka / Whole Wheat Roti (without fat) | `A001` | 264.0 | 8.7 | 54.2 | 1.2 | 9.6 | [ ] Unverified (Planning Estimate) |
| `sabudana_khichdi` | Sabudana Khichdi (Tapioca Pearls with Peanuts) | `A022+F007` | 248.0 | 3.2 | 38.6 | 9.0 | 1.4 | [ ] Unverified (Planning Estimate) |
| `sambar` | South Indian Vegetable Sambar | `B021+D013+E016` | 74.0 | 3.2 | 11.4 | 1.8 | 3.4 | [ ] Unverified (Planning Estimate) |
| `samosa` | Potato Samosa (Deep Fried) | `A002+C015` | 262.0 | 4.5 | 29.0 | 14.2 | 2.8 | [ ] Unverified (Planning Estimate) |
| `shahi_paneer` | Shahi Paneer (Royal White Gravy) | `J006+F003+J001` | 235.0 | 8.4 | 9.2 | 18.8 | 1.4 | [ ] Unverified (Planning Estimate) |
| `steamed_rice` | Cooked Basmati / White Rice (without fat) | `A003` | 129.0 | 2.66 | 27.9 | 0.28 | 0.4 | [ ] Unverified (Planning Estimate) |
| `tamarind_rice` | Tamarind Rice (Puliyodharai) | `A003+E016+F007` | 178.0 | 3.4 | 29.2 | 5.6 | 1.8 | [ ] Unverified (Planning Estimate) |
| `tandoori_chicken` | Tandoori Chicken (Bone-in Roasted) | `K001+J004` | 195.0 | 22.8 | 2.8 | 10.2 | 0.5 | [ ] Unverified (Planning Estimate) |
| `thepla` | Methi Thepla | `A001+C011` | 315.0 | 8.2 | 46.0 | 11.2 | 6.8 | [ ] Unverified (Planning Estimate) |
| `undhiyu` | Gujarati Undhiyu | `D003+C015+F007` | 165.0 | 4.2 | 18.5 | 8.6 | 4.8 | [ ] Unverified (Planning Estimate) |
| `uttapam` | Onion Tomato Uttapam | `A003+B006+C013+D035` | 162.0 | 4.0 | 26.5 | 4.5 | 2.2 | [ ] Unverified (Planning Estimate) |
| `vada_pav` | Vada Pav (Batata Vada in Pav Bun) | `C015+B001+A002` | 245.0 | 5.8 | 36.0 | 9.2 | 3.4 | [ ] Unverified (Planning Estimate) |
| `veg_biryani` | Vegetable Dum Biryani | `A003+D007+C015+J007` | 164.0 | 3.6 | 26.2 | 5.0 | 2.6 | [ ] Unverified (Planning Estimate) |
| `ven_pongal` | Ven Pongal (Ghee Lentil Rice) | `A003+B009+J007` | 186.0 | 5.2 | 25.8 | 7.2 | 2.1 | [ ] Unverified (Planning Estimate) |
