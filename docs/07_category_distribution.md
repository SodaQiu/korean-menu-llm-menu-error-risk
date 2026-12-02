# Category-Level Distribution of the Gold, Development, and Evaluation Sets

This table reports, for each of the 24 classification categories, the number of
items in the 5,000-item gold-standard set (`data/goldset_5000.csv`) and its
split into the development set (n = 426) and the held-out evaluation set
(n = 4,574). Counts use the final adjudicated labels (`gold_main_category_final`)
and the final split (`split_final`), and can be reproduced directly from the
released file.

The gold file stores the three low-frequency source categories (western-style
soup, frozen desserts, dairy) under their original names; for classification
they were consolidated into the single *Minority category*
(gold n = 20 = 3 + 11 + 6), which is the mapping applied below.

| Category | Gold n | Development n | Evaluation n |
|---|---|---|---|
| Combination menu | 833 | 52 | 781 |
| Fried | 672 | 43 | 629 |
| Grilled | 420 | 22 | 398 |
| Noodles | 410 | 27 | 383 |
| Rice | 409 | 25 | 384 |
| Foreign cuisine | 404 | 20 | 384 |
| Soups and stews | 338 | 24 | 314 |
| Stir-fried | 270 | 12 | 258 |
| Steamed | 219 | 12 | 207 |
| Side menu | 167 | 16 | 151 |
| Uncooked/raw | 164 | 12 | 152 |
| Braised | 158 | 17 | 141 |
| Other | 116 | 12 | 104 |
| Bakery | 85 | 12 | 73 |
| Dumplings | 69 | 12 | 57 |
| Soup (*guk*) | 61 | 12 | 49 |
| Beverages and tea | 56 | 12 | 44 |
| Pan-fried | 31 | 12 | 19 |
| Porridge | 23 | 12 | 11 |
| Side dishes (*banchan*) | 22 | 12 | 10 |
| Seasoned dishes (*muchim*) | 21 | 12 | 9 |
| Minority category | 20 | 12 | 8 |
| Confectionery | 16 | 12 | 4 |
| Alcoholic beverages | 16 | 12 | 4 |
| **Total** | **5,000** | **426** | **4,574** |

## Consistency checks (all pass on the released files)

- Per category, Gold n = Development n + Evaluation n; totals are
  5,000 = 426 + 4,574.
- Every category has at least 12 development items (minimum required for the
  7-shot sensitivity design).
- The locked demonstrations (`data/locked_5shot_demonstrations.csv`) contain
  exactly 5 items per category (120 in total), all 120 belong to the
  development split (matched by `sample_row_id`), and each demonstration's
  `gold_label` equals the item's final adjudicated label under the
  24-category mapping.
