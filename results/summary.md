# Results (test split, %)

CLIP zero-shot through the CSP code. Paper: Table 2 of Nayak et al. (ICLR 2023), CLIP ViT-L/14.
Computed from the JSON files in this folder.

| Model | Dataset | World | Feasibility threshold | S | U | HM | AUC | Paper S / U / HM / AUC | Attr. acc. | Obj. acc. |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT-L/14 | MIT-States | closed | -- | 30.5 | 46.1 | 26.2 | 11.11 | 30.2 / 46.0 / 26.1 / 11.0 | 33.4 | 51.3 |
| ViT-L/14 | UT-Zappos | closed | -- | 15.6 | 49.1 | 15.5 | 4.93 | 15.8 / 49.1 / 15.6 / 5.0 | 21.5 | 61.1 |
| ViT-L/14 | C-GQA | closed | -- | 7.4 | 25.3 | 8.7 | 1.42 | 7.5 / 25.0 / 8.6 / 1.4 | 14.0 | 30.2 |
| ViT-L/14 | MIT-States | open | 0.4069 (chosen on validation) | 30.6 | 14.6 | 13.1 | 3.13 | 30.1 / 14.3 / 12.8 / 3.0 | 22.9 | 47.1 |
| ViT-L/14 | UT-Zappos | open | 0.5299 (chosen on validation) | 15.6 | 20.8 | 11.3 | 2.24 | 15.7 / 20.6 / 11.2 / 2.2 | 16.5 | 60.4 |
| ViT-L/14 | C-GQA | open | 0.4994 (listed by CSP authors) | 7.3 | 4.5 | 4.0 | 0.25 | 7.5 / 4.6 / 4.0 / 0.27 | 12.1 | 29.0 |
| ViT-L/14 | C-GQA | open | 0.5553 (chosen on validation) | 7.3 | 3.1 | 3.4 | 0.19 | 7.5 / 4.6 / 4.0 / 0.27 | 13.0 | 29.0 |
| ViT-B/32 | MIT-States | closed | -- | 24.6 | 39.8 | 21.7 | 7.65 | -- | 29.2 | 46.3 |
| ViT-B/32 | UT-Zappos | closed | -- | 9.4 | 42.4 | 10.0 | 2.33 | -- | 21.6 | 50.9 |
| ViT-B/32 | C-GQA | closed | -- | 7.0 | 22.8 | 7.2 | 1.12 | -- | 13.6 | 28.3 |

Open world: pairs whose feasibility score falls below the threshold are removed. The CSP authors list
0.4069 (MIT-States), 0.5299 (UT-Zappos) and 0.4994 (C-GQA); the validation search in the code returns the
first two (to within 3e-6) but 0.5553 for C-GQA. Attribute and object accuracy refer to the top-ranked pair
without calibration.
