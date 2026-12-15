# Results

Model: microsoft/microsoft-decision-1.1 (hosted, OpenRouter). Seed 11, split dev. The model sees each input column's name and sample values. Each field description is read as named roles; each role is bound to one column, and code builds the expression. A field is filled when its source is present: p_present at least 0.4 for a copied field or 0.75 for a derived one, and p_none at most 0.5. Every count is x / y against the ground truth. Column top-1 only checks the column choice; fields right checks that the converted column equals the expected column.

Model calls: 237 questions over 4 files, 76,890 tokens, 82 s total.

| sample | column top-1 (fields with a source) | fields right (with a source) | has a source, left empty | no source, left empty | filled right (of filled) | all fields right | cells right |
|---|---|---|---|---|---|---|---|
| a | 14 / 15 | 15 / 15 | 0 / 15 | 16 / 16 | 15 / 15 | 31 / 31 | 255 / 255 |
| b | 22 / 24 | 24 / 24 | 0 / 24 | 7 / 7 | 24 / 24 | 31 / 31 | 720 / 720 |
| c | 13 / 13 | 12 / 13 | 1 / 13 | 17 / 18 | 12 / 13 | 29 / 31 | 180 / 195 |
| d | 20 / 22 | 22 / 22 | 0 / 22 | 9 / 9 | 22 / 22 | 31 / 31 | 572 / 572 |
| **total** | 69 / 74 | 73 / 74 | 1 / 74 | 49 / 50 | 73 / 74 | 122 / 124 | 1727 / 1742 |

Fields still wrong:

- c / `gross_premium`: has a source, left empty; chose `None`, score 0.00; true sources ['CHG_AMT_RAW', 'CHG_LVY_PCT']
- c / `transaction_fee_amount`: no source, but filled; chose `CHG_AMT_RAW`, score 0.72; true sources none
