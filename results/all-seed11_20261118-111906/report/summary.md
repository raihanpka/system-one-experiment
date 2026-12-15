# Results

Model: microsoft/microsoft-decision-1.1 (hosted, OpenRouter). Seed 11, split dev. The model sees each input column's name and sample values. Each field description is read as named roles; each role is bound to one column, and code builds the expression. A field is filled when its source is present: p_present at least 0.4 for a copied field or 0.7 for a derived one, and p_none at most 0.5. Every count is x / y against the ground truth. Column top-1 only checks the column choice; fields right checks that the converted column equals the expected column.

Model calls: 237 questions over 4 files, 69,507 tokens, 98 s total.

| sample | column top-1 (fields with a source) | fields right (with a source) | has a source, left empty | no source, left empty | filled right (of filled) | all fields right | cells right |
|---|---|---|---|---|---|---|---|
| a | 14 / 15 | 14 / 15 | 1 / 15 | 16 / 16 | 14 / 14 | 30 / 31 | 238 / 255 |
| b | 22 / 24 | 16 / 24 | 8 / 24 | 7 / 7 | 16 / 16 | 23 / 31 | 480 / 720 |
| c | 13 / 13 | 10 / 13 | 3 / 13 | 17 / 18 | 10 / 11 | 27 / 31 | 150 / 195 |
| d | 20 / 22 | 22 / 22 | 0 / 22 | 9 / 9 | 22 / 22 | 31 / 31 | 572 / 572 |
| **total** | 69 / 74 | 62 / 74 | 12 / 74 | 49 / 50 | 62 / 63 | 111 / 124 | 1440 / 1742 |

Fields still wrong:

- a / `claim_status`: has a source, left empty; chose `None`, score 0.00; true sources ['claim_status_code']
- b / `postal_code`: has a source, left empty; chose `None`, score 0.00; true sources ['Zip']
- b / `insured_address`: has a source, left empty; chose `None`, score 0.00; true sources ['Town', 'StateRegion', 'Zip']
- b / `net_premium_after_discount`: has a source, left empty; chose `BaseCharge * (1 - RebateRate)`, score 0.70; true sources ['BaseCharge', 'RebateRate']
- b / `claim_number`: has a source, left empty; chose `None`, score 0.00; true sources ['CaseRef']
- b / `net_claim_payable`: has a source, left empty; chose `RequestedPayout - Excess`, score 0.60; true sources ['RequestedPayout', 'Excess']
- b / `claim_status`: has a source, left empty; chose `None`, score 0.00; true sources ['CaseState']
- b / `agent_id`: has a source, left empty; chose `None`, score 0.00; true sources ['BrokerId']
- b / `transaction_date`: has a source, left empty; chose `None`, score 0.00; true sources ['PostingDate']
- c / `gross_premium`: has a source, left empty; chose `None`, score 0.00; true sources ['CHG_AMT_RAW', 'CHG_LVY_PCT']
- c / `claim_status`: has a source, left empty; chose `None`, score 0.00; true sources ['EVT_PHS_CD']
- c / `transaction_date`: has a source, left empty; chose `None`, score 0.00; true sources ['MVT_DT_POST']
- c / `transaction_fee_amount`: no source, but filled; chose `CHG_AMT_RAW`, score 0.57; true sources none
