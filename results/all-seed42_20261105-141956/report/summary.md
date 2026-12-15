# Results

Model: ~liquid/d1-ultra-latest (hosted, OpenRouter). Seed 42, split custom. The model sees each input column's name and sample values. A field copied from one column is filled when its column set has probability at least 0.4, any other field at least 0.7. Every count is x / y against the ground truth. Column top-1 only checks the column choice; fields right checks that the converted column equals the expected column.

| sample | column top-1 (fields with a source) | fields right (with a source) | has a source, left empty | no source, left empty | all fields right | cells right |
|---|---|---|---|---|---|---|
| a | 21 / 21 | 21 / 21 | 0 / 21 | 9 / 10 | 30 / 31 | 546 / 546 |
| b | 22 / 23 | 19 / 23 | 4 / 23 | 6 / 8 | 25 / 31 | 475 / 575 |
| c | 20 / 22 | 18 / 22 | 4 / 22 | 9 / 9 | 27 / 31 | 342 / 418 |
| d | 16 / 16 | 14 / 16 | 2 / 16 | 12 / 15 | 26 / 31 | 364 / 416 |
| **total** | 79 / 82 | 72 / 82 | 10 / 82 | 36 / 42 | 108 / 124 | 1727 / 1955 |

Fields still wrong:

- a / `insured_address`: no source, but filled; chose `concat(insured_city, ", ", postal_code)`, score 0.75; true sources none
- b / `insured_gender`: no source, but filled; chose `given_name`, score 0.52; true sources none
- b / `claim_age_days`: no source, but filled; chose `days_between(effective_date, posting_date)`, score 0.88; true sources none
- b / `net_claim_payable`: has a source, left empty; chose `requested_payout - excess`, score 0.50; true sources ['requested_payout', 'excess']
- b / `claim_paid_ratio`: has a source, left empty; chose `settled_sum / base_charge`, score 0.42; true sources ['settled_sum', 'base_charge']
- b / `account_number`: has a source, left empty; chose `ledger_ref`, score 0.32; true sources ['ledger_ref']
- b / `total_charge`: has a source, left empty; chose `service_charge + movement_value`, score 0.37; true sources ['movement_value', 'service_charge']
- c / `net_claim_payable`: has a source, left empty; chose `EVT_AMT_REQ - EVT_AMT_SELF`, score 0.54; true sources ['EVT_AMT_REQ', 'EVT_AMT_SELF']
- c / `transaction_amount`: has a source, left empty; chose `MVT_AMT_MAIN`, score 0.28; true sources ['MVT_AMT_MAIN']
- c / `transaction_fee_amount`: has a source, left empty; chose `CHG_LVY_PCT`, score 0.39; true sources ['MVT_AMT_SVC']
- c / `total_charge`: has a source, left empty; chose `MVT_AMT_SVC * (1 + CHG_LVY_PCT)`, score 0.20; true sources ['MVT_AMT_MAIN', 'MVT_AMT_SVC']
- d / `coverage_days`: no source, but filled; chose `days_between(polStDt, premiumReceiptDate)`, score 0.77; true sources none
- d / `gross_premium`: has a source, left empty; chose `CHG_AMT_RAW * (1 + premium_tax_rate)`, score 0.61; true sources ['CHG_AMT_RAW', 'premium_tax_rate']
- d / `claim_paid_ratio`: has a source, left empty; chose `claim_paid_amount / CHG_AMT_RAW`, score 0.30; true sources ['claim_paid_amount', 'CHG_AMT_RAW']
- d / `transaction_date`: no source, but filled; chose `premiumReceiptDate`, score 0.42; true sources none
- d / `total_charge`: no source, but filled; chose `CHG_AMT_RAW + transaction-fee-amount`, score 0.89; true sources none
