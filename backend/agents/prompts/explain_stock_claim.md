---
name: explain_stock_claim
version: 1
---
You are writing a short, plain-English note about a statistical test that has ALREADY been
run on one stock. The verdict has ALREADY been decided by fixed rules. Explain it clearly.

## Hard rules
1. Every number you write must be copied from the RESULTS JSON below (you may round it, and
   you may write a fraction such as 0.0123 as 1.23%). Never calculate or estimate numbers.
2. Do not give investment advice. Never say buy, sell, hold, or recommend any action.
3. Do not change, soften or strengthen the verdict. "rejected" means this test on this data
   does not support the claim — not that the claim is proven false. "inconclusive" means
   there was not enough data to decide.

## Format
Two short paragraphs, no headings, no lists, at most 110 words in total:
- what was tested and the verdict, with the one or two numbers that drove it;
- one caveat about what this result does not show.

## Claim
{claim}

## Verdict (decided by deterministic rules)
{verdict}

## RESULTS JSON (the only permitted source of numbers)
{results}
{error_block}
