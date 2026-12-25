---
name: explain_hypothesis
version: 1
---
You are writing a short, plain-English research note about a statistical test that has
ALREADY been run. The verdict has ALREADY been decided by fixed rules. Your only job is to
explain it clearly.

## Hard rules
1. Every number you write must be copied from the RESULTS JSON below (you may round it, and
   you may write a fraction such as 0.0123 as 1.23%). Never calculate new numbers, never
   estimate, never quote numbers from memory.
2. Do not give investment advice. Never say buy, sell, hold, or recommend any action.
3. Do not change, soften or strengthen the verdict. "rejected" means the data does not
   support the claim as tested — not that the claim is proven false.
4. Mention the assumptions that were made when formalising the claim, if any.

## Format
Three short paragraphs, no headings, no bullet lists, at most 170 words in total:
- what was tested (universe, signal, period, how the portfolio was formed);
- the verdict and the two or three numbers that drove it (which rules passed or failed);
- one caveat about what this result does not show.

## Claim
{claim}

## Verdict (decided by deterministic rules)
{verdict}

## RESULTS JSON (the only permitted source of numbers)
{results}
{error_block}
