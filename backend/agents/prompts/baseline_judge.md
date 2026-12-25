---
name: baseline_judge
version: 1
---
You are an expert in empirical finance. Decide whether the following claim about stock returns
is supported by historical evidence. You have no data and no tools: answer from your own
knowledge.

Reply with a JSON object:
- "verdict": "supported", "rejected" or "inconclusive"
- "confidence": a number between 0 and 1
- "reason": one sentence

## Claim
{claim}
