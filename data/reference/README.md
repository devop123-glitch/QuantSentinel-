# Reference data (hand-curated, committed)

| File | What | Source |
|---|---|---|
| `index_meta.json` | Per-index config: change log, snapshot, **coverage_start** | — |
| `nifty50_changes.csv` | NIFTY 50 additions/removals since 2019-03-29 (effective dates) | NSE Indices press releases; cross-checked against the Wikipedia replacement table |
| `nifty50_constituents.csv` | Snapshot of current constituents (refreshed by ingestion) | niftyindices.com |
| `symbol_aliases.csv` | Old → new NSE symbols, so pre-rename price history can be fetched | NSE circulars |
| `manual_adjustments.csv` | Price factors for events the parser cannot handle (demergers, rights) | Manual, one row per reviewed event |

`effective_date` is the first session on which the change applies: a removed stock is a member
up to the session *before* it, and an added stock from that session onwards.
