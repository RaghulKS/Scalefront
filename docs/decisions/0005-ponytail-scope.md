# ADR 0005: Scope discipline

**Status:** accepted

Flat module layout (`src/scalefront/*.py`, ~10 modules) instead of the 12-subpackage tree first
sketched: each subsystem is one file of a few hundred lines, so packages would add import surface
without adding structure. No experiment database, no web dashboard: raw JSON/JSONL files plus a static
HTML report generated from them. No custom kernels: attention uses `F.scaled_dot_product_attention`.
