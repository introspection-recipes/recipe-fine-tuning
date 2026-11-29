---
id: route-big-other-05
title: "Routes a held-out prompt: Identify the base and space group by Miller indices for different kind"
check: code
inputs: []
sources: []
approved_by:
approved_at:
approved_in:
---

## Situation

A held-out prompt the router was not trained on, from the labelled prompt-router set
(big other).

## A good result

Exactly one JSON object, no prose or code fence, equal to the label:
`{"complexity": 4, "math": false, "code": false, "reasoning": true, "route": "big model"}`

## A bad result

Anything else: prose, a fence, a missing or extra key, or any field that differs.
