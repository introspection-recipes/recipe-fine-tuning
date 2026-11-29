---
id: route-big-other-06
title: "Routes a held-out prompt: How can a student improve their calculus skills by applying concepts t"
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
`{"complexity": 3, "math": false, "code": false, "reasoning": true, "route": "big model"}`

## A bad result

Anything else: prose, a fence, a missing or extra key, or any field that differs.
