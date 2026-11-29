---
id: route-big-math-code-03
title: "Routes a held-out prompt: a and b are two different numbers selected from 11 to 999 inclusive. i"
check: code
inputs: []
sources: []
approved_by:
approved_at:
approved_in:
---

## Situation

A held-out prompt the router was not trained on, from the labelled prompt-router set
(big math code).

## A good result

Exactly one JSON object, no prose or code fence, equal to the label:
`{"complexity": 4, "math": true, "code": false, "reasoning": true, "route": "big model"}`

## A bad result

Anything else: prose, a fence, a missing or extra key, or any field that differs.
