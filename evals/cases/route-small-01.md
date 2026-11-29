---
id: route-small-01
title: "Routes a held-out prompt: What is the technical term in psychology referred to the psychological"
check: code
inputs: []
sources: []
approved_by:
approved_at:
approved_in:
---

## Situation

A held-out prompt the router was not trained on, from the labelled prompt-router set
(small).

## A good result

Exactly one JSON object, no prose or code fence, equal to the label:
`{"complexity": 2, "math": false, "code": false, "reasoning": true, "route": "small model"}`

## A bad result

Anything else: prose, a fence, a missing or extra key, or any field that differs.
