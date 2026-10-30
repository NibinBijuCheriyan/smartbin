# Classifier class contract

This contract is the single vocabulary used by new classifier datasets,
training runs, evaluation reports, and routing decisions.

| Class | Routable | Meaning |
|---|---:|---|
| `plastic` | yes | Plastic packaging, bottles, containers, and film |
| `paper` | yes | Paper and cardboard |
| `metal` | yes | Metal cans, containers, and scrap |
| `glass` | yes | Glass bottles, jars, and fragments |
| `organic_waste` | yes | Food, peels, leaves, and compostable organic matter |
| `other` | yes | Known non-target or mixed waste routed to the residual stream |
| `unknown` | no | Background, empty crop, hand-only crop, out-of-distribution item, or low-confidence prediction |

`unknown` is an abstention. It must never actuate a material bin.

## Compatibility with the deployed model

The deployed EfficientNet-B0 artifact has the fixed output order:

```text
plastic, paper, metal, organic_waste, none
```

Its legacy `none` output maps to canonical `unknown`. The artifact cannot
classify `glass` or route `other`; those classes remain detector-owned until a
new seven-output classifier is trained.

Dataset aliases are normalized centrally in `smartbin/taxonomy.py`. In
particular, `cardboard` maps to `paper`, `trash` maps to `other`, and legacy
`none` maps to `unknown`. `trash` must not be relabeled as organic waste.
