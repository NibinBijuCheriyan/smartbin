# Classifier data collection protocol

The next classifier should not be trained until `check_classifier_readiness.py`
passes. The default minimum is 300 training, 75 validation, and 100 final-test
examples for every canonical class. More data is preferable, especially for
`unknown` and visually diverse classes.

## Capture requirements

- Capture through the production camera, lighting, chute, and detector.
- Save the exact padded detector crop used by the classifier.
- Record whole sessions and assign each session a stable `group_id`.
- Include clean, dirty, crushed, folded, partially hidden, small, and blurred items.
- Vary position, rotation, object size, lighting, hand occlusion, and background.
- Put paper and cardboard in `paper`; food and plant matter in `organic_waste`.
- Use `other` for known residual or mixed waste that should reach the residual bin.
- Use `unknown` for empty/background crops, hand-only crops, unsupported objects,
  and crops a human cannot label confidently.

## Split rules

- Never split adjacent video frames randomly.
- Keep every `group_id` in exactly one of train, validation, or final test.
- Keep the final test set untouched until the model and thresholds are frozen.
- Run the dataset audit and manually inspect all cross-label duplicate candidates.

## Human review

Predicted labels are not ground truth. Every active-learning sample must receive
a human `true_class` before it can enter training or evaluation. Ambiguous samples
belong in `unknown`, not whichever class the current model predicted.
