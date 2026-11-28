# Injection benchmark: `lerobot__berkeley_cable_routing`

1647 episodes, 40 sampled per cell, seed 0, image corruptions on `observation.images.wrist225_image`.

Recall is measured only on episodes the target operator did not flag before injection. Base flag rate = share of original episodes flagged (upper bound on the false-positive rate). Cross-talk = share of corrupted episodes where some *other* operator newly fires.

`above thr.`: whether the strength exceeds the operator's configured threshold (no = a miss is expected by design; – = no directly comparable threshold).

| injector | target op | strength | above thr. | recall | 95% CI | cross-talk | base flag rate |
|---|---|---|---|---|---|---|---|
| drop_frames | timing | 1 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| drop_frames | timing | 3 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| drop_frames | timing | 10 | – | 1.00 | [0.91, 1.00] | 0.03 | 0.00 |
| ts_jitter | timing | 0.1 | no | 0.00 | [0.00, 0.09] | 0.00 | 0.00 |
| ts_jitter | timing | 0.3 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| ts_jitter | timing | 0.6 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| idle | static | 1.0 | no | 0.00 | [0.00, 0.09] | 0.00 | 0.00 |
| idle | static | 2.0 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| idle | static | 4.0 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| action_spike | spike | 2.0 | no | 0.00 | [0.00, 0.09] | 0.03 | 0.00 |
| action_spike | spike | 4.0 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| action_spike | spike | 8.0 | yes | 0.97 | [0.87, 1.00] | 0.20 | 0.00 |
| action_shift | consistency | 1 | – | 0.12 | [0.06, 0.26] | 0.00 | 0.01 |
| action_shift | consistency | 2 | – | 0.85 | [0.71, 0.93] | 0.00 | 0.01 |
| action_shift | consistency | 4 | – | 0.82 | [0.68, 0.91] | 0.00 | 0.01 |
| video_offset | sync | 1 | no | 0.40 | [0.26, 0.55] | 0.00 | 0.00 |
| video_offset | sync | 2 | yes | 0.97 | [0.87, 1.00] | 0.00 | 0.00 |
| video_offset | sync | 4 | yes | 0.88 | [0.74, 0.94] | 0.00 | 0.00 |
| blur | image | 1.0 | – | 1.00 | [0.91, 1.00] | 0.03 | 0.00 |
| blur | image | 2.0 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| blur | image | 4.0 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| exposure | image | 0.5 | – | 0.00 | [0.00, 0.09] | 0.00 | 0.00 |
| exposure | image | 0.25 | – | 1.00 | [0.91, 1.00] | 0.03 | 0.00 |
| exposure | image | 0.1 | – | 1.00 | [0.91, 1.00] | 0.03 | 0.00 |
| freeze | image | 0.3 | no | 0.00 | [0.00, 0.09] | 0.03 | 0.00 |
| freeze | image | 0.6 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| freeze | image | 1.2 | yes | 1.00 | [0.91, 1.00] | 0.03 | 0.00 |
| duplicate | duplicate | 0.01 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| duplicate | duplicate | 0.1 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| duplicate | duplicate | 0.5 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
