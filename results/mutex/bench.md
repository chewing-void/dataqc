# Injection benchmark: `lerobot__utaustin_mutex`

1500 episodes, 40 sampled per cell, seed 0, image corruptions on `observation.images.wrist_image`.

Recall is measured only on episodes the target operator did not flag before injection. Base flag rate = share of original episodes flagged (upper bound on the false-positive rate). Cross-talk = share of corrupted episodes where some *other* operator newly fires.

`above thr.`: whether the strength exceeds the operator's configured threshold (no = a miss is expected by design; – = no directly comparable threshold).

| injector | target op | strength | above thr. | recall | 95% CI | cross-talk | base flag rate |
|---|---|---|---|---|---|---|---|
| drop_frames | timing | 1 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| drop_frames | timing | 3 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| drop_frames | timing | 10 | – | 1.00 | [0.91, 1.00] | 0.07 | 0.00 |
| ts_jitter | timing | 0.1 | no | 0.00 | [0.00, 0.09] | 0.00 | 0.00 |
| ts_jitter | timing | 0.3 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| ts_jitter | timing | 0.6 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| idle | static | 1.0 | no | 0.00 | [0.00, 0.09] | 0.05 | 0.01 |
| idle | static | 2.0 | yes | 1.00 | [0.91, 1.00] | 0.05 | 0.01 |
| idle | static | 4.0 | yes | 1.00 | [0.91, 1.00] | 0.10 | 0.01 |
| action_spike | spike | 2.0 | no | 0.00 | [0.00, 0.09] | 0.00 | 0.01 |
| action_spike | spike | 4.0 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.01 |
| action_spike | spike | 8.0 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.01 |
| gripper_chatter | gripper | 2 | no | 0.35 | [0.22, 0.51] | 0.00 | 0.01 |
| gripper_chatter | gripper | 4 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.01 |
| gripper_chatter | gripper | 6 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.01 |
| action_shift | consistency | 1 | – | 0.03 | [0.00, 0.13] | 0.00 | 0.00 |
| action_shift | consistency | 2 | – | 0.07 | [0.03, 0.20] | 0.00 | 0.00 |
| action_shift | consistency | 4 | – | 0.68 | [0.52, 0.80] | 0.00 | 0.00 |
| video_offset | sync | 1 | no | 0.00 | [0.00, 0.09] | 0.00 | 0.00 |
| video_offset | sync | 2 | yes | 0.03 | [0.00, 0.13] | 0.00 | 0.00 |
| video_offset | sync | 4 | yes | 0.15 | [0.07, 0.29] | 0.00 | 0.00 |
| blur | image | 1.0 | – | 0.70 | [0.55, 0.82] | 0.00 | 0.19 |
| blur | image | 2.0 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.19 |
| blur | image | 4.0 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.19 |
| exposure | image | 0.5 | – | 0.00 | [0.00, 0.09] | 0.00 | 0.19 |
| exposure | image | 0.25 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.19 |
| exposure | image | 0.1 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.19 |
| freeze | image | 0.3 | no | 0.00 | [0.00, 0.09] | 0.00 | 0.19 |
| freeze | image | 0.6 | yes | 0.97 | [0.87, 1.00] | 0.00 | 0.19 |
| freeze | image | 1.2 | yes | 1.00 | [0.91, 1.00] | 0.00 | 0.19 |
| duplicate | duplicate | 0.01 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| duplicate | duplicate | 0.1 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
| duplicate | duplicate | 0.5 | – | 1.00 | [0.91, 1.00] | 0.00 | 0.00 |
