# Paper results

Generated from saved judgments and measurements. Full measures task pass rate; Mini measures sample pass rate.

## Full / Main

A Full task passes when at least three of its five samples explicitly pass.

| Model | Passes | Rate % | Perception (18) | Tracking (28) | Geometry (21) | View (12) | Restoration (31) | Editing (16) | Future (16) | Reasoning (17) | Cross-modal (11) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Omni-Reason-1 | 101/170 | 59.4 | 50.0 | 35.7 | 85.7 | 33.3 | 96.8 | 68.8 | 31.2 | 29.4 | 81.8 |
| LTX-2.3 Base | 1/170 | 0.6 | 0.0 | 0.0 | 0.0 | 0.0 | 3.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| MiniMax H3 | 19/170 | 11.2 | 5.6 | 3.6 | 9.5 | 0.0 | 12.9 | 25.0 | 25.0 | 0.0 | 27.3 |
| Cosmos3 Super | 11/170 | 6.5 | 0.0 | 3.6 | 0.0 | 0.0 | 16.1 | 6.2 | 25.0 | 0.0 | 0.0 |
| HY-OmniWeaving | 7/170 | 4.1 | 0.0 | 0.0 | 0.0 | 0.0 | 3.2 | 37.5 | 0.0 | 0.0 | 0.0 |
| Cosmos3 Nano | 7/170 | 4.1 | 0.0 | 3.6 | 0.0 | 0.0 | 12.9 | 6.2 | 6.2 | 0.0 | 0.0 |
| Wan VACE 14B | 6/170 | 3.5 | 5.6 | 0.0 | 0.0 | 0.0 | 3.2 | 6.2 | 18.8 | 0.0 | 0.0 |
| LTX-2.3 Dev | 4/170 | 2.4 | 0.0 | 3.6 | 0.0 | 0.0 | 3.2 | 0.0 | 12.5 | 0.0 | 0.0 |
| LTX-2.3 Extend | 3/170 | 1.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 6.2 | 12.5 | 0.0 | 0.0 |

Capability columns report pass rates (%); parentheses give task counts (Main) or sample counts (Mini). Scroll horizontally to view the complete table.

## Mini

The paper compares 141 fixed common samples; downloadable Benchmark Mini has 170 samples.

| Model | Passes | Rate % | Perception (15) | Tracking (23) | Geometry (16) | View (10) | Restoration (30) | Editing (10) | Future (14) | Reasoning (13) | Cross-modal (10) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Omni-Reason-1 | 84/141 | 59.6 | 60.0 | 34.8 | 81.2 | 40.0 | 80.0 | 80.0 | 35.7 | 38.5 | 80.0 |
| LTX-2.3 Base | 5/141 | 3.5 | 0.0 | 0.0 | 0.0 | 0.0 | 16.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| MiniMax H3 | 16/141 | 11.3 | 6.7 | 0.0 | 12.5 | 10.0 | 16.7 | 20.0 | 7.1 | 0.0 | 40.0 |
| Cosmos3 Super | 12/141 | 8.5 | 0.0 | 4.3 | 0.0 | 0.0 | 16.7 | 20.0 | 21.4 | 0.0 | 10.0 |
| HY-OmniWeaving | 7/141 | 5.0 | 0.0 | 4.3 | 0.0 | 0.0 | 6.7 | 40.0 | 0.0 | 0.0 | 0.0 |
| Cosmos3 Nano | 10/141 | 7.1 | 0.0 | 4.3 | 0.0 | 0.0 | 10.0 | 30.0 | 21.4 | 0.0 | 0.0 |
| Wan VACE 14B | 4/141 | 2.8 | 6.7 | 0.0 | 0.0 | 0.0 | 3.3 | 10.0 | 7.1 | 0.0 | 0.0 |
| LTX-2.3 Dev | 4/141 | 2.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 20.0 | 7.1 | 7.7 | 0.0 |
| LTX-2.3 Extend | 4/141 | 2.8 | 0.0 | 0.0 | 0.0 | 0.0 | 3.3 | 10.0 | 7.1 | 7.7 | 0.0 |
| Kling O3 Standard | 34/141 | 24.1 | 26.7 | 0.0 | 6.2 | 10.0 | 46.7 | 70.0 | 35.7 | 15.4 | 0.0 |
| Seedance 2.5 | 28/141 | 19.9 | 0.0 | 17.4 | 12.5 | 20.0 | 33.3 | 40.0 | 35.7 | 0.0 | 10.0 |
| Gemini Omni Flash 1.0 | 28/141 | 19.9 | 33.3 | 13.0 | 18.8 | 0.0 | 33.3 | 50.0 | 0.0 | 7.7 | 10.0 |
| Grok Imagine (Extend) | 7/141 | 5.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10.0 | 42.9 | 0.0 | 0.0 |

Capability columns report pass rates (%); parentheses give task counts (Main) or sample counts (Mini). Scroll horizontally to view the complete table.

## Full / Transfer

A Full task passes when at least three of its five samples explicitly pass.

| Model | Passes | Rate % | Generated / source samples |
| --- | ---: | ---: | ---: |
| Omni-Reason-1 | 16/170 | 9.4 | 827/849 |
| LTX-2.3 Base | 2/170 | 1.2 | 827/849 |


Missing, unsupported and unjudged states are preserved. Aggregation does not regenerate videos or rescore them.
Model names refer to the fixed paper configurations; see the experiment guide for the recorded LTX-2.3 Dev/Extend provenance limitations.

LTX-2.3 Base uses the common V2V interface. Dev and Extend each have one Full reasoning task without a determined outcome; only confirmed task passes count.
