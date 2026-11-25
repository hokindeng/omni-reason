# Task 328 source inputs

## Immutable source

- Dataset: `nvidia/video-to-data-robot-dexterity-task-library-and-dataset`.
- Revision: `2376c2eb477685ac5da47d3b634fbed31c0ccef5`.
- Raw prefix:
  `s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_328_robot_object_contact_slip_correction_data-pipeline/upstream/2376c2eb477685ac5da47d3b634fbed31c0ccef5/`.
- Source inventory:
  `s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_328_robot_object_contact_slip_correction_data-pipeline/_manifests/hf-2376c2eb4776-b864ef835946eb68/SOURCE_INVENTORY.jsonl`.
- Source inventory bytes: `38,463,367`.
- Source inventory SHA-256:
  `b864ef835946eb68b409b0f59e29d289d46ba93351f80babcc69f9d1792ac613`.
- Inventory census: 175,849 objects and 806,411,550,305 bytes.


## Eligible source unit

A unit is one of the 20 synchronized episodes in a source chunk containing all
of `ego_cam`, `front_cam`, and `exo_cam_0` through `exo_cam_3`. Requiring the
complete six-channel set gives a stable Reference choice without silently
changing Full eligibility by camera availability. Source-order enumeration is
`complete_chunk_index * 20 + episode_index`.

The fixed revision has 3,536 complete chunks. Therefore the exact Full
population under this contract is 70,720 units.
Complete source inventories are separate inputs. The source revision and
six-camera admission rule above define the inputs expected by this implementation.
Anatomical left/right follows shoulder-to-hand continuity in synchronized RGB
views, including crossed arms. Ambiguous handedness, object identity or grasp
state must be excluded or visually reviewed. See the [task guide](README.md)
and [visual checks](eval/EVAL.md).
