# Check hand-object interaction labels

Review Input, Target and Reference together for every generated sample.

1. Play Input, Target, and the auxiliary Reference through the complete window.
2. Confirm the left half of Input and Target is the same ego action and timing.
3. Confirm Input Panel has no answer leakage and Target has exactly four warm-
   yellow selections: one object and one status for each anatomical hand.
4. Interpret left/right as the robot's anatomy, not screen position. Trace each
   limb from its shoulder to its hand whenever arms cross; never swap labels at
   a crossing. Both hands may validly select the same object.
5. Confirm each selected object is the object that hand interacts with or
   approaches throughout the labeled window.
6. Mark `GRASPING` only when fingers visibly wrap around or pinch the object or
   handle. Touch, rest, hover, or separation without a formed grasp is
   `NOT GRASPING`.
7. When a status changes, confirm the warm-yellow status selection changes on
   the first visually supported frame. Fail any hidden/ambiguous transition,
   any hand occluded in both synchronized views, or any ambiguous object
   assignment.

The same anatomical-side, object and grasp-status requirements apply when
scaling the task. Exclude ambiguous windows or review them before admission.
Run the included crossed-arm regression fixtures before changing the generator.
