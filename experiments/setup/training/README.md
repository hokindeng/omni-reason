# Original model training records

**“Inspect the original training configuration and lineage that produced the released model.”**

For new training runs, use [training/](../../../training/README.md).

This directory preserves the five original configuration/lineage files and
21 training lifecycle files. Names containing dates identify the original run;
they are not files that a new user must select or edit to run the model.

- `configs/`: original training parameters, continuation transform, scheduling
  policy, runtime identity and parent lineage.
- `trainbase/`: source helpers used for the original training lifecycle.

These are source records, not a runnable reproduction bundle. Their relative
layout reflects the original workspace. Encoded training inputs, the exact
sampled training manifest and optimizer/RNG state are not distributed here.
The released data corpus is a separate resource.

For current inference, follow the [model tutorial](../../../model/README.md).
The component model loads its conditioning, packing and sampling configuration
with the weights. It does not depend on these training records.

For new fine-tuning, use the [training module](../../../training/README.md).
That directory maintains the portable implementation and its user workflow;
the source here is a frozen record of the original experiment.
