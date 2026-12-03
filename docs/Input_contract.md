# Model input contracts

Tutorial 5 loads a checkpoint and its companion JSON contract. The contract
binds the ordered genes, coordinate axes, target names and measurement
definitions to that checkpoint's SHA-256 checksum. Inference aligns columns
by name and reuses the saved training scalers and co-projection graph.

| Model kind | Compatible input |
|---|---|
| `user_supervised` | Trained genes and declared measurement/frame definitions |
| `original_source` | Exact verified archived source representation |
| Hidden/unmeasured-target task | Recorded binary RNA and task-specific inputs |

## Original source checkpoint

The original measured-target checkpoint expects 32 genes, three axes
(`ML_new`, `DV_new`, `AP_new`) and 15 ordered targets. Its archived arrays,
training scalers and source replay are verified. Three upstream definitions
still require source evidence before new external assays can be authorized:

| Definition | Required evidence |
|---|---|
| Expression | Original raw measurement and processing/normalization recipe |
| Coordinates | Physical axes, units/origin and physical/CCF-to-model transform |
| Target side | Original I/C hemisphere and any bilateral recoding convention |

CCF coordinates or similar numeric ranges do not specify the missing transform.
A caller flag cannot replace the missing source evidence. The exact source
fingerprint enables the released replay; external inputs receive the unresolved
compatibility report.

Audited reference tables provide [gene definitions](../release/deployment/original_gene_reference.csv),
[coordinate provenance](../release/deployment/original_coordinate_reference.csv)
and [target definitions](../release/deployment/original_target_reference.csv).

## User-trained and task models

Tutorial 6 exports `best_checkpoint.pt` and `input_contract.json` together in
its run directory. New cohorts use the trained panel and declared coordinate
frame. Technical compatibility is checked separately from biological evaluation.
The exact folder schema, h5ad import and split setup are in
[User-data formats](User_data.md).

The unmeasured-target head in Tutorial 4 reads 32 binary RNA detection features.
Joint training shares the RNA representation with a spatial auxiliary branch;
coordinates do not enter that hidden-target head. Its historical task checkpoint
is loaded by the task adapter rather than the main format-2 model loader.
