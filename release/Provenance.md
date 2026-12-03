# Data and code provenance

The public records describe the exact tutorial inputs and maintained source files:

| Record | Purpose |
|---|---|
| `pack_membership.csv` | All 199 input files, archive membership, roles, byte sizes and SHA-256 checksums |
| `archive_manifest.csv` | The nine prepared archives, checksums and public release status |
| `source_manifest.csv` | Current authored repository files and hashes, excluding this self-referential manifest |
| `code_manifest.csv` | The original bundled CoProjNet core snapshot |
| `manuscript_panel_manifest.csv` | The 22 currently selected original drawing groups, entry points and statistical definitions |
| `figure_provenance/` | Source notebook/function hashes, adaptations and scientific conventions |
| `deployment/` | Audited original-model gene, coordinate and target definitions |

Source pointers use portable `manuscript:`, `results:`, `SPIDER-seq:` or `prepared:`
identifiers. They document origins rather than local runtime paths. The full
author path mappings, original metadata and superseded functions remain in local
author records. Source dataset identifiers and experiment/image IDs accompany
the prepared evidence assets; third-party attribution stays with those sources.

The compact figure inputs include true atlas geometry, native morphology layers
and official Allen images. Rendering conventions are described in
[Plotting provenance](../docs/Manuscript_figures.md). Data release and redistribution
review remain pending; no public DOI is assigned here. The MIT code license
does not relicense third-party data.

After reviewing source edits, run `python tools/prepare_release.py --refresh`,
then `--check`. The check never silently accepts changed files. Use `--export`
with a new external directory to verify the exact GitHub source selection.
