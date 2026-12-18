# Other-block background region policy in MCP

An unlabeled CBX area without a Box can be background geometry belonging to
another block/page. Missing OCR alone is not ownership evidence. Read the original
drawing's labels, block boundaries, connections and context. Once that establishes
other-block ownership, delete the region and its Tracker detections from this page;
do not assign a guessed name or stitch it into the current block's physical rows.

`get_project_context(stage=2)`, `get_review_evidence` and `repair_checks` expose
`other_block_region_candidates`. Candidates are derived generically, with no PDF,
project, page-number or entity-ID special cases. Recognition itself is unchanged.
The queue identifies placeholder/empty names without an OCR/table reference or
assigned/geometrically contained Box. Recognized CBX/LBD labels in OCR provenance
also protect the region. Ambiguous Tracker containment is flagged for review.
Candidates remain counted and their diagnostics remain visible until corrected.

After checking original evidence, use the existing preview/apply workflow:

```json
{
  "op": "delete_other_block_region",
  "page_number": 34,
  "entity_id": "node-id-from-evidence",
  "other_block_confirmed": true,
  "reason": "Original drawing shows no label or Box; block boundary and adjacent labels establish another block's background area"
}
```

One operation atomically removes the selected Node and all its owned Tracker
detections. The server rejects named Nodes, OCR/table references, Boxes and
ambiguous Tracker ownership. A fresh evidence ID for the page, the current revision
and an evidence-based reason are required. `other_block_confirmed` is the calling
reviewer's assertion from the original drawing, not another user approval prompt.
It does not replace inspecting the original image.

Preview returns `deleted_node_ids` and `deleted_tracker_ids` alongside unchanged
neighbor structures, validation and issue changes. Only apply after reviewing
that scope. Other CBXs, Boxes, source geometry and independent OCR tables remain
unchanged. A full before/after snapshot is saved by the existing audit flow;
result `raw.excluded_other_block_regions_v1` and `repair_checks` retain the removed
IDs, page, normalized source bbox and ownership reason. Published equality checks
also compare these records.

Deletion does not manufacture counts to match a schedule or resolve unrelated
count discrepancies. Restart the application/MCP processes from the updated
source when adopting these interface changes; existing running processes are
not hot-reloaded or restarted by this implementation.
