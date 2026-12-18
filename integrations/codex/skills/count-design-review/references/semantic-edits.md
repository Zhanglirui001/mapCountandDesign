# Semantic correction workflow

Discover live support first; updating this Skill does not upgrade an EXE.
All geometry/semantic operations use preview_corrections and apply_corrections
with fresh evidence, revision guards and receipt verification. Never infer a
connection or continuation simply to make counts match.

- CAB: evidence.cab_segments supplies normalized endpoints and zero-based indices.
  replace_cab_segments replaces the full page list; add_cab_segment adds an evidenced
  connection, delete_cab_segment removes one current index. Indices refer to the evolving
  list in operation order: delete multiple indices from one evidence snapshot in descending
  order before additions, or replace the complete reviewed list. set_node_cab_path supplies
  normalized points from an evidenced Node Row connection or supported Node boundary point
  to its associated semantic Box. Inspect measured lengths and Row order. The entire
  route must lie on existing CAB linework; clear_node_cab_path returns to auto routing.
  Later edits revalidate reviewed routes. Repair linework before specifying a route.
- Cluster/Label-Box: evidence.clusters supplies semantic IDs, bbox and label_bbox.
  replace_lynx_clusters replaces the COMPLETE page list, retaining unchanged IDs.
  Group Boxes under their correct Cluster; include bbox, label, optional label_bbox.
  set_node_box changes a Node's associated_box_id, empty string clears. This is NOT
  ordinary detection reparenting. A Box cannot serve two Nodes. Reassign/clear
  references in the same batch before removing Boxes; inspect resulting CAB paths.
- Continuation: set_continuation_layout accepts reference page/Node, alignment_confirmed=true,
  and parts with source page_number, both MATCHLINE source_label/reference_label,
  directed normalized source_line/reference_line, source_region and tracker_ids.
  Optional cab_segment_indices maps explicit source CAB lines too. Original data stays
  in its original coordinate system; a rotation/uniform-scale/translation is used only
  for calculation. Acquire evidence for ALL source/reference pages. Two known physical
  scales must agree with the transform. Cross-page source Trackers must first be
  explicitly unassigned; never steal another Node's children. Handle duplicate/empty
  source Nodes and OCR references through existing evidence-backed operations.
  Separate complete Trackers stay separate. tracker_pairs may join only verified
  touching/aligned fragments of ONE Tracker across the seam. Check logical counts,
  Rows and paths, especially bounding envelopes after non-orthogonal rotation.
  clear_continuation_layout restores original geometry; unassigned source issues
  reappear. Clear before changing/removing the associated source equipment.
- Context: preview_project_context plus apply_corrections updates existing Project
  Type/EOR using the drawing's project metadata, without reimport. Does not need image evidence or
  an installation direction. Preserves outputs but invalidates reviews/validation;
  metadata correction alone does NOT run a missing LYNX scale/CAB pipeline.

An applied operation is not proof of repair. Inspect published repair_checks,
preview_matches_published and unresolved targets before concluding.
