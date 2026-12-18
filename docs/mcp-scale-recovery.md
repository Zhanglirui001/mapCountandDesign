# Recovering missing page scales through MCP

Inspect the original page with `get_review_evidence`. Use its current evidence ID,
project ID and revision in `preview_corrections`. Two operations are supported:

```json
{"op":"set_page_scale","page_number":1,"feet_per_inch":80.0,"reason":"Original title block states 1 inch = 80 feet"}
```

Supply exactly one of `feet_per_inch` or `feet_per_pixel`. The former uses the
physical PDF page size; it cannot be used for an image without known PDF size.
`feet_per_pixel` refers to the original recognition image, never the displayed
thumbnail or evidence crop. Both values must be finite and positive. Check whether
the PDF was resized before trusting a printed inch-based scale. Calibration applies
to the entire page; mixed-scale details require separate handling.

```json
{"op":"recognize_scale_region","page_number":1,"bbox":[0.70,0.85,0.94,0.93],"reason":"Original graphic scale and printed numbers visible here; YOLO missed the region"}
```

The bbox is normalized full-page xyxy. Include the bar AND its printed numbers.
This bypasses YOLO localization, then uses native PDF crop rendering and the existing
graphic scale fitter/OCR, including tick/number consistency checks. It does not
trust a number read from an unmeasured crop. The current fitter requires at least
three ticks with three visible numerical labels; unreadable or conflicting scales
remain unresolved.

Region operations start a background preview: `preview_corrections` returns
`job_id`. Poll `get_job_status(job_id)` until the job reaches a terminal status.
For a succeeded job, use `get_job_status(job_id, detail="full")` to read the existing
candidate without restarting OCR. `job.preview` contains the usual `preview_id`
and detailed repair checks, plus `page_scales`
and `scale_recognition` diagnostics. Inspect those and the changed CAB lengths,
then call `apply_corrections` with the preview ID, original base revision and a
unique request ID. Nothing is published during OCR or preview. Revision/evidence
changes during OCR reject the result. `cancel_recognition()` takes no arguments and discards the selected window's pending scale
preview; an in-flight OCR request may finish, but cannot publish the discarded result.

One scale operation per page is allowed in a batch. Other semantic corrections
can share the batch. All LYNX INVs on edited pages are remeasured using existing
CAB geometry; explicitly manual fields/Rows are retained. Missing or disconnected
CAB paths remain unresolved. Other pages retain their reviewed data. Preview and
apply archive prior `lynx_provider_unavailable` records with `component="scale"`
and scale-frame coordinate mismatches once the edited page has a validated scale
matching its recognition image dimensions. They leave the active issue list and
remain in `raw.resolved_execution_issues` with their original details and a resolution
reason. Failures on other pages, other providers, evidence-frame mismatches and
missing PDF PPI remain unresolved. For an older result whose scale is already
correct, explicitly submit the same verified scale again to reconcile its stale
scale failures through the normal preview/apply audit flow.

Preview and
apply receipts expose `repair_checks.page_scales` and `repair_checks.cab_nodes`;
the audit retains before/after scales and region-recognition diagnostics. Default
compact feedback omits complex check lists; use the full job preview or its
`details_path` for candidate checks, and the apply receipt's audit file for full
published checks. Older tools without detail support require the saved preview file.

Run the updated application and MCP server to expose these schemas; an already
running packaged executable does not acquire capabilities from a source edit.
Preserve unsaved projects before upgrading/restarting the application.
