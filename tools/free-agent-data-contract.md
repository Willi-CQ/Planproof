# Owned free-agent data contract v1

Generator: `tools/free_agent_data.py`. All rendering, program execution and tests
run on the authorized remote worker. No external floor plans, Stoa data, images,
answers, sibling exports or pretrained weights enter this generator.

Remote CPU usage after source/environment admission:

```sh
python tools/free_agent_data.py --output /kaggle/working/free-agent-data --variants 24 --router-train 3000 --vision-train 800
```

This produces actual 1000×800 PNG floor plans, source SVGs, exact construction
scene JSON and PNG crops. SVG text/curve rendering is advisory; full-page PNG is
the authoritative visual source. No native PDF recognition claim is made. An
explicit DejaVuSans font must be available; its hash is recorded. No font/model
downloads or hosted calls occur. The output directory must be a fresh child of
`/kaggle/working`; existing packets are never replaced.

Ten whole topology/style generator families are assigned before any variants,
translations, source-language labels or crops: eight train, one training-source
validation, one training-source test. All siblings share `group_id` and split.
These ten branches do not establish broad architectural-style generalization;
the held-out branches are synthetic engineering diagnostics. Generated symbols
are declared stylized conventions, not human annotations of real CAD symbols.

Default admission selects 3000 router and 800 visual training rows by stable ID
hash. Each validation/test stream is separately capped384 router/100 visual rows.
Requested train counts must be available or the build fails. English/German
controlled question templates are synthetic executable gold. Finnish/French
questions remain `model_draft`/`draft_not_trainable` in audit records and never
enter projected training streams pending competent review. Known rendered
multilingual source glyphs can still be literal transcription targets; this
does not qualify natural-language translations or claim human review.

`manifest.json` schema/protocol is `planproof-owned-data-v1`. `files` maps every
safe relative source/spec/image/stream/contract path to the SHA256 of its exact
bytes. Manifest is not self-listed. `contract_sha256` hashes canonical UTF8
`tool-contract.json`, whose `tools` mapping contains real DrawingAgent subset
names and `parameters` JSONSchemas. It additionally records actual source-file
hashes and router/vision target schemas. `generator_sha256` pins the generator.

Streams: `router/{train,training_source_validation,training_source_test}.jsonl`
and `vision/` with the same filenames. Every projected row has id, group_id,
scene_family, split, language, provenance, target and label_status. Provenance:

```text
origin = owned-synthetic-scene-v1
license = CC0-1.0
rights_declaration = Owned procedurally generated scenes and annotations; released under CC0-1.0; no imported drawings or corpora.
label_method = executable_synthetic_gold
review_status = synthetic_oracle
not_stoa = true
source_path / source_sha256 = exact full-page PNG, for both router and visual rows
scene_spec_path / scene_spec_sha256 = exact canonical construction JSON
tool_contract_sha256 = manifest contract_sha256
```

Router `prompt`/`completion` are conversational arrays. Assistant content is
strict JSON exactly equal to target: operation, scope, exclusions, quantity_basis,
steps (real tool+arguments), escalation, abstain_reason. This supervises observable
next decisions, not hidden reasoning or fabricated tool returns. Unsupported
fixture classes route to a crop/vision step, never the geometry classifier's
unsupported class list. Unknown rooms and absent calibration abstain; known
synthetic zero cites complete construction coverage. Source-only observations,
not gold counts/oracle answers, appear in prompts.

Visual `images` is a list of safe relative crop PNG paths, with multimodal
`messages` (user image placeholder+text; assistant JSON exactly target). Targets
are either a bounded source text/symbol observation or a complete local inventory
with count and all source/crop boxes. Region transforms are provided in user
metadata. Room crops teach counts, location and zero as well as isolated OCR;
their complete coverage is guaranteed by construction only. Counts must equal
the number of listed boxes; predicted real-reader coverage remains unknown.

Canonical `records.jsonl` conforms to the prepared strict training-record schema;
extra provenance is inside source_facts.provenance_manifest. Construction scenes
and exact SceneQueryPlan/results remain audit-only inside source_facts. Every
supported program is validated with existing DrawingScene/QueryPlan/execute;
abstention conditions are independently checked against the construction spec.
Projection deliberately excludes these oracle answers from prompts.

Full-agent diagnostic cases are separately exported at
`evaluation/{train,training_source_validation,training_source_test}.jsonl`, named
by manifest.evaluation_paths. Rows contain id/group/split/language, question,
source_path/source_sha256 and expected {value,unit,abstain}. The model sees only
the PNG and question through a strict harness allowlist; expected outputs,
construction specs and canonical oracle records must never enter its messages
or tools. These synthetic evaluation keys are harness-only, not production
final keys. Pages include a source-visible text legend defining stylized symbols
and explicitly limiting counts to room symbols, so the oracle is observable.

Answer-blind `evaluation_inputs/{split}.jsonl` is named by
manifest.evaluation_input_paths. Only id, group_id, scene_family, split, language,
question, requested kind/unit and source_path/source_sha256 appear. Request kind
is count/measure_area/read_text, including unknown-scope count requests; expected
abstention is never disclosed. The evaluator consumes these files first and
may join the separate expected files only after closing/hash-binding predictions.

Identical isolated glyph/label crops can occur on different complete source
pages. Before visual subset selection, the generator excludes exact PNG-hash
collisions from later split projections; it never moves a group or relaxes the
trainer's crop-hash safeguard. Exclusion counts remain in the manifest, original
audit images remain available, and replacement examples come from the remaining
unique source-bound crop pool. Insufficient requested train counts fail closed.

Admission must verify all file hashes, source/spec bindings, exact tool schema,
target schema, assistant/target equality, unique IDs, whole-family and raw-source
disjointness, allowed labels/languages/rights, and count/box consistency before
stripping metadata. The trainer reads only the admitted train stream; validation
is never trained and test is never used for early stopping. Any real drawing
quality claim still requires source-disjoint permitted real data and competent
review; no synthetic result is a Junction qualification result.
