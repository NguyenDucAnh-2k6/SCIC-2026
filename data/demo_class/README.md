# Class demo dataset

`class_scic_01/` is a deterministic synthetic dataset for the LMS demo. It contains
48 fictional learner IDs, three rounds of answers to the seeded algebra assignment,
and a manifest with file checksums. It contains no real student records.

On API startup, ClassTwin loads `events.jsonl` before replaying locally collected
events from `data/demo_results/learning_events.jsonl`. The roster supplies display
names to `/learn`; the dashboard and simulator reuse the same learner IDs and
mastery values. New answers continue to append to the runtime event log.

Regenerate the bundle with:

```powershell
python scripts/generate_demo_class.py
```

The runtime assignment is seeded by `CourseStore` with the IDs listed in the
manifest (`assignment-algebra-demo` and the three `demo-algebra-*` questions).
