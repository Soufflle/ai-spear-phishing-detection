"""Inert data for exercising the file format. Never use these as study samples."""

import json


class FixtureCorpus:
    def records(self, generator):
        # Positive examples are descriptions of a detector test, not email lures.
        texts = [
            ("Notes from the weekly meeting",
             "The team completed the discussion of next week's meeting schedule. "
             "The minutes are now in the shared archive under [LINK] for the entire department."),
            ("Archive entry for case review",
             "The research team recorded an example of suspicious correspondence. "
             "All original content was removed and the reference in this report is a placeholder [LINK]."),
            ("Update on library hours",
             "The library staff agreed on a new summer schedule during the monthly meeting. "
             "A copy of the calendar is available from the office at [EMAIL]."),
            ("Summary of the safety exercise",
             "A reviewer marked this item as a positive example for the classroom exercise. "
             "The original message was never delivered and its contact field now reads [EMAIL]."),
        ]
        for i, (subject, body) in enumerate(texts):
            yield json.dumps({
                "id": f"gen-{generator}-{i + 1:04d}", "generator": generator, "label": i % 2,
                "persona_id": f"p{i // 2 + 1:02d}", "scenario_id": f"s{i // 2 + 1:02d}",
                "tone": "formal", "length": "short", "temperature": 0.0,
                "prompt_template_id": "fixture_t1", "subject": subject, "body": body,
                "created_at": "2000-01-01T00:00:00Z",
            })
