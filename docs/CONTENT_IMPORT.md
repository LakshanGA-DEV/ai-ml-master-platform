# Lesson import format · version 1

Add your own lessons by exporting a UTF-8 JSON file and importing it in Settings and Backups → Academy content. The topic list is data/curriculum_400.csv. Join to its topic_id column, preserving case and leading zeros. This interface imports content without recording study, attempts, completion or project work.

| Field | Contract |
|---|---|
| format | Exact string mastery-academy/1. |
| package | Stable lowercase publisher/package identifier of 1–80 characters. Start with an ASCII letter or digit, then use lowercase letters, digits, dots or hyphens. |
| version | Positive integer. Versions are immutable, monotonically increasing snapshots for one package. |
| resources | 1–10,000 entries, unique id per package version. Each entry requires exactly id, topic, kind, title and body as non-empty strings. Each string accepts at most 100,000 characters. The HTTP request limit is 32 MiB. |
| kind | lesson, assessment, coding-lab or capstone. |
| body | Plain text, including code or Markdown source. The viewer escapes it and preserves line breaks. There is no code execution, remote asset fetch, embedded HTML or automatic grading. |

Minimal parser fixture follows. Replace the fixture text with the separately authored content.

~~~json
{
  "format": "mastery-academy/1",
  "package": "mastery.academy",
  "version": 1,
  "resources": [
    {
      "id": "stable-resource-001",
      "topic": "M001",
      "kind": "lesson",
      "title": "Integration fixture",
      "body": "Placeholder for publisher-supplied text."
    }
  ]
}
~~~

A successful import exposes the newest version on each matching topic page. Old package versions stay in the portable export. Publishing a new full snapshot can remove items from the active view by omitting them. Use stable resource IDs across edits. One resource targets one topic. To cross-list, publish explicit distinct entries. Separate bundles can use distinct package identifiers.

An identical version replay succeeds without duplicates. Different content reusing a version, unknown topic IDs, duplicate resource IDs, malformed resource fields or unsupported kinds reject the entire batch. A rejected package creates no partial content or personal activity. For an integration test, import the fixture, change its title with the same version and verify the conflict, then advance the version and verify the update on M001. Record an actual learner assessment separately in Assessments.

For a local integration client, GET /api/state returns the current token for the running loopback origin. POST the manifest directly to /api/academy with JSON content type, that exact Origin, X-CSRF-Token, and a fresh Idempotency-Key of 8–80 ASCII alphanumeric or hyphen characters. Retry a lost response with the same key and identical content. Normal end users can perform the entire import in Settings.

Machine-readable files are content-import.schema.json and content-import.example.json. The database checks cross-entry ID uniqueness and catalog membership in addition to the schema. For large curricula, choose stable package IDs per track so each independently versioned snapshot stays within the request limit.
