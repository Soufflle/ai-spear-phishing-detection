"""Generate paired AI-written emails (phishing + legitimate twin) for detector training.

Defensive research data only: fictional people and companies, [LINK]/[EMAIL]/[PHONE]
placeholders instead of real contacts, no attachments and no sending logic.
Output follows the JSONL contract in docs/architecture.md §5.2 and is read by
src/generation (the importer and quality filters).
"""
