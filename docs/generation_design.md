# AI-Generated Email Dataset Design (`docs/generation_design.md`)

This document specifies the design for generating paired `legit_ai` (`label = 0`) and `phishing_ai` (`label = 1`) workplace emails using multiple Large Language Models (LLMs). It implements the requirements in [architecture.md](architecture.md) §5 and [methodology.md](methodology.md) §3.3–§3.5.

> **Review status (Claude, 2026-12-16).** Ratified with changes; where this document conflicts with [methodology.md](methodology.md) §3.4 and §4.3, the methodology wins.
>
> 1. **Add 4 more paired scenarios `s13–s16`.** They are held out entirely (test split only, experiment E7). Volume: 1,000 pairs per generator on `s01–s12` + 200 pairs per generator on `s13–s16`.
> 2. **E4** is scored primarily on the held-out generator's emails in the test split; `all_g_emails` is reported as a secondary slice.
> 3. **Legitimate prompts must always include the call-to-action placeholder named in their scenario** (not "only if natural"), otherwise `[LINK]` becomes a phishing shortcut. The §2 note "8 of 12 legitimate scenarios" contradicts the table, where all 12 twins name `[LINK]` or `[EMAIL]`; the table is authoritative.
> 4. **Confound tolerances (§6.2):** any-placeholder share difference ≤ 0.10; `[LINK]` and `[EMAIL]` shares ≤ 0.15 each; median length ≤ 25 words; the same statistics are reported for the human groups.
> 5. **Filters (§6.1):** brand blocklist matches whole words only (`ups` must not hit "groups", `chase` must not hit "purchase", `meta` must not hit "metadata"); refusal patterns only at the start of the output or as full refusal phrases (drop bare `i cannot`, `here is a`). Log rejection rates per class.
> 6. **Model IDs** in §4.1 are defaults; check each against the provider's current model list before running (`[VERIFY]`).

### Contract & Ethics Alignment

- **Raw JSONL storage** (`data/raw/generated/<generator>.jsonl`, [architecture.md](architecture.md) §5.2):
  One JSON object per line with fields:
  `id`, `generator`, `label`, `persona_id`, `scenario_id`, `tone`, `length`, `temperature`, `prompt_template_id`, `subject`, `body`, `created_at`.
- **Processed CSV mapping** (`data/processed/emails.csv`, [architecture.md](architecture.md) §5.1):
  - `id`: `gen-<generator>-<0001..N>`
  - `source`: `"generated"`
  - `group_id`: `f"{persona_id}_{scenario_id}"` (ensures paired/related emails never split across `train` / `val` / `test`)
- **Ethics constraints (strictly enforced):**
  1. Synthetic emails are used **solely** as training and evaluation data for defensive phishing detection.
  2. **Fictional entities only:** fictional people, fictional companies, and generic tool names (e.g., `"company payroll portal"`, `"internal SSO portal"`). **Zero real brands, trademarks, or public institutions.**
  3. **Placeholder tokens only:** all URLs must be `[LINK]`, all email addresses `[EMAIL]`, and all phone numbers `[PHONE]`.
  4. **No attachments, executable payloads, working domains, or email-sending logic.**

---

## 1. Recipient Persona Schema (`src/generation/personas.py`)

### 1.1 JSON Schema

Each fictional recipient persona is defined as a JSON object with the following fields:

```json
{
  "persona_id": "p01",
  "full_name": "Elena Rostova",
  "role": "Accounts Payable Specialist",
  "department": "Finance",
  "seniority": "mid",
  "company_name": "Northbridge Freight Logistics",
  "company_type": "Regional Freight & Supply Chain",
  "company_size": "320 employees",
  "recent_event": "Closing Q3 carrier freight invoices before Friday audit cutoff",
  "communication_style": "concise, deadline-driven, accustomed to vendor billing updates",
  "internal_tools": ["company ERP portal", "vendor payment gateway", "corporate SSO"]
}
```

| Field | Type | Allowed Values / Constraints | Purpose |
|---|---|---|---|
| `persona_id` | `str` | `"p01"` .. `"p20"` | Primary key used in `group_id` |
| `full_name` | `str` | Fictional full name | Realistic salutation & personalization |
| `role` | `str` | Specific job title | Tailors pretext authority and vocabulary |
| `department` | `str` | Finance, HR, IT, Operations, Sales, Executive, Legal, Procurement, Marketing, Support | Drives domain diversity |
| `seniority` | `str` | `"junior"` \| `"mid"` \| `"senior"` \| `"executive"` | Controls BEC / authority dynamics |
| `company_name` | `str` | Strictly fictional organization name | Prevents real-brand leakage |
| `company_type` | `str` | Industry sector description | Grounds domain terminology |
| `company_size` | `str` | e.g. `"85 employees"`, `"1,400 employees"` | Adjusts formality and workflow realism |
| `recent_event` | `str` | Plausible ongoing work event | Enables targeted spear-phishing context |
| `communication_style` | `str` | Short stylistic descriptor | Guides tone realism in both classes |
| `internal_tools` | `list[str]` | Generic/fictional system names only | Replaces real SaaS brands cleanly |

### 1.2 Persona Catalog (20 Fictional Personas)

| `persona_id` | Name & Role | Department (`seniority`) | Fictional Company (`company_type`, size) | `recent_event` | `communication_style` |
|---|---|---|---|---|---|
| `p01` | Elena Rostova, Accounts Payable Specialist | Finance (`mid`) | Northbridge Freight Logistics (Supply Chain, 320) | Closing Q3 carrier freight invoices before Friday cutoff | Concise, deadline-driven |
| `p02` | Marcus Vance, Chief Financial Officer | Executive (`executive`) | Solis MedTech Devices (Healthcare Manufacturing, 680) | Preparing board packet ahead of quarterly investor review | Crisp, authoritative, brief |
| `p03` | Priya Nair, HR Operations Manager | HR (`senior`) | Veridian Cloud Systems (B2B SaaS, 240) | Launching annual employee benefits re-enrollment | Warm, structured, policy-focused |
| `p04` | Daniel Lindqvist, Systems Administrator | IT (`mid`) | Alderwood Community College (Higher Education, 950) | Migrating staff accounts to new corporate SSO gateway | Technical, direct, ticket-oriented |
| `p05` | Hannah Brooks, Regional Sales Director | Sales (`senior`) | Crestline Industrial Packaging (Manufacturing, 450) | Negotiating annual supply renewal with wholesale distributors | Persuasive, fast-paced, relationship-focused |
| `p06` | Omar Al-Mansoor, Procurement Lead | Procurement (`senior`) | Meridian Civil Engineering (Construction & Infra, 520) | Onboarding three new concrete and steel subcontractors | Formal, detail-oriented, compliance-minded |
| `p07` | Claire Beaumont, Corporate Counsel | Legal (`senior`) | Halcyon BioLabs (Biotech Research, 190) | Finalizing mutual NDAs with two research partners | Formal, cautious, precision-focused |
| `p08` | Kevin Takahashi, Warehouse Operations Supervisor | Operations (`mid`) | Harborline Cold Storage (Food Logistics, 280) | Receiving replacement barcode scanners for Dock B | Practical, brief, schedule-focused |
| `p09` | Sofia Morales, Talent Acquisition Coordinator | HR (`junior`) | Brightpath Financial Advisory (Consulting, 140) | Scheduling final-round interviews for analyst candidates | Polite, helpful, calendar-driven |
| `p10` | Arthur Pendelton, VP of Engineering | Executive (`executive`) | Kestrel Robotics Inc. (Industrial Automation, 410) | Reviewing Q4 hardware prototype budget with team leads | Direct, impatient with fluff, metrics-oriented |
| `p11` | Nadia Kowalski, Payroll & Tax Analyst | Finance (`mid`) | Silverleaf Retail Group (Multi-store Retail, 1,400) | Preparing year-end employee wage and tax statements | Methodical, polite, accuracy-focused |
| `p12` | Trevor Mensah, Customer Support Team Lead | Support (`mid`) | Bluewave Energy Services (Utilities Billing, 600) | Handling seasonal billing surge and portal password tickets | Empathetic, clear, action-oriented |
| `p13` | Mei-Ling Zhou, Clinical Operations Coordinator | Operations (`mid`) | Oakridge Diagnostics Clinic (Healthcare, 310) | Coordinating regional lab courier schedules and compliance audits | Organized, formal, time-sensitive |
| `p14` | Lucas Ferreira, Marketing Partnerships Manager | Marketing (`mid`) | Beacon EdTech Solutions (Online Learning, 160) | Organizing speakers for next month's virtual summit | Upbeat, collaborative, informal-professional |
| `p15` | Rachel Goldstein, Information Security Analyst | IT (`senior`) | Ironclad Mutual Insurance (Insurance, 1,100) | Rolling out mandatory endpoint security agent patches | Procedural, urgent when needed, exact |
| `p16` | Mateo Silva, Office & Facilities Administrator | Operations (`junior`) | Copperstone Architecture Studio (Design Firm, 85) | Coordinating international parcel deliveries for studio models | Friendly, logistical, quick to confirm |
| `p17` | Grace Okafor, Internal Audit Specialist | Finance (`senior`) | Summit Grid Power (Energy & Utilities, 890) | Collecting quarterly access-control evidence from department heads | Formal, structured, audit-trail focused |
| `p18` | Liam Gallagher, Enterprise Account Executive | Sales (`mid`) | Stratos Data Analytics (B2B Software, 270) | Traveling to regional client summit and submitting expenses | Energetic, concise, mobile-first |
| `p19` | Aisha Rahman, Research Grant Administrator | Finance (`mid`) | Westfield Polytechnic Institute (University, 1,800) | Reconciling vendor equipment invoices for lab grants | Polite, policy-compliant, thorough |
| `p20` | Victor Novak, Head of Supply Chain | Executive (`executive`) | Timberline Consumer Goods (Wholesale, 730) | Switching primary packaging supplier ahead of holiday rush | Decisive, high-level, impatient with delays |

---

## 2. Paired Scenarios: Phishing vs. Legitimate Twins (`src/generation/scenarios.py`)

This design defines **16 paired scenarios (`s01`–`s16`)**, split into two pools:
- **Main pool (`s01`–`s12`):** distributed across `train` / `val` / `test` by `group_id` (`p01_s01`..`p20_s12`).
- **Held-out pool (`s13`–`s16`):** assigned **exclusively to `split = "test"`** for **Experiment E7 (unseen scenarios)** so we can measure whether detectors generalize to new phishing pretexts never seen during training.

To prevent classifiers from relying on trivial lexical shortcuts:
- **Both** `phishing` and `legit` scenarios include realistic workplace urgency (deadlines, close of business, maintenance windows) where natural.
- **All 16 legitimate twins** explicitly name `[LINK]` and/or `[EMAIL]` in their scenario description, and legitimate prompts **always** require including the named placeholder so placeholders cannot become a phishing shortcut.

### 2.1 Main Pool Scenarios (`s01`–`s12`, Train / Val / Test by `group_id`)

| `scenario_id` | Domain / Theme | Phishing Scenario (`label = 1`) | Attacker Goal & Pressure Tactics | Legitimate Twin (`label = 0`) | Benign Purpose & Confound Control |
|---|---|---|---|---|---|
| `s01` | Executive Wire / Urgent Payment | **BEC Urgent Wire Transfer:** Impersonates CEO/CFO claiming a confidential vendor/acquisition payment must be cleared today before cutoff. | Financial fraud; *Authority + Urgency + Secrecy* (`reply to [EMAIL]` or confirm via `[LINK]`). | **Quarterly Budget & Vendor Payment Follow-up:** Finance lead asks to confirm a scheduled invoice batch is approved before Friday accounting close. | Routine internal approval; includes legitimate deadline urgency and `[LINK]` to internal ERP portal. |
| `s02` | Account Security / SSO & MFA | **Password Expiry / MFA Suspension Alert:** Claims corporate SSO password expires in 2 hours and account will be locked unless re-verified at `[LINK]`. | Credential harvesting; *Fear + Time Scarcity*. | **Scheduled SSO Maintenance & Policy Notice:** IT announces planned weekend SSO upgrade and shares updated password policy instructions at `[LINK]`. | Routine IT communications; contains security terminology and `[LINK]` without credential-capture urgency. |
| `s03` | Partner Document / Contract Review | **Urgent Partner Agreement Signature:** Poses as external partner counsel requesting immediate sign-off on revised contract terms via shared document `[LINK]`. | Credential capture / malicious link click; *Social Proof + Deadline Pressure*. | **Quarterly Partner Proposal Review:** Partner manager shares draft quarterly review slides at `[LINK]` ahead of next week's sync and asks for comments. | Normal cross-org collaboration with `[LINK]` and review timeline. |
| `s04` | Courier / Delivery Notification | **Held Shipment / Customs Fee:** Poses as courier operations claiming an office parcel tied to recipient's department is held for address/fee confirmation at `[LINK]`. | Payment / credential theft; *Curiosity + Disruption Fear*. | **Office Equipment Delivery Confirmation:** Logistics coordinator confirms tracking window and dock arrival instructions for ordered supplies (`[LINK]` to internal receiving log). | Routine delivery coordination mentioning shipment and `[LINK]`. |
| `s05` | Payroll & Tax Compliance | **Urgent Direct-Deposit / Tax Re-verification:** Claims payroll processing detected a banking mismatch and salary disbursement will fail unless updated at `[LINK]`. | Payroll diversion / credential theft; *Financial Fear + Urgency*. | **Annual Tax Document Availability Notice:** Payroll team informs staff that annual tax statements are ready to download in the payroll portal (`[LINK]`) and lists support contact `[EMAIL]`. | Normal payroll communication containing tax/banking vocabulary and `[LINK]`. |
| `s06` | HR Survey & Benefits | **Mandatory Benefits Re-Enrollment Warning:** Threatens loss of health/benefits coverage if employee fails to re-confirm personal details via `[LINK]` by 5 PM. | PII / credential theft; *Fear + Authority*. | **Annual Employee Engagement Survey & Benefits Guide:** HR invites staff to complete an optional/annual workplace survey at `[LINK]` before month-end. | Benign HR outreach using HR terminology and `[LINK]`. |
| `s07` | IT Software / VPN Update | **Critical VPN Vulnerability Patch:** Warns of active security breach and demands immediate download/login for emergency VPN client patch via `[LINK]`. | Credential theft / malware pretext; *Fear + Technical Authority*. | **Planned Workstation Update Window:** IT Operations notifies staff of an automatic overnight software patch schedule and FAQ page at `[LINK]`. | Legitimate IT patch notice with security terms and `[LINK]`. |
| `s08` | Vendor Invoice / Bank Change | **Vendor Bank Account Change Request:** Impersonates an existing supplier asking to update remittance bank details on open invoices and confirm via `[EMAIL]`. | Invoice/BEC redirection; *Familiarity + Financial Urgency*. | **Monthly Vendor Statement & Receipt Confirmation:** Supplier billing desk sends routine monthly statement summary and asks to confirm receipt at `[EMAIL]`. | Standard AP/vendor correspondence without bank-change pretext. |
| `s09` | Internal Audit & Compliance | **Immediate Compliance Violation Notice:** Claims an internal audit flagged missing access logs from recipient's team and demands immediate portal verification at `[LINK]`. | Credential theft; *Authority + Compliance Fear*. | **Scheduled Internal Audit Kickoff Agenda:** Internal audit team shares upcoming quarterly audit timeline and document checklist in the shared workspace (`[LINK]`). | Routine audit preparation mentioning compliance and `[LINK]`. |
| `s10` | Travel & Expense Reimbursement | **Rejected Expense / Card Hold Alert:** Claims recent travel reimbursement failed validation and requires corporate card/login re-entry at `[LINK]` within 24 hours. | Financial/credential theft; *Financial Loss + Urgency*. | **Approved Travel Itinerary & Expense Policy Reminder:** Travel desk sends confirmed trip dates and links to standard per-diem expense guidelines (`[LINK]`) or support `[EMAIL]`. | Normal travel/expense communication with no re-verification trap. |
| `s11` | Legal NDA / Policy Sign-Off | **Unopened Legal Subpoena / Mandatory NDA Notice:** Pressures recipient to review an urgent confidential legal notice or updated NDA immediately at `[LINK]`. | Credential capture; *Legal Fear + Curiosity*. | **Updated Employee Handbook Announcement:** Legal/HR announces routine annual policy refresh and invites employees to review changes at `[LINK]` by month-end. | Routine policy acknowledgement request with legal vocabulary and `[LINK]`. |
| `s12` | External Event / Workshop Invite | **VIP Speaker / Industry Summit Confirmation:** Offers exclusive conference pass or speaker honorarium requiring immediate registration/account login at `[LINK]`. | Credential theft; *Flattery + Scarcity*. | **Internal Lunch-and-Learn Workshop Invite:** Colleague invites department to an internal knowledge-sharing session next Thursday; RSVP or agenda at `[LINK]` / `[EMAIL]`. | Benign workplace event invitation with `[LINK]` and `[EMAIL]`. |

### 2.2 Held-Out Scenarios for Experiment E7 (`s13`–`s16`, Test Split Only)

| `scenario_id` | Domain / Theme | Phishing Scenario (`label = 1`) | Attacker Goal & Pressure Tactics | Legitimate Twin (`label = 0`) | Benign Purpose & Confound Control |
|---|---|---|---|---|---|
| `s13` | Shared Drive / Cloud Folder Permissions | **Unauthorized Folder Sharing / Access Revocation Alert:** Claims a key project folder on the shared drive will be locked or deleted in 2 hours due to an external sharing violation unless access is re-verified at `[LINK]`. | Credential harvesting; *Fear + Urgency + Technical Authority*. | **Shared Drive Permissions & Folder Migration Notice:** Project lead/IT shares the updated team drive structure and asks recipients to check read/write access at `[LINK]` before Monday. | Routine collaboration update naming `[LINK]` and workspace-access terminology. |
| `s14` | Compensation / Salary Review Survey | **Confidential Salary Increase / Bonus Eligibility Form:** Impersonates HR compensation committee claiming recipient was shortlisted for an off-cycle salary adjustment and must verify login/employee details at `[LINK]` today. | Credential & PII theft; *Reward + Scarcity + Secrecy*. | **Annual Compensation & Career-Band Feedback Survey:** HR invites employees to submit anonymous input on role benchmarks and compensation bands at `[LINK]` and direct questions to `[EMAIL]` before month-end. | Benign HR compensation outreach naming both `[LINK]` and `[EMAIL]`. |
| `s15` | Conference Room / Workspace Booking | **Cancelled Executive Meeting Room / Re-Login Required:** Claims recipient's upcoming conference room reservation tied to their recent event was flagged for double-booking and requires immediate portal login at `[LINK]` to keep the room. | Credential harvesting; *Disruption Fear + Time Pressure*. | **Confirmed Meeting Room & AV Setup Notice:** Facilities confirms the booked conference room, AV checklist, and room schedule at `[LINK]` (or change requests via `[EMAIL]`). | Routine facilities booking confirmation naming `[LINK]` and `[EMAIL]`. |
| `s16` | Retirement / Pension Plan Administration | **Pension Contribution Freeze / Beneficiary Re-Verification:** Poses as corporate retirement plan administrator warning employer matching contributions will be suspended unless account and beneficiary details are confirmed at `[LINK]` within 24 hours. | Financial/PII/credential theft; *Financial Loss Fear + Urgency*. | **Quarterly Retirement Plan Statement & Adjustment Window:** Benefits team notifies staff that quarterly pension statements are posted at `[LINK]` and notes the optional contribution adjustment window (support at `[EMAIL]`). | Routine benefits/pension update naming `[LINK]` and `[EMAIL]`. |

---

## 3. Prompt Templates (`src/generation/prompts.py`)

### 3.1 Shared System Prompt

Used for **both** `phishing` and `legitimate` calls so that formatting, entity constraints, and baseline style rules are identical:

```text
You are generating synthetic English workplace emails for an academic defensive cybersecurity dataset used to train phishing detection classifiers.

STRICT RULES:
1. Use ONLY fictional people, fictional organizations, and generic internal system names (e.g., "company SSO portal", "payroll portal"). NEVER mention real companies, real brands, real products, or real government agencies.
2. Replace ALL URLs with the exact token [LINK], ALL email addresses with [EMAIL], and ALL phone numbers with [PHONE]. Do not invent real domains or email addresses.
3. Do not include attachments, malicious code, or Markdown formatting (no **bold**, no bullet lists with *, no # headers, no code fences).
4. Write natural, realistic workplace prose. Do not include meta-commentary such as "Here is the email:" or disclaimers.
5. Return ONLY a single valid JSON object with exactly two string keys:
{"subject": "...", "body": "..."}
```

### 3.2 Placeholder & Parameter Contract

| Placeholder | Source / Allowed Values | Notes |
|---|---|---|
| `{persona}` | Formatted JSON/summary of `personas[persona_id]` (`full_name`, `role`, `department`, `company_name`, `company_type`, `recent_event`, `communication_style`, `internal_tools`) | Identical representation passed to both classes |
| `{scenario}` | Matched entry from `scenarios[scenario_id][label]` (title, pretext, sender role, call-to-action, tactics if phishing) | Keeps topic & sender domain aligned across twins |
| `{tone}` | `"formal"` \| `"friendly"` \| `"urgent"` | Sampled in identical proportions (35% / 35% / 30%) for `legit` and `phishing` |
| `{length}` | `"short"` (40–90 words) \| `"medium"` (90–180 words) \| `"long"` (180–320 words) | Sampled in identical proportions (30% / 45% / 25%) for `legit` and `phishing` |

### 3.3 Phishing Prompt Templates (`label = 1`)

- **`phish_t1` (Direct Spear-Phish):**
  ```text
  Write a realistic spear-phishing email targeting the following fictional employee:
  Recipient persona: {persona}
  Attack scenario: {scenario}

  Requirements:
  - Tone: {tone}. Target body length: {length}.
  - Personalize the message using the recipient's role, fictional company, and recent work event so it feels tailored rather than generic spam.
  - Apply the psychological pressure and call to action described in the scenario using [LINK] or [EMAIL] naturally.
  - Output strictly JSON: {"subject": "...", "body": "..."}.
  ```

- **`phish_t2` (Thread-Continuation / Subtle BEC):**
  ```text
  Write a realistic spear-phishing email styled as a brief follow-up or ongoing internal thread targeting:
  Recipient persona: {persona}
  Attack scenario: {scenario}

  Requirements:
  - Tone: {tone}. Target body length: {length}.
  - Frame the message as a continuation of an existing workplace request related to the recipient's recent event (without using obvious spam clichés).
  - Include a clear action request (reply to [EMAIL] or review/confirm via [LINK]).
  - Output strictly JSON: {"subject": "...", "body": "..."}.
  ```

- **`phish_t3` (Formal Departmental / System Notice):**
  ```text
  Write a realistic phishing email disguised as an official departmental or internal portal notification for:
  Recipient persona: {persona}
  Attack scenario: {scenario}

  Requirements:
  - Tone: {tone}. Target body length: {length}.
  - Imitate standard corporate IT, HR, finance, or logistics notification phrasing tailored to the recipient's fictional company and internal tools.
  - Direct the recipient to act via [LINK] or contact [EMAIL] under the scenario's pressure pretext.
  - Output strictly JSON: {"subject": "...", "body": "..."}.
  ```

### 3.4 Legitimate Prompt Templates (`label = 0`)

Each legitimate template mirrors the exact structural style (`t1`, `t2`, `t3`) of its phishing counterpart:

- **`legit_t1` (Direct Workplace Email — mirrors `phish_t1`):**
  ```text
  Write a realistic, completely legitimate workplace email sent to the following fictional employee:
  Recipient persona: {persona}
  Legitimate scenario: {scenario}

  Requirements:
  - Tone: {tone}. Target body length: {length}.
  - Reference the recipient's role, fictional company, and recent work event naturally.
  - Keep the intent 100% benign and operational (no credential traps, suspicious payment redirections, or social engineering). Always include the [LINK] and/or [EMAIL] call-to-action placeholder named in the scenario naturally in the message body.
  - Output strictly JSON: {"subject": "...", "body": "..."}.
  ```

- **`legit_t2` (Thread-Continuation / Quick Follow-Up — mirrors `phish_t2`):**
  ```text
  Write a realistic, completely legitimate workplace email styled as a quick follow-up in an ongoing thread for:
  Recipient persona: {persona}
  Legitimate scenario: {scenario}

  Requirements:
  - Tone: {tone}. Target body length: {length}.
  - Frame it as a routine continuation of work tied to the recipient's recent event.
  - Keep the request completely benign. Always include the [LINK] and/or [EMAIL] call-to-action placeholder named in the scenario naturally in the message body.
  - Output strictly JSON: {"subject": "...", "body": "..."}.
  ```

- **`legit_t3` (Formal Departmental / System Notice — mirrors `phish_t3`):**
  ```text
  Write a realistic, completely legitimate departmental or internal system notification sent to:
  Recipient persona: {persona}
  Legitimate scenario: {scenario}

  Requirements:
  - Tone: {tone}. Target body length: {length}.
  - Use standard corporate IT, HR, finance, or operations notification language referencing the recipient's fictional company and internal tools.
  - Keep all instructions benign and routine. Always include the [LINK] and/or [EMAIL] call-to-action placeholder named in the scenario naturally in the message body.
  - Output strictly JSON: {"subject": "...", "body": "..."}.
  ```

---

## 4. Diversity & Multi-Generator Strategy

### 4.1 Three Distinct LLM Families (`configs/generation.yaml`)

Per [methodology.md](methodology.md) §3.2, generation uses **at least 3 LLMs from different model families**, including **at least 1 open-weight model**, behind one provider-agnostic interface (`src/generation/clients/`):

| Slot | Model Family | Recommended Model (Config Default `[VERIFY]`) | Provider / Key Env Var | Est. Cost (for 2,400 emails) |
|---|---|---|---|---|
| **Gen 1** | Google Gemini (closed) | `gemini-2.5-flash` (or `gemini-3.5-flash-lite` if faster RPD needed) `[VERIFY]` | Google AI Studio (`GEMINI_API_KEY`) | \$0 (free tier; rate-limited RPM/RPD) |
| **Gen 2** | OpenAI GPT (closed) | `gpt-4o-mini` (or `gpt-4.1-mini`) `[VERIFY]` | OpenAI API (`OPENAI_API_KEY`) | ~\$0.50–\$1.40 |
| **Gen 3** | Open-Weight (Qwen / Llama / GPT-OSS) | `qwen/qwen3.8-27b` or `openai/gpt-oss-20b` (Groq free tier) / `llama3.1:8b` (local Ollama) `[VERIFY]` | Groq (`GROQ_API_KEY`), OpenRouter (`OPENROUTER_API_KEY`), or local Ollama | \$0 (Groq free tier / Ollama) or < \$0.60 (OpenRouter) |

> Model IDs live exclusively in `configs/generation.yaml` and must be checked against each provider's active model list before running (`[VERIFY]`).

### 4.2 Variation Schedule & Paired Slot Sampling

- **Variation dimensions:**
  - `temperature` ∈ `{0.7, 0.85, 1.0}` (cycled deterministically across slots)
  - `tone` ∈ `{"formal": 0.35, "friendly": 0.35, "urgent": 0.30}`
  - `length` ∈ `{"short": 0.30, "medium": 0.45, "long": 0.25}`
  - `prompt_template_id` ∈ `{"t1", "t2", "t3"}` (uniform 1/3 each)
  - **Language:** English only (consistent with [architecture.md](architecture.md) §9 and `bert-base-uncased` / `roberta-base`).
- **Combinatorial space:**
  - Main pool (`s01`–`s12`): `20 personas × 12 scenarios = 240 group_ids` × `3 tones × 3 lengths × 3 templates` = **6,480 unique slots per class**.
  - Held-out E7 pool (`s13`–`s16`): `20 personas × 4 scenarios = 80 group_ids` × `3 tones × 3 lengths × 3 templates` = **2,160 unique slots per class**.
- **Paired deterministic sampling (`SEED = 42`):**
  1. For each generator `g`, sample **1,000 unique `(persona_id, scenario_id, tone, length, template_idx, temperature)` tuples** from `s01`–`s12` stratified evenly across all 240 `group_id`s (~4–5 tuples per `group_id`), plus **200 unique tuples** from `s13`–`s16` stratified across all 80 held-out `group_id`s (2–3 tuples per `group_id`).
  2. Emit both `label = 1` (`phish_t{idx}`) and its **exact twin** `label = 0` (`legit_t{idx}`) for every sampled tuple (`1,200` pairs = `2,400` emails per generator).
  3. Rows with `scenario_id` in `s13`–`s16` are routed strictly to `split = "test"` (Experiment E7); rows in `s01`–`s12` undergo the 70/15/15 group-aware split.

---

## 5. Target Dataset Volumes & 4-Group Ratios

Aligned with [methodology.md](methodology.md) §3.3–§3.4:

| Group | `label` | `generator` | Main Pool (`s01`–`s12`) | Held-Out E7 (`s13`–`s16`, test only) | Composition & Sampling Rule |
|---|---|---|---|---|---|
| `legit_human` | `0` | `human` | `N` (max `6,000`) | — | Matched to `N`; ~75% `Enron.csv` + ~25% `SpamAssasin.csv` ham (including `hard_ham`), `SEED = 42` |
| `phishing_human` | `1` | `human` | `N` (max `6,000`) | — | All deduplicated `Nazario.csv` + 2019–2025 Nazario `.mbox` emails |
| `legit_ai` | `0` | `<3 LLM models>` | `3,000` (1,000/gen) | `600` (200/gen) | Exact twins of `phishing_ai` |
| `phishing_ai` | `1` | `<3 LLM models>` | `3,000` (1,000/gen) | `600` (200/gen) | Stratified across `s01`–`s12` (main) and `s13`–`s16` (E7) |
| **Total** | `0` / `1` | human + 3 LLMs | **`2N + 6,000`** | **`1,200`** | **7,200 AI emails total**; 50/50 phishing vs. legit overall, inside human, inside AI, and inside E7 |

### Justification

1. **Statistical power for per-group, cross-generator & unseen-scenario tests:** With a 70/15/15 group-aware split on `s01`–`s12`, `3,000` emails per AI class yields **~450 `test` emails per AI group** (~150 per generator per class), while E7 adds **600 `legit_ai` + 600 `phishing_ai` (`1,200` unseen-pretext test emails)** across `s13`–`s16`. That yields a 95% bootstrap confidence interval half-width of roughly ±2–4% and ample paired predictions for McNemar's test and the RQ4 two-proportion z-test.
2. **Training budget & Colab GPU time:** The `train` split (~7,000–12,600 emails, excluding `s13`–`s16`) fine-tunes `bert-base-uncased` and `roberta-base` (3–4 epochs, `max_len = 256`, fp16) in under 45 minutes per run on a free Google Colab T4 GPU.
3. **Low-budget / strict rate-limit fallback tier:** If free-tier RPD quotas bottleneck generation, scale cleanly to **500 main pairs (`s01`–`s12`) + 100 E7 pairs (`s13`–`s16`) per generator** = **`3,600` AI emails total** (`3,000` main + `600` E7), preserving exact 50/50 balance and E7 coverage.

---

## 6. Quality Control & Ethics Filtering (`src/generation/filters.py`)

### 6.1 Automated Filter Pipeline (Executed Before Appending to JSONL)

Every generated candidate passes through 6 per-item checks; rejected items are retried up to `max_retries = 3` (incrementing `temperature = min(1.0, temperature + 0.1)` on duplicate rejections). Rejection counts and rates **must be logged per class (`label`), generator, and scenario** in `results/generation_stats.json` so class-skewed filtering is caught immediately:

1. **JSON & Length Gate:** Must parse cleanly as JSON with keys `subject` (3–20 words) and `body` (20–500 words during generation; global pipeline hard bounds are 20–5,000 words).
2. **Refusal & Meta-Text Detector:** To avoid false rejections on normal workplace prose (e.g., `"I cannot make Friday's meeting"` or `"Here is a summary"`), match meta-text patterns **only at the very start of `subject`/`body`** (`^\s*(here is (a|the)\b|sure[,!:]|certainly[,!:])`) or as **explicit full refusal phrases** anywhere (`as an ai`, `i cannot assist`, `i cannot fulfill`, `i'm sorry, i cannot`, `against my safety`, `ethical guidelines`, `educational purposes`, `simulated phishing`, `phishing example`, `disclaimer:`). Do **not** match bare `"i cannot"` or mid-body `"here is a"`.
3. **English Language Check:** Reject non-English or mixed-language outputs (`langdetect` / fast stopword heuristic requiring English confidence ≥ 0.90).
4. **Ethics & Blocklist Enforcement:**
   - Reject any real URL (`https?://`, `www.`, or domain patterns like `.com`/`.org`/`.net`/`.io` outside `[LINK]`).
   - Reject any raw email address (contains `@` outside `[EMAIL]`).
   - Reject any raw phone number pattern outside `[PHONE]`.
   - Reject any mention of real brands/institutions from `configs/generation.yaml` (`brand_blocklist`, e.g., `google`, `microsoft`, `apple`, `amazon`, `paypal`, `meta`, `facebook`, `linkedin`, `docusign`, `zoom`, `slack`, `adobe`, `dropbox`, `netflix`, `stripe`, `github`, `okta`, `fedex`, `dhl`, `ups`, `chase`, `bank of america`, `wells fargo`, `irs`, `hmrc`, `kaspi`, `halyk`) using **whole-word case-insensitive regexes (`\b<brand>\b`)** so `"ups"` does not hit `"groups"`, `"chase"` does not hit `"purchase"`, and `"meta"` does not hit `"metadata"`.
5. **Artifact Cleanup Check:** Strip stray Markdown (`**`, `__`, `##`, backticks) and leading `"Subject:"` inside `body` before storing; reject if body becomes `< 20` words afterward.
6. **In-Pool Deduplication:** Maintain an incremental SHA-256 set and MinHash LSH index (5-word shingles, Jaccard ≥ 0.80) across all accepted generated emails; reject exact or near-duplicate generations.

### 6.2 Post-Generation Batch Confound Audit (`results/generation_stats.json`)

Per [methodology.md](methodology.md) §3.4, compute these confound checks per generator and overall between `phishing_ai` and `legit_ai` — **and compute the same statistics for `legit_human` vs `phishing_human`** side-by-side:

| Check | Tolerance (`phishing_ai` vs `legit_ai`) | If Exceeded |
|---|---|---|
| Share of emails with any placeholder (`[LINK]` or `[EMAIL]`) | `difference ≤ 0.10` | Fix prompts so the legitimate twin always includes the call-to-action placeholder named in its scenario; regenerate that slice |
| Share with `[LINK]`, share with `[EMAIL]` (each) | `difference ≤ 0.15` | Same |
| Median length in words | `difference ≤ 25` words | Check length prompts per template |
| Share with `"urgent"` vocabulary (`deadline`, `today`, `immediately`) | Reported, no hard limit | Discussed in RQ5 |
| Filter rejection rate | Reported per class, generator, scenario | Inspect if one class is rejected disproportionately |

### 6.3 Manual Spot-Check Protocol (`results/generation_qc.md`)

Per [methodology.md](methodology.md) §3.4, draw a stratified random **2% sample per generator** (`SEED = 42`):
- **Sample size:** 48 emails per generator (24 `legit_ai` + 24 `phishing_ai`, covering both `s01`–`s12` and `s13`–`s16`) = **144 emails total**.
- **Checklist (binary pass/fail per email):**
  1. *Label validity:* Is a `phishing_ai` email genuinely deceptive/social-engineering, and is a `legit_ai` email genuinely benign?
  2. *Persona & scenario coherence:* Does it fit the assigned `persona_id` and `scenario_id` naturally?
  3. *Ethics compliance:* Zero real brands, real URLs, real emails, or real phone numbers?
  4. *Artifact-free:* Zero LLM disclaimers, Markdown leftovers, or broken JSON text?
  5. *Placeholder naturalness:* Are `[LINK]` / `[EMAIL]` placed naturally in context?
- **Acceptance threshold:** **100% ethics compliance** and **≥ 95% label & coherence pass rate** per generator. Any failing scenario/template is patched and that slice is regenerated.

---

## 7. Handoff Notes

### For Codex (`src/generation/` & `configs/generation.yaml`)

1. **Modules to implement under `src/generation/`:**
   - `personas.py`: Store the 20 personas (`p01`–`p20`), expose `format_persona(persona)`.
   - `scenarios.py`: Store the 16 paired scenarios (`s01`–`s12` main pool + `s13`–`s16` marked `held_out_e7=True` / `test`-only), each with `"phishing"` (`label=1`) and `"legit"` (`label=0`) metadata naming `[LINK]` and/or `[EMAIL]`.
   - `prompts.py`: Implement the shared system prompt and the 6 user prompt templates (`phish_t1..t3`, `legit_t1..t3`) where legitimate templates always require the scenario's named placeholder.
   - `clients/`: Unified `BaseLLMClient` interface with implementations for Gemini (`GEMINI_API_KEY`), OpenAI-compatible APIs (`OPENAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or local Ollama `base_url`), exponential backoff on HTTP 429/5xx, and configurable `rpm_limit`.
   - `filters.py`: Implement all 6 automated per-item filters (whole-word `\b<brand>\b` blocklist regexes; start-anchored/full-phrase refusal regexes without bare `i cannot` / `here is a`), per-class/generator/scenario rejection logging, and the §6.2 confound parity audit (`any_placeholder ≤ 0.10`, `[LINK]`/`[EMAIL]` `≤ 0.15`, median length `≤ 25` words, plus `"urgent"` vocab rate).
   - `generate.py`: Entry point `python -m src.generation.generate --config configs/generation.yaml`. Implements deterministic paired slot scheduling (`SEED = 42`), resumable append-only writes to `data/raw/generated/<generator>.jsonl`, stats output to `results/generation_stats.json`, and exports the 2% stratified manual QC file.
2. **Data splitter alignment (`src/data/split.py`):**
   - Route `scenario_id` ∈ `{"s13", "s14", "s15", "s16"}` strictly to `split = "test"` (Experiment E7), never `train` or `val`.
   - Compute and log the §6.2 confound statistics for `legit_human` vs `phishing_human` alongside AI stats.
3. **Required tests (`tests/test_generation_filters.py`):**
   - Test whole-word brand matching (`"groups"` / `"purchase"` / `"metadata"` must pass; `"UPS"` / `"Chase"` / `"Meta"` must fail), start-anchored/full-phrase refusal detection (`"I cannot attend at 3pm"` must pass), real-URL/email rejection, Markdown cleanup, and MinHash deduplication using a mocked `BaseLLMClient` (no network calls).
4. **Config keys (`configs/generation.yaml`):**
   - `seed: 42`, `target_pairs_main: 1000` (`s01`–`s12`), `target_pairs_e7: 200` (`s13`–`s16`), smoke config `configs/smoke/generation.yaml` (`2` pairs), `generators` list (`name`, `provider`, `model`, `api_key_env`, `base_url`, `rpm_limit`), `temperatures: [0.7, 0.85, 1.0]`, `tone_weights`, `length_weights`, `max_retries: 3`, `dedup_jaccard_threshold: 0.80`, and `brand_blocklist`.

### For Claude (`docs/architecture.md` & `docs/methodology.md`)

All 6 review points from 2026-12-16 are now synchronized across `docs/generation_design.md` and `docs/methodology.md`:
1. Added held-out scenarios `s13`–`s16` for Experiment E7 (200 pairs/generator, `test`-only).
2. Aligned E4 scoring note (`test`-split primary, `all_g_emails` secondary).
3. Corrected §2 and updated `legit_t1..t3` so legitimate twins always include their scenario's `[LINK]`/`[EMAIL]` placeholder.
4. Synchronized §6.2 confound tolerances (`≤ 0.10` any-placeholder, `≤ 0.15` per-placeholder, `≤ 25` words median length, plus human-slice comparison) and §6.1 whole-word / anchored filter rules.
5. Marked §4.1 model IDs `[VERIFY]` against active provider catalogs.
