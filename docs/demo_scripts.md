# TicketRaiser — 5 Repeatable Demo Scripts

Each script clearly separates **real/existing records** (`kaggle` / `app`) from **synthetic demo records** (`source = 'demo'`).

---

## Demo 1: Create and Track a Ticket
**Goal:** Show sequence-backed unique ID generation, strict lifecycle enforcement, and timestamped audit history.

1. Open the **Overview** tab and note **Next Created ID** (for example `#10001`).
2. Switch to **Create Ticket**.
3. Enter:
   - Subject: `Cannot access analytics export button on Safari`
   - Description: `Clicking Export CSV in Safari 18 returns a blank tab with no file downloaded.`
   - Product Area: `data_export`
   - Priority: `Medium`
4. Click **Create Ticket**. Note the new ticket ID matches **Next Created ID** from step 1.
5. Switch to **View Ticket**, search that ID, and confirm:
   - Status is `Open`, assignee is `Unassigned`, vector chunk count is `1`.
   - **Full Audit History** logs the `created` entry with UTC timestamp.
6. Switch to **Update Ticket**, load the ticket, check **Show all statuses (to test invalid-jump blocking)**, try jumping directly from `Open` to `Resolved`, and click **Save Update and Refresh Vector**.
   - **Expected:** Blocked with `Transition blocked: Invalid jump: 'Open' -> 'Resolved' is blocked. Next allowed status is 'In Progress'.`
7. Move cleanly `Open -> In Progress`, assign to `Bhumika`, add note `Investigating Safari popup blocker`, and save. Confirm history updates with timestamp.

---

## Demo 2: Semantic Search Across Historical Tickets
**Goal:** Show vector-similarity search by meaning (not exact keywords).

1. Open **Semantic Search**.
2. Query: `Cannot log in with my authenticator app verification code`
3. Click **Search Similar Tickets**.
   - **Expected:** Returns login/password/access tickets ranked by cosine similarity (0–1), displaying ticket ID, status, product area, priority, source, and full text.
4. Check **Only resolved with real fix** and set **Product area filter** to `login_auth`.
   - **Expected:** Filters out non-actionable `"no response"` closes and narrows results cleanly.
5. Try an unrelated query with strict filtering to verify clean empty-state messaging.

---

## Demo 3: Grounded RAG Reply (Gemini + Citations + Not Found Guard)
**Goal:** Show source-grounded answers with citations and zero hallucination on unknown topics.

1. Open **RAG Reply**.
2. Enter: `I cannot log in; my password is incorrect and my MFA verification code shows invalid.`
3. Keep **Similarity threshold** at `0.45` and click **Draft Cited Reply**.
   - **Expected:**
     - Provider pill shows `gemini` and model shows `gemini-3.1-flash-lite`.
     - Reply cites exact `Ticket #<ID>` values and `login_mfa_troubleshooting.md`.
     - **Copy Reply Text** expander lets the agent copy the draft in one click.
     - **Retrieved Sources Used** displays the exact tickets and doc chunks above threshold.
4. Now test hallucination prevention — replace text with: `How do I bake a chocolate cake with strawberries?`
5. Click **Draft Cited Reply**.
   - **Expected:** Returns `not found` with top similarity far below `0.45` and does **not** call Gemini.

---

## Demo 4: Incident Radar (Vector Clustering + Synthetic Demo Batch)
**Goal:** Show real cosine-similarity clustering detecting a login outage spike, with idempotent demo seeding and safe cleanup.

1. Open **Incident Radar**.
2. Keep defaults: Window `60 min`, Min count `3`, Similarity threshold `0.72`.
3. Click **Seed 5 Synthetic Login Tickets**.
   - **Expected:** Creates exactly 5 tickets tagged `source = 'demo'` (`demo_batch = 'radar_login_demo_v1'`).
4. Click **Seed 5 Synthetic Login Tickets** a *second* time to prove duplicate protection.
   - **Expected:** Info banner says the demo batch already exists and skips insertion.
5. Click **Scan for Incidents**.
   - **Expected:** Orange **Incident Alert** card showing Cluster #1 with `Affected Tickets: 5`, `Top Product Area: login_auth`, `Contains Synthetic Demo Tickets` badge, time window, average centroid similarity, and representative description.
6. Expand **Inspect 5 ticket(s) in Cluster #1** to review every ticket ID, status, priority, and description.
7. After the demo, click **Remove Synthetic Demo Tickets**.
   - **Expected:** Deletes *only* the 5 synthetic demo tickets and empty incident alerts. All 10,000 Kaggle tickets and real app tickets remain untouched.

---

## Demo 5: Solve Before Submit & Self-Learning Knowledge Base
**Goal:** Show how resolving one ticket with a real fix immediately teaches the system for future tickets.

1. **Create & Resolve a new ticket with a real fix:**
   - In **Create Ticket**, create:
     - Subject: `Corporate SSO error SAML_CLOCK_SKEW_409`
     - Description: `Enterprise users see SAML_CLOCK_SKEW_409 during Okta login after DST change.`
     - Product Area: `login_auth`
     - Priority: `High`
   - In **Update Ticket**, move `Open -> In Progress`.
   - Try moving `In Progress -> Resolved` with resolution note `fixed`.
     - **Expected:** Rejected because meaningful detail (15+ chars, 3+ words) is required for Self-Learning.
   - Enter real fix: `Synchronized NTP clock on the identity proxy server and cleared stale SAML assertions in Okta SSO settings.` and move to `Resolved`.
     - **Expected:** Success message confirms ticket is indexed as a **verified solution**.
2. **Test Solve Before Submit:**
   - Switch to **Create Ticket**.
   - Type Subject: `Users getting SAML_CLOCK_SKEW_409 on Okta login`
   - Type Description: `Enterprise SSO fails right after daylight saving time change.`
   - Click **Check Similar Solutions Before Submit**.
     - **Expected:** Surfaces the newly resolved ticket right at the top with its NTP clock sync resolution note and high similarity score — *before* a duplicate ticket is submitted!
3. **Verify in RAG Reply:**
   - Ask about `SAML_CLOCK_SKEW_409` in **RAG Reply**.
   - **Expected:** Gemini cites your brand-new ticket ID directly in the drafted reply.
