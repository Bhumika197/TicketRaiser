# Access Control, Clean URLs & Load Balancing Guide (100+ Concurrent Users)

## 1. Restricting Who Can Open `https://ticketraiser.streamlit.app/`
Clearing query parameters (`?filter=...`, `?ticket_id=...`) keeps the URL clean, **but it is not security**. Anyone with a public link can open the app until real access control is enabled.

### Fastest Free Option (Zero Code — Recommended for Tomorrow's Demo)
On **Streamlit Community Cloud**:
1. Open https://share.streamlit.io -> **Manage app** -> **Settings** -> **Sharing**.
2. Switch from **Public** to **"Only specific people can view this app"**.
3. Add the exact email addresses you want to allow.
Streamlit enforces real OAuth sign-in **before** your Python script runs.

---

## 2. Scaling & Load Balancing for 100+ Concurrent Users

### Honest Free-Tier Limit
Streamlit Community Cloud Free Tier runs **one shared container** (~1 GB RAM, 1–2 vCPU). You **cannot** attach a multi-instance load balancer on Streamlit Cloud's free tier.

### What TicketRaiser Already Optimizes (Single Container)
- **Shared read cache (`@st.cache_data`):** 100 simultaneous viewers of the workspace share **one** cached Neon query instead of issuing 100 separate scans.
- **Connection pool (`psycopg_pool.ConnectionPool`):** `min_size=1`, `max_size=10`, `max_waiting=40` reuses live TLS connections and queues burst traffic cleanly.
- **Single shared embedding model:** FastEmbed ONNX (~90 MB) is loaded once per process via `lru_cache`, not duplicated per user.
- **Per-session AI cooldown:** 3-second guard on **RAG Reply** protects free-tier Gemini RPM limits during bursts.

### True Multi-Instance Load Balancing (Google Cloud Run — Ready via `Dockerfile`)
To genuinely load-balance 100+ concurrent users across multiple containers:
1. Switch `DATABASE_URL` to **Neon's pooled PgBouncer endpoint** (hostname contains `-pooler`).
2. Deploy the included `Dockerfile` to **Google Cloud Run** (free monthly quota + built-in HTTPS load balancer & auto-scaling):
   ```bash
   gcloud run deploy ticketraiser \
     --source . \
     --region us-central1 \
     --allow-unauthenticated \
     --min-instances 0 \
     --max-instances 4 \
     --concurrency 40 \
     --memory 1Gi \
     --set-secrets="DATABASE_URL=DATABASE_URL:latest,GEMINI_API_KEY=GEMINI_API_KEY:latest"
   ```
   Cloud Run automatically distributes traffic across up to 4 instances behind a managed HTTPS load balancer (with zero cold-start model download because the Dockerfile pre-warms FastEmbed).
   *(For private access on Cloud Run, remove `--allow-unauthenticated` and grant IAM Invoker only to approved users.)*
