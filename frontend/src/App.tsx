import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, AlertOctagon, AlertTriangle,
  BookOpen, BrainCircuit, CheckCircle2, ChevronDown, ChevronRight,
  CircleHelp, CloudUpload, Command, FileSearch, FileText,
  Gauge, LayoutDashboard, LoaderCircle, Menu, Network,
  RefreshCw, Search, Shield, ShieldAlert, ShieldCheck,
  Sparkles, Upload, X, Zap,
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { sentinelApi } from "./api/sentinel";
import type {
  AppStatus, IncidentExplanation, KnowledgeResult, SecurityAlert,
} from "./types";

type Page = "overview" | "alerts" | "anomalies" | "ai" | "knowledge";

const navigation: { id: Page; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "alerts", label: "Security alerts", icon: ShieldAlert },
  { id: "anomalies", label: "Anomaly detection", icon: Activity },
  { id: "ai", label: "AI investigations", icon: BrainCircuit },
  { id: "knowledge", label: "Knowledge base", icon: BookOpen },
];

function formatDate(value?: string) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}

function severityClass(value?: string) {
  const severity = (value ?? "medium").toLowerCase();
  if (severity === "critical") return "critical";
  if (severity === "high") return "high";
  if (severity === "low" || severity === "info") return "low";
  return "medium";
}

function PanelTitle({
  eyebrow, title, description, action,
}: {
  eyebrow: string; title: string; description: string; action?: React.ReactNode;
}) {
  return (
    <div className="panel-title-row">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}

function StatCard({
  label, value, detail, icon: Icon, tone = "blue",
}: {
  label: string; value: string | number; detail: string;
  icon: typeof Shield; tone?: string;
}) {
  return (
    <article className="stat-card">
      <div className={`stat-icon ${tone}`}><Icon size={19} /></div>
      <div className="stat-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{detail}</small>
      </div>
      <div className="stat-spark"><Activity size={17} /></div>
    </article>
  );
}

function EmptyState({
  icon: Icon, title, description,
}: {
  icon: typeof FileSearch; title: string; description: string;
}) {
  return (
    <div className="empty-state">
      <div className="empty-icon"><Icon size={23} /></div>
      <strong>{title}</strong>
      <p>{description}</p>
    </div>
  );
}

function App() {
  const [page, setPage] = useState<Page>("overview");
  const [status, setStatus] = useState<AppStatus | null>(null);
  const [alerts, setAlerts] = useState<SecurityAlert[]>([]);
  const [anomalies, setAnomalies] = useState<Record<string, unknown>[]>([]);
  const [explanation, setExplanation] = useState<IncidentExplanation | null>(null);
  const [knowledgeResults, setKnowledgeResults] = useState<KnowledgeResult[]>([]);
  const [knowledgeQuery, setKnowledgeQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [selectedAlert, setSelectedAlert] = useState<number | null>(null);
  const logInput = useRef<HTMLInputElement>(null);
  const knowledgeInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async (showSpinner = true) => {
    if (showSpinner) setLoading(true);
    setError("");
    try {
      const [nextStatus, nextAlerts] = await Promise.all([
        sentinelApi.getStatus(),
        sentinelApi.getAlerts(),
      ]);
      setStatus(nextStatus);
      setAlerts(nextAlerts.alerts ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to connect to Sentinel AI.");
    } finally {
      if (showSpinner) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const chartData = useMemo(() => {
    const days = Array.from({ length: 7 }, (_, index) => {
      const date = new Date();
      date.setDate(date.getDate() - (6 - index));
      return {
        key: date.toLocaleDateString(),
        day: date.toLocaleDateString([], { weekday: "short" }),
        alerts: 0,
      };
    });
    alerts.forEach((alert) => {
      const stamp = alert.last_seen ?? alert.first_seen;
      if (!stamp) return;
      const date = new Date(stamp);
      const bucket = days.find((item) => item.key === date.toLocaleDateString());
      if (bucket) bucket.alerts += 1;
    });
    return days;
  }, [alerts]);

  const highSeverity = alerts.filter((item) =>
    ["high", "critical"].includes(String(item.severity ?? "").toLowerCase()),
  ).length;

  async function handleLogUpload(file?: File) {
    if (!file) return;
    setBusyAction("upload");
    setError("");
    setNotice("");
    try {
      const result = await sentinelApi.uploadLogs(file);
      const detected = Number(result.events_detected ?? 0);
      const alertCount = Number(result.alert_count ?? result.alerts_returned ?? 0);
      setNotice(`Log processed: ${detected} events and ${alertCount} alerts reported.`);
      await refresh(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Log upload failed.");
    } finally {
      setBusyAction("");
      if (logInput.current) logInput.current.value = "";
    }
  }

  async function runTraining() {
    setBusyAction("training");
    setError("");
    setNotice("");
    try {
      const result = await sentinelApi.trainAnomalyModel();
      setNotice(String(result.message ?? "Anomaly model trained."));
      await refresh(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model training failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function runDetection() {
    setBusyAction("detection");
    setError("");
    try {
      const result = await sentinelApi.detectAnomalies();
      setAnomalies(result.anomalies ?? []);
      setNotice(`Analysis complete: ${result.anomaly_count} anomalies found across ${result.events_analyzed} events.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Anomaly detection failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function explain(index: number) {
    setSelectedAlert(index);
    setBusyAction(`explain-${index}`);
    setError("");
    setExplanation(null);
    try {
      const result = await sentinelApi.explainAlert(index);
      setExplanation(result.explanation);
      setPage("ai");
    } catch (err) {
      setError(err instanceof Error ? err.message : "AI explanation failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleKnowledgeUpload(file?: File) {
    if (!file) return;
    setBusyAction("knowledge-upload");
    setError("");
    setNotice("");
    try {
      const result = await sentinelApi.uploadKnowledge(file);
      setNotice(`Indexed ${String(result.chunks_created ?? 0)} chunks from ${file.name}.`);
      await refresh(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Document upload failed.");
    } finally {
      setBusyAction("");
      if (knowledgeInput.current) knowledgeInput.current.value = "";
    }
  }

  async function searchKnowledge(event: React.FormEvent) {
    event.preventDefault();
    if (!knowledgeQuery.trim()) return;
    setBusyAction("search");
    setError("");
    try {
      const result = await sentinelApi.searchKnowledge(knowledgeQuery.trim());
      setKnowledgeResults(result.results ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Knowledge search failed.");
    } finally {
      setBusyAction("");
    }
  }

  const pageTitle = navigation.find((item) => item.id === page)?.label ?? "Overview";

  return (
    <div className="app-shell">
      {mobileNavOpen && <button className="mobile-scrim" aria-label="Close menu" onClick={() => setMobileNavOpen(false)} />}
      <aside className={`sidebar ${mobileNavOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Shield size={22} strokeWidth={2.3} /></div>
          <div><strong>SENTINEL<span>AI</span></strong><small>THREAT INTELLIGENCE</small></div>
          <button className="mobile-close icon-button" onClick={() => setMobileNavOpen(false)} aria-label="Close navigation"><X size={18} /></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace-switch">
          <div className="workspace-avatar"><Command size={16} /></div>
          <div><strong>Security Operations</strong><small>Personal workspace</small></div>
          <ChevronDown size={15} className="muted-icon" />
        </div>

        <div className="nav-label">MONITOR</div>
        <nav className="main-nav">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${page === id ? "active" : ""}`}
              onClick={() => { setPage(id); setMobileNavOpen(false); }}
            >
              <Icon size={18} />
              <span>{label}</span>
              {id === "alerts" && alerts.length > 0 && <span className="nav-count">{alerts.length}</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="protection-card">
            <div className="protection-top"><span className="pulse-dot" /> SYSTEM STATUS</div>
            <strong>{status?.status === "operational" ? "Protection active" : "Awaiting connection"}</strong>
            <small>{status ? "Backend services responding" : "Connect to the local API"}</small>
            <div className="protection-line"><span /></div>
          </div>
          <div className="sidebar-user">
            <div className="user-avatar">SA</div>
            <div><strong>Security Analyst</strong><small>Local administrator</small></div>
            <CircleHelp size={17} className="muted-icon" />
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu icon-button" onClick={() => setMobileNavOpen(true)} aria-label="Open navigation"><Menu size={20} /></button>
            <div className="breadcrumb">Sentinel AI <ChevronRight size={14} /> <strong>{pageTitle}</strong></div>
          </div>
          <div className="topbar-right">
            <div className="live-indicator"><span className="pulse-dot" /> LOCAL ENVIRONMENT</div>
            <button className="icon-button refresh-button" onClick={() => void refresh()} title="Refresh data" aria-label="Refresh data">
              <RefreshCw size={17} className={loading ? "spin" : ""} />
            </button>
            <div className="top-avatar">SA</div>
          </div>
        </header>

        <div className="content">
          {error && <div className="feedback error"><AlertTriangle size={17} />{error}<button onClick={() => setError("")} aria-label="Dismiss"><X size={16} /></button></div>}
          {notice && <div className="feedback success"><CheckCircle2 size={17} />{notice}<button onClick={() => setNotice("")} aria-label="Dismiss"><X size={16} /></button></div>}

          {page === "overview" && (
            <>
              <section className="welcome-row">
                <div>
                  <div className="eyebrow"><span className="eyebrow-line" /> SECURITY COMMAND CENTER</div>
                  <h1>Good to see you, Analyst<span>.</span></h1>
                  <p>Your environment at a glance. Monitor activity, investigate threats, and stay ahead.</p>
                </div>
                <div className="welcome-actions">
                  <input ref={logInput} type="file" accept=".log,.txt,.gz" hidden onChange={(event) => void handleLogUpload(event.target.files?.[0])} />
                  <button className="button button-primary" onClick={() => logInput.current?.click()} disabled={busyAction === "upload"}>
                    {busyAction === "upload" ? <LoaderCircle className="spin" size={17} /> : <CloudUpload size={17} />}
                    Ingest logs
                  </button>
                  <button className="button button-secondary" onClick={() => void refresh()}><RefreshCw size={16} /> Refresh</button>
                </div>
              </section>

              <section className="stats-grid">
                <StatCard label="Events processed" value={(status?.events_in_memory ?? 0).toLocaleString()} detail="Events in current session" icon={Activity} tone="blue" />
                <StatCard label="Security alerts" value={alerts.length} detail="Detected by rule engine" icon={ShieldAlert} tone="violet" />
                <StatCard label="High priority" value={highSeverity} detail="High and critical severity" icon={AlertOctagon} tone="orange" />
                <StatCard label="Knowledge chunks" value={(status?.knowledge_chunks ?? 0).toLocaleString()} detail="Available for retrieval" icon={BookOpen} tone="green" />
              </section>

              <section className="dashboard-grid">
                <article className="panel chart-panel">
                  <div className="panel-heading">
                    <div><div className="eyebrow">ACTIVITY MONITOR</div><h3>Alert activity</h3><p>Alerts recorded across the last seven days</p></div>
                    <span className="chart-tag"><span className="legend-dot" /> Detected alerts</span>
                  </div>
                  {alerts.length === 0 ? (
                    <EmptyState icon={Activity} title="No alert activity yet" description="Upload a Linux authentication log to begin monitoring security events." />
                  ) : (
                    <div className="chart-wrap">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={chartData} margin={{ top: 12, right: 8, left: -18, bottom: 0 }}>
                          <defs><linearGradient id="alertFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#3d8bff" stopOpacity={0.3} /><stop offset="95%" stopColor="#3d8bff" stopOpacity={0} /></linearGradient></defs>
                          <CartesianGrid stroke="#202b3d" strokeDasharray="4 5" vertical={false} />
                          <XAxis dataKey="day" axisLine={false} tickLine={false} tick={{ fill: "#718096", fontSize: 11 }} dy={10} />
                          <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: "#718096", fontSize: 11 }} />
                          <Tooltip contentStyle={{ background: "#111b2a", border: "1px solid #27364b", borderRadius: 10, color: "#e7edf7" }} />
                          <Area type="monotone" dataKey="alerts" stroke="#4c98ff" strokeWidth={2.5} fill="url(#alertFill)" />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                  <div className="chart-footnote"><span><span className="legend-dot" /> Actual alert records</span><span>Session data · in-memory</span></div>
                </article>

                <article className="panel health-panel">
                  <div className="panel-heading"><div><div className="eyebrow">PLATFORM HEALTH</div><h3>Service status</h3><p>Core application components</p></div><div className="health-icon"><Gauge size={19} /></div></div>
                  <div className="service-list">
                    {[
                      { label: "API gateway", detail: "FastAPI application", ok: Boolean(status) },
                      { label: "Log ingestion", detail: "SSH authentication parser", ok: Boolean(status) },
                      { label: "Threat detection", detail: "Rule-based engine", ok: Boolean(status) },
                      { label: "ML engine", detail: status?.anomaly_model_trained ? "Model trained" : "Awaiting training", ok: Boolean(status?.anomaly_model_trained) },
                      { label: "Knowledge retrieval", detail: "TF-IDF search index", ok: Boolean(status) },
                    ].map((service) => (
                      <div className="service-row" key={service.label}>
                        <div className={`service-status ${service.ok ? "online" : "pending"}`}><span /></div>
                        <div className="service-copy"><strong>{service.label}</strong><small>{service.detail}</small></div>
                        <span className={`service-state ${service.ok ? "online-text" : "pending-text"}`}>{service.ok ? "Ready" : "Pending"}</span>
                      </div>
                    ))}
                  </div>
                </article>
              </section>

              <section className="panel table-panel">
                <div className="panel-heading table-heading">
                  <div><div className="eyebrow">THREAT INTELLIGENCE</div><h3>Recent security alerts</h3><p>Latest findings from your log analysis</p></div>
                  <button className="text-button" onClick={() => setPage("alerts")}>View all alerts <ChevronRight size={15} /></button>
                </div>
                <AlertsTable alerts={alerts.slice(-5).reverse()} onExplain={(index) => void explain(alerts.length - 1 - index)} />
              </section>
            </>
          )}

          {page === "alerts" && (
            <>
              <PanelTitle eyebrow="THREAT INTELLIGENCE" title="Security alerts" description="Review and investigate suspicious activity detected in your logs." action={<button className="button button-secondary" onClick={() => void refresh()}><RefreshCw size={16} /> Refresh</button>} />
              <div className="stats-grid compact-stats">
                <StatCard label="Total alerts" value={alerts.length} detail="Current session" icon={ShieldAlert} />
                <StatCard label="High priority" value={highSeverity} detail="Requires attention" icon={AlertTriangle} tone="orange" />
                <StatCard label="Unique sources" value={new Set(alerts.map((a) => a.source_ip).filter(Boolean)).size} detail="Distinct source IPs" icon={Network} tone="violet" />
              </div>
              <section className="panel table-panel">
                <div className="panel-heading"><div><div className="eyebrow">DETECTION FEED</div><h3>All detected alerts</h3><p>{alerts.length} alert records in memory</p></div></div>
                <AlertsTable alerts={[...alerts].reverse()} onExplain={(index) => void explain(alerts.length - 1 - index)} />
              </section>
            </>
          )}

          {page === "anomalies" && (
            <>
              <PanelTitle eyebrow="MACHINE LEARNING" title="Anomaly detection" description="Train the Isolation Forest model and inspect unusual event patterns." />
              <section className="anomaly-hero panel">
                <div className="anomaly-art"><BrainCircuit size={38} /><span className="orbit orbit-one" /><span className="orbit orbit-two" /></div>
                <div className="anomaly-intro"><div className="eyebrow">ISOLATION FOREST ENGINE</div><h3>{status?.anomaly_model_trained ? "Model trained and ready" : "Your model is awaiting training"}</h3><p>Train using events collected from ingested logs, then run anomaly detection against the current event set.</p><div className="model-status"><span className={`pulse-dot ${status?.anomaly_model_trained ? "" : "idle"}`} />{status?.anomaly_model_trained ? "MODEL ACTIVE" : "MODEL NOT TRAINED"}</div></div>
                <div className="anomaly-actions"><button className="button button-primary" onClick={() => void runTraining()} disabled={Boolean(busyAction)}>{busyAction === "training" ? <LoaderCircle className="spin" size={16} /> : <Zap size={16} />} Train model</button><button className="button button-secondary" onClick={() => void runDetection()} disabled={!status?.anomaly_model_trained || Boolean(busyAction)}>{busyAction === "detection" ? <LoaderCircle className="spin" size={16} /> : <Activity size={16} />} Run detection</button></div>
              </section>
              <section className="panel table-panel">
                <div className="panel-heading"><div><div className="eyebrow">MODEL OUTPUT</div><h3>Detected anomalies</h3><p>{anomalies.length} anomalous events in the latest run</p></div></div>
                {anomalies.length === 0 ? <EmptyState icon={Activity} title="No anomaly results to display" description="Train the model and run detection to inspect unusual event patterns." /> : <div className="anomaly-list">{anomalies.map((item, index) => <div className="anomaly-row" key={String(item.event_id ?? index)}><div className="alert-symbol"><AlertTriangle size={17} /></div><div className="anomaly-detail"><strong>{String(item.event_type ?? "Unclassified event")}</strong><small>{String(item.explanation ?? "An unusual event pattern was identified.")}</small></div><span className="severity-badge high">ANOMALY</span><code>{String(item.anomaly_score ?? "—")}</code></div>)}</div>}
              </section>
              <p className="disclaimer"><CircleHelp size={14} /> Anomaly scores are model outputs, not probabilities. Validate findings against the underlying event evidence.</p>
            </>
          )}

          {page === "ai" && (
            <>
              <PanelTitle eyebrow="GENERATIVE AI" title="AI investigations" description="Turn detected security alerts into structured, evidence-based incident explanations." />
              <section className="ai-layout">
                <article className="panel incident-picker">
                  <div className="panel-heading"><div><div className="eyebrow">INVESTIGATION QUEUE</div><h3>Select an alert</h3><p>Choose an alert to request an AI explanation.</p></div></div>
                  {alerts.length === 0 ? <EmptyState icon={Sparkles} title="No incidents available" description="Ingest a log file and detect an alert before requesting an explanation." /> : alerts.map((alert, index) => <button className={`incident-option ${selectedAlert === index ? "selected" : ""}`} key={`${alert.source_ip}-${index}`} onClick={() => void explain(index)}><span className={`severity-dot ${severityClass(alert.severity)}`} /><span><strong>{alert.type ?? "Security alert"}</strong><small>{alert.source_ip ?? "Unknown source"} · {alert.failed_attempts ?? 0} failed attempts</small></span>{busyAction === `explain-${index}` ? <LoaderCircle className="spin" size={16} /> : <ChevronRight size={16} />}</button>)}
                </article>
                <article className="panel explanation-panel">
                  <div className="panel-heading"><div><div className="eyebrow">AI-POWERED ANALYSIS</div><h3>Incident explanation</h3><p>Structured analysis generated from alert evidence</p></div><div className="ai-chip"><Sparkles size={14} /> AI INSIGHTS</div></div>
                  {explanation ? <div className="explanation-content">
                    <div className="explanation-severity"><span className={`severity-badge ${severityClass(explanation.severity)}`}>{explanation.severity ?? "UNSPECIFIED"}</span>{typeof explanation.confidence === "number" && <small>Confidence: {(explanation.confidence * 100).toFixed(0)}%</small>}</div>
                    <section><h4>Executive summary</h4><p>{explanation.summary ?? "No summary provided."}</p></section>
                    <section><h4>Likely cause</h4><p>{explanation.likely_cause ?? "Not established."}</p></section>
                    <section><h4>Potential impact</h4><p>{explanation.potential_impact ?? "Not established."}</p></section>
                    <section><h4>Evidence</h4><ul>{(explanation.evidence ?? []).map((item, index) => <li key={index}>{item}</li>)}</ul></section>
                    <section><h4>Recommended actions</h4><ul className="action-list">{(explanation.recommended_actions ?? []).map((item, index) => <li key={index}>{item}</li>)}</ul></section>
                    {explanation.limitations?.length ? <section><h4>Limitations</h4><ul>{explanation.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></section> : null}
                    <small className="model-footnote">Model: {explanation.model ?? "Provider response"}</small>
                  </div> : <EmptyState icon={BrainCircuit} title="Ready to investigate" description="Select a detected alert to generate an AI-assisted explanation. Configure your LLM API key on the backend to enable this feature." />}
                </article>
              </section>
            </>
          )}

          {page === "knowledge" && (
            <>
              <PanelTitle eyebrow="RETRIEVAL-AUGMENTED GENERATION" title="Knowledge base" description="Upload trusted security references and search them using the local retrieval engine." action={<span className="knowledge-count"><BookOpen size={15} /> {status?.knowledge_documents ?? 0} documents</span>} />
              <section className="knowledge-grid">
                <article className="panel upload-panel">
                  <div className="upload-icon"><CloudUpload size={25} /></div>
                  <h3>Add a knowledge document</h3>
                  <p>Import a plain-text or Markdown security reference. Files are indexed for semantic-style TF-IDF retrieval.</p>
                  <input ref={knowledgeInput} type="file" accept=".txt,.md" hidden onChange={(event) => void handleKnowledgeUpload(event.target.files?.[0])} />
                  <button className="button button-primary" onClick={() => knowledgeInput.current?.click()} disabled={busyAction === "knowledge-upload"}>{busyAction === "knowledge-upload" ? <LoaderCircle className="spin" size={16} /> : <Upload size={16} />} Upload document</button>
                  <small>Supported formats: .TXT, .MD · Maximum 2 MB</small>
                </article>
                <article className="panel knowledge-search-panel">
                  <div className="panel-heading"><div><div className="eyebrow">RETRIEVAL ENGINE</div><h3>Search security knowledge</h3><p>Find relevant passages in your indexed documents.</p></div><div className="search-icon"><Search size={19} /></div></div>
                  <form className="search-form" onSubmit={(event) => void searchKnowledge(event)}><div className="search-input-wrap"><Search size={17} /><input value={knowledgeQuery} onChange={(event) => setKnowledgeQuery(event.target.value)} placeholder="e.g. SSH brute force mitigation" /></div><button className="button button-primary" type="submit" disabled={!knowledgeQuery.trim() || busyAction === "search"}>{busyAction === "search" ? <LoaderCircle className="spin" size={16} /> : "Search"}</button></form>
                  <div className="knowledge-results">
                    {knowledgeResults.length === 0 ? <EmptyState icon={FileSearch} title="No search results yet" description="Add a document, then search for a topic or security technique." /> : knowledgeResults.map((result, index) => <div className="knowledge-result" key={String(result.chunk_id ?? index)}><div className="result-source"><FileText size={14} />{result.source ?? "Knowledge document"}{typeof result.score === "number" && <span>Score {result.score.toFixed(3)}</span>}</div><p>{result.text ?? result.content ?? "No text returned."}</p></div>)}
                  </div>
                </article>
              </section>
            </>
          )}

          <footer className="footer"><span> SENTINEL AI <span className="footer-separator">/</span> SECURITY INTELLIGENCE PLATFORM</span><span><span className="footer-dot" /> {status ? "API CONNECTED" : "API DISCONNECTED"} <span className="footer-separator">·</span> LOCAL SESSION</span></footer>
        </div>
      </main>
    </div>
  );
}

function AlertsTable({
  alerts, onExplain,
}: {
  alerts: SecurityAlert[];
  onExplain: (index: number) => void;
}) {
  if (alerts.length === 0) {
    return <EmptyState icon={ShieldCheck} title="All quiet for now" description="No security alerts have been detected. Upload a Linux log file to start analysing activity." />;
  }

  return (
    <div className="table-scroll">
      <table className="alerts-table">
        <thead><tr><th>DETECTION</th><th>SOURCE IP</th><th>SEVERITY</th><th>ATTEMPTS</th><th>LAST OBSERVED</th><th /></tr></thead>
        <tbody>
          {alerts.map((alert, index) => (
            <tr key={`${alert.source_ip ?? "unknown"}-${alert.last_seen ?? index}-${index}`}>
              <td><div className="detection-cell"><div className="detection-icon"><ShieldAlert size={16} /></div><div><strong>{alert.type ?? "Security alert"}</strong><small>{alert.message ?? "Suspicious authentication activity"}</small></div></div></td>
              <td><code>{alert.source_ip ?? "—"}</code></td>
              <td><span className={`severity-badge ${severityClass(alert.severity)}`}>{alert.severity ?? "UNKNOWN"}</span></td>
              <td><strong className="attempt-count">{alert.failed_attempts ?? "—"}</strong></td>
              <td className="date-cell">{formatDate(alert.last_seen)}</td>
              <td><button className="row-action" title="Explain incident with AI" onClick={() => onExplain(index)}><Sparkles size={16} /></button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default App;