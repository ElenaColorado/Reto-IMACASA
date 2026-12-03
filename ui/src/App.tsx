import { FormEvent, useMemo, useRef, useState } from "react";
import {
  Activity, AlertTriangle, ArrowRight, Bell, Box, Camera, Check, CheckCircle2, ChevronDown,
  CircleHelp, Clock3, Eye, EyeOff, Filter, Gauge, History, LayoutDashboard, LogOut, Menu,
  MoreHorizontal, Search, ShieldCheck, Sparkles, Upload, UserRound, X, XCircle,
} from "lucide-react";
import { Creds, Info, Prediction, REVIEW_BAND, getInfo, predict } from "./api";

type StationId = "PC08" | "PC10" | "PC12";
type ViewId = "dashboard" | "live" | "history";

type Inspection = {
  id: string;
  time: string;
  station: StationId;
  result: "OK" | "Defecto";
  defect: string;
  confidence: number; // en %
  duration: number; // ms
  review?: boolean;
  thumb?: string;
};

// Solo PC12 está implementada en esta entrega; PC08 y PC10 son diseño (ver arquitectura_3_estaciones.md).
const stations = [
  { id: "PC08" as const, name: "Enderezado", live: false, color: "#377CF6" },
  { id: "PC10" as const, name: "Montaje", live: false, color: "#8A68F5" },
  { id: "PC12" as const, name: "Inyectado", live: true, color: "#1AA982" },
];

const inBand = (c: number) => c >= REVIEW_BAND[0] && c <= REVIEW_BAND[1];
const pct = (n: number) => `${n.toFixed(1)}%`;

function Mark({ light = false }: { light?: boolean }) {
  return (
    <div className="brand-mark" aria-label="IMACASA Vision">
      <span className={light ? "text-white" : "text-slate-950"}>IMA</span>
      <span className="text-blue-600">VISION</span>
    </div>
  );
}

function Login({ onLogin }: { onLogin: (c: Creds, i: Info) => void }) {
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const creds = { user: String(data.get("email") || "").trim(), pass: String(data.get("password") || "") };
    if (!creds.user || !creds.pass) {
      setError("Ingresa tu usuario y contraseña.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      onLogin(creds, await getInfo(creds));
    } catch (e) {
      setError((e as Error).message);
      setLoading(false);
    }
  }

  return (
    <main className="login-shell">
      <section className="login-story">
        <div className="story-grid" />
        <div className="story-glow story-glow-one" />
        <div className="story-glow story-glow-two" />
        <div className="story-content">
          <Mark light />
          <div className="story-copy">
            <div className="eyebrow-light">
              <Sparkles size={14} /> Control de calidad inteligente
            </div>
            <h1>
              Precisión que se ve.
              <br />
              Calidad que se mide.
            </h1>
            <p>
              Inspección visual asistida por IA para las líneas de producción de IMACASA. Decisiones
              más rápidas, trazables y consistentes.
            </p>
          </div>
        </div>
      </section>

      <section className="login-panel">
        <div className="login-form-wrap">
          <div className="mobile-brand">
            <Mark />
          </div>
          <div className="login-heading">
            <div className="login-icon">
              <ShieldCheck size={24} />
            </div>
            <h2>Bienvenido de nuevo</h2>
            <p>Ingresa tus credenciales para acceder al sistema.</p>
          </div>
          <form onSubmit={submit}>
            <label>
              Usuario
              <div className="input-wrap">
                <UserRound size={18} />
                <input
                  name="email"
                  type="text"
                  autoComplete="username"
                  placeholder="Usuario del servicio"
                />
              </div>
            </label>
            <label>
              Contraseña
              <div className="input-wrap">
                <ShieldCheck size={18} />
                <input
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  placeholder="••••••••"
                />
                <button
                  type="button"
                  className="icon-button"
                  onClick={() => setShowPassword((value) => !value)}
                  aria-label="Mostrar contraseña"
                >
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </label>
            <div className="form-row">
              <label className="check-label">
                <input type="checkbox" defaultChecked /> Recordarme
              </label>
              <button type="button" className="link-button">
                ¿Olvidaste tu contraseña?
              </button>
            </div>
            {error && <p className="form-error">{error}</p>}
            <button className="primary-button" type="submit" disabled={loading}>
              {loading ? (
                "Verificando…"
              ) : (
                <>
                  Iniciar sesión <ArrowRight size={18} />
                </>
              )}
            </button>
          </form>
          <div className="demo-note">
            <CircleHelp size={17} />
            <p>
              <strong>Acceso al servicio</strong>
              <br />
              Usa el usuario y la contraseña de la API (API_USER / API_PASS).
            </p>
          </div>
        </div>
        <p className="login-footer">IMACASA · Sistema de inspección visual · Demo v1.0</p>
      </section>
    </main>
  );
}

function Sidebar({
  active,
  onChange,
  open,
  onClose,
  user,
}: {
  user: string;
  active: ViewId;
  onChange: (view: ViewId) => void;
  open: boolean;
  onClose: () => void;
}) {
  const links = [
    { id: "dashboard" as const, label: "Vista general", icon: LayoutDashboard },
    { id: "live" as const, label: "Inspección en vivo", icon: Activity },
    { id: "history" as const, label: "Historial", icon: History },
  ];
  return (
    <>
      {open && <button className="sidebar-backdrop" onClick={onClose} aria-label="Cerrar menú" />}
      <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
        <div className="sidebar-top">
          <Mark />
          <button className="mobile-close" onClick={onClose}>
            <X size={20} />
          </button>
        </div>
        <div className="nav-section">
          <span>MONITOREO</span>
          {links.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={active === id ? "nav-active" : ""}
              onClick={() => {
                onChange(id);
                onClose();
              }}
            >
              <Icon size={19} /> {label}
            </button>
          ))}
        </div>
        <div className="sidebar-spacer" />
        <div className="system-status">
          <i />
          <div>
            <strong>API conectada</strong>
            <span>Estación PC12 · Inyectado</span>
          </div>
        </div>
        <div className="sidebar-user">
          <div className="avatar">{user.slice(0, 2).toUpperCase()}</div>
          <div>
            <strong>{user}</strong>
            <span>Sesión activa</span>
          </div>
          <MoreHorizontal size={18} />
        </div>
      </aside>
    </>
  );
}

function Header({
  title,
  onMenu,
  onLogout,
}: {
  title: string;
  onMenu: () => void;
  onLogout: () => void;
}) {
  return (
    <header className="topbar">
      <button className="mobile-menu" onClick={onMenu}>
        <Menu size={22} />
      </button>
      <div>
        <h1>{title}</h1>
        <p>Monitoreo de inspección visual en tiempo real</p>
      </div>
      <div className="topbar-actions">
        <div className="live-pill">
          <i /> Sistema en línea
        </div>
        <button className="notification">
          <Bell size={20} />
          <span>3</span>
        </button>
        <button className="logout-button" onClick={onLogout} title="Cerrar sesión">
          <LogOut size={19} />
        </button>
      </div>
    </header>
  );
}

function PhotoView({ src, pred, loading }: { src: string | null; pred: Prediction | null; loading: boolean }) {
  const [w, h] = pred?.image_size ?? [4, 3];
  const bad = pred?.verdict === "DEFECTO";
  return (
    <div className="camera-view">
      {src ? (
        <svg
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="xMidYMid meet"
          role="img"
          aria-label="Foto del machete"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", maxWidth: "none", transform: "none", filter: "none", zIndex: 2 }}
        >
          <image href={src} width={w} height={h} />
          {pred?.detections?.map((d, k) => (
            <rect key={k} x={d.bbox[0]} y={d.bbox[1]} width={d.bbox[2]} height={d.bbox[3]}
              fill="none" stroke={bad ? "#ef4444" : "#22c55e"} strokeWidth={Math.max(2, w / 200)} />
          ))}
        </svg>
      ) : (
        <div style={{ position: "absolute", inset: 0, zIndex: 3, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 10, color: "#cbd5e1", textAlign: "center", padding: 20 }}>
          <Upload size={34} />
          <strong>Sube o arrastra la foto del machete</strong>
          <span style={{ fontSize: 13, opacity: 0.8 }}>JPG o PNG. En el celular puedes usar la cámara.</span>
        </div>
      )}
      {loading && <div className="scan-line" />}
    </div>
  );
}

function MetricCard({
  icon: Icon,
  label,
  value,
  trend,
  tone = "blue",
}: {
  icon: typeof Gauge;
  label: string;
  value: string;
  trend: string;
  tone?: string;
}) {
  return (
    <article className="metric-card">
      <div className={`metric-icon tone-${tone}`}>
        <Icon size={20} />
      </div>
      <div className="metric-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{trend}</small>
      </div>
    </article>
  );
}

function ResultBadge({ result }: { result: "OK" | "Defecto" }) {
  return result === "OK" ? (
    <span className="result result-ok">
      <CheckCircle2 size={14} /> OK
    </span>
  ) : (
    <span className="result result-bad">
      <AlertTriangle size={14} /> Defecto
    </span>
  );
}

function Dashboard({ rows, info, onNavigate }: { rows: Inspection[]; info: Info; onNavigate: (view: ViewId) => void }) {
  const total = rows.length;
  const bad = rows.filter((r) => r.result === "Defecto").length;
  const review = rows.filter((r) => r.review || inBand(r.confidence / 100)).length;
  const okRate = total ? ((total - bad) / total) * 100 : null;
  const avg = total ? Math.round(rows.reduce((a, r) => a + r.duration, 0) / total) : null;
  const today = new Date().toLocaleDateString("es", { weekday: "long", day: "numeric", month: "long" }).toUpperCase();
  const bars = [
    { label: "OK", n: total - bad, color: "#1AA982" },
    { label: "Defecto", n: bad, color: "#ef4444" },
    { label: "Revisión manual", n: review, color: "#f59e0b" },
  ];
  return (
    <div className="page-content">
      <div className="welcome-row">
        <div>
          <span className="section-kicker">{today}</span>
          <h2>Estación PC12 · Inyectado</h2>
          <p>Modelo {info.model} {info.model_version} · modo {info.mode} · datos {info.data_version}.</p>
        </div>
        <button className="secondary-button" onClick={() => onNavigate("live")}>
          <Activity size={17} /> Inspeccionar una pieza
        </button>
      </div>
      <section className="metrics-grid">
        <MetricCard icon={Box} label="Inspecciones (sesión)" value={String(total)} trend="Desde que iniciaste sesión" />
        <MetricCard icon={CheckCircle2} label="Tasa de aprobación" value={okRate === null ? "—" : pct(okRate)} trend={total ? `${total - bad} de ${total} OK` : "Sin datos aún"} tone="green" />
        <MetricCard icon={Clock3} label="Tiempo promedio" value={avg === null ? "—" : `${avg} ms`} trend="Inferencia del modelo" tone="violet" />
        <MetricCard icon={AlertTriangle} label="Defectos detectados" value={String(bad)} trend={total ? `${pct((bad / total) * 100)} del total` : "Sin datos aún"} tone="amber" />
      </section>
      <section className="dashboard-grid">
        <div className="panel station-panel">
          <div className="panel-heading">
            <div>
              <h3>Estado de estaciones</h3>
              <p>Solo PC12 está implementada en esta entrega</p>
            </div>
          </div>
          <div className="station-list">
            {stations.map((st) => (
              <div className="station-row" key={st.id}>
                <div className="station-code" style={{ color: st.color, background: `${st.color}13` }}>{st.id.slice(2)}</div>
                <div className="station-name">
                  <strong>{st.id} · {st.name}</strong>
                  <span><i /> {st.live ? "En línea" : "Diseñada, sin desplegar"}</span>
                </div>
                <div className="station-rate">
                  <span>Inspecciones</span>
                  <strong>{st.live ? total : "—"}</strong>
                </div>
                <div className="quality">
                  <div>
                    <span>Aprobación</span>
                    <strong>{st.live && okRate !== null ? pct(okRate) : "—"}</strong>
                  </div>
                  <div className="progress">
                    <i style={{ width: `${st.live && okRate !== null ? okRate : 0}%`, background: st.color }} />
                  </div>
                </div>
                <ChevronDown size={17} />
              </div>
            ))}
          </div>
        </div>
        <div className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <h3>Resumen de la sesión</h3>
              <p>Resultados de PC12</p>
            </div>
          </div>
          <div style={{ display: "grid", gap: 18, padding: "8px 4px" }}>
            {bars.map((b) => (
              <div key={b.label}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 14, marginBottom: 6 }}>
                  <span>{b.label}</span>
                  <strong>{b.n}</strong>
                </div>
                <div className="progress"><i style={{ width: `${total ? (b.n / total) * 100 : 0}%`, background: b.color }} /></div>
              </div>
            ))}
          </div>
        </div>
      </section>
      <section className="panel recent-panel">
        <div className="panel-heading">
          <div>
            <h3>Inspecciones recientes</h3>
            <p>Últimos resultados de esta sesión</p>
          </div>
          <button className="text-action" onClick={() => onNavigate("history")}>
            Ver historial <ArrowRight size={15} />
          </button>
        </div>
        {total ? <InspectionTable rows={rows.slice(0, 5)} /> : (
          <div className="empty-state"><Search size={28} /><strong>Aún no hay inspecciones</strong><span>Sube una foto en “Inspección en vivo”.</span></div>
        )}
      </section>
    </div>
  );
}

function InspectionTable({ rows }: { rows: Inspection[] }) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>REGISTRO</th>
            <th>HORA</th>
            <th>ESTACIÓN</th>
            <th>RESULTADO</th>
            <th>TIPO DE DEFECTO</th>
            <th>CONFIANZA</th>
            <th>LATENCIA</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id}>
              <td>
                <strong>{row.id}</strong>
              </td>
              <td>{row.time}</td>
              <td>
                <span className={`station-chip station-${row.station}`}>{row.station}</span>
              </td>
              <td>
                <ResultBadge result={row.result} />
              </td>
              <td>{row.defect}{row.review ? " · revisión QA" : ""}</td>
              <td>
                <strong>{row.confidence.toFixed(1)}%</strong>
              </td>
              <td>{row.duration} ms</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LiveView({ creds, info, rows, onResult, onReview }: {
  creds: Creds; info: Info; rows: Inspection[];
  onResult: (r: Inspection) => void; onReview: (id: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [src, setSrc] = useState<string | null>(null);
  const [fileName, setFileName] = useState("");
  const [pred, setPred] = useState<Prediction | null>(null);
  const [rowId, setRowId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const current = rows.find((r) => r.id === rowId);
  const bad = pred?.verdict === "DEFECTO";
  const lowConf = pred ? inBand(pred.confidence) : false;

  async function run(file?: File) {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setSrc(url); setFileName(file.name); setPred(null); setRowId(null); setError(""); setLoading(true);
    try {
      const p = await predict(creds, file);
      const id = `IM-${String(rows.length + 1).padStart(4, "0")}`;
      setPred(p); setRowId(id);
      onResult({
        id, time: new Date().toLocaleTimeString("es"), station: "PC12",
        result: p.verdict === "OK" ? "OK" : "Defecto",
        defect: p.verdict === "OK" ? "Sin defecto" : p.detections?.length ? `${p.detections.length} zona(s) marcada(s)` : "Sin clasificar (modo a)",
        confidence: p.confidence * 100, duration: p.inference_ms, review: inBand(p.confidence), thumb: url,
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
      if (input.current) input.current.value = "";
    }
  }

  return (
    <div className="page-content">
      <div className="live-header">
        <div>
          <span className="section-kicker">INSPECCIÓN ACTIVA</span>
          <h2>Inspección de pieza</h2>
          <p>Sube la foto del machete: el servicio devuelve el veredicto.</p>
        </div>
        <div className="station-tabs">
          {stations.map((item) => (
            <button key={item.id} disabled={!item.live} title={item.live ? "" : "Estación diseñada, no implementada"}
              className={item.live ? "tab-active" : ""}>
              <i /> {item.id}<span>{item.name}</span>
            </button>
          ))}
        </div>
        <input ref={input} type="file" accept="image/*" capture="environment" hidden onChange={(e) => run(e.target.files?.[0])} />
        <button className="secondary-button" onClick={() => input.current?.click()} disabled={loading}>
          <Upload size={17} /> {loading ? "Analizando…" : "Subir foto"}
        </button>
      </div>
      <section className="live-layout">
        <div className="panel video-panel" onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); run(e.dataTransfer.files?.[0]); }}>
          <PhotoView src={src} pred={pred} loading={loading} />
          <div className="video-footer">
            <span><Camera size={16} /> {fileName || "Sin imagen"}</span>
            <span><Gauge size={16} /> {pred ? `${pred.image_size[0]}×${pred.image_size[1]} px` : "—"}</span>
            <span><Activity size={16} /> Modo {info.mode}{info.mode === "a" ? " (aprobado / defecto)" : ""}</span>
          </div>
        </div>
        <div className="live-results">
          {error && <p className="form-error">{error}</p>}
          <div className={`verdict-card ${bad ? "verdict-defect" : ""}`}>
            <div className="verdict-top">
              <span>VEREDICTO</span>
              {loading && <span className="processing"><i /> Procesando</span>}
            </div>
            <div className="verdict-main">
              <div className="verdict-icon">{bad ? <XCircle size={32} /> : <Check size={34} />}</div>
              <div>
                <strong>{pred ? pred.verdict : "—"}</strong>
                <p>{!pred ? "Esperando una foto" : lowConf ? "Baja confianza: revisión manual de QA" : bad ? "Requiere revisión" : "Pieza aprobada"}</p>
              </div>
            </div>
            <div className="confidence">
              <div>
                <span>Confianza del modelo</span>
                <strong>{pred ? pct(pred.confidence * 100) : "—"}</strong>
              </div>
              <div className="confidence-track"><i style={{ width: pred ? `${pred.confidence * 100}%` : "0%" }} /></div>
            </div>
          </div>
          <div className="panel result-details">
            <h3>Detalle de inspección</h3>
            <dl>
              <div><dt>Estación</dt><dd>PC12 · Inyectado</dd></div>
              <div><dt>Tipo de defecto</dt><dd className={bad ? "danger-text" : ""}>{current?.defect ?? "—"}</dd></div>
              <div><dt>Modelo</dt><dd>{info.model} · {info.model_version}</dd></div>
              <div><dt>Tiempo de inferencia</dt><dd>{pred ? `${pred.inference_ms} ms` : "—"}</dd></div>
              <div><dt>Registro</dt><dd>{rowId ?? "—"}</dd></div>
            </dl>
          </div>
          <button className="review-button" disabled={!current || current.review} onClick={() => rowId && onReview(rowId)}>
            {current?.review ? "Marcada para revisión manual" : "Marcar para revisión manual"}
          </button>
        </div>
      </section>
      <section className="panel queue-panel">
        <div className="panel-heading">
          <div>
            <h3>Últimas piezas procesadas</h3>
            <p>Esta sesión en PC12</p>
          </div>
          <span className="live-count"><i /> {rows.length} en la sesión</span>
        </div>
        <div className="inspection-strip">
          {rows.slice(0, 5).map((row) => (
            <div className="inspection-thumb" key={row.id}>
              {row.thumb && <img src={row.thumb} alt={row.id} style={{ width: "100%", height: 64, objectFit: "cover", borderRadius: 8 }} />}
              <span>{row.time}</span>
              <ResultBadge result={row.result} />
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

function exportCsv(rows: Inspection[]) {
  const head = "registro,hora,estacion,resultado,defecto,confianza_pct,latencia_ms,revision";
  const body = rows.map((r) => [r.id, r.time, r.station, r.result, `"${r.defect}"`, r.confidence.toFixed(1), r.duration, r.review ? "si" : "no"].join(","));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([[head, ...body].join("\n")], { type: "text/csv" }));
  a.download = "historial_pc12.csv";
  a.click();
}

function HistoryView({ all }: { all: Inspection[] }) {
  const [station, setStation] = useState("Todas");
  const [result, setResult] = useState("Todos");
  const [search, setSearch] = useState("");
  const rows = useMemo(
    () =>
      all.filter(
        (row) =>
          (station === "Todas" || row.station === station) &&
          (result === "Todos" || row.result === result) &&
          (row.id.toLowerCase().includes(search.toLowerCase()) ||
            row.defect.toLowerCase().includes(search.toLowerCase())),
      ),
    [all, station, result, search],
  );
  return (
    <div className="page-content">
      <div className="welcome-row">
        <div>
          <span className="section-kicker">TRAZABILIDAD</span>
          <h2>Historial de inspecciones</h2>
          <p>Consulta y filtra todos los resultados registrados.</p>
        </div>
        <button className="secondary-button" onClick={() => exportCsv(all)} disabled={!all.length}>
          <ArrowRight size={17} /> Exportar CSV
        </button>
      </div>
      <section className="panel filter-panel">
        <div className="search-box">
          <Search size={18} />
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Buscar registro o defecto…"
          />
        </div>
        <label>
          <span>Estación</span>
          <select value={station} onChange={(event) => setStation(event.target.value)}>
            <option>Todas</option>
            <option>PC08</option>
            <option>PC10</option>
            <option>PC12</option>
          </select>
        </label>
        <label>
          <span>Resultado</span>
          <select value={result} onChange={(event) => setResult(event.target.value)}>
            <option>Todos</option>
            <option>OK</option>
            <option>Defecto</option>
          </select>
        </label>
        <label>
          <span>Fecha</span>
          <select>
            <option>Esta sesión</option>
          </select>
        </label>
        <button className="filter-button">
          <Filter size={17} /> Filtros
        </button>
      </section>
      <section className="panel history-table">
        <div className="panel-heading">
          <div>
            <h3>{rows.length} inspecciones</h3>
            <p>Solo PC12; el historial se reinicia al recargar la página</p>
          </div>
          <span className="sync-time">
            <Clock3 size={15} /> Actualizado ahora
          </span>
        </div>
        <InspectionTable rows={rows} />
        {rows.length === 0 && (
          <div className="empty-state">
            <Search size={28} />
            <strong>Sin resultados</strong>
            <span>Prueba con otros filtros de búsqueda.</span>
          </div>
        )}
      </section>
    </div>
  );
}

function AppShell({ creds, info, onLogout }: { creds: Creds; info: Info; onLogout: () => void }) {
  const [view, setView] = useState<ViewId>("dashboard");
  const [menu, setMenu] = useState(false);
  const [rows, setRows] = useState<Inspection[]>([]); // más reciente primero
  const titles: Record<ViewId, string> = { dashboard: "Vista general", live: "Inspección en vivo", history: "Historial" };
  return (
    <div className="app-shell">
      <Sidebar active={view} onChange={setView} open={menu} onClose={() => setMenu(false)} user={creds.user} />
      <div className="main-shell">
        <Header title={titles[view]} onMenu={() => setMenu(true)} onLogout={onLogout} />
        {view === "dashboard" && <Dashboard rows={rows} info={info} onNavigate={setView} />}
        {view === "live" && (
          <LiveView creds={creds} info={info} rows={rows}
            onResult={(r) => setRows((x) => [r, ...x])}
            onReview={(id) => setRows((x) => x.map((r) => (r.id === id ? { ...r, review: true } : r)))} />
        )}
        {view === "history" && <HistoryView all={rows} />}
      </div>
    </div>
  );
}

export default function App() {
  const [session, setSession] = useState<{ creds: Creds; info: Info } | null>(null);
  return session ? (
    <AppShell creds={session.creds} info={session.info} onLogout={() => setSession(null)} />
  ) : (
    <Login onLogin={(creds, info) => setSession({ creds, info })} />
  );
}
