"""Modern observability-style dashboard template with brand logo, dynamic themes, and Apache ECharts."""

from __future__ import annotations


def render_dashboard_html(mode: str = "server") -> str:
    """Return full HTML/CSS/JS dashboard for 'server' (live API) or 'static' (data.json)."""
    is_server = mode == "server"
    badge_text = "Live SQLite + HGB Engine" if is_server else "Static Production Bundle"
    fig_prefix = "/figures/" if is_server else "./figures/"
    smart_subtitle = (
        "Live inference via trained <strong>HistGradientBoostingClassifier</strong> (ROC-AUC <strong>0.902</strong> on future 2023-05-31 holdout). Drag sliders for real-time risk scoring."
        if is_server
        else "Live client-side scoring via exported <strong>Logistic Regression (log1p, PR-AUC 0.203, ROC-AUC 0.872)</strong> weights. Drag sliders for real-time risk scoring."
    )
    sql_note = (
        "Run live read-only <code>SELECT</code> queries against <code>backblaze_h1_2023.db</code> (4.46 GB, 43.3M snapshots)."
        if is_server
        else "Explore pre-aggregated SQL views materialized from <code>backblaze_h1_2023.db</code> (79 models, failed vs. healthy cohorts, 181-day timeline)."
    )

    fig1_details_html = (
        f"""
        <details class="glass-card p-4">
          <summary class="cursor-pointer text-sm font-bold">Static 6-Model Theory vs. Experiment Grid (Matplotlib PNG)</summary>
          <img src="{fig_prefix}fig1_km_vs_parametric.png" alt="KM vs Parametric" class="w-full rounded-xl mt-3 bg-white p-2" />
        </details>
        """
        if is_server
        else ""
    )
    sql_controls_html = (
        """
        <div class="flex flex-wrap gap-2 mb-3">
          <button class="chip-btn" onclick="setSql('SELECT model_name, capacity_tb, total_drives, failed_drives, afr_pct, mean_entry_days FROM model_summary ORDER BY failed_drives DESC LIMIT 20;')">Top 20 Models by Failures</button>
          <button class="chip-btn" onclick="setSql('SELECT failed, COUNT(*) AS drives, ROUND(AVG(exit_poh)/24.0, 1) AS avg_age_days, ROUND(AVG(max_smart_5), 2) AS avg_reallocated, ROUND(AVG(max_smart_187), 2) AS avg_uncorr FROM drive_lifecycles GROUP BY failed;')">Failed vs. Healthy SMART Means</button>
          <button class="chip-btn" onclick="setSql('SELECT obs_date, COUNT(*) AS snapshots, SUM(failure) AS daily_failures FROM daily_snapshots GROUP BY obs_date ORDER BY obs_date DESC LIMIT 20;')">Latest 20 Daily Snapshots</button>
          <button class="chip-btn" onclick="setSql('SELECT model_name, capacity_tb, total_drives, failed_drives, afr_pct FROM model_summary WHERE total_drives >= 1000 ORDER BY afr_pct DESC LIMIT 15;')">Highest AFR (&ge;1k Drives)</button>
        </div>
        <textarea id="sql-input" rows="3" spellcheck="false" class="w-full rounded-xl p-3 font-mono text-xs border outline-none transition" style="background:var(--surface-2); border-color:var(--border); color:var(--text);">SELECT model_name, capacity_tb, total_drives, failed_drives, afr_pct, mean_entry_days FROM model_summary ORDER BY failed_drives DESC LIMIT 20;</textarea>
        <div class="flex flex-wrap items-center gap-3 mt-3">
          <button class="btn-accent" onclick="runSql()"><i data-lucide="play" class="w-4 h-4"></i> Execute Query</button>
          <button class="btn-ghost" onclick="exportSqlCsv()"><i data-lucide="download" class="w-4 h-4"></i> Export CSV</button>
          <span id="sql-status" class="text-xs font-mono" style="color:var(--muted);"></span>
        </div>
        """
        if is_server
        else """
        <div class="flex flex-wrap items-center gap-2 mb-3">
          <button class="chip-btn active" onclick="showSqlView('model_summary', this)">All 79 Models Summary</button>
          <button class="chip-btn" onclick="showSqlView('failed_vs_healthy', this)">Failed vs. Healthy SMART Means</button>
          <button class="chip-btn" onclick="showSqlView('daily_counts', this)">181-Day Snapshot Timeline</button>
          <button class="btn-ghost ml-auto" onclick="exportSqlCsv()"><i data-lucide="download" class="w-4 h-4"></i> Export CSV</button>
        </div>
        <div id="sql-status" class="text-xs font-mono mb-3" style="color:var(--muted);"></div>
        """
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="midnight">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Reliability and Failure Predictor</title>
  <link rel="icon" type="image/webp" href="{fig_prefix}logo_mark.webp" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/lucide@latest/dist/umd/lucide.min.js"></script>
  <style>
    :root {{
      --bg: #0b111b;
      --bg-glow: radial-gradient(900px 520px at 18% -8%, rgba(56, 189, 248, 0.16), transparent 62%),
                 radial-gradient(850px 480px at 88% 8%, rgba(251, 146, 60, 0.12), transparent 58%);
      --sidebar: #0e1624;
      --surface: rgba(17, 26, 40, 0.84);
      --surface-solid: #111a28;
      --surface-2: #0a101a;
      --border: rgba(148, 163, 184, 0.15);
      --border-strong: rgba(56, 189, 248, 0.35);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --teal: #2dd4bf;
      --coral: #fb923c;
      --amber: #f59e0b;
      --red: #f43f5e;
      --green: #10b981;
    }}
    html[data-theme="aurora"] {{
      --bg: #071315;
      --bg-glow: radial-gradient(900px 520px at 18% -8%, rgba(45, 212, 191, 0.18), transparent 62%),
                 radial-gradient(850px 480px at 88% 8%, rgba(16, 185, 129, 0.14), transparent 58%);
      --sidebar: #0a1a1d;
      --surface: rgba(13, 30, 34, 0.84);
      --surface-solid: #0d1e22;
      --surface-2: #061012;
      --border: rgba(94, 234, 212, 0.15);
      --border-strong: rgba(45, 212, 191, 0.40);
      --accent: #2dd4bf;
      --teal: #34d399;
      --coral: #fbbf24;
    }}
    html[data-theme="daylight"] {{
      --bg: #f1f5f9;
      --bg-glow: radial-gradient(900px 520px at 18% -8%, rgba(2, 132, 199, 0.10), transparent 62%),
                 radial-gradient(850px 480px at 88% 8%, rgba(249, 115, 22, 0.08), transparent 58%);
      --sidebar: #ffffff;
      --surface: rgba(255, 255, 255, 0.92);
      --surface-solid: #ffffff;
      --surface-2: #f8fafc;
      --border: rgba(15, 23, 42, 0.10);
      --border-strong: rgba(2, 132, 199, 0.35);
      --text: #0f172a;
      --muted: #475569;
      --accent: #0284c7;
      --teal: #0d9488;
      --coral: #ea580c;
    }}
    body {{
      font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg);
      background-image: var(--bg-glow);
      background-attachment: fixed;
      color: var(--text);
      transition: background-color 0.25s ease, color 0.25s ease;
    }}
    .font-mono {{ font-family: "JetBrains Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    .glass-card {{
      background: var(--surface);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: 0 14px 34px -14px rgba(0, 0, 0, 0.45);
      transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    .glass-card:hover {{ border-color: var(--border-strong); }}
    .kpi-card {{
      position: relative; overflow: hidden;
      background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 18px;
      transition: transform 0.18s ease, border-color 0.18s ease;
    }}
    .kpi-card:hover {{ transform: translateY(-2px); border-color: var(--border-strong); }}
    .kpi-card::after {{
      content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
      background: linear-gradient(90deg, var(--accent), var(--teal), var(--coral));
    }}
    .nav-item {{
      display: flex; align-items: center; gap: 11px; width: 100%;
      padding: 10px 13px; border-radius: 11px; font-size: 0.875rem; font-weight: 600;
      color: var(--muted); border: 1px solid transparent; background: transparent;
      cursor: pointer; transition: all 0.16s ease; text-align: left;
    }}
    .nav-item:hover {{ color: var(--text); background: rgba(56, 189, 248, 0.08); }}
    .nav-item.active {{
      color: #fff;
      background: linear-gradient(135deg, var(--accent), var(--teal));
      box-shadow: 0 8px 20px -8px rgba(45, 212, 191, 0.55);
    }}
    .btn-accent {{
      display: inline-flex; align-items: center; gap: 7px;
      background: linear-gradient(135deg, var(--accent), var(--teal));
      color: #08101c; font-weight: 700; font-size: 0.84rem;
      padding: 8px 15px; border-radius: 10px; border: none; cursor: pointer;
      transition: filter 0.16s ease, transform 0.16s ease;
    }}
    .btn-accent:hover {{ filter: brightness(1.08); transform: translateY(-1px); }}
    .btn-ghost {{
      display: inline-flex; align-items: center; gap: 6px;
      background: var(--surface-2); color: var(--text); font-weight: 600; font-size: 0.82rem;
      padding: 8px 13px; border-radius: 10px; border: 1px solid var(--border); cursor: pointer;
      transition: border-color 0.16s ease;
    }}
    .btn-ghost:hover {{ border-color: var(--border-strong); }}
    .chip-btn {{
      background: var(--surface-2); color: var(--muted); border: 1px solid var(--border);
      padding: 6px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; cursor: pointer;
      transition: all 0.15s ease;
    }}
    .chip-btn:hover {{ color: var(--text); border-color: var(--border-strong); }}
    .chip-btn.active {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border-color: var(--border-strong); }}
    .tab-panel {{ display: none; animation: slideUp 0.22s ease; }}
    .tab-panel.active {{ display: block; }}
    @keyframes slideUp {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: translateY(0); }} }}

    .table-wrap {{ max-height: 410px; overflow: auto; border: 1px solid var(--border); border-radius: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
    th {{
      position: sticky; top: 0; z-index: 2; background: var(--surface-solid);
      color: var(--muted); font-weight: 700; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em;
      padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; cursor: pointer; user-select: none;
    }}
    th:hover {{ color: var(--accent); }}
    td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); }}
    tr.row-click {{ cursor: pointer; }}
    tr:hover td {{ background: rgba(56, 189, 248, 0.06); }}

    .pill {{ display: inline-flex; align-items: center; gap: 4px; padding: 3px 9px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
    .pill-weib {{ background: rgba(251, 146, 60, 0.16); color: var(--coral); border: 1px solid rgba(251, 146, 60, 0.35); }}
    .pill-exp {{ background: rgba(16, 185, 129, 0.16); color: var(--green); border: 1px solid rgba(16, 185, 129, 0.32); }}
    .pill-red {{ background: rgba(244, 63, 94, 0.16); color: var(--red); border: 1px solid rgba(244, 63, 94, 0.35); }}
    .pill-blue {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35); }}

    input[type="range"] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
    .dot-live {{
      width: 8px; height: 8px; border-radius: 50%; background: var(--green);
      animation: pingGlow 2s infinite;
    }}
    @keyframes pingGlow {{
      0% {{ box-shadow: 0 0 0 0 rgba(16,185,129,0.65); }}
      70% {{ box-shadow: 0 0 0 8px rgba(16,185,129,0); }}
      100% {{ box-shadow: 0 0 0 0 rgba(16,185,129,0); }}
    }}
  </style>
</head>
<body class="min-h-screen flex flex-col lg:flex-row">

  <!-- LEFT SIDEBAR -->
  <aside id="sidebar" class="w-full lg:w-72 shrink-0 flex flex-col justify-between border-b lg:border-b-0 lg:border-r" style="background:var(--sidebar); border-color:var(--border);">
    <div>
      <!-- Brand Lockup -->
      <div class="p-4 border-b" style="border-color:var(--border);">
        <div class="rounded-xl overflow-hidden border p-2.5 flex items-center gap-3" style="background:#0b111b; border-color:rgba(56,189,248,0.22);">
          <img src="{fig_prefix}logo_banner.webp" alt="Reliability and Failure Predictor Logo" class="w-full h-auto max-h-24 object-contain mx-auto" />
        </div>
        <div class="mt-3 flex items-center justify-between text-xs px-1">
          <span class="inline-flex items-center gap-1.5 font-semibold" style="color:var(--green);">
            <span class="dot-live"></span> {badge_text}
          </span>
          <span class="font-mono" style="color:var(--muted);">H1 2023</span>
        </div>
      </div>

      <!-- Navigation -->
      <nav class="p-3 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-1 gap-1.5">
        <button class="nav-item active" data-tab="overview" onclick="showTab('overview', this)">
          <i data-lucide="activity" class="w-4 h-4 shrink-0"></i><span>Fleet &amp; Survival</span>
        </button>
        <button class="nav-item" data-tab="curves" onclick="showTab('curves', this)">
          <i data-lucide="trending-up" class="w-4 h-4 shrink-0"></i><span>KM &amp; Hazard Lab</span>
        </button>
        <button class="nav-item" data-tab="logrank" onclick="showTab('logrank', this)">
          <i data-lucide="git-compare" class="w-4 h-4 shrink-0"></i><span>Log-Rank &amp; ROI</span>
        </button>
        <button class="nav-item" data-tab="smart" onclick="showTab('smart', this)">
          <i data-lucide="cpu" class="w-4 h-4 shrink-0"></i><span>SMART Predictor</span>
          <span class="ml-auto text-[10px] font-mono px-1.5 py-0.5 rounded-full" style="background:rgba(251,146,60,0.2); color:var(--coral);">ML</span>
        </button>
        <button class="nav-item" data-tab="sql" onclick="showTab('sql', this)">
          <i data-lucide="database" class="w-4 h-4 shrink-0"></i><span>SQL Warehouse</span>
        </button>
      </nav>
    </div>

    <!-- Sidebar Footer: Theme Switcher & Fleet Summary -->
    <div class="p-4 border-t space-y-3 hidden lg:block" style="border-color:var(--border);">
      <div>
        <div class="text-[11px] font-bold uppercase tracking-wider mb-2" style="color:var(--muted);">Dynamic Theme</div>
        <div class="grid grid-cols-3 gap-1.5">
          <button class="chip-btn active text-center px-1.5 py-1.5" data-theme-btn="midnight" onclick="setTheme('midnight')">Midnight</button>
          <button class="chip-btn text-center px-1.5 py-1.5" data-theme-btn="aurora" onclick="setTheme('aurora')">Aurora</button>
          <button class="chip-btn text-center px-1.5 py-1.5" data-theme-btn="daylight" onclick="setTheme('daylight')">Daylight</button>
        </div>
      </div>
      <div class="rounded-xl p-3 border text-xs" style="background:var(--surface-2); border-color:var(--border);">
        <div class="font-semibold mb-1">Backblaze Drive Stats</div>
        <div style="color:var(--muted);">Q1 + Q2 2023 &bull; 181 Daily CSVs &bull; Left-Truncated Survival + SMART ML</div>
      </div>
    </div>
  </aside>

  <!-- MAIN WORKSPACE -->
  <div class="flex-1 flex flex-col min-w-0">
    <!-- Top Bar -->
    <header class="sticky top-0 z-30 px-5 py-3.5 border-b backdrop-blur-md flex flex-wrap items-center justify-between gap-3" style="background:var(--surface); border-color:var(--border);">
      <div class="flex items-center gap-3">
        <img src="{fig_prefix}logo_mark.webp" alt="Emblem" class="w-8 h-8 rounded-lg border" style="border-color:var(--border-strong);" />
        <div>
          <h1 class="text-base sm:text-lg font-extrabold tracking-tight leading-tight">Reliability and Failure Predictor</h1>
          <p class="text-xs" style="color:var(--muted);">Data Centre Disk Survival Analytics &bull; Weibull vs. Exponential MLE &bull; Next-30-Day SMART ML</p>
        </div>
      </div>
      <div class="flex items-center gap-2">
        <div class="lg:hidden flex gap-1">
          <button class="chip-btn" onclick="setTheme('midnight')">Midnight</button>
          <button class="chip-btn" onclick="setTheme('aurora')">Aurora</button>
          <button class="chip-btn" onclick="setTheme('daylight')">Light</button>
        </div>
        <button class="btn-ghost" onclick="exportSummaryCsv()">
          <i data-lucide="download" class="w-3.5 h-3.5"></i> Export Fits CSV
        </button>
      </div>
    </header>

    <main class="p-5 sm:p-6 max-w-[1440px] w-full mx-auto space-y-5">

      <!-- TAB 1: FLEET & SURVIVAL -->
      <section id="overview" class="tab-panel active space-y-5">
        <div id="kpi-grid" class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"></div>

        <!-- 181-Day Fleet Failure Pulse + Manufacturer Donut -->
        <div class="grid grid-cols-1 xl:grid-cols-3 gap-5">
          <div class="glass-card p-5 xl:col-span-2">
            <div class="flex items-center justify-between mb-2">
              <div>
                <h2 class="text-sm font-bold">181-Day Fleet Failure Telemetry Pulse (Q1 &ndash; Q2 2023)</h2>
                <p class="text-xs" style="color:var(--muted);">Daily observed failures across ~240k operational drives (interactive zoom &amp; hover)</p>
              </div>
              <span class="pill pill-blue font-mono">43.29M Snapshots</span>
            </div>
            <div id="ec-pulse" class="w-full h-64"></div>
          </div>
          <div class="glass-card p-5">
            <div class="mb-2">
              <h2 class="text-sm font-bold">Failures by Manufacturer</h2>
              <p class="text-xs" style="color:var(--muted);">Top 12 high-volume &amp; hotspot models</p>
            </div>
            <div id="ec-donut" class="w-full h-64"></div>
          </div>
        </div>

        <!-- AFR + Weibull Shape Interactive ECharts -->
        <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
          <div class="glass-card p-5">
            <div class="flex items-center justify-between mb-2">
              <h2 class="text-sm font-bold">Annualized Failure Rate (AFR %) by Drive Model</h2>
              <span class="text-xs" style="color:var(--muted);">Hover for drive &amp; failure counts</span>
            </div>
            <div id="ec-afr" class="w-full h-80"></div>
          </div>
          <div class="glass-card p-5">
            <div class="flex items-center justify-between mb-2">
              <h2 class="text-sm font-bold">Weibull Shape Parameter (k) &amp; Physics Regime</h2>
              <span class="text-xs" style="color:var(--muted);">k &gt; 1 Wear-Out vs. k = 1 Constant</span>
            </div>
            <div id="ec-shape" class="w-full h-80"></div>
          </div>
        </div>

        <!-- Filterable & Sortable Survival Table -->
        <div class="glass-card p-5">
          <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h2 class="text-base font-bold">Exponential vs. Weibull MLE &amp; Goodness-of-Fit Explorer</h2>
              <p class="text-xs" style="color:var(--muted);">Click any drive model row to inspect its Kaplan-Meier &amp; hazard curves</p>
            </div>
          </div>
          <div class="flex flex-wrap items-center gap-2.5 mb-4">
            <input id="model-search" type="search" placeholder="Search model (e.g. TOSHIBA, ST14000, HGST)..." oninput="renderFitsTable()"
                   class="flex-1 min-w-[210px] max-w-xs rounded-xl px-3 py-2 text-xs border outline-none" style="background:var(--surface-2); border-color:var(--border); color:var(--text);" />
            <button class="chip-btn active" onclick="setRegimeFilter('all', this)">All Models</button>
            <button class="chip-btn" onclick="setRegimeFilter('Weibull', this)">Wear-Out (Weibull k &gt; 1)</button>
            <button class="chip-btn" onclick="setRegimeFilter('Exponential', this)">Constant Hazard (Exp)</button>
            <select id="cap-filter" onchange="renderFitsTable()" class="rounded-xl px-3 py-2 text-xs border outline-none" style="background:var(--surface-2); border-color:var(--border); color:var(--text);">
              <option value="all">All Capacities</option>
            </select>
          </div>
          <div class="table-wrap">
            <table id="fits-table">
              <thead>
                <tr>
                  <th onclick="sortFits('model_name')">Model &#8693;</th>
                  <th onclick="sortFits('capacity_tb')">TB &#8693;</th>
                  <th onclick="sortFits('total_drives')">Drives &#8693;</th>
                  <th onclick="sortFits('failed_drives')">Failures &#8693;</th>
                  <th onclick="sortFits('afr_pct')">AFR % &#8693;</th>
                  <th onclick="sortFits('weib_shape_k')">Weibull k &#8693;</th>
                  <th onclick="sortFits('lrt_pvalue')">LRT p-val &#8693;</th>
                  <th>Best Fit</th>
                  <th>Failure Physics Regime</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 2: KM & HAZARD LAB -->
      <section id="curves" class="tab-panel space-y-5">
        <div class="glass-card p-5">
          <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h2 class="text-base font-bold">Multi-Model Survival S(t | T &gt; t0) &amp; Hazard h(t) Lab</h2>
              <p id="model-detail" class="text-xs mt-0.5" style="color:var(--muted);"></p>
            </div>
            <div class="flex flex-wrap gap-3 text-xs font-semibold">
              <label class="inline-flex items-center gap-1.5 cursor-pointer"><input type="checkbox" id="chk-km" checked onchange="renderCurves()" /> KM Empirical</label>
              <label class="inline-flex items-center gap-1.5 cursor-pointer"><input type="checkbox" id="chk-ci" checked onchange="renderCurves()" /> 95% CI</label>
              <label class="inline-flex items-center gap-1.5 cursor-pointer"><input type="checkbox" id="chk-weib" checked onchange="renderCurves()" /> Weibull MLE</label>
              <label class="inline-flex items-center gap-1.5 cursor-pointer"><input type="checkbox" id="chk-exp" checked onchange="renderCurves()" /> Exponential MLE</label>
            </div>
          </div>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-3 mb-4">
            <div>
              <label class="block text-xs font-semibold mb-1" style="color:var(--muted);">Primary Model (Cyan)</label>
              <select id="model-select-1" onchange="renderCurves()" class="w-full rounded-xl px-3 py-2 text-xs border outline-none" style="background:var(--surface-2); border-color:var(--border); color:var(--text);"></select>
            </div>
            <div>
              <label class="block text-xs font-semibold mb-1" style="color:var(--muted);">Overlay Comparison Model (Coral, Optional)</label>
              <select id="model-select-2" onchange="renderCurves()" class="w-full rounded-xl px-3 py-2 text-xs border outline-none" style="background:var(--surface-2); border-color:var(--border); color:var(--text);"></select>
            </div>
          </div>
          <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
            <div>
              <div class="text-xs font-bold mb-1.5" style="color:var(--muted);">Conditional Survival Curve (Zoomable)</div>
              <div id="ec-km" class="w-full h-80"></div>
            </div>
            <div>
              <div class="text-xs font-bold mb-1.5" style="color:var(--muted);">Instantaneous Annualized Hazard Rate h(t) (%/year)</div>
              <div id="ec-haz" class="w-full h-80"></div>
            </div>
          </div>
        </div>

        <div class="glass-card p-5">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
            <h2 class="text-base font-bold">Proactive Replacement Age Planner</h2>
            <span id="planner-badge" class="pill pill-blue font-mono">Age Horizon: 3.5 Years</span>
          </div>
          <div class="grid grid-cols-1 lg:grid-cols-3 gap-5 items-center">
            <div>
              <div class="flex justify-between text-xs font-semibold mb-1.5" style="color:var(--muted);">
                <span>Target Vault Drain Age</span>
                <span id="repl-age-val" class="font-mono" style="color:var(--text);">3.5 yrs (1,278 d)</span>
              </div>
              <input type="range" id="repl-age-slider" min="1.0" max="7.5" step="0.1" value="3.5" oninput="updatePlanner()" />
              <p class="text-xs mt-2" style="color:var(--muted);">Simulates conditional survival and hazard escalation from cohort baseline t0 for the selected primary drive model.</p>
            </div>
            <div id="planner-kpis" class="lg:col-span-2 grid grid-cols-1 sm:grid-cols-3 gap-3"></div>
          </div>
        </div>

        {fig1_details_html}
      </section>

      <!-- TAB 3: LOG-RANK & ROI -->
      <section id="logrank" class="tab-panel space-y-5">
        <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
          <div class="glass-card p-5">
            <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h2 class="text-base font-bold">Pairwise Log-Rank Hypothesis Tests</h2>
              <div class="flex gap-1.5">
                <button class="chip-btn active" onclick="filterLogRank('all', this)">All</button>
                <button class="chip-btn" onclick="filterLogRank('Age', this)">Age (POH)</button>
                <button class="chip-btn" onclick="filterLogRank('Fleet', this)">H1 Fleet</button>
              </div>
            </div>
            <div class="table-wrap">
              <table id="logrank-table">
                <thead>
                  <tr><th>Scale</th><th>Comparison</th><th>Obs</th><th>Exp</th><th>&chi;&sup2;</th><th>p-value</th><th>Verdict</th></tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
          <div class="glass-card p-5">
            <h2 class="text-base font-bold mb-1">Log-Rank &chi;&sup2; Test Statistic Magnitude</h2>
            <p class="text-xs mb-2" style="color:var(--muted);">Higher &chi;&sup2; indicates stronger divergence between model survival curves</p>
            <div id="ec-logrank" class="w-full h-80"></div>
          </div>
        </div>

        <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
          <div class="glass-card p-5 space-y-3">
            <h2 class="text-base font-bold">Data Centre Maintenance &amp; Procurement Playbook</h2>
            <div class="rounded-xl p-3.5 border" style="background:var(--surface-2); border-color:var(--border);">
              <span class="pill pill-red">Priority 1 &bull; Immediate Triage</span>
              <p class="text-xs mt-2" style="color:var(--muted);">Decommission <code>ST14000NM0138</code> (<strong>8.21% AFR</strong>, k=6.14, &chi;&sup2;=232.94 vs Toshiba 14 TB) and <code>ST12000NM0007</code> (<strong>7.90% AFR</strong>). Audit aging <code>ST8000NM0055</code> (4.92% AFR) &amp; <code>HGST HUH721212ALN604</code> (4.63% AFR).</p>
            </div>
            <div class="rounded-xl p-3.5 border" style="background:var(--surface-2); border-color:var(--border);">
              <span class="pill pill-weib">Priority 2 &bull; Wear-Out Vault Drains (k &gt; 1)</span>
              <p class="text-xs mt-2" style="color:var(--muted);">Schedule proactive replacement at <strong>3.0&ndash;3.5 power-on years</strong> for steep wear-out models: <code>ST14000NM001G</code> (k=5.05) and <code>HGST HUH721212ALN604</code> (k=5.54), and 3.5&ndash;4.0 years for <code>ST12000NM0008</code> (k=3.14).</p>
            </div>
            <div class="rounded-xl p-3.5 border" style="background:var(--surface-2); border-color:var(--border);">
              <span class="pill pill-exp">Priority 3 &bull; Procurement Standard</span>
              <p class="text-xs mt-2" style="color:var(--muted);">Retire legacy 4 TB <code>ST4000DM000</code> drives (3.79% AFR, p=4.67e-41 vs 14 TB Toshiba) and standardize 14&ndash;16 TB capacity on <code>TOSHIBA MG07ACA14TA</code> (1.29% AFR) and <code>ST16000NM001G</code> (0.74% AFR).</p>
            </div>
          </div>

          <div class="glass-card p-5">
            <h2 class="text-base font-bold mb-1">Interactive SMART Triage ROI Simulator</h2>
            <p class="text-xs mb-4" style="color:var(--muted);">Estimate monthly avoided rebuild &amp; outage savings from proactive SMART alerting</p>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div class="rounded-xl p-3 border" style="background:var(--surface-2); border-color:var(--border);">
                <div class="flex justify-between text-xs font-semibold mb-1" style="color:var(--muted);"><span>Fleet Size</span><span id="sim-fleet-val" class="font-mono" style="color:var(--text);">50,000</span></div>
                <input type="range" id="sim-fleet" min="5000" max="250000" step="5000" value="50000" oninput="updateRoi()" />
              </div>
              <div class="rounded-xl p-3 border" style="background:var(--surface-2); border-color:var(--border);">
                <div class="flex justify-between text-xs font-semibold mb-1" style="color:var(--muted);"><span>Proactive Swap Cost</span><span id="sim-swap-val" class="font-mono" style="color:var(--text);">$220</span></div>
                <input type="range" id="sim-swap" min="100" max="500" step="10" value="220" oninput="updateRoi()" />
              </div>
              <div class="rounded-xl p-3 border" style="background:var(--surface-2); border-color:var(--border);">
                <div class="flex justify-between text-xs font-semibold mb-1" style="color:var(--muted);"><span>Unplanned Failure Cost</span><span id="sim-fail-val" class="font-mono" style="color:var(--text);">$850</span></div>
                <input type="range" id="sim-fail" min="300" max="2500" step="50" value="850" oninput="updateRoi()" />
              </div>
              <div class="rounded-xl p-3 border" style="background:var(--surface-2); border-color:var(--border);">
                <div class="text-xs font-semibold mb-1" style="color:var(--muted);">Alert Policy</div>
                <select id="sim-tier" onchange="updateRoi()" class="w-full rounded-lg px-2.5 py-1.5 text-xs border outline-none" style="background:var(--surface-solid); border-color:var(--border); color:var(--text);">
                  <option value="top1">Top 1% Flagged (54.1% capture)</option>
                  <option value="top2">Top 2% Flagged (64.8% capture)</option>
                  <option value="top5">Top 5% Flagged (70.9% capture)</option>
                </select>
              </div>
            </div>
            <div id="roi-kpis" class="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-4"></div>
          </div>
        </div>
      </section>

      <!-- TAB 4: SMART PREDICTOR -->
      <section id="smart" class="tab-panel space-y-5">
        <div class="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div class="glass-card p-5 xl:col-span-7">
            <h2 class="text-base font-bold">Live 30-Day SMART Failure Risk Scorer</h2>
            <p class="text-xs mt-1 mb-3" style="color:var(--muted);">{smart_subtitle}</p>
            <div class="flex flex-wrap gap-2 mb-4">
              <button class="chip-btn" onclick="applyPreset('healthy')">Healthy 14 TB</button>
              <button class="chip-btn" onclick="applyPreset('aging')">Aging 4-Yr Drive</button>
              <button class="chip-btn" onclick="applyPreset('degrading')">Degrading Sectors</button>
              <button class="chip-btn" onclick="applyPreset('critical')">Critical Pre-Failure</button>
            </div>
            <div id="smart-sliders" class="grid grid-cols-1 sm:grid-cols-2 gap-3"></div>
          </div>

          <div class="glass-card p-5 xl:col-span-5 flex flex-col justify-between">
            <div>
              <h2 class="text-base font-bold mb-1">Predicted 30-Day Failure Risk</h2>
              <p class="text-xs mb-2" style="color:var(--muted);">Real-time telemetry score &amp; operational action tier</p>
              <div id="ec-gauge" class="w-full h-56"></div>
              <div class="rounded-xl p-4 border text-center" style="background:var(--surface-2); border-color:var(--border);">
                <div id="predict-tier-pill" class="mb-2"></div>
                <div id="predict-rec" class="text-xs" style="color:var(--muted);"></div>
              </div>
            </div>
            <div class="mt-4">
              <div class="text-xs font-bold mb-2" style="color:var(--muted);">Holdout Metrics (2023-05-31, n=245,693)</div>
              <div class="table-wrap" style="max-height:165px;">
                <table id="smart-metrics-table">
                  <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Recall@1%</th><th>Recall@5%</th></tr></thead>
                  <tbody></tbody>
                </table>
              </div>
            </div>
          </div>
        </div>

        <div class="grid grid-cols-1 xl:grid-cols-3 gap-5">
          <div class="glass-card p-5">
            <h2 class="text-sm font-bold mb-2">Top Predictive SMART Features (AUC Drop)</h2>
            <div id="ec-imp" class="w-full h-72"></div>
          </div>
          <div class="glass-card p-5">
            <h2 class="text-sm font-bold mb-2">Next-30-Day ROC Curves (Holdout 2023-05-31)</h2>
            <div id="ec-roc" class="w-full h-72"></div>
          </div>
          <div class="glass-card p-5">
            <h2 class="text-sm font-bold mb-2">Precision-Recall Curves (0.133% Baseline)</h2>
            <div id="ec-pr" class="w-full h-72"></div>
          </div>
        </div>
      </section>

      <!-- TAB 5: SQL WAREHOUSE -->
      <section id="sql" class="tab-panel space-y-5">
        <div class="glass-card p-5">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
            <h2 class="text-base font-bold">SQLite Warehouse Explorer</h2>
            <span class="text-xs" style="color:var(--muted);">{sql_note}</span>
          </div>
          {sql_controls_html}
          <div class="table-wrap mt-4"><table id="sql-table"></table></div>
        </div>
      </section>

    </main>
  </div>

  <script>
    const MODE = "{mode}";
    let DATA = null;
    let currentRegime = "all";
    let sortCol = "failed_drives";
    let sortAsc = false;
    let currentLogRankFilter = "all";
    let lastSqlData = {{ columns: [], rows: [] }};
    let predictTimer = null;
    const CHARTS = {{}};

    const SMART_CONTROLS = [
      {{ id: "capacity_tb", label: "Capacity (TB)", min: 4, max: 20, step: 2, val: 14 }},
      {{ id: "smart_9_curr", label: "Power-On Hours (smart_9)", min: 0, max: 75000, step: 500, val: 18000 }},
      {{ id: "smart_240_curr", label: "Head Flying Hrs (smart_240)", min: 0, max: 75000, step: 500, val: 17500 }},
      {{ id: "smart_5_curr", label: "Reallocated Sectors (smart_5)", min: 0, max: 500, step: 1, val: 0 }},
      {{ id: "smart_5_delta14", label: "smart_5 14d Delta", min: 0, max: 150, step: 1, val: 0 }},
      {{ id: "smart_187_curr", label: "Reported Uncorr. (smart_187)", min: 0, max: 100, step: 1, val: 0 }},
      {{ id: "smart_197_curr", label: "Pending Sectors (smart_197)", min: 0, max: 100, step: 1, val: 0 }},
      {{ id: "smart_198_curr", label: "Uncorrectable Sect. (smart_198)", min: 0, max: 100, step: 1, val: 0 }},
      {{ id: "smart_193_curr", label: "Load/Unload Cycles (smart_193)", min: 0, max: 50000, step: 250, val: 1500 }},
      {{ id: "smart_194_max14", label: "Max Temp 14d °C (smart_194)", min: 18, max: 58, step: 1, val: 34 }}
    ];

    function cssVar(name) {{
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }}

    function getChart(id) {{
      const el = document.getElementById(id);
      if (!el) return null;
      if (!CHARTS[id]) CHARTS[id] = echarts.init(el, null, {{ renderer: "svg" }});
      return CHARTS[id];
    }}

    function resizeAllCharts() {{
      Object.values(CHARTS).forEach(c => c && c.resize());
    }}
    window.addEventListener("resize", resizeAllCharts);

    function setTheme(themeName) {{
      document.documentElement.setAttribute("data-theme", themeName);
      localStorage.setItem("rfp_theme_v2", themeName);
      document.querySelectorAll("[data-theme-btn]").forEach(b => {{
        b.classList.toggle("active", b.getAttribute("data-theme-btn") === themeName);
      }});
      if (DATA) renderAllCharts();
    }}

    function showTab(id, btn) {{
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("active"));
      document.getElementById(id).classList.add("active");
      if (btn) btn.classList.add("active");
      else document.querySelector(`.nav-item[data-tab="${{id}}"]`)?.classList.add("active");
      setTimeout(resizeAllCharts, 40);
    }}

    function buildSmartSliders() {{
      document.getElementById("smart-sliders").innerHTML = SMART_CONTROLS.map(c => `
        <div class="rounded-xl p-3 border" style="background:var(--surface-2); border-color:var(--border);">
          <div class="flex justify-between text-xs font-semibold mb-1.5" style="color:var(--muted);">
            <span>${{c.label}}</span>
            <span class="font-mono" style="color:var(--text);" id="val_${{c.id}}">${{c.val.toLocaleString()}}</span>
          </div>
          <input type="range" id="rng_${{c.id}}" min="${{c.min}}" max="${{c.max}}" step="${{c.step}}" value="${{c.val}}"
                 oninput="syncSmartInput('${{c.id}}', this.value)" />
        </div>
      `).join("");
    }}

    function syncSmartInput(id, val) {{
      document.getElementById("val_" + id).textContent = parseFloat(val).toLocaleString();
      clearTimeout(predictTimer);
      predictTimer = setTimeout(predictSmart, 55);
    }}

    function applyPreset(kind) {{
      const presets = {{
        healthy: {{ capacity_tb: 14, smart_9_curr: 12000, smart_240_curr: 11800, smart_5_curr: 0, smart_5_delta14: 0, smart_187_curr: 0, smart_197_curr: 0, smart_198_curr: 0, smart_193_curr: 900, smart_194_max14: 33 }},
        aging: {{ capacity_tb: 12, smart_9_curr: 38000, smart_240_curr: 37500, smart_5_curr: 2, smart_5_delta14: 0, smart_187_curr: 0, smart_197_curr: 0, smart_198_curr: 0, smart_193_curr: 6500, smart_194_max14: 37 }},
        degrading: {{ capacity_tb: 12, smart_9_curr: 32000, smart_240_curr: 31800, smart_5_curr: 32, smart_5_delta14: 10, smart_187_curr: 5, smart_197_curr: 8, smart_198_curr: 4, smart_193_curr: 4200, smart_194_max14: 41 }},
        critical: {{ capacity_tb: 8, smart_9_curr: 48000, smart_240_curr: 47900, smart_5_curr: 420, smart_5_delta14: 110, smart_187_curr: 35, smart_197_curr: 64, smart_198_curr: 40, smart_193_curr: 12000, smart_194_max14: 46 }}
      }};
      for (const [k, v] of Object.entries(presets[kind])) {{
        const el = document.getElementById("rng_" + k);
        if (el) {{
          el.value = v;
          document.getElementById("val_" + k).textContent = v.toLocaleString();
        }}
      }}
      predictSmart();
    }}

    async function init() {{
      if (window.lucide) lucide.createIcons();
      const savedTheme = localStorage.getItem("rfp_theme_v2");
      if (savedTheme) setTheme(savedTheme);
      buildSmartSliders();

      const res = await fetch(MODE === "server" ? "/api/overview" : "./data.json");
      DATA = await res.json();
      const k = DATA.kpis;
      document.getElementById("kpi-grid").innerHTML = [
        {{ label: "Daily Snapshots", value: k.total_snapshots.toLocaleString(), sub: `${{k.total_days}} daily CSVs (Q1 & Q2 2023)`, icon: "hard-drive" }},
        {{ label: "Monitored Drives", value: k.total_drives.toLocaleString(), sub: `${{k.total_models}} distinct drive models`, icon: "server" }},
        {{ label: "Observed Failures", value: k.total_failures.toLocaleString(), sub: `${{k.censoring_pct.toFixed(2)}}% right-censored`, icon: "alert-triangle" }},
        {{ label: "30-Day SMART AUC", value: k.best_roc_auc.toFixed(3), sub: `Top 1% catches ${{(k.recall_top1*100).toFixed(1)}}% failures`, icon: "shield-check" }}
      ].map(c => `
        <div class="kpi-card">
          <div class="flex items-center justify-between">
            <span class="text-[11px] font-bold uppercase tracking-wider" style="color:var(--muted);">${{c.label}}</span>
            <i data-lucide="${{c.icon}}" class="w-4 h-4" style="color:var(--accent);"></i>
          </div>
          <div class="text-2xl font-extrabold font-mono mt-2">${{c.value}}</div>
          <div class="text-xs mt-1" style="color:var(--muted);">${{c.sub}}</div>
        </div>
      `).join("");
      if (window.lucide) lucide.createIcons();

      const caps = [...new Set(DATA.fits.map(r => r.capacity_tb))].sort((a,b) => a - b);
      document.getElementById("cap-filter").innerHTML = `<option value="all">All Capacities</option>` + caps.map(c => `<option value="${{c}}">${{c}} TB</option>`).join("");

      renderFitsTable();
      populateModelSelects();
      renderLogRankTable();
      renderSmartTable();
      updateRoi();
      renderAllCharts();
      predictSmart();
      if (MODE === "server") runSql();
      else showSqlView("model_summary");
    }}

    function renderAllCharts() {{
      renderPulseChart();
      renderDonutChart();
      renderAfrChart();
      renderShapeChart();
      renderLogRankChart();
      renderImportanceChart();
      renderRocPrCharts();
      renderCurves();
    }}

    function tooltipStyle() {{
      return {{
        backgroundColor: cssVar("--surface-solid"),
        borderColor: cssVar("--border-strong"),
        textStyle: {{ color: cssVar("--text"), fontSize: 12 }}
      }};
    }}

    function renderPulseChart() {{
      const ch = getChart("ec-pulse");
      const rows = MODE === "server" ? (DATA.daily_counts || []) : (DATA.sql_views?.daily_counts || []);
      if (!ch || !rows.length) return;
      ch.setOption({{
        backgroundColor: "transparent",
        tooltip: {{ trigger: "axis", ...tooltipStyle() }},
        grid: {{ top: 18, left: 42, right: 16, bottom: 48 }},
        xAxis: {{
          type: "category", boundaryGap: false,
          data: rows.map(r => r.obs_date),
          axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}
        }},
        yAxis: {{
          type: "value",
          splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }},
          axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}
        }},
        dataZoom: [{{ type: "inside" }}, {{ type: "slider", height: 18, bottom: 6 }}],
        series: [{{
          name: "Daily Failures", type: "line", smooth: true, showSymbol: false,
          data: rows.map(r => r.daily_failures),
          lineStyle: {{ width: 2.2, color: cssVar("--coral") }},
          itemStyle: {{ color: cssVar("--coral") }},
          areaStyle: {{
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              {{ offset: 0, color: "rgba(251, 146, 60, 0.35)" }},
              {{ offset: 1, color: "rgba(56, 189, 248, 0.02)" }}
            ])
          }}
        }}]
      }});
    }}

    function renderDonutChart() {{
      const ch = getChart("ec-donut");
      if (!ch) return;
      const sums = {{ Seagate: 0, HGST: 0, Toshiba: 0 }};
      DATA.fits.forEach(r => {{
        if (r.model_name.startsWith("ST")) sums.Seagate += r.failed_drives;
        else if (r.model_name.startsWith("HGST")) sums.HGST += r.failed_drives;
        else sums.Toshiba += r.failed_drives;
      }});
      ch.setOption({{
        backgroundColor: "transparent",
        tooltip: {{ trigger: "item", ...tooltipStyle(), formatter: "{{b}}: <b>{{c}}</b> failures ({{d}}%)" }},
        legend: {{ bottom: 0, textStyle: {{ color: cssVar("--muted"), fontSize: 11 }} }},
        series: [{{
          type: "pie", radius: ["48%", "74%"], center: ["50%", "44%"],
          itemStyle: {{ borderRadius: 6, borderColor: cssVar("--surface-solid"), borderWidth: 2 }},
          label: {{ show: false }},
          data: [
            {{ value: sums.Seagate, name: "Seagate", itemStyle: {{ color: cssVar("--coral") }} }},
            {{ value: sums.HGST, name: "HGST", itemStyle: {{ color: cssVar("--accent") }} }},
            {{ value: sums.Toshiba, name: "Toshiba", itemStyle: {{ color: cssVar("--teal") }} }}
          ]
        }}]
      }});
    }}

    function renderAfrChart() {{
      const ch = getChart("ec-afr");
      if (!ch) return;
      const rows = [...DATA.fits].sort((a, b) => a.afr_pct - b.afr_pct);
      ch.setOption({{
        backgroundColor: "transparent",
        tooltip: {{
          trigger: "axis", axisPointer: {{ type: "shadow" }}, ...tooltipStyle(),
          formatter: p => {{
            const r = rows[p[0].dataIndex];
            return `<b>${{r.model_name}}</b><br/>AFR: <b>${{r.afr_pct.toFixed(2)}}%</b><br/>Failures: ${{r.failed_drives}} / ${{r.total_drives.toLocaleString()}} drives`;
          }}
        }},
        grid: {{ top: 10, left: 155, right: 44, bottom: 26 }},
        xAxis: {{
          type: "value",
          splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }},
          axisLabel: {{ color: cssVar("--muted"), fontSize: 10, formatter: "{{value}}%" }}
        }},
        yAxis: {{
          type: "category", data: rows.map(r => r.model_name),
          axisLabel: {{ color: cssVar("--text"), fontSize: 10 }}
        }},
        series: [{{
          type: "bar", barWidth: 14,
          data: rows.map(r => ({{
            value: r.afr_pct,
            itemStyle: {{
              borderRadius: [0, 6, 6, 0],
              color: r.model_name.startsWith("ST") ? cssVar("--coral") : (r.model_name.startsWith("HGST") ? cssVar("--accent") : cssVar("--teal"))
            }}
          }})),
          label: {{ show: true, position: "right", color: cssVar("--muted"), fontSize: 10, formatter: p => p.value.toFixed(2) + "%" }}
        }}]
      }});
    }}

    function renderShapeChart() {{
      const ch = getChart("ec-shape");
      if (!ch) return;
      const rows = [...DATA.fits].sort((a, b) => a.weib_shape_k - b.weib_shape_k);
      ch.setOption({{
        backgroundColor: "transparent",
        tooltip: {{
          trigger: "item", ...tooltipStyle(),
          formatter: p => {{
            const r = rows[p.dataIndex];
            return `<b>${{r.model_name}}</b><br/>Shape k: <b>${{r.weib_shape_k.toFixed(2)}}</b><br/>LRT p: ${{r.lrt_pvalue.toExponential(2)}}<br/>Selected: <b>${{r.better_model}}</b>`;
          }}
        }},
        grid: {{ top: 16, left: 155, right: 24, bottom: 30 }},
        xAxis: {{
          type: "value", min: 0, max: 7.5,
          splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }},
          axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}
        }},
        yAxis: {{
          type: "category", data: rows.map(r => r.model_name),
          axisLabel: {{ color: cssVar("--text"), fontSize: 10 }}
        }},
        series: [{{
          type: "scatter", symbolSize: 11,
          data: rows.map(r => ({{
            value: r.weib_shape_k,
            itemStyle: {{ color: r.lrt_pvalue < 0.05 ? cssVar("--coral") : cssVar("--green") }}
          }})),
          markLine: {{
            symbol: "none",
            lineStyle: {{ color: cssVar("--text"), type: "dashed", width: 1.4 }},
            label: {{ formatter: "k = 1 (Constant)", color: cssVar("--muted"), fontSize: 10 }},
            data: [{{ xAxis: 1.0 }}]
          }}
        }}]
      }});
    }}

    function setRegimeFilter(val, btn) {{
      currentRegime = val;
      btn.parentElement.querySelectorAll(".chip-btn").forEach(c => c.classList.remove("active"));
      btn.classList.add("active");
      renderFitsTable();
    }}

    function sortFits(col) {{
      if (sortCol === col) sortAsc = !sortAsc;
      else {{ sortCol = col; sortAsc = col === "model_name"; }}
      renderFitsTable();
    }}

    function renderFitsTable() {{
      const q = document.getElementById("model-search").value.toLowerCase();
      const cap = document.getElementById("cap-filter").value;
      const rows = DATA.fits.filter(r => {{
        if (q && !r.model_name.toLowerCase().includes(q)) return false;
        if (cap !== "all" && String(r.capacity_tb) !== cap) return false;
        if (currentRegime === "Weibull" && r.better_model !== "Weibull") return false;
        if (currentRegime === "Exponential" && r.better_model === "Weibull") return false;
        return true;
      }}).sort((a, b) => {{
        const va = a[sortCol], vb = b[sortCol];
        return sortAsc ? (va > vb ? 1 : -1) : (va < vb ? 1 : -1);
      }});

      document.querySelector("#fits-table tbody").innerHTML = rows.map(r => {{
        const isW = r.better_model === "Weibull";
        const pill = isW ? `<span class="pill pill-weib">Weibull</span>` : `<span class="pill pill-exp">${{r.better_model}}</span>`;
        const pStr = r.lrt_pvalue < 0.001 ? r.lrt_pvalue.toExponential(2) : r.lrt_pvalue.toFixed(3);
        return `<tr class="row-click" onclick="inspectModel('${{r.model_name}}')">
          <td><strong>${{r.model_name}}</strong></td>
          <td class="font-mono">${{r.capacity_tb}}</td>
          <td class="font-mono">${{r.total_drives.toLocaleString()}}</td>
          <td class="font-mono">${{r.failed_drives}}</td>
          <td class="font-mono">${{r.afr_pct.toFixed(2)}}%</td>
          <td class="font-mono">${{r.weib_shape_k.toFixed(2)}}</td>
          <td class="font-mono">${{pStr}}</td>
          <td>${{pill}}</td>
          <td class="text-xs">${{r.failure_regime}}</td>
        </tr>`;
      }}).join("");
    }}

    function inspectModel(name) {{
      document.getElementById("model-select-1").value = name;
      showTab("curves");
      renderCurves();
    }}

    function populateModelSelects() {{
      const opts = DATA.fits.map(r => `<option value="${{r.model_name}}">${{r.model_name}} (${{r.capacity_tb}} TB, AFR ${{r.afr_pct.toFixed(2)}}%, k=${{r.weib_shape_k.toFixed(2)}})</option>`).join("");
      const s1 = document.getElementById("model-select-1");
      const s2 = document.getElementById("model-select-2");
      s1.innerHTML = opts;
      s2.innerHTML = `<option value="">-- None --</option>` + opts;
      s1.value = DATA.fits[2]?.model_name || DATA.fits[0].model_name;
      s2.value = DATA.fits[3]?.model_name || "";
    }}

    function normalizeKmPoints(meta, rawPts) {{
      const t0 = meta.t0_days, k = meta.weib_shape_k, lam = meta.weib_scale_days, rate = meta.exp_rate_per_day;
      return (rawPts || []).map(p => {{
        const t = Array.isArray(p) ? p[0] : p.time_days;
        const surv = Array.isArray(p) ? p[1] : p.survival;
        const lo = Array.isArray(p) ? p[2] : p.ci_lower;
        const hi = Array.isArray(p) ? p[3] : p.ci_upper;
        const sW = Array.isArray(p) ? Math.exp(-(Math.pow(t / lam, k) - Math.pow(t0 / lam, k))) : p.s_weibull;
        const sE = Array.isArray(p) ? Math.exp(-rate * (t - t0)) : p.s_exp;
        return {{ time_days: t, survival: surv, ci_lower: lo, ci_upper: hi, s_weibull: sW, s_exp: sE }};
      }});
    }}

    async function fetchModelCurve(name) {{
      if (!name) return null;
      if (MODE === "server") {{
        const r = await fetch("/api/survival?model=" + encodeURIComponent(name));
        const d = await r.json();
        return {{ meta: d.meta, points: normalizeKmPoints(d.meta, d.points) }};
      }}
      const meta = DATA.fits.find(f => f.model_name === name);
      return {{ meta, points: normalizeKmPoints(meta, DATA.km_by_model[name]) }};
    }}

    async function renderCurves() {{
      const m1 = document.getElementById("model-select-1").value;
      const m2 = document.getElementById("model-select-2").value;
      if (!m1) return;
      const [d1, d2] = await Promise.all([fetchModelCurve(m1), fetchModelCurve(m2)]);
      if (!d1) return;

      const meta1 = d1.meta;
      document.getElementById("model-detail").innerHTML =
        `<strong>${{meta1.model_name}}</strong>: t0=${{meta1.t0_days.toFixed(0)}}d, max=${{meta1.max_age_days.toFixed(0)}}d, ` +
        `Weibull k=<strong>${{meta1.weib_shape_k.toFixed(2)}}</strong>, LRT p=<strong>${{meta1.lrt_pvalue.toExponential(2)}}</strong>` +
        (d2 ? ` &nbsp;|&nbsp; Overlay: <strong>${{d2.meta.model_name}}</strong> (k=${{d2.meta.weib_shape_k.toFixed(2)}}, AFR=${{d2.meta.afr_pct.toFixed(2)}}%)` : "");

      const showKm = document.getElementById("chk-km").checked;
      const showCi = document.getElementById("chk-ci").checked;
      const showW = document.getElementById("chk-weib").checked;
      const showE = document.getElementById("chk-exp").checked;

      const kmCh = getChart("ec-km");
      const series = [];
      if (showKm) series.push({{ name: `${{m1}} KM`, type: "line", step: "end", showSymbol: false, data: d1.points.map(p => [p.time_days, p.survival]), lineStyle: {{ width: 2.5, color: cssVar("--accent") }} }});
      if (showCi) {{
        series.push({{ name: `${{m1}} CI Upper`, type: "line", step: "end", showSymbol: false, data: d1.points.map(p => [p.time_days, p.ci_upper]), lineStyle: {{ width: 0.8, type: "dotted", color: cssVar("--accent"), opacity: 0.45 }} }});
        series.push({{ name: `${{m1}} CI Lower`, type: "line", step: "end", showSymbol: false, data: d1.points.map(p => [p.time_days, p.ci_lower]), lineStyle: {{ width: 0.8, type: "dotted", color: cssVar("--accent"), opacity: 0.45 }} }});
      }}
      if (showW) series.push({{ name: `${{m1}} Weibull`, type: "line", smooth: true, showSymbol: false, data: d1.points.map(p => [p.time_days, p.s_weibull]), lineStyle: {{ width: 2.2, color: cssVar("--coral") }} }});
      if (showE) series.push({{ name: `${{m1}} Exponential`, type: "line", showSymbol: false, data: d1.points.map(p => [p.time_days, p.s_exp]), lineStyle: {{ width: 1.8, type: "dashed", color: cssVar("--green") }} }});

      if (d2 && d2.points.length) {{
        if (showKm) series.push({{ name: `${{m2}} KM`, type: "line", step: "end", showSymbol: false, data: d2.points.map(p => [p.time_days, p.survival]), lineStyle: {{ width: 2.3, color: "#a855f7" }} }});
        if (showW) series.push({{ name: `${{m2}} Weibull`, type: "line", smooth: true, showSymbol: false, data: d2.points.map(p => [p.time_days, p.s_weibull]), lineStyle: {{ width: 1.8, type: "dotted", color: "#f43f5e" }} }});
      }}

      kmCh.setOption({{
        backgroundColor: "transparent",
        tooltip: {{ trigger: "axis", ...tooltipStyle() }},
        legend: {{ top: 0, textStyle: {{ color: cssVar("--muted"), fontSize: 10 }} }},
        grid: {{ top: 34, left: 50, right: 16, bottom: 48 }},
        xAxis: {{ type: "value", scale: true, name: "Age (d)", nameTextStyle: {{ color: cssVar("--muted") }}, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
        yAxis: {{ type: "value", scale: true, axisLabel: {{ color: cssVar("--muted"), fontSize: 10, formatter: v => v.toFixed(3) }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
        dataZoom: [{{ type: "inside" }}, {{ type: "slider", height: 16, bottom: 6 }}],
        series
      }}, true);

      // Hazard trajectory EChart
      const hazCh = getChart("ec-haz");
      const models = [meta1, ...(d2 ? [d2.meta] : [])];
      const hazSeries = models.map((m, idx) => {{
        const pts = [];
        const t0 = Math.max(30, m.t0_days), t1 = m.max_age_days;
        for (let i = 0; i <= 60; i++) {{
          const t = t0 + (i / 60) * (t1 - t0);
          const h = (m.lrt_pvalue < 0.05 && m.weib_shape_k > 0.2)
            ? (m.weib_shape_k / m.weib_scale_days) * Math.pow(t / m.weib_scale_days, m.weib_shape_k - 1) * 36500
            : m.exp_rate_per_day * 36500;
          pts.push([Number(t.toFixed(1)), Number(h.toFixed(3))]);
        }}
        return {{
          name: m.model_name, type: "line", smooth: true, showSymbol: false, data: pts,
          lineStyle: {{ width: 2.6, color: idx === 0 ? cssVar("--accent") : cssVar("--coral") }}
        }};
      }});
      hazCh.setOption({{
        backgroundColor: "transparent",
        tooltip: {{ trigger: "axis", ...tooltipStyle() }},
        legend: {{ top: 0, textStyle: {{ color: cssVar("--muted"), fontSize: 10 }} }},
        grid: {{ top: 34, left: 48, right: 16, bottom: 32 }},
        xAxis: {{ type: "value", scale: true, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
        yAxis: {{ type: "value", axisLabel: {{ color: cssVar("--muted"), fontSize: 10, formatter: "{{value}}%" }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
        series: hazSeries
      }}, true);

      updatePlanner(meta1);
    }}

    function updatePlanner(metaOverride) {{
      const name = document.getElementById("model-select-1").value;
      const m = metaOverride || DATA.fits.find(f => f.model_name === name);
      if (!m) return;
      const yrs = parseFloat(document.getElementById("repl-age-slider").value);
      const t = yrs * 365.25;
      document.getElementById("repl-age-val").textContent = `${{yrs.toFixed(1)}} yrs (${{Math.round(t).toLocaleString()}} d)`;
      document.getElementById("planner-badge").textContent = `Age Horizon: ${{yrs.toFixed(1)}} Years`;

      const t0 = m.t0_days;
      let surv = 1.0, hazAfr = m.exp_rate_per_day * 36500;
      if (t > t0) {{
        if (m.lrt_pvalue < 0.05 && m.weib_shape_k > 0.2) {{
          surv = Math.exp(-(Math.pow(t / m.weib_scale_days, m.weib_shape_k) - Math.pow(t0 / m.weib_scale_days, m.weib_shape_k)));
          hazAfr = (m.weib_shape_k / m.weib_scale_days) * Math.pow(t / m.weib_scale_days, m.weib_shape_k - 1) * 36500;
        }} else {{
          surv = Math.exp(-m.exp_rate_per_day * (t - t0));
        }}
      }}
      const failPer1k = (1 - surv) * 1000;
      document.getElementById("planner-kpis").innerHTML = [
        {{ label: "Conditional Survival", value: `${{(surv*100).toFixed(2)}}%`, sub: `From baseline t0=${{t0.toFixed(0)}}d` }},
        {{ label: "Hazard at Target Age", value: `${{hazAfr.toFixed(2)}}%/yr`, sub: m.better_model + " fit" }},
        {{ label: "Failures / 1k Drives", value: failPer1k.toFixed(1), sub: t <= t0 ? "Inside baseline" : "Cumulative by horizon" }}
      ].map(c => `
        <div class="rounded-xl p-3.5 border" style="background:var(--surface-2); border-color:var(--border);">
          <div class="text-[11px] font-bold uppercase" style="color:var(--muted);">${{c.label}}</div>
          <div class="text-lg font-extrabold font-mono mt-1">${{c.value}}</div>
          <div class="text-[11px]" style="color:var(--muted);">${{c.sub}}</div>
        </div>
      `).join("");
    }}

    function filterLogRank(kind, btn) {{
      currentLogRankFilter = kind;
      btn.parentElement.querySelectorAll(".chip-btn").forEach(c => c.classList.remove("active"));
      btn.classList.add("active");
      renderLogRankTable();
    }}

    function renderLogRankTable() {{
      const rows = DATA.logrank.filter(r => currentLogRankFilter === "all" || r.scale.includes(currentLogRankFilter));
      document.querySelector("#logrank-table tbody").innerHTML = rows.map(r => {{
        const pStr = r.p_value < 0.001 ? r.p_value.toExponential(2) : r.p_value.toFixed(4);
        const sig = r.p_value < 0.05 ? `<span class="pill pill-red">Sig.</span>` : `<span class="pill pill-exp">n.s.</span>`;
        return `<tr>
          <td><span class="pill pill-blue">${{r.scale}}</span></td>
          <td class="text-xs font-semibold">${{r.comparison}}</td>
          <td class="font-mono">${{r.obs_group1.toFixed(0)}} vs ${{r.obs_group2.toFixed(0)}}</td>
          <td class="font-mono">${{r.exp_group1.toFixed(1)}} vs ${{r.exp_group2.toFixed(1)}}</td>
          <td class="font-mono">${{r.chi2_stat.toFixed(2)}}</td>
          <td class="font-mono">${{pStr}}</td>
          <td>${{sig}}</td>
        </tr>`;
      }}).join("");
    }}

    function renderLogRankChart() {{
      const ch = getChart("ec-logrank");
      if (!ch) return;
      const rows = DATA.logrank.filter(r => r.chi2_stat > 0);
      ch.setOption({{
        backgroundColor: "transparent",
        tooltip: {{ trigger: "axis", axisPointer: {{ type: "shadow" }}, ...tooltipStyle() }},
        grid: {{ top: 10, left: 210, right: 32, bottom: 26 }},
        xAxis: {{ type: "value", splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }}, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }} }},
        yAxis: {{ type: "category", data: rows.map(r => `${{r.comparison}} (${{r.scale.split(" ")[0]}})`), axisLabel: {{ color: cssVar("--text"), fontSize: 9.5 }} }},
        series: [{{
          type: "bar", barWidth: 12,
          data: rows.map(r => ({{
            value: Number(r.chi2_stat.toFixed(2)),
            itemStyle: {{ borderRadius: [0, 5, 5, 0], color: r.p_value < 0.05 ? cssVar("--coral") : cssVar("--muted") }}
          }}))
        }}]
      }});
    }}

    function updateRoi() {{
      const fleet = parseInt(document.getElementById("sim-fleet").value);
      const swap = parseInt(document.getElementById("sim-swap").value);
      const failCost = parseInt(document.getElementById("sim-fail").value);
      const tier = document.getElementById("sim-tier").value;
      document.getElementById("sim-fleet-val").textContent = fleet.toLocaleString();
      document.getElementById("sim-swap-val").textContent = "$" + swap;
      document.getElementById("sim-fail-val").textContent = "$" + failCost;

      const hgb = DATA.smart_metrics.find(m => m.model === "HistGradientBoosting") || DATA.smart_metrics[0];
      const map = {{
        top1: {{ pct: 0.01, rec: hgb.recall_top_1pct }},
        top2: {{ pct: 0.02, rec: hgb.recall_top_2pct }},
        top5: {{ pct: 0.05, rec: hgb.recall_top_5pct }}
      }}[tier];
      const monthlyFailures = fleet * hgb.baseline_prevalence;
      const caught = monthlyFailures * map.rec;
      const netSavings = caught * (failCost - swap);
      document.getElementById("roi-kpis").innerHTML = [
        {{ label: "30d Failures", value: monthlyFailures.toFixed(0), sub: "0.133% baseline" }},
        {{ label: "Caught Early", value: caught.toFixed(0), sub: `${{(map.rec*100).toFixed(1)}}% recall` }},
        {{ label: "Monthly Savings", value: "$" + Math.round(netSavings).toLocaleString(), sub: "Avoided outage delta" }}
      ].map(c => `
        <div class="rounded-xl p-3 border" style="background:var(--surface-2); border-color:var(--border);">
          <div class="text-[11px] font-bold uppercase" style="color:var(--muted);">${{c.label}}</div>
          <div class="text-lg font-extrabold font-mono mt-1">${{c.value}}</div>
          <div class="text-[11px]" style="color:var(--muted);">${{c.sub}}</div>
        </div>
      `).join("");
    }}

    function renderSmartTable() {{
      document.querySelector("#smart-metrics-table tbody").innerHTML = DATA.smart_metrics.map(m =>
        `<tr><td><strong>${{m.model}}</strong></td><td class="font-mono">${{m.roc_auc.toFixed(3)}}</td><td class="font-mono">${{m.pr_auc.toFixed(3)}}</td><td class="font-mono">${{(m.recall_top_1pct*100).toFixed(1)}}%</td><td class="font-mono">${{(m.recall_top_5pct*100).toFixed(1)}}%</td></tr>`
      ).join("");
    }}

    function renderImportanceChart() {{
      const ch = getChart("ec-imp");
      if (!ch) return;
      const imps = (DATA.smart_importance || []).slice(0, 10).reverse();
      ch.setOption({{
        backgroundColor: "transparent",
        tooltip: {{ trigger: "axis", axisPointer: {{ type: "shadow" }}, ...tooltipStyle() }},
        grid: {{ top: 10, left: 120, right: 28, bottom: 26 }},
        xAxis: {{ type: "value", splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }}, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }} }},
        yAxis: {{ type: "category", data: imps.map(i => i.feature), axisLabel: {{ color: cssVar("--text"), fontSize: 10, fontFamily: "JetBrains Mono" }} }},
        series: [{{
          type: "bar", barWidth: 13,
          data: imps.map(i => Number(i.importance_mean.toFixed(4))),
          itemStyle: {{
            borderRadius: [0, 5, 5, 0],
            color: new echarts.graphic.LinearGradient(0, 0, 1, 0, [
              {{ offset: 0, color: cssVar("--accent") }},
              {{ offset: 1, color: cssVar("--teal") }}
            ])
          }}
        }}]
      }});
    }}

    function renderRocPrCharts() {{
      const rp = DATA.smart_roc_pr;
      if (!rp) return;
      const palette = {{
        "HistGradientBoosting": cssVar("--coral"),
        "Logistic Regression": cssVar("--accent"),
        "Random Forest": cssVar("--teal")
      }};
      const rocCh = getChart("ec-roc");
      if (rocCh && rp.ROC) {{
        const series = Object.entries(rp.ROC).map(([name, pts]) => ({{
          name, type: "line", smooth: true, showSymbol: false, data: pts,
          lineStyle: {{ width: 2.3, color: palette[name] || cssVar("--accent") }}
        }}));
        series.push({{ name: "Random", type: "line", showSymbol: false, data: [[0,0],[1,1]], lineStyle: {{ width: 1.2, type: "dashed", color: cssVar("--muted") }} }});
        rocCh.setOption({{
          backgroundColor: "transparent",
          tooltip: {{ trigger: "axis", ...tooltipStyle() }},
          legend: {{ top: 0, textStyle: {{ color: cssVar("--muted"), fontSize: 10 }} }},
          grid: {{ top: 30, left: 42, right: 14, bottom: 26 }},
          xAxis: {{ type: "value", min: 0, max: 1, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
          yAxis: {{ type: "value", min: 0, max: 1, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
          series
        }});
      }}
      const prCh = getChart("ec-pr");
      if (prCh && rp.PR) {{
        const series = Object.entries(rp.PR).map(([name, pts]) => ({{
          name, type: "line", smooth: true, showSymbol: false, data: pts,
          lineStyle: {{ width: 2.3, color: palette[name] || cssVar("--accent") }}
        }}));
        prCh.setOption({{
          backgroundColor: "transparent",
          tooltip: {{ trigger: "axis", ...tooltipStyle() }},
          legend: {{ top: 0, textStyle: {{ color: cssVar("--muted"), fontSize: 10 }} }},
          grid: {{ top: 30, left: 42, right: 14, bottom: 26 }},
          xAxis: {{ type: "value", min: 0, max: 1, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
          yAxis: {{ type: "value", min: 0, max: 1, axisLabel: {{ color: cssVar("--muted"), fontSize: 10 }}, splitLine: {{ lineStyle: {{ color: cssVar("--border"), type: "dashed" }} }} }},
          series
        }});
      }}
    }}

    function renderGauge(prob) {{
      const ch = getChart("ec-gauge");
      if (!ch) return;
      const pct = Number((prob * 100).toFixed(2));
      ch.setOption({{
        backgroundColor: "transparent",
        series: [{{
          type: "gauge", startAngle: 200, endAngle: -20, min: 0, max: 100,
          progress: {{ show: true, width: 14, roundCap: true }},
          pointer: {{ show: true, length: "58%", width: 5 }},
          axisLine: {{
            roundCap: true,
            lineStyle: {{ width: 14, color: [[0.08, "#10b981"], [0.30, "#f59e0b"], [1, "#f43f5e"]] }}
          }},
          axisTick: {{ show: false }}, splitLine: {{ show: false }}, axisLabel: {{ show: false }},
          detail: {{ valueAnimation: true, formatter: "{{value}}%", color: cssVar("--text"), fontSize: 24, fontFamily: "JetBrains Mono", offsetCenter: [0, "34%"] }},
          data: [{{ value: pct }}]
        }}]
      }});
    }}

    async function predictSmart() {{
      const payload = {{}};
      SMART_CONTROLS.forEach(c => {{
        payload[c.id] = parseFloat(document.getElementById("rng_" + c.id).value || "0");
      }});
      let prob = 0, tier = "", rec = "", cls = "pill-exp";

      if (MODE === "server") {{
        const res = await fetch("/api/predict", {{
          method: "POST", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify(payload)
        }});
        const out = await res.json();
        prob = out.prob; tier = out.tier; rec = out.recommendation;
        cls = prob >= 0.291 ? "pill-red" : (prob >= 0.059 ? "pill-weib" : "pill-exp");
      }} else {{
        const w = DATA.lr_weights;
        let z = w.intercept;
        w.features.forEach((feat, idx) => {{
          const raw = feat in payload ? payload[feat] : (w.defaults[feat] ?? 0);
          const x = Math.log1p(Math.max(0, raw));
          z += w.coefs[idx] * ((x - w.means[idx]) / (w.scales[idx] || 1));
        }});
        prob = 1.0 / (1.0 + Math.exp(-z));
        if (prob >= 0.70) {{
          tier = "RED ALERT (Critical Risk Tier)"; rec = "Immediate data evacuation and hot-swap scheduled."; cls = "pill-red";
        }} else if (prob >= 0.45) {{
          tier = "AMBER WATCH (Elevated Risk Tier)"; rec = "Increase SMART polling frequency and queue for maintenance."; cls = "pill-weib";
        }} else {{
          tier = "HEALTHY (Low-Risk Tier)"; rec = "Normal operation; standard daily snapshot monitoring.";
        }}
      }}

      renderGauge(prob);
      document.getElementById("predict-tier-pill").innerHTML = `<span class="pill ${{cls}}">${{tier}}</span>`;
      document.getElementById("predict-rec").textContent = rec;
    }}

    function renderSqlResultTable(columns, rows) {{
      lastSqlData = {{ columns, rows }};
      document.getElementById("sql-table").innerHTML =
        "<thead><tr>" + columns.map(c => `<th>${{c}}</th>`).join("") + "</tr></thead>" +
        "<tbody>" + rows.map(r => "<tr>" + r.map(v => `<td class="font-mono">${{v === null ? "NULL" : v}}</td>`).join("") + "</tr>").join("") + "</tbody>";
    }}

    function setSql(q) {{ document.getElementById("sql-input").value = q; runSql(); }}

    async function runSql() {{
      const query = document.getElementById("sql-input").value;
      const res = await fetch("/api/sql", {{
        method: "POST", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify({{ query }})
      }});
      const d = await res.json();
      if (d.error) {{
        document.getElementById("sql-status").textContent = "Error: " + d.error;
        document.getElementById("sql-table").innerHTML = "";
        return;
      }}
      document.getElementById("sql-status").textContent = `Returned ${{d.rows.length}} row(s) in ${{d.elapsed_ms.toFixed(1)}} ms.`;
      renderSqlResultTable(d.columns, d.rows);
    }}

    function showSqlView(name, btn) {{
      if (btn) {{
        btn.parentElement.querySelectorAll(".chip-btn").forEach(c => c.classList.remove("active"));
        btn.classList.add("active");
      }}
      const rowsObj = DATA.sql_views[name] || [];
      if (!rowsObj.length) return;
      const cols = Object.keys(rowsObj[0]);
      const rows = rowsObj.map(r => cols.map(c => r[c]));
      document.getElementById("sql-status").textContent = `Showing ${{rows.length}} pre-aggregated rows from ${{name}}.`;
      renderSqlResultTable(cols, rows);
    }}

    function downloadCsv(filename, columns, rows) {{
      const esc = v => `"${{String(v ?? "").replaceAll('"', '""')}}"`;
      const csv = [columns.map(esc).join(","), ...rows.map(r => r.map(esc).join(","))].join("\\n");
      const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
    }}

    function exportSummaryCsv() {{
      const cols = Object.keys(DATA.fits[0]);
      downloadCsv("reliability_survival_fits.csv", cols, DATA.fits.map(r => cols.map(c => r[c])));
    }}

    function exportSqlCsv() {{
      if (lastSqlData.columns.length) downloadCsv("sql_export.csv", lastSqlData.columns, lastSqlData.rows);
    }}

    init();
  </script>
</body>
</html>
"""
