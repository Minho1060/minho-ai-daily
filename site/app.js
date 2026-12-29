let SITE_META = { tracks: [], track_short_names: {}, kinds: [], links: [], sources_catalog: [] };
let MANIFEST = { days: [] };
let SEARCH_INDEX = null;
const DAY_CACHE = new Map();
const SHARD_CACHE = new Map();
const COLLAPSED_DAYS = new Set();

const MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const ORBITAL_CIRC = 2 * Math.PI * 6; // r = 6

let hiddenSources = new Set();
let currentView = "daily";
let currentDate = null;
let currentLedger = null;

let dailyTrack = "all";
let timelineTrack = "all";
let timelineMonth = "all";

function esc(val) {
  return String(val ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function shortTrack(name) {
  const map = SITE_META.track_short_names || {};
  return map[name] || name;
}

function formatMasthead(dateStr, weekday) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(dateStr || ""));
  if (!m) {
    return {
      kicker: `ISSUE · ${dateStr || ""}`,
      title: "工程简报",
    };
  }
  const monthIdx = Math.max(0, Math.min(11, parseInt(m[2], 10) - 1));
  const dayNum = parseInt(m[3], 10);
  const dotDate = `${m[1]}.${m[2]}.${m[3]}`;
  return {
    kicker: `ISSUE · ${dotDate}${weekday ? ` · ${weekday}` : ""}`,
    title: `${MONTH_ABBR[monthIdx]} ${String(dayNum).padStart(2, "0")} · 工程简报`,
  };
}

function setTheme(theme) {
  const normalized = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", normalized);
  try {
    localStorage.setItem("minho_daily_theme", normalized);
  } catch (e) {}
  const btn = document.getElementById("theme-toggle");
  if (btn) {
    const label = normalized === "dark" ? "切换到浅色模式" : "切换到深色模式";
    btn.setAttribute("aria-label", label);
    btn.setAttribute("title", label);
  }
}

function toggleTheme() {
  const curr = document.documentElement.getAttribute("data-theme");
  setTheme(curr === "dark" ? "light" : "dark");
}

function saveHiddenSources() {
  try {
    localStorage.setItem("minho_hidden_sources", JSON.stringify(Array.from(hiddenSources)));
  } catch (e) {}
}

function loadHiddenSources() {
  try {
    const raw = localStorage.getItem("minho_hidden_sources");
    if (raw) {
      const arr = JSON.parse(raw);
      if (Array.isArray(arr)) hiddenSources = new Set(arr.map(String));
    }
  } catch (e) {}
}

function itemPassesSourceFilter(it) {
  if (!hiddenSources.size) return true;
  const srcs = it.sources || [];
  if (srcs.length) {
    return srcs.some((s) => {
      const sid = String(s.source_id || "");
      const baseId = sid.includes(":") ? sid.split(":")[0] : sid;
      return !hiddenSources.has(sid) && !hiddenSources.has(baseId) && !hiddenSources.has(String(s.name || ""));
    });
  }
  const pname = String(it.primary_source || "");
  if (pname.startsWith("公众号") && hiddenSources.has("wechat-mp")) return false;
  return !hiddenSources.has(pname);
}

function toggleSourceVisibility(sourceId, visible) {
  if (visible) {
    hiddenSources.delete(sourceId);
  } else {
    hiddenSources.add(sourceId);
  }
  saveHiddenSources();
  renderSourcesPopover(currentLedger);
  if (currentView === "daily" && currentLedger) {
    renderDailyTrackTabs(currentLedger);
    renderLedger();
  } else if (currentView === "timeline") {
    renderTimeline();
  }
}

function resetHiddenSources() {
  hiddenSources.clear();
  saveHiddenSources();
  renderSourcesPopover(currentLedger);
  if (currentView === "daily" && currentLedger) {
    renderDailyTrackTabs(currentLedger);
    renderLedger();
  } else if (currentView === "timeline") {
    renderTimeline();
  }
}

async function fetchJson(path) {
  const resp = await fetch(path, { cache: "no-cache" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${path}`);
  return resp.json();
}

function switchView(view, skipHash) {
  currentView = view;
  document.getElementById("tab-daily").classList.toggle("active", view === "daily");
  document.getElementById("tab-timeline").classList.toggle("active", view === "timeline");
  document.getElementById("view-daily").hidden = view !== "daily";
  document.getElementById("view-timeline").hidden = view !== "timeline";

  if (view === "timeline") {
    if (!skipHash) {
      location.hash = timelineTrack === "all"
        ? "#/timeline"
        : `#/timeline/${encodeURIComponent(timelineTrack)}`;
    }
    ensureTimelineLoaded().then(renderTimeline);
  } else if (!skipHash && currentDate) {
    location.hash = `#/${currentDate}`;
  }
}

function openTrackTimeline(trackName) {
  timelineTrack = trackName;
  location.hash = `#/timeline/${encodeURIComponent(trackName)}`;
}

function goDate(dateStr) {
  if (!dateStr) return;
  location.hash = `#/${dateStr}`;
}

function stepDay(delta) {
  const days = MANIFEST.days || [];
  const idx = days.findIndex((d) => d.date === currentDate);
  if (idx < 0) return;
  const target = days[idx + delta];
  if (target) goDate(target.date);
}

function renderSourcesPopover(ledger) {
  const catalog = SITE_META.sources_catalog || [];
  const telemetry = (ledger && ledger.sources_telemetry) || [];
  const catById = new Map(catalog.map((c) => [c.id, c]));

  const st = (ledger && ledger.stats) || {};
  const live = st.live_sources ?? telemetry.filter((m) => m.status === "live").length;
  const degraded = st.degraded_sources ?? telemetry.filter((m) => m.status === "degraded").length;
  const cached = st.cached_sources ?? telemetry.filter((m) => m.status === "cached").length;
  const failed = st.failed_sources ?? telemetry.filter((m) => m.status === "failed").length;
  const total = st.total_sources ?? telemetry.length;

  const trigger = document.getElementById("sources-trigger");
  if (trigger) {
    trigger.classList.remove("state-warn", "state-fail");
    if (failed > 0) trigger.classList.add("state-fail");
    else if (degraded > 0 || cached > 0) trigger.classList.add("state-warn");
  }

  const ring = document.getElementById("sources-ring");
  if (ring) {
    const activeShown = total > 0 ? Math.max(0, live - hiddenSources.size) : 0;
    const ratio = total > 0 ? Math.max(0.06, Math.min(1, activeShown / total)) : 1;
    const dash = (ORBITAL_CIRC * ratio).toFixed(1);
    const gap = Math.max(0, ORBITAL_CIRC - Number(dash)).toFixed(1);
    ring.setAttribute("stroke-dasharray", `${dash} ${gap}`);
  }

  const mutedSuffix = hiddenSources.size ? ` (-${hiddenSources.size})` : "";
  document.getElementById("sources-summary").textContent = total ? `${live}/${total}${mutedSuffix}` : "--/--";

  const seenIds = new Set();
  const merged = [];

  telemetry.forEach((m) => {
    const cat = catById.get(m.source_id) || {};
    seenIds.add(m.source_id);
    merged.push({
      id: m.source_id,
      name: m.source_name || cat.name || m.source_id,
      home_url: m.home_url || cat.home_url || "",
      description: m.description || cat.description || "",
      status: m.status || "live",
      article_count: m.article_count ?? 0,
      note: m.note || "",
      accounts: cat.accounts || [],
      sub_sources: m.sub_sources || [],
      filterable: true,
    });
  });

  catalog.forEach((cat) => {
    if (seenIds.has(cat.id)) return;
    merged.push({
      id: cat.id,
      name: cat.name || cat.id,
      home_url: cat.home_url || "",
      description: cat.description || "",
      status: cat.enabled ? "pending" : "off",
      article_count: null,
      note: cat.enabled ? "已配置，待下次抓取" : "未启用",
      accounts: cat.accounts || [],
      filterable: cat.enabled,
    });
  });

  const statSummary = [
    `${live} live`,
    degraded ? `${degraded} degraded` : "",
    cached ? `${cached} cached` : "",
    failed ? `${failed} failed` : "",
  ].filter(Boolean).join(" · ");

  const listHtml = merged
    .map((s) => {
      const isVisible = !hiddenSources.has(s.id);
      const statusTag = s.status === "degraded"
        ? `<span class="pop-status-tag s-warn">degraded</span>`
        : s.status === "cached"
          ? `<span class="pop-status-tag s-warn">cached</span>`
          : s.status === "failed"
            ? `<span class="pop-status-tag s-fail">failed</span>`
            : s.status === "off"
              ? `<span class="pop-status-tag">off</span>`
              : "";
      const nameHtml = s.home_url
        ? `<a class="pop-item-name" href="${esc(s.home_url)}" target="_blank" rel="noopener noreferrer">${esc(s.name)} ↗${statusTag}</a>`
        : `<span class="pop-item-name">${esc(s.name)}${statusTag}</span>`;
      const metaText = s.article_count !== null ? `${s.article_count} 条` : s.status;
      const switchHtml = s.filterable
        ? `<label class="src-switch" title="控制当前视图显示或隐藏该信源"><input type="checkbox" ${isVisible ? "checked" : ""} onchange="toggleSourceVisibility('${esc(s.id)}', this.checked)" /><span class="src-slider"></span></label>`
        : "";
      const descHtml = s.description ? `<p class="pop-item-desc">${esc(s.description)}</p>` : "";
      const subByName = new Map((s.sub_sources || []).map((x) => [x.name, x]));
      const subAccountsHtml = (s.accounts || []).length
        ? `<div class="pop-sublist">${s.accounts
            .map((a) => {
              if (!a.enabled) return `<span class="pop-sub-off">${esc(a.name)} (待配源)</span>`;
              const sub = subByName.get(a.name);
              if (sub && sub.status === "failed") {
                return `<span class="pop-sub-fail" title="${esc(sub.note || "")}">${esc(a.name)} (异常)</span>`;
              }
              if (sub && sub.status === "cached") {
                return `<span class="pop-sub-warn" title="${esc(sub.note || "")}">${esc(a.name)} (缓存)</span>`;
              }
              return `<span>${esc(a.name)}</span>`;
            })
            .join("")}</div>`
        : "";
      const noteHtml = s.note ? `<p class="pop-item-note">${esc(s.note)}</p>` : "";

      return `
        <div class="pop-item ${isVisible ? "" : "muted-src"}">
          <div class="pop-item-top">
            ${nameHtml}
            <span class="pop-item-right">
              <span class="pop-item-meta">${esc(metaText)}</span>
              ${switchHtml}
            </span>
          </div>
          ${descHtml}
          ${subAccountsHtml}
          ${noteHtml}
        </div>
      `;
    })
    .join("");

  const resetBtn = hiddenSources.size
    ? `<button type="button" class="pop-reset-btn" onclick="resetHiddenSources()">全部显示</button>`
    : `<span class="pop-stats">${esc(statSummary || `${merged.length} 个`)}</span>`;

  document.getElementById("sources-popover").innerHTML = `
    <div class="pop-head">
      <div class="pop-head-left">
        <span class="pop-title">订阅信源</span>
        ${hiddenSources.size ? `<span class="pop-stats">已隐藏 ${hiddenSources.size} 个</span>` : ""}
      </div>
      ${resetBtn}
    </div>
    <div class="pop-list">${listHtml}</div>
  `;
}

function formatPublishedShort(isoStr) {
  const s = String(isoStr || "").trim();
  const m = s.match(/^(\d{4})-(\d{2})-(\d{2})/);
  return m ? `${m[2]}-${m[3]}` : "";
}

function renderQuietMeta(it, includeTracks, includeSourceLinks) {
  const parts = [];
  if (it.kind) parts.push(`<span>${esc(it.kind)}</span>`);

  if (includeTracks) {
    const trackBtns = (it.tracks || [])
      .slice(0, 2)
      .map(
        (t) =>
          `<button type="button" class="track-link" onclick="openTrackTimeline('${esc(t)}')">${esc(t)}</button>`
      )
      .join(", ");
    if (trackBtns) parts.push(`<span>${trackBtns}</span>`);
  }

  if (includeSourceLinks) {
    const srcs = (it.sources || []).slice(0, 3);
    if (srcs.length) {
      const links = srcs
        .map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.name)} ↗</a>`)
        .join(", ");
      parts.push(`<span>${links}</span>`);
    } else if (it.primary_source) {
      parts.push(`<span>${esc(it.primary_source)}</span>`);
    }
  } else if (it.primary_source) {
    parts.push(`<span>${esc(it.primary_source)}</span>`);
  }

  const pubShort = formatPublishedShort(it.published_at);
  if (pubShort) {
    parts.push(`<span class="mono" title="原文发布日期：${esc(it.published_at.slice(0, 10))}">${esc(pubShort)}</span>`);
  }

  if (it.resonance_count >= 2) {
    parts.push(`<span class="res-mark mono">${it.resonance_count} 源共振</span>`);
  }
  if (it.heat_badge) {
    parts.push(`<span class="mono">${esc(it.heat_badge)}</span>`);
  }
  return parts.join(`<span>·</span>`);
}

async function loadDay(dateStr) {
  currentDate = dateStr;
  document.getElementById("date-select").value = dateStr;

  const days = MANIFEST.days || [];
  const idx = days.findIndex((d) => d.date === dateStr);
  document.getElementById("btn-prev").disabled = idx < 0 || idx >= days.length - 1;
  document.getElementById("btn-next").disabled = idx <= 0;

  if (!DAY_CACHE.has(dateStr)) {
    const data = await fetchJson(`data/daily/${dateStr}.json`);
    DAY_CACHE.set(dateStr, data);
  }
  currentLedger = DAY_CACHE.get(dateStr);
  dailyTrack = "all";
  document.getElementById("daily-search").value = "";
  renderDailyPage();
}

function renderDailyTrackTabs(L) {
  const visibleItems = (L.items || []).filter(itemPassesSourceFilter);
  const tCounts = {};
  visibleItems.forEach((it) => {
    (it.tracks || []).forEach((t) => { tCounts[t] = (tCounts[t] || 0) + 1; });
  });

  const tracks = SITE_META.tracks || [];
  document.getElementById("daily-track-tabs").innerHTML = [
    `<button type="button" class="track-tab ${dailyTrack === "all" ? "active" : ""}" onclick="setDailyTrack('all')"><span>全部</span><span class="track-tab-count">${visibleItems.length}</span></button>`,
    ...tracks
      .filter((t) => tCounts[t])
      .map(
        (t) =>
          `<button type="button" class="track-tab ${dailyTrack === t ? "active" : ""}" title="${esc(t)}" onclick="setDailyTrack('${esc(t)}')"><span>${esc(shortTrack(t))}</span><span class="track-tab-count">${tCounts[t]}</span></button>`
      ),
  ].join("");
}

function setDailyTrack(t) {
  dailyTrack = t;
  renderDailyTrackTabs(currentLedger);
  renderLedger();
}

function renderTopPicks(picks) {
  if (!picks.length) return "";
  const lead = picks[0];
  const rest = picks.slice(1);
  const leadTrack = (lead.tracks || [])[0] || "";
  const hasNote = Boolean(lead.note);

  const leadHtml = `
    <article class="opt-card pick-lead ${hasNote ? "" : "no-note"}">
      <div class="pick-lead-main">
        <div>
          <div class="pick-lead-kicker">
            <span class="lead-badge mono">01 · LEAD</span>
            ${leadTrack ? `<button type="button" class="kicker-track" onclick="openTrackTimeline('${esc(leadTrack)}')">${esc(leadTrack)}</button>` : ""}
            <span class="kicker-id mono">${esc(lead.id)}</span>
          </div>
          <h3 class="pick-lead-title">
            <a href="${esc(lead.primary_url)}" target="_blank" rel="noopener noreferrer">${esc(lead.title)}</a>
          </h3>
          <p class="pick-lead-body">${esc(lead.summary)}</p>
        </div>
        <div class="pick-lead-foot">
          <div class="meta-line" style="margin-top:0;">${renderQuietMeta(lead, false, true)}</div>
        </div>
      </div>
      ${hasNote ? `
        <div class="pick-lead-insight">
          <div>
            <div class="insight-heading mono">ENGINEERING INSIGHT</div>
            <p class="insight-lead-text">${esc(lead.note)}</p>
          </div>
          <div class="insight-read-more mono">
            <span>阅读原文</span>
            <a href="${esc(lead.primary_url)}" target="_blank" rel="noopener noreferrer">${esc(lead.primary_source || "原文链接")} ↗</a>
          </div>
        </div>
      ` : ""}
    </article>
  `;

  if (!rest.length) return leadHtml;

  const colClass = rest.length === 1 ? "cols-1" : rest.length === 2 ? "cols-2" : "";
  const restHtml = `
    <div class="picks-subgrid ${colClass}">
      ${rest
        .map((it, idx) => {
          const primaryTrack = (it.tracks || [])[0] || "";
          const noteHtml = it.note
            ? `<p class="insight-slot"><span class="insight-glyph" aria-hidden="true">◆</span>${esc(it.note)}</p>`
            : "";
          return `
            <article class="opt-card pick-card">
              <div class="card-kicker">
                <span class="kicker-left">
                  <span class="kicker-num">0${idx + 2}</span>
                  ${primaryTrack ? `<span class="kicker-sep">·</span><button type="button" class="kicker-track" title="${esc(primaryTrack)}" onclick="openTrackTimeline('${esc(primaryTrack)}')">${esc(shortTrack(primaryTrack))}</button>` : ""}
                </span>
                <span class="kicker-id">${esc(it.id)}</span>
              </div>
              <h3 class="card-title"><a href="${esc(it.primary_url)}" target="_blank" rel="noopener noreferrer">${esc(it.title)}</a></h3>
              <p class="card-body">${esc(it.summary)}</p>
              ${noteHtml}
              <div class="card-spacer"></div>
              <div class="card-foot">
                <div class="meta-line" style="margin-top:0;">${renderQuietMeta(it, false, true)}</div>
              </div>
            </article>
          `;
        })
        .join("")}
    </div>
  `;

  return leadHtml + restHtml;
}

function renderDailyPage() {
  const L = currentLedger;
  if (!L) return;

  const siteTitle = SITE_META.site_title || "Minho AI Daily";
  document.title = `${siteTitle} · ${L.date}`;

  const mh = formatMasthead(L.date, L.weekday);
  document.getElementById("masthead-kicker").textContent = mh.kicker;
  document.getElementById("masthead-title").textContent = mh.title;
  document.getElementById("hero-count").textContent = `${(L.items || []).length} 条精选`;
  document.getElementById("daily-take").textContent = L.daily_take || "";
  renderSourcesPopover(L);

  const picks = L.top_picks || [];
  document.getElementById("sec-picks").hidden = picks.length === 0;
  document.getElementById("picks-sub").textContent = picks.length > 1
    ? `01 头号焦点 + 02–0${picks.length} 精编`
    : picks.length === 1 ? "01 头号焦点" : "";
  document.getElementById("picks-grid").innerHTML = renderTopPicks(picks);

  const trends = L.trends || [];
  document.getElementById("sec-trends").hidden = trends.length === 0;
  document.getElementById("trends-sub").textContent = trends.length
    ? `0${trends.length} MACRO SIGNALS`
    : "";
  document.getElementById("trends-grid").innerHTML = trends
    .map((tr, i) => {
      const evs = (tr.evidence_ids || [])
        .map((eid) => `<button type="button" class="ev-chip" onclick="jumpToItem('${esc(eid)}')">${esc(eid)} ↗</button>`)
        .join("");
      return `
        <article class="trend-cell">
          <div>
            <div class="trend-kicker mono">SIGNAL 0${i + 1}</div>
            <h3 class="trend-title">${esc(tr.title)}</h3>
            <p class="trend-body">${esc(tr.body)}</p>
          </div>
          <div class="ev-links">${evs}</div>
        </article>
      `;
    })
    .join("");

  renderDailyTrackTabs(L);
  renderLedger();
}

function renderLedger() {
  const L = currentLedger;
  if (!L) return;
  const q = (document.getElementById("daily-search").value || "").trim().toLowerCase();
  const total = (L.items || []).length;

  const filtered = (L.items || []).filter((it) => {
    if (!itemPassesSourceFilter(it)) return false;
    if (dailyTrack !== "all" && !(it.tracks || []).includes(dailyTrack)) return false;
    if (q) {
      const blob = `${it.id} ${it.title} ${it.summary} ${it.note || ""} ${it.kind} ${(it.tracks || []).join(" ")} ${it.primary_source}`.toLowerCase();
      if (!blob.includes(q)) return false;
    }
    return true;
  });

  document.getElementById("ledger-count").textContent =
    filtered.length === total ? `${total} ITEMS` : `${filtered.length} / ${total} MATCHED`;
  const container = document.getElementById("ledger-list");
  if (!filtered.length) {
    container.innerHTML = `<div class="empty-state">无匹配条目</div>`;
    return;
  }

  container.innerHTML = filtered
    .map((it) => {
      const note = it.note
        ? `<p class="insight-slot"><span class="insight-glyph" aria-hidden="true">◆</span>${esc(it.note)}</p>`
        : "";
      return `
        <article class="entry" id="item-${esc(it.id)}">
          <div class="entry-id">${esc(it.id)}</div>
          <div>
            <h3 class="entry-title"><a href="${esc(it.primary_url)}" target="_blank" rel="noopener noreferrer">${esc(it.title)}</a></h3>
            <p class="entry-summary">${esc(it.summary)}</p>
            ${note}
            <div class="meta-line">${renderQuietMeta(it, true, true)}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

function jumpToItem(id) {
  let resetNeeded = false;
  if (dailyTrack !== "all" || document.getElementById("daily-search").value) {
    dailyTrack = "all";
    document.getElementById("daily-search").value = "";
    resetNeeded = true;
  }
  if (!document.getElementById(`item-${id}`) && hiddenSources.size) {
    hiddenSources.clear();
    saveHiddenSources();
    renderSourcesPopover(currentLedger);
    resetNeeded = true;
  }
  if (resetNeeded) {
    renderDailyTrackTabs(currentLedger);
    renderLedger();
  }
  const el = document.getElementById(`item-${id}`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.remove("highlighted");
  void el.offsetWidth;
  el.classList.add("highlighted");
  setTimeout(() => el.classList.remove("highlighted"), 2200);
}

/* Collapsible Timeline View with monthly sharded search */
async function ensureTimelineLoaded() {
  if (!SEARCH_INDEX) {
    SEARCH_INDEX = await fetchJson("data/search/index.json");
    const shards = SEARCH_INDEX.shards || [];
    const monthSelect = document.getElementById("month-select");
    monthSelect.innerHTML = [
      `<option value="all">全部月份</option>`,
      ...shards.map((s) => `<option value="${esc(s.month)}">${esc(s.month)}</option>`),
    ].join("");
    timelineMonth = shards.length ? shards[0].month : "all";
    monthSelect.value = timelineMonth;
  }
  await loadSelectedMonthShards();
}

async function loadSelectedMonthShards() {
  const shards = (SEARCH_INDEX && SEARCH_INDEX.shards) || [];
  const targets = timelineMonth === "all" ? shards.map((s) => s.month) : [timelineMonth];
  await Promise.all(
    targets
      .filter((m) => m && !SHARD_CACHE.has(m))
      .map(async (m) => {
        const data = await fetchJson(`data/search/${m}.json`);
        SHARD_CACHE.set(m, data.items || []);
      })
  );
}

async function onMonthChange(val) {
  timelineMonth = val;
  await loadSelectedMonthShards();
  renderTimeline();
}

function setTimelineTrack(t) {
  timelineTrack = t;
  location.hash = t === "all" ? "#/timeline" : `#/timeline/${encodeURIComponent(t)}`;
}

function toggleTimelineDay(dateStr) {
  if (COLLAPSED_DAYS.has(dateStr)) {
    COLLAPSED_DAYS.delete(dateStr);
  } else {
    COLLAPSED_DAYS.add(dateStr);
  }
  const el = document.getElementById(`tl-day-${dateStr}`);
  if (el) {
    el.classList.toggle("collapsed", COLLAPSED_DAYS.has(dateStr));
  }
  syncCollapseAllBtn();
}

function toggleAllTimelineDays() {
  const dayEls = Array.from(document.querySelectorAll(".timeline-day"));
  if (!dayEls.length) return;
  const allCollapsed = dayEls.every((el) => el.classList.contains("collapsed"));
  dayEls.forEach((el) => {
    const d = el.dataset.date;
    if (allCollapsed) {
      COLLAPSED_DAYS.delete(d);
      el.classList.remove("collapsed");
    } else {
      COLLAPSED_DAYS.add(d);
      el.classList.add("collapsed");
    }
  });
  syncCollapseAllBtn();
}

function syncCollapseAllBtn() {
  const btn = document.getElementById("btn-collapse-all");
  if (!btn) return;
  const dayEls = Array.from(document.querySelectorAll(".timeline-day"));
  const allCollapsed = dayEls.length > 0 && dayEls.every((el) => el.classList.contains("collapsed"));
  btn.textContent = allCollapsed ? "全部展开" : "全部折叠";
}

function renderTimeline() {
  const shards = (SEARCH_INDEX && SEARCH_INDEX.shards) || [];
  const targetMonths = timelineMonth === "all" ? shards.map((s) => s.month) : [timelineMonth];
  const pool = [];
  targetMonths.forEach((m) => {
    const rows = SHARD_CACHE.get(m) || [];
    pool.push(...rows);
  });

  const visiblePool = pool.filter(itemPassesSourceFilter);
  const tCounts = {};
  visiblePool.forEach((r) => (r.tracks || []).forEach((t) => { tCounts[t] = (tCounts[t] || 0) + 1; }));
  const tracks = SITE_META.tracks || [];
  document.getElementById("timeline-track-tabs").innerHTML = [
    `<button type="button" class="track-tab ${timelineTrack === "all" ? "active" : ""}" onclick="setTimelineTrack('all')"><span>全部</span><span class="track-tab-count">${visiblePool.length}</span></button>`,
    ...tracks.map(
      (t) =>
        `<button type="button" class="track-tab ${timelineTrack === t ? "active" : ""}" title="${esc(t)}" onclick="setTimelineTrack('${esc(t)}')"><span>${esc(shortTrack(t))}</span>${tCounts[t] ? `<span class="track-tab-count">${tCounts[t]}</span>` : ""}</button>`
    ),
  ].join("");

  const q = (document.getElementById("timeline-search").value || "").trim().toLowerCase();
  const matched = visiblePool.filter((r) => {
    if (timelineTrack !== "all" && !(r.tracks || []).includes(timelineTrack)) return false;
    if (q) {
      const blob = `${r.title} ${r.summary} ${r.note || ""} ${r.kind} ${(r.tracks || []).join(" ")} ${r.primary_source} ${r.date}`.toLowerCase();
      if (!blob.includes(q)) return false;
    }
    return true;
  });

  const feed = document.getElementById("timeline-feed");
  if (!matched.length) {
    feed.innerHTML = `<div class="empty-state">无历史记录</div>`;
    syncCollapseAllBtn();
    return;
  }

  const byDate = new Map();
  matched.forEach((item) => {
    if (!byDate.has(item.date)) byDate.set(item.date, []);
    byDate.get(item.date).push(item);
  });

  const sortedDates = Array.from(byDate.keys()).sort((a, b) => (a < b ? 1 : -1));
  feed.innerHTML = sortedDates
    .map((dateStr) => {
      const rows = byDate.get(dateStr);
      const isCollapsed = COLLAPSED_DAYS.has(dateStr);
      const entriesHtml = rows
        .map((r) => {
          const note = r.note
            ? `<p class="insight-slot"><span class="insight-glyph" aria-hidden="true">◆</span>${esc(r.note)}</p>`
            : "";
          return `
            <article class="entry">
              <div>
                <h3 class="entry-title"><a href="${esc(r.primary_url)}" target="_blank" rel="noopener noreferrer">${esc(r.title)}</a></h3>
                <p class="entry-summary">${esc(r.summary)}</p>
                ${note}
                <div class="meta-line">${renderQuietMeta(r, true, false)}</div>
              </div>
            </article>
          `;
        })
        .join("");

      return `
        <section class="opt-card timeline-day ${isCollapsed ? "collapsed" : ""}" id="tl-day-${esc(dateStr)}" data-date="${esc(dateStr)}">
          <div class="timeline-day-bar">
            <button type="button" class="timeline-toggle-btn" onclick="toggleTimelineDay('${esc(dateStr)}')">
              <span class="day-chevron" aria-hidden="true">
                <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                  <path d="M2.5 4.25L6 7.75L9.5 4.25" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
                </svg>
              </span>
              <span class="timeline-date-text">${esc(dateStr)}</span>
              <span class="timeline-day-count">${rows.length} 条</span>
            </button>
            <a class="timeline-day-link" href="#/${esc(dateStr)}">当日日报 ↗</a>
          </div>
          <div class="timeline-day-body">${entriesHtml}</div>
        </section>
      `;
    })
    .join("");

  syncCollapseAllBtn();
}

async function onRouteChange() {
  const hash = location.hash || "";
  if (hash === "#/timeline" || hash.startsWith("#/timeline/")) {
    const rest = hash.slice("#/timeline".length).replace(/^\//, "");
    timelineTrack = rest ? decodeURIComponent(rest) : "all";
    switchView("timeline", true);
    return;
  }

  const m = /^#\/(\d{4}-\d{2}-\d{2})$/.exec(hash);
  const targetDate = m ? m[1] : (MANIFEST.latest_date || (MANIFEST.days[0] && MANIFEST.days[0].date));
  switchView("daily", true);
  if (targetDate) {
    await loadDay(targetDate);
  }
}

document.addEventListener("pointermove", (e) => {
  const card = e.target && e.target.closest ? e.target.closest(".opt-card") : null;
  if (!card) return;
  const r = card.getBoundingClientRect();
  card.style.setProperty("--mx", `${(e.clientX - r.left).toFixed(1)}px`);
  card.style.setProperty("--my", `${(e.clientY - r.top).toFixed(1)}px`);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement && document.activeElement.tagName !== "INPUT") {
    e.preventDefault();
    const input = currentView === "timeline"
      ? document.getElementById("timeline-search")
      : document.getElementById("daily-search");
    if (input) input.focus();
  }
});

async function boot() {
  loadHiddenSources();
  try {
    const saved = localStorage.getItem("minho_daily_theme");
    setTheme(saved === "dark" ? "dark" : "light");
  } catch (e) {
    setTheme("light");
  }

  const [meta, manifest] = await Promise.all([
    fetchJson("data/site_meta.json"),
    fetchJson("data/manifest.json"),
  ]);
  SITE_META = meta;
  MANIFEST = manifest;

  document.getElementById("nav-brand").textContent = meta.brand_badge || "MINHO AI DAILY";
  if (meta.repository_url) document.getElementById("repo-link").href = meta.repository_url;
  if (meta.author_name) document.getElementById("footer-author").textContent = meta.author_name;
  if (meta.author_url) document.getElementById("footer-author").href = meta.author_url;

  document.getElementById("footer-links").innerHTML = (meta.links || [])
    .map((l) => `<a class="quiet-link" href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.label)} ↗</a>`)
    .join("");

  document.getElementById("date-select").innerHTML = (manifest.days || [])
    .map((d) => `<option value="${esc(d.date)}">${esc(d.date)} ${esc(d.weekday || "")}</option>`)
    .join("");

  renderSourcesPopover(null);
  window.addEventListener("hashchange", onRouteChange);
  await onRouteChange();
}

boot().catch((err) => {
  document.getElementById("daily-take").textContent = String(err);
});
