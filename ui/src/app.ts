declare global {
  interface Window {
    __ANTIGRAVITY_SIDECAR_CONFIG__?: {
      conversationId?: string | null;
      token?: string | null;
    };
    sidecar?: {
      conversationId?: string | null;
      fetch: (url: string, options?: RequestInit) => Promise<Response>;
      getWorkspaceUris?: () => Promise<string[]>;
      onWorkspaceChange?: (listener: (uris: string[]) => void) => () => void;
      ui?: {
        toggleAuxPane: (req: { tabType: string; uri: string }) => void;
      };
    };
  }
}

type TabKey = 'attention' | 'github' | 'activity' | 'diff' | 'colab';

interface AppState {
  snapshot: any | null;
  github: any | null;
  githubLoading: boolean;
  githubRepoLoaded: string;
  activeTab: TabKey;
  unreadOnly: boolean;
  paused: boolean;
  stepsExpanded: boolean;
  ghSection: 'prs' | 'issues' | 'runs';
  ghShowAll: boolean;
  selectedSessionId: string;
  hostSessionId: string;
  manualSessionPinned: boolean;
  selectedRepoPath: string;
  tailMb: number;
  expandedIds: Set<string>;
  diffCache: Map<string, any>;
  commitFilesCache: Map<string, any>;
  commitDiffCache: Map<string, any>;
  subagentDetailCache: Map<string, any>;
  colabGpu: string;
  colabSessionName: string;
  colabSessionDirty: boolean;
  colabHighMem: boolean;
  colabPollSubmitting: boolean;
  colabKeepaliveSubmitting: boolean;
  colabProbing: boolean;
  colabStoppingSessions: Set<string>;
  localGpuHoldingIndices: Set<number>;
  localGpuReleasingIndices: Set<number>;
  localGpuReleasingAll: boolean;
  localGpuRefreshing: boolean;
  dshInstallSubmitting: boolean;
  dshInfoExpanded: boolean;
  colabInstallSubmitting: boolean;
  colabInfoExpanded: boolean;
  colabAuthCode: string;
  colabAuthSubmitting: boolean;
  colabAuthPanelExpanded: boolean;
  cliAdaptersExpanded: boolean;
  pluginUpdating: boolean;
  pollInFlight: boolean;
  lastRevision: number | null;
}

const state: AppState = {
  snapshot: null,
  github: null,
  githubLoading: false,
  githubRepoLoaded: '',
  activeTab: 'attention',
  unreadOnly: false,
  paused: false,
  stepsExpanded: false,
  ghSection: 'prs',
  ghShowAll: false,
  selectedSessionId: '',
  hostSessionId: '',
  manualSessionPinned: false,
  selectedRepoPath: '',
  tailMb: 6,
  expandedIds: new Set(),
  diffCache: new Map(),
  commitFilesCache: new Map(),
  commitDiffCache: new Map(),
  subagentDetailCache: new Map(),
  colabGpu: '',
  colabSessionName: '',
  colabSessionDirty: false,
  colabHighMem: false,
  colabPollSubmitting: false,
  colabKeepaliveSubmitting: false,
  colabProbing: false,
  colabStoppingSessions: new Set(),
  localGpuHoldingIndices: new Set(),
  localGpuReleasingIndices: new Set(),
  localGpuReleasingAll: false,
  localGpuRefreshing: false,
  dshInstallSubmitting: false,
  dshInfoExpanded: false,
  colabInstallSubmitting: false,
  colabInfoExpanded: false,
  colabAuthCode: '',
  colabAuthSubmitting: false,
  colabAuthPanelExpanded: false,
  cliAdaptersExpanded: false,
  pluginUpdating: false,
  pollInFlight: false,
  lastRevision: null,
};

let pollTimer: number | null = null;
let toastTimer: number | null = null;
let initialUiHash: number | null = null;
const perfT0: number = (window as any).__RP_T0 ?? performance.now();
const perfBootStart = performance.now();
let perfConnectEnd = 0;
let perfReported = false;

// --- Helpers ---
function esc(val: unknown): string {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderInlineMarkdown(raw: string): string {
  // 1. Protect inline code spans first
  const codeTokens: string[] = [];
  let s = raw.replace(/`([^`\n]+)`/g, (_m, code) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code class="md-code">${esc(code)}</code>`);
    return `\x00C${idx}\x00`;
  });

  // 2. Escape remaining HTML
  s = esc(s);

  // 3. Links: [label](url)
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_m, label: string, url: string) => {
    const cleanUrl = url.replace(/&amp;/g, '&');
    if (/^https?:\/\//i.test(cleanUrl)) {
      return `<button class="md-link" data-action="open-url" data-url="${esc(cleanUrl)}">${label} ↗</button>`;
    }
    if (/^file:\/\//i.test(cleanUrl)) {
      const fsPath = cleanUrl.replace(/^file:\/\//i, '').split('#')[0];
      return `<button class="md-link" data-action="open-file" data-path="${esc(fsPath)}" title="在侧边栏打开文件">${label}</button>`;
    }
    return `<span class="md-code">${label}</span>`;
  });

  // 4. Bold (**text**)
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

  // 5. Restore inline code spans
  s = s.replace(/\x00C(\d+)\x00/g, (_m, idx) => codeTokens[Number(idx)] || '');
  return s;
}

function renderMarkdown(md: string): string {
  const lines = md.replace(/\r\n/g, '\n').split('\n');
  const out: string[] = [];
  let i = 0;

  const isTableStart = (idx: number): boolean =>
    idx + 1 < lines.length &&
    lines[idx].trim().startsWith('|') &&
    /^\|[\s:|-]+\|?$/.test(lines[idx + 1].trim());

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed || /^-{3,}$/.test(trimmed)) {
      i++;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith('```')) {
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      out.push(`<div class="code-block">${esc(codeLines.join('\n'))}</div>`);
      continue;
    }

    // Markdown table
    if (isTableStart(i)) {
      const parseCells = (row: string) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => c.trim());
      const headers = parseCells(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(parseCells(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${renderInlineMarkdown(h)}</th>`).join('')}</tr></thead>`;
      const tbody = `<tbody>${rows
        .map((r) => `<tr>${r.map((c) => `<td>${renderInlineMarkdown(c)}</td>`).join('')}</tr>`)
        .join('')}</tbody>`;
      out.push(`<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`);
      continue;
    }

    // Heading
    const hm = trimmed.match(/^#{1,4}\s+(.+)$/);
    if (hm) {
      out.push(`<div class="md-h">${renderInlineMarkdown(hm[1])}</div>`);
      i++;
      continue;
    }

    // Unordered list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(lines[i].replace(/^\s*[-*•]\s+/, ''))}</li>`);
        i++;
      }
      out.push(`<ul class="md-list">${items.join('')}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
        i++;
      }
      out.push(`<ol class="md-list">${items.join('')}</ol>`);
      continue;
    }

    // Paragraph (coalesce consecutive plain text lines)
    const para: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('```') &&
      !isTableStart(i) &&
      !/^#{1,4}\s+.+$/.test(lines[i].trim()) &&
      !/^\s*[-*•]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !/^-{3,}$/.test(lines[i].trim())
    ) {
      para.push(renderInlineMarkdown(lines[i].trim()));
      i++;
    }
    if (para.length > 0) {
      out.push(`<p>${para.join('<br/>')}</p>`);
    } else {
      // Defensive guard: guarantee forward progress on any unmatched line.
      out.push(`<p>${renderInlineMarkdown(trimmed)}</p>`);
      i++;
    }
  }

  return out.join('');
}

function relTime(iso?: string, fallback = ''): string {
  if (!iso) return fallback;
  const ts = Date.parse(iso);
  if (Number.isNaN(ts) || ts < 946684800000) return fallback;
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 10) return '刚刚';
  if (diffSec < 60) return `${diffSec}秒前`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}分钟前`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}小时前`;
  return `${Math.floor(diffSec / 86400)}天前`;
}

function shortModelName(model?: string): string {
  const m = (model || '').trim();
  if (!m) return '';
  const slash = m.lastIndexOf('/');
  return slash >= 0 ? m.slice(slash + 1) : m;
}

function formatSubagentCachePct(s: any): number | null {
  const input = Number(s?.usage?.input_tokens || 0);
  const cache = Number(s?.usage?.cache_read_tokens || 0);
  if (input + cache <= 0) return null;
  if (s?.source === 'dsh' && input > 0 && cache <= input) {
    return Math.min(100, Math.round((cache / input) * 100));
  }
  return Math.min(100, Math.round((cache / (input + cache)) * 100));
}

function renderSubagentTitle(s: any): string {
  if (s.role) return String(s.role);
  if (s.source === 'dsh') {
    const label = String(s.adapter_label || 'DeepSeek Harness');
    return `${label} ${String(s.id || '').slice(-8)}`;
  }
  if (s.source === 'cli') {
    const label = String(s.adapter_label || s.adapter || 'CLI Agent');
    return `${label} ${String(s.id || '').slice(-8)}`;
  }
  return `子 Agent ${String(s.id || '').slice(0, 8)}`;
}

function isSubagentActive(s: any): boolean {
  return s?.run_state === 'RUN_STATE_RUNNING' || s?.run_state === 'RUN_STATE_CANCELLING';
}

function isSubagentTask(t: any): boolean {
  return String(t?.owner_scope || '') === 'subagent';
}

function taskOwnerLabel(t: any): string {
  const role = String(t?.subagent_role || '').trim();
  if (role) return role;
  const sid = String(t?.subagent_id || '').trim();
  return sid ? `子 Agent ${sid.slice(0, 8)}` : '子 Agent';
}

function renderTaskOwnerPill(t: any): string {
  if (!isSubagentTask(t)) return '';
  const role = taskOwnerLabel(t);
  const label = role.startsWith('子 Agent') ? role : `子 Agent · ${role}`;
  return `<span class="pill pill-info" title="${esc(role)}">${esc(label)}</span>`;
}

function taskExpandKey(t: any): string {
  if (!isSubagentTask(t)) {
    return String(t?.id || t?.task_id || '');
  }
  const sid = encodeURIComponent(String(t?.subagent_id || ''));
  const tid = encodeURIComponent(String(t?.id || t?.task_id || ''));
  const pid = String(t?.pid || 0);
  return `subtask:${sid}:${tid}:${pid}`;
}

function renderSubagentStatePill(s: any): string {
  const st = String(s?.subagent_state || '').trim();
  const label = String(s?.subagent_state_label || '').trim();
  if (st === 'waiting_task') {
    return `<span class="pill pill-warn">${esc(label || '等待后台任务')}</span>`;
  }
  if (st === 'waiting') {
    return `<span class="pill pill-info">${esc(label || '等待唤醒')}</span>`;
  }
  if (st === 'cancelling' || s?.run_state === 'RUN_STATE_CANCELLING') {
    return `<span class="pill pill-err">${esc(label || '停止中')}</span>`;
  }
  return `<span class="pill pill-ok">${esc(label || '运行中')}</span>`;
}

function renderSubagentPills(s: any): string {
  const model = shortModelName(s.model);
  const statePill = renderSubagentStatePill(s);
  if (s.source === 'dsh') {
    const harnessLabel = String(s.adapter_label || 'DeepSeek Harness');
    return [
      statePill,
      `<span class="pill pill-dsh">${esc(harnessLabel)}</span>`,
      model ? `<span class="pill pill-model">${esc(model)}</span>` : '',
      s.reasoning_effort ? `<span class="pill pill-reasoning">${esc(s.reasoning_effort)}</span>` : '',
    ].join('');
  }
  if (s.source === 'cli') {
    const adapterLabel = String(s.adapter_label || s.adapter || 'CLI');
    return [
      statePill,
      `<span class="pill pill-cli">${esc(adapterLabel)}</span>`,
      model ? `<span class="pill pill-model">${esc(model)}</span>` : '',
      s.reasoning_effort ? `<span class="pill pill-reasoning">${esc(s.reasoning_effort)}</span>` : '',
    ].join('');
  }
  const typeTag = s.type_name ? `AGY · ${s.type_name}` : 'AGY';
  return [
    statePill,
    `<span class="pill pill-info">${esc(typeTag)}</span>`,
    model ? `<span class="pill pill-model">${esc(model)}</span>` : '',
  ].join('');
}

function renderSubagentMetaLine(s: any): string {
  const parts: string[] = [`${Number(s.steps_count || 0)} 步`];
  const toolCalls = Number(s.tool_calls_count || 0);
  if (toolCalls > 0) {
    parts.push(`${toolCalls} 次工具`);
  }
  const cachePct = formatSubagentCachePct(s);
  if (cachePct !== null) {
    parts.push(`缓存 ${cachePct}%`);
  }
  parts.push(relTime(s.update_time) || '刚刚启动');
  return parts.join(' · ');
}

function renderSubagentActivityLines(s: any): string {
  const lines: string[] = [];
  const bgTasks: any[] = Array.isArray(s.background_tasks) ? s.background_tasks : [];
  if (bgTasks.length > 0) {
    const label = bgTasks.length > 1 ? `后台任务（${bgTasks.length}）` : '后台任务';
    const text = bgTasks
      .slice(0, 2)
      .map((bt: any) => String(bt?.summary || bt?.task_id || '').trim())
      .filter(Boolean)
      .join('；');
    if (text) {
      lines.push(`<div class="card-meta subagent-activity">${label}：${esc(text)}</div>`);
    }
  }
  if (s.latest_focus) {
    lines.push(`<div class="card-meta subagent-activity">当前焦点：${esc(s.latest_focus)}</div>`);
  } else if (s.active_tool && !(bgTasks.length > 0 && s.active_tool === 'run_command')) {
    const summary = s.active_tool_summary ? ` — ${esc(s.active_tool_summary)}` : '';
    lines.push(`<div class="card-meta subagent-activity">当前工具：<code>${esc(s.active_tool)}</code>${summary}</div>`);
  }
  if (s.prompt_preview) {
    lines.push(`<div class="card-meta subagent-prompt" title="${esc(s.prompt_preview)}">任务：${esc(s.prompt_preview)}</div>`);
  }
  return lines.join('');
}

function formatSubagentEvent(ev: any): string {
  const kindLabel = ev.kind === 'error' ? '错误' : ev.kind === 'tool' ? '工具' : '输出';
  const tools: string[] = Array.isArray(ev.tools) ? ev.tools.filter(Boolean) : [];
  const toolTag = tools.length > 0 ? ` ⚙ ${tools.join(', ')}` : '';
  const t = relTime(ev.time);
  const timeTag = t ? ` · ${t}` : '';
  return `[#${ev.step ?? 0} ${kindLabel}${toolTag}${timeTag}] ${ev.text || ''}`;
}

function catLabel(cat?: string): string {
  const m: Record<string, string> = {
    test: '测试',
    colab: 'Colab',
    ci: 'CI',
    git: 'Git',
    cmd: '命令',
    error: '错误',
    subagent: '子 Agent',
  };
  return m[(cat || '').toLowerCase()] || (cat || '任务');
}

function ciOverallLabel(overall?: string): string {
  const m: Record<string, string> = {
    success: '通过',
    failure: '失败',
    pending: '运行中',
    none: '无检查',
  };
  return m[(overall || '').toLowerCase()] || (overall || '未知');
}

function showToast(msg: string, isError = false): void {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle('toast-err', isError);
  el.classList.remove('hidden');
  if (toastTimer) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el.classList.add('hidden'), 3200);
}

function getHostConversationId(): string {
  const fromSdk = window.sidecar?.conversationId;
  if (typeof fromSdk === 'string' && fromSdk.trim()) return fromSdk.trim();
  const fromCfg = window.__ANTIGRAVITY_SIDECAR_CONFIG__?.conversationId;
  if (typeof fromCfg === 'string' && fromCfg.trim()) return fromCfg.trim();
  try {
    const fromQuery = new URLSearchParams(window.location.search).get('conversationId');
    if (fromQuery && fromQuery.trim()) return fromQuery.trim();
  } catch {
    // ignore
  }
  return '';
}

function syncHostConversation(forceFollow = false): boolean {
  const hostId = getHostConversationId();
  if (!hostId) return false;
  state.hostSessionId = hostId;
  if (forceFollow) {
    state.manualSessionPinned = false;
  }
  if (!state.manualSessionPinned && state.selectedSessionId !== hostId) {
    state.selectedSessionId = hostId;
    state.selectedRepoPath = '';
    state.lastRevision = null;
    state.github = null;
    state.githubRepoLoaded = '';
    return true;
  }
  return false;
}

// --- Server Calls ---
async function postJson(url: string, body: Record<string, unknown> = {}): Promise<any> {
  const fetcher = window.sidecar?.fetch
    ? window.sidecar.fetch
    : (u: string, opts?: RequestInit) =>
        fetch(u, {
          ...opts,
          headers: { 'Content-Type': 'application/json', ...(opts?.headers || {}) },
        });
  const res = await fetcher(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

async function callTool(name: string, args: Record<string, unknown> = {}): Promise<any> {
  return postJson('/api/action', { name, arguments: args });
}

async function pollLocal(force = false): Promise<void> {
  if (state.pollInFlight) return;
  if (syncHostConversation(false)) {
    force = false;
  }
  state.pollInFlight = true;
  try {
    const data = await callTool('poll_local_state', {
      session_id: state.selectedSessionId || null,
      repo_path: state.selectedRepoPath || null,
      tail_mb: state.tailMb,
      last_revision: force ? null : state.lastRevision,
      force,
    });
    if (data && !data.unchanged) {
      applySnapshot(data);
    }
  } catch (err) {
    console.error('poll_local_state failed:', err);
  } finally {
    state.pollInFlight = false;
  }
}

async function loadGitHub(force = false): Promise<void> {
  const repoPath = state.selectedRepoPath || state.snapshot?.active_repo_path || '';
  if (!repoPath) return;
  if (state.githubLoading && !force) return;
  state.githubLoading = true;
  if (state.activeTab === 'github') renderMain();
  try {
    const data = await callTool('get_github_data', { repo_path: repoPath, force });
    if (data) {
      state.github = data;
      state.githubRepoLoaded = repoPath;
    }
  } catch (err: any) {
    state.github = { ok: false, errors: [String(err?.message || err)], prs: [], issues: [], runs: [] };
  } finally {
    state.githubLoading = false;
    renderHeaderBadges();
    renderMain();
  }
}

function applySnapshot(snap: any, source = 'poll'): void {
  if (typeof snap.ui_hash === 'number' && snap.ui_hash > 0) {
    if (initialUiHash === null) {
      initialUiHash = snap.ui_hash;
    } else if (snap.ui_hash !== initialUiHash) {
      window.location.reload();
      return;
    }
  }
  const tRender0 = performance.now();
  const prevRepo = state.selectedRepoPath;
  state.snapshot = snap;
  if (typeof snap.revision === 'number') {
    state.lastRevision = snap.revision;
  }
  if (!state.selectedSessionId && snap.active_session_id) {
    state.selectedSessionId = snap.active_session_id;
  }
  // Always align repo to the snapshot's resolved repo when none explicitly chosen for this session
  if (!state.selectedRepoPath && snap.active_repo_path) {
    state.selectedRepoPath = snap.active_repo_path;
  }

  const activeRepo = state.selectedRepoPath || snap.active_repo_path || '';
  if (snap.github_cached && activeRepo && snap.github_cached.repo_path === activeRepo) {
    state.github = snap.github_cached;
    state.githubRepoLoaded = activeRepo;
  }

  // Initialize default Colab GPU from CLI candidates if not yet chosen
  const cliGpus: string[] = snap.colab_live?.cli_options?.gpu_candidates || [];
  if (!state.colabGpu && cliGpus.length > 0) {
    state.colabGpu = cliGpus.includes('A100') ? 'A100' : cliGpus[0];
    if (!state.colabSessionDirty) {
      state.colabSessionName = `colab-${state.colabGpu.toLowerCase()}`;
    }
  }
  const poller = snap.colab_poller;
  if (poller?.status === 'running') {
    if (poller.gpu) state.colabGpu = poller.gpu;
    if (poller.session_name && !state.colabSessionDirty) state.colabSessionName = poller.session_name;
    state.colabHighMem = Boolean(poller.high_mem);
  }

  renderSelectors();
  renderHeaderStatus();
  renderHeaderBadges();
  renderMain();

  if (!perfReported) {
    perfReported = true;
    const now = performance.now();
    const jsMs = Math.round(perfBootStart - perfT0);
    const connectMs = perfConnectEnd ? Math.round(perfConnectEnd - perfBootStart) : 0;
    const dataMs = perfConnectEnd ? Math.max(0, Math.round(tRender0 - perfConnectEnd)) : 0;
    const renderMs = Math.round(now - tRender0);
    const totalMs = Math.round(now - perfT0);
    const readout = document.getElementById('perf-readout');
    if (readout) {
      readout.textContent = `首屏 ${totalMs}ms (JS ${jsMs} · 握手 ${connectMs} · 数据 ${dataMs} · 渲染 ${renderMs})`;
    }
    void callTool('report_perf', {
      total_ms: totalMs,
      js_ms: jsMs,
      connect_ms: connectMs,
      data_ms: dataMs,
      render_ms: renderMs,
      source,
    }).catch(() => {});
  }

  if (
    activeRepo &&
    activeRepo !== state.githubRepoLoaded &&
    (!prevRepo || activeRepo !== prevRepo)
  ) {
    void loadGitHub(false);
  }
}

async function openFileInIde(absPath: string): Promise<void> {
  if (!absPath) return;
  const sc = window.sidecar;
  if (!sc?.ui?.toggleAuxPane) {
    showToast('当前视图不支持在侧边栏打开文件', true);
    return;
  }
  const uri = absPath.startsWith('file://') ? absPath : `file://${absPath}`;
  sc.ui.toggleAuxPane({ tabType: 'fileView', uri });
  showToast(`已打开 ${absPath.split('/').pop()}`);
}

async function openExternalUrl(url: string): Promise<void> {
  if (!url) return;
  window.open(url, '_blank', 'noopener,noreferrer');
}

async function copyToClipboard(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fallback below
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    ta.style.top = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

// --- Rendering ---
function renderSelectors(): void {
  const snap = state.snapshot;
  if (!snap) return;

  const selSession = document.getElementById('sel-session') as HTMLSelectElement | null;
  if (selSession) {
    const curVal = state.selectedSessionId || snap.active_session_id || '';
    const sessionsList: any[] = [...(snap.sessions || [])];
    // Ensure the active host session is always present in the dropdown even if newly created
    if (curVal && !sessionsList.some((s) => s.id === curVal)) {
      sessionsList.unshift({
        id: curVal,
        title: snap.session_meta?.title || `会话 ${curVal.slice(0, 8)}`,
        run_state: snap.session_meta?.run_state || 'RUN_STATE_IDLE',
      });
    }
    const opts = sessionsList
      .map((s: any) => {
        const running = s.run_state === 'RUN_STATE_RUNNING' ? '● ' : '';
        const hostTag = state.hostSessionId && s.id === state.hostSessionId ? '[当前] ' : '';
        const label = `${running}${hostTag}${s.title || `会话 ${s.id.slice(0, 8)}`}`;
        return `<option value="${esc(s.id)}" ${s.id === curVal ? 'selected' : ''}>${esc(label)}</option>`;
      })
      .join('');
    if (selSession.innerHTML !== opts) {
      selSession.innerHTML = opts;
    }
    selSession.value = curVal;
  }

  const selRepo = document.getElementById('sel-repo') as HTMLSelectElement | null;
  if (selRepo) {
    const curRepo = state.selectedRepoPath || snap.active_repo_path || '';
    const inferredSet = new Set(snap.transcript?.inferred_repos || []);
    const opts = (snap.repos || [])
      .map((r: any) => {
        const star = inferredSet.has(r.path) ? '★ ' : '';
        const br = r.branch ? ` (${r.branch})` : '';
        return `<option value="${esc(r.path)}" ${r.path === curRepo ? 'selected' : ''}>${esc(star + r.name + br)}</option>`;
      })
      .join('');
    const finalOpts = opts || '<option value="">未发现 Git 仓库</option>';
    if (selRepo.innerHTML !== finalOpts) {
      selRepo.innerHTML = finalOpts;
    }
    selRepo.value = curRepo;
  }
}

function renderHeaderStatus(): void {
  const snap = state.snapshot;
  if (!snap) return;
  const runState = snap.session_meta?.run_state || 'RUN_STATE_IDLE';
  const isRunning = runState === 'RUN_STATE_RUNNING';

  const dot = document.getElementById('live-dot');
  const badge = document.getElementById('run-badge');
  if (dot) {
    dot.className = `dot ${state.paused ? 'dot-paused' : isRunning ? 'dot-running' : 'dot-idle'}`;
  }
  if (badge) {
    badge.textContent = state.paused ? '已暂停' : isRunning ? '运行中' : '空闲';
    badge.className = `pill ${state.paused ? 'pill-warn' : isRunning ? 'pill-ok' : 'pill-muted'}`;
  }

  const btnUpdate = document.getElementById('btn-update') as HTMLButtonElement | null;
  const btnRefresh = document.getElementById('btn-refresh') as HTMLButtonElement | null;
  const upd = snap.plugin_update;
  const updateBusy = state.pluginUpdating || Boolean(upd?.updating);
  if (btnUpdate) {
    const showUpdate = Boolean(upd?.update_available && upd?.latest_tag);
    btnUpdate.classList.toggle('hidden', !showUpdate);
    if (showUpdate) {
      btnUpdate.disabled = updateBusy;
      btnUpdate.textContent = updateBusy ? '更新中...' : `↑ ${upd.latest_tag}`;
      btnUpdate.title = `发现新版本 ${upd.latest_tag}（当前 v${upd.current_version || '?'}），点击一键更新并重启面板`;
    }
  }
  if (btnRefresh) {
    btnRefresh.disabled = updateBusy;
    btnRefresh.textContent = updateBusy ? '…' : '↻';
    const curVer = upd?.current_version ? `（当前 v${upd.current_version}）` : '';
    btnRefresh.title = updateBusy
      ? '正在检查并更新审阅面板...'
      : `检查并更新审阅面板本身到最新 origin${curVer}（与工作区无关）`;
  }

  const btnPause = document.getElementById('btn-pause');
  if (btnPause) btnPause.textContent = state.paused ? '▶' : '⏸';

  const unreadBtn = document.getElementById('btn-unread');
  const unreadCountEl = document.getElementById('unread-count');
  const unreadTotal = snap.counts?.unread_timeline || 0;
  if (unreadCountEl) unreadCountEl.textContent = String(unreadTotal);
  if (unreadBtn) unreadBtn.classList.toggle('btn-active', state.unreadOnly);

  // Focus & Steps
  const focusStrip = document.getElementById('focus-strip');
  const focusText = document.getElementById('focus-text');
  const btnSteps = document.getElementById('btn-toggle-steps');
  const stepsList = document.getElementById('steps-list');
  const focus = snap.transcript?.focus || '';
  const steps: any[] = snap.transcript?.steps || [];

  if (focusStrip && focusText && btnSteps && stepsList) {
    if (focus || steps.length > 0) {
      focusStrip.classList.remove('hidden');
      focusText.textContent = focus || `已完成 ${steps.filter((s) => s.status === 'done').length}/${steps.length} 个步骤`;
      if (steps.length > 0) {
        btnSteps.classList.remove('hidden');
        const doneCount = steps.filter((s) => s.status === 'done').length;
        btnSteps.textContent = `步骤 ${doneCount}/${steps.length} ${state.stepsExpanded ? '▴' : '▾'}`;
        stepsList.classList.toggle('hidden', !state.stepsExpanded);
        if (state.stepsExpanded) {
          stepsList.innerHTML = steps
            .map((s) => {
              const icon =
                s.status === 'done'
                  ? '✓'
                  : s.status === 'in_progress'
                    ? '●'
                    : s.status === 'failed'
                      ? '✗'
                      : '○';
              return `<div class="step-row"><span>${icon}</span><span>${esc(s.title)}</span></div>`;
            })
            .join('');
        }
      } else {
        btnSteps.classList.add('hidden');
        stepsList.classList.add('hidden');
      }
    } else {
      focusStrip.classList.add('hidden');
    }
  }

  // Watermark bar
  const wmBar = document.getElementById('watermark-bar');
  const wmText = document.getElementById('watermark-text');
  if (wmBar && wmText) {
    if (snap.watermark) {
      wmBar.classList.remove('hidden');
      wmText.textContent = `已审阅至步骤 #${snap.watermark.last_reviewed_step}（${relTime(snap.watermark.last_reviewed_at)}）`;
    } else {
      wmBar.classList.add('hidden');
    }
  }
}

function renderHeaderBadges(): void {
  const snap = state.snapshot;
  if (!snap) return;
  const counts = snap.counts || {};
  const ghSummary = state.github?.summary || {};

  const failingPrs = ghSummary.failing_prs || 0;
  const failingRuns = ghSummary.failing_runs || 0;
  const liveColab = counts.live_colab_sessions || 0;
  const occupiedColab =
    counts.occupied_colab_sessions ??
    (snap.colab_live?.active_sessions || []).filter((s: any) => isColabSessionOccupied(s)).length;
  const heldLocalGpus = counts.held_local_gpus || 0;
  const leasedLocalGpus = counts.leased_local_gpus || 0;
  const pendingReholdLocalGpus = counts.pending_rehold_local_gpus || 0;
  const activeLocalGpus = heldLocalGpus + leasedLocalGpus + pendingReholdLocalGpus;
  const totalManagedGpus = activeLocalGpus + liveColab;
  const colabPolling = snap.colab_poller?.status === 'running' ? 1 : 0;
  const activeSubs: any[] = (snap.subagents || []).filter((s: any) => isSubagentActive(s));
  const activeSubIds = new Set(activeSubs.map((s: any) => String(s?.id || '')));
  const runningTaskList: any[] = Array.isArray(snap.transcript?.running_tasks)
    ? snap.transcript.running_tasks
    : [];
  const runningTasks = (counts.running_tasks || 0) + colabPolling;
  const runningSubs = counts.running_subagents || 0;
  const overlappedSubTasks = runningTaskList.filter(
    (t: any) => isSubagentTask(t) && activeSubIds.has(String(t?.subagent_id || '')),
  ).length;
  const activeWork = Math.max(0, runningTasks - overlappedSubTasks) + runningSubs;
  const attentionTotal = failingPrs + failingRuns + activeWork + liveColab;

  const setBadge = (id: string, val: number, tone?: 'err' | 'warn' | 'ok') => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = String(val);
    el.className = `tab-badge ${
      val > 0 && tone === 'err'
        ? 'has-err'
        : val > 0 && tone === 'warn'
          ? 'has-warn'
          : val > 0 && tone === 'ok'
            ? 'has-ok'
            : ''
    }`;
  };

  setBadge(
    'badge-attention',
    attentionTotal,
    failingPrs + failingRuns > 0 ? 'err' : activeWork + liveColab > 0 ? 'warn' : undefined,
  );
  setBadge(
    'badge-github',
    (ghSummary.open_prs || 0) + (ghSummary.open_issues || 0),
    failingPrs > 0 || failingRuns > 0 ? 'err' : ghSummary.pending_prs > 0 ? 'warn' : undefined,
  );
  setBadge('badge-activity', activeWork, activeWork > 0 ? 'warn' : undefined);
  setBadge('badge-diff', counts.dirty_files || 0);
  setBadge(
    'badge-colab',
    totalManagedGpus,
    occupiedColab > 0 || leasedLocalGpus > 0 || colabPolling > 0
      ? 'warn'
      : totalManagedGpus > 0
        ? 'ok'
        : undefined,
  );

  document.querySelectorAll<HTMLButtonElement>('#tab-bar .tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === state.activeTab);
  });
}

function renderMain(): void {
  const container = document.getElementById('content');
  if (!container) return;
  if (!state.snapshot) {
    container.innerHTML = '<div class="empty-state">正在加载会话状态...</div>';
    return;
  }

  const activeEl = document.activeElement as HTMLInputElement | null;
  const activeId = activeEl?.id || '';
  const shouldRestoreInput = activeId === 'colab-session-input' || activeId === 'colab-auth-code-input';
  const selStart = shouldRestoreInput ? activeEl?.selectionStart : null;
  const selEnd = shouldRestoreInput ? activeEl?.selectionEnd : null;

  let html = '';
  switch (state.activeTab) {
    case 'attention':
      html = renderAttentionTab();
      break;
    case 'github':
      html = renderGitHubTab();
      break;
    case 'activity':
      html = renderActivityTab();
      break;
    case 'diff':
      html = renderDiffTab();
      break;
    case 'colab':
      html = renderColabTab();
      break;
  }
  container.innerHTML = html;

  container.querySelectorAll<HTMLElement>('[data-auto-scroll-bottom="1"]').forEach((el) => {
    el.scrollTop = el.scrollHeight;
  });

  if (shouldRestoreInput) {
    const restored = document.getElementById(activeId) as HTMLInputElement | null;
    if (restored) {
      restored.focus();
      if (selStart !== null && selEnd !== null) {
        try {
          restored.setSelectionRange(selStart, selEnd);
        } catch {
          // ignore
        }
      }
    }
  }
}

function renderAttentionTab(): string {
  const snap = state.snapshot;
  const counts = snap.counts || {};
  const ghSummary = state.github?.summary || {};
  const sessionTitle = snap.session_meta?.title || snap.active_session_id?.slice(0, 8) || '当前会话';
  const isSessionRunning = snap.session_meta?.run_state === 'RUN_STATE_RUNNING';

  const runningTasks: any[] = snap.transcript?.running_tasks || [];
  const runningSubs: any[] = (snap.subagents || []).filter((s: any) => isSubagentActive(s));
  const liveColabSessions: any[] = snap.colab_live?.active_sessions || [];
  const colabPoller: any = snap.colab_poller || { status: 'idle' };
  const isColabPolling = colabPoller.status === 'running';
  const totalRunningTasks = runningTasks.length + (isColabPolling ? 1 : 0);

  const openPrs: any[] = (state.github?.prs || []).filter((p: any) => p.state === 'OPEN');
  const failingPrs: any[] = openPrs.filter((p: any) => p.ci?.overall === 'failure');
  const failingRuns: any[] = (state.github?.runs || [])
    .filter((r: any) => r.conclusion === 'failure' && !r.superseded)
    .slice(0, 3);
  const ciFailCount = failingPrs.length + failingRuns.length;

  const kpis = `
    <div class="kpi-grid">
      <button class="kpi" data-action="goto-tab" data-tab="github" data-gh-section="prs">
        <div class="kpi-val" style="color:${failingPrs.length > 0 ? 'var(--err-fg)' : 'var(--info-fg)'}">${ghSummary.open_prs ?? '–'} / ${ghSummary.open_issues ?? '–'}</div>
        <div class="kpi-lbl">PR / Issue</div>
      </button>
      <button class="kpi" data-action="goto-tab" data-tab="github" data-gh-section="runs">
        <div class="kpi-val" style="color:${ciFailCount > 0 ? 'var(--err-fg)' : 'var(--ok-fg)'}">${ciFailCount}</div>
        <div class="kpi-lbl">CI 失败项</div>
      </button>
      <button class="kpi" data-action="goto-tab" data-tab="activity">
        <div class="kpi-val" style="color:${totalRunningTasks + runningSubs.length > 0 ? 'var(--warn-fg)' : 'var(--fg-1)'}">${totalRunningTasks} / ${runningSubs.length}</div>
        <div class="kpi-lbl">运行任务 / 子Agent</div>
      </button>
      <button class="kpi" data-action="goto-tab" data-tab="diff">
        <div class="kpi-val">${counts.dirty_files || 0}</div>
        <div class="kpi-lbl">未提交变更</div>
      </button>
    </div>
  `;

  const blocks: string[] = [kpis];

  // 1. 当前会话高层进展摘要（结构化进度 + Markdown 富文本渲染）
  const latestMsg: string = snap.transcript?.latest_agent_message || '';
  const latestMsgTime: string = snap.transcript?.latest_agent_message_time || snap.session_meta?.update_time || '';
  const steps: any[] = snap.transcript?.steps || [];
  const doneSteps = steps.filter((s) => s.status === 'done').length;
  const pct = steps.length > 0 ? Math.round((doneSteps / steps.length) * 100) : 0;
  const msgExp = state.expandedIds.has('latest-agent-msg');
  const needsCollapse = latestMsg.length > 260 || latestMsg.split('\n').length > 6;

  const progressHtml =
    steps.length > 0
      ? `
        <div class="progress-bar-wrap">
          <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
          <div class="progress-steps">
            ${steps
              .map((s) => {
                const cls =
                  s.status === 'done'
                    ? 'step-done'
                    : s.status === 'in_progress'
                      ? 'step-active'
                      : s.status === 'failed'
                        ? 'step-failed'
                        : '';
                const icon =
                  s.status === 'done'
                    ? '✓'
                    : s.status === 'in_progress'
                      ? '●'
                      : s.status === 'failed'
                        ? '✗'
                        : '○';
                return `<div class="progress-step ${cls}"><span class="progress-step-icon">${icon}</span><span>${esc(s.title)}</span></div>`;
              })
              .join('')}
          </div>
        </div>
      `
      : '';

  const summaryBodyHtml = latestMsg
    ? `
      <div class="prose-wrap">
        <div class="prose ${needsCollapse && !msgExp ? 'prose-collapsed' : ''}">${renderMarkdown(latestMsg)}</div>
        ${
          needsCollapse
            ? `<div class="prose-toggle-row"><button class="btn-link" data-action="toggle-expand" data-id="latest-agent-msg">${msgExp ? '收起 ▴' : '展开全文 ▾'}</button></div>`
            : ''
        }
      </div>
    `
    : '<div class="card-meta">暂无近期总结输出。</div>';

  blocks.push(`
    <div class="section-head">
      <span class="section-title">会话高层进展</span>
    </div>
    <div class="card card-info">
      <div class="card-top">
        <div class="card-title-wrap">
          <div class="card-title">${esc(sessionTitle)}</div>
          <div class="card-meta">
            <span class="pill ${isSessionRunning ? 'pill-ok' : 'pill-muted'}">${isSessionRunning ? '运行中' : '空闲'}</span>
            ${steps.length > 0 ? `<span class="pill pill-info">步骤 ${doneSteps}/${steps.length}</span>` : ''}
            ${latestMsgTime ? `<span>最近更新 ${relTime(latestMsgTime)}</span>` : ''}
          </div>
        </div>
      </div>
      ${progressHtml}
      ${summaryBodyHtml}
    </div>
  `);

  // 2. 活跃 GPU（本地已占用 GPU + 活跃 Colab 实例）
  const localGpuManaged: any[] = (snap.local_gpu?.visible_gpus || []).filter(
    (g: any) => g.is_held || g.is_leased || g.is_pending_rehold || g.status === 'pending_rehold',
  );
  const localGpuWaiterSummary = renderGpuWaiterSummary(snap.local_gpu || {});
  if (localGpuManaged.length > 0 || liveColabSessions.length > 0 || localGpuWaiterSummary) {
    const kaState: any = snap.colab_keepalive || {};
    const kaSessions: Record<string, any> = kaState.sessions || {};
    const localGpuCards = localGpuManaged.map((g: any) => {
      const idx = Number(g.index);
      const holder = g.holder || {};
      const isReleasing = state.localGpuReleasingIndices.has(idx) || state.localGpuReleasingAll;
      if (g.is_pending_rehold || g.status === 'pending_rehold') {
        const pr = g.pending_rehold || {};
        const prLabel = String(pr.label || '').trim();
        const subMeta = [
          `${formatGib(g.memory_used_mib)} / ${formatGib(g.memory_total_mib)} GB`,
          g.external_app_count > 0 ? `${g.external_app_count} 个进程` : '',
        ]
          .filter(Boolean)
          .join(' · ');
        return `
      <div class="card card-info">
        <div class="card-top">
          <div class="card-title-wrap">
            <div class="card-title">本地 GPU ${idx} · ${esc(g.name)}</div>
            <div class="card-meta">
              <span class="pill pill-info">等待回占中</span>
              ${renderNumaBadge(g)}
              <span>等待任务进程释放显存后自动回占...</span>
            </div>
            ${prLabel ? `<div class="gpu-lease-label" title="${esc(prLabel)}">${esc(prLabel)}</div>` : ''}
            ${subMeta ? `<div class="card-meta"><span>${esc(subMeta)}</span></div>` : ''}
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" data-action="goto-tab" data-tab="colab">查看 GPU →</button>
            <button class="btn btn-sm btn-danger-soft" data-action="local-gpu-release" data-gpu-index="${idx}" title="取消自动回占并终止本用户在该卡上的进程" ${isReleasing ? 'disabled' : ''}>${isReleasing ? '释放中...' : '释放'}</button>
          </div>
        </div>
      </div>
    `;
      }
      if (g.is_leased) {
        const lease = g.lease || holder;
        const leaseId = String(lease.lease_id || holder.leased_to || '');
        const leaseLabel = String(lease.label || holder.label || '').trim();
        const ownerPid = lease.owner_pid ?? holder.owner_pid;
        const acquiredAt = String(lease.acquired_at || holder.acquired_at || holder.leased_at || '');
        const willRehold = Boolean(lease.rehold_on_release ?? holder.rehold_on_release);
        const subMeta = [
          ownerPid ? `PID ${ownerPid}` : '',
          acquiredAt ? `已借用 ${formatHoldDuration(acquiredAt)}` : '',
          `${formatGib(g.memory_used_mib)} / ${formatGib(g.memory_total_mib)} GB`,
        ]
          .filter(Boolean)
          .join(' · ');
        return `
      <div class="card card-warn card-leased">
        <div class="card-top">
          <div class="card-title-wrap">
            <div class="card-title">本地 GPU ${idx} · ${esc(g.name)}</div>
            <div class="card-meta">
              <span class="pill pill-warn">任务借用中</span>
              ${renderNumaBadge(g)}
              ${renderWorkloadClassBadge(lease)}
              ${renderDrainingBadge(lease)}
              ${willRehold ? '<span class="pill pill-info">完成后自动回占</span>' : ''}
            </div>
            ${
              leaseLabel
                ? `<div class="gpu-lease-label" title="${esc(leaseLabel)}">${esc(leaseLabel)}</div>`
                : leaseId
                  ? `<div class="gpu-lease-label" title="${esc(leaseId)}">租约 ${esc(leaseId)}</div>`
                  : ''
            }
            ${subMeta ? `<div class="card-meta"><span>${esc(subMeta)}</span></div>` : ''}
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" data-action="goto-tab" data-tab="colab">查看 GPU →</button>
            ${
              leaseId
                ? `<button class="btn btn-sm btn-secondary" data-action="local-gpu-release-lease" data-lease-id="${esc(leaseId)}" data-gpu-index="${idx}" title="终止本用户当前任务并归还占位到卡池" ${isReleasing ? 'disabled' : ''}>${isReleasing ? '归还中...' : '归还占位'}</button>`
                : ''
            }
            <button class="btn btn-sm btn-danger-soft" data-action="local-gpu-release" data-gpu-index="${idx}" data-force="1" title="终止本用户当前任务并彻底释放 GPU ${idx}" ${isReleasing ? 'disabled' : ''}>${isReleasing ? '释放中...' : '释放'}</button>
          </div>
        </div>
      </div>
    `;
      }
      return `
      <div class="card card-ok">
        <div class="card-top">
          <div class="card-title-wrap">
            <div class="card-title">本地 GPU ${idx} · ${esc(g.name)}</div>
            <div class="card-meta">
              <span class="pill pill-ok">已占用</span>
              ${renderNumaBadge(g)}
              <span>已占位 ${formatGib(holder.mib ?? g.memory_used_mib)} GB · ${g.utilization_gpu ?? 0}% 算力</span>
              ${holder.started_at ? `<span>已保持 ${formatHoldDuration(holder.started_at)}</span>` : ''}
            </div>
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" data-action="goto-tab" data-tab="colab">查看 GPU →</button>
            <button class="btn btn-sm btn-danger-soft" data-action="local-gpu-release" data-gpu-index="${idx}" ${isReleasing ? 'disabled' : ''}>${isReleasing ? '释放中...' : '释放'}</button>
          </div>
        </div>
      </div>
    `;
    });
    const colabSmMap: Record<string, string> | undefined = snap.colab_live?.cli_options?.gpu_sm_map;
    const colabCards = liveColabSessions.map((s: any) => {
      const stopping = state.colabStoppingSessions.has(s.name);
      const kaSess = kaSessions[s.name];
      const occupied = isColabSessionOccupied(s);
      const cardTone = occupied
        ? 'card-warn card-leased'
        : kaSess?.last_status === 'error'
          ? 'card-err'
          : 'card-ok';
      return `
      <div class="card ${cardTone}">
        <div class="card-top">
          <div class="card-title-wrap">
            <div class="card-title">Colab 实例：${esc(s.name)}</div>
            <div class="card-meta">
              ${renderColabStatusPill(s)}
              ${s.accelerator ? `<span class="pill pill-info">${esc(formatColabGpuLabel(s.accelerator, colabSmMap, s.accelerator_sm))}</span>` : ''}
              ${s.machine_shape === 'HIGH_MEM' ? '<span class="pill pill-muted">大内存</span>' : ''}
              ${kaState.enabled ? renderKeepaliveSessionPill(kaSess) : ''}
              ${s.created_at ? `<span>${relTime(s.created_at)}</span>` : ''}
            </div>
            ${renderColabUsageDetailHtml(s)}
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" data-action="goto-tab" data-tab="colab">查看 GPU →</button>
            <button class="btn btn-sm btn-danger-soft" data-action="colab-stop" data-session="${esc(s.name)}" ${stopping ? 'disabled' : ''}>${stopping ? '停止中...' : '停止实例'}</button>
          </div>
        </div>
      </div>
    `;
    });
    const gpuTotal = localGpuManaged.length + liveColabSessions.length;
    blocks.push(
      `<div class="section-head"><span class="section-title">已管理 GPU（${gpuTotal}）</span></div>${localGpuWaiterSummary}<div class="card-list">${[...localGpuCards, ...colabCards].join('')}</div>`,
    );
  }

  // 3. 正在进行的子 Agent 与长任务（全部支持直接跳转）
  if (runningSubs.length > 0 || runningTasks.length > 0 || isColabPolling) {
    const colabPollCard = isColabPolling
      ? `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">Colab GPU 轮询申请：${esc(formatColabGpuLabel(colabPoller.gpu, snap.colab_live?.cli_options?.gpu_sm_map))}（${esc(colabPoller.session_name)}）</div>
              <div class="card-meta">
                <span class="pill pill-warn">每 ${colabPoller.interval_sec || 60}s 轮询中</span>
                <span>第 ${colabPoller.attempt || 0} 次尝试</span>
                <span data-colab-countdown="${colabPoller.next_attempt_at || 0}">${formatPollerCountdown(colabPoller.next_attempt_at)}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="goto-tab" data-tab="colab">查看 GPU →</button>
              <button class="btn btn-sm btn-danger-soft" data-action="colab-poll-stop">停止轮询</button>
            </div>
          </div>
        </div>
      `
      : '';
    const cards = [
      colabPollCard,
      ...runningSubs.map((s: any) => `
        <div class="card ${s.source === 'dsh' ? 'card-dsh' : s.source === 'cli' ? 'card-cli' : 'card-info'}">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">${esc(renderSubagentTitle(s))}</div>
              <div class="card-meta">
                ${renderSubagentPills(s)}
                <span>${esc(renderSubagentMetaLine(s))}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="goto-tab" data-tab="activity" data-inspect-subagent="${esc(s.id)}">详情 →</button>
            </div>
          </div>
          ${renderSubagentActivityLines(s)}
        </div>
      `),
      ...runningTasks.map((t: any) => `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">${esc(t.summary)}</div>
              <div class="card-meta">
                <span class="pill pill-warn">运行中</span>
                ${renderTaskOwnerPill(t)}
                <span class="pill pill-muted">${esc(catLabel(t.category))}</span>
                <span>${esc(isSubagentTask(t) ? taskOwnerLabel(t) : sessionTitle)} · ${relTime(t.updated_at)}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="goto-tab" data-tab="activity">查看任务 →</button>
            </div>
          </div>
        </div>
      `),
    ].join('');
    blocks.push(`<div class="section-head"><span class="section-title">正在进行</span></div><div class="card-list">${cards}</div>`);
  }

  // 4. 远端 PR 与 CI 状态（带直接跳转到 PR 与 Issue 对应子页）
  if (openPrs.length > 0 || failingRuns.length > 0) {
    const ciCards = [
      ...openPrs.slice(0, 4).map((pr: any) => {
        const ci = pr.ci || { overall: 'none', failed: 0, passed: 0, pending: 0, total: 0, checks: [] };
        const tone = ci.overall === 'failure' ? 'err' : ci.overall === 'pending' ? 'warn' : ci.overall === 'success' ? 'ok' : 'info';
        const failedNames = (ci.checks || [])
          .filter((c: any) => c.bucket === 'failed')
          .map((c: any) => c.name)
          .join(', ');
        return `
          <div class="card card-${tone}">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">PR #${pr.number}: ${esc(pr.title)}</div>
                <div class="card-meta">
                  <span class="pill pill-${tone === 'info' ? 'muted' : tone}">CI ${esc(ciOverallLabel(ci.overall))} (${ci.passed}✓ ${ci.failed}✗ ${ci.pending}◷)</span>
                  ${pr.is_current_branch ? '<span class="pill pill-info">当前分支</span>' : ''}
                  <span>${esc(pr.head_branch)}</span>
                </div>
              </div>
              <div class="card-actions">
                <button class="btn btn-sm" data-action="goto-tab" data-tab="github" data-gh-section="prs">查看 PR →</button>
                <button class="btn btn-sm" data-action="open-url" data-url="${esc(pr.url)}" title="在 GitHub 打开">↗</button>
              </div>
            </div>
            ${failedNames ? `<div class="card-meta" style="color:var(--err-fg)">失败检查：${esc(failedNames)}</div>` : ''}
          </div>
        `;
      }),
      ...failingRuns.map((run: any) => `
          <div class="card card-err">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">${esc(run.workflow)}: ${esc(run.title)}</div>
                <div class="card-meta">
                  <span class="pill pill-err">CI 失败</span>
                  ${run.pr_number ? `<span class="pill pill-info">PR #${run.pr_number}</span>` : ''}
                  <span>${esc(state.github?.repo_slug || '')} · ${esc(run.branch)} · ${relTime(run.updated_at)}</span>
                </div>
              </div>
              <div class="card-actions">
                <button class="btn btn-sm" data-action="goto-tab" data-tab="github" data-gh-section="runs">查看 CI →</button>
                <button class="btn btn-sm" data-action="open-url" data-url="${esc(run.url)}" title="在 GitHub 打开">↗</button>
              </div>
            </div>
          </div>
        `),
    ].join('');
    blocks.push(`<div class="section-head"><span class="section-title">远端 PR 与 CI 状态</span><button class="btn-link" data-action="goto-tab" data-tab="github" data-gh-section="issues">查看 ${ghSummary.open_issues ?? 0} 个 Issue →</button></div><div class="card-list">${ciCards}</div>`);
  }

  // 5. 代码变更概览（一键跳转代码变更）
  const git = snap.git;
  if (git?.ok && git.dirty_count > 0) {
    const latestCommit = (git.recent_commits || [])[0];
    blocks.push(`
      <div class="section-head"><span class="section-title">工作区代码变更</span></div>
      <div class="card">
        <div class="card-top">
          <div class="card-title-wrap">
            <div class="card-title">${esc(git.repo_name)} <span class="pill pill-info">${esc(git.branch)}</span></div>
            <div class="card-meta">
              <span>${git.dirty_count} 个未提交文件</span>
              <span style="color:var(--ok-fg)">+${git.total_additions}</span>
              <span style="color:var(--err-fg)">-${git.total_deletions}</span>
            </div>
            ${latestCommit ? `<div class="card-meta">最新提交：<code>${esc(latestCommit.hash)}</code> ${esc(latestCommit.subject)}</div>` : ''}
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" data-action="goto-tab" data-tab="diff">查看 Diff →</button>
          </div>
        </div>
      </div>
    `);
  }

  return blocks.join('');
}

const HIDDEN_RUN_CONCLUSIONS = new Set(['success', 'cancelled', 'canceled', 'skipped', 'neutral', 'stale']);

function isRunActiveOrFailing(r: any): boolean {
  if (r.superseded) return false;
  if (r.status !== 'completed') return true;
  return !HIDDEN_RUN_CONCLUSIONS.has((r.conclusion || '').toLowerCase());
}

function renderGitHubTab(): string {
  const gh = state.github;
  const repoSlug = gh?.repo_slug || state.snapshot?.git?.remote_slug || '';

  const allPrs: any[] = gh?.prs || [];
  const allIssues: any[] = gh?.issues || [];
  const allRuns: any[] = gh?.runs || [];

  const activePrs = allPrs.filter((p) => (p.state || '').toUpperCase() === 'OPEN');
  const activeIssues = allIssues.filter((i) => (i.state || 'OPEN').toUpperCase() === 'OPEN');
  const activeRuns = allRuns.filter(isRunActiveOrFailing);

  const visiblePrs = state.ghShowAll ? allPrs : activePrs;
  const visibleIssues = state.ghShowAll ? allIssues : activeIssues;
  const visibleRuns = state.ghShowAll ? allRuns : activeRuns;

  const hiddenTotal =
    (allPrs.length - activePrs.length) +
    (allIssues.length - activeIssues.length) +
    (allRuns.length - activeRuns.length);

  const header = `
    <div class="section-head">
      <div class="filter-bar">
        <button class="chip-filter ${state.ghSection === 'prs' ? 'active' : ''}" data-action="gh-section" data-section="prs">
          PR 与 CI（${visiblePrs.length}）
        </button>
        <button class="chip-filter ${state.ghSection === 'issues' ? 'active' : ''}" data-action="gh-section" data-section="issues">
          Issue（${visibleIssues.length}）
        </button>
        <button class="chip-filter ${state.ghSection === 'runs' ? 'active' : ''}" data-action="gh-section" data-section="runs">
          CI 记录（${visibleRuns.length}）
        </button>
      </div>
      <div class="card-actions">
        <button class="btn btn-sm ${state.ghShowAll ? 'btn-active' : ''}" data-action="gh-toggle-all" title="默认隐藏 merged / closed / success / cancelled 等已结束项，点击切换显示全部">
          ${state.ghShowAll ? '✓ 显示全部' : `显示全部${hiddenTotal > 0 ? ` (+${hiddenTotal})` : ''}`}
        </button>
        <button class="btn btn-sm" data-action="refresh-gh" ${state.githubLoading ? 'disabled' : ''}>
          ${state.githubLoading ? '拉取中...' : '↻ 刷新'}
        </button>
      </div>
    </div>
    <div class="card-meta">
      <span>远端仓库：<strong>${esc(repoSlug || '未检测到')}</strong></span>
      ${gh?.branch ? `<span>· 当前分支：<code>${esc(gh.branch)}</code></span>` : ''}
      ${gh?.fetched_at ? `<span>· 更新于 ${relTime(gh.fetched_at)}${gh.from_cache ? '（缓存）' : ''}</span>` : ''}
      ${!state.ghShowAll ? '<span>· 默认隐藏已结束项</span>' : ''}
    </div>
  `;

  if ((!gh && state.githubLoading) || gh?.loading) {
    return `${header}<div class="empty-state">正在后台拉取远端 Issue、PR 与 CI 状态，完成后自动刷新...</div>`;
  }
  if (!gh) {
    return `${header}<div class="empty-state">点击「刷新」拉取远端仓库的 Issue、PR 与 CI 检查状态。</div>`;
  }

  const errBanner =
    gh.errors && gh.errors.length > 0
      ? `<div class="banner-warn">${esc(gh.errors.join(' | '))}</div>`
      : '';

  if (state.ghSection === 'prs') {
    const hiddenPrs = allPrs.length - activePrs.length;
    if (visiblePrs.length === 0) {
      return `${header}${errBanner}<div class="empty-state">${
        !state.ghShowAll && hiddenPrs > 0
          ? `当前无开启中的 PR（已隐藏 ${hiddenPrs} 个已合并/已关闭 PR）<div style="margin-top:6px"><button class="btn btn-sm" data-action="gh-toggle-all">显示全部 PR</button></div>`
          : '当前仓库暂无 PR 记录。'
      }</div>`;
    }

    const cards = visiblePrs
      .map((pr: any) => {
        const ci = pr.ci || { overall: 'none', passed: 0, failed: 0, pending: 0, total: 0, checks: [] };
        const ciTone =
          ci.overall === 'failure'
            ? 'err'
            : ci.overall === 'pending'
              ? 'warn'
              : ci.overall === 'success'
                ? 'ok'
                : 'muted';
        const ciLabel =
          ci.total > 0
            ? `CI ${ciOverallLabel(ci.overall)} (${ci.passed}✓ ${ci.failed}✗ ${ci.pending}◷)`
            : '无 CI 检查';
        const statePill =
          pr.state === 'OPEN'
            ? pr.is_draft
              ? '<span class="pill pill-muted">草稿</span>'
              : '<span class="pill pill-ok">开启中</span>'
            : pr.state === 'MERGED'
              ? '<span class="pill pill-info">已合并</span>'
              : '<span class="pill pill-muted">已关闭</span>';

        const expKey = `pr-checks-${pr.number}`;
        const manuallyExpanded = state.expandedIds.has(expKey);
        const autoExpandedFailure = ci.overall === 'failure';
        const showChecks = manuallyExpanded || autoExpandedFailure;
        const displayedChecks =
          !state.ghShowAll && autoExpandedFailure && !manuallyExpanded
            ? (ci.checks || []).filter((c: any) => c.bucket === 'failed' || c.bucket === 'pending')
            : (ci.checks || []);
        const hiddenChecksCount = (ci.checks || []).length - displayedChecks.length;
        const checksHtml =
          displayedChecks.length > 0 && showChecks
            ? `<div class="check-list">${displayedChecks
                .map((c: any) => {
                  const icon =
                    c.bucket === 'failed'
                      ? '✗'
                      : c.bucket === 'pending'
                        ? '◷'
                        : c.bucket === 'passed'
                          ? '✓'
                          : '–';
                  const pTone =
                    c.bucket === 'failed'
                      ? 'pill-err'
                      : c.bucket === 'pending'
                        ? 'pill-warn'
                        : c.bucket === 'passed'
                          ? 'pill-ok'
                          : 'pill-muted';
                  return `
                    <div class="check-row">
                      <span class="pill ${pTone}">${icon}</span>
                      <span class="check-name" title="${esc(c.workflow ? `${c.workflow} / ${c.name}` : c.name)}">${esc(c.name)}</span>
                      <span style="color:var(--fg-3);font-size:10.5px">${esc(c.status)}</span>
                      ${c.url ? `<button class="btn-link" data-action="open-url" data-url="${esc(c.url)}">日志 ↗</button>` : ''}
                    </div>
                  `;
                })
                .join('')}</div>`
            : '';

        const isOpenPr = (pr.state || '').toUpperCase() === 'OPEN';
        const cardTone = isOpenPr ? (ciTone === 'muted' ? 'info' : ciTone) : 'info';
        return `
          <div class="card card-${cardTone}">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">#${pr.number} ${esc(pr.title)}</div>
                <div class="card-meta">
                  ${statePill}
                  ${pr.is_current_branch ? '<span class="pill pill-info">当前分支</span>' : ''}
                  ${isOpenPr ? `<span class="pill pill-${ciTone}">${esc(ciLabel)}</span>` : ''}
                  <span>+${pr.additions}/-${pr.deletions}</span>
                  <span>@${esc(pr.author)} · ${relTime(pr.updated_at)}</span>
                </div>
                <div class="card-meta">
                  <code>${esc(pr.head_branch)}</code> → <code>${esc(pr.base_branch)}</code>
                  ${pr.review_decision ? `<span class="label-tag">${esc(pr.review_decision)}</span>` : ''}
                  ${(pr.labels || []).map((lb: string) => `<span class="label-tag">${esc(lb)}</span>`).join('')}
                </div>
              </div>
              <div class="card-actions">
                <button class="btn btn-sm" data-action="open-url" data-url="${esc(pr.url)}" title="在 GitHub 打开 PR">↗</button>
              </div>
            </div>
            ${
              isOpenPr && ci.checks && ci.checks.length > 0 && (!autoExpandedFailure || hiddenChecksCount > 0 || manuallyExpanded)
                ? `<div><button class="btn-link" data-action="toggle-expand" data-id="${esc(expKey)}">${
                    manuallyExpanded
                      ? '收起检查项 ▴'
                      : autoExpandedFailure && hiddenChecksCount > 0
                        ? `展开全部 ${ci.checks.length} 项检查（已隐藏 ${hiddenChecksCount} 项通过/跳过）▾`
                        : `展开 ${ci.checks.length} 项 CI 检查 ▾`
                  }</button></div>`
                : ''
            }
            ${isOpenPr ? checksHtml : ''}
          </div>
        `;
      })
      .join('');
    return `${header}${errBanner}<div class="card-list">${cards}</div>`;
  }

  if (state.ghSection === 'issues') {
    const hiddenIssues = allIssues.length - activeIssues.length;
    if (visibleIssues.length === 0) {
      return `${header}${errBanner}<div class="empty-state">${
        !state.ghShowAll && hiddenIssues > 0
          ? `${esc(repoSlug)} 当前无开启中的 Issue（已隐藏 ${hiddenIssues} 个已关闭 Issue）<div style="margin-top:6px"><button class="btn btn-sm" data-action="gh-toggle-all">显示全部 Issue</button></div>`
          : `${esc(repoSlug)} 暂无开启中的 Issue。`
      }</div>`;
    }
    const cards = visibleIssues
      .map((iss: any) => {
        const isOpen = (iss.state || 'OPEN').toUpperCase() === 'OPEN';
        return `
          <div class="card">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">#${iss.number} ${esc(iss.title)}</div>
                <div class="card-meta">
                  <span class="pill ${isOpen ? 'pill-ok' : 'pill-muted'}">${isOpen ? '开启中' : '已关闭'}</span>
                  <span>@${esc(iss.author)} · ${iss.comments_count} 条评论 · ${relTime(iss.updated_at)}</span>
                  ${(iss.labels || []).map((lb: string) => `<span class="label-tag">${esc(lb)}</span>`).join('')}
                </div>
              </div>
              <div class="card-actions">
                <button class="btn btn-sm" data-action="open-url" data-url="${esc(iss.url)}" title="在 GitHub 打开 Issue">↗</button>
              </div>
            </div>
          </div>
        `;
      })
      .join('');
    return `${header}${errBanner}<div class="card-list">${cards}</div>`;
  }

  // CI Workflow Runs
  const hiddenRuns = allRuns.length - activeRuns.length;
  if (visibleRuns.length === 0) {
    return `${header}${errBanner}<div class="empty-state">${
      !state.ghShowAll && hiddenRuns > 0
        ? `当前无开启中 PR 的运行或失败 CI 记录（已隐藏 ${hiddenRuns} 条已合并/历史记录）<div style="margin-top:6px"><button class="btn btn-sm" data-action="gh-toggle-all">显示全部 CI 记录</button></div>`
        : '暂无近期 GitHub Actions 工作流记录。'
    }</div>`;
  }
  const runCards = visibleRuns
    .map((r: any) => {
      const isSuperseded = Boolean(r.superseded);
      const tone = isSuperseded
        ? 'muted'
        : r.conclusion === 'failure'
          ? 'err'
          : r.status !== 'completed'
            ? 'warn'
            : r.conclusion === 'success'
              ? 'ok'
              : 'muted';
      const label =
        r.status !== 'completed'
          ? '运行中'
          : r.conclusion === 'success'
            ? '成功'
            : r.conclusion === 'failure'
              ? '失败'
              : r.conclusion === 'cancelled'
                ? '已取消'
                : (r.conclusion || '完成');
      return `
        <div class="card card-${tone === 'muted' ? 'info' : tone}">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">${esc(r.workflow)} — ${esc(r.title)}</div>
              <div class="card-meta">
                <span class="pill pill-${tone}">${esc(label)}</span>
                ${!isSuperseded && r.pr_number ? `<span class="pill pill-info">PR #${r.pr_number}</span>` : ''}
                ${isSuperseded ? `<span class="pill pill-muted">${esc(r.superseded_reason || '已过期')}</span>` : ''}
                ${r.is_current_branch ? '<span class="pill pill-info">当前分支</span>' : ''}
                <code>${esc(r.branch)}</code>
                <span>${esc(r.event)} · ${relTime(r.updated_at || r.created_at)}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="open-url" data-url="${esc(r.url)}" title="在 GitHub 查看">↗</button>
            </div>
          </div>
        </div>
      `;
    })
    .join('');
  return `${header}${errBanner}<div class="card-list">${runCards}</div>`;
}

function renderActivityTab(): string {
  const snap = state.snapshot;
  const runningTasks: any[] = snap.transcript?.running_tasks || [];
  const colabPoller: any = snap.colab_poller || { status: 'idle' };
  const isColabPolling = colabPoller.status === 'running';
  const runningSubs: any[] = (snap.subagents || []).filter(
    (s: any) => isSubagentActive(s),
  );
  const totalRunningTasks = runningTasks.length + (isColabPolling ? 1 : 0);

  const pollerCard = isColabPolling
    ? `
      <div class="card card-warn">
        <div class="card-top">
          <div class="card-title-wrap">
            <div class="card-title">Colab GPU 轮询申请：${esc(formatColabGpuLabel(colabPoller.gpu, snap.colab_live?.cli_options?.gpu_sm_map))}（${esc(colabPoller.session_name)}）</div>
            <div class="card-meta">
              <span class="pill pill-warn">运行中</span>
              <span class="pill pill-info">Colab</span>
              <span>第 ${colabPoller.attempt || 0} 次尝试 · 每 ${colabPoller.interval_sec || 60}s</span>
              <span data-colab-countdown="${colabPoller.next_attempt_at || 0}">${formatPollerCountdown(colabPoller.next_attempt_at)}</span>
            </div>
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" data-action="goto-tab" data-tab="colab">GPU →</button>
            <button class="btn btn-sm btn-danger-soft" data-action="colab-poll-stop">停止轮询</button>
          </div>
        </div>
        ${colabPoller.last_message ? `<div class="card-meta">${esc(colabPoller.last_message)}</div>` : ''}
      </div>
    `
    : '';

  const tasksHtml =
    totalRunningTasks === 0
      ? '<div class="empty-state">当前无运行中任务。</div>'
      : `<div class="card-list">${pollerCard}${runningTasks
          .map((t) => {
            const expKey = taskExpandKey(t);
            const exp = state.expandedIds.has(expKey);
            return `
              <div class="card card-warn">
                <div class="card-top">
                  <div class="card-title-wrap">
                    <div class="card-title">${esc(t.summary)}</div>
                    <div class="card-meta">
                      <span class="pill pill-warn">运行中</span>
                      ${renderTaskOwnerPill(t)}
                      <span class="pill pill-muted">${esc(catLabel(t.category))}</span>
                      <span>步骤 #${t.step_index} · ${relTime(t.updated_at || t.created_at)}</span>
                    </div>
                  </div>
                  <div class="card-actions">
                    <button class="btn btn-sm" data-action="toggle-expand" data-id="${esc(expKey)}">${exp ? '收起' : '命令'}</button>
                  </div>
                </div>
                ${exp && t.command ? `<div class="code-block">$ ${esc(t.command)}</div>` : ''}
              </div>
            `;
          })
          .join('')}</div>`;

  const subCards =
    runningSubs.length === 0
      ? '<div class="empty-state">当前无运行中子 Agent。</div>'
      : `<div class="card-list">${runningSubs
          .map((s) => {
            const detail = state.subagentDetailCache.get(s.id);
            const exp = state.expandedIds.has(`sub-${s.id}`);
            const eventsText = detail
              ? (detail.events || [])
                  .slice(-8)
                  .map((ev: any) => formatSubagentEvent(ev))
                  .join('\n\n') || '暂无输出步骤'
              : '正在加载详情...';
            return `
              <div class="card ${s.source === 'dsh' ? 'card-dsh' : s.source === 'cli' ? 'card-cli' : 'card-ok'}">
                <div class="card-top">
                  <div class="card-title-wrap">
                    <div class="card-title">${esc(renderSubagentTitle(s))}</div>
                    <div class="card-meta">
                      ${renderSubagentPills(s)}
                      <span>${esc(renderSubagentMetaLine(s))}</span>
                    </div>
                  </div>
                  <div class="card-actions">
                    <button class="btn btn-sm" data-action="inspect-subagent" data-id="${esc(s.id)}">${exp ? '收起' : '详情'}</button>
                  </div>
                </div>
                ${renderSubagentActivityLines(s)}
                ${s.last_error ? `<div class="code-block" style="color:var(--err-fg)">${esc(s.last_error)}</div>` : ''}
                ${s.latest_output ? `<div class="code-block">${esc(s.latest_output)}</div>` : ''}
                ${exp ? `<div class="code-block">${esc(eventsText)}</div>` : ''}
              </div>
            `;
          })
          .join('')}</div>`;

  const dshSetup: any = snap.dsh_setup || null;
  const dshInstalling =
    state.dshInstallSubmitting || dshSetup?.install_state === 'running';
  let dshHeaderBtn = '';
  if (dshSetup) {
    if (dshInstalling) {
      dshHeaderBtn = `<button class="btn btn-sm btn-primary-soft" disabled>安装 DSH 中...</button>`;
    } else if (!dshSetup.installed) {
      dshHeaderBtn = `<button class="btn btn-sm btn-primary-soft" data-action="dsh-install" title="一键安装裸版 DeepSeek Harness (Node 24 + @deepseek-ai/dsh) 并写入默认 approval: never 通用配置">一键安装 DSH</button>`;
    } else if (!dshSetup.configured) {
      dshHeaderBtn = `<button class="btn btn-sm btn-primary-soft" data-action="dsh-install" data-config-only="1" title="已检测到 dsh，点击应用默认 approval: never 与 permission presets 通用配置">补齐 DSH 配置</button>`;
    } else {
      dshHeaderBtn = `<button class="btn btn-sm" data-action="dsh-toggle-info" title="查看 DeepSeek Harness 运行时状态与配置提示">${state.dshInfoExpanded ? '收起 DSH' : 'DSH 已就绪'}</button>`;
    }
  }

  let dshPanelHtml = '';
  if (dshSetup) {
    const istate = dshSetup.install_state || 'idle';
    const logs: string[] = Array.isArray(dshSetup.install_log) ? dshSetup.install_log : [];
    const logBlock = logs.length
      ? `<div class="code-block dsh-install-log">${esc(logs.slice(-10).join('\n'))}</div>`
      : '';
    if (istate === 'running' || state.dshInstallSubmitting) {
      dshPanelHtml = `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">正在安装裸版 DeepSeek Harness</div>
              <div class="card-meta">
                <span class="pill pill-warn">安装中</span>
                <span>${esc(dshSetup.install_step || dshSetup.install_message || '准备环境...')}</span>
              </div>
            </div>
          </div>
          ${logBlock}
        </div>
      `;
    } else if (istate === 'succeeded') {
      dshPanelHtml = `
        <div class="card card-dsh">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">DeepSeek Harness 已就绪</div>
              <div class="card-meta">
                <span class="pill pill-ok">已安装</span>
                ${dshSetup.dsh_version ? `<span class="pill pill-muted">dsh ${esc(dshSetup.dsh_version)}</span>` : ''}
                ${dshSetup.node_version ? `<span class="pill pill-muted">node ${esc(dshSetup.node_version)}</span>` : ''}
                ${dshSetup.approval_never ? `<span class="pill pill-info">approval: never</span>` : ''}
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="dsh-dismiss">关闭</button>
            </div>
          </div>
          <div class="card-meta">已完成裸版安装与通用权限配置（不含私有 Provider）。请手动在 <code>~/.dsh/cordis.patch.yml</code> 配置 Provider / 默认模型，并在 <code>~/.dsh/.env</code> 写入 API Key（或运行 <code>dsh auth login</code>）。</div>
          ${logBlock}
        </div>
      `;
    } else if (istate === 'failed') {
      dshPanelHtml = `
        <div class="card card-err">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">DeepSeek Harness 安装失败</div>
              <div class="card-meta">
                <span class="pill pill-err">失败</span>
                <span>${esc(dshSetup.install_error || dshSetup.install_message || '未知错误')}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm btn-primary-soft" data-action="dsh-install">重试</button>
              <button class="btn btn-sm" data-action="dsh-dismiss">关闭</button>
            </div>
          </div>
          ${logBlock}
        </div>
      `;
    } else if (state.dshInfoExpanded) {
      const providerLine = dshSetup.configured_provider
        ? `当前默认模型：<code>${esc(dshSetup.configured_provider)}${dshSetup.configured_model ? ` / ${esc(dshSetup.configured_model)}` : ''}</code>`
        : `未检测到自定义 Provider（裸版默认 <code>deepseek-official</code>，可手动编辑 <code>~/.dsh/cordis.patch.yml</code> 与 <code>~/.dsh/.env</code> 添加）。`;
      dshPanelHtml = `
        <div class="card card-dsh">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">DeepSeek Harness 运行时</div>
              <div class="card-meta">
                <span class="pill pill-ok">已就绪</span>
                ${dshSetup.dsh_version ? `<span class="pill pill-muted">dsh ${esc(dshSetup.dsh_version)}</span>` : ''}
                ${dshSetup.node_version ? `<span class="pill pill-muted">node ${esc(dshSetup.node_version)}</span>` : ''}
                ${dshSetup.approval_never ? `<span class="pill pill-info">approval: never</span>` : ''}
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="dsh-refresh">检测</button>
              <button class="btn btn-sm" data-action="dsh-install" data-force="1">重装</button>
            </div>
          </div>
          <div class="card-meta">${providerLine}</div>
          ${dshSetup.dsh_bin ? `<div class="card-meta">路径：<code>${esc(dshSetup.dsh_bin)}</code></div>` : ''}
        </div>
      `;
    }
  }

  const cliAdapters: any[] = (Array.isArray(snap.cli_adapters) ? snap.cli_adapters : []).filter(
    (a: any) => a && a.kind !== 'dsh_sdk'
  );
  let cliHeaderBtn = '';
  if (cliAdapters.length === 1) {
    const a = cliAdapters[0];
    const name = a.label || a.id || 'CLI';
    const statusText = a.installed ? `${name} 已就绪` : `${name} 未安装`;
    cliHeaderBtn = `<button class="btn btn-sm" data-action="cli-adapters-toggle-info" title="查看 ${esc(name)} CLI 适配器配置与路径">${state.cliAdaptersExpanded ? `收起 ${esc(name)}` : esc(statusText)}</button>`;
  } else if (cliAdapters.length > 1) {
    const readyCount = cliAdapters.filter((a: any) => a.installed).length;
    cliHeaderBtn = `<button class="btn btn-sm" data-action="cli-adapters-toggle-info" title="查看已配置的通用 CLI Agent 适配器">${state.cliAdaptersExpanded ? '收起 CLI 适配器' : `CLI 适配器 (${readyCount}/${cliAdapters.length})`}</button>`;
  }

  let cliAdaptersPanelHtml = '';
  if (state.cliAdaptersExpanded && cliAdapters.length > 0) {
    cliAdaptersPanelHtml = cliAdapters
      .map((a: any) => {
        const name = a.label || a.id;
        const okPill = a.installed
          ? `<span class="pill pill-ok">已就绪</span>`
          : `<span class="pill pill-err">未安装</span>`;
        const modelPill = a.default_model
          ? `<span class="pill pill-cli">${esc(a.default_model)}</span>`
          : '';
        const fmtPill = a.output_format === 'jsonl'
          ? `<span class="pill pill-info">stream-json</span>`
          : `<span class="pill pill-muted">${esc(a.output_format || 'text')}</span>`;
        const srcPill = a.source === 'user'
          ? `<span class="pill pill-muted">user</span>`
          : '';
        return `
          <div class="card card-cli">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">${esc(name)} <span class="pill pill-muted">${esc(a.id)}</span></div>
                <div class="card-meta">
                  ${okPill}
                  ${modelPill}
                  ${fmtPill}
                  ${srcPill}
                </div>
              </div>
            </div>
            ${a.resolved_binary ? `<div class="card-meta">路径：<code>${esc(a.resolved_binary)}</code></div>` : `<div class="card-meta">未在 PATH 中找到 <code>${esc(a.binary || a.id)}</code></div>`}
            <div class="card-meta">通过 MCP <code>cli-agents</code>（<code>agent_run</code> / <code>agent_spawn</code>）调用时自动显示实时进度；自定义覆盖路径：<code>~/.config/review-pane/agents.json</code></div>
          </div>
        `;
      })
      .join('');
  }

  const subHeaderBtns = [cliHeaderBtn, dshHeaderBtn].filter(Boolean).join('');

  return `
    <div class="section-head"><span class="section-title">运行中任务（${totalRunningTasks}）</span></div>
    ${tasksHtml}
    <div class="section-head">
      <span class="section-title">运行中子 Agent（${runningSubs.length}）</span>
      ${subHeaderBtns ? `<div class="section-actions">${subHeaderBtns}</div>` : ''}
    </div>
    ${cliAdaptersPanelHtml}
    ${dshPanelHtml}
    ${subCards}
  `;
}

function formatDiffLines(diffText: string): string {
  return diffText
    .split('\n')
    .map((line) => {
      const escaped = esc(line);
      if (line.startsWith('+') && !line.startsWith('+++')) {
        return `<span class="diff-line-add">${escaped}</span>`;
      }
      if (line.startsWith('-') && !line.startsWith('---')) {
        return `<span class="diff-line-del">${escaped}</span>`;
      }
      if (line.startsWith('@@')) {
        return `<span class="diff-line-hunk">${escaped}</span>`;
      }
      return escaped;
    })
    .join('\n');
}

function renderDiffTab(): string {
  const git = state.snapshot?.git;
  if (!git || !git.ok) {
    return `<div class="empty-state">${esc(git?.error || '请先在顶部选择一个 Git 仓库以查看代码变更。')}</div>`;
  }

  const summary = `
    <div class="card">
      <div class="card-top">
        <div class="card-title-wrap">
          <div class="card-title">${esc(git.repo_name)} <span class="pill pill-info">${esc(git.branch)}</span></div>
          <div class="card-meta">
            <span>${git.dirty_count} 个变更文件</span>
            <span style="color:var(--ok-fg)">+${git.total_additions}</span>
            <span style="color:var(--err-fg)">-${git.total_deletions}</span>
            ${git.ahead || git.behind ? `<span>领先 ${git.ahead} / 落后 ${git.behind}</span>` : ''}
            ${git.remote_slug ? `<span>· ${esc(git.remote_slug)}</span>` : ''}
          </div>
        </div>
      </div>
    </div>
  `;

  const files: any[] = git.files || [];
  const filesHtml =
    files.length === 0
      ? '<div class="empty-state">工作区干净，暂无未提交修改。</div>'
      : `<div class="card-list">${files
          .map((f) => {
            const diffKey = `${git.repo_path}::${f.path}`;
            const exp = state.expandedIds.has(diffKey);
            const cachedDiff = state.diffCache.get(diffKey);
            const statusPill = f.untracked
              ? '<span class="pill pill-warn">未跟踪</span>'
              : f.staged && f.unstaged
                ? '<span class="pill pill-info">暂存+修改</span>'
                : f.staged
                  ? '<span class="pill pill-ok">已暂存</span>'
                  : '<span class="pill pill-muted">已修改</span>';
            return `
              <div class="card">
                <div class="card-top">
                  <div class="card-title-wrap">
                    <div class="card-title" style="font-family:var(--font-mono);font-size:12px">${esc(f.path)}</div>
                    <div class="card-meta">
                      ${statusPill}
                      <span style="color:var(--ok-fg)">+${f.additions}</span>
                      <span style="color:var(--err-fg)">-${f.deletions}</span>
                    </div>
                  </div>
                  <div class="card-actions">
                    <button class="btn btn-sm" data-action="open-file" data-path="${esc(f.abs_path)}" title="在 Antigravity 中打开文件">打开</button>
                    <button class="btn btn-sm" data-action="toggle-diff" data-repo="${esc(git.repo_path)}" data-file="${esc(f.path)}">${exp ? '收起' : 'Diff'}</button>
                  </div>
                </div>
                ${
                  exp
                    ? `<div class="code-block">${
                        cachedDiff ? formatDiffLines(cachedDiff.diff || '') : '正在加载 Diff...'
                      }</div>`
                    : ''
                }
              </div>
            `;
          })
          .join('')}</div>`;

  const commits: any[] = git.recent_commits || [];
  const commitStatusBadge = (st: string): string => {
    if (st === 'A') return '<span class="pill pill-ok">新增</span>';
    if (st === 'D') return '<span class="pill pill-err">删除</span>';
    if (st === 'R') return '<span class="pill pill-info">重命名</span>';
    return '<span class="pill pill-muted">修改</span>';
  };
  const commitsHtml =
    commits.length > 0
      ? `
        <div class="section-head"><span class="section-title">近期提交（点击展开文件与 Diff）</span></div>
        <div class="card-list">
          ${commits
            .map((c) => {
              const commitKey = `commit::${git.repo_path}::${c.hash}`;
              const commitExp = state.expandedIds.has(commitKey);
              const cachedCommit = state.commitFilesCache.get(`${git.repo_path}::${c.hash}`);

              let detailHtml = '';
              if (commitExp) {
                if (!cachedCommit) {
                  detailHtml = '<div class="commit-detail"><div class="card-meta">正在加载提交文件列表...</div></div>';
                } else if (!cachedCommit.ok) {
                  detailHtml = `<div class="commit-detail"><div class="card-meta" style="color:var(--err-fg)">${esc(cachedCommit.error || '加载失败')}</div></div>`;
                } else {
                  const cFiles: any[] = cachedCommit.files || [];
                  const filesTree =
                    cFiles.length === 0
                      ? '<div class="card-meta">该提交无文件变更。</div>'
                      : `<div class="commit-files">${cFiles
                          .map((cf) => {
                            const cfKey = `cdiff::${git.repo_path}::${c.hash}::${cf.path}`;
                            const cfExp = state.expandedIds.has(cfKey);
                            const cachedCfDiff = state.commitDiffCache.get(`${git.repo_path}::${c.hash}::${cf.path}`);
                            return `
                              <div class="commit-file-item">
                                <div class="commit-file-row">
                                  ${commitStatusBadge(cf.status)}
                                  <span class="commit-file-path">${esc(cf.path)}</span>
                                  <span style="font-size:11px;white-space:nowrap">
                                    ${
                                      cf.binary
                                        ? '<span style="color:var(--fg-3)">二进制</span>'
                                        : `<span style="color:var(--ok-fg)">+${cf.additions}</span> <span style="color:var(--err-fg)">-${cf.deletions}</span>`
                                    }
                                  </span>
                                  <div class="card-actions">
                                    ${
                                      cf.status !== 'D'
                                        ? `<button class="btn btn-sm" data-action="open-file" data-path="${esc(cf.abs_path)}" title="在 Antigravity 中打开文件">打开</button>`
                                        : ''
                                    }
                                    <button class="btn btn-sm" data-action="toggle-commit-diff" data-repo="${esc(git.repo_path)}" data-hash="${esc(c.hash)}" data-file="${esc(cf.path)}">${cfExp ? '收起' : 'Diff ▾'}</button>
                                  </div>
                                </div>
                                ${
                                  cfExp
                                    ? `<div class="code-block">${
                                        cachedCfDiff
                                          ? cachedCfDiff.ok
                                            ? formatDiffLines(cachedCfDiff.diff || '')
                                            : esc(cachedCfDiff.error || '加载失败')
                                          : '正在加载文件 Diff...'
                                      }</div>`
                                    : ''
                                }
                              </div>
                            `;
                          })
                          .join('')}</div>`;
                  detailHtml = `
                    <div class="commit-detail">
                      ${cachedCommit.body ? `<div class="commit-body">${esc(cachedCommit.body)}</div>` : ''}
                      <div class="card-meta">
                        <span>共 ${cachedCommit.file_count} 个文件</span>
                        <span style="color:var(--ok-fg)">+${cachedCommit.total_additions}</span>
                        <span style="color:var(--err-fg)">-${cachedCommit.total_deletions}</span>
                      </div>
                      ${filesTree}
                    </div>
                  `;
                }
              }

              return `
                <div class="card">
                  <div class="card-top">
                    <div class="card-title-wrap">
                      <div class="card-title">
                        <code style="color:var(--info-fg);margin-right:4px">${esc(c.hash)}</code>${esc(c.subject)}
                      </div>
                      <div class="card-meta">
                        <span>${esc(c.author)} · ${esc(c.rel_time)}</span>
                      </div>
                    </div>
                    <div class="card-actions">
                      <button class="btn btn-sm" data-action="toggle-commit" data-repo="${esc(git.repo_path)}" data-hash="${esc(c.hash)}">${commitExp ? '收起 ▴' : '展开文件 ▾'}</button>
                    </div>
                  </div>
                  ${detailHtml}
                </div>
              `;
            })
            .join('')}
        </div>
      `
      : '';

  return `${summary}<div class="section-head"><span class="section-title">变更文件（${files.length}）</span></div>${filesHtml}${commitsHtml}`;
}

function formatPollerCountdown(nextAttemptAt?: number): string {
  if (!nextAttemptAt || nextAttemptAt <= 0) return '';
  const rem = Math.max(0, Math.ceil(nextAttemptAt - Date.now() / 1000));
  return rem > 0 ? `下次尝试：${rem}s 后` : '正在请求...';
}

function formatKeepaliveInterval(sec?: number): string {
  const s = Number(sec || 240);
  if (s >= 60 && s % 60 === 0) return `${Math.round(s / 60)}m`;
  return `${Math.round(s)}s`;
}

const COLAB_GPU_SM_FALLBACK: Record<string, string> = {
  T4: 'sm75',
  L4: 'sm89',
  G4: 'sm120a',
  H100: 'sm90a',
  A100: 'sm80',
};

function formatColabGpuLabel(
  gpu: string,
  smMap?: Record<string, string>,
  explicitSm?: string,
): string {
  const raw = String(gpu || '').trim();
  if (!raw || /\(sm\d+[a-z]?\)$/i.test(raw)) return raw;
  const upper = raw.toUpperCase();
  const sm =
    String(explicitSm || '').trim() ||
    (smMap && (smMap[raw] || smMap[upper])) ||
    COLAB_GPU_SM_FALLBACK[upper] ||
    '';
  return sm ? `${raw}(${sm})` : raw;
}

function isColabSessionOccupied(s: any): boolean {
  return s?.usage_status === 'occupied' || Boolean(s?.in_use) || Boolean(s?.running);
}

function renderColabStatusPill(s: any): string {
  if (isColabSessionOccupied(s)) {
    const tip = String(s?.in_use_reason || s?.busy_detail || '').trim();
    return `<span class="pill pill-warn"${tip ? ` title="${esc(tip)}"` : ''}><span class="pill-dot"></span>占用</span>`;
  }
  const usage = String(s?.usage_status || 'idle').toLowerCase();
  if (usage === 'idle' || usage === 'active' || !usage) {
    return '<span class="pill pill-ok"><span class="pill-dot"></span>空闲</span>';
  }
  if (usage === 'starting' || usage === 'connecting') {
    return '<span class="pill pill-info"><span class="pill-dot"></span>启动中</span>';
  }
  return `<span class="pill pill-muted">${esc(usage)}</span>`;
}

function renderColabUsageDetailHtml(s: any): string {
  if (!isColabSessionOccupied(s)) return '';
  const holder = s?.lock_holder || {};
  const detailLabel = String(s?.busy_detail || holder.command || s?.running || s?.in_use_reason || '').trim();
  const subParts: string[] = [];
  if (holder.pid) {
    subParts.push(`PID ${holder.pid}`);
  }
  if (holder.started_at_iso) {
    subParts.push(`已占用 ${formatHoldDuration(holder.started_at_iso)}`);
  }
  if (holder.worktree) {
    const parts = String(holder.worktree).split(/[\\/]/).filter(Boolean);
    const base = parts[parts.length - 1] || '';
    if (base && base !== detailLabel) {
      subParts.push(base);
    }
  }
  if (typeof s?.gpu_memory_used_mib === 'number' && s.gpu_memory_used_mib > 0) {
    const totalPart =
      typeof s?.gpu_memory_total_mib === 'number' && s.gpu_memory_total_mib > 0
        ? ` / ${formatGib(s.gpu_memory_total_mib)}`
        : '';
    subParts.push(`${formatGib(s.gpu_memory_used_mib)}${totalPart} GB`);
  }
  if (typeof s?.gpu_utilization === 'number') {
    subParts.push(`${s.gpu_utilization}% 算力`);
  }
  return `
    ${detailLabel ? `<div class="gpu-lease-label" title="${esc(detailLabel)}">${esc(detailLabel)}</div>` : ''}
    ${subParts.length > 0 ? `<div class="card-meta"><span>${esc(subParts.join(' · '))}</span></div>` : ''}
  `;
}

function renderKeepaliveSessionPill(kaSess: any): string {
  if (!kaSess || !kaSess.last_status) return '';
  if (kaSess.last_status === 'ok') {
    return '<span class="pill pill-ok">保活 ok</span>';
  }
  if (kaSess.last_status === 'skipped_busy') {
    return '<span class="pill pill-warn">busy · 跳过保活</span>';
  }
  if (kaSess.last_status === 'skipped_recent') {
    return `<span class="pill ${kaSess.ping_count > 0 ? 'pill-ok' : 'pill-info'}">近期活跃</span>`;
  }
  if (kaSess.last_status === 'expired') {
    return `<span class="pill pill-err" title="${esc(kaSess.last_error || '')}">已过期 (404)</span>`;
  }
  if (kaSess.last_status === 'error') {
    return `<span class="pill pill-err" title="${esc(kaSess.last_error || '')}">保活 error</span>`;
  }
  return '';
}

function updateColabCountdowns(): void {
  document.querySelectorAll<HTMLElement>('[data-colab-countdown]').forEach((el) => {
    const ts = Number(el.dataset.colabCountdown || 0);
    el.textContent = formatPollerCountdown(ts);
  });
}

function formatGib(mib?: number): string {
  const val = Number(mib || 0) / 1024;
  if (val <= 0) return '0';
  const rounded = Math.round(val * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

function formatHoldDuration(iso?: string): string {
  if (!iso) return '刚刚';
  const ts = Date.parse(iso);
  if (Number.isNaN(ts) || ts < 946684800000) return '刚刚';
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) return `${diffSec}秒`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}分钟`;
  const hrs = Math.floor(diffSec / 3600);
  const mins = Math.floor((diffSec % 3600) / 60);
  if (hrs < 24) return mins > 0 ? `${hrs}小时${mins}分` : `${hrs}小时`;
  const days = Math.floor(hrs / 24);
  const remHrs = hrs % 24;
  return remHrs > 0 ? `${days}天${remHrs}小时` : `${days}天`;
}

function renderNumaBadge(g: any): string {
  const numa = g?.numa_node;
  if (numa === null || numa === undefined || numa === '') return '';
  return `<span class="pill pill-numa" title="Linux NUMA node ${esc(String(numa))}">NUMA ${esc(String(numa))}</span>`;
}

function renderWorkloadClassBadge(lease: any): string {
  const wc = String(lease?.workload_class || '').trim();
  if (wc === 'benchmark') {
    return '<span class="pill pill-workload-bench" title="workload_class=benchmark">bench</span>';
  }
  if (wc === 'verify') {
    return '<span class="pill pill-workload-verify" title="workload_class=verify">verify</span>';
  }
  return '';
}

function renderDrainingBadge(lease: any): string {
  if (!lease?.draining) return '';
  return '<span class="pill pill-draining" title="优雅排空中：等待任务退出后不再回占">释放中/排空</span>';
}

function formatGpuWaitReason(w: any): string {
  const reason = String(w?.waiting_reason || '').trim();
  if (!reason) return '';
  const hasGpu = w?.gpu_index !== undefined && w?.gpu_index !== null && w?.gpu_index !== '';
  if (reason === 'no_held_gpu') {
    return hasGpu ? `GPU${w.gpu_index}未占用` : '无已占用卡';
  }
  if (reason === 'busy') {
    return hasGpu ? `GPU${w.gpu_index}忙碌` : 'GPU忙碌';
  }
  if (reason === 'numa_busy') {
    return 'NUMA占用';
  }
  return reason;
}

function renderGpuWaiterSummary(localGpu: any): string {
  const waiterCount = Number(localGpu?.waiter_count || 0);
  if (waiterCount <= 0) return '';
  const waiters: any[] = Array.isArray(localGpu?.waiters) ? localGpu.waiters : [];
  const items = waiters.slice(0, 8).map((w: any) => {
    const label = String(w?.label || w?.waiter_id || '').trim() || '未命名任务';
    const wc = String(w?.workload_class || 'default');
    const policy = String(w?.numa_policy || '');
    const reasonText = formatGpuWaitReason(w);
    const reasonDetail = String(w?.waiting_detail || '').trim();
    const extra = [wc !== 'default' ? wc : '', policy, reasonText].filter(Boolean).join(' / ');
    const waiting = Number(w?.waiting_sec || 0);
    const title = `${label}${extra ? ` (${extra})` : ''} · 已等待 ${waiting.toFixed(1)}s${reasonDetail ? ` · ${reasonDetail}` : ''}`;
    return `<span class="gpu-waiter-item" title="${esc(title)}">${esc(label)}${extra ? `（${esc(extra)}）` : ''}</span>`;
  });
  const more = waiterCount > items.length ? `<span class="gpu-waiter-more">+${waiterCount - items.length}</span>` : '';
  return `<div class="gpu-waiters-line"><span class="pill pill-wait">排队中 (${waiterCount})</span>${items.join('')}${more}</div>`;
}

function formatElapsedSec(rawSec: number): string {
  const sec = Math.max(0, Math.floor(Number(rawSec) || 0));
  if (sec < 60) return `${sec}s`;
  const mins = Math.floor(sec / 60);
  const remSec = sec % 60;
  if (mins < 60) return `${mins}m${String(remSec).padStart(2, '0')}s`;
  const hrs = Math.floor(mins / 60);
  const remMin = mins % 60;
  return `${hrs}h${String(remMin).padStart(2, '0')}m`;
}

function getFleetNodesList(snap: any): any[] {
  const raw = snap?.fleet?.nodes;
  if (!raw || typeof raw !== 'object') return [];
  return Object.values(raw).filter((n: any) => n && typeof n === 'object');
}

function getFleetActiveJobs(node: any): any[] {
  const jobs = node?.active_jobs;
  return Array.isArray(jobs) ? jobs : [];
}

function renderFleetJobBadges(jobs: any[]): string {
  if (!Array.isArray(jobs) || jobs.length === 0) return '';
  return jobs
    .slice(0, 4)
    .map((j: any) => {
      const pool = String(j?.pool || 'cpu_build');
      const label = String(j?.label || j?.id || '').trim() || 'job';
      const status = String(j?.status || 'running');
      const elapsed = formatElapsedSec(Number(j?.elapsed_sec || 0));
      const cls =
        status === 'queued'
          ? 'pill-wait'
          : pool === 'gpu_exec'
            ? 'pill-warn'
            : 'pill-info';
      const title = `${pool} · ${label} · ${status} · ${elapsed}`;
      const text = `${pool} · ${label} · ${elapsed}`;
      return `<span class="pill ${cls}" title="${esc(title)}">${esc(text)}</span>`;
    })
    .join('');
}

function renderRemoteGpuBadges(node: any): string {
  const extLeases: any[] = Array.isArray(node?.external_gpu_leases) ? node.external_gpu_leases : [];
  const extPending: any[] = Array.isArray(node?.external_gpu_pending_reholds)
    ? node.external_gpu_pending_reholds
    : [];
  const extHolders: any[] = Array.isArray(node?.external_gpu_holders) ? node.external_gpu_holders : [];
  const badges: string[] = [];

  for (const item of extLeases) {
    const gidx = item?.gpu_index;
    const label = String(item?.label || '').trim() || (item?.owner_pid ? `PID ${item.owner_pid}` : item?.lease_id || 'lease');
    const dur = item?.acquired_at || item?.started_at
      ? formatHoldDuration(String(item.acquired_at || item.started_at))
      : formatElapsedSec(Number(item?.elapsed_sec || 0));
    const head = gidx !== null && gidx !== undefined ? `GPU ${gidx}` : 'GPU';
    const text = `${head} · 借用(leased) · ${label} · ${dur}`;
    badges.push(`<span class="pill pill-warn" title="${esc(text)}">${esc(text)}</span>`);
  }
  for (const item of extPending) {
    const gidx = item?.gpu_index;
    const label = String(item?.label || '').trim() || (item?.owner_pid ? `PID ${item.owner_pid}` : 'pending');
    const dur = item?.started_at
      ? formatHoldDuration(String(item.started_at))
      : formatElapsedSec(Number(item?.elapsed_sec || 0));
    const head = gidx !== null && gidx !== undefined ? `GPU ${gidx}` : 'GPU';
    const text = `${head} · 待回占 · ${label} · ${dur}`;
    badges.push(`<span class="pill pill-info" title="${esc(text)}">${esc(text)}</span>`);
  }
  for (const item of extHolders) {
    const gidx = item?.gpu_index;
    const mib = Number(item?.mib || 0);
    const label =
      String(item?.label || '').trim() ||
      (mib > 0 ? `${Math.round(mib)} MiB` : item?.pid ? `PID ${item.pid}` : 'held');
    const dur = item?.started_at
      ? formatHoldDuration(String(item.started_at))
      : formatElapsedSec(Number(item?.elapsed_sec || 0));
    const head = gidx !== null && gidx !== undefined ? `GPU ${gidx}` : 'GPU';
    const text = `${head} · 占位(held) · ${label} · ${dur}`;
    badges.push(`<span class="pill pill-info" title="${esc(text)}">${esc(text)}</span>`);
  }
  return badges.slice(0, 6).join('');
}

function renderFleetSshSection(snap: any): string {
  const sshNodes = getFleetNodesList(snap).filter((n: any) => {
    if (String(n?.transport || '') !== 'ssh') return false;
    return Boolean(n?.enabled) || getFleetActiveJobs(n).length > 0;
  });
  if (sshNodes.length === 0) return '';

  const cardsHtml = sshNodes
    .map((n: any) => {
      const id = String(n?.id || '');
      const arch = String(n?.cuda_arch || '').trim();
      const gpuIdx = n?.gpu_index;
      const sshMaster = String(n?.ssh_master || 'unknown');
      const sshPillCls =
        sshMaster === 'alive'
          ? 'pill-ok'
          : sshMaster === 'stale' || sshMaster === 'error'
            ? 'pill-err'
            : 'pill-muted';
      const remoteGpuState = String(n?.remote_gpu_state || 'n/a');
      const remoteGpuErr = String(n?.remote_gpu_error || '').trim();
      const extLeaseCount = Number(n?.external_gpu_lease_count || 0);
      const extHolderCount = Number(n?.external_gpu_holder_count || 0);
      const extPendingCount = Array.isArray(n?.external_gpu_pending_reholds)
        ? n.external_gpu_pending_reholds.length
        : 0;
      const cpuPool = n?.pools?.cpu_build || {};
      const gpuPool = n?.pools?.gpu_exec || {};
      const activeJobs = getFleetActiveJobs(n);
      const hasBusy =
        Number(cpuPool.running || 0) > 0 ||
        Number(gpuPool.running || 0) > 0 ||
        extLeaseCount > 0;
      const hasExtHold = extHolderCount > 0 || extPendingCount > 0;
      const cardCls = hasBusy ? 'card-warn' : hasExtHold ? 'card-info' : n?.enabled ? 'card-ok' : '';
      const qTotal = Number(cpuPool.queued || 0) + Number(gpuPool.queued || 0);
      const titleParts = [id];
      if (gpuIdx !== null && gpuIdx !== undefined) titleParts.push(`GPU ${gpuIdx}`);
      if (arch) titleParts.push(`sm_${arch.replace('.', '')}`);
      const badgesHtml = renderFleetJobBadges(activeJobs);
      const remoteGpuBadgesHtml = renderRemoteGpuBadges(n);
      const remoteStatePill =
        extLeaseCount > 0
          ? `<span class="pill pill-warn">远端借用 ${extLeaseCount}</span>`
          : extPendingCount > 0
            ? `<span class="pill pill-info">远端待回占 ${extPendingCount}</span>`
            : extHolderCount > 0
              ? `<span class="pill pill-info">远端占位 ${extHolderCount}</span>`
              : remoteGpuState === 'error'
                ? `<span class="pill pill-err" title="${esc(remoteGpuErr)}">远端 GPU 探测失败</span>`
                : remoteGpuState === 'idle' && Number(gpuPool.running || 0) === 0
                  ? '<span class="pill pill-muted">远端空闲</span>'
                  : remoteGpuState === 'unknown' && n?.remote_gpu_exists === false
                    ? '<span class="pill pill-muted">无远端占位记录</span>'
                    : remoteGpuState === 'unknown' && n?.enabled
                      ? '<span class="pill pill-muted">远端探测中</span>'
                      : '';
      return `
        <div class="card ${cardCls}">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">${esc(titleParts.join(' · '))}</div>
              <div class="card-meta">
                <span class="pill ${sshPillCls}">SSH ${esc(sshMaster)}</span>
                <span class="pill pill-muted">cpu_build ${Number(cpuPool.running || 0)}/${Number(cpuPool.limit || 2)}</span>
                <span class="pill pill-muted">gpu_exec ${Number(gpuPool.running || 0)}/${Number(gpuPool.limit || 1)}</span>
                ${remoteStatePill}
                ${qTotal > 0 ? `<span class="pill pill-wait">排队 ${qTotal}</span>` : ''}
                ${!n?.enabled ? '<span class="pill pill-muted">已禁用</span>' : ''}
              </div>
              ${remoteGpuBadgesHtml ? `<div class="card-meta">${remoteGpuBadgesHtml}</div>` : ''}
              ${badgesHtml ? `<div class="card-meta">${badgesHtml}</div>` : ''}
            </div>
          </div>
        </div>
      `;
    })
    .join('');

  return `
    <div class="section-head"><span class="section-title">SSH 算力节点（${sshNodes.length}）</span></div>
    <div class="card-list">${cardsHtml}</div>
  `;
}

function renderLocalGpuSection(snap: any): string {
  const localGpu = snap.local_gpu || {
    ok: false,
    available: false,
    error: '',
    total_gpus: 0,
    held_count: 0,
    leased_count: 0,
    pending_rehold_count: 0,
    idle_count: 0,
    holdable_low_vram_count: 0,
    hidden_busy_count: 0,
    visible_gpus: [],
  };
  const heldCount = Number(localGpu.held_count || 0);
  const leasedCount = Number(localGpu.leased_count || 0);
  const pendingReholdCount = Number(localGpu.pending_rehold_count || 0);
  const idleCount = Number(localGpu.idle_count || 0);
  const holdableLowVramCount = Number(localGpu.holdable_low_vram_count || 0);
  const holdMaxExistingMib = Number(localGpu.hold_max_existing_mib || 1024);
  const holdMaxThresholdLabel =
    holdMaxExistingMib > 0 && holdMaxExistingMib % 1024 === 0
      ? `${holdMaxExistingMib / 1024}GiB`
      : `${holdMaxExistingMib} MiB`;
  const totalGpus = Number(localGpu.total_gpus || 0);
  const hiddenBusyCount = Number(localGpu.hidden_busy_count || 0);
  const visibleGpus: any[] = localGpu.visible_gpus || [];
  const waitersHtml = renderGpuWaiterSummary(localGpu);
  const localFleetNodes = getFleetNodesList(snap).filter(
    (n: any) => String(n?.transport || '') === 'local',
  );
  const localCpuBuildJobs = localFleetNodes.flatMap((n: any) =>
    getFleetActiveJobs(n).filter((j: any) => String(j?.pool || '') === 'cpu_build'),
  );
  const localCpuBadgesHtml = renderFleetJobBadges(localCpuBuildJobs);
  const fleetGpuJobsForIdx = (gpuIdx: number): any[] =>
    localFleetNodes.flatMap((n: any) =>
      getFleetActiveJobs(n).filter(
        (j: any) =>
          String(j?.pool || '') === 'gpu_exec' &&
          Number(j?.gpu_index ?? n?.gpu_index) === gpuIdx,
      ),
    );

  const headerHtml = `
    <div class="section-head">
      <div class="gpu-section-head-left">
        <span class="section-title">本地 GPU（弹性空闲卡池）</span>
      </div>
      <div class="card-actions">
        ${
          heldCount > 0 || pendingReholdCount > 0
            ? `<button class="btn btn-sm btn-danger-soft" data-action="local-gpu-release-all" ${state.localGpuReleasingAll ? 'disabled' : ''}>${state.localGpuReleasingAll ? '释放中...' : '释放全部'}</button>`
            : ''
        }
        <button class="btn btn-sm btn-icon" data-action="local-gpu-refresh" title="刷新本地 GPU 状态" ${state.localGpuRefreshing ? 'disabled' : ''}>↻</button>
      </div>
    </div>
  `;

  if (!localGpu.available) {
    const errText = localGpu.error ? `（${esc(localGpu.error)}）` : '';
    return `
      ${headerHtml}
      <div class="empty-state">未检测到本地 NVIDIA GPU${errText}</div>
    `;
  }

  const leasedPart = leasedCount > 0 ? ` · 借用中 ${leasedCount} 张` : '';
  const pendingPart = pendingReholdCount > 0 ? ` · 等待回占 ${pendingReholdCount} 张` : '';
  const lowVramPart =
    holdableLowVramCount > 0
      ? ` · 可占用(<${esc(holdMaxThresholdLabel)}系统占用) ${holdableLowVramCount} 张`
      : '';
  const hiddenPart = hiddenBusyCount > 0 ? `，已隐藏 ${hiddenBusyCount} 张他人占用` : '';
  const summaryHtml = `
    <div class="gpu-summary-line">
      已占用 ${heldCount} 张${leasedPart}${pendingPart} · 当前空闲 ${idleCount} 张${lowVramPart}（共 ${totalGpus} 张本地卡${hiddenPart}）
    </div>
    ${localCpuBadgesHtml ? `<div class="gpu-waiters-line">${localCpuBadgesHtml}</div>` : ''}
  `;

  if (visibleGpus.length === 0) {
    return `
      ${headerHtml}
      ${summaryHtml}
      ${waitersHtml}
      <div class="empty-state">当前无空闲或已占用的本地 GPU（共 ${totalGpus} 张本地卡均被他人占用）</div>
    `;
  }

  const cardsHtml = visibleGpus
    .map((g: any) => {
      const idx = Number(g.index);
      const holder = g.holder || {};
      const isHolding = state.localGpuHoldingIndices.has(idx);
      const isReleasing = state.localGpuReleasingIndices.has(idx) || state.localGpuReleasingAll;

      if (g.is_held) {
        const heldMib = Number(holder.mib || g.memory_used_mib || 0);
        const util = Number(g.utilization_gpu || 0);
        const pidText = holder.pid ? `PID ${holder.pid}` : '';
        const durText = holder.started_at ? `已保持 ${formatHoldDuration(holder.started_at)}` : '';
        const subMeta = [durText, pidText].filter(Boolean).join(' · ');
        return `
          <div class="card card-ok">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">GPU ${idx} · ${esc(g.name)}</div>
                <div class="card-meta">
                  <span class="pill pill-ok">已占用</span>
                  ${renderNumaBadge(g)}
                  <span>已占位 ${formatGib(heldMib)} GB · ${util}% 算力</span>
                  ${g.external_app_count > 0 ? `<span class="pill pill-warn">另有 ${g.external_app_count} 个外部进程</span>` : ''}
                  ${renderFleetJobBadges(fleetGpuJobsForIdx(idx))}
                </div>
                ${subMeta ? `<div class="card-meta"><span>${esc(subMeta)}</span></div>` : ''}
              </div>
              <div class="card-actions">
                <button
                  class="btn btn-sm btn-danger-soft"
                  data-action="local-gpu-release"
                  data-gpu-index="${idx}"
                  title="释放占位并终止本用户在该卡上的进程"
                  ${isReleasing ? 'disabled' : ''}
                >${isReleasing ? '释放中...' : '释放'}</button>
              </div>
            </div>
          </div>
        `;
      }

      if (g.is_leased) {
        const lease = g.lease || holder;
        const leaseId = String(lease.lease_id || holder.leased_to || '');
        const leaseLabel = String(lease.label || holder.label || '').trim();
        const ownerPid = lease.owner_pid ?? holder.owner_pid;
        const acquiredAt = String(lease.acquired_at || holder.acquired_at || holder.leased_at || '');
        const willRehold = Boolean(lease.rehold_on_release ?? holder.rehold_on_release);
        const util = Number(g.utilization_gpu || 0);
        const elapsedText = acquiredAt ? `已借用 ${formatHoldDuration(acquiredAt)}` : '';
        const pidText = ownerPid ? `PID ${ownerPid}` : '';
        const vramText = `${formatGib(g.memory_used_mib)} / ${formatGib(g.memory_total_mib)} GB · ${util}% 算力`;
        const subMeta = [pidText, elapsedText, vramText].filter(Boolean).join(' · ');
        return `
          <div class="card card-warn card-leased">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">GPU ${idx} · ${esc(g.name)}</div>
                <div class="card-meta">
                  <span class="pill pill-warn">任务借用中</span>
                  ${renderNumaBadge(g)}
                  ${renderWorkloadClassBadge(lease)}
                  ${renderDrainingBadge(lease)}
                  ${willRehold ? '<span class="pill pill-info">完成后自动回占</span>' : ''}
                  ${renderFleetJobBadges(fleetGpuJobsForIdx(idx))}
                </div>
                ${
                  leaseLabel
                    ? `<div class="gpu-lease-label" title="${esc(leaseLabel)}">${esc(leaseLabel)}</div>`
                    : leaseId
                      ? `<div class="gpu-lease-label" title="${esc(leaseId)}">租约 ${esc(leaseId)}</div>`
                      : ''
                }
                ${subMeta ? `<div class="card-meta"><span>${esc(subMeta)}</span></div>` : ''}
              </div>
              <div class="card-actions">
                ${
                  leaseId
                    ? `<button class="btn btn-sm btn-secondary" data-action="local-gpu-release-lease" data-lease-id="${esc(leaseId)}" data-gpu-index="${idx}" title="终止本用户当前任务并归还占位到卡池" ${isReleasing ? 'disabled' : ''}>${isReleasing ? '归还中...' : '归还占位'}</button>`
                    : ''
                }
                <button class="btn btn-sm btn-danger-soft" data-action="local-gpu-release" data-gpu-index="${idx}" data-force="1" title="终止本用户当前任务并彻底释放 GPU ${idx}" ${isReleasing ? 'disabled' : ''}>${isReleasing ? '释放中...' : '释放'}</button>
              </div>
            </div>
          </div>
        `;
      }

      if (g.is_pending_rehold || g.status === 'pending_rehold') {
        const pr = g.pending_rehold || {};
        const prLabel = String(pr.label || '').trim();
        const util = Number(g.utilization_gpu || 0);
        const vramText = `${formatGib(g.memory_used_mib)} / ${formatGib(g.memory_total_mib)} GB · ${util}% 算力`;
        const appsText = g.external_app_count > 0 ? `${g.external_app_count} 个进程` : '';
        const subMeta = [appsText, vramText].filter(Boolean).join(' · ');
        return `
          <div class="card card-info">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">GPU ${idx} · ${esc(g.name)}</div>
                <div class="card-meta">
                  <span class="pill pill-info">等待回占中</span>
                  ${renderNumaBadge(g)}
                  <span>等待任务进程释放显存后自动回占...</span>
                </div>
                ${prLabel ? `<div class="gpu-lease-label" title="${esc(prLabel)}">${esc(prLabel)}</div>` : ''}
                ${subMeta ? `<div class="card-meta"><span>${esc(subMeta)}</span></div>` : ''}
              </div>
              <div class="card-actions">
                <button
                  class="btn btn-sm btn-danger-soft"
                  data-action="local-gpu-release"
                  data-gpu-index="${idx}"
                  title="取消自动回占并终止本用户在该卡上的进程"
                  ${isReleasing ? 'disabled' : ''}
                >${isReleasing ? '释放中...' : '释放'}</button>
              </div>
            </div>
          </div>
        `;
      }

      if (g.is_holdable_low_vram || g.status === 'holdable_low_vram') {
        const usedMib = Number(g.memory_used_mib || 0);
        const util = Number(g.utilization_gpu || 0);
        const btnTooltip = `占位 GPU ${idx}（当前仅 ${usedMib} MiB / ${util}% 算力系统占用，按剩余空闲显存安全占位）`;
        return `
          <div class="card">
            <div class="card-top">
              <div class="card-title-wrap">
                <div class="card-title">GPU ${idx} · ${esc(g.name)}</div>
                <div class="card-meta">
                  <span class="pill pill-info">可占用 (&lt;${esc(holdMaxThresholdLabel)}系统占用)</span>
                  ${renderNumaBadge(g)}
                  <span>已用 ${usedMib} MiB · ${formatGib(g.memory_free_mib)} / ${formatGib(g.memory_total_mib)} GB 空闲</span>
                  <span>${util}% 算力</span>
                  ${renderFleetJobBadges(fleetGpuJobsForIdx(idx))}
                </div>
              </div>
              <div class="card-actions">
                <button
                  class="btn btn-sm btn-primary-soft"
                  data-action="local-gpu-hold"
                  data-gpu-index="${idx}"
                  title="${esc(btnTooltip)}"
                  ${isHolding ? 'disabled' : ''}
                >${isHolding ? '占用中...' : '占用'}</button>
              </div>
            </div>
          </div>
        `;
      }

      // Idle local GPU
      const btnTooltip = `占位 GPU ${idx}（0% 算力，可随时一键释放）`;
      return `
        <div class="card">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">GPU ${idx} · ${esc(g.name)}</div>
              <div class="card-meta">
                <span class="pill pill-muted">空闲</span>
                ${renderNumaBadge(g)}
                <span>${formatGib(g.memory_free_mib)} / ${formatGib(g.memory_total_mib)} GB 空闲</span>
                <span>${Number(g.utilization_gpu || 0)}% 算力</span>
                ${renderFleetJobBadges(fleetGpuJobsForIdx(idx))}
              </div>
            </div>
            <div class="card-actions">
              <button
                class="btn btn-sm btn-primary-soft"
                data-action="local-gpu-hold"
                data-gpu-index="${idx}"
                title="${esc(btnTooltip)}"
                ${isHolding ? 'disabled' : ''}
              >${isHolding ? '占用中...' : '占用'}</button>
            </div>
          </div>
        </div>
      `;
    })
    .join('');

  return `
    ${headerHtml}
    ${summaryHtml}
    ${waitersHtml}
    <div class="card-list">${cardsHtml}</div>
  `;
}

function renderColabTab(): string {
  const snap = state.snapshot;
  const localGpuHtml = renderLocalGpuSection(snap);
  const live = snap.colab_live || { active_sessions: [], active_count: 0, cli_options: {} };
  const liveSessions: any[] = live.active_sessions || [];
  const cliOpts = live.cli_options || { available: false, gpu_candidates: [], gpu_sm_map: {}, supports_high_mem: false };
  const gpuCandidates: string[] = cliOpts.gpu_candidates || [];
  const gpuSmMap: Record<string, string> | undefined = cliOpts.gpu_sm_map;
  const poller = snap.colab_poller || { status: 'idle', logs: [] };
  const isPolling = poller.status === 'running';
  const colabSetup: any = snap.colab_setup || null;
  const colabAuth: any = snap.colab_auth || null;
  const colabInstalled = Boolean(colabSetup ? colabSetup.installed : cliOpts.available);
  const colabInstalling =
    state.colabInstallSubmitting || colabSetup?.install_state === 'running';
  const colabAuthState: string = colabAuth?.auth_state || 'idle';
  const colabAuthenticated = Boolean(colabAuth?.authenticated);
  const colabAuthFlowActive =
    colabAuthState === 'starting' || colabAuthState === 'waiting_code' || colabAuthState === 'exchanging';

  const colabHeaderBtns: string[] = [];
  if (colabSetup) {
    if (colabInstalling) {
      colabHeaderBtns.push(`<button class="btn btn-sm btn-primary-soft" disabled>1. 安装中...</button>`);
    } else if (!colabInstalled) {
      colabHeaderBtns.push(
        `<button class="btn btn-sm btn-primary-soft" data-action="colab-install" title="第 1 步：一键安装 google-colab-cli（隔离虚拟环境 + 软链至 ~/.local/bin/colab）">1. 安装 Colab CLI</button>`,
      );
    } else {
      colabHeaderBtns.push(
        `<button class="btn btn-sm" data-action="colab-toggle-info" title="第 1 步：查看 Google Colab CLI 运行时状态与重装入口">${state.colabInfoExpanded ? '收起 CLI' : '1. CLI 已安装'}</button>`,
      );
    }
  }
  if (colabAuth || colabSetup) {
    if (colabAuthFlowActive) {
      colabHeaderBtns.push(
        `<button class="btn btn-sm btn-primary-soft" data-action="colab-auth-toggle" title="查看进行中的 Colab OAuth2 授权链接与授权码输入框">2. 授权中...</button>`,
      );
    } else if (!colabInstalled) {
      colabHeaderBtns.push(
        `<button class="btn btn-sm" disabled title="请先完成第 1 步：安装 Colab CLI">2. Colab 授权</button>`,
      );
    } else if (!colabAuthenticated) {
      colabHeaderBtns.push(
        `<button class="btn btn-sm btn-primary-soft" data-action="colab-auth-start" ${state.colabAuthSubmitting ? 'disabled' : ''} title="第 2 步：生成 Google OAuth2 授权链接并在面板中粘贴授权码完成登录">2. Colab 授权登录</button>`,
      );
    } else {
      colabHeaderBtns.push(
        `<button class="btn btn-sm" data-action="colab-auth-toggle" title="第 2 步：查看 Colab 授权状态、重新授权或退出登录">${state.colabAuthPanelExpanded ? '收起 Auth' : '2. 已授权'}</button>`,
      );
    }
  }
  const colabHeaderBtn = colabHeaderBtns.join('');

  let colabSetupPanelHtml = '';
  if (colabSetup) {
    const istate = colabSetup.install_state || 'idle';
    const logs: string[] = Array.isArray(colabSetup.install_log) ? colabSetup.install_log : [];
    const logBlock = logs.length
      ? `<div class="code-block dsh-install-log">${esc(logs.slice(-10).join('\n'))}</div>`
      : '';
    if (istate === 'running' || state.colabInstallSubmitting) {
      colabSetupPanelHtml = `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">正在安装 Google Colab CLI</div>
              <div class="card-meta">
                <span class="pill pill-warn">安装中</span>
                <span>${esc(colabSetup.install_step || colabSetup.install_message || '准备环境...')}</span>
              </div>
            </div>
          </div>
          ${logBlock}
        </div>
      `;
    } else if (istate === 'succeeded') {
      colabSetupPanelHtml = `
        <div class="card card-ok">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">Google Colab CLI 已就绪</div>
              <div class="card-meta">
                <span class="pill pill-ok">已安装</span>
                ${colabSetup.colab_version ? `<span class="pill pill-muted">colab ${esc(colabSetup.colab_version)}</span>` : ''}
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="colab-dismiss">关闭</button>
            </div>
          </div>
          <div class="card-meta">已完成第 1 步 <code>google-colab-cli</code> 安装。接下来请点击下方「第 2 步：Colab 授权登录」获取浏览器授权链接并粘贴授权码完成登录。</div>
          ${colabSetup.colab_bin ? `<div class="card-meta">路径：<code>${esc(colabSetup.colab_bin)}</code></div>` : ''}
          ${logBlock}
        </div>
      `;
    } else if (istate === 'failed') {
      colabSetupPanelHtml = `
        <div class="card card-err">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">Google Colab CLI 安装失败</div>
              <div class="card-meta">
                <span class="pill pill-err">失败</span>
                <span>${esc(colabSetup.install_error || colabSetup.install_message || '未知错误')}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm btn-primary-soft" data-action="colab-install">重试</button>
              <button class="btn btn-sm" data-action="colab-dismiss">关闭</button>
            </div>
          </div>
          ${logBlock}
        </div>
      `;
    } else if (state.colabInfoExpanded) {
      colabSetupPanelHtml = `
        <div class="card card-info">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 1 步：Google Colab CLI 运行时</div>
              <div class="card-meta">
                <span class="pill pill-ok">已安装</span>
                ${colabSetup.colab_version ? `<span class="pill pill-muted">colab ${esc(colabSetup.colab_version)}</span>` : ''}
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="colab-refresh">检测</button>
              <button class="btn btn-sm" data-action="colab-install" data-force="1">重装</button>
            </div>
          </div>
          ${colabSetup.colab_bin ? `<div class="card-meta">路径：<code>${esc(colabSetup.colab_bin)}</code></div>` : ''}
          <div class="card-meta">重装将更新独立虚拟环境中的 <code>google-colab-cli</code>；认证请使用「2. Colab 授权登录」。</div>
        </div>
      `;
    }
  }

  let colabAuthPanelHtml = '';
  if (colabAuth && colabInstalled) {
    const authUrl: string = colabAuth.auth_url || '';
    const storageLabel =
      colabAuth.storage === 'token_file'
        ? '本地 0600 凭据文件'
        : colabAuth.storage === 'keyring'
          ? '系统 Keyring'
          : '';
    if (colabAuthState === 'starting') {
      colabAuthPanelHtml = `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 2 步：Google Colab 授权登录</div>
              <div class="card-meta">
                <span class="pill pill-warn">生成链接中</span>
                <span>${esc(colabAuth.auth_message || '正在生成 Google OAuth2 授权链接...')}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="colab-auth-cancel">取消</button>
            </div>
          </div>
        </div>
      `;
    } else if (colabAuthState === 'waiting_code' && authUrl) {
      colabAuthPanelHtml = `
        <div class="card card-info">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 2 步：Google Colab 授权登录</div>
              <div class="card-meta">
                <span class="pill pill-warn">等待浏览器授权</span>
                <span>复制链接到浏览器授权后，将页面显示的授权码粘贴到下方</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="colab-auth-cancel" ${state.colabAuthSubmitting ? 'disabled' : ''}>取消</button>
            </div>
          </div>
          <div class="colab-auth-url-wrap">
            <div class="colab-auth-url" title="可直接全选复制或点击右侧按钮复制">${esc(authUrl)}</div>
            <div class="card-actions">
              <button class="btn btn-sm btn-primary-soft" data-action="colab-auth-copy-url" data-url="${esc(authUrl)}">复制链接</button>
              <button class="btn btn-sm" data-action="open-url" data-url="${esc(authUrl)}">浏览器打开</button>
            </div>
          </div>
          <div class="colab-auth-code-row">
            <label class="input-wrap grow" title="粘贴 Google 授权页面显示的 authorization code">
              <span class="select-label">授权码</span>
              <input id="colab-auth-code-input" class="input-text" type="text" value="${esc(state.colabAuthCode)}" placeholder="粘贴浏览器显示的授权码 (4/0A...)" autocomplete="off" ${state.colabAuthSubmitting ? 'disabled' : ''} />
            </label>
            <button class="btn btn-sm btn-primary-soft" data-action="colab-auth-submit" ${state.colabAuthSubmitting ? 'disabled' : ''}>${state.colabAuthSubmitting ? '验证中...' : '提交授权码'}</button>
          </div>
        </div>
      `;
    } else if (colabAuthState === 'exchanging') {
      colabAuthPanelHtml = `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 2 步：正在验证授权码</div>
              <div class="card-meta">
                <span class="pill pill-warn">验证中</span>
                <span>${esc(colabAuth.auth_message || '正在向 Google 交换 OAuth2 凭据并保存...')}</span>
              </div>
            </div>
          </div>
        </div>
      `;
    } else if (colabAuthState === 'error') {
      colabAuthPanelHtml = `
        <div class="card card-err">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 2 步：Colab 授权失败</div>
              <div class="card-meta">
                <span class="pill pill-err">鉴权失败</span>
                <span>${esc(colabAuth.auth_error || colabAuth.auth_message || '授权失败')}</span>
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm btn-primary-soft" data-action="colab-auth-start" ${state.colabAuthSubmitting ? 'disabled' : ''}>重新获取授权链接</button>
              <button class="btn btn-sm" data-action="colab-auth-cancel">关闭</button>
            </div>
          </div>
        </div>
      `;
    } else if (!colabAuthenticated) {
      colabAuthPanelHtml = `
        <div class="card card-warn">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 2 步：Google Colab 授权登录（未授权）</div>
              <div class="card-meta">
                <span class="pill pill-warn">待授权</span>
                ${colabAuth.keyring_locked ? '<span class="pill pill-muted">系统 Keyring 已锁定 · 将自动存本地 0600 文件</span>' : ''}
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm btn-primary-soft" data-action="colab-auth-start" ${state.colabAuthSubmitting ? 'disabled' : ''}>获取授权链接</button>
              <button class="btn btn-sm" data-action="colab-auth-refresh">检测</button>
            </div>
          </div>
          <div class="card-meta">点击「获取授权链接」后会在面板内直接展示 Google 登录链接，复制到浏览器授权并粘贴授权码即可完成。</div>
          ${colabAuth.auth_warning ? `<div class="card-meta" style="color:var(--warn-fg, #d99b26)">${esc(colabAuth.auth_warning)}</div>` : ''}
        </div>
      `;
    } else if (colabAuthState === 'authenticated' || state.colabAuthPanelExpanded) {
      colabAuthPanelHtml = `
        <div class="card ${colabAuthState === 'authenticated' ? 'card-ok' : 'card-info'}">
          <div class="card-top">
            <div class="card-title-wrap">
              <div class="card-title">第 2 步：Google Colab 授权状态</div>
              <div class="card-meta">
                <span class="pill pill-ok">已授权</span>
                ${colabAuth.account ? `<span class="pill pill-info">${esc(colabAuth.account)}</span>` : ''}
                ${storageLabel ? `<span class="pill pill-muted">${esc(storageLabel)}</span>` : ''}
              </div>
            </div>
            <div class="card-actions">
              <button class="btn btn-sm" data-action="colab-auth-refresh">检测</button>
              <button class="btn btn-sm" data-action="colab-auth-start" ${state.colabAuthSubmitting ? 'disabled' : ''}>重新授权</button>
              <button class="btn btn-sm btn-danger-soft" data-action="colab-auth-logout" ${state.colabAuthSubmitting ? 'disabled' : ''}>退出登录</button>
            </div>
          </div>
          ${colabAuth.usage_summary ? `<div class="card-meta">额度状态：<code>${esc(colabAuth.usage_summary)}</code></div>` : ''}
          ${colabAuth.auth_warning ? `<div class="card-meta">${esc(colabAuth.auth_warning)}</div>` : ''}
          ${colabAuth.token_path ? `<div class="card-meta">凭据路径：<code>${esc(colabAuth.token_path)}</code></div>` : ''}
        </div>
      `;
    }
  }
  const keepalive = snap.colab_keepalive || {
    enabled: false,
    interval_sec: 240,
    sessions: {},
    total_pings: 0,
    logs: [],
  };
  const kaEnabled = Boolean(keepalive.enabled);
  const kaInterval = Number(keepalive.interval_sec || 240);
  const kaSessions: Record<string, any> = keepalive.sessions || {};
  const kaLogs: string[] = keepalive.logs || [];
  const kaLogsExp = state.expandedIds.has('colab-keepalive-logs');
  const kaIntervalPresets = [120, 240, 300, 600];
  if (!kaIntervalPresets.includes(kaInterval)) {
    kaIntervalPresets.push(kaInterval);
    kaIntervalPresets.sort((a, b) => a - b);
  }
  const kaIntervalOptionsHtml = kaIntervalPresets
    .map(
      (sec) =>
        `<option value="${sec}" ${sec === kaInterval ? 'selected' : ''}>每 ${formatKeepaliveInterval(sec)}</option>`,
    )
    .join('');

  const keepaliveHtml = `
    <div class="card ${kaEnabled ? 'card-info' : ''} colab-keepalive-card">
      <div class="colab-keepalive-row">
        <div class="colab-keepalive-info">
          <span class="colab-keepalive-title">自动保活</span>
          <span class="pill ${kaEnabled ? 'pill-ok' : 'pill-muted'}">${
            kaEnabled ? `保活中 · 每 ${formatKeepaliveInterval(kaInterval)}` : '已暂停'
          }</span>
          ${keepalive.total_pings > 0 ? `<span class="colab-keepalive-stat">累计 ${keepalive.total_pings} 次</span>` : ''}
          ${kaEnabled && liveSessions.length === 0 ? '<span class="colab-keepalive-stat">等待可用实例</span>' : ''}
        </div>
        <div class="card-actions">
          <select id="colab-keepalive-interval" class="select-mini" title="保活间隔" ${state.colabKeepaliveSubmitting ? 'disabled' : ''}>
            ${kaIntervalOptionsHtml}
          </select>
          ${
            kaLogs.length > 0
              ? `<button class="btn btn-sm" data-action="toggle-expand" data-id="colab-keepalive-logs">${kaLogsExp ? '收起日志' : '日志'}</button>`
              : ''
          }
          <button
            class="btn btn-sm ${kaEnabled ? 'btn-secondary' : 'btn-primary-soft'}"
            data-action="colab-keepalive-toggle"
            ${state.colabKeepaliveSubmitting ? 'disabled' : ''}
          >${state.colabKeepaliveSubmitting ? '处理中...' : kaEnabled ? '暂停保活' : '开启保活'}</button>
        </div>
      </div>
      ${kaLogsExp && kaLogs.length > 0 ? `<div class="code-block">${esc(kaLogs.slice(-10).join('\n'))}</div>` : ''}
    </div>
  `;

  const selectedGpu =
    state.colabGpu && gpuCandidates.includes(state.colabGpu)
      ? state.colabGpu
      : gpuCandidates.includes('A100')
        ? 'A100'
        : gpuCandidates[0] || '';
  const sessionInputVal = state.colabSessionName || (selectedGpu ? `colab-${selectedGpu.toLowerCase()}` : 'colab-gpu');

  const occupiedColabCount =
    typeof live.occupied_count === 'number'
      ? live.occupied_count
      : liveSessions.filter((s) => isColabSessionOccupied(s)).length;
  const idleColabCount =
    typeof live.idle_count === 'number'
      ? live.idle_count
      : Math.max(0, liveSessions.length - occupiedColabCount);
  const colabSummaryHtml =
    liveSessions.length > 0
      ? `<div class="gpu-summary-line">占用 ${occupiedColabCount} 个 · 空闲 ${idleColabCount} 个（共 ${liveSessions.length} 个实例）</div>`
      : '';

  const liveHtml =
    liveSessions.length === 0
      ? '<div class="empty-state empty-state-compact">0</div>'
      : `<div class="card-list">${liveSessions
          .map((s) => {
            const stopping = state.colabStoppingSessions.has(s.name);
            const kaSess = kaSessions[s.name];
            const kaPill = renderKeepaliveSessionPill(kaSess);
            const occupied = isColabSessionOccupied(s);
            const matchingColabFleetNodes = getFleetNodesList(snap).filter(
              (n: any) =>
                String(n?.transport || '') === 'colab' &&
                String(n?.colab_session || n?.id || '') === String(s.name || ''),
            );
            const mismatchNode = matchingColabFleetNodes.find((n: any) => Boolean(n?.colab_mismatch));
            const isExpired = kaSess?.last_status === 'expired';
            const cardTone =
              mismatchNode || isExpired || kaSess?.last_status === 'error'
                ? 'card-err'
                : occupied
                  ? 'card-warn card-leased'
                  : 'card-ok';
            const kaMetaParts: string[] = [];
            if (kaSess?.last_ping_iso) {
              kaMetaParts.push(`上次保活 ${relTime(kaSess.last_ping_iso)}`);
            }
            if (kaSess?.ping_count > 0) {
              kaMetaParts.push(`已保活 ${kaSess.ping_count} 次`);
            }
            const colabFleetJobs = matchingColabFleetNodes.flatMap((n: any) => getFleetActiveJobs(n));
            const colabFleetBadgesHtml = renderFleetJobBadges(colabFleetJobs);
            const rawAccel = String(s?.raw_accelerator || '').trim();
            const baseAccelLabel =
              s.accelerator && rawAccel.toUpperCase() === 'NONE'
                ? `${s.accelerator} (NONE)`
                : formatColabGpuLabel(s.accelerator, gpuSmMap, s.accelerator_sm);
            const accelLabelText = isExpired ? `${baseAccelLabel} (已过期)` : baseAccelLabel;
            const accelPillClass =
              mismatchNode || isExpired || rawAccel.toUpperCase() === 'NONE' ? 'pill-err' : 'pill-info';
            return `
              <div class="card ${cardTone}">
                <div class="card-top">
                  <div class="card-title-wrap">
                    <div class="card-title">${esc(s.name)}</div>
                    <div class="card-meta">
                      ${renderColabStatusPill(s)}
                      ${s.accelerator ? `<span class="pill ${accelPillClass}">${esc(accelLabelText)}</span>` : ''}
                      ${mismatchNode ? '<span class="pill pill-err">GPU 不匹配 / CPU 降级</span>' : ''}
                      ${s.machine_shape === 'HIGH_MEM' ? '<span class="pill pill-muted">大内存</span>' : ''}
                      ${kaPill}
                      ${colabFleetBadgesHtml}
                      ${s.created_at ? `<span>${relTime(s.created_at)}</span>` : ''}
                    </div>
                    ${renderColabUsageDetailHtml(s)}
                    ${
                      mismatchNode?.colab_warning
                        ? `<div class="card-meta" style="color:var(--err-fg)">${esc(mismatchNode.colab_warning)}</div>`
                        : ''
                    }
                    ${
                      kaMetaParts.length > 0
                        ? `<div class="card-meta"><span>${esc(kaMetaParts.join(' · '))}</span></div>`
                        : ''
                    }
                    ${
                      (kaSess?.last_status === 'error' || isExpired) && kaSess?.last_error
                        ? `<div class="card-meta" style="color:var(--err-fg)">${isExpired ? '实例过期：' : '保活错误：'}${esc(kaSess.last_error)}</div>`
                        : ''
                    }
                    ${s.endpoint ? `<div class="card-meta"><code>${esc(s.endpoint)}</code></div>` : ''}
                  </div>
                  <div class="card-actions">
                    <button class="btn btn-sm btn-danger-soft" data-action="colab-stop" data-session="${esc(s.name)}" ${stopping ? 'disabled' : ''}>${stopping ? '停止中...' : '停止实例'}</button>
                  </div>
                </div>
              </div>
            `;
          })
          .join('')}</div>`;

  const isPollerAuthError = poller.status === 'error' && poller.error_kind === 'auth';
  const isPollerTransientNet = poller.status === 'running' && poller.error_kind === 'transient_network';
  const pollerStatusPill =
    poller.status === 'running'
      ? isPollerTransientNet
        ? `<span class="pill pill-warn">轮询中 · 第 ${poller.attempt || 0} 次（网络重试中）</span>`
        : `<span class="pill pill-warn">轮询中 · 第 ${poller.attempt || 0} 次（等待算力）</span>`
      : poller.status === 'acquired'
        ? '<span class="pill pill-ok">已申请成功</span>'
        : poller.status === 'cancelled'
          ? '<span class="pill pill-muted">已停止</span>'
          : isPollerAuthError
            ? '<span class="pill pill-err">鉴权失败（已停止）</span>'
            : poller.status === 'error'
              ? '<span class="pill pill-err">异常</span>'
              : '<span class="pill pill-muted">空闲</span>';

  const gpuOptionsHtml =
    gpuCandidates.length > 0
      ? gpuCandidates
          .map(
            (g) =>
              `<option value="${esc(g)}" ${g === selectedGpu ? 'selected' : ''}>${esc(formatColabGpuLabel(g, gpuSmMap))}</option>`,
          )
          .join('')
      : cliOpts.loading
        ? '<option value="">正在读取 colab CLI 型号...</option>'
        : '<option value="">未检测到可用型号</option>';

  const pollerLogs: string[] = poller.logs || [];
  const pollerHtml = `
    <div class="card ${isPollerAuthError ? 'card-err' : isPolling ? 'card-warn' : poller.status === 'acquired' ? 'card-ok' : ''}">
      <div class="card-top">
        <div class="card-title-wrap">
          <div class="card-title">自动轮询申请 Colab GPU</div>
          <div class="card-meta">
            ${pollerStatusPill}
            <span>间隔 1 分钟 · 单次请求防限流</span>
            ${
              isPolling && poller.next_attempt_at
                ? `<span data-colab-countdown="${poller.next_attempt_at}">${formatPollerCountdown(poller.next_attempt_at)}</span>`
                : ''
            }
          </div>
        </div>
      </div>

      ${
        !cliOpts.available && cliOpts.error
          ? `<div class="banner-warn banner-warn-row">
              <span>${esc(cliOpts.error)}</span>
              ${
                colabSetup && !colabSetup.installed && !colabInstalling
                  ? `<button class="btn btn-sm btn-primary-soft" data-action="colab-install">1. 安装 Colab CLI</button>`
                  : ''
              }
            </div>`
          : ''
      }

      ${
        isPollerAuthError
          ? `<div class="banner-err banner-warn-row">
              <span><strong>鉴权失败（非无卡可申请）：</strong>${esc(poller.last_message || 'Colab 未完成授权，请先授权登录')}</span>
              ${
                colabInstalled && !colabAuthFlowActive
                  ? `<button class="btn btn-sm btn-primary-soft" data-action="colab-auth-start" ${state.colabAuthSubmitting ? 'disabled' : ''}>立即授权登录</button>`
                  : ''
              }
            </div>`
          : colabInstalled && colabAuth && !colabAuthenticated && !colabAuthFlowActive
            ? `<div class="banner-warn banner-warn-row">
                <span>尚未完成第 2 步 Colab 授权，建议先完成授权再申请 GPU</span>
                <button class="btn btn-sm btn-primary-soft" data-action="colab-auth-start" ${state.colabAuthSubmitting ? 'disabled' : ''}>2. Colab 授权登录</button>
              </div>`
            : ''
      }

      <div class="colab-form-grid">
        <label class="input-wrap" title="候选型号透传自 colab new --help">
          <span class="select-label">GPU 型号</span>
          <select id="colab-gpu-select" ${isPolling || gpuCandidates.length === 0 ? 'disabled' : ''}>
            ${gpuOptionsHtml}
          </select>
        </label>
        <label class="input-wrap grow" title="分配到的 Colab 会话名称（colab new -s）">
          <span class="select-label">会话名</span>
          <input id="colab-session-input" class="input-text" type="text" value="${esc(sessionInputVal)}" placeholder="colab-a100" ${isPolling ? 'disabled' : ''} />
        </label>
        ${
          cliOpts.supports_high_mem
            ? `<label class="checkbox-label" title="透传 --high-mem 参数">
                <input id="colab-high-mem" type="checkbox" ${state.colabHighMem ? 'checked' : ''} ${isPolling ? 'disabled' : ''} />
                <span>高内存 (--high-mem)</span>
              </label>`
            : ''
        }
      </div>

      <div class="colab-action-row">
        <div class="card-actions">
          ${
            isPolling
              ? `<button class="btn btn-sm btn-danger-soft" data-action="colab-poll-stop" ${state.colabPollSubmitting ? 'disabled' : ''}>停止轮询任务</button>`
              : `<button class="btn btn-sm btn-primary-soft" data-action="colab-poll-start" ${state.colabPollSubmitting || !cliOpts.available || gpuCandidates.length === 0 ? 'disabled' : ''}>启动 1 分钟轮询申请</button>`
          }
        </div>
        <span style="font-size:11px;color:var(--fg-3)">可选型号透传自 <code>colab new --help</code></span>
      </div>

      ${poller.probe_output ? `<div class="code-block">${esc(poller.probe_output)}</div>` : ''}
      ${pollerLogs.length > 0 ? `<div id="colab-poller-logs" class="code-block" data-auto-scroll-bottom="1">${esc(pollerLogs.join('\n'))}</div>` : ''}
    </div>
  `;

  return `
    ${localGpuHtml}
    <hr class="gpu-section-divider" />
    <div class="section-head">
      <span class="section-title">Colab</span>
      ${colabHeaderBtn ? `<div class="section-actions colab-step-actions">${colabHeaderBtn}</div>` : ''}
    </div>
    ${colabSetupPanelHtml}
    ${colabAuthPanelHtml}
    ${keepaliveHtml}
    <div class="section-head">
      <span class="section-title">Colab 实例（${liveSessions.length}）</span>
      ${
        liveSessions.length > 0
          ? `<div class="section-actions"><button class="btn btn-sm btn-icon" data-action="colab-probe-telemetry" title="立即探测 Colab 实例实时 GPU 显存与算力占用" ${state.colabProbing ? 'disabled' : ''}>${state.colabProbing ? '…' : '↻'}</button></div>`
          : ''
      }
    </div>
    ${colabSummaryHtml}
    ${liveHtml}
    ${renderFleetSshSection(snap)}
    <div class="section-head"><span class="section-title">GPU 轮询申请任务</span></div>
    ${pollerHtml}
  `;
}

// --- Event Wiring ---
function setupListeners(): void {
  document.getElementById('tab-bar')?.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('.tab');
    if (!btn || !btn.dataset.tab) return;
    state.activeTab = btn.dataset.tab as TabKey;
    renderHeaderBadges();
    renderMain();
    if (state.activeTab === 'github' && !state.github) {
      void loadGitHub(false);
    }
  });

  document.getElementById('sel-session')?.addEventListener('change', async (ev) => {
    const val = (ev.target as HTMLSelectElement).value;
    state.selectedSessionId = val;
    state.manualSessionPinned = Boolean(state.hostSessionId && val !== state.hostSessionId);
    state.selectedRepoPath = '';
    state.lastRevision = null;
    state.github = null;
    state.githubRepoLoaded = '';
    if (!state.hostSessionId) {
      void callTool('save_preferences', { session_id: val, persist_global_session: true });
    }
    await pollLocal(false);
  });

  document.getElementById('sel-repo')?.addEventListener('change', async (ev) => {
    const val = (ev.target as HTMLSelectElement).value;
    state.selectedRepoPath = val;
    state.lastRevision = null;
    state.github = null;
    state.githubRepoLoaded = '';
    const sid = state.selectedSessionId || state.snapshot?.active_session_id || '';
    void callTool('save_preferences', { session_id: sid, repo_path: val });
    await pollLocal(false);
    await loadGitHub(false);
  });

  document.getElementById('sel-tail')?.addEventListener('change', async (ev) => {
    state.tailMb = Number((ev.target as HTMLSelectElement).value) || 6;
    state.lastRevision = null;
    await pollLocal(true);
  });

  document.getElementById('btn-unread')?.addEventListener('click', () => {
    state.unreadOnly = !state.unreadOnly;
    renderHeaderStatus();
    renderHeaderBadges();
    renderMain();
  });

  document.getElementById('btn-mark-reviewed')?.addEventListener('click', async () => {
    const snap = state.snapshot;
    if (!snap?.active_session_id) return;
    const step = snap.transcript?.latest_step ?? 0;
    const ts = snap.transcript?.latest_timestamp || undefined;
    await callTool('mark_reviewed', {
      session_id: snap.active_session_id,
      step_index: step,
      timestamp: ts,
    });
    showToast(`已标记审阅至步骤 #${step}`);
    await pollLocal(true);
  });

  document.getElementById('btn-clear-watermark')?.addEventListener('click', async () => {
    const sid = state.snapshot?.active_session_id;
    if (!sid) return;
    await callTool('clear_watermark', { session_id: sid });
    state.unreadOnly = false;
    showToast('已重置审阅水位线');
    await pollLocal(true);
  });

  const runPluginUpdate = async (syncOrigin: boolean): Promise<void> => {
    if (state.pluginUpdating) return;
    const upd = state.snapshot?.plugin_update;
    const targetTag = upd?.latest_tag || '';
    state.pluginUpdating = true;
    renderHeaderStatus();
    showToast(syncOrigin ? '正在检查并更新审阅面板本身（origin）...' : `正在更新插件至 ${targetTag || '最新版本'}...`);
    try {
      const res = await callTool('plugin_apply_update', { sync_origin: syncOrigin });
      if (!res?.ok) {
        state.pluginUpdating = false;
        renderHeaderStatus();
        showToast(`更新失败：${res?.error || '未知错误'}`, true);
        return;
      }
      if (res.already_latest) {
        state.pluginUpdating = false;
        renderHeaderStatus();
        const verStr = res.current_version ? `v${res.current_version}` : '';
        const shaStr = res.current_commit ? ` · ${res.current_commit}` : '';
        const suffix = verStr || shaStr ? `（${verStr}${shaStr}）` : '';
        showToast(
          res.local_ahead
            ? `审阅面板本地分支领先于 origin${suffix}`
            : `审阅面板已是最新版本${suffix}`,
        );
        await pollLocal(true);
        return;
      }
      showToast(`审阅面板已更新至 ${res.updated_to || targetTag}，正在重启面板...`);
      // Wait for the sidecar to exit and respawn, then reload to the new UI/backend
      const deadline = Date.now() + 18000;
      const prevVer = res.previous_version || '';
      const prevPid = Number(res.previous_pid || 0);
      window.setTimeout(async function waitRespawn() {
        try {
          const r = await fetch('/healthz', { cache: 'no-store' });
          if (r.ok) {
            const h = await r.json().catch(() => null);
            const pidChanged = Boolean(prevPid && h?.pid && Number(h.pid) !== prevPid);
            const verChanged = Boolean(prevVer && h?.version && h.version !== prevVer);
            if (h?.ok && (pidChanged || verChanged || Date.now() > deadline - 14000)) {
              window.location.reload();
              return;
            }
          }
        } catch {
          // expected while sidecar is restarting
        }
        if (Date.now() < deadline) {
          window.setTimeout(waitRespawn, 500);
        } else {
          window.location.reload();
        }
      }, 900);
    } catch (err: any) {
      state.pluginUpdating = false;
      renderHeaderStatus();
      showToast(`更新失败：${err?.message || err}`, true);
    }
  };

  document.getElementById('btn-update')?.addEventListener('click', () => {
    void runPluginUpdate(false);
  });

  document.getElementById('btn-pause')?.addEventListener('click', () => {
    state.paused = !state.paused;
    renderHeaderStatus();
  });

  document.getElementById('btn-refresh')?.addEventListener('click', () => {
    void runPluginUpdate(true);
  });

  document.getElementById('btn-toggle-steps')?.addEventListener('click', () => {
    state.stepsExpanded = !state.stepsExpanded;
    renderHeaderStatus();
  });

  // Delegated form inputs inside main content (Colab GPU poller & keepalive controls)
  document.getElementById('content')?.addEventListener('change', async (ev) => {
    const target = ev.target as HTMLElement;
    if (target.id === 'colab-gpu-select') {
      const val = (target as HTMLSelectElement).value;
      state.colabGpu = val;
      if (!state.colabSessionDirty && val) {
        state.colabSessionName = `colab-${val.toLowerCase()}`;
        const inp = document.getElementById('colab-session-input') as HTMLInputElement | null;
        if (inp) inp.value = state.colabSessionName;
      }
    } else if (target.id === 'colab-high-mem') {
      state.colabHighMem = (target as HTMLInputElement).checked;
    } else if (target.id === 'colab-keepalive-interval') {
      const intervalSec = Number((target as HTMLSelectElement).value) || 240;
      const kaEnabled = Boolean(state.snapshot?.colab_keepalive?.enabled);
      if (!kaEnabled || state.colabKeepaliveSubmitting) return;
      state.colabKeepaliveSubmitting = true;
      renderMain();
      try {
        const res = await postJson('/api/colab/keepalive/start', { interval_sec: intervalSec });
        if (!res?.ok) {
          showToast(`更新保活间隔失败：${res?.error || '未知错误'}`, true);
        } else {
          showToast(`已更新自动保活间隔为每 ${formatKeepaliveInterval(intervalSec)}`);
        }
      } catch (err: any) {
        showToast(`更新保活间隔失败：${err?.message || err}`, true);
      } finally {
        state.colabKeepaliveSubmitting = false;
        await pollLocal(true);
      }
    }
  });

  document.getElementById('content')?.addEventListener('input', (ev) => {
    const target = ev.target as HTMLElement;
    if (target.id === 'colab-session-input') {
      state.colabSessionName = (target as HTMLInputElement).value;
      state.colabSessionDirty = true;
    } else if (target.id === 'colab-auth-code-input') {
      state.colabAuthCode = (target as HTMLInputElement).value;
    }
  });

  document.getElementById('content')?.addEventListener('keydown', (ev) => {
    const target = ev.target as HTMLElement;
    if (target.id === 'colab-auth-code-input' && (ev as KeyboardEvent).key === 'Enter') {
      ev.preventDefault();
      const btn = document.querySelector<HTMLButtonElement>('[data-action="colab-auth-submit"]');
      btn?.click();
    }
  });

  // Delegated clicks inside main content
  document.getElementById('content')?.addEventListener('click', async (ev) => {
    const el = (ev.target as HTMLElement).closest<HTMLElement>('[data-action]');
    if (!el) return;
    const action = el.dataset.action;

    if (action === 'goto-tab' && el.dataset.tab) {
      state.activeTab = el.dataset.tab as TabKey;
      if (el.dataset.ghSection) {
        state.ghSection = el.dataset.ghSection as AppState['ghSection'];
      }
      if (el.dataset.inspectSubagent) {
        const sid = el.dataset.inspectSubagent;
        state.expandedIds.add(`sub-${sid}`);
        void callTool('get_subagent_detail', { subagent_id: sid }).then((data) => {
          if (data) {
            state.subagentDetailCache.set(sid, data);
            renderMain();
          }
        });
      }
      renderHeaderBadges();
      renderMain();
      const contentEl = document.getElementById('content');
      if (contentEl) contentEl.scrollTop = 0;
      if (state.activeTab === 'github' && !state.github) void loadGitHub(false);
    } else if (action === 'toggle-expand' && el.dataset.id) {
      if (state.expandedIds.has(el.dataset.id)) state.expandedIds.delete(el.dataset.id);
      else state.expandedIds.add(el.dataset.id);
      renderMain();
    } else if (action === 'gh-section' && el.dataset.section) {
      state.ghSection = el.dataset.section as AppState['ghSection'];
      renderMain();
    } else if (action === 'gh-toggle-all') {
      state.ghShowAll = !state.ghShowAll;
      renderMain();
    } else if (action === 'refresh-gh') {
      await loadGitHub(true);
    } else if (action === 'open-url' && el.dataset.url) {
      await openExternalUrl(el.dataset.url);
    } else if (action === 'open-file' && el.dataset.path) {
      await openFileInIde(el.dataset.path);
    } else if (action === 'toggle-diff' && el.dataset.repo && el.dataset.file) {
      const key = `${el.dataset.repo}::${el.dataset.file}`;
      if (state.expandedIds.has(key)) {
        state.expandedIds.delete(key);
        renderMain();
      } else {
        state.expandedIds.add(key);
        renderMain();
        const data = await callTool('get_file_diff', {
          repo_path: el.dataset.repo,
          file_path: el.dataset.file,
        });
        if (data) {
          state.diffCache.set(key, data);
          renderMain();
        }
      }
    } else if (action === 'toggle-commit' && el.dataset.repo && el.dataset.hash) {
      const repo = el.dataset.repo;
      const hash = el.dataset.hash;
      const expKey = `commit::${repo}::${hash}`;
      const cacheKey = `${repo}::${hash}`;
      if (state.expandedIds.has(expKey)) {
        state.expandedIds.delete(expKey);
        renderMain();
      } else {
        state.expandedIds.add(expKey);
        renderMain();
        if (!state.commitFilesCache.has(cacheKey)) {
          const data = await callTool('get_commit_files', {
            repo_path: repo,
            commit_hash: hash,
          });
          if (data) {
            state.commitFilesCache.set(cacheKey, data);
            renderMain();
          }
        }
      }
    } else if (action === 'toggle-commit-diff' && el.dataset.repo && el.dataset.hash && el.dataset.file) {
      const repo = el.dataset.repo;
      const hash = el.dataset.hash;
      const file = el.dataset.file;
      const expKey = `cdiff::${repo}::${hash}::${file}`;
      const cacheKey = `${repo}::${hash}::${file}`;
      if (state.expandedIds.has(expKey)) {
        state.expandedIds.delete(expKey);
        renderMain();
      } else {
        state.expandedIds.add(expKey);
        renderMain();
        if (!state.commitDiffCache.has(cacheKey)) {
          const data = await callTool('get_commit_file_diff', {
            repo_path: repo,
            commit_hash: hash,
            file_path: file,
          });
          if (data) {
            state.commitDiffCache.set(cacheKey, data);
            renderMain();
          }
        }
      }
    } else if (action === 'local-gpu-hold' && el.dataset.gpuIndex !== undefined) {
      const idx = Number(el.dataset.gpuIndex);
      if (Number.isNaN(idx) || state.localGpuHoldingIndices.has(idx)) return;
      state.localGpuHoldingIndices.add(idx);
      renderMain();
      showToast(`正在占用本地 GPU ${idx}...`);
      try {
        const res = await callTool('local_gpu_hold', { gpu_index: idx });
        if (!res?.ok) {
          showToast(`占用 GPU ${idx} 失败：${res?.error || '未知错误'}`, true);
        } else {
          showToast(`已占用本地 GPU ${idx}（${formatGib(res.mib)} GB）`);
        }
      } catch (err: any) {
        showToast(`占用 GPU ${idx} 失败：${err?.message || err}`, true);
      } finally {
        state.localGpuHoldingIndices.delete(idx);
        await pollLocal(true);
      }
    } else if (action === 'local-gpu-release' && el.dataset.gpuIndex !== undefined) {
      const idx = Number(el.dataset.gpuIndex);
      if (Number.isNaN(idx) || state.localGpuReleasingIndices.has(idx)) return;
      const force = el.dataset.force === '1';
      state.localGpuReleasingIndices.add(idx);
      renderMain();
      showToast(`正在释放本地 GPU ${idx} 并终止关联进程...`);
      try {
        const res = await callTool('local_gpu_release', {
          gpu_index: idx,
          force,
          kill_processes: true,
        });
        if (!res?.ok) {
          showToast(`释放 GPU ${idx} 失败：${res?.error || '未知错误'}`, true);
        } else {
          const killedN = Array.isArray(res.killed_pids) ? res.killed_pids.length : 0;
          const killPart = killedN > 0 ? `（已终止 ${killedN} 个进程）` : '';
          showToast(
            res.cancelled_pending_rehold
              ? `已取消本地 GPU ${idx} 自动回占${killPart}`
              : `已释放本地 GPU ${idx}${killPart}`,
          );
        }
      } catch (err: any) {
        showToast(`释放 GPU ${idx} 失败：${err?.message || err}`, true);
      } finally {
        state.localGpuReleasingIndices.delete(idx);
        await pollLocal(true);
      }
    } else if (action === 'local-gpu-release-all') {
      if (state.localGpuReleasingAll) return;
      state.localGpuReleasingAll = true;
      renderMain();
      showToast('正在释放全部已占用本地 GPU...');
      try {
        const res = await callTool('local_gpu_release_all', { kill_processes: true });
        if (!res?.ok) {
          showToast(`释放全部失败：${res?.error || '未知错误'}`, true);
        } else {
          const n = Array.isArray(res.released) ? res.released.length : 0;
          const killedN = Array.isArray(res.killed_pids) ? res.killed_pids.length : 0;
          const killPart = killedN > 0 ? `，并终止 ${killedN} 个进程` : '';
          showToast(`已释放 ${n} 张本地 GPU${killPart}`);
        }
      } catch (err: any) {
        showToast(`释放全部失败：${err?.message || err}`, true);
      } finally {
        state.localGpuReleasingAll = false;
        await pollLocal(true);
      }
    } else if (action === 'local-gpu-release-lease' && el.dataset.leaseId) {
      const leaseId = el.dataset.leaseId;
      const idx = Number(el.dataset.gpuIndex);
      if (!Number.isNaN(idx)) state.localGpuReleasingIndices.add(idx);
      renderMain();
      showToast(`正在终止 GPU ${Number.isNaN(idx) ? '' : idx} 任务并归还占位...`);
      try {
        const res = await callTool('local_gpu_release_lease', {
          lease_id: leaseId,
          kill_processes: true,
        });
        if (!res?.ok) {
          showToast(`归还租约失败：${res?.error || '未知错误'}`, true);
        } else {
          const killedN = Array.isArray(res.killed_pids) ? res.killed_pids.length : 0;
          const killPart = killedN > 0 ? `（已终止 ${killedN} 个进程）` : '';
          showToast(
            res.reheld
              ? `已归还租约并恢复占位 GPU ${res.gpu_index}${killPart}`
              : res.pending_rehold
                ? `已归还租约，等待显存释放后自动回占 GPU ${res.gpu_index}${killPart}`
                : `已归还租约（GPU ${res.gpu_index}）${killPart}`,
          );
        }
      } catch (err: any) {
        showToast(`归还租约失败：${err?.message || err}`, true);
      } finally {
        if (!Number.isNaN(idx)) state.localGpuReleasingIndices.delete(idx);
        await pollLocal(true);
      }
    } else if (action === 'local-gpu-refresh') {
      if (state.localGpuRefreshing) return;
      state.localGpuRefreshing = true;
      renderMain();
      try {
        await callTool('local_gpu_refresh', {});
      } catch (err: any) {
        showToast(`刷新本地 GPU 失败：${err?.message || err}`, true);
      } finally {
        state.localGpuRefreshing = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-keepalive-toggle') {
      if (state.colabKeepaliveSubmitting) return;
      const kaEnabled = Boolean(state.snapshot?.colab_keepalive?.enabled);
      const sel = document.getElementById('colab-keepalive-interval') as HTMLSelectElement | null;
      const intervalSec = Number(sel?.value || state.snapshot?.colab_keepalive?.interval_sec || 240);
      state.colabKeepaliveSubmitting = true;
      renderMain();
      try {
        if (kaEnabled) {
          const res = await postJson('/api/colab/keepalive/stop', {});
          if (!res?.ok) {
            showToast(`暂停保活失败：${res?.error || '未知错误'}`, true);
          } else {
            showToast('已暂停 Colab 自动保活');
          }
        } else {
          const res = await postJson('/api/colab/keepalive/start', { interval_sec: intervalSec });
          if (!res?.ok) {
            showToast(`开启保活失败：${res?.error || '未知错误'}`, true);
          } else {
            showToast(`已开启 Colab 自动保活（每 ${formatKeepaliveInterval(intervalSec)}）`);
          }
        }
      } catch (err: any) {
        showToast(`切换自动保活失败：${err?.message || err}`, true);
      } finally {
        state.colabKeepaliveSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-poll-start') {
      if (state.colabPollSubmitting) return;
      const gpuSel = document.getElementById('colab-gpu-select') as HTMLSelectElement | null;
      const sessInp = document.getElementById('colab-session-input') as HTMLInputElement | null;
      const hmInp = document.getElementById('colab-high-mem') as HTMLInputElement | null;
      const gpu = gpuSel?.value || state.colabGpu;
      const sessionName = (sessInp?.value || state.colabSessionName || '').trim();
      const highMem = hmInp ? hmInp.checked : state.colabHighMem;
      if (!gpu) {
        showToast('请先选择要申请的 GPU 型号', true);
        return;
      }
      state.colabGpu = gpu;
      state.colabSessionName = sessionName || `colab-${gpu.toLowerCase()}`;
      state.colabHighMem = highMem;
      state.colabPollSubmitting = true;
      renderMain();
      try {
        const res = await callTool('colab_poll_start', {
          gpu,
          session_name: state.colabSessionName,
          high_mem: highMem,
          interval_sec: 60,
        });
        if (!res?.ok) {
          showToast(`启动轮询失败：${res?.error || '未知错误'}`, true);
        } else {
          showToast(`已启动 ${formatColabGpuLabel(gpu, state.snapshot?.colab_live?.cli_options?.gpu_sm_map)} 轮询申请（每 1 分钟）`);
        }
      } catch (err: any) {
        showToast(`启动轮询失败：${err?.message || err}`, true);
      } finally {
        state.colabPollSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-poll-stop') {
      if (state.colabPollSubmitting) return;
      state.colabPollSubmitting = true;
      renderMain();
      try {
        await callTool('colab_poll_stop', {});
        showToast('已停止 Colab GPU 轮询任务');
      } catch (err: any) {
        showToast(`停止轮询失败：${err?.message || err}`, true);
      } finally {
        state.colabPollSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-probe-telemetry') {
      if (state.colabProbing) return;
      state.colabProbing = true;
      renderMain();
      showToast('正在探测 Colab 实例实时 GPU 占用...');
      try {
        const res = await callTool('colab_probe_telemetry', {});
        if (!res?.ok) {
          const errs = res?.errors ? Object.values(res.errors).join('; ') : '';
          showToast(`探测失败：${res?.error || errs || '未知错误'}`, true);
        } else {
          const n = Array.isArray(res.probed) ? res.probed.length : 0;
          showToast(n > 0 ? `已刷新 ${n} 个 Colab 实例 GPU 状态` : '当前无可探测的空闲会话');
        }
      } catch (err: any) {
        showToast(`探测失败：${err?.message || err}`, true);
      } finally {
        state.colabProbing = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-stop' && el.dataset.session) {
      const sess = el.dataset.session;
      if (state.colabStoppingSessions.has(sess)) return;
      state.colabStoppingSessions.add(sess);
      renderMain();
      showToast(`正在停止 Colab 实例 ${sess}...`);
      try {
        const res = await callTool('colab_stop', { session_name: sess });
        if (!res?.ok) {
          showToast(`停止失败：${res?.error || '未知错误'}`, true);
        } else {
          showToast(res?.pruned && res?.output ? String(res.output) : `已停止 Colab 实例 ${sess}`);
        }
      } catch (err: any) {
        showToast(`停止失败：${err?.message || err}`, true);
      } finally {
        state.colabStoppingSessions.delete(sess);
        await pollLocal(true);
      }
    } else if (action === 'dsh-install') {
      if (state.dshInstallSubmitting) return;
      const force = el.dataset.force === '1';
      const configOnly = el.dataset.configOnly === '1';
      state.dshInstallSubmitting = true;
      renderMain();
      showToast(configOnly ? '正在应用 DeepSeek Harness 通用配置...' : '已开始后台安装裸版 DeepSeek Harness...');
      try {
        const res = await callTool('dsh_setup_install', { force, config_only: configOnly });
        if (!res?.ok) {
          showToast(`启动安装失败：${res?.error || '未知错误'}`, true);
        }
      } catch (err: any) {
        showToast(`启动安装失败：${err?.message || err}`, true);
      } finally {
        state.dshInstallSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'dsh-dismiss') {
      try {
        await callTool('dsh_setup_dismiss', {});
      } finally {
        await pollLocal(true);
      }
    } else if (action === 'dsh-toggle-info') {
      state.dshInfoExpanded = !state.dshInfoExpanded;
      renderMain();
    } else if (action === 'cli-adapters-toggle-info') {
      state.cliAdaptersExpanded = !state.cliAdaptersExpanded;
      renderMain();
    } else if (action === 'dsh-refresh') {
      try {
        await callTool('dsh_setup_status', { force: true });
        showToast('已重新检测 DeepSeek Harness 状态');
      } finally {
        await pollLocal(true);
      }
    } else if (action === 'colab-install') {
      if (state.colabInstallSubmitting) return;
      const force = el.dataset.force === '1';
      state.colabInstallSubmitting = true;
      renderMain();
      showToast(force ? '已开始后台重装 Google Colab CLI...' : '已开始后台安装 Google Colab CLI...');
      try {
        const res = await callTool('colab_setup_install', { force });
        if (!res?.ok) {
          showToast(`启动安装失败：${res?.error || '未知错误'}`, true);
        }
      } catch (err: any) {
        showToast(`启动安装失败：${err?.message || err}`, true);
      } finally {
        state.colabInstallSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-dismiss') {
      try {
        await callTool('colab_setup_dismiss', {});
      } finally {
        await pollLocal(true);
      }
    } else if (action === 'colab-toggle-info') {
      state.colabInfoExpanded = !state.colabInfoExpanded;
      renderMain();
    } else if (action === 'colab-refresh') {
      try {
        await callTool('colab_setup_status', { force: true });
        showToast('已重新检测 Google Colab CLI 状态');
      } finally {
        await pollLocal(true);
      }
    } else if (action === 'colab-auth-toggle') {
      state.colabAuthPanelExpanded = !state.colabAuthPanelExpanded;
      renderMain();
    } else if (action === 'colab-auth-refresh') {
      try {
        await callTool('colab_auth_status', { force: true });
        showToast('已重新检测 Colab 授权状态');
      } finally {
        await pollLocal(true);
      }
    } else if (action === 'colab-auth-start') {
      if (state.colabAuthSubmitting) return;
      state.colabAuthSubmitting = true;
      state.colabAuthCode = '';
      state.colabAuthPanelExpanded = true;
      renderMain();
      showToast('正在生成 Google OAuth2 授权链接...');
      try {
        const res = await callTool('colab_auth_start', {});
        if (!res?.ok) {
          showToast(`获取授权链接失败：${res?.error || '未知错误'}`, true);
        } else if (res?.pending || !res?.state?.auth_url) {
          showToast('正在生成 Google OAuth2 授权链接，请稍候...');
        } else {
          showToast('授权链接已生成，请复制到浏览器完成登录并粘贴授权码');
        }
      } catch (err: any) {
        showToast(`获取授权链接失败：${err?.message || err}`, true);
      } finally {
        state.colabAuthSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-auth-copy-url') {
      const url = el.dataset.url || state.snapshot?.colab_auth?.auth_url || '';
      const ok = await copyToClipboard(url);
      showToast(ok ? '已复制 Google 授权链接，请粘贴到浏览器打开' : '复制失败，请手动选中链接复制', !ok);
    } else if (action === 'colab-auth-submit') {
      if (state.colabAuthSubmitting) return;
      const inp = document.getElementById('colab-auth-code-input') as HTMLInputElement | null;
      const code = (inp?.value ?? state.colabAuthCode ?? '').trim();
      if (!code) {
        showToast('请先粘贴浏览器返回的授权码', true);
        inp?.focus();
        return;
      }
      state.colabAuthSubmitting = true;
      renderMain();
      showToast('正在验证授权码并保存凭据...');
      try {
        const res = await callTool('colab_auth_submit', { code });
        if (!res?.ok) {
          showToast(`授权失败：${res?.error || '未知错误'}`, true);
        } else if (res?.pending) {
          showToast('仍在验证授权码，请稍候...');
        } else {
          state.colabAuthCode = '';
          showToast('Colab 授权登录成功！');
        }
      } catch (err: any) {
        showToast(`授权失败：${err?.message || err}`, true);
      } finally {
        state.colabAuthSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'colab-auth-cancel') {
      state.colabAuthCode = '';
      try {
        await callTool('colab_auth_cancel', {});
      } finally {
        await pollLocal(true);
      }
    } else if (action === 'colab-auth-logout') {
      if (state.colabAuthSubmitting) return;
      state.colabAuthSubmitting = true;
      renderMain();
      try {
        const res = await callTool('colab_auth_logout', {});
        state.colabAuthCode = '';
        if (res?.warning) {
          showToast(`已清除本地凭据：${res.warning}`, false);
        } else {
          showToast('已清除 Colab 授权凭据');
        }
      } catch (err: any) {
        showToast(`退出登录失败：${err?.message || err}`, true);
      } finally {
        state.colabAuthSubmitting = false;
        await pollLocal(true);
      }
    } else if (action === 'inspect-subagent' && el.dataset.id) {
      const sid = el.dataset.id;
      const key = `sub-${sid}`;
      if (state.expandedIds.has(key)) {
        state.expandedIds.delete(key);
        renderMain();
      } else {
        state.expandedIds.add(key);
        const data = await callTool('get_subagent_detail', { subagent_id: sid });
        if (data) state.subagentDetailCache.set(sid, data);
        renderMain();
      }
    }
  });
}

function scheduleNextPoll(): void {
  if (pollTimer !== null) window.clearTimeout(pollTimer);
  const delay = document.hidden ? 6000 : 1000;
  pollTimer = window.setTimeout(async () => {
    if (!state.paused) {
      await pollLocal(false);
    }
    scheduleNextPoll();
  }, delay);
}

// --- Bootstrap ---
async function boot(): Promise<void> {
  setupListeners();
  syncHostConversation(true);
  perfConnectEnd = performance.now();

  // If the host ever pushes a conversation/workspace change into an existing frame, follow immediately.
  window.addEventListener('message', (ev) => {
    const nextCid = ev.data?.payload?.conversationId || ev.data?.conversationId;
    if (typeof nextCid === 'string' && nextCid.trim()) {
      if (window.sidecar) window.sidecar.conversationId = nextCid.trim();
      if (syncHostConversation(false)) {
        void pollLocal(false);
      }
    }
  });

  await pollLocal(false);
  scheduleNextPoll();

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && !state.paused) {
      syncHostConversation(false);
      void pollLocal(false);
    }
    scheduleNextPoll();
  });

  window.addEventListener('focus', () => {
    if (!state.paused && syncHostConversation(false)) {
      void pollLocal(false);
    }
  });

  window.setInterval(() => {
    if (!document.hidden) {
      updateColabCountdowns();
    }
  }, 1000);
}

boot().catch((err) => {
  console.error('Review Pane boot error:', err);
  const el = document.getElementById('content');
  if (el) {
    el.innerHTML = `<div class="empty-state">初始化失败：${esc(err?.message || err)}</div>`;
  }
});
