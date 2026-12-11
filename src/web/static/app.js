/* ==========================================================================
   AU Studio — Modular Workbench Controller & Rich Visualizers
   ========================================================================== */

const STYLE_LABELS = {
  auto: '智能自适应',
  review_commentary: '复盘解说视角',
  detective_logic: '硬核逻辑推理',
  impostor_mastermind: '内鬼/带刀老六',
  comedy_canteen: '饭堂整活娱乐',
  fast_highlight: '高能快节奏爽片',
};

const ROLE_LABELS = {
  normal: '1.0x 原声',
  payoff: '1.0x 包袱',
  speedup: '快进',
  flashback: '打脸闪回',
  slowmo: '0.5x 慢放',
  hook: '开场 Hook',
};

let currentVideoId = null;
let currentMatches = [];
let activeInspectMatchId = null;
let activeInspectTab = 'clips';
let currentDetailData = null;
let activeClipIdx = 0;

let skillsCache = [];
let activeSkillName = null;
let settingsObj = null;
let crewParsedCache = null;

let pollTimer = null;
let activeJobId = null;
let lastFailedRetryPayload = null;
let lastJobLogsText = '';
let toastTimer = null;

// Single-instance audio audition player
const auditionAudio = new Audio();
let playingAssetBtn = null;
auditionAudio.addEventListener('ended', () => clearAuditionState());

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtSec(s) {
  const sec = Math.max(0, Number(s) || 0);
  const m = Math.floor(sec / 60);
  const r = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function assHexToCss(assHex) {
  // Convert ASS &H00BBGGRR -> CSS #RRGGBB
  const m = String(assHex || '').match(/&H[0-9A-Fa-f]{2}([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})/);
  if (!m) return '#9CA3AF';
  return `#${m[3]}${m[2]}${m[1]}`;
}

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('visible');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('visible'), 3000);
}

/* ==========================================================================
   Navigation & Import Drawer
   ========================================================================== */

function switchTab(name, btn) {
  document.querySelectorAll('.tab-view').forEach(el => el.classList.remove('active'));
  const target = document.getElementById('tab-' + name);
  if (target) target.classList.add('active');
  document.querySelectorAll('.rail-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');

  if (name === 'crew') loadCrewYaml();
  if (name === 'skills') loadSkills();
  if (name === 'assets') loadAssets();
  if (name === 'settings') loadSettings();
}

function toggleImportDrawer(forceState) {
  const drawer = document.getElementById('importDrawer');
  const next = typeof forceState === 'boolean' ? forceState : !drawer.classList.contains('open');
  drawer.classList.toggle('open', next);
  if (next) {
    setTimeout(() => document.getElementById('videoPathInput')?.focus(), 40);
  }
}

function switchInspectTab(name, btn) {
  activeInspectTab = name;
  ['clips', 'edl', 'story', 'perception'].forEach(k => {
    const el = document.getElementById('inspect-' + k);
    if (el) el.style.display = (activeInspectMatchId && k === name) ? 'block' : 'none';
  });
  document.querySelectorAll('[data-inspect]').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
}

/* ==========================================================================
   Video Sources & Match Roster
   ========================================================================== */

async function loadCachedVideos() {
  const res = await fetch('/api/videos');
  const list = await res.json();
  const sel = document.getElementById('cachedVideoSelect');
  sel.innerHTML = '<option value="">-- 选择已扫描录屏 --</option>';
  list.forEach(item => {
    const opt = document.createElement('option');
    opt.value = item.video_id;
    const name = (item.video.path || item.video_id).split(/[\\/]/).pop();
    opt.textContent = `${name}（${item.match_count} 局）`;
    sel.appendChild(opt);
  });
  if (currentVideoId) {
    sel.value = currentVideoId;
  } else if (list.length > 0) {
    sel.value = list[0].video_id;
    await loadVideoMatches(list[0].video_id);
  }
}

async function startSegment() {
  const path = document.getElementById('videoPathInput').value.trim();
  if (!path) return showToast('请先输入本地录屏文件路径');
  const force = document.getElementById('forceSegmentChk').checked;
  const res = await fetch('/api/segment', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_path: path, force }),
  });
  const data = await res.json();
  if (!res.ok) return showToast(data.detail || '启动失败');
  toggleImportDrawer(false);
  pollJob(data.job_id, async (job) => {
    await loadCachedVideos();
    if (job.result && job.result.video_id) {
      await loadVideoMatches(job.result.video_id);
    }
  });
}

async function loadVideoMatches(videoId) {
  if (!videoId) return;
  const isSameVideo = (videoId === currentVideoId);
  const preservedSelected = new Set(
    isSameVideo
      ? Array.from(document.querySelectorAll('.match-chk:checked')).map(el => el.value)
      : []
  );
  const preservedStyles = {};
  if (isSameVideo) {
    document.querySelectorAll('.match-style-select').forEach(sel => {
      const mid = sel.getAttribute('data-match-id');
      if (mid && sel.value) preservedStyles[mid] = sel.value;
    });
  }

  currentVideoId = videoId;
  const res = await fetch(`/api/videos/${videoId}/matches`);
  if (!res.ok) return;
  const data = await res.json();
  currentMatches = data.matches || [];

  document.getElementById('rosterHeading').textContent = `对局列表（${currentMatches.length} 局）`;
  document.getElementById('videoSummaryMeta').textContent =
    `${data.video.width}×${data.video.height} · ${fmtSec(data.video.duration_sec)} · ${data.video.audio_tracks} 音轨`;

  const grid = document.getElementById('matchGrid');
  grid.innerHTML = '';

  if (!currentMatches.length) {
    grid.innerHTML = '<div class="empty-stage" style="min-height:180px;"><p>未检测到有效对局片段。</p></div>';
    updateSelectedCount();
    return;
  }

  currentMatches.forEach(m => {
    const st = m.stage_status || {};
    const card = document.createElement('div');
    card.className = 'match-card' + (m.match_id === activeInspectMatchId ? ' active-inspect' : '');
    card.setAttribute('data-match-card', m.match_id);
    card.onclick = (e) => {
      if (e.target.closest('input, button, select, label.match-check-label')) return;
      inspectMatch(m.match_id);
    };

    const thumbToggle = (m.thumbnail_url && m.summary_thumbnail_url)
      ? `<button class="thumb-flip-btn" onclick="toggleCardThumb(event, this, '${m.thumbnail_url}', '${m.summary_thumbnail_url}')">结算图</button>`
      : '';
    const outcomeChip = m.detected_outcome
      ? `<span class="chip ok match-outcome-line" title="${escapeHtml(m.detected_outcome)}">${escapeHtml(m.detected_outcome)}</span>`
      : '';
    const previewHtml = m.quick_preview_text
      ? `<div class="quick-preview-note">${escapeHtml(m.quick_preview_text)}</div>`
      : '';
    const isChecked = preservedSelected.has(m.match_id) ? 'checked' : '';
    const selStyle = preservedStyles[m.match_id] || '';

    card.innerHTML = `
      <div class="match-card-top">
        <div class="match-thumb-wrap">
          ${m.thumbnail_url ? `<img class="match-thumb" src="${m.thumbnail_url}" data-mode="open" alt="${escapeHtml(m.match_id)}" />` : ''}
          ${thumbToggle}
        </div>
        <div class="match-info">
          <div class="match-head-row">
            <label class="match-check-label">
              <input type="checkbox" class="match-chk" value="${m.match_id}" ${isChecked} onchange="updateSelectedCount()" />
              <span class="mono">${escapeHtml(m.match_id)}</span>
            </label>
            <span class="chip accent">${escapeHtml(m.detected_role || '待识别')}</span>
          </div>
          <div class="match-time-row">
            <span class="mono">${fmtSec(m.start_sec)} – ${fmtSec(m.end_sec)} · ${Math.round(m.duration_sec)}s</span>
          </div>
          ${outcomeChip}
          <div class="stage-dots">
            <span class="stage-dot-pill ${st.stage1_vision ? 'ok' : ''}">S1</span>
            <span class="stage-dot-pill ${st.stage2_audio ? 'ok' : ''}">S2</span>
            <span class="stage-dot-pill ${st.stage3_edl ? 'ok' : ''}">S3</span>
            <span class="stage-dot-pill ${st.stage4_render ? 'ok' : ''}">S4</span>
          </div>
        </div>
      </div>
      <div class="match-card-footer">
        ${previewHtml}
        <div class="match-style-row">
          <span>视角风格</span>
          <select class="match-style-select" data-match-id="${m.match_id}">
            <option value="" ${selStyle === '' ? 'selected' : ''}>跟随全局默认</option>
            <option value="auto" ${selStyle === 'auto' ? 'selected' : ''}>智能自适应</option>
            <option value="review_commentary" ${selStyle === 'review_commentary' ? 'selected' : ''}>复盘解说（上帝视角）</option>
            <option value="detective_logic" ${selStyle === 'detective_logic' ? 'selected' : ''}>硬核逻辑推理</option>
            <option value="impostor_mastermind" ${selStyle === 'impostor_mastermind' ? 'selected' : ''}>内鬼/带刀老六</option>
            <option value="comedy_canteen" ${selStyle === 'comedy_canteen' ? 'selected' : ''}>饭堂整活娱乐</option>
            <option value="fast_highlight" ${selStyle === 'fast_highlight' ? 'selected' : ''}>高能快节奏爽片</option>
          </select>
        </div>
      </div>
    `;
    grid.appendChild(card);
  });

  updateSelectedCount();

  // Auto-open first match in Inspector on initial load so the right stage is never blank
  if (!isSameVideo && currentMatches.length > 0) {
    await inspectMatch(currentMatches[0].match_id);
  }
}

function updateSelectedCount() {
  const n = document.querySelectorAll('.match-chk:checked').length;
  const runBtn = document.getElementById('btnRunSelected');
  const forceBtn = document.getElementById('btnForceRerun');
  if (runBtn) {
    const span = runBtn.querySelector('span');
    if (span) span.textContent = `运行选中 (${n})`;
  }
  if (forceBtn) forceBtn.textContent = `强制重跑 (${n})`;
}

function toggleCardThumb(ev, btn, openUrl, sumUrl) {
  ev.stopPropagation();
  const img = btn.parentElement.querySelector('img.match-thumb');
  if (!img) return;
  if (img.dataset.mode === 'open') {
    img.src = sumUrl;
    img.dataset.mode = 'summary';
    btn.textContent = '开局图';
  } else {
    img.src = openUrl;
    img.dataset.mode = 'open';
    btn.textContent = '结算图';
  }
}

function toggleSelectAll(checked) {
  document.querySelectorAll('.match-chk').forEach(el => { el.checked = checked; });
  updateSelectedCount();
}

async function quickPreviewSelected() {
  if (!currentVideoId) return;
  const ids = Array.from(document.querySelectorAll('.match-chk:checked')).map(el => el.value);
  if (!ids.length) return showToast('请至少勾选一局对局');
  const res = await fetch(`/api/videos/${currentVideoId}/matches/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ match_ids: ids }),
  });
  const data = await res.json();
  if (!res.ok) return showToast(data.detail || '快速预览启动失败');
  pollJob(data.job_id, async () => { await loadVideoMatches(currentVideoId); });
}

function runSelectedFromDropdown() {
  const stage = Number(document.getElementById('rerunFromStageSelect').value) || 3;
  runSelectedMatches(stage, true);
}

async function runSelectedMatches(fromStage, force) {
  if (!currentVideoId) return;
  const ids = Array.from(document.querySelectorAll('.match-chk:checked')).map(el => el.value);
  if (!ids.length) return showToast('请至少勾选一局对局');
  if (ids.length >= 3) {
    const label = force ? `从 Stage ${fromStage} 强制重跑` : '开始运行';
    if (!window.confirm(`当前选中了 ${ids.length} 局对局，确认全部${label}吗？`)) return;
  }
  const editingStyles = {};
  document.querySelectorAll('.match-style-select').forEach(sel => {
    const mid = sel.getAttribute('data-match-id');
    if (mid && ids.includes(mid) && sel.value) editingStyles[mid] = sel.value;
  });

  const res = await fetch(`/api/videos/${currentVideoId}/matches/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ match_ids: ids, from_stage: fromStage, force, editing_styles: editingStyles }),
  });
  const data = await res.json();
  if (!res.ok) return showToast(data.detail || '启动失败');
  pollJob(data.job_id, async () => {
    await loadVideoMatches(currentVideoId);
    if (activeInspectMatchId) await inspectMatch(activeInspectMatchId);
    else if (ids.length) await inspectMatch(ids[0]);
  });
}

/* ==========================================================================
   Job Polling, Cancel & Breakpoint Resume
   ========================================================================== */

async function cancelCurrentJob() {
  if (!activeJobId) return;
  const btn = document.getElementById('cancelJobBtn');
  btn.disabled = true;
  btn.textContent = '正在停止...';
  const res = await fetch(`/api/jobs/${activeJobId}/cancel`, { method: 'POST' });
  if (res.ok) showToast('已发送停止指令，等待当前子步骤安全退出...');
}

async function resumeFailedJob() {
  if (!lastFailedRetryPayload) return showToast('没有可续跑的任务');
  const { video_id, match_ids } = lastFailedRetryPayload;
  currentVideoId = video_id;
  const res = await fetch(`/api/videos/${video_id}/matches/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ match_ids, from_stage: 1, force: false }),
  });
  const data = await res.json();
  if (!res.ok) return showToast(data.detail || '续跑启动失败');
  showToast('已从断点处续跑，自动跳过已完成阶段');
  pollJob(data.job_id, async () => {
    await loadVideoMatches(video_id);
    if (activeInspectMatchId) await inspectMatch(activeInspectMatchId);
    else if (match_ids.length) await inspectMatch(match_ids[0]);
  });
}

function toggleJobLogs(forceOpen) {
  const panel = document.getElementById('jobLogPanel');
  const btn = document.getElementById('toggleJobLogsBtn');
  if (!panel) return;
  const open = typeof forceOpen === 'boolean' ? forceOpen : !panel.classList.contains('open');
  panel.classList.toggle('open', open);
  if (btn) btn.textContent = open ? '收起日志' : '查看日志';
  if (open) {
    const stream = document.getElementById('jobLogStream');
    if (stream) stream.scrollTop = stream.scrollHeight;
  }
}

function copyJobLogs() {
  if (!lastJobLogsText) return showToast('暂无可复制的日志');
  copyText(lastJobLogsText);
  showToast('任务日志已复制到剪贴板');
}

function renderJobDiagnosis(diag) {
  const card = document.getElementById('jobDiagnosisCard');
  if (!card) return;
  if (!diag || !diag.title) {
    card.classList.remove('visible');
    card.innerHTML = '';
    return;
  }
  const jumpBtn = diag.action_tab
    ? `<button class="btn sm primary" onclick="switchTab('${escapeHtml(diag.action_tab)}', document.querySelector('[data-tab=${escapeHtml(diag.action_tab)}]'))">前往排查</button>`
    : '';
  const suggHtml = (diag.suggestions || []).map(s => `<li>${escapeHtml(s)}</li>`).join('');
  card.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
      <strong style="color:#FCA5A5;">故障诊断：${escapeHtml(diag.title)}</strong>
      <div style="display:flex; gap:6px;">
        ${jumpBtn}
        <button class="btn sm" onclick="toggleJobLogs(true)">展开完整日志</button>
      </div>
    </div>
    <div style="color:var(--text-secondary); margin-top:4px;">${escapeHtml(diag.reason || '')}</div>
    ${suggHtml ? `<ul>${suggHtml}</ul>` : ''}
  `;
  card.classList.add('visible');
}

function renderJobLogs(logs, jobId) {
  const stream = document.getElementById('jobLogStream');
  const meta = document.getElementById('jobLogMeta');
  if (!stream) return;
  const lines = Array.isArray(logs) ? logs : [];
  const nextText = lines.join('\n');
  if (nextText !== lastJobLogsText) {
    const wasAtBottom = (stream.scrollHeight - stream.scrollTop - stream.clientHeight) < 32;
    lastJobLogsText = nextText;
    stream.textContent = nextText || '暂无日志输出...';
    if (wasAtBottom) stream.scrollTop = stream.scrollHeight;
  }
  if (meta) {
    meta.textContent = `任务 ${jobId} · 共 ${lines.length} 条记录（持久化于 cache/_job_logs/${jobId}.log）`;
  }
}

function pollJob(jobId, onDone) {
  activeJobId = jobId;
  const bar = document.getElementById('jobBar');
  const cancelBtn = document.getElementById('cancelJobBtn');
  const resumeBtn = document.getElementById('resumeJobBtn');
  const pulse = document.getElementById('jobPulse');
  bar.classList.add('visible');
  pulse.style.display = 'inline-block';
  cancelBtn.style.display = 'inline-flex';
  cancelBtn.disabled = false;
  cancelBtn.textContent = '停止任务';
  resumeBtn.style.display = 'none';

  if (pollTimer) clearInterval(pollTimer);
  let lastPct = -1;
  pollTimer = setInterval(async () => {
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) return;
    const job = await res.json();
    document.getElementById('jobTitle').textContent = job.title;
    document.getElementById('jobMsg').textContent = job.message;
    const pct = Math.round((job.progress || 0) * 100);
    document.getElementById('jobPercent').textContent = pct + '%';
    document.getElementById('jobFill').style.width = pct + '%';
    renderJobLogs(job.logs, jobId);
    renderJobDiagnosis(job.diagnosis);

    if (pct !== lastPct && currentVideoId && job.status === 'running') {
      lastPct = pct;
      loadVideoMatches(currentVideoId);
    }
    if (job.status === 'done' || job.status === 'error' || job.status === 'cancelled') {
      clearInterval(pollTimer);
      activeJobId = null;
      pulse.style.display = 'none';
      cancelBtn.style.display = 'none';
      showToast(job.message);
      if (job.status === 'done') {
        lastFailedRetryPayload = null;
        if (onDone) onDone(job);
      } else {
        if (job.retry_payload) {
          lastFailedRetryPayload = job.retry_payload;
          resumeBtn.style.display = 'inline-flex';
        }
        if (currentVideoId) loadVideoMatches(currentVideoId);
      }
    }
  }, 900);
}

/* ==========================================================================
   Studio Inspector (Cinema Player, Visual EDL, Story Graph, Transcript)
   ========================================================================== */

async function inspectMatch(matchId) {
  activeInspectMatchId = matchId;
  activeClipIdx = 0;

  document.querySelectorAll('.match-card').forEach(c => {
    c.classList.toggle('active-inspect', c.getAttribute('data-match-card') === matchId);
  });

  const res = await fetch(`/api/videos/${currentVideoId}/matches/${matchId}/detail`);
  if (!res.ok) return;
  const d = await res.json();
  currentDetailData = d;

  document.getElementById('inspect-empty').style.display = 'none';
  const matchMeta = currentMatches.find(m => m.match_id === matchId);
  const rawRole = d.vision?.pov_role;
  const resolvedRole = (rawRole && rawRole !== '未知' && rawRole !== '未知职业')
    ? rawRole
    : (matchMeta?.detected_role && matchMeta.detected_role !== '未知' ? matchMeta.detected_role : '');
  const roleStr = resolvedRole ? ` · ${resolvedRole}` : '';
  const mapStr = d.vision?.map_name && d.vision.map_name !== '未知地图' ? ` · ${d.vision.map_name}` : '';
  document.getElementById('inspectorTitle').textContent = `${matchId}${roleStr}${mapStr}`;

  const styleId = d.edl?.full_recap?.editing_style;
  const styleBadge = document.getElementById('inspectorStyleBadge');
  if (styleId && STYLE_LABELS[styleId]) {
    styleBadge.textContent = STYLE_LABELS[styleId];
    styleBadge.style.display = 'inline-flex';
  } else {
    styleBadge.style.display = 'none';
  }

  renderClipsInspector(d);
  renderEdlTimelineInspector(d);
  renderStoryInspector(d);
  renderPerceptionInspector(d);

  // Show currently active inspect tab
  const activeBtn = document.querySelector(`[data-inspect="${activeInspectTab}"]`);
  switchInspectTab(activeInspectTab, activeBtn);
}

function refreshMatchDetail() {
  if (activeInspectMatchId) inspectMatch(activeInspectMatchId);
}

/* --- 1. Cinema Clips Player --- */
function renderClipsInspector(d) {
  const el = document.getElementById('inspect-clips');
  const clips = d.clips || [];
  if (!clips.length) {
    el.innerHTML = `
      <div class="empty-stage">
        <h3>尚未渲染成片</h3>
        <p>在左侧勾选 ${escapeHtml(d.match_id)} 后点击「运行选中」或「从 Stage 3 强制重跑」，成片将自动显示在此播放器中。</p>
      </div>`;
    return;
  }
  const active = clips[Math.min(activeClipIdx, clips.length - 1)];
  el.innerHTML = `
    <div class="cinema-stage">
      <div class="cinema-player-card">
        <div class="cinema-video-wrap">
          <video id="mainCinemaVideo" controls src="${active.video_url}?t=${Date.now()}"></video>
        </div>
        <div class="cinema-meta-bar">
          <div>
            <div style="font-weight: 600; font-size: 14px;">${escapeHtml(active.title)}</div>
            <div class="mono" style="font-size: 11.5px; color: var(--text-muted); margin-top: 2px;">${escapeHtml(active.output_path)}</div>
          </div>
          <div style="display: flex; align-items: center; gap: 8px;">
            <span class="chip accent">${active.clip_type === 'full_recap' ? '整局浓缩' : '高能短切片'}</span>
            <span class="chip mono">${fmtSec(active.duration_sec)}</span>
            <button class="btn sm" onclick="copyText('${escapeHtml(active.output_path).replace(/\\/g, '\\\\')}')">复制路径</button>
          </div>
        </div>
      </div>

      <div class="clip-strip">
        ${clips.map((c, idx) => `
          <div class="clip-pill-card ${idx === activeClipIdx ? 'active' : ''}" onclick="selectClip(${idx})">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
              <span class="chip ${c.clip_type === 'full_recap' ? 'accent' : 'info'}">${c.clip_type === 'full_recap' ? '整局浓缩' : `短切片 #${idx}`}</span>
              <span class="mono" style="font-size:11.5px; color:var(--text-secondary);">${fmtSec(c.duration_sec)}</span>
            </div>
            <div style="font-size:12.5px; font-weight:500; color:var(--text-primary); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(c.title)}</div>
          </div>
        `).join('')}
      </div>
    </div>
  `;
}

function selectClip(idx) {
  activeClipIdx = idx;
  if (currentDetailData) renderClipsInspector(currentDetailData);
}

function copyText(txt) {
  if (navigator.clipboard) {
    navigator.clipboard.writeText(txt).then(() => showToast('文件路径已复制到剪贴板'));
  } else {
    showToast(txt);
  }
}

/* --- 2. Visual EDL Timeline --- */
function renderEdlTimelineInspector(d) {
  const el = document.getElementById('inspect-edl');
  if (!d.edl || !d.edl.full_recap) {
    el.innerHTML = '<div class="empty-stage"><h3>尚未生成 Stage B 剪辑决策表</h3><p>运行 Stage 3 编导后，将在此展示可视化时间轴、闪回、慢放、推镜与定格特效分布。</p></div>';
    return;
  }

  const plan = d.edl.full_recap;
  const segs = plan.segments || [];
  const totalOut = segs.reduce((acc, s) => acc + Math.max(0.2, (s.end_sec - s.start_sec) / (s.speed || 1)), 0) || 1;

  const barHtml = segs.map((s, idx) => {
    const outDur = Math.max(0.2, (s.end_sec - s.start_sec) / (s.speed || 1));
    const pct = Math.max(1.2, (outDur / totalOut) * 100);
    const lbl = s.role === 'speedup' ? `${Math.round(s.speed)}x` : (s.role === 'flashback' ? '闪回' : (s.role === 'slowmo' ? '0.5x' : ''));
    const tip = `#${idx + 1} [${fmtSec(s.start_sec)}–${fmtSec(s.end_sec)}] ${ROLE_LABELS[s.role] || s.role} (${s.speed}x) ${s.reason || ''}`;
    return `<div class="nle-seg role-${escapeHtml(s.role)}" style="width:${pct.toFixed(2)}%;" title="${escapeHtml(tip)}">${pct >= 4 ? escapeHtml(lbl) : ''}</div>`;
  }).join('');

  const fxChips = [
    `<span class="chip accent">预计成片 ${fmtSec(plan.estimated_duration_sec || totalOut)}</span>`,
    `<span class="chip">共 ${segs.length} 段</span>`,
    (plan.zoom_windows?.length ? `<span class="chip info">推镜 ×${plan.zoom_windows.length}</span>` : ''),
    (plan.bw_windows?.length ? `<span class="chip">黑白/定格 ×${plan.bw_windows.length}</span>` : ''),
    (plan.sfx_cues?.length ? `<span class="chip ok">音效 ×${plan.sfx_cues.length}</span>` : ''),
    (plan.callouts?.length ? `<span class="chip">花字/批注 ×${plan.callouts.length}</span>` : ''),
  ].filter(Boolean).join('');

  el.innerHTML = `
    <div class="timeline-track-box">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px;">
        <div style="display:flex; gap:6px; flex-wrap:wrap;">${fxChips}</div>
        <button class="btn ghost sm" onclick="toggleEl('edlRawJsonBox')">查看原始 JSON</button>
      </div>
      <div class="edl-legend">
        <span class="legend-item"><span class="legend-swatch" style="background:rgba(245,158,11,0.82)"></span>1.0x 原声/包袱</span>
        <span class="legend-item"><span class="legend-swatch" style="background:rgba(71,85,105,0.65)"></span>高倍速快进</span>
        <span class="legend-item"><span class="legend-swatch" style="background:rgba(244,63,94,0.88)"></span>打脸闪回</span>
        <span class="legend-item"><span class="legend-swatch" style="background:rgba(6,182,212,0.85)"></span>0.5x 慢放</span>
      </div>
      <div class="nle-bar">${barHtml}</div>

      <div class="edl-seg-table">
        ${segs.map(s => `
          <div class="edl-seg-row">
            <span class="mono" style="color:var(--text-secondary);">${fmtSec(s.start_sec)} – ${fmtSec(s.end_sec)}</span>
            <span class="chip ${s.role === 'normal' || s.role === 'payoff' ? 'accent' : (s.role === 'slowmo' ? 'info' : '')}">${escapeHtml(ROLE_LABELS[s.role] || s.role)}</span>
            <span class="mono" style="color:var(--text-muted);">${s.speed}x${s.mute ? ' 静音' : ''}</span>
            <span style="color:var(--text-primary); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(s.focus_speaker ? `[${s.focus_speaker}] ` : '')}${escapeHtml(s.summary_text || s.reason || '—')}</span>
          </div>
        `).join('')}
      </div>
    </div>
    <div id="edlRawJsonBox" style="display:none; margin-top:12px;">
      <pre class="code-view">${escapeHtml(JSON.stringify(d.edl, null, 2))}</pre>
    </div>
  `;
}

/* --- 3. Story Graph Causal Cards --- */
function renderStoryInspector(d) {
  const el = document.getElementById('inspect-story');
  const st = d.story;
  if (!st && !d.story_md) {
    el.innerHTML = '<div class="empty-stage"><h3>尚未生成 Stage A 剧情图谱</h3><p>运行 Stage 3 分析后，将在此展示整局剧情脉络、信息差谎言与三段式因果高光卡片。</p></div>';
    return;
  }
  if (!st) {
    el.innerHTML = `<pre class="code-view">${escapeHtml(d.story_md)}</pre>`;
    return;
  }

  const twistsHtml = (st.key_deceptions_and_twists || []).length
    ? `<div class="panel" style="margin-bottom:14px;">
         <h4 style="margin:0 0 8px; font-size:13.5px;">信息差、谎言与反转</h4>
         <ul style="margin:0; padding-left:18px; color:var(--text-secondary); display:flex; flex-direction:column; gap:6px;">
           ${st.key_deceptions_and_twists.map(t => `<li>${escapeHtml(t)}</li>`).join('')}
         </ul>
       </div>`
    : '';

  const hlHtml = (st.highlights || []).map(h => `
    <div class="hl-card">
      <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
        <strong style="font-size:14px; color:var(--text-primary);">${escapeHtml(h.title)}</strong>
        <span class="chip accent mono">${h.score}/10</span>
      </div>
      <div style="display:flex; gap:6px; flex-wrap:wrap;">
        <span class="chip info">${escapeHtml(h.archetype)}</span>
        ${(h.involved_players || []).map(p => `<span class="chip">${escapeHtml(p)}</span>`).join('')}
      </div>
      <div class="causal-chain mono">
        ${h.setup_range?.length === 2 ? `<span class="chip">因 ${fmtSec(h.setup_range[0])}–${fmtSec(h.setup_range[1])}</span>` : ''}
        ${h.conflict_range?.length === 2 ? `<span class="chip accent">果 ${fmtSec(h.conflict_range[0])}–${fmtSec(h.conflict_range[1])}</span>` : ''}
        ${h.payoff_range?.length === 2 ? `<span class="chip ok">包袱 ${fmtSec(h.payoff_range[0])}–${fmtSec(h.payoff_range[1])}</span>` : ''}
      </div>
      <p style="margin:0; font-size:13px; color:var(--text-secondary); line-height:1.55;">${escapeHtml(h.summary)}</p>
    </div>
  `).join('');

  el.innerHTML = `
    <div class="story-hero">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <span class="chip accent mono">推荐指数 ${st.match_rating}/10</span>
          <span class="chip">${escapeHtml(st.pov_role)}（${escapeHtml(st.pov_faction)}）</span>
          <span class="chip">${escapeHtml(st.map_name)}</span>
        </div>
        ${d.story_md ? `<button class="btn ghost sm" onclick="toggleEl('storyRawMdBox')">查看 Markdown</button>` : ''}
      </div>
      <div class="story-hook">${escapeHtml(st.one_line_hook || '本局核心看点')}</div>
      <p class="story-summary">${escapeHtml(st.narrative_summary || '')}</p>
    </div>
    ${twistsHtml}
    <div class="highlight-cards">${hlHtml}</div>
    <div id="storyRawMdBox" style="display:none; margin-top:14px;">
      <pre class="code-view">${escapeHtml(d.story_md || '')}</pre>
    </div>
  `;
}

/* --- 4. Meetings & Searchable Transcript Stream --- */
function renderPerceptionInspector(d) {
  const el = document.getElementById('inspect-perception');
  if (!d.vision && !d.audio) {
    el.innerHTML = '<div class="empty-stage"><h3>尚未运行视觉与语音解析</h3><p>运行 Stage 1 与 Stage 2 后，将在此展示会议顺序麦队列与可检索字幕流。</p></div>';
    return;
  }

  const meetings = d.vision?.meetings || [];
  const utts = d.audio?.utterances || [];
  const speakers = Array.from(new Set(utts.map(u => u.speaker_name).filter(Boolean)));

  const meetingsHtml = meetings.length
    ? `<div class="meeting-cards-strip">
        ${meetings.map(m => `
          <div class="meeting-card">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              <strong style="font-size:13px;">第 ${m.meeting_index} 轮会议 · 报告人：${escapeHtml(m.reporter || '未知')}</strong>
              <span class="mono" style="font-size:11.5px; color:var(--text-muted);">${fmtSec(m.start_sec)} – ${fmtSec(m.end_sec)}</span>
            </div>
            <div class="order-flow">
              ${(m.speaking_order || []).map((n, i) => `<span class="chip ${i === 0 ? 'accent' : ''}">${i + 1}. ${escapeHtml(n)}</span>`).join('')}
            </div>
          </div>
        `).join('')}
      </div>`
    : '';

  el.innerHTML = `
    ${meetingsHtml}
    <div class="transcript-filter-bar">
      <input id="uttSearchInput" type="text" placeholder="搜索字幕关键词（如：配电室、过了、失忆者...）" oninput="filterTranscriptRows()" />
      <select id="uttSpeakerFilter" onchange="filterTranscriptRows()">
        <option value="">全部发言人 (${utts.length} 条)</option>
        ${speakers.map(s => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`).join('')}
      </select>
    </div>
    <div id="transcriptStream" class="transcript-stream"></div>
  `;
  filterTranscriptRows();
}

function filterTranscriptRows() {
  const box = document.getElementById('transcriptStream');
  if (!box || !currentDetailData) return;
  const utts = currentDetailData.audio?.utterances || [];
  const q = (document.getElementById('uttSearchInput')?.value || '').trim().toLowerCase();
  const spk = document.getElementById('uttSpeakerFilter')?.value || '';

  const filtered = utts.filter(u => {
    if (spk && u.speaker_name !== spk) return false;
    if (q && !(u.text || '').toLowerCase().includes(q) && !(u.speaker_name || '').toLowerCase().includes(q)) return false;
    return true;
  });

  if (!filtered.length) {
    box.innerHTML = '<div style="padding:20px; text-align:center; color:var(--text-muted);">没有匹配的字幕条目</div>';
    return;
  }

  box.innerHTML = filtered.slice(0, 400).map(u => `
    <div class="utt-row">
      <span class="mono" style="color:var(--text-muted); font-size:11.5px;">${fmtSec(u.start_sec)}</span>
      <span class="utt-spk" style="color:${u.phase === 'meeting' ? 'var(--accent)' : 'var(--text-secondary)'};" title="${escapeHtml(u.speaker_name)}">${escapeHtml(u.speaker_name || '未知')}</span>
      <span style="color:var(--text-primary);">${escapeHtml(u.text)}${u.emotions?.length ? ` <span class="chip" style="margin-left:4px;">${escapeHtml(u.emotions.join(','))}</span>` : ''}</span>
    </div>
  `).join('');
}

function toggleEl(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = el.style.display === 'none' ? 'block' : 'none';
}

/* ==========================================================================
   TAB 2: CREW PROFILE (Visual Roster + YAML Source)
   ========================================================================== */

function switchCrewMode(mode) {
  document.getElementById('crewVisualView').style.display = mode === 'visual' ? 'block' : 'none';
  document.getElementById('crewYamlView').style.display = mode === 'yaml' ? 'block' : 'none';
  document.getElementById('crewModeVisualBtn').classList.toggle('active', mode === 'visual');
  document.getElementById('crewModeYamlBtn').classList.toggle('active', mode === 'yaml');
}

async function loadCrewYaml() {
  const res = await fetch('/api/crew');
  const d = await res.json();
  document.getElementById('crewYamlEditor').value = d.content || '';
  crewParsedCache = d.parsed || null;
  renderCrewVisual(crewParsedCache);
}

function renderCrewVisual(profile) {
  const el = document.getElementById('crewVisualView');
  if (!profile) {
    el.innerHTML = '<div style="color:var(--text-muted);">请切换到「YAML 源码」查看或修复格式。</div>';
    return;
  }
  const players = profile.players || [];
  const rules = profile.house_rules || [];
  const slang = Object.entries(profile.slang_glossary || {});

  el.innerHTML = `
    <div style="margin-bottom: 18px;">
      <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:8px;">
        <strong style="font-size:13.5px;">车队成员花名册（${players.length} 人 · ${escapeHtml(profile.mod_base || 'TheOtherUs-Edited')}）</strong>
        <span class="chip">${profile.speaking_mode === 'sequential_mic' ? '顺序麦模式' : escapeHtml(profile.speaking_mode)}</span>
      </div>
      <div class="crew-players-grid">
        ${players.map(p => `
          <div class="player-card">
            <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
              <div style="display:flex; align-items:center; gap:8px;">
                <span class="player-color-bar" style="background:${assHexToCss(p.subtitle_hex)};"></span>
                <strong style="font-size:13.5px;">${escapeHtml(p.game_id)}</strong>
              </div>
              <span class="chip">${escapeHtml(p.color || '常驻')}</span>
            </div>
            <div style="font-size:11.5px; color:var(--text-muted); line-height:1.45;">
              外号/纠错词：${escapeHtml((p.aliases || []).slice(0, 8).join('、') || '无')}
            </div>
          </div>
        `).join('')}
      </div>
    </div>

    <div class="grid-2">
      <div class="asset-group-card">
        <h4 style="margin:0 0 10px; font-size:13.5px;">车队村规（踩线高光）</h4>
        ${rules.map(r => `
          <div class="asset-row">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <strong>${escapeHtml(r.name)}</strong>
              <span class="chip accent">权重 ${escapeHtml(r.highlight_boost)}</span>
            </div>
            <div style="font-size:12px; color:var(--text-secondary); margin-top:3px;">${escapeHtml(r.description)}</div>
          </div>
        `).join('') || '<div style="color:var(--text-muted);">暂无村规</div>'}
      </div>

      <div class="asset-group-card">
        <h4 style="margin:0 0 10px; font-size:13.5px;">高频黑话词典（${slang.length} 条）</h4>
        <div style="display:flex; flex-direction:column; gap:6px; max-height:280px; overflow-y:auto;">
          ${slang.map(([k, v]) => `
            <div style="font-size:12.5px; display:flex; gap:8px;">
              <span class="chip accent" style="flex-shrink:0;">${escapeHtml(k)}</span>
              <span style="color:var(--text-secondary);">${escapeHtml(v)}</span>
            </div>
          `).join('')}
        </div>
      </div>
    </div>
  `;
}

async function saveCrewYaml() {
  const content = document.getElementById('crewYamlEditor').value;
  const res = await fetch('/api/crew', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  });
  const d = await res.json();
  if (res.ok) {
    showToast('车队配置已保存');
    await loadCrewYaml();
  } else {
    showToast(d.detail || '保存失败');
  }
}

/* ==========================================================================
   TAB 3: SKILLS KNOWLEDGE BASE
   ========================================================================== */

async function loadSkills() {
  const res = await fetch('/api/skills');
  skillsCache = await res.json();
  const listEl = document.getElementById('skillsList');
  listEl.innerHTML = '';
  if (!activeSkillName && skillsCache.length) activeSkillName = skillsCache[0].name;

  skillsCache.forEach(s => {
    const btn = document.createElement('button');
    btn.className = 'skill-item-btn' + (s.name === activeSkillName ? ' active' : '');
    btn.textContent = s.name;
    btn.onclick = () => selectSkill(s.name);
    listEl.appendChild(btn);
  });
  renderSelectedSkill();
}

function selectSkill(name) {
  activeSkillName = name;
  document.querySelectorAll('.skill-item-btn').forEach(b => {
    b.classList.toggle('active', b.textContent === name);
  });
  renderSelectedSkill();
}

function renderSelectedSkill() {
  const item = skillsCache.find(s => s.name === activeSkillName);
  document.getElementById('skillEditor').value = item ? item.content : '';
}

async function saveCurrentSkill() {
  if (!activeSkillName) return;
  const content = document.getElementById('skillEditor').value;
  const res = await fetch(`/api/skills/${activeSkillName}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  });
  if (res.ok) {
    const item = skillsCache.find(s => s.name === activeSkillName);
    if (item) item.content = content;
    showToast(`Skill [${activeSkillName}] 已保存`);
  } else {
    showToast('保存失败');
  }
}

/* ==========================================================================
   TAB 4: ASSETS LIBRARY WITH INLINE AUDIO AUDITION
   ========================================================================== */

function clearAuditionState() {
  if (playingAssetBtn) {
    playingAssetBtn.classList.remove('playing');
    playingAssetBtn = null;
  }
  const stopBtn = document.getElementById('stopAudioBtn');
  if (stopBtn) stopBtn.style.display = 'none';
}

function stopAudition() {
  auditionAudio.pause();
  auditionAudio.currentTime = 0;
  clearAuditionState();
}

function toggleAudition(btn, url) {
  if (playingAssetBtn === btn && !auditionAudio.paused) {
    stopAudition();
    return;
  }
  stopAudition();
  playingAssetBtn = btn;
  btn.classList.add('playing');
  document.getElementById('stopAudioBtn').style.display = 'inline-flex';
  auditionAudio.src = url;
  auditionAudio.play().catch(() => {
    showToast('音频播放失败，请检查文件格式');
    clearAuditionState();
  });
}

let pendingAssetUpload = { kind: '', subdir: '' };

function triggerAssetUpload(kind, subdir) {
  pendingAssetUpload = { kind, subdir };
  const input = document.getElementById('assetUploadInput');
  if (!input) return;
  input.value = '';
  input.click();
}

async function handleAssetUploadChange(ev) {
  const files = Array.from(ev.target.files || []);
  if (!files.length || !pendingAssetUpload.kind || !pendingAssetUpload.subdir) return;
  const fd = new FormData();
  fd.append('kind', pendingAssetUpload.kind);
  fd.append('subdir', pendingAssetUpload.subdir);
  for (const f of files) {
    fd.append('files', f);
  }
  try {
    const res = await fetch('/api/assets/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || '上传音频失败');
      return;
    }
    const savedN = (data.saved || []).length;
    const skipN = (data.skipped || []).length;
    showToast(`已成功添加 ${savedN} 个音频到 ${pendingAssetUpload.kind}/${pendingAssetUpload.subdir}` + (skipN ? `（跳过 ${skipN} 个不支持格式）` : ''));
    await loadAssets();
  } catch (err) {
    showToast('上传音频失败：' + (err.message || err));
  }
}

async function deleteAssetFile(ev, kind, subdir, fname) {
  ev.stopPropagation();
  if (!confirm(`确定要从 ${kind}/${subdir} 删除音频「${fname}」吗？`)) return;
  stopAudition();
  try {
    const url = `/api/assets/file/${encodeURIComponent(kind)}/${encodeURIComponent(subdir)}/${encodeURIComponent(fname)}`;
    const res = await fetch(url, { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || '删除失败');
      return;
    }
    showToast(`已删除：${fname}`);
    await loadAssets();
  } catch (err) {
    showToast('删除失败：' + (err.message || err));
  }
}

async function promptDownloadAudioPack() {
  const ok = confirm(
    '是否下载官方免版权 BGM 与音效素材包（约 138 MB，含 25 首分场景情绪 BGM + 31 个反转/饭堂音效）？\n\n点击「确定」开始后台下载并自动解压到 assets/ 目录；点击「取消」则不下载，你也可以随时自行上传自己的音频。'
  );
  if (!ok) return;
  const btn = document.getElementById('downloadPackBtn');
  if (btn) {
    btn.disabled = true;
    btn.textContent = '正在下载官方素材包...';
  }
  try {
    const res = await fetch('/api/assets/download-pack', { method: 'POST' });
    const data = await res.json();
    if (!res.ok || !data.job_id) {
      showToast(data.detail || '启动下载任务失败');
      return;
    }
    showToast('已开始后台下载官方音频素材包...');
    const poll = setInterval(async () => {
      try {
        const jr = await fetch(`/api/jobs/${encodeURIComponent(data.job_id)}`);
        const job = await jr.json();
        if (btn && job.message) btn.textContent = job.message.slice(0, 26);
        if (job.status === 'done') {
          clearInterval(poll);
          if (btn) {
            btn.disabled = false;
            btn.textContent = '下载官方免费素材包 (~138MB)';
          }
          showToast(job.message || '官方音频素材包下载完成！');
          await loadAssets();
        } else if (job.status === 'error') {
          clearInterval(poll);
          if (btn) {
            btn.disabled = false;
            btn.textContent = '下载官方免费素材包 (~138MB)';
          }
          showToast(job.message || '下载失败，请检查网络或手动上传音频');
        }
      } catch (_e) {
        clearInterval(poll);
        if (btn) {
          btn.disabled = false;
          btn.textContent = '下载官方免费素材包 (~42MB)';
        }
      }
    }, 1200);
  } catch (err) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = '下载官方免费素材包 (~42MB)';
    }
    showToast('下载失败：' + (err.message || err));
  }
}

async function loadAssets() {
  const res = await fetch('/api/assets');
  const d = await res.json();
  document.getElementById('assetsDirHint').textContent =
    `素材目录：${d.assets_dir}（支持点击「+ 添加音频」自主上传 .mp3/.wav/.ogg/.flac/.m4a/.aac，点击音频芯片即可在线试听）`;

  const emptyBanner = document.getElementById('assetsEmptyBanner');
  if (emptyBanner) {
    emptyBanner.style.display = (d.bgm_count === 0 && d.sfx_count === 0) ? 'flex' : 'none';
  }

  const bgmDesc = {
    fastforward: '快进欢脱风（消音快进段）',
    suspense: '悬疑推理风（会议盘逻辑）',
    comedy: '沙雕下饭风（互坑/违宪/复盘）',
    climax: '高潮反转风（出刀/走火/结局）',
  };
  const sfxDesc = {
    whoosh: '快进转场刷屏声',
    boom: '红叉暴毙 / 炸锅冲击',
    ding: '立 Flag / 线索提示',
    slap: '当场打脸 / 反转拍案',
    clown: '走火 / 自爆 / 小丑时刻',
  };

  const renderGroup = (title, kind, mapObj, descMap) => `
    <div class="asset-group-card">
      <h4 style="margin:0 0 10px; font-size:14px;">${title}</h4>
      ${Object.entries(mapObj).map(([sub, files]) => `
        <div class="asset-row">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <strong class="mono">${escapeHtml(sub)}</strong>
            <div style="display:flex; align-items:center; gap:6px;">
              <span class="chip ${files.length ? 'ok' : ''}">${files.length ? `${files.length} 个已就绪` : '空目录'}</span>
              <button class="btn sm" style="padding:2px 8px; font-size:12px;" onclick="triggerAssetUpload('${escapeHtml(kind)}', '${escapeHtml(sub)}')">+ 添加音频</button>
            </div>
          </div>
          <div style="font-size:12px; color:var(--text-secondary); margin-top:2px;">${escapeHtml(descMap[sub] || '')}</div>
          ${files.length ? `
            <div class="asset-file-pills">
              ${files.map(f => {
                const fname = f.split(/[\\/]/).pop();
                const url = `/api/assets/file/${encodeURIComponent(kind)}/${encodeURIComponent(sub)}/${encodeURIComponent(fname)}`;
                const safeKind = escapeHtml(kind);
                const safeSub = escapeHtml(sub);
                const safeFnameAttr = escapeHtml(fname).replace(/'/g, '&#39;');
                return `<span style="display:inline-flex; align-items:center; gap:2px;">
                  <button class="audio-chip" onclick="toggleAudition(this, '${url}')">
                    <svg viewBox="0 0 24 24" width="12" height="12" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
                    <span>${escapeHtml(fname)}</span>
                  </button>
                  <button class="audio-chip" title="删除此音频" style="padding:4px 6px; color:#f87171;" onclick="deleteAssetFile(event, '${safeKind}', '${safeSub}', '${safeFnameAttr}')">×</button>
                </span>`;
              }).join('')}
            </div>` : ''}
        </div>
      `).join('')}
    </div>`;

  document.getElementById('assetsGrid').innerHTML =
    renderGroup('分场景情绪 BGM（assets/bgm/）', 'bgm', d.bgm, bgmDesc) +
    renderGroup('情绪触发音效 SFX（assets/sfx/）', 'sfx', d.sfx, sfxDesc);
}

/* ==========================================================================
   TAB 5: SETTINGS & API READINESS
   ========================================================================== */

async function loadSettings() {
  const res = await fetch('/api/settings');
  settingsObj = await res.json();
  document.getElementById('set_default_base_url').value = settingsObj.llm.default_base_url || '';
  document.getElementById('set_default_api_key').value = settingsObj.llm.default_api_key || '';
  document.getElementById('set_vlm_model').value = settingsObj.llm.vlm.model || '';
  document.getElementById('set_vlm_base_url').value = settingsObj.llm.vlm.base_url || '';
  document.getElementById('set_vlm_api_key').value = settingsObj.llm.vlm.api_key || '';
  document.getElementById('set_analyst_model').value = settingsObj.llm.analyst.model || '';
  document.getElementById('set_analyst_base_url').value = settingsObj.llm.analyst.base_url || '';
  document.getElementById('set_analyst_api_key').value = settingsObj.llm.analyst.api_key || '';
  document.getElementById('set_director_model').value = settingsObj.llm.director.model || '';
  document.getElementById('set_director_base_url').value = settingsObj.llm.director.base_url || '';
  document.getElementById('set_director_api_key').value = settingsObj.llm.director.api_key || '';

  document.getElementById('set_asr_backend').value = settingsObj.audio.asr_backend || 'funasr';
  document.getElementById('set_asr_device').value = settingsObj.audio.device || 'auto';
  document.getElementById('set_max_shorts').value = settingsObj.render.max_short_clips_per_match || 3;
  document.getElementById('set_speedup').value = settingsObj.render.speedup_factor || 2.0;
  document.getElementById('set_editing_style').value = settingsObj.render.editing_style || 'auto';
  document.getElementById('set_subtitle_mode').value = settingsObj.render.subtitle_mode || 'smart_dual';
  document.getElementById('set_enable_zoom').checked = settingsObj.render.enable_zoom_effect !== false;
  document.getElementById('set_enable_freeze').checked = settingsObj.render.enable_freeze_frame !== false;
  document.getElementById('set_enable_chapters').checked = settingsObj.render.enable_chapter_banners !== false;
  document.getElementById('set_enable_bgm').checked = settingsObj.render.enable_bgm !== false;
  document.getElementById('set_ffmpeg_bin').value = settingsObj.paths.ffmpeg_bin || '';
  document.getElementById('set_job_auto_retry').checked = settingsObj.web?.job_auto_retry !== false;
  document.getElementById('set_job_retry_interval').value = settingsObj.web?.job_retry_interval_sec ?? 180;
  document.getElementById('set_job_max_retries').value = settingsObj.web?.job_max_retries ?? 3;
  document.getElementById('set_github_repo').value = settingsObj.web?.github_repo || '';
  document.getElementById('set_github_mirror').value = settingsObj.web?.github_mirror || '';
  updateApiReadinessUI(settingsObj);
}

async function testRoleModel(role) {
  const base_url = document.getElementById(`set_${role}_base_url`).value.trim()
    || document.getElementById('set_default_base_url').value.trim();
  const api_key = document.getElementById(`set_${role}_api_key`).value.trim()
    || document.getElementById('set_default_api_key').value.trim();
  const model = document.getElementById(`set_${role}_model`).value.trim();
  showToast(`正在测试 [${role}] 模型 ${model}...`);
  const res = await fetch('/api/llm/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base_url, api_key, model }),
  });
  const d = await res.json();
  showToast(res.ok ? `[${role}] 连通成功：${d.reply}` : (d.detail || '测试失败'));
}

async function saveSettingsForm() {
  if (!settingsObj) await loadSettings();
  settingsObj.llm.default_base_url = document.getElementById('set_default_base_url').value.trim();
  settingsObj.llm.default_api_key = document.getElementById('set_default_api_key').value.trim();
  settingsObj.llm.vlm.model = document.getElementById('set_vlm_model').value.trim();
  settingsObj.llm.vlm.base_url = document.getElementById('set_vlm_base_url').value.trim();
  settingsObj.llm.vlm.api_key = document.getElementById('set_vlm_api_key').value.trim();
  settingsObj.llm.analyst.model = document.getElementById('set_analyst_model').value.trim();
  settingsObj.llm.analyst.base_url = document.getElementById('set_analyst_base_url').value.trim();
  settingsObj.llm.analyst.api_key = document.getElementById('set_analyst_api_key').value.trim();
  settingsObj.llm.director.model = document.getElementById('set_director_model').value.trim();
  settingsObj.llm.director.base_url = document.getElementById('set_director_base_url').value.trim();
  settingsObj.llm.director.api_key = document.getElementById('set_director_api_key').value.trim();

  settingsObj.audio.asr_backend = document.getElementById('set_asr_backend').value;
  settingsObj.audio.device = document.getElementById('set_asr_device').value.trim();
  settingsObj.render.max_short_clips_per_match = Number(document.getElementById('set_max_shorts').value) || 3;
  settingsObj.render.speedup_factor = Number(document.getElementById('set_speedup').value) || 2.0;
  settingsObj.render.editing_style = document.getElementById('set_editing_style').value || 'auto';
  settingsObj.render.subtitle_mode = document.getElementById('set_subtitle_mode').value || 'smart_dual';
  settingsObj.render.enable_zoom_effect = document.getElementById('set_enable_zoom').checked;
  settingsObj.render.enable_freeze_frame = document.getElementById('set_enable_freeze').checked;
  settingsObj.render.enable_chapter_banners = document.getElementById('set_enable_chapters').checked;
  settingsObj.render.enable_bgm = document.getElementById('set_enable_bgm').checked;
  settingsObj.paths.ffmpeg_bin = document.getElementById('set_ffmpeg_bin').value.trim();
  if (!settingsObj.web) settingsObj.web = {};
  settingsObj.web.job_auto_retry = document.getElementById('set_job_auto_retry').checked;
  settingsObj.web.job_retry_interval_sec = Math.max(5, Number(document.getElementById('set_job_retry_interval').value) || 180);
  settingsObj.web.job_max_retries = Math.max(0, Number(document.getElementById('set_job_max_retries').value) || 0);
  settingsObj.web.github_repo = document.getElementById('set_github_repo').value.trim();
  settingsObj.web.github_mirror = document.getElementById('set_github_mirror').value.trim();

  const res = await fetch('/api/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settingsObj),
  });
  const d = await res.json();
  showToast(res.ok ? '全部设置已保存' : (d.detail || '保存失败'));
  if (res.ok) updateApiReadinessUI(settingsObj);
}

function updateApiReadinessUI(s) {
  const banner = document.getElementById('onboardingBanner');
  const dot = document.getElementById('apiStatusDot');
  const label = document.getElementById('apiStatusLabel');
  if (!s || !s.llm) return;
  const hasKey = Boolean(
    (s.llm.default_api_key && s.llm.default_api_key.trim()) ||
    (s.llm.analyst && s.llm.analyst.api_key && s.llm.analyst.api_key.trim()) ||
    (s.llm.director && s.llm.director.api_key && s.llm.director.api_key.trim())
  );
  banner.classList.toggle('visible', !hasKey);
  dot.classList.toggle('warn', !hasKey);
  label.textContent = hasKey
    ? `模型已就绪 · ${STYLE_LABELS[s.render?.editing_style] || '自适应'}`
    : '未配置 API Key';
}

/* ==========================================================================
   Bootstrap
   ========================================================================== */

async function reconnectRunningJob() {
  try {
    const res = await fetch('/api/jobs');
    if (!res.ok) return;
    const jobs = await res.json();
    const running = jobs.find(j => j.status === 'running' || j.status === 'cancelling');
    if (running) {
      pollJob(running.job_id, async () => {
        if (currentVideoId) await loadVideoMatches(currentVideoId);
        if (activeInspectMatchId) await inspectMatch(activeInspectMatchId);
      });
    }
  } catch (_) {}
}

let latestUpdateInfo = null;

async function checkUpdatesSilently() {
  try {
    const res = await fetch('/api/update/check');
    if (!res.ok) return;
    latestUpdateInfo = await res.json();
    const dot = document.getElementById('updateStatusDot');
    const lbl = document.getElementById('updateStatusLabel');
    if (!dot || !lbl) return;
    if (latestUpdateInfo.has_update) {
      dot.style.background = 'var(--accent)';
      dot.classList.add('warn');
      lbl.textContent = `新版本 v${latestUpdateInfo.latest_version}`;
    } else {
      dot.style.background = 'var(--sem-ok)';
      dot.classList.remove('warn');
      lbl.textContent = `v${latestUpdateInfo.current_version} · 检查更新`;
    }
  } catch (_) {}
}

async function openUpdateModal() {
  const modal = document.getElementById('updateModal');
  const body = document.getElementById('updateModalBody');
  const actions = document.getElementById('updateModalActions');
  modal.classList.add('open');
  body.innerHTML = '正在检查 GitHub 最新版本...';
  actions.innerHTML = '';

  await checkUpdatesSilently();
  const info = latestUpdateInfo;
  if (!info) {
    body.innerHTML = '检查更新失败，请检查网络连接。';
    return;
  }
  if (!info.configured) {
    body.innerHTML = `
      <div>当前版本：<strong class="mono">v${escapeHtml(info.current_version)}</strong>（安装方式：${escapeHtml(info.install_mode)}）</div>
      <div style="margin-top:8px;">尚未绑定 GitHub 更新仓库地址。建好 GitHub 仓库后，可在 <code>src/core/version.py</code> 或「模型与渲染设置」的「GitHub 更新仓库」中填入 <code>owner/repo</code>，即可开启自动更新提醒与一键更新。</div>
    `;
    actions.innerHTML = `<button class="btn primary sm" onclick="closeUpdateModal(); switchTab('settings', document.querySelector('[data-tab=settings]'))">去填写仓库地址</button>`;
    return;
  }
  if (info.error) {
    body.innerHTML = `
      <div>当前版本：<strong class="mono">v${escapeHtml(info.current_version)}</strong></div>
      <div style="margin-top:8px; color:#FCA5A5;">${escapeHtml(info.error)}</div>
      <div style="margin-top:6px;">提示：若国内直连 GitHub 较慢，可在设置页填写「GitHub 下载加速镜像」。</div>
    `;
    actions.innerHTML = `<button class="btn sm" onclick="openUpdateModal()">重试检查</button>`;
    return;
  }

  const notesHtml = info.release_notes
    ? `<pre class="code-view" style="max-height:180px; margin-top:10px;">${escapeHtml(info.release_notes)}</pre>`
    : '';

  if (info.has_update) {
    body.innerHTML = `
      <div>发现新版本：<strong class="mono" style="color:var(--accent);">v${escapeHtml(info.latest_version)}</strong>（当前 v${escapeHtml(info.current_version)} · ${escapeHtml(info.install_mode)} 模式）</div>
      <div style="margin-top:6px;">一键更新会自动保留你的 API Key、车队花名册、缓存与已渲染成片。</div>
      ${notesHtml}
    `;
    actions.innerHTML = `
      ${info.release_url ? `<a class="btn sm" href="${escapeHtml(info.release_url)}" target="_blank" rel="noopener">前往 GitHub 查看</a>` : ''}
      <button class="btn primary sm" onclick="triggerOneClickUpdate()">一键安全更新</button>
    `;
  } else {
    body.innerHTML = `
      <div>当前已是最新版本 <strong class="mono" style="color:var(--sem-ok);">v${escapeHtml(info.current_version)}</strong>（仓库：${escapeHtml(info.repo)}）。</div>
      ${notesHtml}
    `;
    actions.innerHTML = `
      ${info.release_url ? `<a class="btn sm" href="${escapeHtml(info.release_url)}" target="_blank" rel="noopener">GitHub Releases</a>` : ''}
      <button class="btn sm" onclick="openUpdateModal()">重新检查</button>
    `;
  }
}

function closeUpdateModal() {
  document.getElementById('updateModal')?.classList.remove('open');
}

async function triggerOneClickUpdate() {
  closeUpdateModal();
  const res = await fetch('/api/update/apply', { method: 'POST' });
  const data = await res.json();
  if (!res.ok) return showToast(data.detail || '更新启动失败');
  pollJob(data.job_id, () => {
    showToast('更新完成！请重启「启动剪辑师.bat」生效');
  });
}

(async function init() {
  try {
    await loadSettings();
  } catch (e) {
    console.warn('loadSettings failed', e);
  }
  await loadCachedVideos();
  await reconnectRunningJob();
  checkUpdatesSilently();
})();
