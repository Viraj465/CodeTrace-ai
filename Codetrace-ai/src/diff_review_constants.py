"""Static HTML/CSS/JS template constants for the Patch Review Studio."""

from __future__ import annotations

DIFF_REVIEW_PLACEHOLDERS: dict[str, str] = {
    "data": "__REVIEW_DATA_JSON__",
    "token": "__CSRF_TOKEN__",
    "project": "__PROJECT_NAME__",
}

DIFF_REVIEW_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>__PROJECT_NAME__ · Patch Review Studio</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  color-scheme:light dark;
  --bg:#f6f8fa;--surface:#ffffff;--subtle:#f3f4f6;--surface-hover:#eef1f4;
  --border:#d0d7de;--border-muted:#e5e7eb;
  --ink:#1f2328;--dim:#59636e;--muted:#818b98;
  --accent:#0969da;--apply:#1f883d;--apply-hover:#1a7f37;--apply-ink:#ffffff;
  --add-bg:#dafbe1;--add-gutter:#aceebb;--add-hl:#abf2bc;--add-fg:#1a7f37;
  --del-bg:#ffebe9;--del-gutter:#ffcecb;--del-hl:rgba(255,129,130,.42);--del-fg:#cf222e;
  --warn-bg:#fff8c5;--warn-border:#d4a72c;--warn-fg:#9a6700;
  --hunk-bg:#ddf4ff;--hunk-fg:#0969da;--skip-bg:#f6f8fa;
  --sb-thumb:#b6bec8;--sb-track:#f0f2f4;
  --font:-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif;
  --mono:ui-monospace,'SFMono-Regular','Cascadia Code','JetBrains Mono',Consolas,monospace;
  @media (prefers-color-scheme: dark){
    --bg:#0d1117;--surface:#151b23;--subtle:#161b22;--surface-hover:#1c2128;
    --border:#30363d;--border-muted:#21262d;
    --ink:#e6edf3;--dim:#8b949e;--muted:#6e7681;
    --accent:#58a6ff;--apply:#238636;--apply-hover:#2ea043;--apply-ink:#ffffff;
    --add-bg:rgba(46,160,67,.14);--add-gutter:rgba(46,160,67,.24);--add-hl:rgba(46,160,67,.40);--add-fg:#3fb950;
    --del-bg:rgba(248,81,73,.14);--del-gutter:rgba(248,81,73,.24);--del-hl:rgba(248,81,73,.40);--del-fg:#f85149;
    --warn-bg:rgba(187,128,9,.14);--warn-border:rgba(210,153,34,.45);--warn-fg:#d29922;
    --hunk-bg:rgba(56,139,253,.11);--hunk-fg:#79c0ff;--skip-bg:#161b22;
    --sb-thumb:#30363d;--sb-track:#0d1117;
  }
  @supports (color: light-dark(white, black)){
    --bg:light-dark(#f6f8fa,#0d1117);--surface:light-dark(#ffffff,#151b23);
    --subtle:light-dark(#f3f4f6,#161b22);--surface-hover:light-dark(#eef1f4,#1c2128);
    --border:light-dark(#d0d7de,#30363d);--border-muted:light-dark(#e5e7eb,#21262d);
    --ink:light-dark(#1f2328,#e6edf3);--dim:light-dark(#59636e,#8b949e);--muted:light-dark(#818b98,#6e7681);
    --accent:light-dark(#0969da,#58a6ff);--apply:light-dark(#1f883d,#238636);--apply-hover:light-dark(#1a7f37,#2ea043);
    --add-bg:light-dark(#dafbe1,rgba(46,160,67,.14));--add-gutter:light-dark(#aceebb,rgba(46,160,67,.24));
    --add-hl:light-dark(#abf2bc,rgba(46,160,67,.40));--add-fg:light-dark(#1a7f37,#3fb950);
    --del-bg:light-dark(#ffebe9,rgba(248,81,73,.14));--del-gutter:light-dark(#ffcecb,rgba(248,81,73,.24));
    --del-hl:light-dark(rgba(255,129,130,.42),rgba(248,81,73,.40));--del-fg:light-dark(#cf222e,#f85149);
    --warn-bg:light-dark(#fff8c5,rgba(187,128,9,.14));--warn-border:light-dark(#d4a72c,rgba(210,153,34,.45));
    --warn-fg:light-dark(#9a6700,#d29922);
    --hunk-bg:light-dark(#ddf4ff,rgba(56,139,253,.11));--hunk-fg:light-dark(#0969da,#79c0ff);
    --skip-bg:light-dark(#f6f8fa,#161b22);
    --sb-thumb:light-dark(#b6bec8,#30363d);--sb-track:light-dark(#f0f2f4,#0d1117);
  }
  scrollbar-color:var(--sb-thumb) var(--sb-track);
  accent-color:var(--apply);
}
:root:has(> head > meta[name="color-scheme"][content="dark"]){color-scheme:dark}
:root:has(> head > meta[name="color-scheme"][content="light"]){color-scheme:light}
@supports not (scrollbar-color: auto){
  ::-webkit-scrollbar{width:10px;height:10px}
  ::-webkit-scrollbar-thumb{background:var(--sb-thumb);border-radius:6px}
  ::-webkit-scrollbar-track{background:var(--sb-track)}
}
body{min-height:100vh;background:var(--bg);color:var(--ink);font-family:var(--font);font-size:14px;line-height:1.45;-webkit-font-smoothing:antialiased}
svg.ico{width:14px;height:14px;display:inline-block;vertical-align:-2px;flex-shrink:0}
#topbar{
  position:sticky;top:0;z-index:100;height:52px;display:flex;align-items:center;gap:14px;padding:0 16px;
  background:var(--surface);border-bottom:1px solid var(--border);
}
.brand{display:flex;align-items:center;gap:8px;min-width:0}
.brand-ico{color:var(--dim)}
.brand-name{font-weight:600;font-size:13.5px;color:var(--ink);white-space:nowrap}
.brand-sep{color:var(--border)}
.brand-sub{font-size:12.5px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stat-summary{
  display:flex;align-items:center;gap:8px;margin-left:6px;padding:3px 9px;border-radius:6px;
  background:var(--subtle);border:1px solid var(--border-muted);font-family:var(--mono);font-size:12px;color:var(--dim);white-space:nowrap;
}
.s-add{color:var(--add-fg);font-weight:600}.s-del{color:var(--del-fg);font-weight:600}
.diff-blocks{display:inline-flex;gap:2px}
.diff-blocks i{width:7px;height:7px;border-radius:1.5px;background:var(--border);display:inline-block}
.diff-blocks i.b-add{background:var(--add-fg)}.diff-blocks i.b-del{background:var(--del-fg)}

.toolbar-right{margin-left:auto;display:flex;align-items:center;gap:8px}
.seg-group{display:inline-flex;border:1px solid var(--border);border-radius:6px;background:var(--subtle);padding:2px}
.seg-btn{
  border:0;background:transparent;color:var(--dim);padding:3px 10px;border-radius:4px;
  font-size:12px;font-weight:500;cursor:pointer;font-family:var(--font);
}
.seg-btn[aria-pressed="true"]{background:var(--surface);color:var(--ink);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.08)}
.btn{
  display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 10px;border-radius:6px;
  border:1px solid var(--border);background:var(--surface);color:var(--ink);font-size:12px;font-weight:500;cursor:pointer;font-family:var(--font);
}
.btn:hover{background:var(--surface-hover)}
.btn:focus-visible,.seg-btn:focus-visible,.icon-btn:focus-visible,.link-btn:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.btn-ghost{background:transparent;color:var(--del-fg);border-color:var(--border)}
.btn-ghost:hover{background:var(--del-bg);border-color:var(--del-fg)}
.btn-apply{background:var(--apply);border-color:transparent;color:var(--apply-ink);font-weight:600;padding:0 12px}
.btn-apply:hover{background:var(--apply-hover)}
.btn:disabled{opacity:.5;cursor:not-allowed}
.icon-btn{
  display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:6px;
  border:1px solid var(--border);background:var(--surface);color:var(--dim);cursor:pointer;
}
.icon-btn:hover{color:var(--ink);background:var(--surface-hover)}
#session-closed-pill{
  display:none;margin-left:auto;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;
  background:var(--subtle);border:1px solid var(--border);font-size:12px;font-weight:500;color:var(--dim);
}

.workspace{display:grid;grid-template-columns:272px minmax(0,1fr);min-height:calc(100vh - 52px);align-items:stretch}
#sidebar{
  position:sticky;top:52px;height:calc(100vh - 52px);display:flex;flex-direction:column;
  background:var(--surface);border-right:1px solid var(--border);overflow:hidden;
}
.side-hdr{
  display:flex;align-items:center;justify-content:space-between;padding:10px 12px;
  border-bottom:1px solid var(--border-muted);font-size:12px;font-weight:600;color:var(--dim);
}
.link-btn{border:0;background:none;color:var(--accent);font-size:12px;font-weight:500;cursor:pointer;font-family:var(--font)}
.link-btn:hover{text-decoration:underline}
.filter-wrap{padding:8px 10px;border-bottom:1px solid var(--border-muted)}
#file-filter{
  width:100%;height:28px;padding:0 8px;border-radius:6px;border:1px solid var(--border);
  background:var(--bg);color:var(--ink);font-size:12px;font-family:var(--font);
}
#file-filter::placeholder{color:var(--muted)}
#file-filter:focus{outline:2px solid var(--accent);outline-offset:-1px}
#file-tree{flex:1;overflow-y:auto;padding:8px}
.tree-folder{padding:8px 6px 3px;font-family:var(--mono);font-size:11px;font-weight:600;color:var(--muted);display:flex;align-items:center;gap:5px}
.tree-item{
  display:flex;align-items:center;gap:7px;padding:5px 8px;border-radius:6px;
  text-decoration:none;color:var(--ink);font-size:12.5px;border:1px solid transparent;
}
.tree-item:hover{background:var(--subtle)}
.tree-item.active{background:var(--subtle);border-color:var(--border)}
.tree-item.unchecked{opacity:.48}
.st-ch{font-family:var(--mono);font-size:11px;font-weight:700;width:14px;text-align:center;flex-shrink:0}
.st-add{color:var(--add-fg)}.st-mod{color:var(--warn-fg)}
.tree-name{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:var(--mono);font-size:12px}
.tree-delta{font-family:var(--mono);font-size:11px;flex-shrink:0}
.side-foot{
  padding:8px 12px;border-top:1px solid var(--border-muted);font-size:11px;color:var(--muted);
  display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;
}
.side-foot kbd{padding:1px 4px;border:1px solid var(--border);border-radius:4px;background:var(--subtle);font-family:var(--mono);font-size:10px;color:var(--dim)}

#files-col{padding:18px 22px 72px;display:flex;flex-direction:column;gap:16px;min-width:0;max-width:1360px}
.file-card{
  background:var(--surface);border:1px solid var(--border);border-radius:6px;
  overflow:hidden;scroll-margin-top:66px;
}
.file-card.active-card{border-color:var(--accent)}
.file-card.deferred{content-visibility:auto;contain-intrinsic-size:auto none auto 340px}
.file-card.skipped-card{opacity:.62}
.file-card>summary{
  list-style:none;display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 12px;
  background:var(--subtle);border-bottom:1px solid var(--border);cursor:pointer;user-select:none;
}
.file-card:not([open])>summary{border-bottom:0}
.file-card>summary::-webkit-details-marker{display:none}
.chev{color:var(--dim);transition:transform .14s;display:inline-flex}
.file-card[open]>summary .chev{transform:rotate(90deg)}
.file-path{font-family:var(--mono);font-size:12.5px;font-weight:600;color:var(--ink);user-select:text}
.file-path .folder-prefix{color:var(--dim);font-weight:400}
.copy-btn{
  border:0;background:transparent;color:var(--muted);cursor:pointer;padding:2px 4px;border-radius:4px;
  display:inline-flex;align-items:center;gap:3px;font-size:11px;font-family:var(--font);
}
.copy-btn:hover{color:var(--ink);background:var(--surface-hover)}
.status-tag{font-size:11px;font-weight:500;padding:1px 6px;border-radius:4px;border:1px solid var(--border);color:var(--dim);background:var(--surface)}
.risk-pill{font-family:var(--mono);font-size:10.5px;font-weight:600;padding:1px 6px;border-radius:4px;text-transform:uppercase;letter-spacing:.3px}
.risk-low{background:var(--add-bg);color:var(--add-fg);border:1px solid var(--add-gutter)}
.risk-medium{background:var(--warn-bg);color:var(--warn-fg);border:1px solid var(--warn-border)}
.risk-high{background:var(--del-bg);color:var(--del-fg);border:1px solid var(--del-gutter)}
.blast-pill{display:inline-flex;align-items:center;gap:4px;font-size:11px;color:var(--dim);padding:1px 6px;border-radius:4px;border:1px solid var(--border-muted);background:var(--surface)}
.blast-pill.blast-hit{color:var(--warn-fg);border-color:var(--warn-border);background:var(--warn-bg)}
.approve-toggle{
  margin-left:auto;display:inline-flex;align-items:center;gap:6px;padding:3px 8px;border-radius:5px;
  border:1px solid var(--border);background:var(--surface);font-size:12px;font-weight:500;cursor:pointer;color:var(--ink);
}
@supports not (accent-color: #1f883d){
  .approve-toggle input[type="checkbox"]{position:absolute!important;clip-path:inset(50%)!important;width:1px!important;height:1px!important;overflow:hidden!important}
  .approve-toggle input[type="checkbox"]:focus-visible + span{outline:2px solid var(--accent);outline-offset:2px}
  .approve-toggle span::before{content:"[ ] ";font-family:var(--mono)}
  .approve-toggle input[type="checkbox"]:checked + span::before{content:"[x] ";color:var(--apply)}
}
.blast-bar{padding:6px 12px;font-size:11.5px;color:var(--dim);background:var(--warn-bg);border-bottom:1px solid var(--border-muted);font-family:var(--mono)}
.blast-bar strong{color:var(--warn-fg)}

.diff-wrap{overflow-x:auto}
.diff-table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px;line-height:1.52;tab-size:4}
.hunk-row td{padding:4px 12px;background:var(--hunk-bg);color:var(--hunk-fg);font-size:11.5px;border-top:1px solid var(--border-muted);border-bottom:1px solid var(--border-muted);user-select:none}
.skip-row td{padding:0;background:var(--skip-bg);border-top:1px solid var(--border-muted);border-bottom:1px solid var(--border-muted)}
.expand-btn{
  width:100%;border:0;background:transparent;color:var(--dim);padding:4px 12px;text-align:left;
  font-family:var(--mono);font-size:11.5px;cursor:pointer;display:flex;align-items:center;gap:6px;
}
.expand-btn:hover{color:var(--accent);background:var(--hunk-bg)}
.ln{width:46px;min-width:46px;padding:0 8px;text-align:right;color:var(--muted);user-select:none;vertical-align:top;font-variant-numeric:tabular-nums;border-right:1px solid var(--border-muted)}
.sig{width:20px;min-width:20px;text-align:center;user-select:none;vertical-align:top;font-weight:600}
.code-cell{padding:0 12px 0 4px;white-space:pre-wrap;word-break:break-word;vertical-align:top;color:var(--ink)}
tr.r-add{background:var(--add-bg)}tr.r-add .ln{background:var(--add-gutter);color:var(--add-fg)}tr.r-add .sig{color:var(--add-fg)}
tr.r-del{background:var(--del-bg)}tr.r-del .ln{background:var(--del-gutter);color:var(--del-fg)}tr.r-del .sig{color:var(--del-fg)}
mark.hl-add{background:var(--add-hl);color:inherit;border-radius:2px}
mark.hl-del{background:var(--del-hl);color:inherit;border-radius:2px}
.split-half{width:50%;max-width:50%}.split-divider{border-left:1px solid var(--border)}.split-empty{background:var(--subtle)}

#done-banner{display:none;max-width:640px;margin:48px auto;padding:24px;background:var(--surface);border:1px solid var(--border);border-radius:8px}
.done-hdr{display:flex;align-items:center;gap:10px;margin-bottom:8px}
.done-ico{width:28px;height:28px;border-radius:999px;display:inline-flex;align-items:center;justify-content:center;background:var(--add-bg);color:var(--add-fg)}
.done-ico.discarded{background:var(--del-bg);color:var(--del-fg)}
#done-title{font-size:17px;font-weight:600;color:var(--ink)}
#done-desc{color:var(--dim);font-size:13px;margin-bottom:16px}
#done-receipt{border:1px solid var(--border-muted);border-radius:6px;background:var(--bg);overflow:hidden}
.rcpt-row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:7px 12px;font-family:var(--mono);font-size:12px;border-bottom:1px solid var(--border-muted)}
.rcpt-row:last-child{border-bottom:0}
.rcpt-st{font-size:11px;font-weight:600;padding:1px 6px;border-radius:4px}
.rcpt-ok{background:var(--add-bg);color:var(--add-fg)}.rcpt-skip{background:var(--subtle);color:var(--dim)}

.icon-sun,.icon-moon{display:none}
:root:has(> head > meta[name="color-scheme"][content="dark"]) .icon-sun{display:inline-block}
:root:has(> head > meta[name="color-scheme"][content="light"]) .icon-moon{display:inline-block}
@media (prefers-color-scheme: dark){:root:has(> head > meta[name="color-scheme"][content="light dark"]) .icon-sun{display:inline-block}}
@media (prefers-color-scheme: light){:root:has(> head > meta[name="color-scheme"][content="light dark"]) .icon-moon{display:inline-block}}
@media (max-width:960px){
  .workspace{grid-template-columns:1fr}
  #sidebar{position:static;height:auto;max-height:280px;border-right:0;border-bottom:1px solid var(--border)}
  #files-col{padding:14px}
  .brand-sub,.stat-summary{display:none}
}
</style>
</head>
<body>
<header id="topbar">
  <div class="brand">
    <svg class="ico brand-ico" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8.75 1.75V5H12a.75.75 0 0 1 0 1.5H8.75v3.25a.75.75 0 0 1-1.5 0V6.5H4A.75.75 0 0 1 4 5h3.25V1.75a.75.75 0 0 1 1.5 0ZM4 13h8a.75.75 0 0 1 0 1.5H4A.75.75 0 0 1 4 13Z"/></svg>
    <span class="brand-name">__PROJECT_NAME__</span>
    <span class="brand-sep">/</span>
    <span class="brand-sub">Patch Review Studio</span>
  </div>
  <div class="stat-summary" id="global-stats"></div>
  <div class="toolbar-right" id="toolbar-actions">
    <div class="seg-group" role="group" aria-label="Diff layout">
      <button type="button" class="seg-btn" id="btn-unified" aria-pressed="true">Unified</button>
      <button type="button" class="seg-btn" id="btn-split" aria-pressed="false">Split</button>
    </div>
    <button type="button" class="icon-btn" id="btn-theme" title="Toggle light/dark theme" aria-label="Toggle color theme">
      <svg class="ico icon-sun" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 12a4 4 0 1 1 0-8 4 4 0 0 1 0 8Zm0-1.5a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5Zm5.657-8.157a.75.75 0 0 1 0 1.061l-1.061 1.06a.75.75 0 1 1-1.06-1.06l1.06-1.06a.75.75 0 0 1 1.06 0Zm-9.193 9.193a.75.75 0 0 1 0 1.06l-1.06 1.061a.75.75 0 1 1-1.061-1.06l1.06-1.061a.75.75 0 0 1 1.061 0ZM8 0a.75.75 0 0 1 .75.75v1.5a.75.75 0 0 1-1.5 0V.75A.75.75 0 0 1 8 0ZM3 8a.75.75 0 0 1-.75.75H.75a.75.75 0 0 1 0-1.5h1.5A.75.75 0 0 1 3 8Zm13 0a.75.75 0 0 1-.75.75h-1.5a.75.75 0 0 1 0-1.5h1.5A.75.75 0 0 1 16 8Zm-8 5a.75.75 0 0 1 .75.75v1.5a.75.75 0 0 1-1.5 0v-1.5A.75.75 0 0 1 8 13Zm3.536-1.464a.75.75 0 0 1 1.06 0l1.061 1.06a.75.75 0 0 1-1.06 1.061l-1.061-1.06a.75.75 0 0 1 0-1.061ZM2.343 2.343a.75.75 0 0 1 1.061 0l1.06 1.061a.75.75 0 0 1-1.06 1.06l-1.06-1.06a.75.75 0 0 1 0-1.06Z"/></svg>
      <svg class="ico icon-moon" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M9.598 1.591a.749.749 0 0 1 .785-.175 7.001 7.001 0 1 1-8.967 8.967.75.75 0 0 1 .961-.96 5.5 5.5 0 0 0 7.046-7.046.75.75 0 0 1 .175-.786Zm1.616 1.945a7 7 0 0 1-7.678 7.678 5.499 5.499 0 1 0 7.678-7.678Z"/></svg>
    </button>
    <button type="button" class="btn" id="btn-fold-all">Collapse all</button>
    <button type="button" class="btn btn-ghost" id="btn-reject-all">Discard all</button>
    <button type="button" class="btn btn-apply" id="btn-submit">Apply</button>
  </div>
  <div id="session-closed-pill">Session closed</div>
</header>
<section id="done-banner" role="status" aria-live="polite">
  <div class="done-hdr">
    <span class="done-ico" id="done-ico">
      <svg class="ico" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M13.78 4.22a.75.75 0 0 1 0 1.06l-7.25 7.25a.75.75 0 0 1-1.06 0L2.22 9.28a.751.751 0 0 1 .018-1.042.751.751 0 0 1 1.042-.018L6 10.94l6.72-6.72a.75.75 0 0 1 1.06 0Z"/></svg>
    </span>
    <h2 id="done-title">Review submitted</h2>
  </div>
  <p id="done-desc">You can close this tab and return to your CodeTrace terminal.</p>
  <div id="done-receipt"></div>
</section>
<main class="workspace" id="main-workspace">
  <aside id="sidebar">
    <div class="side-hdr">
      <span id="side-count">Files</span>
      <button type="button" class="link-btn" id="btn-toggle-checks">Deselect all</button>
    </div>
    <div class="filter-wrap" id="filter-wrap">
      <input type="search" id="file-filter" placeholder="Filter files… (/)" aria-label="Filter changed files">
    </div>
    <nav id="file-tree" aria-label="Changed files"></nav>
    <div class="side-foot">
      <span><kbd>J</kbd>/<kbd>K</kbd> file · <kbd>X</kbd> approve</span>
      <span><kbd>U</kbd>/<kbd>S</kbd> view</span>
    </div>
  </aside>
  <section id="files-col" aria-label="File diffs"></section>
</main>
<script>
const DATA = __REVIEW_DATA_JSON__;
const CSRF_TOKEN = "__CSRF_TOKEN__";
const SCHEME_KEY = "codetrace-diff-scheme";
const schemeMeta = document.querySelector('meta[name="color-scheme"]');
function applyScheme(v) { schemeMeta.content = v === "light" || v === "dark" ? v : "light dark"; }
try { applyScheme(localStorage.getItem(SCHEME_KEY)); } catch {}
window.addEventListener("storage", (e) => { if (e.key === SCHEME_KEY) applyScheme(e.newValue); });
document.getElementById("btn-theme").addEventListener("click", () => {
  const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const curDark = schemeMeta.content === "dark" || (schemeMeta.content === "light dark" && sysDark);
  const next = curDark ? "light" : "dark";
  const nextMatchesSys = (next === "dark") === sysDark;
  try { nextMatchesSys ? localStorage.removeItem(SCHEME_KEY) : localStorage.setItem(SCHEME_KEY, next); } catch {}
  applyScheme(nextMatchesSys ? "light dark" : next);
});

let viewMode = "unified", allCollapsed = false, activeIndex = DATA.files[0]?.index ?? -1, filterText = "";
const approved = new Set(DATA.files.map(f => f.index)), expandedSkips = new Set();
const escapeHtml = s => String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const escapeAttr = s => escapeHtml(s).replace(/"/g,"&quot;");
const SVG_CHEV = '<svg class="ico" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M6.22 3.22a.75.75 0 0 1 1.06 0l4.25 4.25a.75.75 0 0 1 0 1.06l-4.25 4.25a.751.751 0 0 1-1.042-.018.751.751 0 0 1-.018-1.042L9.94 8 6.22 4.28a.75.75 0 0 1 0-1.06Z"/></svg>';
const SVG_COPY = '<svg class="ico" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M0 6.75C0 5.784.784 5 1.75 5h1.5a.75.75 0 0 1 0 1.5h-1.5a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-1.5a.75.75 0 0 1 1.5 0v1.5A1.75 1.75 0 0 1 9.25 16h-7.5A1.75 1.75 0 0 1 0 14.25Z"/><path d="M5 1.75C5 .784 5.784 0 6.75 0h7.5C15.216 0 16 .784 16 1.75v7.5A1.75 1.75 0 0 1 14.25 11h-7.5A1.75 1.75 0 0 1 5 9.25Zm1.75-.25a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-7.5a.25.25 0 0 0-.25-.25Z"/></svg>';
const SVG_FOLD = '<svg class="ico" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="m8.177.677 2.896 2.896a.25.25 0 0 1-.177.427H8.75v1.25a.75.75 0 0 1-1.5 0V4H5.104a.25.25 0 0 1-.177-.427L7.823.677a.25.25 0 0 1 .354 0ZM7.25 10.75a.75.75 0 0 1 1.5 0V12h2.146a.25.25 0 0 1 .177.427l-2.896 2.896a.25.25 0 0 1-.354 0l-2.896-2.896A.25.25 0 0 1 5.104 12H7.25v-1.25Zm-5-2a.75.75 0 0 0 0-1.5h-.5a.75.75 0 0 0 0 1.5h.5ZM6 8a.75.75 0 0 1-.75.75h-.5a.75.75 0 0 1 0-1.5h.5A.75.75 0 0 1 6 8Zm2.25.75a.75.75 0 0 0 0-1.5h-.5a.75.75 0 0 0 0 1.5h.5ZM12 8a.75.75 0 0 1-.75.75h-.5a.75.75 0 0 1 0-1.5h.5A.75.75 0 0 1 12 8Zm2.25.75a.75.75 0 0 0 0-1.5h-.5a.75.75 0 0 0 0 1.5h.5Z"/></svg>';

function makeBlocks(add, del) {
  const t = add + del, nAdd = t === 0 ? 0 : Math.round((add / t) * 5), nDel = t === 0 ? 0 : Math.min(5 - nAdd, Math.ceil((del / t) * 5));
  let html = '<span class="diff-blocks" aria-hidden="true">';
  for (let i = 0; i < 5; i++) html += `<i class="${i < nAdd ? "b-add" : (i < nAdd + nDel ? "b-del" : "")}"></i>`;
  return html + "</span>";
}
function updateSubmitLabel() {
  const n = approved.size, tot = DATA.totalFiles;
  document.getElementById("btn-submit").textContent = n === tot ? `Apply ${tot} file${tot === 1 ? "" : "s"}` : `Apply ${n} of ${tot}`;
  document.getElementById("side-count").textContent = `${n}/${tot} selected`;
  document.getElementById("btn-toggle-checks").textContent = n === tot ? "Deselect all" : "Select all";
}
function renderTopStats() {
  document.getElementById("global-stats").innerHTML =
    `<span>${DATA.totalFiles} file${DATA.totalFiles === 1 ? "" : "s"}</span>` +
    `<span class="s-add">+${DATA.totalAdditions}</span><span class="s-del">−${DATA.totalDeletions}</span>` +
    makeBlocks(DATA.totalAdditions, DATA.totalDeletions);
  updateSubmitLabel();
}
function visibleFiles() {
  const q = filterText.trim().toLowerCase();
  return q ? DATA.files.filter(f => f.relPath.toLowerCase().includes(q)) : DATA.files;
}
function renderSidebar() {
  const files = visibleFiles(), groups = new Map();
  files.forEach(f => { const k = f.folder || "(root)"; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(f); });
  let html = "";
  groups.forEach((items, dir) => {
    if (groups.size > 1 || dir !== "(root)") html += `<div class="tree-folder">${escapeHtml(dir)}</div>`;
    items.forEach(f => {
      const st = f.isNew ? '<span class="st-ch st-add">A</span>' : '<span class="st-ch st-mod">M</span>';
      const cls = `tree-item${approved.has(f.index) ? "" : " unchecked"}${f.index === activeIndex ? " active" : ""}`;
      html += `<a href="#file-card-${f.index}" class="${cls}" id="tree-link-${f.index}" data-idx="${f.index}" title="${escapeAttr(f.relPath)}">${st}<span class="tree-name">${escapeHtml(f.name)}</span><span class="tree-delta"><span class="s-add">+${f.additions}</span> <span class="s-del">−${f.deletions}</span></span></a>`;
    });
  });
  document.getElementById("file-tree").innerHTML = html || '<div style="padding:10px;color:var(--muted);font-size:12px">No matching files</div>';
}
function renderUnifiedRows(rows) {
  return rows.map(r => {
    const cls = r.type === "add" ? "r-add" : (r.type === "del" ? "r-del" : "r-ctx"), sig = r.type === "add" ? "+" : (r.type === "del" ? "-" : " ");
    return `<tr class="${cls}"><td class="ln">${r.old_no ?? ""}</td><td class="ln">${r.new_no ?? ""}</td><td class="sig">${sig}</td><td class="code-cell">${r.html}</td></tr>`;
  }).join("");
}
function pairRowsForSplit(rows) {
  const pairs = []; let i = 0;
  while (i < rows.length) {
    if (rows[i].type === "ctx") { pairs.push([rows[i], rows[i]]); i++; }
    else if (rows[i].type === "del") {
      const d = [], a = [];
      while (i < rows.length && rows[i].type === "del") d.push(rows[i++]);
      while (i < rows.length && rows[i].type === "add") a.push(rows[i++]);
      for (let k = 0; k < Math.max(d.length, a.length); k++) pairs.push([d[k] || null, a[k] || null]);
    } else pairs.push([null, rows[i++]]);
  }
  return pairs;
}
function renderSplitRows(rows) {
  return pairRowsForSplit(rows).map(([l, r]) => {
    const lc = l ? `<td class="ln">${l.old_no ?? ""}</td><td class="sig">${l.type === "del" ? "-" : " "}</td><td class="code-cell split-half">${l.html}</td>` : `<td class="ln split-empty"></td><td class="sig split-empty"></td><td class="code-cell split-half split-empty"></td>`;
    const rc = r ? `<td class="ln split-divider">${r.new_no ?? ""}</td><td class="sig">${r.type === "add" ? "+" : " "}</td><td class="code-cell split-half">${r.html}</td>` : `<td class="ln split-divider split-empty"></td><td class="sig split-empty"></td><td class="code-cell split-half split-empty"></td>`;
    const ld = l && l.type === "del", ra = r && r.type === "add";
    if (ld && !ra) return `<tr class="r-del">${lc}${rc}</tr>`;
    if (ra && !ld) return `<tr class="r-add">${lc}${rc}</tr>`;
    if (ld && ra) return `<tr><td class="ln" style="background:var(--del-gutter);color:var(--del-fg)">${l.old_no ?? ""}</td><td class="sig" style="background:var(--del-bg);color:var(--del-fg)">-</td><td class="code-cell split-half" style="background:var(--del-bg)">${l.html}</td><td class="ln split-divider" style="background:var(--add-gutter);color:var(--add-fg)">${r.new_no ?? ""}</td><td class="sig" style="background:var(--add-bg);color:var(--add-fg)">+</td><td class="code-cell split-half" style="background:var(--add-bg)">${r.html}</td></tr>`;
    return `<tr>${lc}${rc}</tr>`;
  }).join("");
}
function renderChunkTable(fileObj) {
  const cs = viewMode === "split" ? 6 : 4, rr = viewMode === "split" ? renderSplitRows : renderUnifiedRows;
  if (fileObj.isNew && fileObj.chunks.length === 1) {
    const all = fileObj.chunks[0].rows, key = `${fileObj.index}:newcap`;
    if (all.length > 220 && !expandedSkips.has(key)) {
      return `<table class="diff-table"><tr class="hunk-row"><td colspan="${cs}">${escapeHtml(fileObj.chunks[0].header)}</td></tr>${rr(all.slice(0, 160))}<tr class="skip-row"><td colspan="${cs}"><button type="button" class="expand-btn" data-expand="${key}">${SVG_FOLD} Show remaining ${all.length - 160} lines</button></td></tr></table>`;
    }
  }
  const body = fileObj.chunks.map((ch, cIdx) => {
    const sk = `${fileObj.index}:${cIdx}`;
    if (ch.kind === "skip" && !expandedSkips.has(sk)) return `<tr class="skip-row"><td colspan="${cs}"><button type="button" class="expand-btn" data-expand="${sk}">${SVG_FOLD} Expand ${ch.count} unchanged line${ch.count === 1 ? "" : "s"}</button></td></tr>`;
    if (ch.kind === "skip") return rr(ch.rows);
    return `<tr class="hunk-row"><td colspan="${cs}">${escapeHtml(ch.header)}</td></tr>` + rr(ch.rows);
  }).join("");
  return `<table class="diff-table">${body}</table>`;
}
function renderFiles() {
  document.getElementById("files-col").innerHTML = visibleFiles().map((f, pos) => {
    const chk = approved.has(f.index), status = f.isNew ? '<span class="status-tag">New</span>' : '<span class="status-tag">Modified</span>';
    const fp = f.folder ? `<span class="folder-prefix">${escapeHtml(f.folder)}/</span>` : "";
    const dc = f.dependents.length, bc = dc === 0 ? '<span class="blast-pill">0 dependents</span>' : `<span class="blast-pill blast-hit">${dc} dependent${dc === 1 ? "" : "s"}</span>`;
    const bd = dc > 0 ? `<div class="blast-bar"><strong>Dependents:</strong> ${f.dependents.map(d => `${escapeHtml(d.file)} (${d.symbols})`).join(" · ")}</div>` : "";
    const risk = f.risk || {level: "low", score: 10}, rLvl = risk.level === "high" ? "HIGH" : (risk.level === "medium" ? "MED" : "LOW");
    const rCls = risk.level === "high" ? "risk-high" : (risk.level === "medium" ? "risk-medium" : "risk-low");
    const rc = `<span class="risk-pill ${rCls}" title="Structural risk ${risk.score}/100">RISK: ${rLvl}</span>`;
    const cls = `file-card${pos >= 2 ? " deferred" : ""}${chk ? "" : " skipped-card"}${f.index === activeIndex ? " active-card" : ""}`;
    return `<details class="${cls}" id="file-card-${f.index}" ${allCollapsed ? "" : "open"}><summary><span class="chev">${SVG_CHEV}</span><span class="file-path">${fp}${escapeHtml(f.name)}</span><button type="button" class="copy-btn" data-copy="${escapeAttr(f.relPath)}" title="Copy relative path">${SVG_COPY}</button>${status}<span class="tree-delta"><span class="s-add">+${f.additions}</span> <span class="s-del">−${f.deletions}</span></span>${rc}${bc}<label class="approve-toggle" onclick="event.stopPropagation()"><input type="checkbox" data-file-check="${f.index}" ${chk ? "checked" : ""}><span>Approve</span></label></summary>${bd}<div class="diff-wrap" id="diff-wrap-${f.index}">${renderChunkTable(f)}</div></details>`;
  }).join("");
}
function focusFile(idx) {
  activeIndex = idx;
  document.querySelectorAll(".file-card").forEach(el => el.classList.toggle("active-card", el.id === `file-card-${idx}`));
  document.querySelectorAll(".tree-item").forEach(el => el.classList.toggle("active", Number(el.dataset.idx) === idx));
  document.getElementById(`file-card-${idx}`)?.scrollIntoView({block: "nearest", behavior: "smooth"});
}
document.addEventListener("change", (e) => {
  const cb = e.target.closest("[data-file-check]");
  if (!cb) return;
  const idx = Number(cb.dataset.fileCheck);
  cb.checked ? approved.add(idx) : approved.delete(idx);
  document.getElementById(`file-card-${idx}`)?.classList.toggle("skipped-card", !cb.checked);
  document.getElementById(`tree-link-${idx}`)?.classList.toggle("unchecked", !cb.checked);
  updateSubmitLabel();
});
document.addEventListener("click", (e) => {
  const cp = e.target.closest("[data-copy]");
  if (cp) { e.preventDefault(); e.stopPropagation(); navigator.clipboard?.writeText(cp.dataset.copy).catch(() => {}); cp.textContent = "Copied"; setTimeout(() => { cp.innerHTML = SVG_COPY; }, 1200); return; }
  const link = e.target.closest(".tree-item");
  if (link) { activeIndex = Number(link.dataset.idx); renderSidebar(); }
  const exp = e.target.closest("[data-expand]");
  if (!exp) return;
  const key = exp.dataset.expand, fIdx = Number(key.split(":")[0]), fObj = DATA.files.find(x => x.index === fIdx), wrap = document.getElementById(`diff-wrap-${fIdx}`);
  expandedSkips.add(key);
  if (fObj && wrap) wrap.innerHTML = renderChunkTable(fObj);
});
function setMode(mode) {
  if (viewMode === mode) return;
  viewMode = mode;
  document.getElementById("btn-unified").setAttribute("aria-pressed", String(mode === "unified"));
  document.getElementById("btn-split").setAttribute("aria-pressed", String(mode === "split"));
  visibleFiles().forEach(f => { const w = document.getElementById(`diff-wrap-${f.index}`); if (w) w.innerHTML = renderChunkTable(f); });
}
document.getElementById("btn-unified").addEventListener("click", () => setMode("unified"));
document.getElementById("btn-split").addEventListener("click", () => setMode("split"));
document.getElementById("btn-fold-all").addEventListener("click", (e) => {
  allCollapsed = !allCollapsed;
  e.currentTarget.textContent = allCollapsed ? "Expand all" : "Collapse all";
  document.querySelectorAll(".file-card").forEach(d => { d.open = !allCollapsed; });
});
document.getElementById("btn-toggle-checks").addEventListener("click", () => {
  const selAll = approved.size !== DATA.totalFiles;
  approved.clear();
  if (selAll) DATA.files.forEach(f => approved.add(f.index));
  renderSidebar(); renderFiles(); updateSubmitLabel();
});
const filterInput = document.getElementById("file-filter");
if (DATA.files.length <= 1) document.getElementById("filter-wrap").style.display = "none";
filterInput.addEventListener("input", () => { filterText = filterInput.value; renderSidebar(); renderFiles(); });
async function submitDecision(indices) {
  const bApply = document.getElementById("btn-submit"), bReject = document.getElementById("btn-reject-all");
  bApply.disabled = true; bReject.disabled = true;
  try {
    const res = await fetch("/submit", { method: "POST", headers: {"Content-Type": "application/json", "X-CodeTrace-Token": CSRF_TOKEN}, body: JSON.stringify({approved: Array.from(indices)}) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    document.getElementById("toolbar-actions").style.display = "none";
    document.getElementById("session-closed-pill").style.display = "inline-flex";
    document.getElementById("main-workspace").style.display = "none";
    document.getElementById("done-banner").style.display = "block";
    document.getElementById("done-ico").classList.toggle("discarded", indices.size === 0);
    document.getElementById("done-title").textContent = indices.size > 0 ? `Applied ${indices.size} of ${DATA.totalFiles} file${DATA.totalFiles === 1 ? "" : "s"}` : "Discarded all proposed changes";
    document.getElementById("done-receipt").innerHTML = DATA.files.map(f => {
      const ok = indices.has(f.index);
      return `<div class="rcpt-row"><span>${escapeHtml(f.relPath)}</span><span><span class="s-add">+${f.additions}</span> <span class="s-del">−${f.deletions}</span> <span class="rcpt-st ${ok ? "rcpt-ok" : "rcpt-skip"}">${ok ? "Applied" : "Skipped"}</span></span></div>`;
    }).join("");
  } catch (err) { bApply.disabled = false; bReject.disabled = false; alert("Could not reach local CodeTrace CLI session: " + err.message); }
}
document.getElementById("btn-submit").addEventListener("click", () => submitDecision(approved));
document.getElementById("btn-reject-all").addEventListener("click", () => submitDecision(new Set()));
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
  if (e.key === "u" || e.key === "U") setMode("unified");
  else if (e.key === "s" || e.key === "S") setMode("split");
  else if (e.key === "/" && DATA.files.length > 1) { e.preventDefault(); filterInput.focus(); }
  else if ((e.key === "j" || e.key === "k") && visibleFiles().length) {
    const vf = visibleFiles(), pos = Math.max(0, vf.findIndex(f => f.index === activeIndex));
    const next = vf[Math.min(vf.length - 1, Math.max(0, pos + (e.key === "j" ? 1 : -1)))];
    if (next) focusFile(next.index);
  } else if ((e.key === "x" || e.key === "X") && activeIndex >= 0) {
    const cb = document.querySelector(`[data-file-check="${activeIndex}"]`);
    if (cb) { cb.checked = !cb.checked; cb.dispatchEvent(new Event("change", {bubbles: true})); }
  }
});
renderTopStats(); renderSidebar(); renderFiles();
</script>
</body>
</html>
"""
