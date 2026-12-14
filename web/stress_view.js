// Stress-test panel for board.html (served by web/stress_view.py, loaded after the page's own script).
// It reuses the page's globals: ws, render, frame, $, elementsFor, clearHighlights, escapeHtml.
"use strict";
(() => {
  const COLOURS = ['#3fa7ff', '#ffcf4a', '#3ddc97', '#ff8fd0', '#b07cff'];
  let stress = null;          // the last "stress" message: the view, its numbers, the list of views

  // ── look ──────────────────────────────────────────────────────────────────
  const style = document.createElement('style');
  style.textContent = `
    body { grid-template-columns: 1fr 470px; }
    #actions, #filter, #log { display: none !important; }
    #preview { height: 210px; }
    #stress { flex: 1; min-height: 0; overflow: auto; display: flex; flex-direction: column; gap: 8px; }
    #stress .nav { display: flex; gap: 6px; align-items: center; }
    #stress .nav button { background: var(--panel-2); color: var(--text); border: 1px solid var(--line);
                          border-radius: 6px; padding: 4px 12px; font: inherit; font-size: 15px; cursor: pointer; }
    #stress .nav button:hover { border-color: var(--gold); }
    #stress .nav select { flex: 1; min-width: 0; background: var(--panel-2); color: var(--text);
                          border: 1px solid var(--line); border-radius: 6px; padding: 4px; font: inherit; }
    #stress h2 { margin: 0; font-size: 15px; }
    #stress .sub { color: var(--muted); font-size: 12px; }
    #stress .answer { background: #1d3a2c; border: 1px solid var(--ok); border-radius: 6px; padding: 6px;
                      font-size: 12px; }
    #stress .err { background: #5a1a22; border: 1px solid var(--target); border-radius: 6px; padding: 6px; }
    #stress .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; }
    #stress .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; }
    #stress h3 { margin: 6px 0 0; font-size: 12px; text-transform: uppercase; letter-spacing: .05em;
                 color: var(--muted); }
    #stress .opt { background: var(--panel-2); border: 1px solid var(--line); border-radius: 6px; padding: 5px 7px; }
    #stress .opt:hover { border-color: var(--gold); }
    #stress .opt .w { font-size: 12px; margin-bottom: 3px; }
    #stress .bar { display: grid; grid-template-columns: 1fr 52px; align-items: center; gap: 6px; height: 13px; }
    #stress .bar .track { background: #0c0f15; border-radius: 3px; height: 9px; overflow: hidden; }
    #stress .bar .fill { height: 100%; border-radius: 3px; }
    #stress .bar .pct { font: 11px ui-monospace, monospace; text-align: right; }
    #stress .bar.pick .pct { font-weight: 700; color: #fff; }
    #stress .bar.pick .pct::after { content: ' ★'; }
    #stress .more { color: var(--muted); font-size: 12px; cursor: pointer; text-decoration: underline dotted; }
    #stress .plays div { font-size: 12px; margin: 2px 0; }
    #stress .values { font-size: 12px; color: var(--muted); }
    .stress-badge { position: absolute; left: 2px; top: 2px; z-index: 3; display: flex; flex-direction: column;
                    gap: 1px; pointer-events: none; }
    .stress-badge span { font: 700 10px/1.25 ui-monospace, monospace; color: #111; padding: 0 3px;
                         border-radius: 3px; }
    .stress-badge span.pick { outline: 2px solid #fff; }
    #stress-loading { position: fixed; inset: 0; background: #000a; display: none; align-items: center;
                      justify-content: center; font-size: 22px; z-index: 20; }`;
  document.head.appendChild(style);

  const panel = document.createElement('div');
  panel.id = 'stress';
  panel.innerHTML = '<div class="sub">Loading the stress tests…</div>';
  $('side').insertBefore(panel, $('actions'));
  const loading = document.createElement('div');
  loading.id = 'stress-loading';
  document.body.appendChild(loading);

  // Words: this page plays the model's seat, so "you" is the model.
  for (const element of document.querySelectorAll('#board .title')) {
    const text = element.firstChild;
    if (text && text.nodeType === Node.TEXT_NODE) {
      text.textContent = text.textContent.replace('Your ', "Model's ").replace("Agent's ", "Opponent's ");
    }
  }
  document.querySelector('#score-me .who').textContent = 'Model';
  document.querySelector('#score-opp .who').textContent = 'Opp.';

  // ── messages ──────────────────────────────────────────────────────────────
  const pageMessage = ws.onmessage;
  ws.onmessage = (event) => {
    let message;
    try { message = JSON.parse(event.data); } catch { return; }
    if (message.type === 'stress') { stress = message; drawPanel(); if (frame) decorate(); return; }
    if (message.type === 'stress_loading') {
      loading.textContent = `Loading ${stress ? stress.list[message.index] || '' : ''} …`;
      loading.style.display = 'flex'; return;
    }
    if (message.type === 'stress_reload') { location.href = '/'; return; }
    pageMessage(event);
  };

  // Lost the connection (the script restarted, or a view failed to load): try again shortly.
  const pageClose = ws.onclose;
  ws.onclose = (event) => { pageClose(event); setTimeout(() => { location.href = '/'; }, 2000); };

  // The page only shows: no choices.
  window.choose = () => {};
  const pageRender = window.render;
  window.render = (f) => { pageRender(f); decorate(); };

  function go(index) {
    if (!stress || index < 0 || index >= stress.list.length || index === stress.index) return;
    ws.send(JSON.stringify({ type: 'stress_goto', index }));
  }
  document.addEventListener('keydown', (event) => {
    if (event.target && event.target.tagName === 'SELECT') return;
    if (event.key === 'ArrowRight' || event.key === 'PageDown') go(stress.index + 1);
    if (event.key === 'ArrowLeft' || event.key === 'PageUp') go(stress.index - 1);
  });

  // ── the panel ─────────────────────────────────────────────────────────────
  const pct = (p) => p === undefined ? '–' : (100 * p).toFixed(1) + '%';

  function highlightIds(row) {
    clearHighlights();
    for (const id of row.source) elementsFor(id).forEach(e => e.classList.add('hl-source'));
    for (const id of row.target) elementsFor(id).forEach(e => e.classList.add('hl-target'));
  }

  function optionBox(row) {
    const box = document.createElement('div');
    box.className = 'opt';
    let html = `<div class="w">${escapeHtml(row.words)}</div>`;
    stress.models.forEach((model, i) => {
      const p = row.probs[model];
      const pick = row.chosen.includes(model) ? ' pick' : '';
      html += `<div class="bar${pick}" title="${escapeHtml(model)}"><div class="track"><div class="fill"
                 style="width:${p === undefined ? 0 : 100 * p}%;background:${COLOURS[i % COLOURS.length]}"></div></div>
               <span class="pct">${pct(p)}</span></div>`;
    });
    box.innerHTML = html;
    box.onmouseenter = () => highlightIds(row);
    box.onmouseleave = clearHighlights;
    return box;
  }

  function drawPanel() {
    const view = stress.view;
    panel.innerHTML = '';
    const nav = document.createElement('div');
    nav.className = 'nav';
    nav.innerHTML = `<button id="stress-prev" title="previous (←)">◀</button><select id="stress-list"></select>
                     <button id="stress-next" title="next (→)">▶</button>`;
    panel.appendChild(nav);
    stress.list.forEach((name, i) => {
      const option = document.createElement('option');
      option.value = i; option.textContent = `${i + 1}. ${name}`; option.selected = i === stress.index;
      $('stress-list').appendChild(option);
    });
    $('stress-list').onchange = (event) => go(Number(event.target.value));
    $('stress-prev').onclick = () => go(stress.index - 1);
    $('stress-next').onclick = () => go(stress.index + 1);

    const head = document.createElement('div');
    const me = view.decks[view.seat], them = view.decks[1 - view.seat];
    head.innerHTML = `<h2>${escapeHtml(view.title)}</h2>
      <div class="sub">${escapeHtml(view.subtitle)} · the model plays ${escapeHtml(me)} against ${escapeHtml(them)}
      · seed ${view.seed}</div>`;
    panel.appendChild(head);
    if (view.answer) {
      const answer = document.createElement('div');
      answer.className = 'answer'; answer.textContent = view.answer;
      panel.appendChild(answer);
    }
    if (stress.error) {
      const error = document.createElement('div');
      error.className = 'err'; error.textContent = stress.error;
      panel.appendChild(error);
    }
    const legend = document.createElement('div');
    legend.className = 'legend';
    legend.innerHTML = stress.models.map((m, i) =>
      `<span><i style="background:${COLOURS[i % COLOURS.length]}"></i>${escapeHtml(m)}</span>`).join('')
      + '<span style="color:var(--muted)">★ = its pick</span>';
    panel.appendChild(legend);

    for (const table of view.tables) {
      const title = document.createElement('h3');
      title.textContent = table.title;
      panel.appendChild(title);
      const shown = 8;
      table.rows.slice(0, shown).forEach(row => panel.appendChild(optionBox(row)));
      if (table.rows.length > shown) {
        const more = document.createElement('div');
        more.className = 'more';
        more.textContent = `${table.rows.length - shown} more options (show)`;
        more.onclick = () => { table.rows.slice(shown).forEach(row => panel.insertBefore(optionBox(row), more));
                               more.remove(); };
        panel.appendChild(more);
      }
    }
    const values = document.createElement('div');
    values.className = 'values';
    values.textContent = 'Value (its own estimate of the result, −1 loss to +1 win): '
      + stress.models.map(m => `${m} ${view.values[m] === undefined ? '–' : view.values[m].toFixed(2)}`).join(' · ');
    panel.appendChild(values);
    const plays = document.createElement('div');
    plays.className = 'plays';
    plays.innerHTML = '<h3>What each model plays (greedy)</h3>' + stress.models.map((m, i) =>
      `<div><b style="color:${COLOURS[i % COLOURS.length]}">${escapeHtml(m)}</b> ${escapeHtml(view.paths[m] || '–')}</div>`).join('');
    panel.appendChild(plays);
  }

  // ── on the board ──────────────────────────────────────────────────────────
  // For a target question: each target card gets every model's probability.
  function decorate() {
    if (!stress) return;
    $('turn').textContent = $('turn').textContent.replace('your turn', "the model's turn")
                                                 .replace("agent's turn", "the opponent's turn");
    $('status').textContent = 'Stress test: looking only (← → for other situations)';
    $('status').className = '';
    document.querySelectorAll('.stress-badge').forEach(e => e.remove());
    for (const table of stress.view.tables) {
      if (!table.on_board) continue;
      for (const row of table.rows) {
        if (row.target.length !== 1) continue;
        for (const element of elementsFor(row.target[0])) {
          const holder = element.closest('.slot') || element;
          const badge = document.createElement('div');
          badge.className = 'stress-badge';
          badge.innerHTML = stress.models.map((m, i) =>
            `<span class="${row.chosen.includes(m) ? 'pick' : ''}" style="background:${COLOURS[i % COLOURS.length]}"
                   title="${escapeHtml(m)}">${pct(row.probs[m])}</span>`).join('');
          holder.appendChild(badge);
        }
      }
    }
  }
})();
