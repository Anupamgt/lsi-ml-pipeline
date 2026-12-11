(function () {
  const fmt = {
    auc: d3.format('.2f'),
    pct: (v) => d3.format('.1f')(v) + '%',
    int: d3.format(','),
    fr: d3.format('.2f'),
  };
  const num = (v) => (v === null || v === undefined || v === '' ? NaN : +v);
  const ZONES = ['Very low', 'Low', 'Moderate', 'High', 'Very high'];

  // --- calcs (shown in Sources)
  dash.calc('inv_primary', {
    title: 'Training points (≤ 5 km)',
    description: 'Inventory records with location accuracy of 5 km or better.',
    inputs: ['inventory'],
    fn: (inventory) => d3.sum(inventory.filter((r) => String(r.in_primary) === 'True'), (r) => +r.n),
  });
  dash.calc('inv_total', {
    title: 'All inventory points',
    description: 'Every de-duplicated landslide record inside the state.',
    inputs: ['inventory'],
    fn: (inventory) => d3.sum(inventory, (r) => +r.n),
  });

  // --- legend swatches take the series colors
  document.querySelectorAll('.uk-legend i[data-k]').forEach((i) => {
    i.style.background = dash.colors[+i.dataset.k];
  });

  // --- one number from one cell
  function whereMatch(rows, where) {
    const [k, v] = where.split('=').map(decodeURIComponent);
    return rows.find((r) => String(r[k]) === v);
  }
  dash.draw('cell', (el) => {
    const d = dash.data(el.dataset.source);
    if (d.status !== 'ok') { el.textContent = '—'; return; }
    const row = whereMatch(d.data, el.dataset.where);
    const v = row ? num(row[el.dataset.field]) : NaN;
    el.textContent = isNaN(v) ? 'n/a' : fmt[el.dataset.fmt || 'auc'](v);
  });
  dash.draw('calc', (el) => {
    const d = dash.data(el.dataset.source);
    el.textContent = d.status === 'ok' && d.data !== null ? fmt[el.dataset.fmt || 'int'](d.data) : '—';
  });

  // --- maps: show the picked figure
  const pick = document.getElementById('map-pick');
  function showMap() {
    document.querySelectorAll('.uk-map figure[data-map]').forEach((f) => {
      f.hidden = !pick || f.dataset.map !== pick.value;
    });
  }
  if (pick) { pick.addEventListener('change', showMap); showMap(); }

  // --- AUC table
  function aucColor(v) {
    if (isNaN(v)) return 'transparent';
    if (v < 0.6) return 'color-mix(in srgb, var(--color-bad) 22%, transparent)';
    if (v < 0.75) return 'color-mix(in srgb, var(--color-warn) 22%, transparent)';
    return 'color-mix(in srgb, var(--color-ok) 22%, transparent)';
  }
  const CHECKS = ['success', 'pred', 'loocv', 'nepal_ext', 'nepal_cv', 'uk_glc5', 'uk_glc_all', 'isro_mapped', 'gsi_field'];
  dash.draw('metrics-table', (tb) => {
    const d = dash.data('metrics');
    tb.replaceChildren();
    if (d.status !== 'ok') {
      if (d.status === 'error') tb.append(failRow(11, 'The model metrics failed to load.'));
      return;
    }
    d.data.forEach((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = r.row_id;
      const td = (t) => { const c = document.createElement('td'); c.textContent = t; return c; };
      tr.append(td(r.design), td(r.model));
      CHECKS.forEach((k) => {
        const c = document.createElement('td');
        c.className = 'uk-r';
        const v = num(r[k]);
        const s = document.createElement('span');
        s.className = 'uk-auc';
        s.textContent = isNaN(v) ? '' : fmt.auc(v);
        s.style.background = aucColor(v);
        c.append(s);
        tr.append(c);
      });
      tb.append(tr);
    });
  });
  function failRow(n, msg) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = n; td.className = 'uk-failed'; td.textContent = msg;
    tr.append(td);
    return tr;
  }

  // --- shared chart helpers
  function tipper(el) {
    let tip = el.querySelector('.uk-tip');
    if (!tip) { tip = document.createElement('div'); tip.className = 'uk-tip'; tip.hidden = true; el.append(tip); }
    return {
      show(ev, lines) {
        tip.replaceChildren(...lines.map((l, i) => { const s = document.createElement('div'); s.textContent = l; if (i === 0) s.style.fontWeight = '600'; return s; }));
        tip.hidden = false;
        const b = el.getBoundingClientRect();
        let x = ev.clientX - b.left + 12, y = ev.clientY - b.top + 12;
        if (x + tip.offsetWidth > b.width) x = Math.max(0, ev.clientX - b.left - tip.offsetWidth - 12);
        tip.style.left = x + 'px'; tip.style.top = y + 'px';
      },
      hide() { tip.hidden = true; },
    };
  }
  function failText(el, msg) {
    el.replaceChildren();
    const p = document.createElement('p'); p.className = 'uk-failed'; p.textContent = msg; el.append(p);
  }
  function svgIn(el, h) {
    el.querySelectorAll('svg').forEach((s) => s.remove());
    const w = Math.max(280, el.clientWidth);
    const svg = d3.select(el).insert('svg', ':first-child').attr('viewBox', `0 0 ${w} ${h}`).attr('height', h)
      .attr('role', 'img').attr('aria-label', el.getAttribute('aria-label') || '');
    return { svg, w };
  }
  function textWidth(svg, labels) {
    const t = svg.append('g').attr('opacity', 0);
    let m = 0;
    labels.forEach((l) => { const n = t.append('text').text(l).node(); m = Math.max(m, n.getComputedTextLength()); });
    t.remove();
    return m;
  }

  // --- grouped bars: zones
  let zoneModel = 'glc_model';
  const zsel = document.getElementById('zone-model');
  if (zsel) zsel.addEventListener('change', () => { zoneModel = zsel.value; dash.draw('zones-chart'); });
  dash.draw('zones-chart', (el) => {
    const d = dash.data('zones');
    if (d.status === 'error') return failText(el, 'Zone shares failed to load.');
    if (d.status !== 'ok') return;
    const series = [
      { key: `${zoneModel}_area_pct`, name: 'State area', color: 'var(--cds-chart-muted)' },
      { key: `${zoneModel}_glc_pct`, name: 'GLC points', color: dash.colors[0] },
      { key: `${zoneModel}_nepal_scars_pct`, name: 'Nepal mapped scars', color: dash.colors[1] },
    ];
    const rows = ZONES.map((z) => d.data.find((r) => r.zone === z)).filter(Boolean);
    const h = 280, m = { t: 10, r: 8, b: 28, l: 36 };
    const { svg, w } = svgIn(el, h);
    const x0 = d3.scaleBand().domain(rows.map((r) => r.zone)).range([m.l, w - m.r]).padding(0.2);
    const x1 = d3.scaleBand().domain(series.map((s) => s.key)).range([0, x0.bandwidth()]).padding(0.08);
    const ymax = d3.max(rows, (r) => d3.max(series, (s) => num(r[s.key]) || 0)) || 1;
    const y = d3.scaleLinear().domain([0, ymax * 1.1]).nice().range([h - m.b, m.t]);
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat((v) => v + '%'))
      .call((g) => g.select('.domain').remove()).call((g) => g.selectAll('line').attr('x2', w - m.l - m.r).style('stroke', 'var(--cds-chart-grid)'));
    svg.append('g').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x0).tickSize(0)).call((g) => g.select('.domain').style('stroke', 'var(--cds-chart-axis)'));
    const tip = tipper(el);
    rows.forEach((r) => {
      const g = svg.append('g').attr('transform', `translate(${x0(r.zone)},0)`);
      series.forEach((s) => {
        const v = num(r[s.key]);
        if (isNaN(v)) return;
        g.append('rect').attr('x', x1(s.key)).attr('width', x1.bandwidth()).attr('y', y(v)).attr('height', y(0) - y(v))
          .style('fill', s.color).attr('rx', 2)
          .on('pointermove', (ev) => tip.show(ev, [`${r.zone} zone`, `${s.name}: ${fmt.pct(v)}`]))
          .on('pointerleave', tip.hide);
      });
    });
  });

  // --- dumbbell: per-factor AUC on Nepal scars
  dash.draw('diag-chart', (el) => {
    const d = dash.data('nepal_diag');
    if (d.status === 'error') return failText(el, 'The factor diagnostic failed to load.');
    if (d.status !== 'ok') return;
    const rows = d.data.slice().sort((a, b) => num(a.auc_glc_weights) - num(b.auc_glc_weights));
    const rowH = 22, m = { t: 8, r: 12, b: 28 };
    const h = m.t + m.b + rowH * rows.length;
    const { svg, w } = svgIn(el, h);
    const l = Math.ceil(textWidth(svg, rows.map((r) => r.factor_title.split(' (')[0]))) + 10;
    const x = d3.scaleLinear().domain([0.3, 0.75]).range([l, w - m.r]);
    const y = d3.scaleBand().domain(rows.map((r) => r.factor)).range([m.t, h - m.b]).padding(0.3);
    svg.append('g').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor((w - l) / 70))))
      .call((g) => g.select('.domain').style('stroke', 'var(--cds-chart-axis)'));
    svg.append('line').attr('x1', x(0.5)).attr('x2', x(0.5)).attr('y1', m.t).attr('y2', h - m.b).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '3 3');
    const tip = tipper(el);
    rows.forEach((r) => {
      const cy = y(r.factor) + y.bandwidth() / 2;
      const a = num(r.auc_glc_weights), b = num(r.auc_scar_weights);
      svg.append('text').attr('x', l - 8).attr('y', cy).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.factor_title.split(' (')[0]);
      svg.append('line').attr('x1', x(a)).attr('x2', x(b)).attr('y1', cy).attr('y2', cy).style('stroke', 'var(--cds-chart-grid)').attr('stroke-width', 2);
      [[a, 0], [b, 1]].forEach(([v, k]) => {
        svg.append('circle').attr('cx', x(Math.max(0.3, Math.min(0.75, v)))).attr('cy', cy).attr('r', 5).style('fill', dash.colors[k])
          .on('pointermove', (ev) => tip.show(ev, [r.factor_title, `GLC weights: ${fmt.auc(a)}`, `Scar weights: ${fmt.auc(b)}`,
            isNaN(num(r.auc_raw_value)) ? 'categorical factor' : `Raw value: ${fmt.auc(num(r.auc_raw_value))}`]))
          .on('pointerleave', tip.hide);
      });
    });
  });

  // --- horizontal bars helper
  function hbars(el, rows, label, value, color, valFmt, tipLines) {
    const rowH = 22, m = { t: 6, r: 44, b: 6 };
    const h = m.t + m.b + rowH * rows.length;
    const { svg, w } = svgIn(el, h);
    const l = Math.ceil(textWidth(svg, rows.map(label))) + 10;
    const x = d3.scaleLinear().domain([0, d3.max(rows, value) || 1]).range([l, w - m.r]);
    const y = d3.scaleBand().domain(rows.map((r, i) => i)).range([m.t, h - m.b]).padding(0.25);
    const tip = tipper(el);
    rows.forEach((r, i) => {
      const v = value(r);
      svg.append('text').attr('x', l - 8).attr('y', y(i) + y.bandwidth() / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(label(r));
      svg.append('rect').attr('x', l).attr('y', y(i)).attr('height', y.bandwidth()).attr('width', Math.max(0, x(v) - l)).attr('rx', 2)
        .style('fill', color(r))
        .on('pointermove', (ev) => tip.show(ev, tipLines(r))).on('pointerleave', tip.hide);
      svg.append('text').attr('x', x(v) + 4).attr('y', y(i) + y.bandwidth() / 2).attr('dy', '0.35em').text(valFmt(v));
    });
  }

  dash.draw('imp-chart', (el) => {
    const d = dash.data('importance');
    if (d.status === 'error') return failText(el, 'Feature importance failed to load.');
    if (d.status !== 'ok') return;
    const rows = d.data.slice().sort((a, b) => num(b.xgb) - num(a.xgb));
    hbars(el, rows, (r) => r.factor_title.split(' (')[0], (r) => num(r.xgb), () => dash.colors[1], d3.format('.0%'),
      (r) => [r.factor_title, `XGBoost gain: ${d3.format('.1%')(num(r.xgb))}`, `RF importance: ${d3.format('.1%')(num(r.rf))}`]);
  });

  dash.draw('inv-chart', (el) => {
    const d = dash.data('inventory');
    if (d.status === 'error') return failText(el, 'The inventory failed to load.');
    if (d.status !== 'ok') return;
    const rows = d.data.map((r) => ({ ...r, lab: `${r.accuracy} · ${r.source === 'nasa_glc' ? 'GLC' : 'OSM'}` }));
    hbars(el, rows, (r) => r.lab, (r) => num(r.n), (r) => (String(r.in_primary) === 'True' ? dash.colors[0] : 'var(--cds-chart-muted)'),
      d3.format(','), (r) => [r.lab, `${r.n} records`, String(r.in_primary) === 'True' ? 'trains the primary models' : 'sensitivity run only']);
  });

  // --- FR explorer
  let frFactor = null;
  dash.draw('fr-pick', (sel) => {
    const d = dash.data('fr_table');
    const facs = d.status === 'ok' ? Array.from(new Map(d.data.map((r) => [r.factor, r.factor_title])).entries()) : [];
    sel.replaceChildren(...facs.map(([k, t]) => new Option(t, k)));
    if (!frFactor && facs.length) frFactor = facs.find(([k]) => k === 'slope') ? 'slope' : facs[0][0];
    if (frFactor) sel.value = frFactor;
    sel.onchange = () => { frFactor = sel.value; dash.draw('fr-chart'); dash.draw('fr-rows'); };
  });
  function frRows() {
    const d = dash.data('fr_table');
    if (d.status !== 'ok' || !frFactor) return null;
    return d.data.filter((r) => r.factor === frFactor).sort((a, b) => +a.class - +b.class);
  }
  dash.draw('fr-chart', (el) => {
    const d = dash.data('fr_table');
    if (d.status === 'error') return failText(el, 'The FR table failed to load.');
    const rows = frRows();
    if (!rows) return;
    const h = 260, m = { t: 10, r: 8, b: 44, l: 36 };
    const { svg, w } = svgIn(el, h);
    const x0 = d3.scaleBand().domain(rows.map((r) => r.key)).range([m.l, w - m.r]).padding(0.2);
    const ks = ['FR', 'FR_scars'];
    const x1 = d3.scaleBand().domain(ks).range([0, x0.bandwidth()]).padding(0.08);
    const ymax = d3.max(rows, (r) => Math.max(num(r.FR) || 0, num(r.FR_scars) || 0)) || 1;
    const y = d3.scaleLinear().domain([0, Math.max(1.2, ymax * 1.08)]).nice().range([h - m.b, m.t]);
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5))
      .call((g) => g.select('.domain').remove()).call((g) => g.selectAll('line').attr('x2', w - m.l - m.r).style('stroke', 'var(--cds-chart-grid)'));
    svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(1)).attr('y2', y(1)).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '3 3');
    const lab = (r) => { const s = String(r.label).replace(/^Q\d \[|\]$/g, ''); return s.length > 16 ? s.slice(0, 15) + '…' : s; };
    svg.append('g').attr('transform', `translate(0,${h - m.b})`)
      .call(d3.axisBottom(x0).tickSize(0).tickFormat((k) => lab(rows.find((r) => r.key === k))))
      .call((g) => g.select('.domain').style('stroke', 'var(--cds-chart-axis)'))
      .call((g) => { if (x0.bandwidth() < 70) g.selectAll('text').attr('transform', 'rotate(-25)').attr('text-anchor', 'end').attr('dx', '-0.3em'); });
    const tip = tipper(el);
    rows.forEach((r) => {
      const g = svg.append('g').attr('transform', `translate(${x0(r.key)},0)`);
      ks.forEach((k, i) => {
        const v = num(r[k]);
        if (isNaN(v)) return;
        g.append('rect').attr('x', x1(k)).attr('width', x1.bandwidth()).attr('y', y(v)).attr('height', y(0) - y(v)).attr('rx', 2)
          .style('fill', dash.colors[i])
          .on('pointermove', (ev) => tip.show(ev, [String(r.label), `FR from GLC points: ${fmt.fr(num(r.FR))}`, `FR from Nepal scars: ${isNaN(num(r.FR_scars)) ? 'n/a' : fmt.fr(num(r.FR_scars))}`, `State area: ${fmt.pct(num(r.area_pct))}`]))
          .on('pointerleave', tip.hide);
      });
    });
  });
  dash.draw('fr-rows', (tb) => {
    tb.replaceChildren();
    const d = dash.data('fr_table');
    if (d.status === 'error') { tb.append(failRow(7, 'The FR table failed to load.')); return; }
    const rows = frRows();
    if (!rows) return;
    rows.forEach((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = r.key;
      const cells = [r.label, fmt.pct(num(r.area_pct)), r.N_i_train, fmt.fr(num(r.FR)), fmt.fr(num(r.FRn)),
        r.N_scars === null || r.N_scars === '' ? '' : r.N_scars, isNaN(num(r.FR_scars)) ? '' : fmt.fr(num(r.FR_scars))];
      cells.forEach((t, i) => { const c = document.createElement('td'); c.textContent = t; if (i) c.className = 'uk-r'; tr.append(c); });
      tb.append(tr);
    });
  });

  // --- plain tables
  function plainRows(id, keyCol, cols, decorate) {
    dash.draw(id, (tb) => {
      const src = tb.closest('table').dataset.source;
      const d = dash.data(src);
      tb.replaceChildren();
      if (d.status === 'error') { tb.append(failRow(cols.length, 'This table failed to load.')); return; }
      if (d.status !== 'ok') return;
      d.data.forEach((r) => {
        const tr = document.createElement('tr');
        tr.dataset.key = r[keyCol];
        cols.forEach((c) => { const td = document.createElement('td'); td.textContent = r[c] ?? ''; if (decorate) decorate(c, td, r); tr.append(td); });
        tb.append(tr);
      });
    });
  }
  plainRows('progress-rows', 'step', ['step', 'stage', 'detail', 'status'], (c, td, r) => {
    if (c !== 'status') return;
    td.replaceChildren();
    const s = document.createElement('span'); s.className = 'uk-status'; s.dataset.s = r.status; s.textContent = r.status; td.append(s);
  });
  plainRows('source-rows', 'layer', ['layer', 'source', 'resolution', 'licence']);
  plainRows('road-rows', 'inventory', ['inventory', 'n', 'within_100m_pct', 'within_250m_pct', 'within_1000m_pct'], (c, td, r) => {
    if (c === 'inventory') return;
    td.className = 'uk-r';
    if (c !== 'n') td.textContent = fmt.pct(num(r[c]));
    else td.textContent = fmt.int(num(r[c]));
  });

  // --- bars: share within 250 m of a road, per inventory
  dash.draw('road-chart', (el) => {
    const d = dash.data('road_proximity');
    if (d.status === 'error') return failText(el, 'The road-distance table failed to load.');
    if (d.status !== 'ok') return;
    const rows = d.data.slice();
    hbars(el, rows, (r) => r.inventory, (r) => num(r.within_250m_pct),
      (r) => (/^Random/.test(r.inventory) ? 'var(--cds-chart-muted)' : /^GSI/.test(r.inventory) ? dash.colors[0] : dash.colors[1]),
      (v) => d3.format('.0f')(v) + '%',
      (r) => [r.inventory, `${fmt.int(num(r.n))} points`, `within 100 m: ${fmt.pct(num(r.within_100m_pct))}`,
        `within 250 m: ${fmt.pct(num(r.within_250m_pct))}`, `within 1 km: ${fmt.pct(num(r.within_1000m_pct))}`]);
  });
  plainRows('compare-factor-rows', 'factor', ['name', 'aizawl_auc', 'uttarakhand_auc', 'aizawl_largest_class_pct', 'uttarakhand_largest_class_pct'], (c, td) => { if (c !== 'name') td.className = 'uk-r'; });
})();
