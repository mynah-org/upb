"""Inline SVG charts for the report (pure standard library)."""
C = {"parent": "#9aa0a6", "seen": "#2456a6", "heldout": "#d9730d", "fa": "#b3261e", "ok": "#1b7f3b", "grid": "#ddd", "text": "#111"}


def _svg(w, h, body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica,Arial,sans-serif" font-size="11">{body}</svg>'


def grouped_bars(groups, series, title, ymax=1.0, w=720, h=300, ylabel="rate"):
    """groups: [(label, {series: (value, lo, hi)})]"""
    L, R, T, B = 46, 10, 28, 46
    pw, ph = w - L - R, h - T - B
    y = lambda v: T + ph * (1 - v / ymax)   # noqa: E731
    out = [f'<text x="{L}" y="16" font-size="13" font-weight="bold">{title}</text>']
    for i in range(6):
        v = ymax * i / 5
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{C["grid"]}"/><text x="{L - 5}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    gw = pw / len(groups); bw = gw * 0.8 / len(series)
    for gi, (label, vals) in enumerate(groups):
        x0 = L + gi * gw + gw * 0.1
        for si, (s, color) in enumerate(series):
            if s not in vals or vals[s][0] is None:
                continue
            v, lo, hi = vals[s]
            x = x0 + si * bw
            out.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bw - 2:.1f}" height="{y(0) - y(v):.1f}" fill="{color}"/>')
            if lo is not None:
                cx = x + (bw - 2) / 2
                out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="#000"/>')
            out.append(f'<text x="{x + (bw - 2) / 2:.1f}" y="{y(v) - 3 if lo is None else y(hi) - 3:.1f}" text-anchor="middle" font-size="9">{v:.2f}</text>')
        out.append(f'<text x="{x0 + gw * 0.4:.1f}" y="{h - B + 14}" text-anchor="middle">{label}</text>')
    lx = L
    for s, color in series:
        out.append(f'<rect x="{lx}" y="{h - 16}" width="10" height="10" fill="{color}"/><text x="{lx + 14}" y="{h - 7}">{s}</text>'); lx += 22 + 6.2 * len(s)
    out.append(f'<text x="12" y="{T + ph / 2}" transform="rotate(-90 12 {T + ph / 2})" text-anchor="middle">{ylabel}</text>')
    return _svg(w, h, "".join(out))


def forest(rows, title, lo=-0.2, hi=1.0, w=720, unit=""):
    """rows: [(label, value, lo, hi, color)]"""
    L, R, T, rh = 250, 60, 30, 18
    h = T + rh * len(rows) + 28
    x = lambda v: L + (w - L - R) * (min(max(v, lo), hi) - lo) / (hi - lo)   # noqa: E731
    out = [f'<text x="10" y="16" font-size="13" font-weight="bold">{title}</text>']
    t = lo
    while t <= hi + 1e-9:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{T - 4}" y2="{h - 22}" stroke="{C["grid"]}"/><text x="{x(t):.1f}" y="{h - 8}" text-anchor="middle">{t:+.1f}</text>')
        t += (hi - lo) / 6
    out.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{T - 4}" y2="{h - 22}" stroke="#555"/>')
    for i, (label, v, a, b, color) in enumerate(rows):
        yy = T + rh * i + 8
        out.append(f'<text x="{L - 8}" y="{yy + 4}" text-anchor="end">{label}</text><line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="2"/>'
                   f'<circle cx="{x(v):.1f}" cy="{yy}" r="3.5" fill="{color}"/><text x="{w - R + 4}" y="{yy + 4}" font-size="9">{v:+.2f}{unit}</text>')
    return _svg(w, h, "".join(out))


def hbars(rows, title, xmax, w=720, unit=""):
    """rows: [(label, value, color)]"""
    L, R, T, rh = 210, 50, 28, 15
    h = T + rh * len(rows) + 10
    out = [f'<text x="10" y="16" font-size="13" font-weight="bold">{title}</text>']
    for i, (label, v, color) in enumerate(rows):
        yy = T + rh * i
        out.append(f'<text x="{L - 6}" y="{yy + 10}" text-anchor="end">{label}</text><rect x="{L}" y="{yy + 1}" width="{(w - L - R) * v / xmax:.1f}" height="{rh - 4}" fill="{color}"/>'
                   f'<text x="{L + (w - L - R) * v / xmax + 4:.1f}" y="{yy + 10}" font-size="9">{v}{unit}</text>')
    return _svg(w, h, "".join(out))


ATTR = {True: 'font-weight="bold"', False: 'font-size="10"'}


def architecture():
    b = lambda x, y, w, h, t, fill="#eef3fb", s="": (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="#345"/>'    # noqa: E731
                                                     + "".join(f'<text x="{x + w / 2}" y="{y + 16 + 13 * i}" text-anchor="middle" {ATTR[i == 0]}>{line}</text>' for i, line in enumerate(t.split("|"))))
    a = lambda x1, y1, x2, y2: f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#345" marker-end="url(#m)"/>'   # noqa: E731
    out = ['<defs><marker id="m" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#345"/></marker></defs>',
           b(10, 10, 150, 46, "IPA text + language id|segmentation, word bounds, stress"),
           b(10, 86, 150, 190, "segment → 256-d vector|(the ONLY part that differs)| |atomic: one row per segment|flat: 87-d features → MLP|hybrid: additive core +|gated modifier lane +|low-rank interaction (r 32)|shuffled: hybrid with a|deranged feature mapping", "#fff4e5"),
           b(200, 86, 150, 60, "+ 4 prosody bits|low-rank language FiLM (r 16)|null language = identity"),
           b(200, 176, 150, 46, "context blocks|depthwise conv + MLP"),
           b(200, 250, 150, 40, "projection 256 → 1024"),
           b(400, 150, 170, 66, "FlowLM backbone|24 layers, 311.9 M params|voice prompt + text prefix|+ audio-latent history"),
           b(610, 110, 120, 44, "flow head|next latent frame"), b(610, 196, 120, 44, "EOS head|1,025 params, thr −1", "#fdecea"),
           b(400, 250, 170, 40, "codec decoder → 24 kHz audio|12.5 latent frames / s"),
           a(85, 56, 85, 86), a(160, 116, 200, 116), a(275, 146, 275, 176), a(275, 222, 275, 250), a(350, 270, 400, 200), a(570, 170, 610, 135), a(570, 196, 610, 215), a(740, 132, 748, 132), a(748, 132, 748, 270), a(748, 270, 572, 270),
           '<text x="10" y="302" font-size="10">Encoder: 0.86–0.89 M parameters in every arm. No module is added at inference; a new language adds one row of the language channel.</text>']
    return _svg(760, 312, "".join(out))
