"""Cover for 2026-12-12 TerraBase protein catalogues.

Metaphor: a DNA double ribbon feeding four labelled trays of protein sequence,
one tray lifted out under a CC BY 4.0 seal, a much larger sealed stack behind it.
No sibling cover uses a ribbon-to-tray transfer.
"""
import os

W, H = 1200, 630
TRAY_X = 520
TRAYS = [
    ("P450", "3,052,712", "#ffd93d", 0),
    ("CAS9", "227,539", "#00d2ff", 1),
    ("RT", "211,820", "#6bcf7f", 2),
    ("REC", "1,958,395", "#a78bfa", 3),
]
TRAY_W, TRAY_H, TRAY_GAP = 300, 74, 20
TRAY_Y0 = 142


def helix():
    """Two sine ribbons crossing, drawn as polylines with rungs."""
    out = []
    steps = 44
    x0, x1 = 96, 430
    top, bot, amp = 315, 315, 118
    left, right = [], []
    for i in range(steps + 1):
        t = i / steps
        x = x0 + (x1 - x0) * t
        y = top + amp * (1 - 2 * abs((t * 3) % 1 - 0.5)) * 0.0
        phase = t * 3 * 3.14159
        left.append((x, top - amp * 0.55 * __import__("math").sin(phase)))
        right.append((x, top + amp * 0.55 * __import__("math").sin(phase)))
    for pts, col, op in ((left, "#00d2ff", 0.95), (right, "#6bcf7f", 0.95)):
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        out.append(f'  <polyline points="{d}" fill="none" stroke="{col}" stroke-opacity="{op}" stroke-width="4" stroke-linejoin="round"/>')
    for i in range(0, steps + 1, 4):
        (xa, ya), (xb, yb) = left[i], right[i]
        out.append(f'  <line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="#8b949e" stroke-opacity="0.45" stroke-width="2"/>')
    # arrow from ribbon into the trays
    out.append('  <path d="M436 315 C470 315 470 315 505 315" fill="none" stroke="#8b949e" stroke-opacity="0.7" stroke-width="3" marker-end="url(#arw)"/>')
    return "\n".join(out)


tray_svg = []
for label, count, col, i in TRAYS:
    y = TRAY_Y0 + i * (TRAY_H + TRAY_GAP)
    lifted = label == "CAS9"
    stroke = col if lifted else "#30363d"
    op = "0.55" if lifted else "0.18"
    fillop = "0.10" if lifted else "0.03"
    tray_svg.append(f'  <rect x="{TRAY_X}" y="{y}" width="{TRAY_W}" height="{TRAY_H}" rx="10" fill="{col}" fill-opacity="{fillop}" stroke="{stroke}" stroke-opacity="{op}" stroke-width="{2 if lifted else 1.2}"/>')
    # sequence ticks inside the tray
    for k in range(7):
        tx = TRAY_X + 16 + k * 22
        tray_svg.append(f'  <rect x="{tx}" y="{y + 46}" width="14" height="16" rx="2" fill="{col}" fill-opacity="{0.75 if lifted else 0.3}"/>')
    tray_svg.append(f'  <text x="{TRAY_X + 16}" y="{y + 26}" fill="#e6edf3" font-family="Helvetica,Arial,sans-serif" font-size="20" font-weight="600">{label}</text>')
    tray_svg.append(f'  <text x="{TRAY_X + 16}" y="{y + 40}" fill="#8b949e" font-family="Helvetica,Arial,sans-serif" font-size="13">{count} proteins</text>')

seal = f'''
  <g transform="translate({TRAY_X + TRAY_W - 96},{TRAY_Y0 + TRAY_H + TRAY_GAP - 6})">
    <circle cx="34" cy="34" r="38" fill="#6bcf7f" fill-opacity="0.12" stroke="#6bcf7f" stroke-opacity="0.9" stroke-width="2"/>
    <text x="34" y="28" text-anchor="middle" fill="#6bcf7f" font-family="Helvetica,Arial,sans-serif" font-size="13" font-weight="700">CC BY</text>
    <text x="34" y="46" text-anchor="middle" fill="#6bcf7f" font-family="Helvetica,Arial,sans-serif" font-size="15" font-weight="700">4.0</text>
  </g>
'''

stack = '''
  <g opacity="0.9">
    <rect x="880" y="404" width="256" height="26" rx="5" fill="#1f2630" stroke="#30363d"/>
    <rect x="890" y="368" width="236" height="26" rx="5" fill="#1a2029" stroke="#30363d"/>
    <rect x="900" y="332" width="216" height="26" rx="5" fill="#161b23" stroke="#30363d"/>
    <rect x="910" y="296" width="196" height="26" rx="5" fill="#12171e" stroke="#30363d"/>
    <text x="1008" y="466" text-anchor="middle" fill="#8b949e" font-family="Helvetica,Arial,sans-serif" font-size="15">1.10B records held back</text>
    <text x="1008" y="488" text-anchor="middle" fill="#8b949e" font-family="Helvetica,Arial,sans-serif" font-size="13">proprietary methods</text>
  </g>
'''

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="A DNA double ribbon feeding four trays of protein families; the Cas9 tray is lifted out under a CC BY 4.0 seal while a much larger sealed stack of records stays behind">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0d1117"/>
      <stop offset="100%" stop-color="#1a1a2e"/>
    </linearGradient>
    <linearGradient id="lift" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00d2ff" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#00d2ff" stop-opacity="0.04"/>
    </linearGradient>
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M40 0 L0 0 0 40" fill="none" stroke="#ffffff" stroke-opacity="0.03" stroke-width="1"/>
    </pattern>
    <marker id="arw" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L6,3 L0,6" fill="none" stroke="#8b949e" stroke-opacity="0.8" stroke-width="1.4"/>
    </marker>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#grid)"/>

  <text x="96" y="86" fill="#e6edf3" font-family="Helvetica,Arial,sans-serif" font-size="38" font-weight="700">Half a Percent of the Headline</text>
  <text x="96" y="120" fill="#8b949e" font-family="Helvetica,Arial,sans-serif" font-size="19">What Mandrake's TerraBase actually ships: 5.45M proteins, four families, CC BY 4.0</text>

{helix()}

{chr(10).join(tray_svg)}
{seal}
{stack}

  <text x="96" y="530" fill="#00d2ff" font-family="Helvetica,Arial,sans-serif" font-size="17">0.494% released &#183; 117.6 Cas9 rows per lineage &#183; 0.71&#215; on viral RTs</text>
  <text x="96" y="556" fill="#8b949e" font-family="Helvetica,Arial,sans-serif" font-size="15">counts parsed from the released files, 12 December 2026</text>

  <text x="1104" y="600" text-anchor="end" fill="#6bcf7f" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="600">ml-ke.github.io</text>
</svg>
'''

out = "assets/blog/cover-terrabase-protein-catalogues.svg"
with open(out, "w") as fh:
    fh.write(svg)
print(out, os.path.getsize(out), "bytes")
