import os

OBS = [0.767, 0.773, 0.787, 0.860, 0.853, 0.840, 0.833, 0.857,
       0.840, 0.840, 0.847, 0.843, 0.810, 0.797, 0.843, 0.817]
TRUE = [0.733, 0.759, 0.779, 0.795, 0.807, 0.817, 0.824, 0.830,
        0.834, 0.835, 0.833, 0.830, 0.824, 0.818, 0.810, 0.801]
BASE, SCALE, LO, SPAN = 480, 270, 0.70, 0.18
X0, STEP, W = 170, 62, 36


def h(v):
    return (v - LO) / SPAN * SCALE


def x(i):
    return X0 + i * STEP


bars, tops = [], []
for i, (o, t) in enumerate(zip(OBS, TRUE)):
    y = BASE - h(o)
    yi = BASE - h(t)
    fill = "url(#bar)"
    if i == 3:
        fill = "url(#bad)"
    elif i == 9:
        fill = "url(#good)"
    bars.append(f'  <rect x="{x(i)-W/2:.0f}" y="{y:.0f}" width="{W}" height="{BASE-y:.0f}" '
                f'rx="4" fill="{fill}"/>')
    tops.append(f"{x(i)},{yi:.0f}")

true_line = " ".join(tops)

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-label="Sixteen scored checkpoints as bars with sampling error, the tallest bar circled in red, and a dashed true-accuracy curve showing which checkpoint actually generalises best">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0d1117"/>
      <stop offset="100%" stop-color="#1a1a2e"/>
    </linearGradient>
    <linearGradient id="bar" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#00d2ff" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#00d2ff" stop-opacity="0.18"/>
    </linearGradient>
    <linearGradient id="bad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ff6b6b" stop-opacity="0.85"/>
      <stop offset="100%" stop-color="#ff6b6b" stop-opacity="0.25"/>
    </linearGradient>
    <linearGradient id="good" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#6bcf7f" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#6bcf7f" stop-opacity="0.2"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0%" stop-color="#6bcf7f" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#6bcf7f" stop-opacity="0"/>
    </radialGradient>
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M40 0 L0 0 0 40" fill="none" stroke="#ffffff" stroke-opacity="0.03" stroke-width="1"/>
    </pattern>
  </defs>

  <rect width="1200" height="630" fill="url(#bg)"/>
  <rect width="1200" height="630" fill="url(#grid)"/>

  <text x="600" y="74" text-anchor="middle" font-family="DejaVu Sans, Helvetica, Arial, sans-serif"
        font-size="44" font-weight="bold" fill="#e6edf3">Highest score, wrong checkpoint</text>
  <text x="600" y="112" text-anchor="middle" font-family="DejaVu Sans, Helvetica, Arial, sans-serif"
        font-size="21" fill="#8b949e">selecting a checkpoint when every eval number is noisy</text>

{chr(10).join(bars)}

  <polyline points="{true_line}" fill="none" stroke="#6bcf7f" stroke-width="3"
            stroke-dasharray="9 7" stroke-opacity="0.9"/>

  <circle cx="{x(3)}" cy="{BASE-h(OBS[3])-12:.0f}" r="38" fill="none" stroke="#ff6b6b"
          stroke-width="2.5" stroke-dasharray="6 6" stroke-opacity="0.95"/>
  <line x1="{x(3)-52}" y1="{BASE-h(TRUE[3]):.0f}" x2="{x(3)+52}" y2="{BASE-h(TRUE[3]):.0f}"
        stroke="#ff6b6b" stroke-width="2" stroke-dasharray="4 5" stroke-opacity="0.8"/>
  <text x="{x(3)-58}" y="{BASE-h(TRUE[3])-10:.0f}" text-anchor="end"
        font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="18" fill="#ff6b6b">
    true 0.795
  </text>
  <text x="{x(3)}" y="{BASE-h(OBS[3])-62:.0f}" text-anchor="middle"
        font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="19" font-weight="bold" fill="#ff6b6b">
    top score 0.860
  </text>

  <circle cx="{x(9)}" cy="{BASE-h(TRUE[9]):.0f}" r="30" fill="url(#glow)"/>
  <circle cx="{x(9)}" cy="{BASE-h(TRUE[9]):.0f}" r="15" fill="none" stroke="#6bcf7f" stroke-width="3"/>
  <text x="{x(9)+24}" y="{BASE-h(TRUE[9])-22:.0f}"
        font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="18" fill="#6bcf7f">
    actual best 0.835
  </text>

  <line x1="140" y1="{BASE}" x2="1130" y2="{BASE}" stroke="#30363d" stroke-width="2"/>
  <text x="1130" y="{BASE+26}" text-anchor="end"
        font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="16" fill="#6e7681">epoch</text>
  <text x="140" y="{BASE+52}"
        font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="17" fill="#8b949e">
    bars: score on 300 eval items | dashed: true accuracy | 1 SE = 2.1 pp
  </text>

  <text x="1130" y="596" text-anchor="end" font-family="DejaVu Sans, Helvetica, Arial, sans-serif"
        font-size="18" fill="#6e7681">ml-ke.github.io</text>
</svg>
'''

out = "assets/blog/cover-best-checkpoint-not-highest-score.svg"
with open(out, "w") as f:
    f.write(svg)
print(out, os.path.getsize(out), "bytes")
