"""Zero-blink 60 FPS HTML5 Canvas renderer for smooth warehouse simulation playback."""

from __future__ import annotations

import copy
from itertools import islice
import json
from typing import Any, Callable

import streamlit.components.v1 as components

from analytics.metrics import MetricsCalculator
from simulation.engine import SimulationEngine
from simulation.robot import RobotStatus
from simulation.warehouse import Warehouse

_ROBOT_PALETTE: tuple[str, ...] = (
    "#FF4D00",
    "#1D4ED8",
    "#15803D",
    "#D97706",
    "#7C3AED",
    "#DB2777",
    "#0D9488",
    "#B91C1C",
    "#4F46E5",
    "#65A30D",
)


def capture_frame(engine: SimulationEngine) -> dict[str, Any]:
    """Extract a compact, JSON-serializable snapshot of the current simulation tick."""
    metrics = MetricsCalculator.compute(engine)
    active_robots = sum(
        1 for r in engine.robots if r.status not in (RobotStatus.IDLE, RobotStatus.COMPLETED)
    )
    idle_robots = len(engine.robots) - active_robots
    waiting_robots = sum(1 for r in engine.robots if r.status == RobotStatus.WAITING)
    total_target = max(len(engine.warehouse.products), len(engine.tasks))

    robots_data = [
        {
            "id": r.robot_id,
            "r": r.position[0],
            "c": r.position[1],
            "st": r.status.value,
            "w": r.wait_steps,
            "d": [r.destination[0], r.destination[1]] if r.destination is not None else None,
            "p": [[p[0], p[1]] for p in islice(r.path, 30)],
        }
        for r in engine.robots
    ]

    collected_coords = [
        [p.shelf_location[0], p.shelf_location[1]]
        for p in engine.warehouse.products.values()
        if p.collected
    ]

    return {
        "step": engine.current_step,
        "robots": robots_data,
        "collected": collected_coords,
        "kpis": {
            "active": active_robots,
            "idle": idle_robots,
            "waiting": waiting_robots,
            "completed": metrics.completed_tasks,
            "pending": metrics.pending_tasks,
            "total": total_target,
            "avg_del": round(metrics.average_delivery_time, 1),
            "util": round(metrics.robot_utilization, 1),
            "tput": round(metrics.throughput_per_100_steps, 2),
        },
    }


def build_playback_frames(
    engine: SimulationEngine,
    is_complete_fn: Callable[[SimulationEngine], bool],
) -> list[dict[str, Any]]:
    """Pre-compute tick frames from a deep copy of `engine` for zero-blink 60 FPS playback."""
    frames: list[dict[str, Any]] = [capture_frame(engine)]
    if is_complete_fn(engine):
        return frames

    sim_copy = copy.deepcopy(engine)
    while not is_complete_fn(sim_copy):
        sim_copy.step()
        frames.append(capture_frame(sim_copy))
    return frames


def render_smooth_canvas(
    warehouse: Warehouse,
    frames: list[dict[str, Any]],
    *,
    status: str,
    sim_speed: float,
) -> None:
    """Render the warehouse grid, legend, and live KPIs in a single flicker-free 60 FPS component."""
    static_layout = {
        "name": warehouse.name,
        "width": warehouse.width,
        "height": warehouse.height,
        "shelves": [[s.position[0], s.position[1], s.shelf_id] for s in warehouse.shelves.values()],
        "stations": [
            [ps.position[0], ps.position[1], ps.station_id]
            for ps in warehouse.packing_stations.values()
        ],
        "obstacles": [[o[0], o[1]] for o in warehouse.obstacles],
        "products": [
            [p.shelf_location[0], p.shelf_location[1], p.product_id]
            for p in warehouse.products.values()
        ],
        "palette": list(_ROBOT_PALETTE),
    }

    payload_json = json.dumps(
        {
            "layout": static_layout,
            "frames": frames,
            "status": status,
            "speed": max(0.5, float(sim_speed)),
        },
        separators=(",", ":"),
    )

    canvas_px = min(520, max(380, warehouse.height * 28 + 68))
    total_component_height = canvas_px + 335

    html_code = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: "Archivo", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #111111;
    overflow: hidden;
    padding: 2px 4px 6px 2px;
  }}
  .viewport-shell {{
    background: #FFFDF8;
    border: 2px solid #111111;
    border-radius: 2px;
    box-shadow: 3px 3px 0 #111111;
    padding: 14px 16px 14px 16px;
    margin-bottom: 14px;
  }}
  .viewport-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .viewport-title {{
    font-size: 0.96rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: #111111;
  }}
  .live-pill {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 4px 10px;
    border: 2px solid #111111;
    border-radius: 2px;
    background: #EAE3D2;
    color: #111111;
    letter-spacing: 0.04em;
    white-space: nowrap;
  }}
  .live-pill.is-running {{
    background: #DBEAFE;
    color: #1E3A8A;
  }}
  .live-pill.is-completed {{
    background: #DCFCE7;
    color: #14532D;
  }}
  .live-pill.is-paused {{
    background: #FEF3C7;
    color: #92400E;
  }}
  .canvas-wrap {{
    position: relative;
    width: 100%;
    height: {canvas_px - 44}px;
    display: flex;
    justify-content: center;
    align-items: center;
    background: #F4F0E6;
    border: 2px solid #111111;
  }}
  canvas {{
    display: block;
    max-width: 100%;
    max-height: 100%;
  }}
  .tooltip {{
    position: absolute;
    pointer-events: none;
    display: none;
    background: #111111;
    color: #FFFDF8;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    padding: 6px 9px;
    border: 1px solid #FFFDF8;
    box-shadow: 2px 2px 0 rgba(0, 0, 0, 0.25);
    z-index: 10;
    white-space: nowrap;
  }}
  .legend-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    align-items: center;
    background-color: #FFFDF8;
    border: 2px solid #111111;
    border-radius: 2px;
    box-shadow: 3px 3px 0 #111111;
    padding: 10px 14px;
    margin-bottom: 16px;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.73rem;
    color: #111111;
  }}
  .legend-title {{
    font-weight: 700;
    letter-spacing: 0.05em;
    margin-right: 2px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }}
  .legend-swatch {{
    width: 12px;
    height: 12px;
    border-radius: 1px;
    display: inline-block;
    border: 1.5px solid #111111;
    flex-shrink: 0;
  }}
  .legend-route {{
    width: 16px;
    height: 0;
    border-top: 2.5px dashed #1D4ED8;
    display: inline-block;
    flex-shrink: 0;
  }}
  .section-label {{
    font-size: 0.92rem;
    font-weight: 800;
    margin-bottom: 10px;
    color: #111111;
    letter-spacing: -0.01em;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    align-items: stretch;
  }}
  .kpi-card {{
    background-color: #FFFDF8;
    border: 2px solid #111111;
    border-radius: 2px;
    padding: 12px 14px;
    box-shadow: 3px 3px 0 #111111;
    min-width: 0;
    min-height: 86px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .kpi-label {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.68rem;
    font-weight: 700;
    color: #4A463E;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
    line-height: 1.2;
  }}
  .kpi-value {{
    font-family: "JetBrains Mono", monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.4rem;
    font-weight: 700;
    color: #111111;
    line-height: 1.15;
  }}
  .kpi-sub {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.7rem;
    color: #4A463E;
    margin-top: 5px;
    line-height: 1.2;
  }}
  @media (max-width: 640px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
</style>
</head>
<body>
  <div class="viewport-shell">
    <div class="viewport-head">
      <div class="viewport-title" id="grid-title"></div>
      <div class="live-pill" id="live-pill">READY</div>
    </div>
    <div class="canvas-wrap" id="canvas-wrap">
      <canvas id="warehouse-canvas"></canvas>
      <div class="tooltip" id="tooltip"></div>
    </div>
  </div>

  <div class="legend-strip">
    <span class="legend-title">LEGEND:</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#FFFDF8;"></span> Empty Aisle</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#2B2A27;"></span> Shelf</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#1D4ED8;"></span> Product (Pending)</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#15803D;"></span> Packing Station (PS)</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#FF4D00; border-radius:50%;"></span> Robots (R-1..R-N)</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#FEF3C7; border-color:#D97706; border-radius:50%;"></span> Waiting</span>
    <span class="legend-item"><span class="legend-route"></span> Active Route</span>
  </div>

  <div class="section-label">Real-Time Fleet Telemetry</div>
  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Active Robots</div>
      <div class="kpi-value" id="kpi-active" style="color:#1D4ED8;">0</div>
      <div class="kpi-sub" id="kpi-waiting">0 waiting</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Idle Robots</div>
      <div class="kpi-value" id="kpi-idle">0</div>
      <div class="kpi-sub">available in fleet</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Completed Tasks</div>
      <div class="kpi-value" id="kpi-completed" style="color:#15803D;">0</div>
      <div class="kpi-sub" id="kpi-total">of 0 tasks</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Pending Tasks</div>
      <div class="kpi-value" id="kpi-pending">0</div>
      <div class="kpi-sub">queued for pickup</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Simulation Time</div>
      <div class="kpi-value" id="kpi-step">0</div>
      <div class="kpi-sub">elapsed ticks</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Avg Delivery</div>
      <div class="kpi-value" id="kpi-avg">0.0</div>
      <div class="kpi-sub">ticks per task</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Throughput</div>
      <div class="kpi-value" id="kpi-tput" style="color:#15803D;">0.00</div>
      <div class="kpi-sub">tasks / 100 ticks</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Utilization</div>
      <div class="kpi-value" id="kpi-util" style="color:#FF4D00;">0.0%</div>
      <div class="kpi-sub">fleet active ratio</div>
    </div>
  </div>

<script>
(function() {{
  const DATA = {payload_json};
  const L = DATA.layout;
  const FRAMES = DATA.frames;
  const SPEED = DATA.speed;
  const STATUS = DATA.status;

  const canvas = document.getElementById("warehouse-canvas");
  const wrap = document.getElementById("canvas-wrap");
  const ctx = canvas.getContext("2d");
  const tooltip = document.getElementById("tooltip");
  const livePill = document.getElementById("live-pill");
  const titleEl = document.getElementById("grid-title");

  titleEl.textContent = L.name + " — " + L.height + "×" + L.width + " Grid";

  const shelfSet = new Map();
  L.shelves.forEach(s => shelfSet.set(s[0] + "," + s[1], s[2]));

  const stationSet = new Map();
  L.stations.forEach(s => stationSet.set(s[0] + "," + s[1], s[2]));

  const obstacleSet = new Set();
  L.obstacles.forEach(o => obstacleSet.add(o[0] + "," + o[1]));

  const productMap = new Map();
  L.products.forEach(p => productMap.set(p[0] + "," + p[1], p[2]));

  let geom = {{ cell: 24, ox: 28, oy: 24, dpr: 1, w: 600, h: 400 }};

  function syncFrameHeight() {{
    try {{
      if (window.frameElement) {{
        const h = Math.ceil(document.body.scrollHeight) + 6;
        if (h > 100) {{
          window.frameElement.style.height = h + "px";
        }}
      }}
    }} catch (err) {{
      // Ignore cross-origin frame restrictions if any
    }}
  }}

  function resizeCanvas() {{
    const rect = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const padX = 44;
    const padY = 38;
    const availW = Math.max(200, rect.width - padX * 2);
    const availH = Math.max(180, rect.height - padY * 2);
    const cell = Math.max(10, Math.floor(Math.min(availW / L.width, availH / L.height)));
    const gridW = cell * L.width;
    const gridH = cell * L.height;
    const totalW = Math.max(rect.width, gridW + padX * 2);
    const totalH = rect.height;

    canvas.style.width = totalW + "px";
    canvas.style.height = totalH + "px";
    canvas.width = Math.round(totalW * dpr);
    canvas.height = Math.round(totalH * dpr);

    geom = {{
      cell: cell,
      ox: Math.round((totalW - gridW) / 2),
      oy: Math.round((totalH - gridH) / 2) + 6,
      dpr: dpr,
      w: totalW,
      h: totalH,
      gridW: gridW,
      gridH: gridH
    }};
    syncFrameHeight();
  }}

  const elActive = document.getElementById("kpi-active");
  const elWaiting = document.getElementById("kpi-waiting");
  const elIdle = document.getElementById("kpi-idle");
  const elCompleted = document.getElementById("kpi-completed");
  const elTotal = document.getElementById("kpi-total");
  const elPending = document.getElementById("kpi-pending");
  const elStep = document.getElementById("kpi-step");
  const elAvg = document.getElementById("kpi-avg");
  const elTput = document.getElementById("kpi-tput");
  const elUtil = document.getElementById("kpi-util");

  let lastKpiStep = -1;
  function updateHUD(frame, finished) {{
    if (frame.step !== lastKpiStep) {{
      lastKpiStep = frame.step;
      const k = frame.kpis;
      elActive.textContent = String(k.active);
      elWaiting.textContent = k.waiting + " waiting";
      elIdle.textContent = String(k.idle);
      elCompleted.textContent = String(k.completed);
      elTotal.textContent = "of " + k.total + " tasks";
      elPending.textContent = String(k.pending);
      elPending.style.color = k.pending > 0 ? "#D97706" : "#111111";
      elStep.textContent = String(frame.step);
      elAvg.textContent = k.avg_del.toFixed(1);
      if (elTput) {{
        elTput.textContent = Number(k.tput || 0).toFixed(2);
      }}
      elUtil.textContent = k.util.toFixed(1) + "%";
    }}

    if (STATUS === "running" && !finished) {{
      livePill.textContent = "● RUNNING · TICK " + frame.step;
      livePill.className = "live-pill is-running";
    }} else if (STATUS === "completed" || finished) {{
      livePill.textContent = "■ COMPLETED · TICK " + frame.step;
      livePill.className = "live-pill is-completed";
    }} else if (STATUS === "paused") {{
      livePill.textContent = "❚❚ PAUSED · TICK " + frame.step;
      livePill.className = "live-pill is-paused";
    }} else {{
      livePill.textContent = "○ IDLE · TICK " + frame.step;
      livePill.className = "live-pill";
    }}
  }}

  let latestRobots = [];

  function drawDiamond(cx, cy, radius, fill, stroke) {{
    ctx.beginPath();
    ctx.moveTo(cx, cy - radius);
    ctx.lineTo(cx + radius, cy);
    ctx.lineTo(cx, cy + radius);
    ctx.lineTo(cx - radius, cy);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }}

  function renderScene(idxA, idxB, frac, nowMs) {{
    const fA = FRAMES[idxA];
    const fB = FRAMES[idxB];
    const {{ cell, ox, oy, dpr, w, h, gridW, gridH }} = geom;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = "#F4F0E6";
    ctx.fillRect(0, 0, w, h);

    // Grid outer drop shadow (neobrutalist)
    ctx.fillStyle = "#111111";
    ctx.fillRect(ox + 3, oy + 3, gridW, gridH);

    // Grid floor
    ctx.fillStyle = "#FFFDF8";
    ctx.fillRect(ox, oy, gridW, gridH);

    const collectedSet = new Set();
    fA.collected.forEach(c => collectedSet.add(c[0] + "," + c[1]));

    // Draw cells
    for (let r = 0; r < L.height; r++) {{
      for (let c = 0; c < L.width; c++) {{
        const key = r + "," + c;
        const x = ox + c * cell;
        const y = oy + r * cell;

        if (obstacleSet.has(key)) {{
          ctx.fillStyle = "#111111";
          ctx.fillRect(x, y, cell, cell);
        }} else if (stationSet.has(key)) {{
          ctx.fillStyle = "#15803D";
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
          ctx.fillStyle = "#FFFDF8";
          ctx.font = "700 " + Math.max(8, Math.floor(cell * 0.36)) + "px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("PS", x + cell / 2, y + cell / 2 + 0.5);
        }} else if (productMap.has(key) && !collectedSet.has(key)) {{
          ctx.fillStyle = "#1D4ED8";
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
          drawDiamond(x + cell / 2, y + cell / 2, cell * 0.24, "#93C5FD", "#111111");
        }} else if (shelfSet.has(key)) {{
          ctx.fillStyle = "#2B2A27";
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
          const inset = Math.max(3, cell * 0.24);
          ctx.strokeStyle = "#A8A29E";
          ctx.lineWidth = 1.2;
          ctx.strokeRect(x + inset, y + inset, cell - inset * 2, cell - inset * 2);
          if (collectedSet.has(key)) {{
            drawDiamond(x + cell / 2, y + cell / 2, cell * 0.2, "#15803D", "#FFFDF8");
          }}
        }}
      }}
    }}

    // Crisp grid lines
    ctx.strokeStyle = "#D6CFC0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let c = 1; c < L.width; c++) {{
      const gx = ox + c * cell + 0.5;
      ctx.moveTo(gx, oy);
      ctx.lineTo(gx, oy + gridH);
    }}
    for (let r = 1; r < L.height; r++) {{
      const gy = oy + r * cell + 0.5;
      ctx.moveTo(ox, gy);
      ctx.lineTo(ox + gridW, gy);
    }}
    ctx.stroke();

    // Outer border
    ctx.strokeStyle = "#111111";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox, oy, gridW, gridH);

    // Axis indices (every 1 or 2 cells depending on size)
    const stepLabel = L.width > 20 || L.height > 20 ? 2 : 1;
    ctx.fillStyle = "#4A463E";
    ctx.font = "700 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    for (let c = 0; c < L.width; c += stepLabel) {{
      ctx.fillText(String(c), ox + (c + 0.5) * cell, oy - 6);
    }}
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let r = 0; r < L.height; r += stepLabel) {{
      ctx.fillText(String(r), ox - 7, oy + (r + 0.5) * cell);
    }}

    // Map B robots by id for smooth position interpolation
    const mapB = new Map();
    fB.robots.forEach(rb => mapB.set(rb.id, rb));

    // Smooth ease-in-out interpolation factor within tick
    const smoothT = frac;
    const interpRobots = fA.robots.map((rA, i) => {{
      const rB = mapB.get(rA.id) || rA;
      const r = rA.r + (rB.r - rA.r) * smoothT;
      const c = rA.c + (rB.c - rA.c) * smoothT;
      return {{
        id: rA.id,
        r: r,
        c: c,
        st: frac > 0.5 ? rB.st : rA.st,
        w: frac > 0.5 ? rB.w : rA.w,
        d: rA.d,
        p: rA.p,
        color: L.palette[i % L.palette.length]
      }};
    }});
    latestRobots = interpRobots;

    // Draw planned paths & destination X markers first
    interpRobots.forEach(rb => {{
      if (rb.p && rb.p.length > 0) {{
        ctx.save();
        ctx.strokeStyle = rb.color;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.globalAlpha = 0.72;
        ctx.beginPath();
        ctx.moveTo(ox + (rb.c + 0.5) * cell, oy + (rb.r + 0.5) * cell);
        for (let k = 0; k < rb.p.length; k++) {{
          ctx.lineTo(ox + (rb.p[k][1] + 0.5) * cell, oy + (rb.p[k][0] + 0.5) * cell);
        }}
        ctx.stroke();
        ctx.restore();
      }}
      if (rb.d) {{
        const dx = ox + (rb.d[1] + 0.5) * cell;
        const dy = oy + (rb.d[0] + 0.5) * cell;
        const arm = Math.max(3.5, cell * 0.17);
        ctx.strokeStyle = rb.color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(dx - arm, dy - arm);
        ctx.lineTo(dx + arm, dy + arm);
        ctx.moveTo(dx + arm, dy - arm);
        ctx.lineTo(dx - arm, dy + arm);
        ctx.stroke();
      }}
    }});

    // Draw robots on top
    const pulse = 0.5 + 0.5 * Math.sin(nowMs / 180);
    interpRobots.forEach(rb => {{
      const rx = ox + (rb.c + 0.5) * cell;
      const ry = oy + (rb.r + 0.5) * cell;
      const rad = Math.max(5.5, cell * 0.34);
      const isWaiting = rb.st === "waiting";

      if (isWaiting) {{
        ctx.beginPath();
        ctx.arc(rx, ry, rad + 3 + pulse * 2.5, 0, Math.PI * 2);
        ctx.strokeStyle = "#D97706";
        ctx.lineWidth = 2;
        ctx.stroke();
      }}

      // Neobrutalist robot shadow
      ctx.beginPath();
      ctx.arc(rx + 1.5, ry + 1.5, rad, 0, Math.PI * 2);
      ctx.fillStyle = "#111111";
      ctx.fill();

      // Robot body
      ctx.beginPath();
      ctx.arc(rx, ry, rad, 0, Math.PI * 2);
      ctx.fillStyle = rb.color;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = isWaiting ? "#FACC15" : "#111111";
      ctx.stroke();

      // Crisp robot label tag above
      const label = isWaiting ? rb.id + "!" : rb.id;
      ctx.font = "700 " + Math.max(8, Math.min(10, Math.floor(cell * 0.34))) + "px 'JetBrains Mono', monospace";
      const tw = ctx.measureText(label).width;
      const tagW = tw + 6;
      const tagH = 12;
      const tx = rx - tagW / 2;
      const ty = ry - rad - tagH - 3;
      ctx.fillStyle = "#FFFDF8";
      ctx.fillRect(tx, ty, tagW, tagH);
      ctx.strokeStyle = "#111111";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(tx, ty, tagW, tagH);
      ctx.fillStyle = "#111111";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, rx, ty + tagH / 2 + 0.5);
    }});

    ctx.restore();
  }}

  resizeCanvas();
  window.addEventListener("resize", () => {{
    resizeCanvas();
    if (STATUS !== "running" || FRAMES.length <= 1) {{
      renderScene(0, 0, 0, performance.now());
    }}
  }});

  // Hover inspection tooltip
  canvas.addEventListener("mousemove", (e) => {{
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const col = Math.floor((mx - geom.ox) / geom.cell);
    const row = Math.floor((my - geom.oy) / geom.cell);
    if (col < 0 || col >= L.width || row < 0 || row >= L.height) {{
      tooltip.style.display = "none";
      return;
    }}
    let msg = "Cell (" + row + ", " + col + ")";
    const hitRobot = latestRobots.find(rb => Math.abs(rb.r - row) < 0.55 && Math.abs(rb.c - col) < 0.55);
    if (hitRobot) {{
      msg = hitRobot.id + " · " + hitRobot.st.toUpperCase() + " · Wait: " + hitRobot.w;
    }} else if (stationSet.has(row + "," + col)) {{
      msg = "Packing Station " + stationSet.get(row + "," + col) + " (" + row + "," + col + ")";
    }} else if (productMap.has(row + "," + col)) {{
      msg = "Product " + productMap.get(row + "," + col) + " at (" + row + "," + col + ")";
    }} else if (shelfSet.has(row + "," + col)) {{
      msg = "Shelf " + shelfSet.get(row + "," + col) + " (" + row + "," + col + ")";
    }}
    tooltip.textContent = msg;
    tooltip.style.display = "block";
    tooltip.style.left = Math.min(rect.width - 180, Math.max(8, mx + 12)) + "px";
    tooltip.style.top = Math.max(8, my - 26) + "px";
  }});
  canvas.addEventListener("mouseleave", () => {{
    tooltip.style.display = "none";
  }});

  if (STATUS !== "running" || FRAMES.length <= 1) {{
    updateHUD(FRAMES[0], STATUS === "completed");
    renderScene(0, 0, 0, performance.now());
  }} else {{
    updateHUD(FRAMES[0], false);
    renderScene(0, 0, 0, performance.now());

    let startTs = null;
    const maxIdx = FRAMES.length - 1;
    function tickLoop(now) {{
      if (startTs === null) {{
        startTs = now;
      }}
      const elapsedSec = Math.max(0, (now - startTs) / 1000);
      const floatIdx = Math.max(0, Math.min(maxIdx, elapsedSec * SPEED));
      const idxA = Math.max(0, Math.min(maxIdx, Math.floor(floatIdx)));
      const idxB = Math.min(maxIdx, idxA + 1);
      const frac = floatIdx - idxA;
      const finished = floatIdx >= maxIdx;

      updateHUD(FRAMES[idxA], finished);
      renderScene(idxA, idxB, frac, now);

      if (!finished) {{
        requestAnimationFrame(tickLoop);
      }} else {{
        updateHUD(FRAMES[maxIdx], true);
      }}
    }}
    requestAnimationFrame(tickLoop);
  }}
}})();
</script>
</body>
</html>"""

    components.html(html_code, height=total_component_height, scrolling=False)
