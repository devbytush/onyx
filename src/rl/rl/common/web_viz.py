"""Enhanced zero-dependency live browser visualizer for the Onyx RL arena.

Subscribes to /arena/state, /lidar/scan, and /cmd_vel and serves a polished
real-time dashboard on http://localhost:8080 — works smoothly even when
WSLg/OpenGL windows fail to render in Gazebo or RViz2.

Run:
    ros2 run rl web_viz
"""

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Onyx RL Arena — Live Dashboard</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #111827;
    --card: #161f31;
    --border: #243047;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #22c55e;
    --orange: #fb923c;
    --red: #f87171;
    --yellow: #fbbf24;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    display: flex;
    height: 100vh;
    overflow: hidden;
  }
  .stage {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 16px;
    gap: 10px;
    position: relative;
  }
  .topbar {
    width: 100%;
    max-width: 780px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
    color: var(--muted);
  }
  .title-wrap { display: flex; align-items: center; gap: 10px; }
  .pulse {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--yellow);
    box-shadow: 0 0 0 0 rgba(251,191,36,0.6);
    animation: pulse 1.8s infinite;
  }
  .pulse.live { background: var(--green); box-shadow: 0 0 0 0 rgba(34,197,94,0.6); }
  .pulse.err { background: var(--red); animation: none; }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(34,197,94,0.55); }
    70% { box-shadow: 0 0 0 8px rgba(34,197,94,0); }
    100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
  }
  .toggles { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .chip {
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    cursor: pointer;
    user-select: none;
    transition: all 0.15s;
  }
  .chip.active { border-color: var(--accent); color: #bae6fd; background: rgba(56,189,248,0.12); }
  .chip:hover { border-color: #4b6188; }
  canvas#arena {
    background: #0f1623;
    border: 1px solid var(--border);
    border-radius: 14px;
    max-width: 100%;
    max-height: calc(100vh - 76px);
    box-shadow: 0 18px 50px rgba(0,0,0,0.55);
  }
  .sidebar {
    width: 340px;
    padding: 16px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 11px;
    overflow-y: auto;
  }
  h1 { font-size: 17px; margin: 0; font-weight: 700; letter-spacing: 0.2px; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
  }
  .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi .v { font-size: 18px; font-weight: 700; margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 12.5px;
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; color: var(--muted); margin-bottom: 6px;
    text-transform: uppercase; letter-spacing: 0.4px;
  }
  .row { display: flex; justify-content: space-between; padding: 2.5px 0; }
  .label { color: var(--muted); }
  .val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .badge {
    padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.4px;
  }
  .ok { background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
  .warn { background: rgba(251,191,36,0.14); color: #fcd34d; border: 1px solid rgba(251,191,36,0.3); }
  .bad { background: rgba(248,113,113,0.16); color: #fca5a5; border: 1px solid rgba(248,113,113,0.35); }
  canvas.spark {
    width: 100%; height: 64px; display: block;
    background: #0d131f; border-radius: 6px; border: 1px solid #1e293d;
  }
  .legend { display: flex; flex-wrap: wrap; gap: 7px 12px; font-size: 11.5px; color: #b7c2d6; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
  <div class="stage">
    <div class="topbar">
      <div class="title-wrap">
        <span id="pulse" class="pulse"></span>
        <strong style="color:#e6edf7">Onyx RL Arena</strong>
        <span id="connText">Connecting…</span>
      </div>
      <div class="toggles">
        <span class="chip active" data-toggle="rays">LiDAR Rays</span>
        <span class="chip active" data-toggle="trail">Trail</span>
        <span class="chip active" data-toggle="goalLine">Goal Line</span>
        <span class="chip active" data-toggle="safetyRing">Radius Ring</span>
        <span class="chip" id="clearBtn">Clear Trail</span>
      </div>
    </div>
    <canvas id="arena" width="760" height="760"></canvas>
  </div>

  <div class="sidebar">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;">
      <div>
        <h1>ACR-TD3 Telemetry</h1>
        <div class="sub">Real-time arena &amp; smoothness monitor</div>
      </div>
      <span id="phase" class="badge warn">waiting</span>
    </div>

    <div class="grid2">
      <div class="kpi"><div class="k">Goal Dist</div><div id="dist" class="v">—</div></div>
      <div class="kpi"><div class="k">Success Rate</div><div id="sr" class="v">—</div></div>
      <div class="kpi"><div class="k">Cmd v (m/s)</div><div id="cmdv" class="v" style="color:#38bdf8">—</div></div>
      <div class="kpi"><div class="k">Cmd ω (rad/s)</div><div id="cmdw" class="v" style="color:#c084fc">—</div></div>
    </div>

    <div class="card">
      <div class="card-head"><span>Control Velocity</span><span class="val" style="color:#38bdf8">v</span> / <span class="val" style="color:#c084fc">ω</span></div>
      <canvas id="velChart" class="spark" width="300" height="64"></canvas>
    </div>

    <div class="card">
      <div class="card-head"><span>Action Jerk |Δa|</span><span id="jerk" class="val" style="color:#fbbf24">0.000</span></div>
      <canvas id="jerkChart" class="spark" width="300" height="64"></canvas>
    </div>

    <div class="card">
      <div class="card-head"><span>Distance to Goal (m)</span><span id="minDist" class="val">min scan: —</span></div>
      <canvas id="distChart" class="spark" width="300" height="64"></canvas>
    </div>

    <div class="card">
      <div class="card-head"><span>Session Summary</span></div>
      <div class="row"><span class="label">Episodes (goals / cols)</span><span id="eps" class="val">0 (0 / 0)</span></div>
      <div class="row"><span class="label">Active cones</span><span id="obs" class="val">—</span></div>
      <div class="row"><span class="label">Pose (x, y, yaw)</span><span id="pose" class="val">—</span></div>
      <div class="row"><span class="label">Collision / Goal</span><span id="flags" class="val">—</span></div>
      <div class="row"><span class="label">Avg session jerk</span><span id="avgJerk" class="val">—</span></div>
    </div>

    <div class="card legend">
      <span><span class="dot" style="background:#38bdf8"></span>Onyx</span>
      <span><span class="dot" style="background:#fb923c"></span>Cone</span>
      <span><span class="dot" style="background:#22c55e"></span>Goal</span>
      <span><span class="dot" style="background:#f87171"></span>LiDAR</span>
      <span><span class="dot" style="background:#60a5fa"></span>Slow</span>
      <span><span class="dot" style="background:#34d399"></span>Fast</span>
    </div>
  </div>

<script>
const canvas = document.getElementById('arena');
const ctx = canvas.getContext('2d');
const velCtx = document.getElementById('velChart').getContext('2d');
const jerkCtx = document.getElementById('jerkChart').getContext('2d');
const distCtx = document.getElementById('distChart').getContext('2d');

const WORLD_HALF = 12.4;
const HIST_LEN = 90;
const opts = { rays: true, trail: true, goalLine: true, safetyRing: true };

let trail = [];
let velHistV = [], velHistW = [], jerkHist = [], distHist = [];
let lastGoalKey = '';
let epCount = 0, epGoals = 0, epCols = 0, epCountedForKey = false;
let jerkSum = 0, jerkSamples = 0;

document.querySelectorAll('.chip[data-toggle]').forEach(el => {
  el.addEventListener('click', () => {
    const k = el.dataset.toggle;
    opts[k] = !opts[k];
    el.classList.toggle('active', opts[k]);
  });
});
document.getElementById('clearBtn').addEventListener('click', () => { trail = []; });

function w2c(x, y) {
  const s = canvas.width / (2 * WORLD_HALF);
  return [canvas.width / 2 + x * s, canvas.height / 2 - y * s];
}

function drawSpark(c, seriesList, minVal, maxVal) {
  const w = c.canvas.width, h = c.canvas.height;
  c.clearRect(0, 0, w, h);
  c.strokeStyle = '#1b2638';
  c.lineWidth = 1;
  const zeroY = h - ((0 - minVal) / Math.max(maxVal - minVal, 1e-6)) * (h - 8) - 4;
  if (zeroY >= 0 && zeroY <= h) {
    c.beginPath(); c.moveTo(0, zeroY); c.lineTo(w, zeroY); c.stroke();
  }
  for (const { data, color, fill } of seriesList) {
    if (data.length < 2) continue;
    c.beginPath();
    for (let i = 0; i < data.length; i++) {
      const px = (i / (HIST_LEN - 1)) * w;
      const norm = Math.max(0, Math.min(1, (data[i] - minVal) / Math.max(maxVal - minVal, 1e-6)));
      const py = h - 4 - norm * (h - 8);
      if (i === 0) c.moveTo(px, py); else c.lineTo(px, py);
    }
    c.strokeStyle = color;
    c.lineWidth = 1.8;
    c.stroke();
    if (fill) {
      c.lineTo(((data.length - 1) / (HIST_LEN - 1)) * w, h);
      c.lineTo(0, h);
      c.closePath();
      c.fillStyle = fill;
      c.fill();
    }
  }
}

function drawArenaBase() {
  const s = canvas.width / (2 * WORLD_HALF);
  ctx.fillStyle = '#0f1623';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Grid
  for (let m = -12; m <= 12; m += 2) {
    ctx.strokeStyle = m === 0 ? '#26344b' : '#182235';
    ctx.lineWidth = m === 0 ? 1.5 : 1;
    const [x0, y0] = w2c(m, -12), [x1, y1] = w2c(m, 12);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    const [ax0, ay0] = w2c(-12, m), [ax1, ay1] = w2c(12, m);
    ctx.beginPath(); ctx.moveTo(ax0, ay0); ctx.lineTo(ax1, ay1); ctx.stroke();
  }

  // Axis ticks
  ctx.fillStyle = '#4f6280';
  ctx.font = '10px ui-monospace, monospace';
  ctx.textAlign = 'center';
  for (let m = -12; m <= 12; m += 4) {
    const [tx, ty] = w2c(m, -12.15);
    ctx.fillText(m + 'm', tx, ty + 9);
  }

  // Walls (+/-12 m)
  const [wx0, wy0] = w2c(-12, 12);
  ctx.strokeStyle = '#64748b';
  ctx.lineWidth = 5;
  ctx.strokeRect(wx0, wy0, 24 * s, 24 * s);
}

function drawRobot(robot, isCol) {
  const s = canvas.width / (2 * WORLD_HALF);
  const [rx, ry] = w2c(robot.x, robot.y);

  if (opts.safetyRing) {
    ctx.beginPath();
    ctx.arc(rx, ry, 1.05 * s, 0, Math.PI * 2);
    ctx.fillStyle = isCol ? 'rgba(248,113,113,0.18)' : 'rgba(56,189,248,0.08)';
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = isCol ? '#f87171' : 'rgba(56,189,248,0.55)';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.save();
  ctx.translate(rx, ry);
  ctx.rotate(-robot.yaw);

  // Chassis
  const bw = 1.35 * s, bh = 0.85 * s;
  ctx.fillStyle = isCol ? '#7f1d1d' : '#1e3a5f';
  ctx.strokeStyle = isCol ? '#f87171' : '#38bdf8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(-bw / 2, -bh / 2, bw, bh, 6);
  ctx.fill();
  ctx.stroke();

  // 4 wheels
  ctx.fillStyle = '#0b0f17';
  const ww = 0.36 * s, wh = 0.14 * s;
  for (const wx of [-0.42 * s, 0.42 * s]) {
    for (const wy of [-0.50 * s, 0.50 * s]) {
      ctx.fillRect(wx - ww / 2, wy - wh / 2, ww, wh);
    }
  }

  // Heading nose arrow
  ctx.beginPath();
  ctx.moveTo(0.1 * s, 0);
  ctx.lineTo(0.88 * s, 0);
  ctx.strokeStyle = '#e0f2fe';
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(0.95 * s, 0);
  ctx.lineTo(0.65 * s, -0.18 * s);
  ctx.lineTo(0.65 * s, 0.18 * s);
  ctx.closePath();
  ctx.fillStyle = '#e0f2fe';
  ctx.fill();

  ctx.restore();
}

function render(data) {
  drawArenaBase();
  const s = canvas.width / (2 * WORLD_HALF);
  const st = data.arena;
  const pulse = document.getElementById('pulse');
  const connText = document.getElementById('connText');

  if (!st) {
    pulse.className = 'pulse';
    connText.textContent = 'Waiting for /arena/state…';
    ctx.fillStyle = '#64748b';
    ctx.font = '15px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('Start Gazebo simulation to stream live arena telemetry', canvas.width / 2, canvas.height / 2);
    return;
  }

  pulse.className = st.phase === 'error' ? 'pulse err' : 'pulse live';
  connText.textContent = `Connected • ${data.hz.toFixed(1)} Hz`;

  const scenario = st.scenario || {};
  const goal = scenario.goal;
  const obstacles = scenario.obstacles || [];
  const robot = st.robot_world;
  const vNow = data.cmd ? data.cmd[0] : 0;
  const wNow = data.cmd ? data.cmd[1] : 0;

  const goalKey = goal ? `${goal.x.toFixed(2)},${goal.y.toFixed(2)},${obstacles.length}` : '';
  if (goalKey !== lastGoalKey) {
    trail = [];
    distHist = [];
    lastGoalKey = goalKey;
    epCountedForKey = false;
  }

  if (!epCountedForKey && (st.goal_reached === true || st.collision === true)) {
    epCount++;
    if (st.goal_reached) epGoals++;
    if (st.collision) epCols++;
    epCountedForKey = true;
  }

  // Push sparkline histories
  if (st.phase === 'ready') {
    velHistV.push(vNow); velHistW.push(wNow);
    jerkHist.push(data.jerk || 0);
    if (st.distance_to_goal != null) distHist.push(st.distance_to_goal);
    if (velHistV.length > HIST_LEN) { velHistV.shift(); velHistW.shift(); }
    if (jerkHist.length > HIST_LEN) jerkHist.shift();
    if (distHist.length > HIST_LEN) distHist.shift();
    jerkSum += (data.jerk || 0); jerkSamples++;
  }

  // Cones
  for (const o of obstacles) {
    const [ox, oy] = w2c(o.x, o.y);
    const half = 0.22 * s;
    ctx.fillStyle = 'rgba(251,146,60,0.20)';
    ctx.beginPath();
    ctx.arc(ox, oy, 0.36 * s, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = 'rgba(251,146,60,0.38)';
    ctx.strokeStyle = '#fb923c';
    ctx.lineWidth = 2;
    ctx.fillRect(ox - half, oy - half, 2 * half, 2 * half);
    ctx.strokeRect(ox - half, oy - half, 2 * half, 2 * half);

    ctx.beginPath();
    ctx.arc(ox, oy, 3, 0, Math.PI * 2);
    ctx.fillStyle = '#fff7ed';
    ctx.fill();
  }

  // Goal marker
  if (goal) {
    const [gx, gy] = w2c(goal.x, goal.y);
    ctx.beginPath();
    ctx.arc(gx, gy, 0.55 * s, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(34,197,94,0.18)';
    ctx.fill();
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2.2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(gx, gy, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = '#4ade80';
    ctx.fill();
  }

  if (robot) {
    // LiDAR rays + hits
    if (opts.rays && data.lidar_pts && data.lidar_pts.length) {
      const [rx, ry] = w2c(robot.x, robot.y);
      ctx.strokeStyle = 'rgba(248,113,113,0.13)';
      ctx.lineWidth = 1;
      for (const [lx, ly] of data.lidar_pts) {
        const [px, py] = w2c(lx, ly);
        ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(px, py); ctx.stroke();
      }
      ctx.fillStyle = '#f87171';
      for (const [lx, ly] of data.lidar_pts) {
        const [px, py] = w2c(lx, ly);
        ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Goal sightline
    if (opts.goalLine && goal) {
      const [rx, ry] = w2c(robot.x, robot.y);
      const [gx, gy] = w2c(goal.x, goal.y);
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = 'rgba(74,222,128,0.45)';
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(gx, gy); ctx.stroke();
      ctx.setLineDash([]);
    }

    // Speed-colored trail
    trail.push([robot.x, robot.y, Math.abs(vNow)]);
    if (trail.length > 500) trail.shift();
    if (opts.trail && trail.length > 1) {
      ctx.lineWidth = 2.6;
      ctx.lineCap = 'round';
      for (let i = 1; i < trail.length; i++) {
        const [x0, y0] = w2c(trail[i - 1][0], trail[i - 1][1]);
        const [x1, y1] = w2c(trail[i][0], trail[i][1]);
        const spd = Math.min(1, trail[i][2] / 0.8);
        const alpha = 0.25 + 0.65 * (i / trail.length);
        const r = Math.round(96 - 44 * spd);
        const g = Math.round(165 + 46 * spd);
        const b = Math.round(250 - 97 * spd);
        ctx.strokeStyle = `rgba(${r},${g},${b},${alpha.toFixed(2)})`;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }

    drawRobot(robot, !!st.collision);
  }

  // Sidebar KPIs
  const phaseEl = document.getElementById('phase');
  phaseEl.textContent = st.phase || 'unknown';
  phaseEl.className = 'badge ' + (st.phase === 'ready' ? 'ok' : st.phase === 'error' ? 'bad' : 'warn');
  document.getElementById('dist').textContent = st.distance_to_goal != null ? st.distance_to_goal.toFixed(2) + ' m' : '—';
  document.getElementById('sr').textContent = epCount ? `${Math.round(100 * epGoals / epCount)}%` : '—';
  document.getElementById('cmdv').textContent = vNow.toFixed(3);
  document.getElementById('cmdw').textContent = wNow.toFixed(3);
  document.getElementById('jerk').textContent = (data.jerk || 0).toFixed(3);
  document.getElementById('minDist').textContent = data.min_scan != null ? `min scan: ${data.min_scan.toFixed(2)}m` : 'min scan: —';
  document.getElementById('eps').textContent = `${epCount} (${epGoals} / ${epCols})`;
  document.getElementById('obs').textContent = obstacles.length;
  document.getElementById('pose').textContent = robot ? `${robot.x.toFixed(1)}, ${robot.y.toFixed(1)}, ${(robot.yaw * 180 / Math.PI).toFixed(0)}°` : '—';
  document.getElementById('flags').textContent = `${st.collision ?? '—'} / ${st.goal_reached ?? '—'}`;
  document.getElementById('avgJerk').textContent = jerkSamples ? (jerkSum / jerkSamples).toFixed(4) : '—';

  drawSpark(velCtx, [
    { data: velHistV, color: '#38bdf8' },
    { data: velHistW, color: '#c084fc' },
  ], -1.0, 1.0);
  drawSpark(jerkCtx, [
    { data: jerkHist, color: '#fbbf24', fill: 'rgba(251,191,36,0.14)' },
  ], 0.0, 0.35);
  const maxD = Math.max(10, ...distHist, 1);
  drawSpark(distCtx, [
    { data: distHist, color: '#4ade80', fill: 'rgba(74,222,128,0.12)' },
  ], 0.0, maxD);
}

async function tick() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    const data = await res.json();
    render(data);
  } catch (e) {
    document.getElementById('pulse').className = 'pulse err';
    document.getElementById('connText').textContent = 'Disconnected';
  }
  setTimeout(tick, 80);
}
tick();
</script>
</body>
</html>
"""


class WebVizNode(Node):
    def __init__(self):
        super().__init__('onyx_web_viz')
        self._lock = threading.Lock()
        self.arena_state = None
        self.lidar_pts = []
        self.min_scan = None
        self.cmd = [0.0, 0.0]
        self.jerk = 0.0
        self._last_state_ts = None
        self._hz = 0.0

        self.create_subscription(String, '/arena/state', self._state_cb, 10)
        self.create_subscription(LaserScan, '/lidar/scan', self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel', self._cmd_cb, 10)

    def _state_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        now = time.monotonic()
        with self._lock:
            if self._last_state_ts is not None:
                dt = max(now - self._last_state_ts, 1e-3)
                inst_hz = 1.0 / dt
                self._hz = 0.8 * self._hz + 0.2 * inst_hz if self._hz > 0 else inst_hz
            self._last_state_ts = now
            self.arena_state = data

    def _cmd_cb(self, msg: Twist) -> None:
        new_cmd = [float(msg.linear.x), float(msg.angular.z)]
        with self._lock:
            dv = new_cmd[0] - self.cmd[0]
            dw = new_cmd[1] - self.cmd[1]
            self.jerk = math.hypot(dv, dw)
            self.cmd = new_cmd

    def _scan_cb(self, msg: LaserScan) -> None:
        with self._lock:
            st = self.arena_state
        if not st or not st.get('robot_world'):
            return
        robot = st['robot_world']
        rx, ry, yaw = float(robot['x']), float(robot['y']), float(robot['yaw'])

        ranges = np.asarray(msg.ranges, dtype=np.float32)
        valid = ranges[np.isfinite(ranges) & (ranges >= 0.45) & (ranges < msg.range_max)]
        min_scan = float(valid.min()) if valid.size else float(msg.range_max)

        step = max(1, len(ranges) // 100)
        pts = []
        for i in range(0, len(ranges), step):
            r = float(ranges[i])
            if not math.isfinite(r) or r < 0.45 or r >= msg.range_max * 0.99:
                continue
            angle = yaw + msg.angle_min + i * msg.angle_increment
            pts.append([round(rx + r * math.cos(angle), 2), round(ry + r * math.sin(angle), 2)])

        with self._lock:
            self.lidar_pts = pts
            self.min_scan = min_scan

    def snapshot(self) -> dict:
        with self._lock:
            return {
                'arena': self.arena_state,
                'lidar_pts': self.lidar_pts,
                'min_scan': self.min_scan,
                'cmd': self.cmd,
                'jerk': self.jerk,
                'hz': self._hz,
                'ts': time.time(),
            }


def main(args=None):
    rclpy.init(args=args)
    node = WebVizNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith('/api/state'):
                body = json.dumps(node.snapshot()).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
                return
            body = HTML_PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(('0.0.0.0', 8080), Handler)
    node.get_logger().info('Live arena dashboard ready at http://localhost:8080')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
