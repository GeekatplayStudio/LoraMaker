// 3D training views drawn from the trainer's own numbers (no decoration data):
//   "space"  - every optimizer step as a point: step × noise level × loss, with the mean-loss surface fitted through them
//   "layers" - how far each block of the network has moved (size of the LoRA weight change) as training proceeds
// Plain canvas with its own perspective projection, so the app stays free of third-party scripts.
const Telemetry3D = {
    canvas: null, ctx: null, mode: "space", data: { loss: [], layers: [], names: [], total: 0, running: false },
    yaw: -0.62, pitch: 0.36, zoom: 1, drag: null, hover: null, born: new Map(), lastLayerAt: 0, prevLayerRow: null, raf: 0, t0: performance.now(),
    still: window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches,

    turbo(x) {
        x = Math.min(1, Math.max(0, x));
        const r = 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
        const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
        const b = 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
        return [r, g, b].map(v => Math.round(255 * Math.min(1, Math.max(0, v))));
    },
    VIRIDIS: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]],
    viridis(x) {
        x = Math.min(1, Math.max(0, x)) * (this.VIRIDIS.length - 1);
        const i = Math.min(this.VIRIDIS.length - 2, Math.floor(x)), f = x - i, a = this.VIRIDIS[i], b = this.VIRIDIS[i + 1];
        return a.map((v, k) => Math.round(v + (b[k] - v) * f));
    },
    rgba(c, a) { return `rgba(${c[0]},${c[1]},${c[2]},${a})`; },

    attach(canvas) {
        if (!canvas || this.canvas === canvas) return;
        this.canvas = canvas; this.ctx = canvas.getContext("2d");
        canvas.addEventListener("pointerdown", e => { this.drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch }; canvas.setPointerCapture(e.pointerId); });
        canvas.addEventListener("pointermove", e => {
            const r = canvas.getBoundingClientRect();
            this.hover = { x: e.clientX - r.left, y: e.clientY - r.top };
            if (this.drag) { this.yaw = this.drag.yaw + (e.clientX - this.drag.x) * 0.008; this.pitch = Math.min(1.35, Math.max(-0.1, this.drag.pitch + (e.clientY - this.drag.y) * 0.006)); this.userTurned = true; }
        });
        const end = () => { this.drag = null; };
        canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
        canvas.addEventListener("pointerleave", () => { this.hover = null; });
        canvas.addEventListener("wheel", e => { e.preventDefault(); this.zoom = Math.min(2.2, Math.max(0.6, this.zoom * (e.deltaY < 0 ? 1.08 : 0.93))); }, { passive: false });
        canvas.addEventListener("dblclick", () => { this.yaw = -0.62; this.pitch = 0.36; this.zoom = 1; this.userTurned = false; });
        const loop = () => { this.raf = requestAnimationFrame(loop); if (canvas.offsetParent !== null && !document.hidden) this.draw(); };
        loop();
    },

    setMode(mode) { this.mode = mode; },

    /** Feed one status reply from /api/training/status. */
    update(status) {
        const now = performance.now();
        const loss = (status.loss_history || []).filter(p => Number.isFinite(p.loss));
        const known = this.data.loss.length ? this.data.loss[this.data.loss.length - 1].step : -1;
        if (loss.length && loss[loss.length - 1].step < known) this.born.clear();  // a new run started
        const first = this.born.size === 0 && loss.length > 40;                      // page opened on a run in progress: no entrance animation
        loss.forEach((p, i) => { if (!this.born.has(p.step)) this.born.set(p.step, first ? -1e9 : now + Math.min(400, (i % 12) * 30)); });
        const layers = status.layer_history || [];
        if (layers.length !== this.data.layers.length) { this.prevLayerRow = this.data.layers.length ? this.data.layers[this.data.layers.length - 1].norms : null; this.lastLayerAt = now; }
        this.data = { loss, layers, names: status.layer_names || this.data.names || [], total: status.total_steps || (loss.length ? loss[loss.length - 1].step : 0), running: status.status === "running" };
    },

    hasLayers() { return this.data.layers.length > 1 && this.data.names.length > 0; },

    // ---- camera
    project(p) {
        const cy = Math.cos(this.viewYaw), sy = Math.sin(this.viewYaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
        const x = p[0] * cy + p[2] * sy, z0 = -p[0] * sy + p[2] * cy;
        const y = p[1] * cp - z0 * sp, z = p[1] * sp + z0 * cp;
        const k = 3.4 / (4.4 - z);
        return [this.w / 2 + x * this.scale * k, this.h * 0.47 - y * this.scale * k, z, k];
    },
    line(a, b, style, width = 1) {
        const c = this.ctx, A = this.project(a), B = this.project(b);
        c.strokeStyle = style; c.lineWidth = width; c.beginPath(); c.moveTo(A[0], A[1]); c.lineTo(B[0], B[1]); c.stroke();
    },
    label(p, text, color = "#94a3b8", align = "center", size = 10) {
        const c = this.ctx, P = this.project(p);
        c.fillStyle = color; c.font = `${size}px JetBrains Mono, monospace`; c.textAlign = align; c.fillText(text, P[0], P[1]);
    },
    fmt(v) { const a = Math.abs(v); return a === 0 ? "0" : a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : a >= 0.01 ? v.toFixed(3) : v.toExponential(1); },

    box(xl, yl, zl, xt, yt, zt) {
        const g = "rgba(148,163,184,0.13)", e = "rgba(148,163,184,0.38)";
        for (let i = 0; i <= 4; i++) {
            const v = -1 + i * 0.5;
            this.line([v, -1, -1], [v, -1, 1], g); this.line([-1, -1, v], [1, -1, v], g);       // floor
            this.line([v, -1, -1], [v, 1, -1], g); this.line([-1, v, -1], [1, v, -1], g);       // back wall
            this.line([-1, v, -1], [-1, v, 1], g); this.line([-1, -1, v], [-1, 1, v], g);       // side wall
        }
        this.line([-1, -1, 1], [1, -1, 1], e, 1.2); this.line([1, -1, -1], [1, -1, 1], e, 1.2); this.line([-1, -1, -1], [-1, 1, -1], e, 1.2);
        xt.forEach(([v, t]) => this.label([v, -1.13, 1.08], t));
        zt.forEach(([v, t]) => this.label([1.12, -1.1, v], t, "#94a3b8", "left"));
        yt.forEach(([v, t]) => this.label([-1.08, v, -1.02], t, "#94a3b8", "right"));
        this.label([0, -1.3, 1.12], xl, "#cbd5e1", "center", 11);
        this.label([1.14, -1.27, 0], zl, "#cbd5e1", "left", 11);
        this.label([-1.1, 1.14, -1.02], yl, "#cbd5e1", "right", 11);
    },

    draw() {
        const cv = this.canvas, c = this.ctx, dpr = Math.min(2, window.devicePixelRatio || 1);
        const w = cv.clientWidth, h = cv.clientHeight;
        if (!w || !h) return;
        if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        this.w = w; this.h = h; this.scale = Math.min(w * 0.25, h * 0.34) * this.zoom;
        const now = performance.now();
        // a slow sweep keeps the depth readable; it stops as soon as the user turns the view
        this.viewYaw = this.yaw + (this.still || this.userTurned || this.drag ? 0 : 0.22 * Math.sin((now - this.t0) / 5200));
        const bg = c.createLinearGradient(0, 0, 0, h); bg.addColorStop(0, "#060912"); bg.addColorStop(1, "#0b1220");
        c.fillStyle = bg; c.fillRect(0, 0, w, h);
        this.tip = null;
        if (this.mode === "layers" && this.hasLayers()) this.drawLayers(now);
        else if (this.data.loss.length) this.drawSpace(now);
        else {
            this.box("step", "loss", "noise level", [], [], []);
            c.fillStyle = "#64748b"; c.font = "12px JetBrains Mono, monospace"; c.textAlign = "center";
            c.fillText("Waiting for the first training step…", w / 2, h / 2);
        }
        if (this.tip) {
            c.font = "11px JetBrains Mono, monospace"; c.textAlign = "left";
            const tw = Math.max(...this.tip.lines.map(l => c.measureText(l).width)) + 14, th = this.tip.lines.length * 15 + 8;
            const x = Math.min(w - tw - 4, this.tip.x + 12), y = Math.max(4, this.tip.y - th - 8);
            c.fillStyle = "rgba(15,23,42,0.94)"; c.strokeStyle = "rgba(148,163,184,0.5)"; c.lineWidth = 1; c.fillRect(x, y, tw, th); c.strokeRect(x, y, tw, th);
            c.fillStyle = "#e2e8f0"; this.tip.lines.forEach((l, i) => c.fillText(l, x + 7, y + 16 + i * 15));
        }
    },

    colorbar(map, lo, hi, title) {
        const c = this.ctx, x = this.w - 22, y0 = 44, hh = Math.min(150, this.h - 90);
        for (let i = 0; i < hh; i++) { c.fillStyle = this.rgba(map.call(this, 1 - i / hh), 1); c.fillRect(x, y0 + i, 9, 1.5); }
        c.fillStyle = "#94a3b8"; c.font = "10px JetBrains Mono, monospace"; c.textAlign = "right";
        c.fillText(this.fmt(hi), x - 4, y0 + 8); c.fillText(this.fmt(lo), x - 4, y0 + hh); c.fillText(title, x + 9, y0 - 8);
    },

    drawSpace(now) {
        const c = this.ctx, pts = this.data.loss, n = pts.length;
        const hasT = pts.some(p => p.t != null), hasG = pts.some(p => p.gn != null);
        const total = Math.max(this.data.total, pts[n - 1].step, 1);
        const sorted = pts.map(p => p.loss).sort((a, b) => a - b);
        const lo = sorted[0], hi = Math.max(sorted[Math.min(n - 1, Math.floor(n * 0.985))], lo + 1e-6);   // one spike must not flatten the rest
        const ema = []; let e = pts[0].loss; pts.forEach(p => { e = 0.9 * e + 0.1 * p.loss; ema.push(e); });
        const resid = pts.map((p, i) => p.loss - ema[i]), rmax = Math.max(1e-9, ...resid.map(Math.abs));
        const gmax = hasG ? Math.max(1e-9, ...pts.map(p => p.gn || 0)) : 1;
        // diffusion loss spans orders of magnitude between noise levels: a log axis keeps the low end readable
        const logS = lo > 0 && hi / lo > 20, T = v => logS ? Math.log10(Math.max(v, lo)) : v, tlo = T(lo), thi = T(hi);
        const N = v => Math.min(1, Math.max(0, (T(v) - tlo) / (thi - tlo)));
        const X = s => -1 + 2 * s / total, Y = v => -1 + 2 * N(v);
        const Z = (p, i) => hasT ? -1 + 2 * Math.min(1, p.t / 1000) : resid[i] / rmax;
        const tick = (a, b, f) => [0, 0.5, 1].map(k => [-1 + 2 * k, f(a + (b - a) * k)]);
        this.box("optimizer step", logS ? "loss (log scale)" : "loss", hasT ? "noise level (timestep)" : "distance from trend",
                 tick(0, total, v => String(Math.round(v))), [0, 0.5, 1].map(k => [-1 + 2 * k, this.fmt(logS ? Math.pow(10, tlo + (thi - tlo) * k) : lo + (hi - lo) * k)]), hasT ? tick(0, 1000, v => String(Math.round(v))) : tick(-rmax, rmax, v => this.fmt(v)));

        // mean-loss surface: where in (time × noise level) the model is still wrong
        if (hasT && n >= 24) {
            const nx = Math.min(14, Math.max(4, Math.floor(n / 14))), nz = 8, sum = [], cnt = [];
            for (let i = 0; i < nx * nz; i++) { sum.push(0); cnt.push(0); }
            pts.forEach(p => { const i = Math.min(nx - 1, Math.floor(nx * (p.step - 1) / Math.max(1, pts[n - 1].step))), j = Math.min(nz - 1, Math.floor(nz * (p.t || 0) / 1000)); sum[i * nz + j] += p.loss; cnt[i * nz + j]++; });
            const xr = X(pts[n - 1].step), node = (i, j) => cnt[i * nz + j] ? [-1 + (xr + 1) * (i + 0.5) / nx, Y(sum[i * nz + j] / cnt[i * nz + j]), -1 + 2 * (j + 0.5) / nz] : null;
            const quads = [];
            for (let i = 0; i < nx - 1; i++) for (let j = 0; j < nz - 1; j++) {
                const q = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)];
                if (q.every(Boolean)) { const P = q.map(v => this.project(v)); quads.push({ P, z: (P[0][2] + P[1][2] + P[2][2] + P[3][2]) / 4, v: 0.08 + 0.92 * ((q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 8 + 0.5) }); }
            }
            quads.sort((a, b) => a.z - b.z).forEach(q => {
                c.beginPath(); q.P.forEach((p, k) => k ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); c.closePath();
                const col = this.turbo(q.v); c.fillStyle = this.rgba(col, 0.2); c.fill(); c.strokeStyle = this.rgba(col, 0.55); c.lineWidth = 0.8; c.stroke();
            });
        }

        // trend on the back wall, and its trace on the floor
        c.lineWidth = 2; c.lineJoin = "round";
        for (let i = 1; i < n; i++) this.line([X(pts[i - 1].step), Y(ema[i - 1]), -1], [X(pts[i].step), Y(ema[i]), -1], this.rgba(this.turbo(0.08 + 0.92 * N(ema[i])), 0.95), 2);
        if (pts.some(p => p.lr != null)) {   // learning-rate schedule on the side of the floor
            const lmax = Math.max(1e-12, ...pts.map(p => p.lr || 0));
            for (let i = 1; i < n; i++) this.line([X(pts[i - 1].step), -1, 1 - 0.35 * (pts[i - 1].lr || 0) / lmax], [X(pts[i].step), -1, 1 - 0.35 * (pts[i].lr || 0) / lmax], "rgba(167,139,250,0.85)", 1.4);
            this.label([X(pts[n - 1].step), -1, 0.6], "learning rate", "#a78bfa", "left");
        }

        // the steps themselves, far ones first
        const proj = pts.map((p, i) => {
            const age = now - (this.born.get(p.step) ?? -1e9), a = this.still ? 1 : Math.min(1, Math.max(0, age / 520)), ease = 1 - Math.pow(1 - a, 3);
            const y = Y(p.loss);
            return { p, i, a, P: this.project([X(p.step), y + (1 - ease) * (1.15 - y), Z(p, i)]), F: this.project([X(p.step), -1, Z(p, i)]), v: 0.08 + 0.92 * N(p.loss) };
        }).filter(o => o.a > 0).sort((a, b) => a.P[2] - b.P[2]);
        let best = null;
        proj.forEach(o => {
            const col = this.turbo(o.v), depth = 0.6 + 0.4 * Math.min(1, Math.max(0, (o.P[2] + 1.5) / 3));
            const r = (2 + (hasG ? 2.6 * Math.sqrt((o.p.gn || 0) / gmax) : 1)) * o.P[3] * (0.8 + 0.4 * this.zoom);
            if (o.i >= n - 28) { c.strokeStyle = this.rgba(col, 0.22 * o.a); c.lineWidth = 1; c.beginPath(); c.moveTo(o.P[0], o.P[1]); c.lineTo(o.F[0], o.F[1]); c.stroke(); }
            c.fillStyle = this.rgba(col, depth * o.a); c.beginPath(); c.arc(o.P[0], o.P[1], r, 0, 6.2832); c.fill();
            if (this.hover) { const d = Math.hypot(o.P[0] - this.hover.x, o.P[1] - this.hover.y); if (d < 9 && (!best || d < best.d)) best = { d, o }; }
        });
        const last = proj.find(o => o.i === n - 1);
        if (last && this.data.running) {   // where training is right now
            const ph = this.still ? 0.5 : ((now - this.t0) % 1400) / 1400;
            c.strokeStyle = `rgba(255,255,255,${0.9 * (1 - ph)})`; c.lineWidth = 1.5; c.beginPath(); c.arc(last.P[0], last.P[1], 4 + 13 * ph, 0, 6.2832); c.stroke();
        }
        if (best) {
            const p = best.o.p; c.strokeStyle = "#fff"; c.lineWidth = 1.5; c.beginPath(); c.arc(best.o.P[0], best.o.P[1], 6, 0, 6.2832); c.stroke();
            this.tip = { x: best.o.P[0], y: best.o.P[1], lines: [`step ${p.step}`, `loss ${this.fmt(p.loss)}`].concat(p.t != null ? [`noise level ${Math.round(p.t)}`] : [], p.gn != null ? [`gradient ${this.fmt(p.gn)}`] : [], p.lr != null ? [`lr ${p.lr.toExponential(2)}`] : []) };
        }
        this.colorbar(this.turbo, lo, hi, "loss");
        c.fillStyle = "#94a3b8"; c.font = "10px JetBrains Mono, monospace"; c.textAlign = "left";
        c.fillText(`${n} steps shown · trend ${this.fmt(ema[n - 1])}${hasG ? " · point size = gradient size" : ""}${hasT ? " · mesh = mean loss" : ""}`, 10, 16);
    },

    drawLayers(now) {
        const all = this.data.layers, every = Math.ceil(all.length / 40);   // enough rows to read the shape, few enough to see the mesh
        const c = this.ctx, rows = all.filter((_, i) => i % every === 0 || i === all.length - 1), names = this.data.names, nl = names.length, nr = rows.length;
        const grow = this.still ? 1 : Math.min(1, (now - this.lastLayerAt) / 700), prev = this.prevLayerRow;
        const val = (r, l) => (r === nr - 1 && prev && grow < 1) ? prev[l] + (rows[r].norms[l] - prev[l]) * (1 - Math.pow(1 - grow, 3)) : rows[r].norms[l];
        let hi = 1e-9; rows.forEach(r => r.norms.forEach(v => { if (v > hi) hi = v; }));
        const total = Math.max(this.data.total, rows[nr - 1].step, 1);
        const X = l => -1 + 2 * (l + 0.5) / nl, Z = r => -1 + 2 * rows[r].step / total, Y = v => -1 + 2 * v / hi;
        const blocks = []; names.forEach((nm, l) => { const b = nm.split(" ")[0]; if (!blocks.length || blocks[blocks.length - 1][1] !== b) blocks.push([X(l), b]); });
        this.box("network block (input → output)", "weight change ‖ΔW‖", "optimizer step", blocks, [0, 0.5, 1].map(k => [-1 + 2 * k, this.fmt(hi * k)]), [0, 0.5, 1].map(k => [-1 + 2 * k, String(Math.round(total * k))]));
        const quads = [];
        for (let r = 0; r < nr - 1; r++) for (let l = 0; l < nl - 1; l++) {
            const q = [[X(l), Y(val(r, l)), Z(r)], [X(l + 1), Y(val(r, l + 1)), Z(r)], [X(l + 1), Y(val(r + 1, l + 1)), Z(r + 1)], [X(l), Y(val(r + 1, l)), Z(r + 1)]];
            const P = q.map(v => this.project(v));
            quads.push({ P, z: (P[0][2] + P[1][2] + P[2][2] + P[3][2]) / 4, v: (val(r, l) + val(r, l + 1) + val(r + 1, l + 1) + val(r + 1, l)) / (4 * hi) });
        }
        quads.sort((a, b) => a.z - b.z).forEach(q => {
            c.beginPath(); q.P.forEach((p, k) => k ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); c.closePath();
            const col = this.viridis(q.v); c.fillStyle = this.rgba(col, 0.78); c.fill(); c.strokeStyle = "rgba(6,9,18,0.55)"; c.lineWidth = 0.6; c.stroke();
        });
        // the newest measurement as a bright ridge with a stem per block
        let best = null;
        for (let l = 0; l < nl; l++) {
            const v = val(nr - 1, l), top = [X(l), Y(v), Z(nr - 1)], P = this.project(top);
            if (l) this.line([X(l - 1), Y(val(nr - 1, l - 1)), Z(nr - 1)], top, "rgba(255,255,255,0.9)", 1.8);
            c.fillStyle = this.rgba(this.viridis(v / hi), 1); c.beginPath(); c.arc(P[0], P[1], 3.2, 0, 6.2832); c.fill(); c.strokeStyle = "#fff"; c.lineWidth = 0.8; c.stroke();
            if (this.hover) { const d = Math.hypot(P[0] - this.hover.x, P[1] - this.hover.y); if (d < 10 && (!best || d < best.d)) best = { d, P, l }; }
        }
        if (best) this.tip = { x: best.P[0], y: best.P[1], lines: [names[best.l], `‖ΔW‖ ${this.fmt(rows[nr - 1].norms[best.l])}`, `at step ${rows[nr - 1].step}`] };
        this.colorbar(this.viridis, 0, hi, "‖ΔW‖");
        const top = rows[nr - 1].norms.map((v, l) => [v, names[l]]).sort((a, b) => b[0] - a[0])[0];
        c.fillStyle = "#94a3b8"; c.font = "10px JetBrains Mono, monospace"; c.textAlign = "left";
        c.fillText(`${all.length} measurements · most changed: ${top[1]} (${this.fmt(top[0])})`, 10, 16);
    },
};
window.Telemetry3D = Telemetry3D;
