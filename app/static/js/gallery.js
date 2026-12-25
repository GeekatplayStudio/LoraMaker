// Dataset gallery: image cards, caption editing, batch captioning with progress, audit, export
const Gallery = {
    gridEl: null,
    captionPoll: null,
    currentJobId: null,

    init() {
        this.gridEl = document.getElementById("keyframes-grid");
        document.getElementById("btn-refresh-gallery")?.addEventListener("click", () => this.refresh());
        document.getElementById("btn-batch-caption")?.addEventListener("click", () => this.batchCaption(false));
        document.getElementById("btn-batch-recaption")?.addEventListener("click", () => {
            if (confirm("Re-caption every image and overwrite the existing captions?")) this.batchCaption(true);
        });
        document.getElementById("btn-caption-cancel")?.addEventListener("click", () => this.cancelBatch());
        document.getElementById("btn-caption-copylog")?.addEventListener("click", () => this.copyCaptionLog());
        document.getElementById("btn-caption-close")?.addEventListener("click", () => { const b = document.getElementById("caption-progress"); if (b) b.style.display = "none"; });
        document.getElementById("btn-dataset-audit")?.addEventListener("click", () => this.audit());
        document.getElementById("btn-export-kohya")?.addEventListener("click", () => this.exportKohya());
        document.getElementById("btn-export-comfyui")?.addEventListener("click", () => this.exportComfyUI());
    },

    async refresh() {
        if (!AppState.projectDir) return;
        try {
            const res = await fetch(`/api/datasets/frames?project_dir=${encodeURIComponent(AppState.projectDir)}`);
            const data = await res.json();
            const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
            set("stat-total-frames", data.total_count);
            set("stat-captioned-frames", data.captioned_count);
            set("stat-uncaptioned-frames", data.uncaptioned_count);
            set("stat-completion-pct", `${data.completion_percentage}%`);
            this.renderFrames(data.frames);
            // resume a running caption job for this project, if any
            const st = await fetch(`/api/captions/batch/status?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json()).catch(() => null);
            if (st && st.status === "running" && !this.captionPoll) this.watchBatch(st.id);
        } catch (e) {
            console.warn("Could not refresh gallery:", e);
        }
    },

    renderFrames(frames) {
        if (!this.gridEl) return;
        if (!frames || frames.length === 0) {
            this.gridEl.innerHTML = `
                <div style="grid-column: 1 / -1; padding: 60px; text-align: center; color: var(--text-dim);" class="glass-panel">
                    <p style="font-size: 2.2rem; margin-bottom: 12px;"></p>
                    <h3>No images yet</h3>
                    <p style="margin-top: 6px; font-size: 0.9rem;">Go to <strong>Video & Frames</strong>: load a video and auto-extract frames, cut frames by hand, or import an image folder.</p>
                </div>`;
            return;
        }
        this.gridEl.innerHTML = "";
        frames.forEach(f => {
            const card = document.createElement("div");
            card.className = "keyframe-card glass-panel";
            const imgSrc = `/api/datasets/image?image_path=${encodeURIComponent(f.file_path)}&t=${Date.parse(f.modified_at) || 0}`;
            const enc = encodeURIComponent(f.file_path);
            const safeId = f.file_name.replace(/[^a-zA-Z0-9]/g, "_");
            card.innerHTML = `
                <div class="keyframe-thumb"><img src="${imgSrc}" alt="${f.file_name}" loading="lazy" /></div>
                <div class="keyframe-meta">
                    <span class="mono" style="color: #38bdf8; font-weight: 500;">${f.file_name}</span>
                    <span class="mono">${f.width}×${f.height}</span>
                </div>
                <div class="form-group">
                    <label class="form-label" style="display: flex; justify-content: space-between;">
                        <span>Caption (.txt)</span>
                        <span style="color: ${f.has_caption ? 'var(--emerald-accent)' : 'var(--amber-primary)'}; font-size: 0.75rem;">${f.has_caption ? '● captioned' : '○ missing'}</span>
                    </label>
                    <textarea class="form-textarea caption-editor-area" id="caption-txt-${safeId}">${(f.caption || "").replace(/</g, "&lt;")}</textarea>
                </div>
                <div class="card-actions">
                    <div style="display: flex; gap: 8px;">
                        <button class="btn-primary" style="padding: 6px 12px; font-size: 0.8rem;" onclick="Gallery.saveCaption('${enc}', '${safeId}')">Save</button>
                        <button class="btn-secondary" style="padding: 6px 12px; font-size: 0.8rem;" onclick="Gallery.recaption('${enc}')">Caption</button>
                    </div>
                    <button class="btn-secondary" style="padding: 6px 10px; font-size: 0.8rem; color: var(--rose-accent);" onclick="Gallery.deleteFrame('${enc}')" title="Delete image and caption">Delete</button>
                </div>`;
            this.gridEl.appendChild(card);
        });
    },

    async saveCaption(encodedPath, safeId) {
        const textarea = document.getElementById(`caption-txt-${safeId}`);
        if (!textarea) return;
        try {
            const res = await fetch("/api/datasets/caption", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_path: decodeURIComponent(encodedPath), caption: textarea.value.trim() }) });
            const data = await res.json();
            if (data.success) { showToast("Caption saved", "success"); this.refresh(); }
        } catch (e) {
            showToast("Failed to save caption: " + e.message, "error");
        }
    },

    async recaption(encodedPath) {
        const visionModel = document.getElementById("vision-model-select")?.value || AppState.bestVisionModel;
        const name = decodeURIComponent(encodedPath).split(/[\\/]/).pop();
        // one line that counts the seconds, so a slow model does not look like a dead button
        const container = document.getElementById("toast-container");
        const note = document.createElement("div");
        note.className = "toast toast-info";
        container?.appendChild(note);
        const started = Date.now();
        const tick = () => {
            const sec = Math.round((Date.now() - started) / 1000);
            note.textContent = `Captioning ${name} with ${visionModel || "the default model"}: ${formatSeconds(sec)}` + (sec > 45 ? " (the first image is slow while the model loads)" : "");
        };
        tick();
        const timer = setInterval(tick, 1000);
        try {
            const res = await fetch("/api/captions/generate", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image_path: decodeURIComponent(encodedPath), project_dir: AppState.projectDir, model_name: visionModel, caption_style: document.getElementById("caption-style-select")?.value || "natural" })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "captioning failed");
            const t = data.timing ? ` in ${formatSeconds(data.timing.seconds)}` : "";
            showToast(`Caption (${data.model_used}${t}): ${data.caption.slice(0, 80)}…`, "success");
            this.refresh();
        } catch (e) {
            showToast("Captioning failed: " + e.message, "error");
        } finally {
            clearInterval(timer);
            note.remove();
        }
    },

    async deleteFrame(encodedPath) {
        if (!confirm("Delete this image and its caption?")) return;
        try {
            const res = await fetch("/api/datasets/frame", { method: "DELETE", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_path: decodeURIComponent(encodedPath) }) });
            const data = await res.json();
            if (data.success) { showToast("Image removed", "info"); this.refresh(); }
        } catch (e) {
            showToast("Failed to delete: " + e.message, "error");
        }
    },

    async batchCaption(force) {
        if (!AppState.projectDir) return;
        const visionModel = document.getElementById("vision-model-select")?.value || AppState.bestVisionModel;
        const style = document.getElementById("caption-style-select")?.value || "natural";
        try {
            const res = await fetch("/api/captions/batch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir, model_name: visionModel, force_overwrite: force, caption_style: style }) });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "could not start");
            this.watchBatch(data.job_id);
        } catch (e) {
            showToast("Batch captioning failed: " + e.message, "error");
        }
    },

    watchBatch(jobId) {
        this.currentJobId = jobId;
        const el = (id) => document.getElementById(id);
        const box = el("caption-progress");
        const show = (id, on, mode = "") => { const n = el(id); if (n) n.style.display = on ? mode : "none"; };
        const text = (id, value) => { const n = el(id); if (n) n.textContent = value || ""; };
        if (box) box.style.display = "block";
        show("caption-progress-alert", false);
        show("btn-caption-cancel", true, "inline-block");
        show("btn-caption-close", false);
        text("caption-progress-title", "Captioning: starting…");
        text("caption-progress-now", "Asking the server to start");
        text("caption-progress-meta", ""); text("caption-progress-request", ""); text("caption-progress-log", "");
        if (this.captionPoll) clearInterval(this.captionPoll);
        let lastDone = -1, misses = 0, lastLogLen = -1;
        const poll = async () => {
            let job;
            try {
                job = await fetch(`/api/captions/batch/status?job_id=${jobId}`).then(r => r.json());
                misses = 0;
            } catch (e) {
                // the page lost the server: say so instead of freezing on the last line
                misses += 1;
                if (misses >= 3) text("caption-progress-now", `The studio server is not answering (${misses} tries). Is its window still open?`);
                return;
            }
            this.lastJob = job;
            const st = job.state || {};
            const fill = el("caption-progress-fill");
            if (fill) fill.style.width = `${job.progress_percent || 0}%`;
            const running = job.status === "running";
            text("caption-progress-title", `Captioning ${job.done || 0}/${job.total || 0} (${job.progress_percent || 0}%)` + (running ? `, running for ${formatSeconds(job.elapsed_seconds)}` : `: ${job.status}`));
            text("caption-progress-now", running ? (describeJobNow(job) || job.message || "Working…") : (job.message || ""));
            const meta = [];
            if (st.model) meta.push(`model ${st.model}` + (st.processor ? ` on ${st.processor}` : ""));
            if (st.ok != null) meta.push(`${st.ok} captioned`);
            if (st.failed) meta.push(`${st.failed} failed`);
            if (st.avg_seconds) meta.push(`${st.avg_seconds} s per image`);
            if (running && st.eta_seconds) meta.push(`about ${formatSeconds(st.eta_seconds)} left`);
            text("caption-progress-meta", meta.join("  |  "));
            text("caption-progress-request", running && st.request ? st.request : "");
            const log = job.log || [];
            const logBox = el("caption-progress-log");
            if (logBox && log.length !== lastLogLen) {
                lastLogLen = log.length;
                logBox.textContent = log.join("\n");
                logBox.scrollTop = logBox.scrollHeight;
            }
            const concern = describeJobConcern(job);
            const alertBox = el("caption-progress-alert");
            if (alertBox && running) {
                alertBox.style.display = concern ? "block" : "none";
                alertBox.style.borderColor = "rgba(245, 158, 11, 0.5)"; alertBox.style.background = "rgba(245, 158, 11, 0.1)"; alertBox.style.color = "#fde68a";
                alertBox.textContent = concern || "";
            }
            if (job.done !== lastDone) { lastDone = job.done; this.refreshQuiet(); }
            if (!running) {
                clearInterval(this.captionPoll);
                this.captionPoll = null;
                show("btn-caption-cancel", false);
                show("btn-caption-close", true, "inline-block");
                const r = job.result || {};
                const problems = job.status === "failed" || job.status === "cancelled" || r.failed_count > 0;
                if (alertBox) {
                    alertBox.style.display = problems ? "block" : "none";
                    alertBox.style.borderColor = "rgba(239, 68, 68, 0.5)"; alertBox.style.background = "rgba(239, 68, 68, 0.12)"; alertBox.style.color = "#fca5a5";
                    if (job.status === "failed") alertBox.textContent = `Captioning stopped: ${job.error || "unknown error"}`;
                    else if (job.status === "cancelled") alertBox.textContent = `Cancelled after ${job.done || 0} of ${job.total || 0} images. Captions already written are kept.`;
                    else if (r.failed_count) alertBox.textContent = `${r.failed_count} image(s) got no caption: ` + (r.failed || []).slice(0, 3).map(f => `${f.file}: ${f.error}`).join("  |  ") + (r.failed_count > 3 ? "  … (see the log)" : "");
                }
                if (job.status === "completed") showToast(`Captioned ${r.processed_count}/${r.total_requested} images with ${r.model_used}${r.failed_count ? ` (${r.failed_count} failed)` : ""} in ${formatSeconds(job.elapsed_seconds)}`, r.failed_count ? "error" : "success");
                else showToast(`Captioning ${job.status}: ${job.error || ""}`, "error");
                this.refresh();
                // a clean run tidies itself away; anything else stays on screen until the user has read it
                if (!problems) setTimeout(() => { if (box && !this.captionPoll) box.style.display = "none"; }, 8000);
            }
        };
        poll();
        this.captionPoll = setInterval(poll, 1000);
    },

    copyCaptionLog() {
        const job = this.lastJob;
        if (!job) return;
        const st = job.state || {};
        const lines = [
            `Captioning job ${job.id}: ${job.status}, ${job.done}/${job.total}, ${formatSeconds(job.elapsed_seconds)}`,
            `model: ${st.model || "?"}  runs on: ${st.processor || "?"}  captioned: ${st.ok ?? "?"}  failed: ${st.failed ?? 0}`,
            st.request ? `last request: ${st.request}` : "",
            job.error ? `error: ${job.error}` : "",
            "", ...(job.log || []),
        ].filter(l => l !== "");
        navigator.clipboard.writeText(lines.join("\n")).then(() => showToast("Captioning log copied", "success"), () => showToast("Could not copy the log", "error"));
    },

    async refreshQuiet() {
        try {
            const data = await fetch(`/api/datasets/frames?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
            set("stat-captioned-frames", data.captioned_count);
            set("stat-uncaptioned-frames", data.uncaptioned_count);
            set("stat-completion-pct", `${data.completion_percentage}%`);
        } catch (e) { /* ignore */ }
    },

    async cancelBatch() {
        if (!this.currentJobId) return;
        await fetch(`/api/captions/batch/cancel?job_id=${this.currentJobId}`, { method: "POST" });
        showToast("Cancelling captioning…", "info");
    },

    async audit() {
        if (!AppState.projectDir) return;
        const box = document.getElementById("dataset-audit-box");
        if (box) { box.style.display = "block"; box.innerHTML = "Auditing…"; }
        try {
            const a = await fetch(`/api/datasets/audit?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            const li = (arr, color, icon) => arr.map(x => `<div style="color: ${color}; margin: 2px 0;">${icon} ${x}</div>`).join("");
            const dist = Object.entries(a.aspect_distribution || {}).map(([k, v]) => `${k}: ${v}`).join(", ");
            if (box) box.innerHTML = `
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <strong style="color: ${a.is_ready_for_training ? '#34d399' : '#fbbf24'};">${a.is_ready_for_training ? ' Ready to train' : ' Not ready yet'}</strong>
                    <span class="mono" style="color: var(--text-dim); font-size: 0.78rem;">${a.total_frames} images · ${a.captioned_frames} captioned · ${a.aspect_ratio} (${dist})</span>
                </div>
                ${li(a.issues || [], '#f87171', '')}${li(a.warnings || [], '#fbbf24', '')}${li(a.recommendations || [], '#94a3b8', '')}`;
        } catch (e) {
            if (box) box.innerHTML = `<span style="color:#f87171;">Audit failed: ${e.message}</span>`;
        }
    },

    async exportKohya() {
        if (!AppState.projectDir) return;
        try {
            showToast("Exporting fitted dataset…", "info");
            const framing = document.getElementById("extract-framing")?.value || "bucket";
            const res = await fetch("/api/datasets/export/kohya", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir, repeats: 10, framing_mode: framing }) });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "export failed");
            const buckets = Object.entries(data.buckets || {}).map(([k, v]) => `${k}×${v}`).join(", ");
            showToast(`Exported ${data.exported_frames} images to Training/img/${data.concept_folder} (buckets: ${buckets})`, "success");
            await fetch("/api/datasets/export/comfyui", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir }) });
            if (window.Training) window.Training.loadDatasetManifest();
        } catch (e) {
            showToast("Export failed: " + e.message, "error");
        }
    },

    async exportComfyUI() {
        if (!AppState.projectDir) return;
        try {
            const res = await fetch("/api/datasets/export/comfyui", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir }) });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "export failed");
            showToast(`Exported ${data.exported_frames} images + metadata.jsonl`, "success");
        } catch (e) {
            showToast("Export failed: " + e.message, "error");
        }
    }
};

window.Gallery = Gallery;
document.addEventListener("DOMContentLoaded", () => Gallery.init());
