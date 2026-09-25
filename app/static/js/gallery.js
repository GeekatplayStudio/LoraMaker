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
                    <p style="font-size: 2.2rem; margin-bottom: 12px;">🗃️</p>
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
                        <button class="btn-primary" style="padding: 6px 12px; font-size: 0.8rem;" onclick="Gallery.saveCaption('${enc}', '${safeId}')">💾 Save</button>
                        <button class="btn-secondary" style="padding: 6px 12px; font-size: 0.8rem;" onclick="Gallery.recaption('${enc}')">✨ Caption</button>
                    </div>
                    <button class="btn-secondary" style="padding: 6px 10px; font-size: 0.8rem; color: var(--rose-accent);" onclick="Gallery.deleteFrame('${enc}')" title="Delete image and caption">🗑️</button>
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
        showToast("Asking Ollama for a caption…", "info");
        try {
            const res = await fetch("/api/captions/generate", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image_path: decodeURIComponent(encodedPath), project_dir: AppState.projectDir, model_name: visionModel, caption_style: document.getElementById("caption-style-select")?.value || "natural" })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "captioning failed");
            showToast(`Caption (${data.model_used}): ${data.caption.slice(0, 80)}…`, "success");
            this.refresh();
        } catch (e) {
            showToast("Captioning failed: " + e.message, "error");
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
        const box = document.getElementById("caption-progress");
        const fill = document.getElementById("caption-progress-fill");
        const msg = document.getElementById("caption-progress-msg");
        const title = document.getElementById("caption-progress-title");
        if (box) box.style.display = "block";
        if (this.captionPoll) clearInterval(this.captionPoll);
        let lastDone = -1;
        this.captionPoll = setInterval(async () => {
            try {
                const job = await fetch(`/api/captions/batch/status?job_id=${jobId}`).then(r => r.json());
                if (fill) fill.style.width = `${job.progress_percent || 0}%`;
                if (title) title.textContent = `Captioning ${job.done || 0}/${job.total || 0} (${job.progress_percent || 0}%)`;
                if (msg) msg.textContent = job.message || "";
                if (job.done !== lastDone && (job.done || 0) % 4 === 0) { lastDone = job.done; this.refreshQuiet(); }
                if (["completed", "failed", "cancelled"].includes(job.status)) {
                    clearInterval(this.captionPoll);
                    this.captionPoll = null;
                    const r = job.result || {};
                    if (job.status === "completed") showToast(`Captioned ${r.processed_count}/${r.total_requested} images with ${r.model_used}${r.failed_count ? ` (${r.failed_count} failed)` : ""}`, r.failed_count ? "error" : "success");
                    else showToast(`Captioning ${job.status}: ${job.error || ""}`, "error");
                    this.refresh();
                    setTimeout(() => { if (box) box.style.display = "none"; }, 5000);
                }
            } catch (e) { /* keep polling */ }
        }, 1000);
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
                    <strong style="color: ${a.is_ready_for_training ? '#34d399' : '#fbbf24'};">${a.is_ready_for_training ? '✅ Ready to train' : '⏳ Not ready yet'}</strong>
                    <span class="mono" style="color: var(--text-dim); font-size: 0.78rem;">${a.total_frames} images · ${a.captioned_frames} captioned · ${a.aspect_ratio} (${dist})</span>
                </div>
                ${li(a.issues || [], '#f87171', '⛔')}${li(a.warnings || [], '#fbbf24', '⚠️')}${li(a.recommendations || [], '#94a3b8', '💡')}`;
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
