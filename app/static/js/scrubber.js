// Video timeline scrubber, single-frame cutter, auto-extraction and image import
const Scrubber = {
    videoEl: null,
    sliderEl: null,
    timecodeEl: null,
    frameCounterEl: null,
    playBtnEl: null,
    isSeeking: false,
    jobPoll: null,

    init() {
        this.videoEl = document.getElementById("main-video");
        this.sliderEl = document.getElementById("timeline-slider");
        this.timecodeEl = document.getElementById("timecode-readout");
        this.frameCounterEl = document.getElementById("frame-counter-readout");
        this.playBtnEl = document.getElementById("btn-play-pause");
        if (!this.videoEl || !this.sliderEl) return;

        this.sliderEl.addEventListener("input", (e) => {
            if (!AppState.videoInfo) return;
            this.seekToFrame(parseInt(e.target.value, 10));
        });
        this.videoEl.addEventListener("timeupdate", () => {
            if (this.isSeeking || !AppState.videoInfo) return;
            const frame = Math.round(this.videoEl.currentTime * AppState.fps);
            AppState.currentFrameIndex = frame;
            this.sliderEl.value = frame;
            this.updateReadouts(frame, this.videoEl.currentTime);
        });
        this.videoEl.addEventListener("ended", () => { AppState.isPlaying = false; this.updatePlayButton(); });

        document.getElementById("btn-step-back-10")?.addEventListener("click", () => this.stepFrames(-10));
        document.getElementById("btn-step-back-1")?.addEventListener("click", () => this.stepFrames(-1));
        document.getElementById("btn-step-fwd-1")?.addEventListener("click", () => this.stepFrames(1));
        document.getElementById("btn-step-fwd-10")?.addEventListener("click", () => this.stepFrames(10));
        this.playBtnEl?.addEventListener("click", () => this.togglePlay());
        document.getElementById("btn-cut-frame")?.addEventListener("click", () => this.cutCurrentFrame());
        document.getElementById("btn-auto-extract")?.addEventListener("click", () => this.autoExtract());
        document.getElementById("btn-auto-cancel")?.addEventListener("click", () => this.cancelJob());
        document.getElementById("btn-import-images")?.addEventListener("click", () => this.importImages());

        document.getElementById("video-file-input")?.addEventListener("change", (e) => this.handleVideoUpload(e.target.files[0]));
        document.getElementById("btn-load-video-path")?.addEventListener("click", () => {
            const pathInput = document.getElementById("video-path-input");
            const sel = document.getElementById("project-video-select");
            const path = (pathInput?.value || "").trim() || sel?.value;
            if (path) this.loadVideoFromPath(path);
            else showToast("Enter a video path or pick a project video first.", "error");
        });
        document.getElementById("project-video-select")?.addEventListener("change", (e) => {
            if (e.target.value) {
                const input = document.getElementById("video-path-input");
                if (input) input.value = e.target.value;
                this.loadVideoFromPath(e.target.value);
            }
        });
    },

    async refreshProjectVideos() {
        const sel = document.getElementById("project-video-select");
        if (!sel || !AppState.projectDir) return;
        try {
            const res = await fetch(`/api/video/list?project_dir=${encodeURIComponent(AppState.projectDir)}`);
            const data = await res.json();
            sel.innerHTML = '<option value="">Project videos…</option>' + (data.videos || []).map(v => `<option value="${v.file_path.replace(/"/g, "&quot;")}">${v.file_name} (${v.size_mb} MB)</option>`).join("");
        } catch (e) { /* ignore */ }
    },

    async loadVideoFromPath(path) {
        try {
            showToast("Probing video…", "info");
            const res = await fetch(`/api/video/info?video_path=${encodeURIComponent(path)}`);
            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.detail || "Failed to load video");
            }
            const info = await res.json();
            AppState.videoPath = path;
            AppState.videoInfo = info;
            AppState.fps = info.fps || 24.0;
            AppState.totalFrames = info.total_frames || 1;
            AppState.currentFrameIndex = 0;
            this.videoEl.src = `/api/video/stream?video_path=${encodeURIComponent(path)}`;
            this.sliderEl.max = Math.max(0, AppState.totalFrames - 1);
            this.sliderEl.value = 0;
            document.getElementById("video-placeholder")?.style.setProperty("display", "none");
            this.videoEl.style.display = "block";
            this.updateReadouts(0, 0);
            const b = info.training_bucket_1024 || [];
            showToast(`Loaded ${info.file_name}: ${info.width}×${info.height} @ ${info.fps} fps, ${info.total_frames} frames → 1024px bucket ${b[0]}×${b[1]}`, "success");
            const countEl = document.getElementById("auto-count");
            if (countEl && info.duration_seconds) countEl.value = Math.max(8, Math.min(60, Math.round(info.duration_seconds / 2)));
        } catch (e) {
            showToast("Video load failed: " + e.message, "error");
        }
    },

    async handleVideoUpload(file) {
        if (!file) return;
        if (!AppState.projectDir) return showToast("Select or create a project first.", "error");
        const formData = new FormData();
        formData.append("project_dir", AppState.projectDir);
        formData.append("file", file);
        try {
            showToast("Uploading video into Input_Video…", "info");
            const res = await fetch("/api/video/upload", { method: "POST", body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Upload failed");
            await this.refreshProjectVideos();
            const input = document.getElementById("video-path-input");
            if (input) input.value = data.saved_path;
            await this.loadVideoFromPath(data.saved_path);
        } catch (e) {
            showToast("Upload failed: " + e.message, "error");
        }
    },

    seekToFrame(frameIndex) {
        if (!AppState.videoInfo) return;
        this.isSeeking = true;
        const clamped = Math.max(0, Math.min(frameIndex, AppState.totalFrames - 1));
        AppState.currentFrameIndex = clamped;
        const t = clamped / AppState.fps;
        this.videoEl.currentTime = t;
        this.sliderEl.value = clamped;
        this.updateReadouts(clamped, t);
        setTimeout(() => { this.isSeeking = false; }, 50);
    },

    stepFrames(delta) {
        if (!AppState.videoInfo) return;
        if (AppState.isPlaying) { this.videoEl.pause(); AppState.isPlaying = false; this.updatePlayButton(); }
        this.seekToFrame(AppState.currentFrameIndex + delta);
    },

    togglePlay() {
        if (!AppState.videoInfo) return;
        if (AppState.isPlaying) { this.videoEl.pause(); AppState.isPlaying = false; }
        else { this.videoEl.play(); AppState.isPlaying = true; }
        this.updatePlayButton();
    },

    updatePlayButton() { if (this.playBtnEl) this.playBtnEl.innerHTML = AppState.isPlaying ? "II" : "▶"; },

    updateReadouts(frame, seconds) {
        const pad = (n, len = 4) => String(n).padStart(len, "0");
        if (this.frameCounterEl) this.frameCounterEl.textContent = `Frame ${pad(frame)} / ${pad(AppState.totalFrames)}`;
        if (this.timecodeEl) {
            const m = Math.floor(seconds / 60), s = Math.floor(seconds % 60), ms = Math.floor((seconds - Math.floor(seconds)) * 1000);
            this.timecodeEl.textContent = `${pad(m, 2)}:${pad(s, 2)}.${pad(ms, 3)}`;
        }
    },

    extractionOptions() {
        return {
            character_token: document.getElementById("char-token-input")?.value.trim() || undefined,
            style_token: document.getElementById("style-token-input")?.value.trim() ?? "",
            auto_caption: document.getElementById("auto-caption-check")?.checked ?? true,
            vision_model: document.getElementById("vision-model-select")?.value || AppState.bestVisionModel || undefined,
            framing_mode: document.getElementById("extract-framing")?.value || "bucket",
            base_resolution: parseInt(document.getElementById("extract-resolution")?.value || "1024", 10),
            caption_style: document.getElementById("caption-style-select")?.value || "natural",
        };
    },

    async cutCurrentFrame() {
        if (!AppState.videoPath) return showToast("Load a video first.", "error");
        if (!AppState.projectDir) return showToast("Select or create a project first.", "error");
        const btn = document.getElementById("btn-cut-frame");
        const orig = btn.innerHTML;
        btn.innerHTML = "<span>Extracting…</span>";
        btn.disabled = true;
        try {
            const opts = this.extractionOptions();
            const res = await fetch("/api/video/cut_frame", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ video_path: AppState.videoPath, frame_index: AppState.currentFrameIndex, project_dir: AppState.projectDir, ...opts })
            });
            const data = await res.json();
            if (!res.ok || !data.success) throw new Error(data.detail || "Cut failed");
            const f = data.frame;
            let msg = `Saved ${f.file_name} (${f.width}×${f.height}, from ${f.source_width}×${f.source_height})`;
            if (data.caption) msg += data.caption.success ? ` — caption: "${data.caption.caption.slice(0, 70)}…"` : ` — caption FAILED: ${data.caption.error}`;
            showToast(msg, data.caption && !data.caption.success ? "error" : "success");
            if (window.Gallery) window.Gallery.refresh();
        } catch (e) {
            showToast("Failed to cut frame: " + e.message, "error");
        } finally {
            btn.innerHTML = orig;
            btn.disabled = false;
        }
    },

    async autoExtract() {
        if (!AppState.videoPath) return showToast("Load a video first.", "error");
        if (!AppState.projectDir) return showToast("Select or create a project first.", "error");
        const opts = this.extractionOptions();
        const payload = {
            video_path: AppState.videoPath, project_dir: AppState.projectDir,
            count: parseInt(document.getElementById("auto-count")?.value || "24", 10),
            method: document.getElementById("auto-method")?.value || "scene",
            min_sharpness: parseFloat(document.getElementById("auto-sharpness")?.value || "15"),
            dedupe_distance: parseInt(document.getElementById("auto-dedupe")?.value || "6", 10),
            framing_mode: opts.framing_mode, base_resolution: opts.base_resolution,
            auto_caption: opts.auto_caption, vision_model: opts.vision_model, caption_style: opts.caption_style,
        };
        const btn = document.getElementById("btn-auto-extract");
        btn.disabled = true;
        try {
            const res = await fetch("/api/video/auto_extract", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Could not start extraction");
            this.watchJob(data.job_id, "Auto-extract");
        } catch (e) {
            btn.disabled = false;
            showToast("Auto-extract failed: " + e.message, "error");
        }
    },

    async importImages() {
        if (!AppState.projectDir) return showToast("Select or create a project first.", "error");
        const src = document.getElementById("import-dir-input")?.value.trim();
        if (!src) return showToast("Choose a source folder first.", "error");
        const opts = this.extractionOptions();
        try {
            const res = await fetch("/api/video/import_images", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project_dir: AppState.projectDir, source_dir: src, framing_mode: opts.framing_mode, base_resolution: opts.base_resolution, recursive: true })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Could not start import");
            this.watchJob(data.job_id, "Import");
        } catch (e) {
            showToast("Import failed: " + e.message, "error");
        }
    },

    watchJob(jobId, label) {
        this.currentJobId = jobId;
        const box = document.getElementById("auto-extract-progress");
        const fill = document.getElementById("auto-extract-fill");
        const msg = document.getElementById("auto-extract-msg");
        if (box) box.style.display = "block";
        if (this.jobPoll) clearInterval(this.jobPoll);
        this.jobPoll = setInterval(async () => {
            try {
                const res = await fetch(`/api/video/job?job_id=${jobId}`);
                const job = await res.json();
                if (fill) fill.style.width = `${job.progress_percent || 0}%`;
                if (msg) msg.textContent = `${label} ${job.done || 0}/${job.total || 0}: ${job.message || ""}`;
                const now = document.getElementById("auto-extract-now");
                if (now) {
                    const running = job.status === "running";
                    const concern = running ? describeJobConcern(job) : null;
                    now.textContent = running ? [describeJobNow(job) || `running for ${formatSeconds(job.elapsed_seconds)}`, concern].filter(Boolean).join("  |  ") : "";
                    now.style.color = concern ? "#fde68a" : "";
                }
                if (["completed", "failed", "cancelled"].includes(job.status)) {
                    clearInterval(this.jobPoll);
                    this.jobPoll = null;
                    const btn = document.getElementById("btn-auto-extract");
                    if (btn) btn.disabled = false;
                    if (job.status === "completed") {
                        const r = job.result || {};
                        const n = r.extracted ?? r.imported ?? 0;
                        let text = `${label} finished: ${n} image(s) saved`;
                        if (r.scenes_detected) text += ` from ${r.scenes_detected} scene(s)`;
                        if (r.captioning) text += `; captioned ${r.captioning.processed_count}/${r.captioning.total_requested}`;
                        showToast(text, "success");
                    } else {
                        showToast(`${label} ${job.status}: ${job.error || job.message || ""}`, "error");
                    }
                    if (window.Gallery) window.Gallery.refresh();
                    // a failure stays readable; a clean finish tidies itself away
                    const captionTrouble = job.result && job.result.captioning && job.result.captioning.failed_count;
                    if (job.status === "failed") { if (msg) msg.textContent = `${label} stopped: ${job.error || job.message || ""}`; }
                    else if (captionTrouble) { if (msg) msg.textContent = `${label} finished, but ${captionTrouble} image(s) got no caption: ${(job.result.captioning.failed[0] || {}).error || ""}`; }
                    else setTimeout(() => { if (box) box.style.display = "none"; }, 4000);
                }
            } catch (e) { /* keep polling */ }
        }, 800);
    },

    async cancelJob() {
        if (!this.currentJobId) return;
        await fetch(`/api/video/job/cancel?job_id=${this.currentJobId}`, { method: "POST" });
        showToast("Cancelling…", "info");
    }
};

window.Scrubber = Scrubber;
document.addEventListener("DOMContentLoaded", () => Scrubber.init());
