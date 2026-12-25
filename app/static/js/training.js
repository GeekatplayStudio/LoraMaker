// LoRA training controller: architecture cards from capabilities, hyper-parameters, live telemetry
const Training = {
    selectedModel: null,
    pollInterval: null,
    capabilities: new Map(),
    caps: null,
    filter: "all",

    init() {
        document.querySelectorAll(".model-filters button").forEach(btn => {
            btn.addEventListener("click", () => {
                document.querySelectorAll(".model-filters button").forEach(b => { b.classList.remove("active-filter"); b.style.borderColor = "var(--border-color)"; b.style.background = "rgba(255,255,255,0.05)"; });
                btn.classList.add("active-filter");
                btn.style.borderColor = "var(--amber-primary)";
                btn.style.background = "rgba(245, 158, 11, 0.2)";
                this.filter = btn.getAttribute("data-filter");
                this.renderCards();
            });
        });
        document.getElementById("btn-start-training")?.addEventListener("click", () => this.startTraining());
        document.getElementById("btn-stop-training")?.addEventListener("click", () => this.stopTraining());
        document.getElementById("btn-audit-dataset")?.addEventListener("click", () => this.audit());
        document.getElementById("btn-refresh-manifest")?.addEventListener("click", () => this.loadDatasetManifest());
        document.getElementById("btn-refresh-vault")?.addEventListener("click", () => this.loadLoRAVault());
        ["train-epochs-input", "train-repeats-input", "train-batch-input", "adv-grad-accum", "adv-max-steps"].forEach(id => document.getElementById(id)?.addEventListener("input", () => this.updateStepsEstimate()));
        document.getElementById("train-backend")?.addEventListener("change", () => this.updateBackendBox());
        document.getElementById("train-preset")?.addEventListener("change", () => {
            const cap = document.getElementById("adv-max-steps");
            if (cap && !document.getElementById("train-preset").value) cap.value = 0;  // back to auto-tuned: drop the preset's step cap
            if (!AppState.projectDir) showToast("Create or select a project first.", "info");
            else if (this.selectedModel) this.loadModelProfile(this.selectedModel);
        });
        this.loadCapabilities();
    },

    async loadCapabilities() {
        clearTimeout(this.capsTimer);
        try {
            const res = await fetch("/api/training/capabilities");
            this.caps = await res.json();
            if (this.caps.checking) this.capsTimer = setTimeout(() => this.loadCapabilities(), 4000);
            const before = this.capabilities.get(this.selectedModel);
            this.capabilities.clear();
            (this.caps.architectures || []).forEach(a => this.capabilities.set(a.id, a));
            // refresh while checks finish: keep the user's pick and everything typed into the form
            if (before && this.userPicked) {
                this.renderCards();
                this.updateBackendOptions();
                this.updateBackendBox();
                return;
            }
            const previous = this.selectedModel;
            const chosen = this.capabilities.get(this.selectedModel);
            if (!chosen || !(chosen.available || chosen.checking)) {
                const first = (this.caps.architectures || []).find(a => a.available || a.checking) || (this.caps.architectures || [])[0];
                this.selectedModel = first ? first.id : null;
            }
            this.renderCards();
            if (before && previous === this.selectedModel) { this.updateBackendOptions(); this.updateBackendBox(); }
            else this.onArchitectureChanged();
        } catch (error) {
            console.warn("Training capability check failed", error);
        }
    },

    renderCards() {
        const box = document.getElementById("model-cards-container");
        if (!box || !this.caps) return;
        const archs = (this.caps.architectures || []).filter(a => {
            if (this.filter === "image") return a.category === "image";
            if (this.filter === "video") return a.category === "video";
            if (this.filter === "available") return a.available;
            return true;
        });
        box.innerHTML = archs.map(a => {
            const real = a.backends.filter(b => b.available && b.executes !== false);
            const badge = real.length
                ? `<span class="model-card-cat" style="color: #34d399;">${real.map(b => b.id === "builtin" ? "built-in" : b.id).join(" / ")}</span>`
                : (a.backends.some(b => b.id === "external") ? `<span class="model-card-cat" style="color: #fbbf24;">hand-off only</span>` : a.checking ? `<span class="model-card-cat" style="color: #fbbf24;">checking…</span>` : `<span class="model-card-cat" style="color: #f87171;">unavailable</span>`);
            const skipped = (a.untrainable_models || []).length ? ` · ${a.untrainable_models.length} skipped (${[...new Set(a.untrainable_models.map(m => m.quantization))].join("/")})` : "";
            const models = (a.base_models.length ? `${a.base_models.length} trainable base model(s)` : "no trainable base model") + skipped;
            return `
                <div class="model-card ${a.id === this.selectedModel ? "selected" : ""}" data-model-id="${a.id}" style="${a.available ? "" : "opacity: 0.7;"}" title="${(a.missing_requirements || []).join("\n").replace(/"/g, "'")}">
                    <div class="model-card-title"><span>${a.name}</span> ${badge}</div>
                    <div class="model-card-desc">${a.description}</div>
                    <div class="mono" style="font-size: 0.7rem; color: var(--text-dim); margin-top: 4px;">${a.category} · ${a.resolution}px · ≥${a.min_vram_gb} GB · ${models}</div>
                </div>`;
        }).join("") || `<div style="color: var(--text-dim); padding: 10px;">No architectures match this filter.</div>`;
        box.querySelectorAll(".model-card").forEach(card => card.addEventListener("click", () => {
            this.selectedModel = card.getAttribute("data-model-id");
            this.userPicked = true;
            this.renderCards();
            this.onArchitectureChanged();
        }));
    },

    onArchitectureChanged() {
        const a = this.capabilities.get(this.selectedModel);
        if (!a) return;
        const sel = document.getElementById("train-base-ckpt");
        if (sel) {
            sel.innerHTML = `<option value="">Auto (preferred trainable checkpoint)</option>` + a.base_models.map(m => `<option value="${m.path.replace(/"/g, "&quot;")}">${m.preferred ? "* " : ""}${m.name} (${m.size_gb} GB, ${m.quantization || "?"}${m.variant ? ", " + m.variant : ""})</option>`).join("");
        }
        this.updateBackendOptions();
        const backendSel = document.getElementById("train-backend");
        if (backendSel) backendSel.value = "auto";
        const box = document.getElementById("backend-status-box");
        if (a.musubi && box) box.setAttribute("data-musubi", `musubi-tuner: ${a.musubi.prefix}_train_network.py${a.musubi.task ? " task " + a.musubi.task : ""}${a.musubi.one_frame_images ? " (images train in one-frame mode)" : ""} - runs latent cache, text-encoder cache, then training. Video clips in Training/clips/ are added as a video dataset.`);
        else if (box) box.removeAttribute("data-musubi");
        this.setResolution(a.resolution);
        this.updateBackendBox();
        this.loadModelProfile(this.selectedModel);
    },

    updateBackendOptions() {
        const a = this.capabilities.get(this.selectedModel);
        const backendSel = document.getElementById("train-backend");
        if (!a || !backendSel) return;
        const current = backendSel.value || "auto";
        backendSel.innerHTML = `<option value="auto">Auto</option>` + a.backends.filter(b => b.executes !== false).map(b => `<option value="${b.id}" ${b.available ? "" : "disabled"}>${b.name}${b.available ? "" : ` (${b.checking ? "checking" : "unavailable"})`}</option>`).join("");
        backendSel.value = a.backends.some(b => b.id === current && b.available) ? current : "auto";
    },

    updateBackendBox() {
        const a = this.capabilities.get(this.selectedModel);
        const box = document.getElementById("backend-status-box");
        if (!a || !box) return;
        const lines = a.backends.map(b => `<div>${b.available ? "" : ""} <strong>${b.name}</strong>: ${b.reason}</div>`);
        if (this.caps?.kohya && !this.caps.kohya.available && a.backends.some(b => b.id === "kohya")) lines.push(`<div style="color: #fbbf24;">${this.caps.kohya.hint || "Set up kohya sd-scripts in Settings for this architecture."}</div>`);
        if (box.getAttribute("data-musubi")) lines.push(`<div style="color: var(--text-dim); margin-top: 4px;">${box.getAttribute("data-musubi")}</div>`);
        box.innerHTML = lines.join("");
    },

    /** Video models use 480 or 720. A <select> without that option goes blank, and the form would then send 1024. */
    setResolution(px) {
        const sel = document.getElementById("train-resolution");
        if (!sel || !px) return;
        if (![...sel.options].some(o => o.value === String(px))) sel.add(new Option(String(px), String(px)));
        sel.value = String(px);
    },

    updateStepsEstimate() {
        const el = document.getElementById("steps-estimate");
        if (!el) return;
        const n = parseInt(document.getElementById("stat-total-frames")?.textContent || "0", 10) || (AppState.datasetCount || 0);
        const epochs = +document.getElementById("train-epochs-input")?.value || 1;
        const repeats = +document.getElementById("train-repeats-input")?.value || 1;
        const batch = +document.getElementById("train-batch-input")?.value || 1;
        const accum = +document.getElementById("adv-grad-accum")?.value || 1;
        const cap = +document.getElementById("adv-max-steps")?.value || 0;
        const full = Math.ceil((n * repeats) / (batch * accum)) * epochs;
        const steps = cap ? Math.min(cap, full) : full;
        el.textContent = n ? `≈ ${steps} optimizer steps${cap && cap < full ? `, capped by Max steps` : ""} (${n} images × ${repeats} repeats × ${epochs} epochs ÷ batch ${batch}×${accum})` : "";
    },

    async loadModelProfile(modelId) {
        if (!AppState.projectDir || !modelId) return;
        try {
            const res = await fetch(`/api/training/auto_tune?project_dir=${encodeURIComponent(AppState.projectDir)}&base_model=${encodeURIComponent(modelId)}`);
            if (!res.ok) return;
            const p = await res.json();
            const setVal = (id, val) => { const el = document.getElementById(id); if (el && val !== undefined && val !== null) el.value = val; };
            setVal("train-rank-input", p.lora_rank);
            setVal("train-alpha-input", p.lora_alpha);
            setVal("train-lr-input", p.learning_rate);
            setVal("train-epochs-input", p.recommended_epochs);
            setVal("train-repeats-input", p.recommended_repeats);
            setVal("train-batch-input", p.batch_size);
            setVal("adv-grad-accum", p.gradient_accumulation_steps);
            setVal("adv-precision", p.mixed_precision === "no" ? "no" : "auto");
            const ck = document.getElementById("adv-grad-ckpt");
            if (ck && typeof p.gradient_checkpointing === "boolean") ck.checked = p.gradient_checkpointing;  // off when enough graphics memory is free: faster, same result
            this.setResolution(p.resolution);
            const badge = document.getElementById("auto-tune-badge");
            if (badge) {
                badge.innerHTML = ` <strong>Auto-tuned</strong> for ${p.device_name} (${p.vram_tier}): ${p.resolution}px, batch ${p.batch_size}×${p.gradient_accumulation_steps}, ${p.mixed_precision}, ${p.optimizer_type}, LR ${p.learning_rate}. ${p.notes || ""}`;
                badge.style.display = "block";
            }
            await this.applyPreset(modelId);
            this.updateStepsEstimate();
        } catch (e) {
            console.warn("Auto-tune error:", e);
        }
    },

    /** Overwrite the auto-tuned values with the chosen preset's; the user can still edit every field. */
    async applyPreset(modelId) {
        const id = document.getElementById("train-preset")?.value;
        if (!id) return;
        const res = await fetch(`/api/training/presets?project_dir=${encodeURIComponent(AppState.projectDir)}&base_model=${encodeURIComponent(modelId)}`);
        if (!res.ok) return showToast("The preset could not be loaded; auto-tuned values are shown.", "error");
        const preset = (await res.json()).presets.find(p => p.id === id);
        if (!preset || modelId !== this.selectedModel) return;
        const p = preset.plan;
        const values = { "train-rank-input": p.lora_rank, "train-alpha-input": p.lora_alpha, "train-lr-input": p.learning_rate, "train-epochs-input": p.epochs,
                         "train-repeats-input": p.repeats, "train-batch-input": p.batch_size, "adv-grad-accum": p.gradient_accumulation_steps,
                         "adv-max-steps": p.max_train_steps };
        this.setResolution(p.resolution);
        for (const [field, value] of Object.entries(values)) { const el = document.getElementById(field); if (el) el.value = String(value); }
        const badge = document.getElementById("auto-tune-badge");
        if (badge) badge.innerHTML = `<strong>${preset.name}</strong>: ${preset.description} ${p.resolution}px, rank ${p.lora_rank}, LR ${p.learning_rate}.`;
    },

    async audit() {
        if (!AppState.projectDir) return;
        const box = document.getElementById("audit-results-box");
        try {
            const a = await fetch(`/api/training/audit?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            AppState.datasetCount = a.total_frames;
            const li = (arr, color, icon) => (arr || []).map(x => `<div style="color: ${color}; margin: 2px 0; font-size: 0.8rem;">${icon} ${x}</div>`).join("");
            if (box) box.innerHTML = `
                <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                    <strong style="color: ${a.is_ready_for_training ? '#34d399' : '#fbbf24'};">${a.is_ready_for_training ? ' Dataset ready' : ' Dataset not ready'}</strong>
                    <span class="mono" style="font-size: 0.78rem; color: var(--text-dim);">${a.total_frames} images · ${a.captioned_frames} captioned · ${a.aspect_ratio}</span>
                </div>${li(a.issues, '#f87171', '')}${li(a.warnings, '#fbbf24', '')}${li(a.recommendations, '#94a3b8', '')}`;
            this.updateStepsEstimate();
            this.loadDatasetManifest();
            this.loadLoRAVault();
            if (this.selectedModel) this.loadModelProfile(this.selectedModel);
            this.resumeIfRunning();
        } catch (e) {
            if (box) box.innerHTML = `<span style="color:#f87171;">Audit failed: ${e.message}</span>`;
        }
    },

    async resumeIfRunning() {
        try {
            const st = await fetch(`/api/training/status?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            this.updateViz(st);
            if (st.status === "running") this.startPollingStatus();
            else if (this.pollInterval) {  // another project was opened while the previous one was being watched
                clearInterval(this.pollInterval); this.pollInterval = null;
                const stop = document.getElementById("btn-stop-training"), start = document.getElementById("btn-start-training");
                if (stop) stop.style.display = "none";
                if (start) start.disabled = false;
            }
        } catch (e) { /* ignore */ }
    },

    async loadDatasetManifest() {
        if (!AppState.projectDir) return;
        const tbody = document.getElementById("manifest-table-tbody");
        try {
            const data = await fetch(`/api/training/manifest?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
            set("manifest-stat-total", data.total_images || 0);
            set("manifest-stat-upscaled", `${data.total_upscaled || 0} (${Math.round(((data.total_upscaled || 0) / Math.max(1, data.total_images || 1)) * 100)}%)`);
            set("manifest-stat-padded", `${data.framing_mode || "bucket"}${data.exported_at ? "" : " (preview)"}`);
            set("manifest-stat-buckets", Object.entries(data.buckets || {}).map(([k, v]) => `${k} ×${v}`).join(", ") || `${data.target_resolution}px`);
            if (tbody && data.images && data.images.length) {
                tbody.innerHTML = data.images.map(img => `
                    <tr>
                        <td class="mono" style="font-weight: 600; color: #fde68a;">${img.filename}</td>
                        <td class="mono">${img.original_width} × ${img.original_height}</td>
                        <td><span class="eval-badge" style="background: rgba(56, 189, 248, 0.15); color: #38bdf8;">${img.original_aspect}</span></td>
                        <td class="mono">${img.fitted_width} × ${img.fitted_height}</td>
                        <td>${img.upscaled ? '<span style="color: #fbbf24; font-weight: 600;">Yes</span>' : '<span style="color: #34d399;">No</span>'}</td>
                        <td style="color: var(--text-dim); max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${(img.caption || '').replace(/"/g, '&quot;')}">${img.caption || '<em>(no caption)</em>'}</td>
                    </tr>`).join("");
            } else if (tbody) {
                tbody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--text-dim); padding: 14px;">No images in Keyframes_Out yet.</td></tr>`;
            }
        } catch (e) {
            console.warn("Failed to load dataset manifest:", e);
        }
    },

    async loadLoRAVault() {
        if (!AppState.projectDir) return;
        const tbody = document.getElementById("lora-vault-tbody");
        if (!tbody) return;
        try {
            const data = await fetch(`/api/evaluation/models?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            if (data.models && data.models.length) {
                tbody.innerHTML = data.models.map(m => {
                    const cls = m.verified ? (m.provenance === "verified" ? "badge-optimal" : "eval-badge") : "badge-warning";
                    const action = m.verified
                        ? `<button class="btn-vault-action" onclick="Evaluation.selectAndGoToBench('${m.filename}')">Test</button><button class="btn-vault-action" title="Open usage instructions and model card" onclick="Evaluation.selectAndGoToBench('${m.filename}', 'card')">Usage</button>`
                        : `<button class="btn-vault-stub" disabled title="${m.status_label}">unusable</button>`;
                    return `
                        <tr>
                            <td class="mono" style="font-weight: 600; color: ${m.verified ? '#34d399' : '#fbbf24'};">${m.filename}</td>
                            <td class="mono">${m.size_mb} MB</td>
                            <td><span class="eval-badge ${cls}" title="${m.status_label}">${m.provenance === "verified" ? "✓ trained here" : (m.verified ? "valid (external)" : " unusable")}</span></td>
                            <td class="mono" style="font-size: 0.78rem;">${m.base_model_hint || "?"}</td>
                            <td style="font-size: 0.76rem; color: #38bdf8;">${m.training_engine || "—"}</td>
                            <td class="mono" style="font-size: 0.78rem;">${m.total_steps ? `${m.total_steps} steps` : "—"}${m.final_loss != null ? ` / ${Number(m.final_loss).toFixed(4)}` : ""}</td>
                            <td style="font-size: 0.75rem; color: var(--text-dim);">${m.modified_datetime || ""}</td>
                            <td>${action}</td>
                        </tr>`;
                }).join("");
            } else {
                tbody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--text-dim); padding: 16px;">No LoRA files in Training/output/ yet.</td></tr>`;
            }
        } catch (e) {
            console.warn("Failed to load LoRA vault:", e);
        }
    },

    drawLossChart(lossHistory) {
        const canvas = document.getElementById("training-loss-chart");
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        const w = canvas.width, h = canvas.height;
        ctx.clearRect(0, 0, w, h);
        if (!lossHistory || lossHistory.length === 0) {
            ctx.fillStyle = "#64748b"; ctx.font = "12px JetBrains Mono"; ctx.textAlign = "center";
            ctx.fillText("Waiting for loss telemetry…", w / 2, h / 2);
            return;
        }
        // smoothed (EMA) curve on top of raw points
        const raw = lossHistory.map(p => p.loss);
        const ema = []; let e = raw[0];
        raw.forEach(v => { e = 0.85 * e + 0.15 * v; ema.push(e); });
        const minLoss = Math.min(...raw), maxLoss = Math.max(...raw), range = Math.max(0.001, maxLoss - minLoss);
        const minmaxEl = document.getElementById("loss-chart-minmax");
        if (minmaxEl) minmaxEl.textContent = `Steps: ${lossHistory[lossHistory.length - 1].step} | min ${minLoss.toFixed(4)} | max ${maxLoss.toFixed(4)} | EMA ${ema[ema.length - 1].toFixed(4)}`;
        const pl = 35, pr = 15, pt = 15, pb = 20, plotW = w - pl - pr, plotH = h - pt - pb;
        ctx.strokeStyle = "rgba(255,255,255,0.08)"; ctx.lineWidth = 1;
        for (let i = 1; i <= 3; i++) { const y = (h / 4) * i; ctx.beginPath(); ctx.moveTo(30, y); ctx.lineTo(w - 10, y); ctx.stroke(); }
        const xy = (i, v) => [pl + (i / Math.max(1, raw.length - 1)) * plotW, h - pb - ((v - minLoss) / range) * plotH];
        ctx.beginPath(); raw.forEach((v, i) => { const [x, y] = xy(i, v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.strokeStyle = "rgba(56,189,248,0.35)"; ctx.lineWidth = 1; ctx.stroke();
        ctx.beginPath(); ema.forEach((v, i) => { const [x, y] = xy(i, v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.5; ctx.stroke();
        ctx.fillStyle = "#94a3b8"; ctx.font = "10px JetBrains Mono"; ctx.textAlign = "right";
        ctx.fillText(maxLoss.toFixed(2), pl - 5, pt + 8); ctx.fillText(minLoss.toFixed(2), pl - 5, h - pb);
    },

    /** 3D views of the run; the layer view needs the built-in trainer's per-block report. */
    updateViz(data) {
        if (!window.Telemetry3D) return;
        const cv = document.getElementById("training-3d"), flat = document.getElementById("training-loss-chart"), modes = document.getElementById("viz-modes");
        if (!Telemetry3D.canvas) {
            Telemetry3D.attach(cv);
            modes?.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
                if (b.disabled) return;
                modes.querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b));
                const m = b.dataset.viz;
                cv.style.display = m === "flat" ? "none" : "block"; flat.style.display = m === "flat" ? "block" : "none";
                document.getElementById("viz-hint").style.display = m === "flat" ? "none" : "block";
                if (m !== "flat") Telemetry3D.setMode(m);
            }));
        }
        if (data) Telemetry3D.update(data);
        const lb = modes?.querySelector('[data-viz="layers"]');
        if (lb) {
            lb.disabled = !Telemetry3D.hasLayers();
            if (lb.disabled && lb.classList.contains("active")) modes.querySelector('[data-viz="space"]').click();
        }
    },

    collectPayload() {
        const v = id => document.getElementById(id)?.value;
        const c = id => !!document.getElementById(id)?.checked;
        return {
            project_dir: AppState.projectDir,
            base_model: this.selectedModel,
            backend: v("train-backend") || "auto",
            base_checkpoint: v("train-base-ckpt") || null,
            lora_rank: Number(v("train-rank-input")), lora_alpha: Number(v("train-alpha-input")),
            learning_rate: Number(v("train-lr-input")), epochs: Number(v("train-epochs-input")),
            repeats: Number(v("train-repeats-input")), batch_size: Number(v("train-batch-input")),
            gradient_accumulation: Number(v("adv-grad-accum") || 1), resolution: Number(v("train-resolution") || 1024),
            mixed_precision: v("adv-precision") || "auto", optimizer: v("adv-optimizer") || "auto",
            lr_scheduler: v("adv-scheduler") || "cosine", lr_warmup_steps: Number(v("adv-warmup") || 0),
            train_text_encoder: c("adv-train-te"), gradient_checkpointing: c("adv-grad-ckpt"),
            noise_offset: Number(v("adv-noise-offset") || 0), min_snr_gamma: Number(v("adv-min-snr") || 0),
            caption_dropout: Number(v("adv-caption-dropout") || 0), shuffle_tags: c("adv-shuffle-tags"), flip_aug: c("adv-flip"),
            network_targets: v("adv-targets") || "attn+ff", max_train_steps: Number(v("adv-max-steps") || 0),
            save_every_n_epochs: Number(v("adv-save-every") || 0), seed: Number(v("adv-seed") || 42),
            output_name: (v("adv-output-name") || "").trim() || null,
            execution_mode: v("train-exec-mode"), framing_mode: v("train-framing-mode"),
        };
    },

    async startTraining() {
        if (!AppState.projectDir) return showToast("Create or select a project first.", "error");
        if (!this.selectedModel) return showToast("Pick an architecture first.", "error");
        if (window.DiagnosticsConsole) { DiagnosticsConsole.clearInlineError("training-error-banner"); DiagnosticsConsole.clearInlineError("training-preflight-error-banner"); }
        const payload = this.collectPayload();
        try {  // images without a caption are left out of training: say so before the run, not after
            const a = await fetch(`/api/training/audit?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            const missing = (a.total_frames || 0) - (a.captioned_frames || 0);
            if (missing > 0 && a.captioned_frames > 0 && !window.confirm(`${missing} of ${a.total_frames} images have no caption and will be left out.\n\nOK: train on the ${a.captioned_frames} captioned images.\nCancel: go to Dataset & Captions and caption them first.`)) {
                if (typeof switchTab === "function") switchTab("gallery");
                return;
            }
        } catch (e) { /* the server checks again */ }
        const button = document.getElementById("btn-start-training");
        const go = document.getElementById("btn-goto-testing");
        if (go) go.textContent = "Open Evaluate & Test";
        if (button) button.disabled = true;
        let response, data;
        try {
            response = await fetch("/api/training/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
            data = await response.json();
        } catch (err) {
            if (button) button.disabled = false;
            return showToast("Backend unreachable: " + err.message, "error");
        }
        if (!response.ok) {
            if (button) button.disabled = false;
            const d = data.detail || data;
            const rec = { endpoint: "/api/training/start", method: "POST", status_code: response.status, error_type: d.error_type || "TrainingPreflightError",
                          message: typeof d === "string" ? d : Array.isArray(d) ? d.map(x => `${(x.loc || []).slice(1).join(".")}: ${x.msg}`).join("; ") : (d.message || d.detail || "Training preflight failed"), traceback: d.traceback || "", request_payload: payload, suggestion: d.suggestion || "" };
            if (window.DiagnosticsConsole) { DiagnosticsConsole.errors.unshift(rec); DiagnosticsConsole.updateBadge(); DiagnosticsConsole.renderInlineError("training-preflight-error-banner", rec); }
            return showToast(`${rec.error_type}: ${rec.message}`, "error");
        }
        if (data.status === "validated") {
            showToast(`Validation passed (${data.engine}, base: ${data.dataset.exported_frames} images). No weights were created.`, "success");
            if (button) button.disabled = false;
            this.loadDatasetManifest();
        } else if (data.status === "handoff") {
            showToast(data.message, "info");
            const log = document.getElementById("training-log-viewer");
            if (log) log.innerHTML = `<div>› ${data.message}</div><div>› Hand-off file: ${data.handoff_file}</div>`;
            if (button) button.disabled = false;
            this.loadDatasetManifest();
        } else {
            showToast(`Training started with ${data.engine}.`, "success");
            this.startPollingStatus();
        }
    },

    async stopTraining() {
        if (!AppState.projectDir) return;
        await fetch("/api/training/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir }) });
        showToast("Stop requested.", "info");
    },

    fmtEta(sec) {
        if (sec == null) return "";
        const m = Math.floor(sec / 60), s = Math.round(sec % 60);
        return m ? `${m}m ${s}s` : `${s}s`;
    },

    startPollingStatus() {
        if (this.pollInterval) clearInterval(this.pollInterval);
        const logViewer = document.getElementById("training-log-viewer");
        const progressBar = document.getElementById("training-progress-fill");
        const statusText = document.getElementById("training-status-text");
        const lossText = document.getElementById("training-loss-text");
        const etaText = document.getElementById("training-eta-text");
        const stopBtn = document.getElementById("btn-stop-training");
        const startBtn = document.getElementById("btn-start-training");
        if (stopBtn) stopBtn.style.display = "inline-block";
        if (startBtn) startBtn.disabled = true;
        this.pollInterval = setInterval(async () => {
            if (!AppState.projectDir) return;
            try {
                const data = await fetch(`/api/training/status?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
                if (progressBar) progressBar.style.width = `${data.progress_percent || 0}%`;
                if (statusText) statusText.textContent = `Status: ${String(data.status).toUpperCase()} · ${data.phase || ""} (${data.current_step}/${data.total_steps})`;
                if (lossText) lossText.textContent = data.current_loss != null ? `Loss: ${Number(data.current_loss).toFixed(4)}` : "Loss: —";
                if (etaText) etaText.textContent = data.status === "running" ? `elapsed ${this.fmtEta(data.elapsed_seconds)}${data.eta_seconds != null ? ` · ETA ${this.fmtEta(data.eta_seconds)}` : ""}` : "";
                this.drawLossChart(data.loss_history || []);
                this.updateViz(data);
                if (logViewer && data.log) { logViewer.innerHTML = data.log.slice(-200).map(l => `<div>› ${l.replace(/</g, "&lt;")}</div>`).join(""); logViewer.scrollTop = logViewer.scrollHeight; }
                if (["completed", "failed", "stopped", "validated", "handoff", "idle"].includes(data.status)) {
                    clearInterval(this.pollInterval);
                    this.pollInterval = null;
                    if (stopBtn) stopBtn.style.display = "none";
                    if (startBtn) startBtn.disabled = false;
                    if (data.status === "completed") {
                        showToast(`Training completed: ${data.output_file ? data.output_file.split(/[\\/]/).pop() : "LoRA"} verified (${data.verification?.adapter_pairs || "?"} modules).`, "success");
                        this.loadLoRAVault();
                        if (window.Evaluation) window.Evaluation.load();
                        const go = document.getElementById("btn-goto-testing");
                        if (go && data.output_file) go.textContent = `Test ${data.output_file.split(/[\\/]/).pop()} now`;
                    } else if (data.status === "failed") {
                        const rec = { endpoint: "/api/training/status", method: "GET", status_code: 200, error_type: "TrainingExecutionError", message: data.error || "Training failed.", traceback: (data.log || []).slice(-25).join("\n"), suggestion: "Read the trainer log above; out-of-memory → lower resolution/batch or enable gradient checkpointing." };
                        if (window.DiagnosticsConsole) { DiagnosticsConsole.errors.unshift(rec); DiagnosticsConsole.updateBadge(); DiagnosticsConsole.renderInlineError("training-error-banner", rec); }
                        showToast("Training failed: " + (data.error || "see log"), "error");
                    } else if (data.status === "stopped") {
                        showToast("Training stopped.", "info");
                    }
                }
            } catch (e) {
                console.warn("Poll error:", e);
            }
        }, 1000);
    }
};

window.Training = Training;
document.addEventListener("DOMContentLoaded", () => Training.init());
