// LoRA evaluation: inspection, telemetry, suggested prompts, real test renders and strength comparison
window.Evaluation = {
    selectedModel: null,
    currentPrompts: [],
    currentInspection: null,
    modelsByFilename: {},
    checkpoints: [],

    init() {
        document.getElementById("eval-model-select")?.addEventListener("change", (e) => { this.selectedModel = e.target.value; this.onModelChanged(); });
        document.getElementById("btn-eval-refresh")?.addEventListener("click", () => this.load());
        document.getElementById("btn-deploy-comfyui")?.addEventListener("click", () => this.deployToComfyUI());
        document.getElementById("btn-llm-prompts")?.addEventListener("click", () => this.loadPrompts(true));
        const slider = document.getElementById("test-lora-scale");
        const sliderVal = document.getElementById("test-lora-scale-val");
        slider?.addEventListener("input", (e) => {
            const val = parseFloat(e.target.value);
            if (sliderVal) { sliderVal.textContent = val <= 0.001 ? "0.00 (base model only)" : `${val.toFixed(2)}`; sliderVal.style.color = val <= 0.001 ? "#38bdf8" : "var(--amber-primary)"; }
        });
        document.getElementById("btn-random-seed")?.addEventListener("click", () => { const s = document.getElementById("test-seed-input"); if (s) s.value = Math.floor(Math.random() * 999999); });
        document.getElementById("btn-render-test-cel")?.addEventListener("click", () => this.renderTestSample());
        document.getElementById("btn-compare-ab")?.addEventListener("click", () => this.renderCompare());
        document.getElementById("btn-goto-testing")?.addEventListener("click", () => { if (typeof switchTab === "function") switchTab("evaluation"); });
        document.querySelectorAll(".usage-tab").forEach(t => t.addEventListener("click", () => { this.usageTab = t.getAttribute("data-usage"); this.renderUsageTab(); }));
        document.getElementById("btn-card-regenerate")?.addEventListener("click", () => this.loadModelCard(true));
        document.getElementById("btn-card-copy-snippet")?.addEventListener("click", () => {
            const txt = document.getElementById("card-snippet")?.textContent || "";
            navigator.clipboard?.writeText(txt).then(() => showToast("Copied", "success")).catch(() => showToast("Clipboard unavailable", "error"));
        });
        document.getElementById("btn-card-copy-readme")?.addEventListener("click", () => {
            const md = this.currentCard?.markdown || "";
            if (!md) return showToast("No model card loaded", "error");
            navigator.clipboard?.writeText(md).then(() => showToast("README copied", "success")).catch(() => showToast("Clipboard unavailable", "error"));
        });
    },

    async loadBaseCheckpoints(family) {
        const select = document.getElementById("test-base-ckpt-select");
        if (!select) return;
        try {
            const data = await fetch(`/api/evaluation/base_checkpoints${family ? `?family=${family}` : ""}`).then(r => r.json());
            this.checkpoints = data.checkpoints || [];
            const renderable = this.checkpoints.filter(c => c.renderable);
            if (renderable.length) {
                select.innerHTML = renderable.map(c => `<option value="${c.path.replace(/"/g, "&quot;")}">${c.is_recommended ? " " : ""}${c.name} [${c.family}] (${c.size_gb} GB)</option>`).join("");
                const m = this.modelsByFilename[this.selectedModel];
                if (m && m.base_checkpoint) { const opt = [...select.options].find(o => o.value.toLowerCase() === m.base_checkpoint.toLowerCase()); if (opt) select.value = opt.value; }
            } else {
                select.innerHTML = `<option value="">No renderable base checkpoint found (SD1.5 / SD2 / SDXL in-app; Z-Image / Qwen-Image / Wan via musubi-tuner)</option>`;
            }
        } catch (e) {
            select.innerHTML = `<option value="">Could not list checkpoints</option>`;
        }
    },

    async load() {
        if (!AppState.projectDir) return;
        try {
            const data = await fetch(`/api/evaluation/models?project_dir=${encodeURIComponent(AppState.projectDir)}`).then(r => r.json());
            this.modelsByFilename = Object.fromEntries((data.models || []).map(m => [m.filename, m]));
            const sel = document.getElementById("eval-model-select");
            if (sel) {
                sel.innerHTML = "";
                if (data.models && data.models.length) {
                    let first = null;
                    data.models.forEach(m => {
                        const opt = document.createElement("option");
                        opt.value = m.filename;
                        opt.disabled = !m.verified;
                        opt.textContent = `${m.verified ? (m.provenance === "verified" ? "[verified]" : "[external]") : "[unusable]"} ${m.filename} — ${m.base_model_hint}${m.renderable ? "" : " (ComfyUI only)"}`;
                        if (m.verified && !first) first = m.filename;
                        sel.appendChild(opt);
                    });
                    const keep = this.selectedModel && this.modelsByFilename[this.selectedModel] && this.modelsByFilename[this.selectedModel].verified;
                    this.selectedModel = keep ? this.selectedModel : (first || data.models[0].filename);
                    sel.value = this.selectedModel;
                } else {
                    sel.innerHTML = `<option value="">No LoRA in Training/output/ yet</option>`;
                    this.selectedModel = null;
                }
            }
            await this.onModelChanged();
            await this.loadPrompts(false);
        } catch (err) {
            console.error("Evaluation load error:", err);
        }
    },

    async onModelChanged() {
        const m = this.modelsByFilename[this.selectedModel];
        await this.loadBaseCheckpoints(m && m.family && ["sd15", "sd2", "sdxl", "zimage", "qwen_image", "wan"].includes(m.family) ? m.family : null);
        await Promise.all([this.inspect(), this.loadAnalytics(), this.loadModelCard(false)]);
    },

    // ---------------------------------------------------------------- model card / usage
    currentCard: null,
    usageTab: "comfyui",

    async loadModelCard(regenerate) {
        const snippet = document.getElementById("card-snippet");
        const files = document.getElementById("card-files");
        const m = this.modelsByFilename[this.selectedModel];
        if (!AppState.projectDir || !this.selectedModel || !m || !m.verified) {
            this.currentCard = null;
            if (snippet) snippet.textContent = "Select a usable LoRA to see its usage instructions.";
            if (files) files.innerHTML = "";
            return;
        }
        try {
            const q = `project_dir=${encodeURIComponent(AppState.projectDir)}&model_filename=${encodeURIComponent(this.selectedModel)}`;
            const res = regenerate
                ? await fetch("/api/evaluation/model_card", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir, model_filename: this.selectedModel, regenerate: true }) })
                : await fetch(`/api/evaluation/model_card?${q}`);
            const data = await res.json();
            if (!res.ok || !data.success) throw new Error(data.detail || data.error || "model card unavailable");
            this.currentCard = data;
            if (files) files.innerHTML = Object.entries(data.files || {}).map(([k, v]) => `<span class="file-chip mono" title="${v.replace(/"/g, "&quot;")}">${k}: ${v.split(/[\\/]/).pop()}</span>`).join("");
            this.renderUsageTab();
            if (regenerate) showToast("Model card, prompts, workflow and test script rewritten.", "success");
        } catch (e) {
            this.currentCard = null;
            if (snippet) snippet.textContent = `Model card unavailable: ${e.message}`;
        }
    },

    renderUsageTab() {
        const snippet = document.getElementById("card-snippet");
        if (!snippet) return;
        document.querySelectorAll(".usage-tab").forEach(t => t.classList.toggle("active", t.getAttribute("data-usage") === this.usageTab));
        if (!this.currentCard) return;
        snippet.textContent = this.usageTab === "readme" ? (this.currentCard.markdown || "") : ((this.currentCard.snippets || {})[this.usageTab] || "");
    },

    selectAndGoToBench(filename, target) {
        const m = this.modelsByFilename[filename];
        if (m && !m.verified) return showToast("This file is not a usable LoRA.", "error");
        this.selectedModel = filename;
        const sel = document.getElementById("eval-model-select");
        if (sel) sel.value = filename;
        if (typeof switchTab === "function") switchTab("evaluation");
        this.onModelChanged().then(() => {
            const id = target === "card" ? "card-snippet" : "test-bench-viewport";
            document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "center" });
        });
    },

    async inspect() {
        if (!AppState.projectDir) return;
        const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        const badge = document.getElementById("eval-stat-health-badge");
        const tbody = document.getElementById("eval-tensor-tbody");
        if (!this.selectedModel) {
            set("eval-stat-model-name", "—"); set("eval-stat-rank-alpha", "No LoRA selected"); set("eval-stat-params", "—"); set("eval-stat-delta-norm", "ΔW norm: —");
            if (badge) { badge.className = "eval-badge"; badge.textContent = "—"; }
            if (tbody) tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-dim);">No tensor data</td></tr>`;
            return;
        }
        try {
            const res = await fetch(`/api/evaluation/inspect?project_dir=${encodeURIComponent(AppState.projectDir)}&model_filename=${encodeURIComponent(this.selectedModel)}`);
            const data = await res.json();
            this.currentInspection = data;
            if (!res.ok || !data.success) {
                set("eval-stat-model-name", this.selectedModel); set("eval-stat-rank-alpha", data.detail || data.error || "Inspection failed");
                if (badge) { badge.className = "eval-badge badge-warning"; badge.textContent = "unusable"; }
                return;
            }
            set("eval-stat-model-name", data.model_name);
            set("eval-stat-rank-alpha", `Rank ${data.rank} · alpha ${data.alpha} · ${data.adapter_pairs} modules · ${data.base_model || "?"}`);
            set("eval-stat-params", `${(data.total_parameters || 0).toLocaleString()} weights`);
            set("eval-stat-delta-norm", `ΔW norm: ${data.delta_weight_magnitude}`);
            set("eval-stat-engine", data.training_engine || "—");
            set("eval-stat-comfy-path", data.comfyui_path ? `ComfyUI: ${data.comfyui_path}` : "ComfyUI loras folder: not configured");
            if (badge) {
                badge.className = "eval-badge " + (data.health_grade === "OPTIMAL" ? "badge-optimal" : "badge-warning");
                badge.textContent = data.health_grade === "OPTIMAL" ? "✓ real weight update" : (data.health_grade === "LOW_DELTA" ? " weak update" : data.health_grade || "?");
                badge.title = data.health_status || "";
            }
            const comfy = document.getElementById("eval-comfy-status");
            if (comfy) { comfy.className = "eval-badge " + (data.comfyui_deployed ? "badge-optimal" : ""); comfy.textContent = data.comfyui_deployed ? "Deployed in ComfyUI" : "ComfyUI"; }
            if (tbody && data.tensors) tbody.innerHTML = data.tensors.map(t => `<tr><td class="mono" style="color:#fde68a;">${t.key}</td><td class="mono">[${t.shape.join(", ")}]</td><td>${t.dtype}</td><td class="mono">${t.parameters.toLocaleString()}</td><td class="mono" style="color:var(--cyan-accent);">${t.norm}</td></tr>`).join("");
        } catch (err) {
            console.error("Inspect error:", err);
        }
    },

    async loadAnalytics() {
        if (!AppState.projectDir) return;
        const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        try {
            const data = await fetch(`/api/evaluation/analytics?project_dir=${encodeURIComponent(AppState.projectDir)}${this.selectedModel ? `&model_filename=${encodeURIComponent(this.selectedModel)}` : ""}`).then(r => r.json());
            if (data.hardware) set("eval-stat-hardware", `${data.hardware.device} (${data.hardware.vram_total_gb} GB)`);
            if (data.success && data.telemetry_verified) {
                set("eval-stat-loss-reduction", data.loss_reduction_percent != null ? `${data.loss_reduction_percent < 0 ? "+" : "−"}${Math.abs(data.loss_reduction_percent)}%` : "—");
                const lc = data.learning_check;  // same images and noise before and after: the reliable comparison
                if (lc) set("eval-stat-loss-reduction", `${lc.change_percent > 0 ? "+" : "−"}${Math.abs(lc.change_percent)}%`);
                set("eval-stat-loss-curve", `${data.initial_loss} → ${Number(data.final_loss).toFixed(4)} · ${data.total_steps || "?"} steps${data.epochs ? ` / ${data.epochs} epochs` : ""}${lc ? ` · fixed batch ${lc.loss_before.toFixed(4)} → ${lc.loss_after.toFixed(4)}` : ""}`);
                set("eval-stat-convergence", data.convergence_status);
            } else {
                set("eval-stat-loss-reduction", "—"); set("eval-stat-loss-curve", data.error || "No telemetry recorded for this file"); set("eval-stat-convergence", "no telemetry");
            }
        } catch (err) {
            console.error("Analytics error:", err);
        }
    },

    async loadPrompts(useLlm) {
        if (!AppState.projectDir) return;
        const container = document.getElementById("suggested-prompts-list");
        if (useLlm && container) container.insertAdjacentHTML("afterbegin", `<div id="llm-wait" style="color:var(--text-dim);font-size:0.8rem;">Asking the local LLM…</div>`);
        try {
            const modelQ = this.selectedModel ? `&model_filename=${encodeURIComponent(this.selectedModel)}` : "";
            const data = await fetch(`/api/evaluation/prompts?project_dir=${encodeURIComponent(AppState.projectDir)}&use_llm=${useLlm ? "true" : "false"}${modelQ}`).then(r => r.json());
            this.currentPrompts = data.prompts || [];
            if (!container) return;
            const esc = s => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;");
            const inf = data.inference_defaults || {};
            const head = `<div style="font-size: 0.76rem; color: var(--text-dim); padding: 0 2px 6px;">Model family: <strong>${esc(data.family || "unknown")}</strong> · ${esc(inf.sampler || "")} · ${inf.steps || "?"} steps · guidance ${inf.cfg || "?"} · strength ${(inf.recommended_scale_range || []).join("–")} · built from ${data.caption_count || 0} captions</div>`;
            container.innerHTML = head + this.currentPrompts.map((p, idx) => `
                <div class="prompt-card">
                    <div class="prompt-card-header">
                        <div class="prompt-category-title"><span>${esc(p.category)}</span></div>
                        <span class="prompt-specs-meta mono">strength ${p.recommended_lora_scale} · guidance ${p.cfg} · ${esc(p.source || "")}</span>
                    </div>
                    <div style="font-size: 0.78rem; color: var(--text-dim);">${esc(p.description)}</div>
                    <div class="prompt-text-box mono">${esc(p.positive)}</div>
                    ${p.negative ? `<div class="mono" style="font-size: 0.72rem; color: var(--text-dim);">negative: ${esc(p.negative)}</div>` : ""}
                    <div class="prompt-card-actions">
                        <button class="btn-secondary" style="min-height: 28px; font-size: 0.78rem;" onclick="window.Evaluation.copyPrompt(${idx})">Copy</button>
                        <button class="btn-primary" style="min-height: 28px; font-size: 0.78rem;" onclick="window.Evaluation.sendToBench(${idx})">Use</button>
                    </div>
                </div>`).join("");
            const input = document.getElementById("test-prompt-input");
            if (input && !input.value && this.currentPrompts.length) input.value = this.currentPrompts[0].positive;
            const negIn = document.getElementById("test-neg-prompt-input");
            if (negIn && inf.negative !== undefined) negIn.value = inf.negative || "";
        } catch (err) {
            console.error("Prompts load error:", err);
        }
    },

    copyPrompt(idx) {
        const p = this.currentPrompts[idx];
        if (!p) return;
        navigator.clipboard?.writeText(p.positive).then(() => showToast("Prompt copied", "success")).catch(() => showToast("Clipboard unavailable", "error"));
    },

    sendToBench(idx) {
        const p = this.currentPrompts[idx];
        if (!p) return;
        const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
        set("test-prompt-input", p.positive);
        if (p.negative) set("test-neg-prompt-input", p.negative);
        set("test-lora-scale", p.recommended_lora_scale);
        const sv = document.getElementById("test-lora-scale-val"); if (sv) sv.textContent = Number(p.recommended_lora_scale).toFixed(2);
        set("test-cfg-input", p.cfg); set("test-steps-input", p.steps || 25);
        document.getElementById("test-bench-viewport")?.scrollIntoView({ behavior: "smooth", block: "center" });
    },

    benchParams() {
        const v = id => document.getElementById(id)?.value;
        return {
            project_dir: AppState.projectDir,
            prompt: (v("test-prompt-input") || "").trim(),
            negative_prompt: (v("test-neg-prompt-input") || "").trim(),
            seed: parseInt(v("test-seed-input") || "42", 10),
            steps: parseInt(v("test-steps-input") || "25", 10),
            cfg: parseFloat(v("test-cfg-input") || "6"),
            model_filename: this.selectedModel,
            base_checkpoint: v("test-base-ckpt-select") || null,
            aspect_ratio: v("test-aspect-ratio") || "1:1",
        };
    },

    showError(viewport, title, msg) {
        if (viewport) viewport.innerHTML = `<div style="padding: 24px; text-align: center; color: var(--rose-accent);"><div style="font-size: 2rem; margin-bottom: 8px;"></div><h3>${title}</h3><p style="font-size: 0.85rem; color: #fde68a; max-width: 520px; margin: 8px auto;">${msg}</p></div>`;
    },

    async renderTestSample() {
        if (!AppState.projectDir) return showToast("No project selected", "error");
        const params = this.benchParams();
        if (!params.prompt) return showToast("Enter a prompt first", "error");
        params.lora_scale = parseFloat(document.getElementById("test-lora-scale")?.value || "0.85");
        const btn = document.getElementById("btn-render-test-cel");
        const viewport = document.getElementById("test-bench-viewport");
        document.getElementById("compare-summary").style.display = "none";
        if (btn) { btn.disabled = true; btn.textContent = " Rendering (first run loads the base model)…"; }
        try {
            const res = await fetch("/api/evaluation/test_render", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) });
            const data = await res.json();
            if (!res.ok || !data.success) throw new Error(data.detail || data.error || "Render failed");
            const media = data.video_file
                ? `<video controls autoplay loop muted src="/api/video/stream?video_path=${encodeURIComponent(data.video_file)}" style="max-width:100%;max-height:100%;"></video>`
                : `<img src="${data.image_base64}" alt="test render" id="test-cel-img" />`;
            if (viewport) viewport.innerHTML = `
                ${media}
                <div class="mono" style="position: absolute; bottom: 8px; right: 12px; background: rgba(10, 12, 16, 0.88); padding: 5px 10px; border-radius: 4px; font-size: 0.72rem; color: #fde68a; display: flex; gap: 8px;">
                    <span>${data.render_time_seconds}s</span><span>|</span><span>${data.resolution}</span><span>|</span><span>${data.base_checkpoint}</span><span>|</span><span style="color: ${data.lora_applied ? '#34d399' : '#38bdf8'};">${data.lora_status}</span>
                </div>`;
            const dl = document.getElementById("btn-download-test-cel");
            if (dl) { dl.style.display = "inline-flex"; dl.onclick = () => { const a = document.createElement("a"); a.href = data.image_base64; a.download = data.filename; a.click(); }; }
            showToast(`Rendered in ${data.render_time_seconds}s (${data.inference_engine})`, "success");
        } catch (err) {
            this.showError(viewport, "Render failed", err.message);
            showToast("Render failed: " + err.message, "error");
        } finally {
            if (btn) { btn.disabled = false; btn.textContent = " Render"; }
        }
    },

    async renderCompare() {
        if (!AppState.projectDir) return showToast("No project selected", "error");
        const params = this.benchParams();
        if (!params.prompt) return showToast("Enter a prompt first", "error");
        if (!this.selectedModel) return showToast("Select a LoRA to compare", "error");
        params.scales = (document.getElementById("test-compare-scales")?.value || "0,1").split(",").map(s => parseFloat(s.trim())).filter(n => !isNaN(n));
        const btn = document.getElementById("btn-compare-ab");
        const viewport = document.getElementById("test-bench-viewport");
        const summary = document.getElementById("compare-summary");
        if (btn) { btn.disabled = true; btn.textContent = `Rendering ${params.scales.length + (params.scales.includes(0) ? 0 : 1)} images…`; }
        if (viewport) viewport.innerHTML = `<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;min-height:250px;color:var(--text-dim);gap:10px;"><div class="pulse-dot" style="width:20px;height:20px;background:var(--amber-primary);"></div><div>Same seed at strengths ${params.scales.join(", ")}…</div></div>`;
        try {
            const res = await fetch("/api/evaluation/compare", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) });
            const data = await res.json();
            if (!res.ok || !data.success) throw new Error(data.detail || data.error || "Comparison failed");
            const cols = Math.min(4, data.renders.length);
            if (viewport) viewport.innerHTML = `<div style="display: grid; grid-template-columns: repeat(${cols}, 1fr); gap: 10px; width: 100%; padding: 6px;">` + data.renders.map(r => {
                const d = r.diff_vs_base;
                const isBase = r.lora_scale <= 0.001;
                return `
                    <div style="display:flex;flex-direction:column;background:rgba(10,12,16,0.85);border-radius:8px;overflow:hidden;border:1px solid ${isBase ? 'var(--border-color)' : 'var(--amber-primary)'};">
                        <div style="padding:5px 10px;font-size:0.76rem;font-weight:700;color:${isBase ? '#38bdf8' : '#fde68a'};display:flex;justify-content:space-between;"><span>${isBase ? "Base model" : `LoRA ${r.lora_scale.toFixed(2)}`}</span><span class="mono" style="color:var(--text-dim);font-weight:400;">${r.render_time_seconds}s</span></div>
                        ${r.video_file ? `<video controls loop muted src="/api/video/stream?video_path=${encodeURIComponent(r.video_file)}" style="width:100%;"></video>` : `<img src="${r.image_base64}" style="width:100%;object-fit:contain;" />`}
                        <div class="mono" style="padding:4px 8px;font-size:0.68rem;color:var(--text-dim);text-align:center;">${d ? `Δ ${d.pixel_diff_percent}% · hist ${d.histogram_distance}` : "reference"}</div>
                    </div>`;
            }).join("") + `</div>`;
            if (summary) { summary.style.display = "block"; summary.innerHTML = `<strong>Result:</strong> ${data.summary}. Pixel Δ is the mean absolute difference vs the base render on the same seed (0 % = identical). Judge quality by eye: does the subject appear only when the LoRA is on, and does the prompt still work at 1.0?`; }
            showToast("Comparison done.", "success");
        } catch (e) {
            this.showError(viewport, "Comparison failed", e.message);
            showToast("Comparison error: " + e.message, "error");
        } finally {
            if (btn) { btn.disabled = false; btn.textContent = " Compare base vs LoRA"; }
        }
    },

    async deployToComfyUI() {
        if (!AppState.projectDir) return;
        const btn = document.getElementById("btn-deploy-comfyui");
        if (btn) { btn.disabled = true; btn.textContent = " Deploying…"; }
        try {
            const res = await fetch("/api/evaluation/deploy_comfyui", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_dir: AppState.projectDir, model_filename: this.selectedModel }) });
            const data = await res.json();
            if (!res.ok || !data.success) throw new Error(data.detail || data.error || "deploy failed");
            showToast(data.message, "success");
            const el = document.getElementById("eval-comfy-status");
            if (el) { el.className = "eval-badge badge-optimal"; el.textContent = "Deployed in ComfyUI"; }
        } catch (err) {
            showToast("Deploy failed: " + err.message, "error");
        } finally {
            if (btn) { btn.disabled = false; btn.textContent = " Deploy to ComfyUI"; }
        }
    }
};

document.addEventListener("DOMContentLoaded", () => window.Evaluation.init());
