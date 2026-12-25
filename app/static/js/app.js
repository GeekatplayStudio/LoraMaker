// Global Application State & Controller
const AppState = {
    currentProject: null,
    projectDir: null,
    videoPath: null,
    videoInfo: null,
    currentFrameIndex: 0,
    totalFrames: 0,
    fps: 24.0,
    isPlaying: false,
    bestVisionModel: null,
    datasetCount: 0
};
window.AppState = AppState;

// Global helper: Show toast message
// ---- background jobs: say what is happening right now -------------------------------------------------
// The server reports a stage ("phase"), the file it is on and how long the stage has lasted.  These helpers
// turn that into one line, so a quiet job never looks like a dead one.
const JOB_PHASES = {
    checking: "Checking Ollama",
    sending: "Sending the image to Ollama",
    waiting: "Ollama is loading the model / reading the image",
    thinking: "The model is thinking",
    writing: "The model is writing the caption",
    finished: "Finished",
};

function formatSeconds(sec) {
    sec = Math.max(0, Math.round(sec || 0));
    if (sec < 60) return `${sec} s`;
    const m = Math.floor(sec / 60), s = sec % 60;
    return m < 60 ? `${m} min ${String(s).padStart(2, "0")} s` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

// One line: stage, file, time in this stage.  Empty when the job has no caption stage.
function describeJobNow(job) {
    const st = job.state || {};
    if (!st.phase || st.phase === "finished") return "";
    // while checking, the server's own line says which check ("Loading <model> into memory...")
    let text = st.phase === "checking" && job.message ? job.message : (JOB_PHASES[st.phase] || st.phase);
    if (st.current_file) text += `: ${st.current_file}`;
    if (st.index && st.total) text += ` (image ${st.index} of ${st.total})`;
    if (st.phase === "writing" && st.tokens) text += `, ${st.tokens} words so far`;
    if (st.phase_seconds != null) text += `, ${formatSeconds(st.phase_seconds)}`;
    return text;
}

// Null, or a warning when a stage is taking suspiciously long.
function describeJobConcern(job) {
    const st = job.state || {};
    const t = st.phase_seconds || 0;
    if (job.status !== "running") return null;
    if ((st.phase === "waiting" || st.phase === "checking") && t > 150) return "Ollama has not answered for a long time. It may be stuck; the job stops by itself at 3 minutes and says why.";
    if ((st.phase === "waiting" || st.phase === "checking") && t > 45) return "Still waiting for Ollama. The first image is slow while the model loads; later ones are faster.";
    if (st.processor && st.processor !== "GPU") return `The model runs on the ${st.processor}, so each image is slow. Free graphics memory (close other AI programs) and restart Ollama to use the GPU.`;
    return null;
}

function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;

    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    const consoleBtn = type === "error"
        ? `<button type="button" onclick="if(window.DiagnosticsConsole) DiagnosticsConsole.openModal();" style="background: rgba(239, 68, 68, 0.25); border: 1px solid rgba(239, 68, 68, 0.5); color: #fca5a5; padding: 3px 8px; border-radius: 4px; font-size: 0.72rem; cursor: pointer; margin-left: 8px; font-weight: 600; white-space: nowrap;">View Console</button>`
        : '';
    toast.innerHTML = `<span style="flex: 1; word-break: break-word;">${message}</span>${consoleBtn}`;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transform = "translateX(100%)";
        setTimeout(() => toast.remove(), 300);
    }, type === "error" ? 6500 : 3500);
}

// Navigation Tab Switcher
function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.classList.toggle("active", btn.getAttribute("data-tab") === tabId);
    });
    document.querySelectorAll(".workspace-panel").forEach(panel => {
        panel.classList.toggle("active", panel.id === `tab-${tabId}`);
    });

    if (tabId === "gallery") {
        if (window.Gallery) window.Gallery.refresh();
    } else if (tabId === "training") {
        if (window.Training) window.Training.audit();
    } else if (tabId === "evaluation") {
        if (window.Evaluation) window.Evaluation.load();
    }
}

// Global initialization
document.addEventListener("DOMContentLoaded", async () => {
    // Tab event listeners
    document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });

    // Check Ollama and available models
    try {
        const res = await fetch("/api/captions/models");
        const data = await res.json();
        const modelBadge = document.getElementById("model-indicator-text");
        const modelSelect = document.getElementById("vision-model-select");
        AppState.bestVisionModel = data.best_vision_model || null;
        if (!data.ollama_online) {
            if (modelBadge) modelBadge.textContent = "Ollama: offline";
            if (modelSelect) modelSelect.innerHTML = '<option value="">Ollama not reachable</option>';
        } else if (!data.vision_models || data.vision_models.length === 0) {
            if (modelBadge) modelBadge.textContent = "Ollama: no vision model";
            if (modelSelect) modelSelect.innerHTML = '<option value="">No vision model — run: ollama pull qwen2.5vl:7b</option>';
        } else {
            if (modelBadge) modelBadge.textContent = `Ollama: ${data.best_vision_model}`;
            if (modelSelect) {
                modelSelect.innerHTML = "";
                data.vision_models.forEach(m => {
                    const opt = document.createElement("option");
                    opt.value = m.name;
                    opt.textContent = `${m.name} (${m.size_gb} GB)`;
                    if (m.name === data.best_vision_model) opt.selected = true;
                    modelSelect.appendChild(opt);
                });
            }
        }
    } catch (e) {
        console.warn("Could not query Ollama models:", e);
        const modelBadge = document.getElementById("model-indicator-text");
        if (modelBadge) modelBadge.textContent = "Ollama: unknown";
    }

    // Load projects list
    await loadProjectsList();

    // Setup global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
        // Ignore if user is typing in input or textarea
        if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
            return;
        }

        if (e.key === "ArrowLeft") {
            e.preventDefault();
            if (e.shiftKey) {
                if (window.Scrubber) window.Scrubber.stepFrames(-10);
            } else {
                if (window.Scrubber) window.Scrubber.stepFrames(-1);
            }
        } else if (e.key === "ArrowRight") {
            e.preventDefault();
            if (e.shiftKey) {
                if (window.Scrubber) window.Scrubber.stepFrames(10);
            } else {
                if (window.Scrubber) window.Scrubber.stepFrames(1);
            }
        } else if (e.code === "Space") {
            e.preventDefault();
            if (window.Scrubber) window.Scrubber.togglePlay();
        } else if (e.key.toLowerCase() === "c") {
            e.preventDefault();
            if (window.Scrubber) window.Scrubber.cutCurrentFrame();
        }
    });

    // Setup New Project Modal
    const newProjBtn = document.getElementById("btn-new-project");
    const modal = document.getElementById("new-project-modal");
    const cancelModal = document.getElementById("btn-cancel-modal");
    const formModal = document.getElementById("form-new-project");

    if (newProjBtn && modal) {
        newProjBtn.addEventListener("click", () => modal.classList.add("active"));
    }
    if (cancelModal && modal) {
        cancelModal.addEventListener("click", () => modal.classList.remove("active"));
    }

    // Creative Presets Handling
    const presetChips = document.querySelectorAll(".preset-chip");
    const presetsMap = {
        "photoreal_portrait": { proj: "Portrait_Project", char: "Person", trigger: "person_v1", type: "person", res: "1024", desc: "photograph, natural skin texture, realistic lighting", subj: "" },
        "anime_manga":        { proj: "Anime_Character", char: "Hero", trigger: "hero_anime_v1", type: "character", res: "1024", desc: "anime illustration, clean cel shading, crisp line art", subj: "" },
        "stylized_3d":        { proj: "Stylized3D_Character", char: "Milo", trigger: "milo_3d_v1", type: "character", res: "1024", desc: "stylized 3D render, subsurface scattering, soft studio lighting", subj: "" },
        "vintage_cartoon":    { proj: "Vintage_Animation", char: "Toon", trigger: "toon_vintage_v1", type: "character", res: "1024", desc: "vintage cel animation, ink outlines, film grain", subj: "" },
        "environment_concept":{ proj: "Concept_World", char: "Citadel", trigger: "citadel_world_v1", type: "environment", res: "1024", desc: "concept art, matte painting, cinematic composition", subj: "" },
        "product_design":     { proj: "Product_Shoot", char: "Product", trigger: "product_v1", type: "product", res: "1024", desc: "studio product photography, softbox lighting, clean backdrop", subj: "" }
    };

    presetChips.forEach(chip => {
        chip.addEventListener("click", () => {
            presetChips.forEach(c => c.classList.remove("active"));
            chip.classList.add("active");
            const key = chip.getAttribute("data-preset");
            const p = presetsMap[key];
            if (p) {
                const setV = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
                setV("modal-proj-name", p.proj); setV("modal-char-name", p.char); setV("modal-trigger-token", p.trigger);
                setV("modal-style-desc", p.desc); setV("modal-subject-type", p.type); setV("modal-base-resolution", p.res); setV("modal-subject-desc", p.subj);
            }
        });
    });

    if (formModal) {
        formModal.addEventListener("submit", async (e) => {
            e.preventDefault();
            const projName = document.getElementById("modal-proj-name").value.trim();
            const charName = document.getElementById("modal-char-name").value.trim();
            const triggerToken = (document.getElementById("modal-trigger-token")?.value || charName).trim();
            const styleDesc = document.getElementById("modal-style-desc").value.trim();

            try {
                const res = await fetch("/api/projects/init", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        project_name: projName,
                        character_name: charName,
                        trigger_token: triggerToken,
                        style_description: styleDesc,
                        subject_type: document.getElementById("modal-subject-type")?.value || "character",
                        subject_description: (document.getElementById("modal-subject-desc")?.value || "").trim(),
                        base_resolution: parseInt(document.getElementById("modal-base-resolution")?.value || "1024", 10)
                    })
                });
                const data = await res.json();
                if (data.success) {
                    showToast(`Project '${projName}' created.`, "success");
                    modal.classList.remove("active");
                    await loadProjectsList(data.project_dir);
                } else {
                    showToast("Failed to create project: " + (data.detail || "unknown error"), "error");
                }
            } catch (err) {
                showToast("Failed to initialize project: " + err, "error");
            }
        });
    }

    // Hardware Auto-Detection & Modal
    initHardwareProfile();

    // About Geekatplay Studio Modal
    initAboutModal();

    // System Storage & Paths Settings Modal
    if (window.SettingsManager) {
        window.SettingsManager.init();
    }
});

// Initialize Hardware Auto-Detection
async function initHardwareProfile() {
    const badgeText = document.getElementById("hw-badge-text");
    const badge = document.getElementById("hw-status-badge");
    const hwModal = document.getElementById("hardware-modal");
    const closeHwBtn = document.getElementById("btn-close-hw-modal");

    try {
        const res = await fetch("/api/system/hardware");
        const hw = await res.json();
        AppState.hardware = hw;

        if (badgeText) {
            badgeText.textContent = `${hw.device_name.replace("NVIDIA GeForce ", "")} (${hw.total_vram_gb}GB) • ${hw.tier_name.split(" ")[0]} Tier`;
        }

        // Fill hardware modal fields
        const elGpu = document.getElementById("hw-modal-gpu-name");
        const elTier = document.getElementById("hw-modal-tier-badge");
        const elVram = document.getElementById("hw-modal-vram");
        const elRam = document.getElementById("hw-modal-ram");
        const elRecBatch = document.getElementById("hw-rec-batch");
        const elRecPrec = document.getElementById("hw-rec-prec");
        const elRecModels = document.getElementById("hw-rec-models");

        if (elGpu) elGpu.textContent = hw.device_name;
        if (elTier) {
            elTier.textContent = hw.tier_name;
            elTier.style.color = hw.badge_color;
            elTier.style.borderColor = hw.badge_color;
        }
        if (elVram) elVram.textContent = `${hw.total_vram_gb} GB (${hw.free_vram_gb} GB Free)`;
        if (elRam) elRam.textContent = `${hw.system_ram_gb} GB (${hw.available_ram_gb} GB Available)`;
        if (elRecBatch) elRecBatch.textContent = `${hw.recommendations.batch_size} (Grad Accum: ${hw.recommendations.gradient_accumulation_steps})`;
        if (elRecPrec) elRecPrec.textContent = `${hw.recommendations.mixed_precision.toUpperCase()} (Optimizer: ${hw.recommendations.optimizer})`;
        if (elRecModels) elRecModels.textContent = hw.recommendations.recommended_models.join(", ");

        if (badge && hwModal) {
            badge.addEventListener("click", () => hwModal.classList.add("active"));
        }
        if (closeHwBtn && hwModal) {
            closeHwBtn.addEventListener("click", () => hwModal.classList.remove("active"));
        }
    } catch (e) {
        console.warn("Could not query hardware profile:", e);
        if (badgeText) badgeText.textContent = "Hardware: Ready";
    }
}

// Initialize About Geekatplay Studio Modal
function initAboutModal() {
    const aboutBtn = document.getElementById("btn-about");
    const aboutModal = document.getElementById("about-modal");
    const closeAboutBtn = document.getElementById("btn-close-about-modal");

    if (aboutBtn && aboutModal) {
        aboutBtn.addEventListener("click", () => aboutModal.classList.add("active"));
    }
    if (closeAboutBtn && aboutModal) {
        closeAboutBtn.addEventListener("click", () => aboutModal.classList.remove("active"));
    }
}

// Load projects list
async function loadProjectsList(selectPath = null) {
    try {
        const res = await fetch("/api/projects/list");
        const data = await res.json();
        const select = document.getElementById("project-selector");
        if (!select) return;

        select.innerHTML = '<option value="">-- Select project --</option>';
        data.projects.forEach(p => {
            const opt = document.createElement("option");
            opt.value = p.project_dir;
            opt.textContent = `${p.project_name} · ${p.trigger_token || p.character_name} · ${p.total_frames} img`;
            if (selectPath && p.project_dir === selectPath) {
                opt.selected = true;
            }
            select.appendChild(opt);
        });

        // Auto select first if available and none selected
        if (!selectPath && data.projects.length > 0) {
            select.value = data.projects[0].project_dir;
            setActiveProject(data.projects[0].project_dir);
        } else if (selectPath) {
            setActiveProject(selectPath);
        }

        if (!select.dataset.bound) {
            select.dataset.bound = "1";
            select.addEventListener("change", (e) => { if (e.target.value) setActiveProject(e.target.value); });
        }
    } catch (e) {
        console.warn("Could not load projects list:", e);
    }
}

// Set active project
async function setActiveProject(projectDir) {
    AppState.projectDir = projectDir;
    try {
        const res = await fetch(`/api/projects/info?project_dir=${encodeURIComponent(projectDir)}`);
        const data = await res.json();
        AppState.currentProject = data.metadata;

        const charBadge = document.getElementById("char-indicator-text");
        if (charBadge && data.metadata) {
            charBadge.textContent = `Character: [${data.metadata.trigger_token || data.metadata.character_name}]`;
        }

        // Fill default token inputs in scrubber
        const tokenInput = document.getElementById("char-token-input");
        if (tokenInput && data.metadata) tokenInput.value = data.metadata.trigger_token || "";
        const styleInput = document.getElementById("style-token-input");
        if (styleInput && data.metadata) styleInput.value = data.metadata.style_token || "";
        const resSel = document.getElementById("extract-resolution");
        if (resSel && data.metadata && data.metadata.base_resolution) resSel.value = String(data.metadata.base_resolution);
        AppState.datasetCount = data.dataset ? data.dataset.total_count : 0;
        if (window.Scrubber) window.Scrubber.refreshProjectVideos();

        showToast(`Project: ${data.metadata ? data.metadata.project_name : 'Project'}`, "info");

        if (window.Gallery) window.Gallery.refresh();
        if (window.Training) window.Training.audit();
        if (window.Evaluation) window.Evaluation.load();
    } catch (e) {
        console.warn("Could not set active project:", e);
    }
}

window.describeJobNow = describeJobNow;
window.describeJobConcern = describeJobConcern;
window.formatSeconds = formatSeconds;
