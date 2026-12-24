/* PolicyPilot AI — Interactive Multi-Agent Insurance Platform Frontend */

(() => {
  const TIER1 = new Set([
    "mumbai", "delhi", "new delhi", "ncr", "bengaluru", "bangalore",
    "hyderabad", "chennai", "kolkata", "pune", "ahmedabad", "gurgaon", "gurugram", "noida",
  ]);
  const TIER2 = new Set([
    "jaipur", "lucknow", "chandigarh", "kochi", "indore", "surat", "nagpur",
    "coimbatore", "vadodara", "visakhapatnam", "bhopal", "patna", "bhubaneswar",
    "thiruvananthapuram", "mysuru", "mysore", "nashik", "rajkot", "madurai",
  ]);

  const state = {
    policies: [],
    selectedPolicies: new Set(),
    premiumOverrides: {},
    peds: new Set(["diabetes"]),
    lastResult: null,
    drawer: { policyName: "", pageNumber: 1, totalPages: 1, highlight: "" },
    isComparing: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const els = {
    statusPill: $("status-pill"),
    statusText: $("status-text"),
    useLlmToggle: $("use-llm-toggle"),
    themeToggleBtn: $("theme-toggle-btn"),
    themeIcon: $("theme-icon"),
    themeLabel: $("theme-label"),
    loadSamplesBtn: $("load-samples-btn"),
    heroCompareBtn: $("hero-compare-btn"),
    heroUploadBtn: $("hero-upload-btn"),
    dropZone: $("drop-zone"),
    pdfInput: $("pdf-input"),
    uploadStatus: $("upload-status"),
    selectAllPolicies: $("select-all-policies"),
    selectedCount: $("selected-count"),
    totalPoliciesCount: $("total-policies-count"),
    refreshPoliciesBtn: $("refresh-policies-btn"),
    policyList: $("policy-list"),
    ageRange: $("age-range"),
    ageInput: $("age-input"),
    ageDisplay: $("age-display"),
    cityInput: $("city-input"),
    cityTierBadge: $("city-tier-badge"),
    familySizeInput: $("family-size-input"),
    budgetInput: $("budget-input"),
    customPedInput: $("custom-ped-input"),
    addPedBtn: $("add-ped-btn"),
    activePedTags: $("active-ped-tags"),
    profileForm: $("profile-form"),
    compareBtn: $("compare-btn"),
    liveBanner: $("live-activity-banner"),
    liveBannerText: $("live-activity-text"),
    emptyState: $("empty-state"),
    resultsDashboard: $("results-dashboard"),
    winnerName: $("winner-name"),
    winnerSummary: $("winner-summary"),
    winner5yrCost: $("winner-5yr-cost"),
    winnerCsr: $("winner-csr"),
    winnerBill: $("winner-bill"),
    winnerBullets: $("winner-bullets"),
    costChart: $("cost-chart"),
    simBillRange: $("sim-bill-range"),
    simBillDisplay: $("sim-bill-display"),
    simRoomUpgrade: $("sim-room-upgrade"),
    simResults: $("sim-results"),
    comparisonTbody: $("comparison-tbody"),
    evidenceGrid: $("evidence-grid"),
    warningsList: $("warnings-list"),
    qaThread: $("qa-thread"),
    qaForm: $("qa-form"),
    qaInput: $("qa-input"),
    qaSubmitBtn: $("qa-submit-btn"),
    drawerBackdrop: $("page-drawer-backdrop"),
    pageDrawer: $("page-drawer"),
    drawerTitle: $("drawer-title"),
    drawerSubtitle: $("drawer-subtitle"),
    drawerBody: $("drawer-body"),
    drawerPrevBtn: $("drawer-prev-btn"),
    drawerNextBtn: $("drawer-next-btn"),
    drawerCloseBtn: $("drawer-close-btn"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatINR(num) {
    if (typeof num !== "number" || Number.isNaN(num)) return "—";
    return "₹" + Math.round(num).toLocaleString("en-IN");
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 KB";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function cityToTier(city) {
    const clean = (city || "").trim().toLowerCase();
    if (TIER1.has(clean) || clean === "tier1" || clean === "tier 1") return "Tier 1";
    if (TIER2.has(clean) || clean === "tier2" || clean === "tier 2") return "Tier 2";
    return "Tier 3";
  }

  function updateCityBadge() {
    const tier = cityToTier(els.cityInput.value);
    els.cityTierBadge.textContent = tier;
    els.cityTierBadge.className = "tier-badge " + (
      tier === "Tier 1" ? "tier-1" : tier === "Tier 2" ? "tier-2" : "tier-3"
    );
  }

  // Initialization & Backend Sync
  async function loadStatus() {
    try {
      const resp = await fetch("/status");
      if (!resp.ok) throw new Error("Status unavailable");
      const data = await resp.json();
      els.statusPill.classList.remove("error");
      const aiLabel = data.gemini_configured ? "Gemini Ready" : "Offline RAG";
      const mlSource = data.ml_model?.dataset_source?.includes("meps")
        ? "MEPS 2023"
        : "ML Ready";
      const decileR2 = data.ml_model?.metrics?.actuarial_decile_r2;
      els.statusText.textContent = `${mlSource} • ${data.csr_source || "IRDAI"} • ${aiLabel}`;
      if (typeof decileR2 === "number") {
        els.statusPill.title = `MEPS 2023 (${data.ml_model.n_rows} patients) • Actuarial Risk-Decile Calibration R²: ${(decileR2 * 100).toFixed(2)}%`;
      }
      if (!data.gemini_configured) {
        els.useLlmToggle.checked = false;
        els.useLlmToggle.disabled = true;
        els.useLlmToggle.parentElement.title = "Set GEMINI_API_KEY in .env to enable Gemini Deep AI";
      }
    } catch {
      els.statusPill.classList.add("error");
      els.statusText.textContent = "Server disconnected";
    }
  }

  async function loadIndexedPolicies(preserveSelection = true) {
    try {
      const resp = await fetch("/policies/indexed");
      if (!resp.ok) throw new Error("Failed to load indexed policies");
      const data = await resp.json();
      const all = data.policies || [];
      // Prefer disk PDFs when available so stale ghost indexes don't clutter selection
      const hasDiskFiles = all.some((p) => p.has_pdf_file);
      state.policies = hasDiskFiles ? all.filter((p) => p.has_pdf_file) : all;

      if (!preserveSelection || state.selectedPolicies.size === 0) {
        state.selectedPolicies = new Set(state.policies.map((p) => p.policy_name));
      } else {
        const validNames = new Set(state.policies.map((p) => p.policy_name));
        state.selectedPolicies = new Set(
          [...state.selectedPolicies].filter((n) => validNames.has(n))
        );
      }

      renderPolicyList();
    } catch (err) {
      els.policyList.innerHTML = `<div class="empty-mini">Error loading policies: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderPolicyList() {
    const total = state.policies.length;
    const selectedCount = state.selectedPolicies.size;
    els.totalPoliciesCount.textContent = String(total);
    els.selectedCount.textContent = String(selectedCount);
    els.selectAllPolicies.checked = total > 0 && selectedCount === total;
    els.compareBtn.disabled = selectedCount === 0 || state.isComparing;
    if (els.heroCompareBtn) {
      els.heroCompareBtn.disabled = selectedCount === 0 || state.isComparing;
    }

    if (total === 0) {
      els.policyList.innerHTML = `
        <div class="empty-mini">
          No PDFs uploaded yet. Drag &amp; drop insurance PDFs above or click <strong>Load Sample PDFs</strong>.
        </div>`;
      return;
    }

    els.policyList.innerHTML = state.policies
      .map((p) => {
        const checked = state.selectedPolicies.has(p.policy_name);
        const quoteVal = state.premiumOverrides[p.policy_name] ?? "";
        return `
          <div class="policy-item ${checked ? "selected" : ""}" data-policy="${escapeHtml(p.policy_name)}">
            <div class="policy-item-top">
              <label class="policy-item-check">
                <input type="checkbox" class="policy-checkbox" value="${escapeHtml(p.policy_name)}" ${checked ? "checked" : ""} />
                <div>
                  <div class="policy-item-name">${escapeHtml(p.policy_name)}</div>
                  <div class="policy-item-meta">
                    <span class="meta-tag">${p.page_count || "?"} pages</span>
                    <span class="meta-tag">${p.chunk_count} chunks</span>
                    ${p.file_size_bytes ? `<span class="meta-tag">${formatBytes(p.file_size_bytes)}</span>` : ""}
                  </div>
                </div>
              </label>
              <button type="button" class="policy-delete-btn" data-delete="${escapeHtml(p.policy_name)}" title="Remove policy">✕</button>
            </div>
            <div class="policy-quote-row">
              <span>Optional Quote (₹/yr):</span>
              <input
                type="number"
                min="0"
                step="500"
                class="policy-quote-input"
                data-quote-policy="${escapeHtml(p.policy_name)}"
                value="${escapeHtml(quoteVal)}"
                placeholder="Auto / Budget"
              />
            </div>
          </div>
        `;
      })
      .join("");

    // Bind policy list events
    els.policyList.querySelectorAll(".policy-checkbox").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedPolicies.add(cb.value);
        else state.selectedPolicies.delete(cb.value);
        renderPolicyList();
      });
    });

    els.policyList.querySelectorAll(".policy-quote-input").forEach((inp) => {
      inp.addEventListener("input", () => {
        const pname = inp.dataset.quotePolicy;
        const val = parseFloat(inp.value);
        if (!Number.isNaN(val) && val > 0) {
          state.premiumOverrides[pname] = val;
        } else {
          delete state.premiumOverrides[pname];
        }
      });
    });

    els.policyList.querySelectorAll("[data-delete]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pname = btn.dataset.delete;
        btn.disabled = true;
        try {
          const resp = await fetch(`/policies/${encodeURIComponent(pname)}`, { method: "DELETE" });
          if (!resp.ok) throw new Error("Delete failed");
          state.selectedPolicies.delete(pname);
          delete state.premiumOverrides[pname];
          await loadIndexedPolicies(true);
        } catch (err) {
          showUploadStatus(`Could not delete ${pname}: ${err.message}`, true);
        }
      });
    });
  }

  function showUploadStatus(msg, isError = false) {
    els.uploadStatus.textContent = msg;
    els.uploadStatus.classList.remove("hidden", "error");
    if (isError) els.uploadStatus.classList.add("error");
  }

  async function uploadPdfFiles(fileList) {
    const files = [...fileList].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (files.length === 0) {
      showUploadStatus("Please choose one or more .pdf files.", true);
      return;
    }

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));
    showUploadStatus(`Uploading & indexing ${files.length} PDF(s) into ChromaDB...`);

    try {
      const resp = await fetch("/upload-policies", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Upload failed");

      (data.uploaded_details || []).forEach((d) => state.selectedPolicies.add(d.policy_name));
      const totalPages = (data.uploaded_details || []).reduce((acc, d) => acc + (d.page_count || 0), 0);
      showUploadStatus(
        `Indexed ${data.uploaded_files.length} PDF(s) (${totalPages} pages, ${data.total_chunks} total chunks).`
      );
      await loadIndexedPolicies(true);
    } catch (err) {
      showUploadStatus(`Upload error: ${err.message}`, true);
    }
  }

  // PED Chips & Tags
  function renderPeds() {
    document.querySelectorAll("#ped-chips .chip-btn").forEach((btn) => {
      const ped = btn.dataset.ped;
      btn.classList.toggle("active", state.peds.has(ped));
    });

    const customOnly = [...state.peds].filter(
      (p) => !["diabetes", "hypertension", "asthma", "thyroid", "cardiac"].includes(p)
    );
    els.activePedTags.innerHTML = customOnly
      .map(
        (p) => `<span class="ped-tag">${escapeHtml(p)} <button type="button" data-remove-ped="${escapeHtml(p)}">×</button></span>`
      )
      .join("");

    els.activePedTags.querySelectorAll("[data-remove-ped]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.peds.delete(btn.dataset.removePed);
        renderPeds();
      });
    });
  }

  function addCustomPed() {
    const val = els.customPedInput.value.trim().toLowerCase();
    if (!val) return;
    state.peds.add(val);
    els.customPedInput.value = "";
    renderPeds();
  }

  // Pipeline UI Updates
  function resetAgentNodes() {
    const defaults = [
      "Normalizes age, city tier & PEDs",
      "ChromaDB RAG & trap extraction",
      "5-yr bill forecast & CSR scoring",
      "Plain-English pick & warnings",
    ];
    for (let i = 1; i <= 4; i++) {
      const node = $(`agent-node-${i}`);
      node.dataset.status = "idle";
      node.querySelector(".agent-state").textContent = "Waiting";
      node.querySelector(".agent-summary").textContent = defaults[i - 1];
    }
  }

  function handleStreamEvent(evt) {
    if (evt.event === "agent_start") {
      const node = $(`agent-node-${evt.step}`);
      if (node) {
        node.dataset.status = "running";
        node.querySelector(".agent-state").textContent = "Running...";
        node.querySelector(".agent-summary").textContent = evt.detail || "Working...";
      }
      els.liveBannerText.textContent = `[Agent ${evt.step}/4] ${evt.title}: ${evt.detail}`;
    } else if (evt.event === "agent_progress") {
      const node = $(`agent-node-${evt.step}`);
      if (node) {
        node.querySelector(".agent-state").textContent = `${evt.current}/${evt.total}`;
        node.querySelector(".agent-summary").textContent = evt.detail;
      }
      els.liveBannerText.textContent = `[Agent 2/4] (${evt.current}/${evt.total}) ${evt.detail}`;
    } else if (evt.event === "agent_complete") {
      const node = $(`agent-node-${evt.step}`);
      if (node) {
        node.dataset.status = "done";
        node.querySelector(".agent-state").textContent = `${evt.duration_ms}ms ✓`;
        node.querySelector(".agent-summary").textContent = evt.summary;
      }
    } else if (evt.event === "complete") {
      state.lastResult = evt.data;
      renderResults(evt.data);
    } else if (evt.event === "error") {
      throw new Error(evt.detail || "Workflow error");
    }
  }

  async function runComparison(e) {
    if (e) e.preventDefault();
    const selected = [...state.selectedPolicies];
    if (selected.length === 0) {
      showUploadStatus("Select at least one policy PDF to compare.", true);
      return;
    }

    const overrides = {};
    selected.forEach((name) => {
      if (state.premiumOverrides[name] > 0) overrides[name] = state.premiumOverrides[name];
    });

    const payload = {
      age: parseInt(els.ageInput.value, 10) || 45,
      city: els.cityInput.value.trim() || "Delhi",
      family_size: parseInt(els.familySizeInput.value, 10) || 1,
      pre_existing_conditions: [...state.peds],
      annual_budget: parseFloat(els.budgetInput.value) || 25000,
      policy_names: selected,
      use_llm: els.useLlmToggle.checked,
      premium_overrides: Object.keys(overrides).length ? overrides : null,
    };

    state.isComparing = true;
    els.compareBtn.disabled = true;
    resetAgentNodes();
    els.liveBanner.classList.remove("hidden");
    els.liveBannerText.textContent = "Launching 4-Agent LangGraph Pipeline...";

    try {
      const resp = await fetch("/compare/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`Server error (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";
        for (const chunk of parts) {
          const line = chunk.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const evt = JSON.parse(line.slice(6));
          handleStreamEvent(evt);
        }
      }
    } catch (err) {
      els.liveBannerText.textContent = `Error: ${err.message}`;
      showUploadStatus(`Comparison failed: ${err.message}`, true);
    } finally {
      state.isComparing = false;
      els.compareBtn.disabled = state.selectedPolicies.size === 0;
      setTimeout(() => {
        if (!state.isComparing) els.liveBanner.classList.add("hidden");
      }, 600);
    }
  }

  // Results Rendering
  function renderResults(data) {
    els.emptyState.classList.add("hidden");
    els.resultsDashboard.classList.remove("hidden");
    els.resultsDashboard.scrollIntoView({ behavior: "smooth", block: "start" });

    const rec = data.recommendation;
    const rankings = data.cost_rankings || [];
    const reports = data.trap_reports || [];
    const topRank = rankings[0] || {};

    els.winnerName.textContent = rec.best_policy;
    els.winnerSummary.textContent = rec.plain_english_summary;
    els.winner5yrCost.textContent = formatINR(topRank.real_5yr_expected_cost);
    els.winnerCsr.textContent = topRank.claim_settlement_ratio != null
      ? `${Math.round(topRank.claim_settlement_ratio * 100)}% (${topRank.reliability_risk_label})`
      : "—";
    els.winnerBill.textContent = formatINR(topRank.predicted_5yr_bill_inr);

    els.winnerBullets.innerHTML = (rec.why_best_bullets || [])
      .map((b) => `<li>${escapeHtml(b)}</li>`)
      .join("");

    renderCostChart(rankings);
    renderSimulator();
    renderComparisonTable(rec.side_by_side_comparison || []);
    renderEvidenceCards(reports);
    renderWarnings(rec.what_is_not_covered_warnings || []);
  }

  function renderCostChart(rankings) {
    if (!rankings.length) {
      els.costChart.innerHTML = `<div class="empty-mini">No cost rankings available.</div>`;
      return;
    }
    const maxCost = Math.max(...rankings.map((r) => r.real_5yr_expected_cost), 1);

    els.costChart.innerHTML = rankings
      .map((r) => {
        const fiveYrPrem = r.annual_premium * 5;
        const expectedOop = Math.max(0, r.real_5yr_expected_cost - fiveYrPrem);
        const premPct = (fiveYrPrem / maxCost) * 100;
        const oopPct = (expectedOop / maxCost) * 100;
        return `
          <div class="chart-row">
            <div class="chart-row-head">
              <span>#${r.rank} ${escapeHtml(r.policy_name)}</span>
              <span>${formatINR(r.real_5yr_expected_cost)}</span>
            </div>
            <div class="chart-bar-track" title="5-yr Premiums: ${formatINR(fiveYrPrem)} + Expected OOP: ${formatINR(expectedOop)}">
              <div class="chart-bar-prem" style="width:${premPct.toFixed(1)}%"></div>
              <div class="chart-bar-oop" style="width:${oopPct.toFixed(1)}%"></div>
            </div>
            <div class="chart-sub">
              Premiums (5 yrs): ${formatINR(fiveYrPrem)} • Expected OOP Deduction: ${formatINR(expectedOop)}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderSimulator() {
    const bill = parseInt(els.simBillRange.value, 10) || 300000;
    const roomUpgrade = els.simRoomUpgrade.checked;
    els.simBillDisplay.textContent = formatINR(bill);

    if (!state.lastResult) return;
    const reportsByName = Object.fromEntries(
      (state.lastResult.trap_reports || []).map((r) => [r.policy_name, r])
    );

    const rows = (state.lastResult.cost_rankings || []).map((rank) => {
      const rep = reportsByName[rank.policy_name] || {};
      const copayRate = typeof rep.copay_percent === "number" ? rep.copay_percent / 100 : 0.10;
      const consRate = rep.consumables_covered === true ? 0 : rep.consumables_covered === false ? 0.10 : 0.05;

      let roomPenaltyRate = 0;
      const roomLower = String(rep.room_rent_limit || "Not specified").toLowerCase();
      if (roomUpgrade) {
        if (roomLower.includes("no cap") || roomLower.includes("no room rent") || roomLower.includes("at actuals")) {
          roomPenaltyRate = 0;
        } else if (/\d/.test(roomLower)) {
          roomPenaltyRate = 0.25;
        } else if (roomLower.includes("single") || roomLower.includes("private")) {
          roomPenaltyRate = 0.12;
        } else {
          roomPenaltyRate = 0.15;
        }
      }

      const copayCut = bill * copayRate;
      const consCut = bill * consRate;
      const roomCut = bill * roomPenaltyRate;
      const youPay = Math.min(bill, Math.round(copayCut + consCut + roomCut));
      const insurerPays = Math.max(0, bill - youPay);

      return {
        policyName: rank.policy_name,
        youPay,
        insurerPays,
        notes: [
          `Co-pay: ${formatINR(copayCut)}`,
          `Consumables: ${formatINR(consCut)}`,
          roomUpgrade ? `Room cut: ${formatINR(roomCut)}` : null,
        ].filter(Boolean).join(" • "),
      };
    });

    rows.sort((a, b) => a.youPay - b.youPay);

    els.simResults.innerHTML = rows
      .map(
        (r) => `
        <div class="sim-row">
          <div class="sim-row-head">
            <span>${escapeHtml(r.policyName)}</span>
            <span class="sim-pay-you">You pay: ${formatINR(r.youPay)}</span>
          </div>
          <div class="sim-row-nums">
            <span>${escapeHtml(r.notes)}</span>
            <span class="sim-pay-ins">Insurer pays: ${formatINR(r.insurerPays)}</span>
          </div>
        </div>`
      )
      .join("");
  }

  function badgeForRoom(val) {
    const low = String(val).toLowerCase();
    if (low.includes("no room") || low.includes("no cap") || low.includes("actual")) return "badge-good";
    if (low === "not specified") return "badge-neutral";
    if (/\d/.test(low)) return "badge-bad";
    return "badge-warn";
  }

  function badgeForCopay(val) {
    if (val === "0%") return "badge-good";
    if (val === "Not specified") return "badge-neutral";
    const num = parseFloat(val);
    if (!Number.isNaN(num) && num >= 15) return "badge-bad";
    return "badge-warn";
  }

  function badgeForWait(val) {
    if (val === "Not specified") return "badge-neutral";
    const num = parseFloat(val);
    if (!Number.isNaN(num) && num <= 2) return "badge-good";
    if (!Number.isNaN(num) && num >= 4) return "badge-bad";
    return "badge-warn";
  }

  function badgeForConsumables(val) {
    if (val === "Yes") return "badge-good";
    if (val === "No") return "badge-bad";
    return "badge-neutral";
  }

  function renderComparisonTable(rows) {
    els.comparisonTbody.innerHTML = rows
      .map(
        (row) => `
        <tr class="${row.rank === 1 ? "winner-row" : ""}">
          <td><span class="rank-pill rank-${row.rank}">${row.rank}</span></td>
          <td><strong>${escapeHtml(row.policy_name)}</strong></td>
          <td>${escapeHtml(row.annual_premium)}</td>
          <td><strong>${escapeHtml(row.real_5yr_expected_cost)}</strong></td>
          <td>${escapeHtml(row.claim_settlement_ratio)}</td>
          <td><span class="status-badge ${badgeForRoom(row.room_rent_limit)}">${escapeHtml(row.room_rent_limit)}</span></td>
          <td><span class="status-badge ${badgeForCopay(row.copay_percent)}">${escapeHtml(row.copay_percent)}</span></td>
          <td><span class="status-badge ${badgeForWait(row.waiting_period_years)}">${escapeHtml(row.waiting_period_years)}</span></td>
          <td><span class="status-badge ${badgeForConsumables(row.consumables_covered)}">${escapeHtml(row.consumables_covered)}</span></td>
          <td>${escapeHtml((row.disease_sublimits || []).join(", "))}</td>
        </tr>`
      )
      .join("");
  }

  function renderEvidenceCards(reports) {
    els.evidenceGrid.innerHTML = reports
      .map((rep) => {
        const cites = rep.citations_with_page_numbers || [];
        const citeHtml = cites.length
          ? cites
              .map((c) => {
                const match = c.match(/\(Page\s+(\d+)\)/i);
                const pageNum = match ? parseInt(match[1], 10) : 1;
                const quoteMatch = c.match(/"([^"]+)"/);
                const highlight = quoteMatch ? quoteMatch[1].slice(0, 40) : "";
                return `
                  <div class="citation-item">
                    <button
                      type="button"
                      class="page-btn"
                      data-inspect-policy="${escapeHtml(rep.policy_name)}"
                      data-inspect-page="${pageNum}"
                      data-inspect-hl="${escapeHtml(highlight)}"
                    >Page ${pageNum}</button>
                    <span>${escapeHtml(c)}</span>
                  </div>
                `;
              })
              .join("")
          : `<div class="citation-item muted">No explicit numeric trap clauses extracted in offline scan — click Page 1 to inspect document or enable Gemini Deep AI. <button type="button" class="page-btn" data-inspect-policy="${escapeHtml(rep.policy_name)}" data-inspect-page="1">Open Page 1</button></div>`;

        return `
          <div class="evidence-card">
            <h4>${escapeHtml(rep.policy_name)}</h4>
            <div class="citation-list">${citeHtml}</div>
          </div>
        `;
      })
      .join("");

    els.evidenceGrid.querySelectorAll("[data-inspect-policy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openPageDrawer(
          btn.dataset.inspectPolicy,
          parseInt(btn.dataset.inspectPage, 10) || 1,
          btn.dataset.inspectHl || ""
        );
      });
    });
  }

  function renderWarnings(warnings) {
    els.warningsList.innerHTML = warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
  }

  // Slide-Over Page Inspector
  async function openPageDrawer(policyName, pageNumber, highlight = "") {
    state.drawer = { policyName, pageNumber, totalPages: pageNumber, highlight };
    els.drawerBackdrop.classList.remove("hidden");
    els.pageDrawer.classList.remove("hidden");
    els.drawerTitle.textContent = policyName;
    els.drawerSubtitle.textContent = `Loading Page ${pageNumber}...`;
    els.drawerBody.textContent = "Fetching extracted page text...";

    try {
      const resp = await fetch(`/policies/${encodeURIComponent(policyName)}/pages/${pageNumber}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Could not load page");

      state.drawer.totalPages = data.total_pages || pageNumber;
      els.drawerSubtitle.textContent = `Page ${data.page_number} of ${state.drawer.totalPages}`;
      els.drawerPrevBtn.disabled = data.page_number <= 1;
      els.drawerNextBtn.disabled = data.page_number >= state.drawer.totalPages;

      let html = escapeHtml(data.text || "");
      if (highlight && highlight.length >= 6) {
        const escapedHl = escapeHtml(highlight).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        html = html.replace(new RegExp(escapedHl, "gi"), (m) => `<mark>${m}</mark>`);
      }
      els.drawerBody.innerHTML = html;
    } catch (err) {
      els.drawerSubtitle.textContent = `Page ${pageNumber}`;
      els.drawerBody.textContent = `Error: ${err.message}`;
    }
  }

  function closePageDrawer() {
    els.drawerBackdrop.classList.add("hidden");
    els.pageDrawer.classList.add("hidden");
  }

  // Q&A Assistant
  async function askQuestion(question) {
    const clean = question.trim();
    if (!clean) return;

    const placeholder = els.qaThread.querySelector(".qa-placeholder");
    if (placeholder) placeholder.remove();

    const userMsg = document.createElement("div");
    userMsg.className = "qa-msg user";
    userMsg.textContent = clean;
    els.qaThread.appendChild(userMsg);

    const botMsg = document.createElement("div");
    botMsg.className = "qa-msg bot";
    botMsg.textContent = "Searching uploaded PDFs...";
    els.qaThread.appendChild(botMsg);
    els.qaThread.scrollTop = els.qaThread.scrollHeight;

    els.qaSubmitBtn.disabled = true;
    try {
      const resp = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: clean,
          policy_names: [...state.selectedPolicies],
          use_llm: els.useLlmToggle.checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Q&A failed");

      botMsg.innerHTML = `<div>${escapeHtml(data.answer).replace(/\n/g, "<br/>")}</div>`;
      if (data.citations && data.citations.length) {
        const citesDiv = document.createElement("div");
        citesDiv.className = "qa-citations";
        const seen = new Set();
        data.citations.forEach((c) => {
          const key = `${c.policy_name}:${c.page_number}`;
          if (seen.has(key)) return;
          seen.add(key);
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "page-btn";
          btn.textContent = `${c.policy_name} (Page ${c.page_number})`;
          btn.addEventListener("click", () => openPageDrawer(c.policy_name, c.page_number));
          citesDiv.appendChild(btn);
        });
        botMsg.appendChild(citesDiv);
      }
    } catch (err) {
      botMsg.textContent = `Error: ${err.message}`;
    } finally {
      els.qaSubmitBtn.disabled = false;
      els.qaThread.scrollTop = els.qaThread.scrollHeight;
    }
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = resolved;
    try {
      localStorage.setItem("policypilot-theme", resolved);
    } catch {
      // Ignore storage failures in restricted contexts
    }
    if (els.themeIcon && els.themeLabel) {
      if (resolved === "dark") {
        els.themeIcon.textContent = "☀️";
        els.themeLabel.textContent = "Light";
      } else {
        els.themeIcon.textContent = "🌙";
        els.themeLabel.textContent = "Dark";
      }
    }
  }

  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem("policypilot-theme");
    } catch {
      saved = null;
    }
    if (saved === "dark" || saved === "light") {
      applyTheme(saved);
      return;
    }
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    applyTheme(prefersDark ? "dark" : "light");
  }

  // Event Wiring
  function bindEvents() {
    if (els.themeToggleBtn) {
      els.themeToggleBtn.addEventListener("click", () => {
        const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
        applyTheme(current === "dark" ? "light" : "dark");
      });
    }
    if (els.heroCompareBtn) {
      els.heroCompareBtn.addEventListener("click", () => runComparison());
    }
    if (els.heroUploadBtn) {
      els.heroUploadBtn.addEventListener("click", () => els.pdfInput.click());
    }

    // Drop zone
    els.dropZone.addEventListener("click", () => els.pdfInput.click());
    els.dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.pdfInput.click();
      }
    });
    els.pdfInput.addEventListener("change", (e) => {
      if (e.target.files?.length) uploadPdfFiles(e.target.files);
      e.target.value = "";
    });
    ["dragenter", "dragover"].forEach((evtName) => {
      els.dropZone.addEventListener(evtName, (e) => {
        e.preventDefault();
        els.dropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      els.dropZone.addEventListener(evtName, (e) => {
        e.preventDefault();
        els.dropZone.classList.remove("drag-over");
      });
    });
    els.dropZone.addEventListener("drop", (e) => {
      if (e.dataTransfer?.files?.length) uploadPdfFiles(e.dataTransfer.files);
    });

    els.selectAllPolicies.addEventListener("change", () => {
      if (els.selectAllPolicies.checked) {
        state.selectedPolicies = new Set(state.policies.map((p) => p.policy_name));
      } else {
        state.selectedPolicies.clear();
      }
      renderPolicyList();
    });

    els.refreshPoliciesBtn.addEventListener("click", () => loadIndexedPolicies(true));

    els.loadSamplesBtn.addEventListener("click", async () => {
      els.loadSamplesBtn.disabled = true;
      showUploadStatus("Generating & indexing 3 sample Indian policy PDFs...");
      try {
        const resp = await fetch("/policies/load-samples", { method: "POST" });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Failed to load sample policies");
        (data.generated_files || []).forEach((fname) => {
          state.selectedPolicies.add(fname.replace(/\.pdf$/i, ""));
        });
        showUploadStatus(`Loaded sample policies: ${data.generated_files.join(", ")}`);
        await loadIndexedPolicies(true);
      } catch (err) {
        showUploadStatus(`Error loading samples: ${err.message}`, true);
      } finally {
        els.loadSamplesBtn.disabled = false;
      }
    });

    // Age & City sync
    const syncAge = (val) => {
      const clamped = Math.max(0, Math.min(120, parseInt(val, 10) || 0));
      els.ageInput.value = clamped;
      els.ageRange.value = Math.max(18, Math.min(85, clamped));
      els.ageDisplay.textContent = `${clamped} yrs`;
    };
    els.ageRange.addEventListener("input", () => syncAge(els.ageRange.value));
    els.ageInput.addEventListener("input", () => syncAge(els.ageInput.value));

    els.cityInput.addEventListener("input", updateCityBadge);
    document.querySelectorAll(".quick-cities .chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        els.cityInput.value = btn.dataset.city;
        updateCityBadge();
      });
    });

    // PEDs
    document.querySelectorAll("#ped-chips .chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ped = btn.dataset.ped;
        if (state.peds.has(ped)) state.peds.delete(ped);
        else state.peds.add(ped);
        renderPeds();
      });
    });
    els.addPedBtn.addEventListener("click", addCustomPed);
    els.customPedInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        addCustomPed();
      }
    });

    // Compare submit
    els.profileForm.addEventListener("submit", runComparison);

    // Simulator
    els.simBillRange.addEventListener("input", renderSimulator);
    els.simRoomUpgrade.addEventListener("change", renderSimulator);

    // Drawer
    els.drawerCloseBtn.addEventListener("click", closePageDrawer);
    els.drawerBackdrop.addEventListener("click", closePageDrawer);
    els.drawerPrevBtn.addEventListener("click", () => {
      if (state.drawer.pageNumber > 1) {
        openPageDrawer(state.drawer.policyName, state.drawer.pageNumber - 1, state.drawer.highlight);
      }
    });
    els.drawerNextBtn.addEventListener("click", () => {
      if (state.drawer.pageNumber < state.drawer.totalPages) {
        openPageDrawer(state.drawer.policyName, state.drawer.pageNumber + 1, state.drawer.highlight);
      }
    });

    // Q&A
    els.qaForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = els.qaInput.value;
      els.qaInput.value = "";
      askQuestion(q);
    });
    document.querySelectorAll(".qa-chip").forEach((btn) => {
      btn.addEventListener("click", () => askQuestion(btn.textContent));
    });
  }

  // Boot
  initTheme();
  bindEvents();
  updateCityBadge();
  renderPeds();
  loadStatus();
  loadIndexedPolicies(false);
})();
