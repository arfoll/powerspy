class PowerSpyPanel extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._panel = null;
    this._connected = false;
    this._tab = "live";
    this._snapshot = null;
    this._events = [];
    this._clusters = [];
    this._models = {
      sensor_models: [],
      submeter_phase_map: {},
      active_cues: [],
      occupancy_mode: "unknown",
    };
    this._timer = null;
    this._unsub = null;
    this._loading = false;
    this._error = "";
    this._notice = "";
    this._editingClusterId = null;
    this._mergingClusterId = null;
    this._editingEventId = null;
    this._render();
  }

  set hass(value) {
    const firstHass = !this._hass && Boolean(value);
    this._hass = value;
    if (firstHass && this._connected) {
      this._ensureSubscription();
      this._refresh();
    } else if (!this._connected) {
      this._render();
    }
  }

  get hass() {
    return this._hass;
  }

  set panel(value) {
    this._panel = value;
  }

  get panel() {
    return this._panel;
  }

  connectedCallback() {
    this._connected = true;
    this._render();
    this._ensureSubscription();
    this._refresh();
    if (!this._timer) {
      this._timer = window.setInterval(() => {
        if (!this._unsub || this._tab !== "live") {
          this._refresh();
        }
      }, 5000);
    }
  }

  disconnectedCallback() {
    this._connected = false;
    if (this._timer) {
      window.clearInterval(this._timer);
      this._timer = null;
    }
    this._teardownSubscription();
  }

  async _ensureSubscription() {
    if (this._unsub) return;
    const conn = this._hass && this._hass.connection;
    if (!conn || typeof conn.subscribeMessage !== "function") return;
    try {
      this._unsub = await conn.subscribeMessage(
        (snapshot) => {
          if (snapshot && typeof snapshot === "object") {
            this._snapshot = snapshot;
            if (this._tab === "live") {
              this._render();
            }
          }
        },
        { type: "powerspy/subscribe" },
      );
    } catch (_err) {
      this._unsub = null;
    }
  }

  _teardownSubscription() {
    if (typeof this._unsub === "function") {
      try {
        this._unsub();
      } catch (_err) {
        // Ignore teardown errors.
      }
    }
    this._unsub = null;
  }

  h(tag, props = {}, ...children) {
    const el = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined) continue;
      if (key === "class") el.className = value;
      else if (key === "style") el.setAttribute("style", value);
      else if (key === "value") el.value = String(value);
      else if (key === "checked") el.checked = Boolean(value);
      else if (key === "selected") el.selected = Boolean(value);
      else if (key.startsWith("on") && typeof value === "function") {
        el.addEventListener(key.slice(2).toLowerCase(), value);
      } else if (key === "text") el.textContent = String(value);
      else el.setAttribute(key, String(value));
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      if (typeof child === "string" || typeof child === "number") {
        el.appendChild(document.createTextNode(String(child)));
      } else {
        el.appendChild(child);
      }
    }
    return el;
  }

  async _callWS(message) {
    if (!this._hass || typeof this._hass.callWS !== "function") {
      throw new Error("Home Assistant connection unavailable");
    }
    return await this._hass.callWS(message);
  }

  async _refresh() {
    if (this._loading || !this._hass) return;
    this._loading = true;
    try {
      const [snapshot, eventsResp, clustersResp, modelsResp] = await Promise.all([
        this._callWS({ type: "powerspy/snapshot" }),
        this._callWS({ type: "powerspy/events", limit: 150 }),
        this._callWS({ type: "powerspy/clusters" }),
        this._callWS({ type: "powerspy/sensor_models" }),
      ]);
      this._snapshot = snapshot;
      this._events = eventsResp.events || [];
      this._clusters = clustersResp.clusters || [];
      this._models = modelsResp || this._models;
      this._error = "";
      this._render();
    } catch (err) {
      this._error = err && err.message ? err.message : String(err);
      this._render();
    } finally {
      this._loading = false;
    }
  }

  async _act(message, noticeText = "") {
    try {
      await this._callWS(message);
      this._editingClusterId = null;
      this._mergingClusterId = null;
      this._editingEventId = null;
      this._error = "";
      this._notice = noticeText;
      await this._refresh();
    } catch (err) {
      this._error = `Action failed: ${err && err.message ? err.message : err}`;
      this._render();
    }
  }

  _formatTime(ts) {
    if (!ts) return "";
    try {
      return new Date(Number(ts) * 1000).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    } catch (_err) {
      return "";
    }
  }

  _formatFeedback(feedback) {
    if (!feedback || typeof feedback !== "object") return "";
    if (feedback.label) {
      return `Labeled as "${feedback.label}"`;
    }
    if (feedback.correct === true) return "Confirmed";
    if (feedback.correct === false) return "Marked incorrect / ignored";
    return "Feedback recorded";
  }

  _confidenceColor(confidence) {
    const c = Number(confidence || 0);
    if (c >= 0.75) return "var(--success-color, #2e7d32)";
    if (c >= 0.5) return "var(--warning-color, #ed6c02)";
    return "var(--secondary-text-color, #757575)";
  }

  _pill(text, color) {
    return this.h(
      "span",
      {
        class: "pill",
        style: `background:${color};color:var(--text-primary-color,#fff)`,
      },
      String(text),
    );
  }

  _bar(label, values) {
    const total = Math.max(Number(values.aggregate_w || 0), 0);
    const submetered = Math.max(Number(values.submetered_w || 0), 0);
    const inferred = Math.max(Number(values.inferred_w || 0), 0);
    const guessed = Math.max(Number(values.guessed_w || 0), 0);
    const unexplained = Math.max(Number(values.unexplained_w || 0), 0);
    const sum = Math.max(total, submetered + inferred + guessed + unexplained, 1);
    const segment = (value, color, name) => {
      const width = Math.max(0, Math.min(100, (value / sum) * 100));
      if (width <= 0.01) return null;
      return this.h("div", {
        class: "bar-segment",
        title: `${name}: ${Math.round(value)} W (${width.toFixed(0)}%)`,
        style: `width:${width}%;background:${color}`,
      });
    };
    return this.h(
      "div",
      { class: "bar-card" },
      this.h(
        "div",
        { class: "bar-head" },
        this.h("strong", {}, label),
        this.h(
          "span",
          { class: "muted" },
          `${Math.round(total)} W · ${Math.round(values.percent_explained || 0)}% explained`,
        ),
      ),
      this.h(
        "div",
        { class: "bar" },
        segment(submetered, "var(--primary-color, #03a9f4)", "Sub-metered"),
        segment(inferred, "var(--success-color, #2e7d32)", "Sensor-inferred"),
        segment(guessed, "var(--warning-color, #ed6c02)", "Signature-guessed"),
        segment(unexplained, "var(--error-color, #d32f2f)", "Unexplained"),
      ),
      this.h(
        "div",
        { class: "legend" },
        ["Sub-metered", "Sensor-inferred", "Signature-guessed", "Unexplained"].map((name, idx) =>
          this.h(
            "span",
            { class: "legend-item" },
            this.h("i", {
              style: `background:${
                [
                  "var(--primary-color,#03a9f4)",
                  "var(--success-color,#2e7d32)",
                  "var(--warning-color,#ed6c02)",
                  "var(--error-color,#d32f2f)",
                ][idx]
              }`,
            }),
            name,
          ),
        ),
      ),
    );
  }

  _loadCard(load) {
    const confidence = Number(load.confidence || 0);
    return this.h(
      "div",
      { class: "load-card" },
      this.h(
        "div",
        { class: "row between" },
        this.h("strong", {}, load.name || "Unknown load"),
        this._pill(`${Math.round(confidence * 100)}%`, this._confidenceColor(confidence)),
      ),
      this.h(
        "div",
        { class: "muted" },
        `${Math.round(load.estimated_w || 0)} W · Phase ${String(load.phase || "total").toUpperCase()} · ${load.source || "unknown"}`,
      ),
      this.h(
        "div",
        { class: "reasons" },
        (load.reasons || []).slice(0, 5).map((reason) => this.h("span", { class: "tag" }, reason)),
      ),
    );
  }

  _renderLive() {
    const snap = this._snapshot;
    if (!snap) return this.h("div", { class: "empty" }, "Waiting for first meter samples…");
    const perPhase = snap.per_phase || {};
    const bars = [];
    if (perPhase.total) bars.push(this._bar("Total", perPhase.total));
    for (const phase of ["a", "b", "c"]) {
      if (perPhase[phase]) bars.push(this._bar(`Phase ${phase.toUpperCase()}`, perPhase[phase]));
    }
    const loads = snap.active_loads || [];
    const warning =
      snap.stats && snap.stats.submeter_exceeds_total
        ? this.h(
            "div",
            { class: "warn" },
            "Sub-metered power exceeds total load. Check for nested/overlapping sub-meters or thermal kW sensors in Options.",
          )
        : null;

    return this.h(
      "div",
      {},
      warning,
      this.h(
        "div",
        { class: "summary-row" },
        this.h("div", { class: "stat" }, this.h("b", {}, `${Math.round(snap.total_w || 0)} W`), this.h("span", {}, "Total load")),
        this.h("div", { class: "stat" }, this.h("b", {}, `${Math.round(snap.submetered_w || 0)} W`), this.h("span", {}, "Sub-metered")),
        this.h("div", { class: "stat" }, this.h("b", {}, `${Math.round(snap.unexplained_w || 0)} W`), this.h("span", {}, "Unexplained")),
        this.h("div", { class: "stat" }, this.h("b", {}, `${Number(snap.percent_explained || 0).toFixed(0)}%`), this.h("span", {}, "Explained")),
        this.h("div", { class: "stat" }, this.h("b", {}, snap.occupancy_mode || "unknown"), this.h("span", {}, "Occupancy")),
      ),
      bars,
      this.h("h3", {}, "What's on right now"),
      loads.length
        ? this.h("div", { class: "grid" }, loads.map((load) => this._loadCard(load)))
        : this.h("div", { class: "empty" }, "No active inferred loads."),
    );
  }

  _renderTimeline() {
    if (!this._events.length) return this.h("div", { class: "empty" }, "No activity yet.");
    const rows = [...this._events].reverse().map((event) => {
      const eventId = event.id;
      const confidence = Number(event.confidence || 0);
      const timeStr = this._formatTime(event.ts);
      const feedbackText = this._formatFeedback(event.feedback);
      const feedback = feedbackText
        ? this.h("span", { class: "tag success" }, feedbackText)
        : null;
      const guesses = (event.top_guesses || []).slice(0, 3);
      const isEditing = this._editingEventId === eventId;

      let inlineEdit = null;
      if (isEditing) {
        const input = this.h("input", {
          class: "input",
          type: "text",
          value: event.name || "",
          placeholder: "Appliance name",
        });
        const trackBox = this.h("input", { type: "checkbox" });
        inlineEdit = this.h(
          "div",
          { class: "inline-form" },
          input,
          this.h("label", { class: "check-label" }, trackBox, "Track in Energy Dashboard"),
          this.h(
            "button",
            {
              class: "btn",
              onClick: () => {
                const label = input.value.trim();
                if (!label) return;
                this._act(
                  {
                    type: "powerspy/feedback_event",
                    event_id: eventId,
                    label,
                    correct: true,
                    cluster_id: event.cluster_id || undefined,
                    name: label,
                    track_energy: trackBox.checked ? true : undefined,
                  },
                  `Saved label "${label}"`,
                );
              },
            },
            "Save",
          ),
          this.h(
            "button",
            {
              class: "btn secondary",
              onClick: () => {
                this._editingEventId = null;
                this._render();
              },
            },
            "Cancel",
          ),
        );
      }

      return this.h(
        "div",
        { class: "timeline-item" },
        this.h(
          "div",
          { class: "row between" },
          this.h(
            "div",
            {},
            this.h("strong", {}, event.name || "Unknown load"),
            this.h(
              "div",
              { class: "muted" },
              `${timeStr ? `${timeStr} · ` : ""}${event.event_type} · ${Math.round(Number(event.delta_w || 0))} W · Phase ${String(event.phase || "total").toUpperCase()} · ${confidence ? `${Math.round(confidence * 100)}%` : "unclassified"}`,
            ),
          ),
          this._pill(
            event.event_type,
            event.event_type === "load_off"
              ? "var(--secondary-text-color,#757575)"
              : event.event_type === "load_discovered"
                ? "var(--primary-color,#03a9f4)"
                : "var(--success-color,#2e7d32)",
          ),
        ),
        (event.reasons || []).length
          ? this.h(
              "div",
              { class: "reasons" },
              event.reasons.slice(0, 5).map((reason) => this.h("span", { class: "tag" }, reason)),
            )
          : null,
        guesses.length > 1
          ? this.h(
              "div",
              { class: "reasons" },
              this.h("span", { class: "muted" }, "Candidates:"),
              guesses.map((g) =>
                this.h(
                  "button",
                  {
                    class: "chip-btn",
                    title: "Click to confirm this candidate",
                    onClick: () =>
                      this._act(
                        {
                          type: "powerspy/feedback_event",
                          event_id: eventId,
                          label: g.name,
                          name: g.name,
                          correct: true,
                          cluster_id: g.cluster_id || event.cluster_id || undefined,
                        },
                        `Confirmed as ${g.name}`,
                      ),
                  },
                  `${g.name} (${Math.round(Number(g.confidence || 0) * 100)}%)`,
                ),
              ),
            )
          : null,
        feedback,
        inlineEdit,
        this.h(
          "div",
          { class: "actions" },
          this.h(
            "button",
            {
              class: "btn",
              onClick: () =>
                this._act(
                  { type: "powerspy/feedback_event", event_id: eventId, correct: true },
                  "Event confirmed",
                ),
            },
            "Confirm",
          ),
          this.h(
            "button",
            {
              class: "btn secondary",
              onClick: () => {
                this._editingEventId = isEditing ? null : eventId;
                this._render();
              },
            },
            "Rename / Correct",
          ),
          this.h(
            "button",
            {
              class: "btn danger",
              onClick: () =>
                this._act(
                  { type: "powerspy/feedback_event", event_id: eventId, correct: false },
                  "Marked incorrect",
                ),
            },
            "Ignore",
          ),
        ),
      );
    });
    return this.h("div", { class: "timeline" }, rows);
  }

  _renderClusterCard(cluster) {
    const clusterId = cluster.cluster_id;
    const meanW = Math.round(Number(cluster.mean_w || 0));
    const periodic = cluster.periodic
      ? ` · periodic ~${(Number(cluster.typical_period_s || 0) / 60).toFixed(1)} min`
      : "";
    const isEditing = this._editingClusterId === clusterId;
    const isMerging = this._mergingClusterId === clusterId;

    let inlineForm = null;
    if (isEditing) {
      const nameInput = this.h("input", {
        class: "input",
        type: "text",
        value: cluster.name || `Load ${meanW} W`,
        placeholder: "Appliance name",
      });
      const trackCheck = this.h("input", {
        type: "checkbox",
        checked: cluster.track_energy !== false,
      });
      inlineForm = this.h(
        "div",
        { class: "inline-form" },
        nameInput,
        this.h("label", { class: "check-label" }, trackCheck, "Track in Energy Dashboard"),
        this.h(
          "button",
          {
            class: "btn",
            onClick: () => {
              const name = nameInput.value.trim();
              if (!name) return;
              this._act(
                {
                  type: "powerspy/label_cluster",
                  cluster_id: clusterId,
                  name,
                  track_energy: trackCheck.checked,
                },
                `Updated "${name}"`,
              );
            },
          },
          "Save",
        ),
        this.h(
          "button",
          {
            class: "btn secondary",
            onClick: () => {
              this._editingClusterId = null;
              this._render();
            },
          },
          "Cancel",
        ),
      );
    } else if (isMerging) {
      const targets = this._clusters.filter((c) => c.cluster_id !== clusterId);
      if (!targets.length) {
        inlineForm = this.h("div", { class: "muted" }, "No other clusters available to merge into.");
      } else {
        const select = this.h(
          "select",
          { class: "input" },
          targets.map((c) =>
            this.h(
              "option",
              { value: c.cluster_id },
              `${c.name || c.cluster_id} (${Math.round(Number(c.mean_w || 0))} W, Phase ${String(c.phase || "?").toUpperCase()})`,
            ),
          ),
        );
        inlineForm = this.h(
          "div",
          { class: "inline-form" },
          select,
          this.h(
            "button",
            {
              class: "btn",
              onClick: () =>
                this._act(
                  {
                    type: "powerspy/merge_clusters",
                    source_id: clusterId,
                    target_id: select.value,
                  },
                  "Clusters merged",
                ),
            },
            "Merge into selected",
          ),
          this.h(
            "button",
            {
              class: "btn secondary",
              onClick: () => {
                this._mergingClusterId = null;
                this._render();
              },
            },
            "Cancel",
          ),
        );
      }
    }

    return this.h(
      "div",
      { class: "load-card" },
      this.h(
        "div",
        { class: "row between" },
        this.h("strong", {}, cluster.name || clusterId),
        this.h(
          "div",
          { class: "row" },
          cluster.confirmed
            ? this._pill("confirmed", "var(--success-color,#2e7d32)")
            : this._pill("discovered", "var(--primary-color,#03a9f4)"),
          cluster.track_energy
            ? this._pill("virtual meter", "var(--accent-color,#ff9800)")
            : null,
        ),
      ),
      this.h(
        "div",
        { class: "muted" },
        `${meanW} W ± ${Math.round(cluster.std_w || 0)} W · Phase ${String(cluster.phase || "?").toUpperCase()} · PF ${Number(cluster.mean_pf || 0).toFixed(2)} · ${Math.round(cluster.mean_duration_s || 0)} s avg · seen ${cluster.count || 0}x${periodic}`,
      ),
      this.h(
        "div",
        { class: "muted" },
        `Suggested: ${cluster.suggested_category || cluster.category || "unknown"}${cluster.linked_entity_id ? ` · linked ${cluster.linked_entity_id}` : ""}`,
      ),
      inlineForm,
      this.h(
        "div",
        { class: "actions" },
        this.h(
          "button",
          {
            class: "btn",
            onClick: () => {
              this._mergingClusterId = null;
              this._editingClusterId = isEditing ? null : clusterId;
              this._render();
            },
          },
          cluster.track_energy ? "Rename / Edit" : "Name & Track in Energy Dashboard",
        ),
        cluster.track_energy
          ? this.h(
              "button",
              {
                class: "btn secondary",
                onClick: () =>
                  this._act(
                    {
                      type: "powerspy/promote_cluster",
                      cluster_id: clusterId,
                      track_energy: false,
                    },
                    "Stopped virtual meter tracking",
                  ),
              },
              "Stop Tracking",
            )
          : null,
        this.h(
          "button",
          {
            class: "btn secondary",
            onClick: () => {
              this._editingClusterId = null;
              this._mergingClusterId = isMerging ? null : clusterId;
              this._render();
            },
          },
          "Merge",
        ),
        this.h(
          "button",
          {
            class: "btn danger",
            onClick: () =>
              this._act(
                { type: "powerspy/dismiss_cluster", cluster_id: clusterId },
                "Cluster dismissed",
              ),
          },
          "Dismiss",
        ),
      ),
    );
  }

  _renderDiscovered() {
    if (!this._clusters.length)
      return this.h("div", { class: "empty" }, "No recurring load clusters discovered yet.");
    return this.h(
      "div",
      { class: "grid" },
      this._clusters.map((cluster) => this._renderClusterCard(cluster)),
    );
  }

  _renderCorrelations() {
    const models = this._models.sensor_models || [];
    const phaseMap = this._models.submeter_phase_map || {};
    const cues = this._models.active_cues || [];
    const modelCards = models.length
      ? models.map((model) =>
          this.h(
            "div",
            { class: "load-card" },
            this.h(
              "div",
              { class: "row between" },
              this.h("strong", {}, model.name || model.entity_id),
              this.h(
                "div",
                { class: "row" },
                this._pill(
                  `${Math.round(Number(model.confidence || 0) * 100)}%`,
                  this._confidenceColor(model.confidence),
                ),
                model.promoted
                  ? this._pill("virtual meter", "var(--accent-color,#ff9800)")
                  : null,
                model.dismissed
                  ? this._pill("dismissed", "var(--secondary-text-color,#757575)")
                  : null,
              ),
            ),
            this.h("div", { class: "muted" }, model.entity_id),
            this.h(
              "div",
              { class: "muted" },
              `${model.sample_count || 0} samples · Phase ${String(model.phase || "?").toUpperCase()} · ${Object.entries(model.state_watts_map || {})
                .map(([k, v]) => `${k}: ${Math.round(v)} W`)
                .join(", ")}`,
            ),
            model.brightness_slope_w
              ? this.h(
                  "div",
                  { class: "muted" },
                  `Brightness slope: ${Math.round(model.brightness_slope_w)} W at full brightness`,
                )
              : null,
            model.numeric_slope_w
              ? this.h(
                  "div",
                  { class: "muted" },
                  `Modulation slope: ${Number(model.numeric_slope_w).toFixed(1)} W/unit${model.numeric_intercept_w ? ` (+${Math.round(model.numeric_intercept_w)} W base)` : ""}`,
                )
              : null,
            this.h(
              "div",
              { class: "actions" },
              !model.dismissed
                ? this.h(
                    "button",
                    {
                      class: model.promoted ? "btn secondary" : "btn",
                      onClick: () =>
                        this._act(
                          {
                            type: "powerspy/promote_sensor_model",
                            entity_id: model.entity_id,
                            promoted: !model.promoted,
                            name: model.name,
                          },
                          model.promoted ? "Virtual meter unlinked" : "Promoted to virtual meter",
                        ),
                    },
                    model.promoted ? "Unlink virtual meter" : "Promote to Virtual Meter",
                  )
                : null,
              this.h(
                "button",
                {
                  class: model.dismissed ? "btn secondary" : "btn danger",
                  onClick: () =>
                    this._act(
                      {
                        type: "powerspy/dismiss_sensor_model",
                        entity_id: model.entity_id,
                        dismissed: !model.dismissed,
                      },
                      model.dismissed ? "Sensor model restored" : "Sensor model dismissed",
                    ),
                },
                model.dismissed ? "Restore" : "Dismiss",
              ),
            ),
          ),
        )
      : [this.h("div", { class: "empty" }, "No non-power sensor models learned yet.")];

    const subRows = Object.entries(phaseMap).length
      ? Object.entries(phaseMap).map(([entityId, info]) => {
          const pinSelect = this.h(
            "select",
            {
              class: "input compact-select",
              title: "Pin sub-meter phase",
              onChange: (ev) =>
                this._act(
                  {
                    type: "powerspy/pin_submeter_phase",
                    entity_id: entityId,
                    phase: ev.target.value || null,
                  },
                  ev.target.value
                    ? `Pinned ${entityId} to Phase ${ev.target.value.toUpperCase()}`
                    : `Cleared phase pin for ${entityId}`,
                ),
            },
            [
              ["", "Auto phase"],
              ["a", "Pin Phase A"],
              ["b", "Pin Phase B"],
              ["c", "Pin Phase C"],
            ].map(([val, lbl]) =>
              this.h(
                "option",
                { value: val, selected: (info.pinned_phase || "") === val },
                lbl,
              ),
            ),
          );
          return this.h(
            "div",
            { class: "row between compact" },
            this.h("span", {}, entityId),
            this.h(
              "div",
              { class: "row" },
              this.h(
                "span",
                { class: "muted" },
                `${Math.round(Number(info.power_w || 0))} W · Phase ${info.phase ? String(info.phase).toUpperCase() : "unknown"} (${Math.round(Number(info.confidence || 0) * 100)}%)`,
              ),
              pinSelect,
            ),
          );
        })
      : [this.h("div", { class: "empty" }, "No sub-meters configured.")];

    const cueRows = cues.length
      ? cues.map((cue) =>
          this.h(
            "div",
            { class: "row between compact" },
            this.h("span", {}, `${cue.label || cue.cue_type}${cue.area ? ` · ${cue.area}` : ""}`),
            this.h("span", { class: "muted" }, cue.cue_type),
          ),
        )
      : [this.h("div", { class: "empty" }, "No active contextual cues.")];

    return this.h(
      "div",
      {},
      this.h("h3", {}, "Auto-learned non-power sensor power models"),
      this.h("div", { class: "grid" }, modelCards),
      this.h("h3", {}, "Sub-meter phase mappings"),
      this.h("div", { class: "card" }, subRows),
      this.h("h3", {}, "Active contextual cues"),
      this.h("div", { class: "card" }, cueRows),
      this.h("div", { class: "muted" }, `Occupancy mode: ${this._models.occupancy_mode || "unknown"}`),
    );
  }

  _render() {
    if (!this.shadowRoot) return;
    const tabs = [
      ["live", "Live Overview"],
      ["timeline", "Activity Timeline"],
      ["discovered", "Discovered Loads"],
      ["correlations", "Sensor Correlations"],
    ];
    let body;
    if (this._tab === "live") body = this._renderLive();
    else if (this._tab === "timeline") body = this._renderTimeline();
    else if (this._tab === "discovered") body = this._renderDiscovered();
    else body = this._renderCorrelations();

    const header = this.h(
      "div",
      { class: "header" },
      this.h(
        "div",
        {},
        this.h("h2", {}, "PowerSpy"),
        this.h("div", { class: "muted" }, "Real-time power disaggregation & multi-sensor fusion"),
      ),
      this.h(
        "div",
        { class: "row" },
        this._snapshot && this._snapshot.occupancy_mode
          ? this._pill(this._snapshot.occupancy_mode, "var(--primary-color,#03a9f4)")
          : null,
        this.h("button", { class: "btn secondary", onClick: () => this._refresh() }, "Refresh"),
      ),
    );

    const tabBar = this.h(
      "div",
      { class: "tabs" },
      tabs.map(([id, label]) =>
        this.h(
          "button",
          {
            class: `tab ${this._tab === id ? "active" : ""}`,
            onClick: () => {
              this._tab = id;
              this._notice = "";
              this._render();
            },
          },
          label,
        ),
      ),
    );

    const errorBox = this._error ? this.h("div", { class: "error" }, this._error) : null;
    const noticeBox = this._notice ? this.h("div", { class: "notice" }, this._notice) : null;
    const style = this.h("style", {
      text: `
        :host { display:block; color: var(--primary-text-color, #212121); background: var(--lovelace-background, var(--primary-background-color, #fafafa)); min-height: 100%; box-sizing: border-box; }
        * { box-sizing: border-box; }
        .wrap { padding: 16px; max-width: 1400px; margin: 0 auto; }
        .header { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:12px; }
        h2 { margin:0; font-size:1.6rem; }
        h3 { margin:18px 0 10px; font-size:1.05rem; }
        .row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
        .row.between { justify-content:space-between; }
        .row.compact { padding:8px 0; border-bottom:1px solid var(--divider-color, #e0e0e0); justify-content:space-between; }
        .row.compact:last-child { border-bottom:none; }
        .muted { color: var(--secondary-text-color, #757575); font-size:0.85rem; }
        .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:600; white-space:nowrap; }
        .tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:14px; border-bottom:1px solid var(--divider-color, #e0e0e0); padding-bottom:6px; }
        .tab { border:none; background:transparent; color:var(--secondary-text-color,#757575); padding:10px 14px; border-radius:8px; cursor:pointer; font-weight:600; font-size:0.9rem; }
        .tab:hover { background: var(--secondary-background-color, #eee); }
        .tab.active { color:var(--primary-color,#03a9f4); background:color-mix(in srgb, var(--primary-color,#03a9f4) 14%, transparent); }
        .summary-row { display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:10px; margin-bottom:12px; }
        .stat { background:var(--card-background-color,#fff); border-radius:var(--ha-card-border-radius, 12px); padding:12px; box-shadow:var(--ha-card-box-shadow, 0 1px 3px rgba(0,0,0,0.12)); display:flex; flex-direction:column; gap:4px; }
        .stat b { font-size:1.2rem; }
        .stat span { color:var(--secondary-text-color,#757575); font-size:0.78rem; }
        .bar-card, .load-card, .timeline-item, .card { background:var(--card-background-color,#fff); border-radius:var(--ha-card-border-radius,12px); padding:12px; box-shadow:var(--ha-card-box-shadow,0 1px 3px rgba(0,0,0,0.12)); margin-bottom:10px; }
        .bar { height:16px; display:flex; border-radius:8px; overflow:hidden; background:var(--secondary-background-color,#eee); margin:8px 0; }
        .bar-segment { height:100%; }
        .legend { display:flex; gap:12px; flex-wrap:wrap; margin-top:6px; }
        .legend-item { display:flex; align-items:center; gap:4px; font-size:0.75rem; color:var(--secondary-text-color,#757575); }
        .legend-item i { width:8px; height:8px; border-radius:2px; display:inline-block; }
        .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:10px; }
        .grid .load-card { margin-bottom:0; }
        .reasons { display:flex; gap:6px; flex-wrap:wrap; margin-top:8px; align-items:center; }
        .tag { display:inline-block; background:var(--secondary-background-color,#eee); color:var(--primary-text-color,#212121); border-radius:6px; padding:3px 7px; font-size:0.74rem; }
        .tag.success { background:color-mix(in srgb, var(--success-color,#2e7d32) 18%, transparent); }
        .chip-btn { border:1px solid var(--divider-color,#ccc); background:transparent; color:var(--primary-text-color,#212121); border-radius:999px; padding:3px 9px; font-size:0.74rem; cursor:pointer; }
        .chip-btn:hover { background:var(--secondary-background-color,#eee); }
        .inline-form { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-top:10px; padding:8px; border-radius:8px; background:var(--secondary-background-color,#f3f3f3); }
        .input { padding:6px 8px; border-radius:6px; border:1px solid var(--divider-color,#ccc); background:var(--card-background-color,#fff); color:var(--primary-text-color,#212121); font-size:0.84rem; min-width:150px; }
        .compact-select { min-width:115px; padding:4px 6px; font-size:0.78rem; }
        .check-label { display:flex; align-items:center; gap:5px; font-size:0.8rem; }
        .actions { display:flex; gap:6px; flex-wrap:wrap; margin-top:10px; }
        .btn { border:none; border-radius:8px; padding:8px 12px; background:var(--primary-color,#03a9f4); color:var(--text-primary-color,#fff); cursor:pointer; font-weight:600; font-size:0.82rem; }
        .btn:hover { filter:brightness(0.94); }
        .btn.secondary { background:var(--secondary-background-color,#e0e0e0); color:var(--primary-text-color,#212121); }
        .btn.danger { background:var(--error-color,#d32f2f); color:#fff; }
        .empty { color:var(--secondary-text-color,#757575); padding:14px; font-style:italic; }
        .error { background:var(--error-color,#d32f2f); color:#fff; padding:10px 12px; border-radius:8px; margin-bottom:10px; }
        .notice { background:color-mix(in srgb, var(--success-color,#2e7d32) 18%, transparent); color:var(--primary-text-color,#212121); padding:8px 12px; border-radius:8px; margin-bottom:10px; font-size:0.86rem; }
        .warn { background:color-mix(in srgb, var(--warning-color,#ed6c02) 18%, transparent); color:var(--primary-text-color,#212121); padding:8px 12px; border-radius:8px; margin-bottom:10px; font-size:0.84rem; }
      `,
    });

    const wrap = this.h(
      "div",
      { class: "wrap" },
      header,
      tabBar,
      errorBox,
      noticeBox,
      this.h("div", { class: "body" }, body),
    );
    this.shadowRoot.replaceChildren(style, wrap);
  }
}

if (!customElements.get("powerspy-panel")) {
  customElements.define("powerspy-panel", PowerSpyPanel);
}
// Some Home Assistant built-in panel configurations instantiate the panel using
// the integration domain as the web component tag name; expose that alias too.
class PowerSpyDomainPanel extends PowerSpyPanel {}
if (!customElements.get("powerspy")) {
  customElements.define("powerspy", PowerSpyDomainPanel);
}

export { PowerSpyPanel };
