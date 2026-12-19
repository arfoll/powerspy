class PowerSpyCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._config = {};
    this._hass = null;
    this._snapshot = null;
    this._events = [];
    this._lastFetch = 0;
    this._loading = false;
    this._unsub = null;
    this._error = "";
    this._render();
  }

  setConfig(config) {
    this._config = config || {};
    this._render();
  }

  getCardSize() {
    return 4;
  }

  set hass(hass) {
    const first = !this._hass && Boolean(hass);
    this._hass = hass;
    if (first) {
      this._ensureSubscription();
    }
    const now = Date.now();
    if (!this._unsub && now - this._lastFetch > 5000 && !this._loading) {
      this._refresh();
    }
  }

  get hass() {
    return this._hass;
  }

  connectedCallback() {
    this._ensureSubscription();
    this._refresh();
  }

  disconnectedCallback() {
    if (typeof this._unsub === "function") {
      try {
        this._unsub();
      } catch (_err) {
        // Ignore teardown errors.
      }
    }
    this._unsub = null;
  }

  async _ensureSubscription() {
    if (this._unsub) return;
    const conn = this._hass && this._hass.connection;
    if (!conn || typeof conn.subscribeMessage !== "function") return;
    try {
      this._unsub = await conn.subscribeMessage(
        (snapshot) => {
          if (snapshot && typeof snapshot === "object") {
            const prevLastId = this._snapshot && this._snapshot.last_event && this._snapshot.last_event.id;
            const nextLastId = snapshot.last_event && snapshot.last_event.id;
            this._snapshot = snapshot;
            if (nextLastId && nextLastId !== prevLastId) {
              this._refreshEvents();
            } else {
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

  h(tag, props = {}, ...children) {
    const el = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined) continue;
      if (key === "class") el.className = value;
      else if (key === "style") el.setAttribute("style", value);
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

  async _refreshEvents() {
    try {
      const eventsResp = await this._callWS({ type: "powerspy/events", limit: 5 });
      this._events = eventsResp.events || [];
      this._render();
    } catch (_err) {
      this._render();
    }
  }

  async _refresh() {
    if (this._loading || !this._hass) return;
    this._loading = true;
    this._lastFetch = Date.now();
    try {
      const [snapshot, eventsResp] = await Promise.all([
        this._callWS({ type: "powerspy/snapshot" }),
        this._callWS({ type: "powerspy/events", limit: 5 }),
      ]);
      this._snapshot = snapshot;
      this._events = eventsResp.events || [];
      this._error = "";
      this._render();
    } catch (err) {
      this._error = err && err.message ? err.message : String(err);
      this._render();
    } finally {
      this._loading = false;
    }
  }

  async _confirm(eventId) {
    try {
      await this._callWS({ type: "powerspy/feedback_event", event_id: eventId, correct: true });
      this._error = "";
      await this._refresh();
    } catch (err) {
      this._error = `Feedback failed: ${err && err.message ? err.message : err}`;
      this._render();
    }
  }

  _renderBar(snapshot) {
    const values = (snapshot.per_phase && snapshot.per_phase.total) || {
      aggregate_w: snapshot.total_w,
      submetered_w: snapshot.submetered_w,
      inferred_w: snapshot.inferred_w,
      guessed_w: snapshot.guessed_w,
      unexplained_w: snapshot.unexplained_w,
      residual_w: snapshot.residual_w,
      percent_explained: snapshot.percent_explained,
    };
    const total = Math.max(
      Number(values.submetered_w || 0) +
        Number(values.inferred_w || 0) +
        Number(values.guessed_w || 0) +
        Number(values.unexplained_w || 0),
      1,
    );
    const seg = (value, color) => {
      const width = Math.max(0, Math.min(100, (Number(value || 0) / total) * 100));
      return width > 0.01 ? this.h("div", { style: `width:${width}%;height:100%;background:${color}` }) : null;
    };
    return this.h(
      "div",
      { class: "bar" },
      seg(values.submetered_w, "var(--primary-color,#03a9f4)"),
      seg(values.inferred_w, "var(--success-color,#2e7d32)"),
      seg(values.guessed_w, "var(--warning-color,#ed6c02)"),
      seg(values.unexplained_w, "var(--error-color,#d32f2f)"),
    );
  }

  _render() {
    if (!this.shadowRoot) return;
    const snap = this._snapshot;
    const title = this._config && this._config.title ? this._config.title : "PowerSpy";
    const style = this.h("style", {
      text: `
        :host { display:block; }
        ha-card { padding:14px; }
        .head { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }
        .title { font-weight:700; font-size:1rem; color:var(--primary-text-color,#212121); }
        .muted { color:var(--secondary-text-color,#757575); font-size:0.78rem; }
        .bar { height:12px; display:flex; border-radius:6px; overflow:hidden; background:var(--secondary-background-color,#eee); margin:8px 0; }
        .load { display:flex; justify-content:space-between; gap:8px; padding:6px 0; border-bottom:1px solid var(--divider-color,#e0e0e0); font-size:0.84rem; }
        .load:last-child { border-bottom:none; }
        .pill { display:inline-block; padding:2px 7px; border-radius:999px; font-size:0.7rem; font-weight:600; background:var(--primary-color,#03a9f4); color:#fff; }
        .event { padding:6px 0; border-bottom:1px solid var(--divider-color,#e0e0e0); font-size:0.8rem; }
        .event:last-child { border-bottom:none; }
        .row { display:flex; justify-content:space-between; gap:8px; align-items:center; }
        button { border:none; border-radius:6px; padding:4px 8px; background:var(--primary-color,#03a9f4); color:#fff; cursor:pointer; font-size:0.72rem; font-weight:600; }
        .error { color:var(--error-color,#d32f2f); font-size:0.8rem; margin-bottom:6px; }
      `,
    });
    const body = [];
    body.push(
      this.h(
        "div",
        { class: "head" },
        this.h("span", { class: "title" }, title),
        snap ? this.h("span", { class: "pill" }, `${Math.round(Number(snap.percent_explained || 0))}% explained`) : null,
      ),
    );
    if (this._error) body.push(this.h("div", { class: "error" }, this._error));
    if (!snap) {
      body.push(this.h("div", { class: "muted" }, "Waiting for PowerSpy data…"));
    } else {
      body.push(
        this.h(
          "div",
          { class: "row" },
          this.h("span", {}, `${Math.round(Number(snap.total_w || 0))} W total`),
          this.h("span", { class: "muted" }, `${Math.round(Number(snap.unexplained_w || 0))} W unexplained · ${snap.occupancy_mode || "unknown"}`),
        ),
      );
      body.push(this._renderBar(snap));
      const loads = snap.active_loads || [];
      if (loads.length) {
        body.push(
          this.h(
            "div",
            {},
            loads.slice(0, 4).map((load) =>
              this.h(
                "div",
                { class: "load" },
                this.h("span", {}, `${load.name || "Unknown"} · ${Math.round(Number(load.estimated_w || 0))} W`),
                this.h("span", { class: "muted" }, `${Math.round(Number(load.confidence || 0) * 100)}%`),
              ),
            ),
          ),
        );
      } else {
        body.push(this.h("div", { class: "muted" }, "No active inferred loads"));
      }
      body.push(this.h("div", { class: "muted", style: "margin-top:10px;font-weight:600" }, "Recent events"));
      if (!this._events.length) {
        body.push(this.h("div", { class: "muted" }, "No events yet"));
      } else {
        body.push(
          this.h(
            "div",
            {},
            [...this._events].reverse().map((event) =>
              this.h(
                "div",
                { class: "event" },
                this.h(
                  "div",
                  { class: "row" },
                  this.h("span", {}, `${event.event_type}: ${event.name || "Unknown"} (${Math.round(Number(event.delta_w || 0))} W)`),
                  event.feedback
                    ? this.h("span", { class: "muted" }, "confirmed")
                    : this.h("button", { onClick: () => this._confirm(event.id) }, "Confirm"),
                ),
                this.h("div", { class: "muted" }, (event.reasons || []).slice(0, 2).join(" · ")),
              ),
            ),
          ),
        );
      }
    }
    const card = this.h("ha-card", {}, ...body);
    this.shadowRoot.replaceChildren(style, card);
  }
}

if (!customElements.get("powerspy-card")) {
  customElements.define("powerspy-card", PowerSpyCard);
}

window.customCards = window.customCards || [];
if (!window.customCards.some((card) => card.type === "powerspy-card")) {
  window.customCards.push({
    type: "powerspy-card",
    name: "PowerSpy Card",
    description: "Compact power attribution bar, active inferred loads and recent events with quick confirm.",
  });
}

export { PowerSpyCard };
