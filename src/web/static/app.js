/* Frontend controller for the 7-Game RL Interactive Web Arena */

const App = {
  catalog: [],
  state: null,
  autoTimer: null,
  isStepping: false,
  ldTab: "wild", // "wild" | "zhai"

  async init() {
    this.bindControls();
    const res = await fetch("/api/catalog");
    const data = await res.json();
    this.catalog = data.games || [];
    this.renderGameTabs();

    // Parse optional URL query parameters for reproducible views / screenshots
    const q = new URLSearchParams(window.location.search);
    const theme = q.get("theme");
    if (theme === "light" || theme === "dark") {
      this.setTheme(theme);
    }

    const qGame = q.get("game");
    const qMode = q.get("mode");
    const qSeed = q.get("seed");
    const qGod = q.get("god");
    const qCoach = q.get("coach");
    const qSteps = parseInt(q.get("steps") || "0", 10);
    const qP0 = q.get("p0");
    const qP1 = q.get("p1");

    if (qGame) {
      await this.startSession({
        game: qGame,
        mode: qMode || "human_vs_ai",
        p0_name: qP0 || undefined,
        p1_name: qP1 || undefined,
        seed: qSeed ? parseInt(qSeed, 10) : undefined,
        god_mode: qGod !== null ? qGod === "1" : undefined,
        coach_enabled: qCoach !== null ? qCoach === "1" : true,
      });
      if (qSteps > 0 && this.state && this.state.mode === "ai_vs_ai") {
        for (let i = 0; i < qSteps; i++) {
          if (this.state.done) break;
          await this.stepAI();
        }
      }
    } else {
      const stRes = await fetch("/api/state");
      this.state = await stRes.json();
      this.syncSelectorsFromState();
      this.renderAll();
    }
  },

  bindControls() {
    // Mode switch
    document.querySelectorAll("#modeSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        this.stopAutoPlay();
        const mode = btn.dataset.mode;
        if (!this.state) return;
        await this.startSession({
          game: this.state.game,
          mode,
          p0_name: document.getElementById("p0Select").value,
          p1_name: document.getElementById("p1Select").value,
          coach_name: document.getElementById("coachSelect").value,
          god_mode: mode === "ai_vs_ai",
          coach_enabled: this.state.coach_enabled,
        });
      });
    });

    // God mode toggle
    document.getElementById("godModeBtn").addEventListener("click", async () => {
      if (!this.state) return;
      const res = await this.postJson("/api/session/options", {
        god_mode: !this.state.god_mode,
      });
      this.state = res;
      this.renderAll();
    });

    // Coach toggle
    document.getElementById("coachBtn").addEventListener("click", async () => {
      if (!this.state) return;
      const res = await this.postJson("/api/session/options", {
        coach_enabled: !this.state.coach_enabled,
      });
      this.state = res;
      this.renderAll();
    });

    // Coach model change live
    document.getElementById("coachSelect").addEventListener("change", async (e) => {
      const res = await this.postJson("/api/session/options", {
        coach_name: e.target.value,
      });
      this.state = res;
      this.renderAll();
    });

    // Theme toggle
    document.getElementById("themeBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      this.setTheme(cur === "dark" ? "light" : "dark");
    });

    // New game
    document.getElementById("newGameBtn").addEventListener("click", async () => {
      this.stopAutoPlay();
      const seedRaw = document.getElementById("seedInput").value.trim();
      await this.startSession({
        game: this.state ? this.state.game : "blackjack",
        mode: this.state ? this.state.mode : "human_vs_ai",
        p0_name: document.getElementById("p0Select").value,
        p1_name: document.getElementById("p1Select").value,
        coach_name: document.getElementById("coachSelect").value,
        seed: seedRaw ? parseInt(seedRaw, 10) : null,
        god_mode: this.state ? this.state.god_mode : false,
        coach_enabled: this.state ? this.state.coach_enabled : true,
      });
    });

    // Step AI
    document.getElementById("stepAiBtn").addEventListener("click", () => this.stepAI());

    // Auto play
    document.getElementById("autoPlayBtn").addEventListener("click", () => {
      if (this.autoTimer) {
        this.stopAutoPlay();
      } else {
        this.startAutoPlay();
      }
    });
  },

  setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("themeBtn");
    btn.textContent = theme === "dark" ? "☀ 浅色主题" : "☾ 暗色主题";
  },

  async postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "API error");
    }
    return data;
  },

  async startSession(params) {
    this.stopAutoPlay();
    this.state = await this.postJson("/api/session/new", params);
    this.syncSelectorsFromState();
    this.renderAll();
  },

  async humanAct(actionId) {
    try {
      this.state = await this.postJson("/api/session/act", { action_id: actionId });
      this.renderAll();
    } catch (e) {
      console.error(e);
    }
  },

  async stepAI() {
    if (!this.state || this.state.done || this.isStepping) {
      if (this.state && this.state.done) this.stopAutoPlay();
      this.syncPlaybackButtons();
      return;
    }
    this.isStepping = true;
    this.syncPlaybackButtons();
    try {
      this.state = await this.postJson("/api/session/step_ai", {});
      this.isStepping = false;
      this.renderAll();
      if (this.state.done) this.stopAutoPlay();
    } finally {
      if (this.isStepping) {
        this.isStepping = false;
        this.syncPlaybackButtons();
      }
    }
  },

  startAutoPlay() {
    if (!this.state || this.state.done) return;
    this.autoTimer = setInterval(() => this.stepAI(), 650);
    this.syncPlaybackButtons();
  },

  stopAutoPlay() {
    if (this.autoTimer) {
      clearInterval(this.autoTimer);
      this.autoTimer = null;
    }
    this.syncPlaybackButtons();
  },

  syncPlaybackButtons() {
    const stepBtn = document.getElementById("stepAiBtn");
    const autoBtn = document.getElementById("autoPlayBtn");
    const isDone = !this.state || !!this.state.done;
    const isPlaying = !!this.autoTimer;

    if (stepBtn) {
      stepBtn.disabled = isDone || isPlaying || this.isStepping;
      stepBtn.title = isDone
        ? "当前对局已结束，请点击“新开一局”"
        : (isPlaying ? "自动播放中，请先点击“暂停播放”" : "执行下一步 AI 决策");
    }
    if (autoBtn) {
      autoBtn.disabled = isDone;
      autoBtn.textContent = isPlaying ? "暂停播放" : "自动播放";
      autoBtn.classList.toggle("btn-danger", isPlaying && !isDone);
      autoBtn.classList.toggle("btn-warn", !isPlaying || isDone);
      autoBtn.title = isDone
        ? "当前对局已结束，请点击“新开一局”"
        : (isPlaying ? "暂停自动播放" : "连续自动播放 AI 推演");
    }
  },

  renderGameTabs() {
    const nav = document.getElementById("gameTabs");
    nav.innerHTML = "";
    this.catalog.forEach((g) => {
      const btn = document.createElement("button");
      btn.className = "game-tab";
      btn.dataset.game = g.id;
      btn.innerHTML = `<span class="gt-name">${g.name}</span><span class="gt-tag">${g.tag}</span>`;
      btn.addEventListener("click", async () => {
        await this.startSession({
          game: g.id,
          mode: this.state ? this.state.mode : "human_vs_ai",
          god_mode: this.state && this.state.mode === "ai_vs_ai",
          coach_enabled: this.state ? this.state.coach_enabled : true,
        });
      });
      nav.appendChild(btn);
    });
  },

  syncSelectorsFromState() {
    if (!this.state) return;
    const meta = this.catalog.find((g) => g.id === this.state.game);
    if (!meta) return;

    const fillSelect = (id, selected) => {
      const sel = document.getElementById(id);
      sel.innerHTML = "";
      meta.agents.forEach((name) => {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        if (name === selected) opt.selected = true;
        sel.appendChild(opt);
      });
    };

    fillSelect("p0Select", this.state.p0_name);
    fillSelect("p1Select", this.state.p1_name);
    fillSelect("coachSelect", this.state.coach_name);

    const is1P = this.state.num_players === 1;
    const isAI = this.state.mode === "ai_vs_ai";

    document.getElementById("p0SelectWrap").classList.toggle("hidden", !isAI);
    document.getElementById("p0SelectLabel").textContent = is1P ? "演示 AI 模型" : "P0 模型";
    document.getElementById("p1SelectWrap").classList.toggle("hidden", is1P);
    document.getElementById("p1SelectLabel").textContent = isAI ? "P1 模型" : "对手 AI (P1)";
    document.getElementById("coachSelectWrap").classList.toggle("hidden", isAI || !this.state.coach_enabled);

    document.getElementById("stepAiBtn").classList.toggle("hidden", !isAI);
    document.getElementById("autoPlayBtn").classList.toggle("hidden", !isAI);
  },

  renderAll() {
    if (!this.state) return;
    const s = this.state;

    // Active game tab
    document.querySelectorAll(".game-tab").forEach((el) => {
      el.classList.toggle("active", el.dataset.game === s.game);
    });

    // Mode switch
    document.querySelectorAll("#modeSwitch .seg-btn").forEach((el) => {
      el.classList.toggle("active", el.dataset.mode === s.mode);
    });

    // Toggles
    const godBtn = document.getElementById("godModeBtn");
    godBtn.classList.toggle("active", !!s.god_mode);
    godBtn.classList.toggle("hidden", s.game === "in_between");
    const isAI = s.mode === "ai_vs_ai";
    document.getElementById("coachBtn").classList.toggle("active", !!s.coach_enabled);
    document.getElementById("coachBtn").classList.toggle("hidden", isAI);
    document.getElementById("coachSelectWrap").classList.toggle("hidden", isAI || !s.coach_enabled);

    // Table header
    document.getElementById("tableGameTitle").textContent = `${s.display_name}  ·  Seed #${s.seed}`;
    this.renderScoreStrip(s);

    // Felt table
    this.renderTable(s);

    // Settlement banner
    this.renderSettlement(s);

    // Legal action dock
    this.renderActionDock(s);
    this.syncPlaybackButtons();

    // Right sidebar
    this.renderProbs(s);
    this.renderTelemetry(s);
    this.renderHistory(s);
  },

  renderScoreStrip(s) {
    const strip = document.getElementById("scoreStrip");
    if (s.num_players === 1) {
      const v = s.payoffs[0];
      strip.innerHTML = `<span class="score-chip">累计盈亏: ${v >= 0 ? "+" : ""}${v.toFixed(1)}</span>`;
    } else {
      const p0Label = s.mode === "human_vs_ai" ? "我方 (P0)" : `P0 (${s.p0_name})`;
      const p1Label = `P1 (${s.p1_name})`;
      const v0 = s.payoffs[0];
      const v1 = s.payoffs[1];
      strip.innerHTML = `
        <span class="score-chip">${p0Label}: ${v0 >= 0 ? "+" : ""}${v0.toFixed(1)}</span>
        <span class="score-chip">${p1Label}: ${v1 >= 0 ? "+" : ""}${v1.toFixed(1)}</span>
      `;
    }
  },

  cardHtml(c) {
    if (c.hidden) {
      return `<div class="pcard back">✦${c.tag ? `<span class="card-tag">${c.tag}</span>` : ""}</div>`;
    }
    return `
      <div class="pcard ${c.color}">
        <div class="corner-top"><span>${c.rank}</span><span class="corner-suit">${c.suit}</span></div>
        <div class="center-pip">${c.suit}</div>
        ${c.tag ? `<span class="card-tag">${c.tag}</span>` : ""}
      </div>
    `;
  },

  dieSvgHtml(val, highlightFace, highlightWild, hidden) {
    if (hidden || val === 0) {
      return `<div class="die-cup">?</div>`;
    }
    const coords = {
      1: [[29, 29]],
      2: [[16, 16], [42, 42]],
      3: [[16, 16], [29, 29], [42, 42]],
      4: [[16, 16], [42, 16], [16, 42], [42, 42]],
      5: [[16, 16], [42, 16], [29, 29], [16, 42], [42, 42]],
      6: [[16, 15], [42, 15], [16, 29], [42, 29], [16, 43], [42, 43]],
    }[val] || [];
    const isMatch = highlightFace > 0 && (val === highlightFace || (highlightWild && val === 1));
    const stroke = isMatch ? "#22c55e" : (val === 1 && highlightWild ? "#f59e0b" : "var(--die-border)");
    const sw = isMatch ? 3.2 : 2;
    const pipColor = val === 1 ? "var(--die-wild-pip)" : "var(--die-pip)";
    const pips = coords.map(([cx, cy]) => `<circle cx="${cx}" cy="${cy}" r="${val === 1 ? 6 : 4.6}" fill="${pipColor}" />`).join("");
    return `
      <svg class="die-svg" viewBox="0 0 58 58" aria-label="骰子${val}点">
        <rect x="2" y="2" width="54" height="54" rx="11" fill="var(--die-bg)" stroke="${stroke}" stroke-width="${sw}" />
        ${pips}
      </svg>
    `;
  },

  renderTable(s) {
    const felt = document.getElementById("tableFelt");
    const phaseTag = document.getElementById("tablePhaseTag");
    const t = s.table;
    const p0Title = s.mode === "human_vs_ai" ? "我方 (人类玩家 P0)" : `AI P0 · ${s.p0_name}`;
    const p1Title = `AI P1 · ${s.p1_name}`;

    if (t.kind === "blackjack") {
      phaseTag.textContent = t.phase === "bet" ? "下注阶段" : "行牌阶段";
      const pct = Math.min(100, (100 * t.shoe_pos) / t.shoe_size).toFixed(1);
      const cutPct = ((100 * t.cut_card) / t.shoe_size).toFixed(1);
      const handsHtml = t.player_hands.length
        ? t.player_hands.map((h) => `
            <div class="bj-hand-box ${h.active ? "active" : ""}">
              <div class="seat-head" style="margin-bottom:6px">
                <span class="badge badge-gold">手 #${h.index + 1} · 注码 ${h.bet}x</span>
                <span class="badge badge-blue">${h.total_label}</span>
              </div>
              <div class="cards-row">${h.cards.map((c) => this.cardHtml(c)).join("")}</div>
            </div>
          `).join("")
        : `<div class="empty-hint">请选择下方 1x–12x 注码档位开始发牌</div>`;

      felt.innerHTML = `
        <div class="seat-zone">
          <div class="seat-head">
            <div class="seat-name">庄家 (Dealer · S17 软17停牌)</div>
            <span class="badge badge-muted">${t.dealer_total}</span>
          </div>
          <div class="cards-row">
            ${t.dealer_cards.length ? t.dealer_cards.map((c) => this.cardHtml(c)).join("") : `<div class="empty-hint">待发牌</div>`}
          </div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">${t.phase_banner}</div>
          <div class="bj-shoe-bar">
            <div style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--text-muted)">
              <span>6副牌靴进度：${t.shoe_pos} / ${t.shoe_size} 张</span>
              <span>红线切牌卡：${t.cut_card} 张 (75%)</span>
            </div>
            <div class="shoe-track">
              <div class="shoe-fill" style="width:${pct}%"></div>
              <div class="shoe-cut" style="left:${cutPct}%"></div>
            </div>
          </div>
        </div>

        <div class="seat-zone ${!s.done ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${s.mode === "human_vs_ai" ? "玩家手牌" : `AI 玩家 (${s.p0_name})`}</div>
            <span class="badge badge-green">本靴已打 ${t.hands_played} 手</span>
          </div>
          <div class="bj-hands-wrap">${handsHtml}</div>
        </div>
      `;
      return;
    }

    if (t.kind === "in_between") {
      phaseTag.textContent = `第 ${t.round_idx} 轮 · 余 ${t.cards_remaining} 张`;
      const shotHtml = t.last_shot
        ? `<div class="seat-zone" style="width:100%;max-width:540px;padding:9px 13px">
             <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
               <div>
                 <div style="font-size:12px;color:var(--text-muted)">上一轮结果 · ${t.last_shot.actor_label} (${t.last_shot.action_label})</div>
                 <div style="font-size:13.5px;font-weight:700;margin-top:2px">${t.last_shot.outcome_zh} (${t.last_shot.raw_pnl >= 0 ? "+" : ""}${t.last_shot.raw_pnl})</div>
               </div>
               <div class="cards-row">${t.last_shot.shot_card ? this.cardHtml(t.last_shot.shot_card) : `<span class="badge badge-muted">未射门</span>`}</div>
             </div>
           </div>`
        : "";
      felt.innerHTML = `
        <div class="seat-zone ${!s.done && s.current_player === 1 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p1Title}</div>
            <span class="badge badge-muted">净现金 ${t.cash[1] >= 0 ? "+" : ""}${t.cash[1]} · 权益 ${t.equity[1] >= 0 ? "+" : ""}${t.equity[1]}</span>
          </div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">共享底池：${t.pot} 单位 · ${t.post_rule}</div>
          <div class="cards-row" style="gap:24px;margin:6px 0">
            ${t.posts[0] ? this.cardHtml(t.posts[0]) : ""}
            <div style="font-size:20px;font-weight:800;color:var(--accent-gold)">${t.is_pair ? "＝ 对子 ＝" : "◀ 龙门 ▶"}</div>
            ${t.posts[1] ? this.cardHtml(t.posts[1]) : ""}
          </div>
          ${shotHtml}
        </div>

        <div class="seat-zone ${!s.done && s.current_player === 0 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p0Title}</div>
            <span class="badge badge-green">净现金 ${t.cash[0] >= 0 ? "+" : ""}${t.cash[0]} · 权益 ${t.equity[0] >= 0 ? "+" : ""}${t.equity[0]}</span>
          </div>
        </div>
      `;
      return;
    }

    if (t.kind === "banker_niuniu") {
      phaseTag.textContent = t.stage_label;
      const b0 = t.banker === 0 ? `<span class="badge badge-gold">庄家 ${t.banker_mult}x</span>` : (t.banker === 1 ? `<span class="badge badge-blue">闲家 ${t.stage < 3 ? "待压注" : t.player_mult + "x"}</span>` : "");
      const b1 = t.banker === 1 ? `<span class="badge badge-gold">庄家 ${t.banker_mult}x</span>` : (t.banker === 0 ? `<span class="badge badge-blue">闲家 ${t.stage < 3 ? "待压注" : t.player_mult + "x"}</span>` : "");
      felt.innerHTML = `
        <div class="seat-zone ${!s.done && s.current_player === 1 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p1Title} ${b1}</div>
            <span class="badge badge-muted">${t.p1_rank || (t.bids[1] >= 0 ? `已叫庄 ${t.bids[1]}x` : "待叫庄")}</span>
          </div>
          <div class="cards-row">${t.p1_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">
            抢庄倍率：P0=${t.bids[0] >= 0 ? t.bids[0] + "x" : "?"} · P1=${t.bids[1] >= 0 ? t.bids[1] + "x" : "?"}${t.banker >= 0 ? (t.stage < 3 ? ` · 庄 ${t.banker_mult}x · 待闲家压注` : ` · 杠杆：庄 ${t.banker_mult}x × 闲 ${t.player_mult}x`) : ""}
          </div>
        </div>

        <div class="seat-zone ${!s.done && s.current_player === 0 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p0Title} ${b0}</div>
            <span class="badge badge-green">${t.p0_rank || (t.bids[0] >= 0 ? `已叫庄 ${t.bids[0]}x` : "明4张已发")}</span>
          </div>
          <div class="cards-row">${t.p0_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>
      `;
      return;
    }

    if (t.kind === "hulhe") {
      phaseTag.textContent = t.street_label;
      felt.innerHTML = `
        <div class="seat-zone ${!s.done && s.current_player === 1 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p1Title} ${t.button === 1 ? `<span class="badge badge-gold">BTN / SB</span>` : `<span class="badge badge-muted">BB</span>`}</div>
            <span class="badge badge-muted">投入 ${t.contrib[1]} ${t.p1_cat ? "· " + t.p1_cat : ""}</span>
          </div>
          <div class="cards-row">${t.p1_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">总底池 ${t.pot} · 本街加注 ${t.raises_this_street}/4 次</div>
          <div class="cards-row">
            ${t.board.length ? t.board.map((c) => this.cardHtml(c)).join("") : `<div class="empty-hint">翻牌前（尚未发公共牌）</div>`}
          </div>
        </div>

        <div class="seat-zone ${!s.done && s.current_player === 0 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p0Title} ${t.button === 0 ? `<span class="badge badge-gold">BTN / SB</span>` : `<span class="badge badge-muted">BB</span>`}</div>
            <span class="badge badge-green">投入 ${t.contrib[0]} ${t.p0_cat ? "· " + t.p0_cat : ""}</span>
          </div>
          <div class="cards-row">${t.p0_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>
      `;
      return;
    }

    if (t.kind === "show_hand") {
      phaseTag.textContent = t.street_label;
      felt.innerHTML = `
        <div class="seat-zone ${!s.done && s.current_player === 1 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p1Title} ${t.speaker === 1 ? `<span class="badge badge-gold">明牌领先先说话</span>` : ""}</div>
            <span class="badge badge-muted">投入 ${t.contrib[1]} · 余筹 ${t.stacks[1]} ${t.p1_cat ? "· " + t.p1_cat : ""}</span>
          </div>
          <div class="cards-row">${t.p1_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">底池 ${t.pot} ${t.all_in_triggered ? "· 梭哈 ALL-IN!" : ""}</div>
        </div>

        <div class="seat-zone ${!s.done && s.current_player === 0 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p0Title} ${t.speaker === 0 ? `<span class="badge badge-gold">明牌领先先说话</span>` : ""}</div>
            <span class="badge badge-green">投入 ${t.contrib[0]} · 余筹 ${t.stacks[0]} ${t.p0_cat ? "· " + t.p0_cat : ""}</span>
          </div>
          <div class="cards-row">${t.p0_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>
      `;
      return;
    }

    if (t.kind === "zha_jin_hua") {
      phaseTag.textContent = `第 ${Math.min(t.round_num, t.max_rounds)} / ${t.max_rounds} 轮`;
      felt.innerHTML = `
        <div class="seat-zone ${!s.done && s.current_player === 1 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p1Title} <span class="badge ${t.seen[1] ? "badge-blue" : "badge-gold"}">${t.seen[1] ? "已看牌" : "闷牌半注"}</span></div>
            <span class="badge badge-muted">投入 ${t.contrib[1]} · ${t.p1_cat}</span>
          </div>
          <div class="cards-row">${t.p1_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">底池 ${t.pot} · 当前注档 ${t.stake_unit} · 比牌成本 ${t.compare_cost}</div>
        </div>

        <div class="seat-zone ${!s.done && s.current_player === 0 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p0Title} <span class="badge ${t.seen[0] ? "badge-green" : "badge-gold"}">${t.seen[0] ? "已看牌 (全注)" : "闷牌 (半注)"}</span></div>
            <span class="badge badge-green">投入 ${t.contrib[0]} · ${t.p0_cat}</span>
          </div>
          <div class="cards-row">${t.p0_cards.map((c) => this.cardHtml(c)).join("")}</div>
        </div>
      `;
      return;
    }

    if (t.kind === "liars_dice") {
      const isZhaiNow = t.last_bid && t.last_bid.is_zhai;
      phaseTag.textContent = isZhaiNow ? "斋模式（1点不再百搭）" : "普通模式（1点万能赖子）";
      const tapeHtml = t.bid_tape.length
        ? t.bid_tape.map((b) => `<span class="bid-chip ${b.is_zhai ? "zhai" : ""}">${b.label}</span>`).join("")
        : `<span class="bid-chip">首家开叫</span>`;

      felt.innerHTML = `
        <div class="seat-zone ${!s.done && s.current_player === 1 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p1Title}</div>
            <span class="badge badge-muted">${t.p1_hidden ? "骰盅扣置保密" : "骰盅已揭示"}</span>
          </div>
          <div class="dice-row">
            ${t.p1_dice.map((d) => this.dieSvgHtml(d, t.highlight_face, t.highlight_wild, t.p1_hidden)).join("")}
          </div>
        </div>

        <div class="center-stage">
          <div class="pot-callout">
            ${t.last_bid ? `当前最高叫点：${t.last_bid.label}` : "等待首家叫点（共 10 颗骰子）"}
          </div>
          <div class="bid-tape">${tapeHtml}</div>
          ${t.total_match !== null ? `<span class="badge badge-green">全场实际符合点数共 ${t.total_match} 颗</span>` : ""}
        </div>

        <div class="seat-zone ${!s.done && s.current_player === 0 ? "acting" : ""}">
          <div class="seat-head">
            <div class="seat-name">${p0Title}</div>
            <span class="badge badge-green">${s.mode === "human_vs_ai" ? "我方" : "P0 "} 5 颗手骰</span>
          </div>
          <div class="dice-row">
            ${t.p0_dice.map((d) => this.dieSvgHtml(d, t.highlight_face, t.highlight_wild, false)).join("")}
          </div>
        </div>
      `;
    }
  },

  renderSettlement(s) {
    const bar = document.getElementById("settlementBar");
    if (!s.done) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden", "loss", "neutral");
    const p0 = s.payoffs[0];
    if (p0 < 0) bar.classList.add("loss");
    else if (p0 === 0) bar.classList.add("neutral");

    const title = s.num_players === 1
      ? `本靴牌局结束！总盈亏：${p0 >= 0 ? "+" : ""}${p0.toFixed(1)} 单位`
      : `本局结算完成！${p0 > 0 ? "P0 获胜" : (p0 < 0 ? "P1 获胜" : "平局")}（P0 收益 ${p0 >= 0 ? "+" : ""}${p0.toFixed(1)}）`;
    bar.innerHTML = `<span>${title}</span>`;
  },

  renderActionDock(s) {
    const dock = document.getElementById("actionDock");
    const title = document.getElementById("dockTitle");
    const hint = document.getElementById("dockHint");
    const body = document.getElementById("dockBody");
    body.innerHTML = "";

    if (s.done || s.mode === "ai_vs_ai") {
      dock.classList.add("hidden");
      return;
    }
    dock.classList.remove("hidden");

    const topRecId = (s.coach_enabled && s.live_probs && s.live_probs.probs.length)
      ? s.live_probs.probs[0].action_id
      : -1;

    title.textContent = "轮到你行动 · 当前全部合法动作";
    hint.textContent = s.coach_enabled ? `绿框标注 ${s.coach_name} 首选推荐` : "已关闭 AI 建议";

    // Special 2D bid picker for Liar's Dice (up to 111 legal actions!)
    if (s.game === "liars_dice") {
      const challenge = s.legal_actions.find((a) => a.is_challenge);
      const wildBids = s.legal_actions.filter((a) => !a.is_challenge && !a.is_zhai);
      const zhaiBids = s.legal_actions.filter((a) => !a.is_challenge && a.is_zhai);
      if (this.ldTab === "wild" && wildBids.length === 0 && zhaiBids.length > 0) this.ldTab = "zhai";
      const shown = this.ldTab === "wild" ? wildBids : zhaiBids;

      const wrap = document.createElement("div");
      wrap.className = "ld-dock";
      wrap.innerHTML = `
        <div class="ld-controls">
          <div class="segmented">
            <button class="seg-btn ${this.ldTab === "wild" ? "active" : ""}" id="ldTabWild">普通叫点 (${wildBids.length})</button>
            <button class="seg-btn ${this.ldTab === "zhai" ? "active" : ""}" id="ldTabZhai">叫斋 / 飞 (${zhaiBids.length})</button>
          </div>
          <div id="ldChallengeWrap"></div>
        </div>
        <div class="ld-grid" id="ldGrid"></div>
      `;
      body.appendChild(wrap);

      wrap.querySelector("#ldTabWild").addEventListener("click", () => { this.ldTab = "wild"; this.renderActionDock(s); });
      wrap.querySelector("#ldTabZhai").addEventListener("click", () => { this.ldTab = "zhai"; this.renderActionDock(s); });

      if (challenge) {
        const cBtn = document.createElement("button");
        cBtn.className = `act-btn danger ${challenge.id === topRecId ? "recommended" : ""}`;
        cBtn.innerHTML = `${challenge.label}${challenge.id === topRecId ? `<span class="rec-tag">AI推荐</span>` : ""}`;
        cBtn.addEventListener("click", () => this.humanAct(challenge.id));
        wrap.querySelector("#ldChallengeWrap").appendChild(cBtn);
      }

      const grid = wrap.querySelector("#ldGrid");
      shown.forEach((a) => {
        const b = document.createElement("button");
        b.className = `ld-bid-btn ${a.id === topRecId ? "recommended" : ""}`;
        b.textContent = `${a.quantity}个${a.face}${a.is_zhai ? "斋" : ""}${a.id === topRecId ? " ★" : ""}`;
        b.addEventListener("click", () => this.humanAct(a.id));
        grid.appendChild(b);
      });
      return;
    }

    s.legal_actions.forEach((a) => {
      const btn = document.createElement("button");
      const isDanger = a.raw_name === "Fold" || a.raw_name === "Surrender";
      btn.className = `act-btn ${isDanger ? "danger" : ""} ${a.id === topRecId ? "recommended" : ""}`;
      btn.innerHTML = `${a.label}${a.id === topRecId ? `<span class="rec-tag">AI推荐</span>` : ""}`;
      btn.addEventListener("click", () => this.humanAct(a.id));
      body.appendChild(btn);
    });
  },

  renderProbs(s) {
    const title = document.getElementById("probsTitle");
    const sub = document.getElementById("probsSub");
    const list = document.getElementById("probsList");

    if (s.live_probs && s.live_probs.probs && s.live_probs.probs.length) {
      title.textContent = s.live_probs.title;
      sub.textContent = s.live_probs.subtitle;
      list.innerHTML = s.live_probs.probs.map((item, idx) => {
        const pct = (item.prob * 100).toFixed(1);
        return `
          <div class="prob-row ${idx === 0 ? "top1" : ""}">
            <div class="prob-meta"><span>${item.label}</span><span>${pct}%</span></div>
            <div class="prob-track"><div class="prob-fill" style="width:${Math.max(1.5, item.prob * 100)}%"></div></div>
          </div>
        `;
      }).join("");
    } else if (s.done && s.last_ai_trace) {
      title.textContent = `终局回放 · ${s.last_ai_trace.who}`;
      sub.textContent = `最后一次 AI 决策选择：${s.last_ai_trace.chosen_label}`;
      list.innerHTML = s.last_ai_trace.probs.map((item, idx) => {
        const pct = (item.prob * 100).toFixed(1);
        return `
          <div class="prob-row ${idx === 0 ? "top1" : ""}">
            <div class="prob-meta"><span>${item.label}</span><span>${pct}%</span></div>
            <div class="prob-track"><div class="prob-fill" style="width:${Math.max(1.5, item.prob * 100)}%"></div></div>
          </div>
        `;
      }).join("");
    } else {
      title.textContent = "AI 策略概率透视";
      sub.textContent = s.coach_enabled ? "当前无待决策动作" : "已关闭 AI 建议（点击顶部开关开启）";
      list.innerHTML = `<div class="empty-hint">开启“AI 建议”或切换至“AI 观战复盘”即可实时查看动作概率条。</div>`;
    }
  },

  renderTelemetry(s) {
    const grid = document.getElementById("telemetryGrid");
    grid.innerHTML = (s.telemetry || []).map((it) => `
      <div class="tele-item">
        <span class="tele-label">${it.label}</span>
        <span class="tele-val ${it.tone || "neutral"}">${it.value}</span>
      </div>
    `).join("");
  },

  renderHistory(s) {
    document.getElementById("stepCounter").textContent = `Step ${s.step_count}`;
    const list = document.getElementById("historyList");
    if (!s.history || !s.history.length) {
      list.innerHTML = `<div class="empty-hint">对局刚开始，尚无历史动作记录。</div>`;
      return;
    }
    list.innerHTML = [...s.history].reverse().map((h) => `
      <div class="hist-item ${h.player === 1 ? "p1" : ""}">
        <div class="hist-top">
          <span>#${h.step} ${h.actor_label}</span>
          <span>${h.action_label}</span>
        </div>
        ${h.note ? `<div class="hist-note">${h.note}</div>` : ""}
      </div>
    `).join("");
  },
};

window.addEventListener("DOMContentLoaded", () => App.init());
