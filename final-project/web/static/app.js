"use strict";
const $ = (id) => document.getElementById(id);
const STAGE = {
  extract: "Trích xuất dữ kiện", plan: "Lập kế hoạch", code: "Viết code SymPy",
  debug: "Tự sửa lỗi", solve: "Lời giải",
};
const EXEC = { success: "Chạy thành công", error: "Code lỗi", timeout: "Quá thời gian chạy", no_answer: "Không in ra \\boxed{}" };
const DEFAULT_METHODS = ["CoT", "SymCode", "SymPlanner"];

let config, current = null, controller = null, lanes = {}, ticker = null;
const problemCache = {};

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
const num = (n) => Number(n || 0).toLocaleString("vi-VN");
const clock = (s) => s < 60 ? `${s.toFixed(1)}s` : `${Math.floor(s / 60)}m${String(Math.floor(s % 60)).padStart(2, "0")}s`;

function addFrame(node) {
  node.insertAdjacentHTML("beforeend",
    '<svg class="frame" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path d="M1 4 C30 1 70 3 99 2 C98 35 100 66 98.5 98 C65 96 34 99.5 1.5 97 C2.5 65 .5 34 2 1"/></svg>');
}

/* ---------- Markdown + LaTeX ---------- */
const TOKENS = /(```[\s\S]*?(?:```|$)|`[^`\n]+`|\\\$)|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$((?:\\.|[^$\\])+?)\$/g;

function markdown(text) {
  const math = [];
  const src = text.replace(TOKENS, (all, code, d1, d2, i1, i2) => {
    if (code) return all;
    math.push([d1 ?? d2 ?? i1 ?? i2, d1 != null || d2 != null]);
    return `\uE000${math.length - 1}\uE001`;
  });
  const html = DOMPurify.sanitize(marked.parse(src, { breaks: true }), { FORBID_TAGS: ["style", "form", "img"] });
  return html.replace(/\uE000(\d+)\uE001/g, (_, i) =>
    katex.renderToString(math[i][0], { displayMode: math[i][1], throwOnError: false }));
}

function renderInto(node, text) {
  node.innerHTML = markdown(text);
  node.querySelectorAll("pre code").forEach((c) => {
    c.innerHTML = hljs.highlight(c.textContent, { language: "python", ignoreIllegals: true }).value;
  });
}

/* Scripts may print SymPy syntax (x**2, sqrt(3)): show that as text, LaTeX as math. */
function answerNode(answer) {
  const node = el("div", "ans");
  const tex = String(answer).trim().replace(/^\$+|\$+$/g, "");
  if (!/\*|(^|[^\\a-zA-Z])([A-Za-z]{2,}\(|pi\b)/.test(tex)) {
    try {
      node.innerHTML = katex.renderToString(tex, { throwOnError: true });
      return node;
    } catch { /* not LaTeX */ }
  }
  node.classList.add("plain");
  node.textContent = tex;
  return node;
}

function verdict(ok) {
  return ok == null ? null : el("span", `verdict ${ok ? "yes" : "no"}`, ok ? "✓ Đúng" : "✗ Sai");
}

/* ---------- One lane per method ---------- */
class Lane {
  constructor(method) {
    this.id = method.id;
    this.state = "queued";
    this.tokens = 0;
    this.stage = null;

    this.root = el("section", "lane");
    this.root.setAttribute("aria-label", method.id);
    const head = el("header"), title = el("h2", "", method.id);
    title.append(el("small", "", method.desc));
    this.zoom = el("button", "ghost", "Phóng to");
    this.zoom.type = "button";
    this.zoom.onclick = () => this.toggleFocus();
    head.append(title, this.zoom);
    this.feed = el("div", "feed");
    this.feed.tabIndex = 0;
    this.waiting = el("p", "wait", "Đang chờ tới lượt…");
    this.feed.append(this.waiting);
    this.root.append(head, this.feed);

    this.score = el("button", "score");
    this.score.type = "button";
    this.score.onclick = () => {
      if ($("lanes").classList.contains("focus")) this.focus();
      this.root.scrollIntoView({ behavior: "smooth", inline: "start", block: "nearest" });
    };
    this.nameRow = el("span", "name");
    this.nameRow.append(el("span", "", method.id));
    this.val = el("span", "val idle", "Chờ");
    this.meta = el("span", "meta", "—");
    this.score.append(this.nameRow, this.val, this.meta);
  }

  focus() {
    for (const l of Object.values(lanes)) {
      const on = l === this;
      l.root.classList.toggle("on", on);
      l.root.classList.toggle("expanded", on);
      l.zoom.textContent = on ? "Thu nhỏ" : "Phóng to";
    }
    $("lanes").classList.add("focus");
  }
  toggleFocus() {
    if (!this.root.classList.contains("on")) return this.focus();
    $("lanes").classList.remove("focus");
    this.root.classList.remove("on", "expanded");
    this.zoom.textContent = "Phóng to";
  }

  /* Follow the stream unless the reader has scrolled up. */
  grow(box, change) {
    const boxes = [...new Set([box, this.feed])].map((b) => [b, b.scrollHeight - b.scrollTop - b.clientHeight < 60]);
    change();
    for (const [b, stick] of boxes) if (stick) b.scrollTop = b.scrollHeight;
  }
  live(text) {
    this.val.className = "val live";
    this.val.textContent = text;
  }
  tick(now) {
    if (this.state === "running") this.meta.textContent = `${clock((now - this.t0) / 1000)} · ${num(this.tokens)} token`;
  }

  on(e) {
    switch (e.t) {
      case "start":
        this.state = "running";
        this.t0 = performance.now();
        this.waiting.remove();
        this.live("Đang kết nối…");
        break;
      case "stage": this.newStage(e); break;
      case "wait": this.grow(this.feed, () => { this.stage.status.textContent = e.text; }); this.live("Chờ Ollama…"); break;
      case "think": this.think(e.d); break;
      case "text": this.text(e.d); break;
      case "stage_end": this.endStage(e); break;
      case "exec_start": this.execStart(); break;
      case "exec": this.execDone(e); break;
      case "done": this.done(e); break;
      case "error": this.fail(e.text, e); break;
    }
  }

  newStage({ n, kind, prompt }) {
    if (this.stage?.n === n) this.stage.root.remove(); // retry of a broken stream
    const root = el("article", `stage live k-${kind}`);
    const h = el("h3", "", STAGE[kind]), meta = el("span");
    h.append(meta);
    const p = el("details", "prompt");
    p.append(el("summary", "", "Prompt gửi đi"), el("pre", "", prompt));
    const status = el("p", "wait", "Đang chờ token đầu tiên…");
    root.append(h, p, status);
    this.stage = { n, kind, root, meta, status, raw: "", chars: 0, cost: 0 };
    this.grow(this.feed, () => this.feed.append(root));
    this.live(`${STAGE[kind]}…`);
  }

  think(d) {
    const s = this.stage;
    if (!s.think) {
      s.status.remove();
      s.root.classList.add("thinking");
      s.thinkBox = el("details", "think");
      s.thinkBox.open = true;
      s.thinkLabel = el("summary");
      s.think = el("pre");
      s.thinkBox.append(s.thinkLabel, s.think);
      s.root.append(s.thinkBox);
      this.live("Đang suy luận…");
    }
    s.chars += d.length;
    s.thinkLabel.textContent = `Reasoning · ${num(s.chars)} ký tự`;
    this.grow(s.think, () => s.think.append(d));
  }

  text(d) {
    const s = this.stage;
    if (!s.out) {
      s.status.remove();
      s.root.classList.remove("thinking");
      s.root.classList.add("writing");
      s.out = el("div", "out");
      s.root.append(s.out);
      this.live(`${STAGE[s.kind]}…`);
    }
    s.raw += d;
    // Re-rendering costs more as the text grows, so back off accordingly.
    s.timer ??= setTimeout(() => { s.timer = null; this.renderText(s); }, Math.max(120, s.cost * 5));
  }
  renderText(s) {
    if (!s.out) return;
    const t = performance.now();
    const bare = (s.kind === "code" || s.kind === "debug") && s.raw.length > 20 && !s.raw.includes("```");
    const old = s.out.querySelector("pre");
    const inner = old && [old.scrollTop, old.scrollHeight - old.scrollTop - old.clientHeight < 60];
    // Hold back a display formula until its closing \] has arrived.
    const open = s.raw.lastIndexOf("\\[");
    const cut = s.root.classList.contains("live") && s.kind !== "code" && s.kind !== "debug" && open > s.raw.lastIndexOf("\\]");
    this.grow(this.feed, () => {
      renderInto(s.out, bare ? "```python\n" + s.raw + "\n```" : cut ? s.raw.slice(0, open) : s.raw);
      const pre = s.out.querySelector("pre");
      if (inner && pre) pre.scrollTop = inner[1] ? pre.scrollHeight : inner[0];
    });
    s.cost = performance.now() - t;
  }

  endStage({ tokens, seconds, reason }) {
    const s = this.stage;
    clearTimeout(s.timer);
    this.renderText(s);
    s.status.remove();
    s.root.classList.remove("live", "thinking", "writing");
    s.meta.textContent = `${clock(seconds)} · ${num(tokens)} token`;
    this.tokens += tokens;
    if (reason === "length") s.root.append(el("p", "note", "Hết giới hạn token trước khi viết xong."));
    else if (!s.out) s.root.append(el("p", "note", "Model không trả về nội dung nào."));
  }

  execStart() {
    const box = el("div", "exec"), h = el("h4", "", "Đang chạy code…");
    box.append(h);
    this.stage.exec = box;
    this.grow(this.feed, () => this.stage.root.append(box));
    this.live("Đang chạy code…");
  }
  execDone({ status, stdout, stderr, seconds }) {
    const box = this.stage.exec, ok = status === "success";
    box.classList.add(ok ? "good" : "bad");
    const h = el("h4", "", EXEC[status] || status);
    h.append(el("span", "", `${seconds}s`));
    this.grow(this.feed, () => {
      box.replaceChildren(h);
      if (stdout?.trim()) box.append(el("pre", "", stdout.trim()));
      if (!ok && stderr?.trim()) box.append(el("pre", "err", stderr.trim()));
    });
    this.live(ok ? "Đang chấm…" : "Code lỗi, xem lại…");
  }

  finish(e) {
    this.state = "finished";
    this.waiting.remove();
    if (this.stage) {
      clearTimeout(this.stage.timer);
      this.renderText(this.stage);
      this.stage.status.remove();
      this.stage.root.classList.remove("live", "thinking", "writing");
    }
    if (e) this.meta.textContent = `${clock(e.seconds)} · ${num(e.tokens)} token`;
  }

  done(e) {
    this.finish(e);
    const foot = el("footer", "final" + (e.correct == null ? "" : e.correct ? " yes" : " no"));
    const mark = verdict(e.correct);
    if (e.answer == null) {
      foot.append(el("p", "fail", "Không rút ra được đáp án cuối."));
      this.val.className = "val fail";
      this.val.textContent = "Không có đáp án";
    } else {
      const box = el("div", "boxed");
      box.append(answerNode(e.answer));
      addFrame(box);
      foot.append(box);
      this.val.className = "val";
      this.val.replaceChildren(answerNode(e.answer));
      this.val.title = e.answer;
    }
    const notes = [];
    if (e.debugged) {
      const first = e.first == null ? "chưa ra đáp án" : `ra ${e.first}${e.first_correct == null ? "" : e.first_correct ? " (đúng)" : " (sai)"}`;
      const end = e.status === "success" ? "code đã chạy được" : "code vẫn lỗi";
      notes.push(`Lần đầu ${first}; sau ${num(this.debugTurns())} lượt tự sửa, ${end}.`);
    } else if (e.status === "success") notes.push("Code chạy được ngay lần đầu.");
    else if (e.status) notes.push("Code lỗi và không còn lượt tự sửa.");
    if (mark) { foot.append(mark); this.nameRow.append(verdict(e.correct)); }
    if (notes.length) foot.append(el("p", "", notes.join(" ")));
    const stick = this.feed.scrollHeight - this.feed.scrollTop - this.feed.clientHeight < 60;
    this.root.append(foot);
    if (stick) this.feed.scrollTop = this.feed.scrollHeight;
  }
  debugTurns() { return this.feed.querySelectorAll(".k-debug").length; }

  fail(text, e) {
    this.finish(e);
    const foot = el("footer", "final");
    foot.append(el("p", "fail", text));
    this.root.append(foot);
    this.val.className = "val fail";
    this.val.textContent = "Lỗi";
  }
  stop(text) {
    if (this.state === "finished") return;
    this.finish();
    this.feed.append(el("p", "wait", text));
    this.val.className = "val idle";
    this.val.textContent = text;
  }
}

/* ---------- Running ---------- */
function setRunning(on) {
  $("run").textContent = on ? "Dừng" : "Chạy";
  $("run").classList.toggle("stop", on);
  clearInterval(ticker);
  if (on) ticker = setInterval(() => { const n = performance.now(); Object.values(lanes).forEach((l) => l.tick(n)); }, 100);
}

async function run() {
  $("notice").textContent = "";
  const methods = [...document.querySelectorAll("#methods :checked")].map((i) => i.value);
  const body = {
    methods, model: $("model").value, think: $("think").value,
    retries: Number($("retries").value), parallel: Boolean($("parallel").value),
    ...(current ? { dataset: current.dataset, id: current.id }
      : { question: $("question").value, answer: $("answer").value }),
  };
  controller = new AbortController();
  const mine = controller;
  setRunning(true);
  let ended = false, started = false;
  try {
    const resp = await fetch("/api/run", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: mine.signal,
    });
    if (!resp.ok) throw new Error((await resp.json()).error);
    started = true;
    lanes = Object.fromEntries(config.methods.filter((m) => methods.includes(m.id)).map((m) => [m.id, new Lane(m)]));
    $("lanes").classList.remove("focus");
    $("lanes").replaceChildren(...Object.values(lanes).map((l) => l.root));
    $("board").replaceChildren(...Object.values(lanes).map((l) => l.score));
    $("results").hidden = false;
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });

    const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const e = JSON.parse(line);
        if (e.t === "end") ended = true;
        else if (e.m) lanes[e.m].on(e);
      }
    }
    if (!ended) throw new Error("Mất kết nối tới server. Kiểm tra cửa sổ đang chạy ./deploy.");
  } catch (err) {
    if (!mine.signal.aborted) {
      $("notice").textContent = err instanceof TypeError ? "Không kết nối được server. Kiểm tra cửa sổ đang chạy ./deploy." : err.message;
      mine.abort();
    }
  } finally {
    if (started) Object.values(lanes).forEach((l) => l.stop("Đã dừng"));
    controller = null;
    setRunning(false);
  }
}

/* ---------- Choosing a problem ---------- */
async function problems(name) {
  if (!problemCache[name]) {
    const resp = await fetch(`/api/problems?dataset=${encodeURIComponent(name)}`);
    if (!resp.ok) throw new Error("Không tải được dataset.");
    problemCache[name] = await resp.json();
  }
  return problemCache[name];
}
function preview() {
  const q = $("question").value;
  $("preview").hidden = !/[$\\]/.test(q);
  if (!$("preview").hidden) renderInto($("preview"), q);
}
function choose(dataset, p, past) {
  current = { dataset, id: p.id };
  $("question").value = p.question.trim();
  $("answer").value = p.answer;
  let text = `${config.datasets[dataset]} · ${p.id}`;
  if (past) text += ` · Kết quả benchmark đã lưu: ${Object.entries(past).map(([m, ok]) => `${m} ${ok ? "✓" : "✗"}`).join(", ")}`;
  $("source").textContent = text;
  document.querySelectorAll("#picks button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === p.id)));
  preview();
}
function custom() { // an edited problem is no longer the dataset's
  current = null;
  $("source").textContent = "";
  document.querySelectorAll("#picks button").forEach((b) => b.setAttribute("aria-pressed", "false"));
}
const guard = (fn) => async (...a) => { try { await fn(...a); } catch (e) { $("notice").textContent = e.message; } };

async function showList() {
  const name = $("dataset").value, all = await problems(name);
  if (name !== $("dataset").value) return;
  const q = $("search").value.trim().toLowerCase();
  const hits = all.filter((p) => !q || `${p.id} ${p.subject || ""} ${p.question}`.toLowerCase().includes(q));
  $("list").replaceChildren(...hits.slice(0, 100).map((p) => {
    const b = el("button");
    b.type = "button";
    b.append(el("small", "", [p.subject, p.id].filter(Boolean).join(" · ")), el("span", "", p.question));
    b.onclick = () => { choose(name, p); $("browser").close(); };
    return b;
  }));
  if (!hits.length) $("list").append(el("p", "", "Không có bài nào khớp."));
  else if (hits.length > 100) $("list").append(el("p", "", `Còn ${num(hits.length - 100)} bài nữa, gõ thêm từ khóa để lọc.`));
  $("list").scrollTop = 0;
}

async function refreshKey() {
  config = await (await fetch("/api/config")).json();
  const host = config.host.replace(/^https?:\/\//, "");
  const ok = config.has_key || !config.cloud;
  $("key").className = `key ${ok ? "ok" : "bad"}`;
  $("key").textContent = !ok ? "Chưa có OLLAMA_API_KEY trong .env" : config.has_key ? `Đã có API key · ${host}` : `Dùng Ollama tại ${host}`;
}

async function init() {
  addFrame(document.querySelector("h1"));
  await refreshKey();
  $("model").value = config.model;
  for (const m of config.methods) {
    const l = el("label", "method"), i = el("input");
    i.type = "checkbox"; i.value = m.id; i.checked = DEFAULT_METHODS.includes(m.id);
    l.append(i, el("b", "", m.id), el("small", "", m.desc));
    $("methods").append(l);
  }
  for (const [id, name] of Object.entries(config.datasets)) $("dataset").append(new Option(name, id));
  for (const p of config.picks) {
    const b = el("button", "", p.title);
    b.type = "button"; b.dataset.id = p.id;
    b.onclick = guard(async () => choose(p.dataset, (await problems(p.dataset)).find((x) => x.id === p.id), p.past));
    $("picks").append(b);
  }
  $("composer").onsubmit = (e) => { e.preventDefault(); controller ? controller.abort() : run(); };
  $("question").oninput = () => { custom(); preview(); };
  $("answer").oninput = custom;
  $("question").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !controller) run(); };
  $("browse").onclick = guard(async () => { $("browser").showModal(); await showList(); });
  $("dataset").onchange = guard(showList);
  $("search").oninput = guard(showList);
  $("close").onclick = () => $("browser").close();
  $("random").onclick = guard(async () => {
    const all = await problems($("dataset").value);
    choose($("dataset").value, all[Math.floor(Math.random() * all.length)]);
  });
  window.addEventListener("focus", () => { if (!controller) refreshKey().catch(() => {}); });
  $("picks").firstChild.click();
  const models = await (await fetch("/api/models")).json();
  $("models").replaceChildren(...models.map((m) => new Option(m, m)));
}
init().catch((e) => { $("notice").textContent = `Không tải được trang: ${e.message}`; });
