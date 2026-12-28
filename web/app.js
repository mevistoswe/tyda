"use strict";
// Lokalt webbgränssnitt. All text sätts via textContent/value (aldrig innerHTML) för säkerhets skull.
const $ = (s) => document.querySelector(s);
const SVG = "http://www.w3.org/2000/svg";
let job = null, zoom = 1, dirty = false, edits = 0, keepView = null;

const confClass = (c) => (c >= 0.85 ? "high" : c >= 0.6 ? "mid" : "low");
const setStatus = (msg, err = false) => { $("#status").textContent = msg; $("#status").className = err ? "error" : ""; };

// --- Inloggning (bara när tjänsten har konton) ---
// Alla anrop går genom api(). Har inloggningen gått ut frågar den efter lösenordet och gör sedan om anropet,
// så att osparad text finns kvar på sidan och sparandet går igenom.
let me = null, loggingIn = null;
async function api(url, opts) {
  for (;;) {
    const r = await fetch(url, opts);
    if (r.status !== 401) return r;
    await (loggingIn ??= askLogin().finally(() => { loggingIn = null; }));
  }
}
const postJson = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const errorText = async (r) => { const d = (await r.json().catch(() => ({}))).detail; return typeof d === "string" ? d : r.statusText; };
function showMe(user) {
  me = user;
  $("#me").hidden = !me.login;
  $("#me-name").textContent = me.name || "";
}
function askLogin() {
  const box = $("#login"), form = $("#login-form");
  if (me?.name) $("#login-name").value = me.name;
  $("#login-error").textContent = "";
  let waiting = true;
  box.onclose = () => { if (waiting) box.showModal(); };   // Chrome stänger vid andra trycket på Esc
  box.showModal();
  (me?.name ? $("#login-password") : $("#login-name")).focus();
  return new Promise((done) => {
    form.onsubmit = async (e) => {
      e.preventDefault();
      $("#login-go").disabled = true;
      try {
        const r = await postJson("/api/login", { name: $("#login-name").value, password: $("#login-password").value });
        $("#login-password").value = "";
        if (!r.ok) { $("#login-error").textContent = await errorText(r); $("#login-password").focus(); return; }
        const user = await r.json();
        if (me?.name && me.name !== user.name) { leave(); return; }   // någon annan: visa inget av det som var öppet
        showMe(user);
        waiting = false;
        box.close();
        done();
      } catch { $("#login-error").textContent = "Tjänsten svarar inte. Försök igen."; }
      finally { $("#login-go").disabled = false; }
    };
  });
}
$("#login").addEventListener("cancel", (e) => e.preventDefault());
function leave() {
  dirty = false;
  localStorage.removeItem("lastFolder");
  history.replaceState(null, "", location.pathname);
  location.reload();
}
// Nås även från inloggningen: AGPL kräver att alla som använder tjänsten erbjuds källkoden.
for (const b of document.querySelectorAll(".about-btn")) b.addEventListener("click", () => $("#about").showModal());
$("#about-close").addEventListener("click", () => $("#about").close());
$("#logout").addEventListener("click", async () => {
  if (dirty && !confirm("Osparade ändringar försvinner. Logga ut ändå?")) return;
  try { const r = await fetch("/api/logout", { method: "POST" }); if (!r.ok && r.status !== 401) throw new Error(r.statusText); leave(); }
  catch (err) { setStatus("Kunde inte logga ut: " + err.message, true); }
});
$("#password-btn").addEventListener("click", () => { $("#password-form").reset(); $("#password-error").textContent = ""; $("#password").showModal(); });
$("#password-cancel").addEventListener("click", () => $("#password").close());
$("#password-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if ($("#password-new").value !== $("#password-again").value) { $("#password-error").textContent = "De nya lösenorden är olika."; return; }
  try {
    const r = await postJson("/api/password", { old: $("#password-old").value, new: $("#password-new").value });
    if (!r.ok) { $("#password-error").textContent = await errorText(r); return; }
    $("#password").close();
    $("#password-form").reset();
    setStatus("Lösenordet är bytt. Andra webbläsare är utloggade.");
  } catch { $("#password-error").textContent = "Tjänsten svarar inte. Försök igen."; }
});

// Vald bild: namn + liten förhandsvisning (TIFF kan webbläsaren inte visa; då bara namnet)
function showChosen() {
  const f = $("#file").files[0], th = $("#file-thumb");
  $("#file-label").textContent = f?.name || "Välj bild…";
  if (th.src) URL.revokeObjectURL(th.src);
  if (f && /^image\/(jpeg|png|webp)$/.test(f.type)) { th.src = URL.createObjectURL(f); th.hidden = false; }
  else { th.removeAttribute("src"); th.hidden = true; }
}
$("#file").addEventListener("change", showChosen);
// Dra och släpp en bild var som helst på sidan (t.ex. från Filer, som visar miniatyrer)
window.addEventListener("dragover", (e) => { if (e.dataTransfer?.types.includes("Files")) { e.preventDefault(); document.body.classList.add("dropping"); } });
window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dropping"); });
window.addEventListener("drop", (e) => {
  document.body.classList.remove("dropping");
  const f = e.dataTransfer?.files?.[0]; if (!f) return;
  e.preventDefault();
  if (!/^image\//.test(f.type)) { setStatus("Det där är ingen bild."); return; }
  const dt = new DataTransfer(); dt.items.add(f); $("#file").files = dt.files; showChosen();
});

$("#upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = $("#file").files[0];   // osparade ändringar i den öppna granskningen rörs inte, se follow
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f); fd.append("mode", $("#mode").value); fd.append("layout", $("#layout").value); fd.append("two_page", $("#two_page").value);
  fd.append("context", $("#doc-context").value.trim());
  fd.append("folder", $("#up-folder").value.trim());
  localStorage.setItem("lastFolder", $("#up-folder").value.trim());
  fd.append("wait", "false");
  $("#go").disabled = true;
  setStatus("Laddar upp…");
  try {
    const r = await api("/api/transcribe", { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    follow((await r.json()).job_id, f.name);
  } catch (err) { setStatus("Fel: " + err.message, true); }
  finally { $("#go").disabled = false; }
});

// Följer en sida i kön och öppnar den när den är läst. Har granskaren öppnat något annat eller börjat
// ändra under tiden öppnas den inte, utan bara ett meddelande visas.
let following = null;   // den senast uppladdade sidan äger statusraden
const WAIT_TEXT = {
  waiting: (s) => !s.reader_online ? "Sidan är sparad och väntar. Den läses när datorn med modellerna är igång."
    : s.ahead ? `Väntar i kön (${s.ahead} ${s.ahead === 1 ? "sida" : "sidor"} före)…` : "Väntar i kön…",
  reading: () => "Segmenterar och transkriberar… (första körningen laddar modellerna)",
};
async function follow(id, name) {
  const before = job, t0 = performance.now();
  following = id;
  for (;;) {
    let s;
    try {
      const r = await api(`/api/jobs/${id}/state`);
      if (r.status === 404) { if (following === id) setStatus(`${name} togs bort innan den var läst.`); return; }
      if (!r.ok) throw new Error(r.statusText);
      s = await r.json();
    } catch { await new Promise((ok) => setTimeout(ok, 3000)); continue; }   // t.ex. omstart av tjänsten
    if (!$("#jobs").hidden && (s.state === "done" || s.state === "failed")) showJobs();
    if (s.state === "failed") { setStatus(`${name} kunde inte läsas: ${s.error} Försök igen under Mina granskningar.`, true); return; }
    if (s.state === "done") {
      const seconds = ((performance.now() - t0) / 1000).toFixed(1);
      if (job !== before || dirty) { setStatus(`${name} är läst och finns under Mina granskningar.`); return; }
      if (await loadJob(id, () => job === before && !dirty)) {
        history.replaceState(null, "", "#" + id);
        setStatus(`${job.n_lines} rader på ${seconds} s`);
      }
      return;
    }
    if (following === id) setStatus(WAIT_TEXT[s.state](s));
    await new Promise((ok) => setTimeout(ok, 700));
  }
}

// stillCurrent: anropas när svaret har kommit; false = visa det inte (något ändrades under hämtningen)
async function loadJob(id, stillCurrent = () => true) {
  const r = await api(`/api/jobs/${id}`);
  const loaded = r.ok ? await r.json() : null;
  if (!stillCurrent()) return false;
  if (loaded) { job = loaded; dirty = false; render(); $("#jobs").hidden = true; setStatus(`Öppnade ${job.filename}`); }
  else if (r.status === 409) follow(id, "Sidan");   // adressen till en sida som inte är läst än
  else setStatus("Granskningen finns inte längre.", true);
  return !!loaded;
}

// --- Mina granskningar: alla sparade jobb, senast ändrad först ---
let jobsCache = [], allFolders = [], jobsTimer = null;
function showJobs() {
  $("#jobs").hidden = false;
  $("#jobs-list").textContent = "Hämtar…";
  return refreshJobs();
}
async function refreshJobs() {
  try {
    const [r, rf] = await Promise.all([api("/api/jobs"), api("/api/folders")]);
    jobsCache = await r.json(); allFolders = await rf.json();
    const folders = allFolders;
    $("#folders").replaceChildren(...folders.map((f) => Object.assign(document.createElement("option"), { value: f })));
    const sel = $("#jobs-folder"), keep = sel.value;
    sel.replaceChildren(new Option("Alla kataloger", "*"), ...folders.map((f) => new Option(f, f)),
      ...(jobsCache.some((j) => !j.folder) && folders.length ? [new Option("(utan katalog)", "")] : []));
    sel.value = [...sel.options].some((o) => o.value === keep) ? keep : "*";
    drawJobs();
    clearTimeout(jobsTimer);   // håll listan aktuell så länge något väntar
    if (jobsCache.some((j) => j.state === "waiting" || j.state === "reading"))
      jobsTimer = setTimeout(() => { if (!$("#jobs").hidden) refreshJobs(); }, 3000);
  }
  catch (err) { $("#jobs-list").textContent = "Fel: " + err.message; }
}
function drawJobs() {
  const q = $("#jobs-filter").value.trim().toLowerCase();
  const fsel = $("#jobs-folder").value;
  const list = jobsCache.filter((j) => (fsel === "*" || j.folder === fsel)
    && (!q || `${j.filename} ${j.context} ${j.folder}`.toLowerCase().includes(q)));
  if (!list.length) { $("#jobs-list").textContent = jobsCache.length ? "Inga träffar." : "Inga sparade granskningar än."; return; }
  // Grupperat per katalog (katalog i bokstavsordning, granskningar utan katalog sist)
  const groups = new Map();
  if (!q) for (const f of allFolders) if (fsel === "*" || fsel === f) groups.set(f, []);   // även tomma kataloger
  for (const j of [...list].sort((a, b) => (a.folder || "\uffff").localeCompare(b.folder || "\uffff", "sv"))) {
    if (!groups.has(j.folder)) groups.set(j.folder, []); groups.get(j.folder).push(j);
  }
  $("#jobs-list").replaceChildren(...[...groups].flatMap(([folder, items]) => {
    const h = document.createElement("h3"); h.className = "job-folder"; h.textContent = folder || "Utan katalog";
    if (folder && !items.length) {
      const empty = document.createElement("p"); empty.className = "job-empty";
      empty.textContent = "Tom. Flytta hit granskningar med väljaren på korten, eller välj katalogen vid uppladdning. ";
      const rm = document.createElement("button"); rm.type = "button"; rm.textContent = "Ta bort katalogen";
      rm.addEventListener("click", async () => { await api(`/api/folders/${encodeURIComponent(folder)}`, { method: "DELETE" }); showJobs(); });
      empty.append(rm);
      return [h, empty];
    }
    return [h, ...items.map(card)];
  }));
}
function card(j) {
  {
    const a = document.createElement("a"); a.className = "job-card" + (job && j.job_id === job.job_id ? " current" : "");
    a.href = "#" + j.job_id;
    const img = document.createElement("img"); img.loading = "lazy"; img.alt = ""; img.src = `/api/jobs/${j.job_id}/thumb`;
    const t = document.createElement("div"); t.className = "job-text";
    const name = document.createElement("b"); name.textContent = j.filename || j.job_id;
    const bar = document.createElement("div"); bar.className = "job-bar";
    const unread = j.state !== "done";   // väntar, läses eller misslyckades: inget att öppna än
    const fill = document.createElement("span"); fill.style.width = `${j.n_lines ? (100 * j.sure) / j.n_lines : 0}%`; bar.append(fill);
    const info = document.createElement("small");
    info.textContent = `${j.sure} av ${j.n_lines} rader säkra` + (j.partial ? ` · ${j.partial} delvis` : "")
      + (j.imported ? ` · från ${j.imported}` : "") + (j.unclear ? ` · ${j.unclear} svårtolkade` : "") + ` · ändrad ${j.changed}`;
    if (unread) {
      a.removeAttribute("href"); a.classList.add("unread");
      info.textContent = j.state === "failed" ? `Kunde inte läsas: ${j.error}` : j.state === "reading" ? "Läses nu…"
        : j.reader_online ? "Väntar i kön" : "Väntar tills datorn med modellerna är igång";
      info.classList.toggle("error", j.state === "failed");
      t.append(name, info);
      if (j.state === "failed") {
        const again = document.createElement("button"); again.type = "button"; again.textContent = "Försök igen";
        again.addEventListener("click", async () => {
          const r = await api(`/api/jobs/${j.job_id}/retry`, { method: "POST" });
          if (r.ok) follow(j.job_id, j.filename); else setStatus("Kunde inte försöka igen: " + ((await r.json()).detail || r.statusText), true);
          showJobs();
        });
        t.append(again);
      }
    } else t.append(name, bar, info);
    if (j.context) { const c = document.createElement("small"); c.className = "job-ctx"; c.textContent = j.context; t.append(c); }
    const del = document.createElement("button"); del.type = "button"; del.className = "job-del"; del.textContent = "×";
    del.title = "Ta bort granskningen (flyttas till papperskorgen data/sessions_deleted)";
    del.addEventListener("click", async (e) => {
      e.preventDefault(); e.stopPropagation();
      const warn = j.sure || j.edited ? `\n\nObs: ${j.sure} säkra rader och ${j.edited} rättade rader följer med.` : "";
      if (!confirm(`Ta bort "${j.filename}"?${warn}`)) return;
      const r = await api(`/api/jobs/${j.job_id}`, { method: "DELETE" });
      if (!r.ok) { setStatus("Kunde inte ta bort: " + ((await r.json()).detail || r.statusText), true); return; }
      if (job && job.job_id === j.job_id) { job = null; announce(null); $("#conflict").hidden = true; $("#workspace").hidden = true; history.replaceState(null, "", location.pathname); }
      showJobs();
    });
    const mv = document.createElement("select"); mv.className = "job-move"; mv.title = "Flytta till katalog";
    mv.append(new Option("Utan katalog", ""), ...allFolders.map((f) => new Option(f, f)));
    mv.value = j.folder || "";
    mv.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); });
    mv.addEventListener("change", async () => {
      await api(`/api/jobs/${j.job_id}/folder`, { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder: mv.value }) });
      if (job && job.job_id === j.job_id) { job.folder = mv.value; $("#ctx-folder").value = mv.value; }
      showJobs();
    });
    if (!unread) t.append(mv);
    a.append(img, t, del);
    return a;
  }
}
$("#jobs-btn").addEventListener("click", () => ($("#jobs").hidden ? showJobs() : ($("#jobs").hidden = true)));
$("#jobs-close").addEventListener("click", () => { $("#jobs").hidden = true; });
$("#jobs-filter").addEventListener("input", drawJobs);
$("#jobs-folder").addEventListener("change", drawJobs);
$("#folder-new").addEventListener("click", async () => {
  const name = (prompt("Namn på den nya katalogen:") || "").trim(); if (!name) return;
  const r = await api("/api/folders", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: name }) });
  if (!r.ok) { setStatus("Kunde inte skapa katalogen: " + ((await r.json()).detail || r.statusText), true); return; }
  showJobs();
});
// Import från Transkribus m.fl.: en zip-fil blir en katalog med en granskning per sida
$("#import-btn").addEventListener("click", () => $("#import-file").click());
$("#import-file").addEventListener("change", async () => {
  const f = $("#import-file").files[0], out = $("#import-result"), btn = $("#import-btn");
  $("#import-file").value = "";
  if (!f) return;
  const say = (text, items = []) => {
    const ul = document.createElement("ul"); ul.append(...items.map((t) => Object.assign(document.createElement("li"), { textContent: t })));
    out.replaceChildren(text, ...(items.length ? [ul] : [])); out.hidden = false;
  };
  if (f.size > 500 * 1024 * 1024) { say("Zip-filen är för stor (max 500 MB). Dela upp exporten."); return; }
  btn.disabled = true; say(`Importerar ${f.name}…`);
  try {
    const fd = new FormData(); fd.append("file", f);
    const r = await api("/api/import", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await errorText(r));
    const j = await r.json(), n = j.imported.length;
    say(`${n} ${n === 1 ? "sida" : "sidor"} importerades${n ? ` till katalogen ${j.folder}` : ""}.`
      + (j.lost ? ` ${j.lost} textavsnitt saknade läge på sidan och kunde inte tas med.` : "")
      + (j.skipped.length ? " Följande togs inte med:" : ""), j.skipped.map((s) => `${s.file}: ${s.reason}`));
    refreshJobs();
  } catch (err) { say("Kunde inte importera: " + err.message); }
  finally { btn.disabled = false; }
});
$("#reread").addEventListener("click", async () => {
  if (dirty && !(await saveReview())) { setStatus("Granskningen kunde inte sparas, så sidan lästes inte.", true); return; }
  const opened = job, btn = $("#reread");
  btn.disabled = true; setStatus("Tyda läser raderna…");
  try {
    const j = await inTurn(async () => {
      const r = await api(`/api/jobs/${opened.job_id}/reread`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: $("#mode").value }) });
      if (!r.ok) throw new Error(await errorText(r));
      const a = await r.json();
      if (opened.version === a.version_before) opened.version = a.version;
      return a;
    });
    if (job !== opened) return;
    if (await loadJob(opened.job_id, () => job === opened && !dirty)) setStatus(`Tyda läser ${j.differ} av ${j.lines} rader annorlunda. F8 går till nästa.`);
    else if (job === opened) setStatus("Klart. Spara och ladda om sidan för att se Tydas läsningar.");
  } catch (err) { if (job === opened) setStatus("Kunde inte läsa: " + err.message, true); }
  finally { btn.disabled = false; }
});
$("#up-folder").value = localStorage.getItem("lastFolder") || "";
window.addEventListener("hashchange", () => {
  const id = location.hash.slice(1);
  if (!id || (job && id === job.job_id)) { $("#jobs").hidden = true; return; }
  if (dirty && !confirm("Osparade ändringar i den öppna granskningen försvinner. Fortsätta?")) {
    if (job) history.replaceState(null, "", "#" + job.job_id);
    return;
  }
  loadJob(id);
});

function allLines() { return job.regions.flatMap((r) => r.lines); }
function currentText(ln) { return ln.reviewed ?? ln.diplomatic; }
const words = (t) => t.split(/\s+/).filter(Boolean);
const LOW_WORD = 0.5;   // ord under denna modellsäkerhet markeras som tveksamma

// Parning av två ordlistor (längsta gemensamma delsekvens): ger map nyIndex → gammaltIndex
function alignWords(a, b) {
  const n = a.length, m = b.length, L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const map = new Map();
  for (let i = 0, j = 0; i < n && j < m;) {
    if (a[i] === b[j]) { map.set(j, i); i++; j++; } else if (L[i + 1][j] >= L[i][j + 1]) i++; else j++;
  }
  return map;
}
// Modellsäkerhet per ord i nuvarande text (null för ord som granskaren ändrat)
function wordConfs(ln) {
  const cur = words(currentText(ln));
  if (!ln.words) return cur.map(() => null);
  const map = alignWords(ln.words.map((w) => w.t), cur);
  return cur.map((_, j) => (map.has(j) ? ln.words[map.get(j)].c : null));
}
// Importerade rader saknar modellsäkerhet. De är tveksamma först när Tyda läst dem och kommit fram till något annat.
const isImported = (ln) => ln.confidence == null;
function readsDiffer(ln) {
  const read = (ln.alternatives || []).filter((a) => a.model !== "import"), same = (t) => words(t).join(" ");
  return read.length > 0 && read.every((a) => same(a.text) !== same(currentText(ln)));
}
function isUncertain(ln) {
  if (isImported(ln)) return ln.status !== "sure" && !ln.unclear && readsDiffer(ln);
  return ln.status !== "sure" && !ln.unclear && (confClass(ln.confidence) === "low" || wordConfs(ln).some((c) => c != null && c < LOW_WORD));
}

// Samma granskning i två flikar: flikarna hör av sig till varandra. Spärren finns på servern (version).
const tabs = new BroadcastChannel("tyda");
let announced = null;
function announce(id) {
  if (announced && announced !== id) tabs.postMessage({ type: "left", id: announced });
  if (announced !== id) $("#other-tab").hidden = true;
  announced = id;
  if (id) tabs.postMessage({ type: "open", id });
}
tabs.onmessage = ({ data }) => {
  if (!announced || data.id !== announced) return;
  $("#other-tab").hidden = data.type === "left";
  if (data.type !== "here") tabs.postMessage({ type: data.type === "open" ? "here" : "open", id: announced });
};
window.addEventListener("pagehide", () => announce(null));
window.addEventListener("pageshow", (e) => { if (e.persisted && job) announce(job.job_id); });

function render() {
  $("#workspace").hidden = false; $("#conflict").hidden = true;
  announce(job.job_id);
  dirty = false; $("#save-state").textContent = "";
  const img = $("#page");
  img.onload = () => {
    if (keepView) { zoom = keepView.zoom; applyZoom(); $("#canvas-wrap").scrollTo(keepView.left, keepView.top); keepView = null; }
    else fitZoom();
    buildCrops();
  };
  img.src = `/api/jobs/${job.job_id}/image`;
  const svg = $("#overlay");
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${job.width} ${job.height}`);
  const byId = Object.fromEntries(allLines().map((l) => [l.id, l]));
  for (const reg of job.regions) {
    const rp = document.createElementNS(SVG, "polygon");
    rp.setAttribute("points", reg.polygon.map((p) => p.join(",")).join(" "));
    rp.classList.add("region"); svg.append(rp);
    for (const ln of reg.lines) {
      const poly = document.createElementNS(SVG, "polygon");
      poly.setAttribute("points", ln.polygon.map((p) => p.join(",")).join(" "));
      poly.dataset.id = ln.id;
      if (!isImported(ln) && confClass(ln.confidence) === "low") poly.classList.add("low");
      poly.addEventListener("click", () => activate(ln.id, true));
      svg.append(poly);
    }
  }
  const list = $("#lines");
  list.replaceChildren();
  const multiPage = new Set(job.rows.map((r) => r.page)).size > 1;
  let prevKey = null;
  job.rows.forEach((row, n) => {
    const key = `${row.page}|${row.region}`;
    if (key !== prevKey) {
      const head = document.createElement("div");
      head.className = "region-head";
      const reg = job.regions.find((r) => r.id === row.region);
      head.textContent = [multiPage ? `sida ${row.page + 1}` : null,
        row.layout === "table" ? "register – läses rad för rad över hela sidan" : (reg?.kind === "marginal" ? "marginal" : reg?.kind === "extra" ? "övrig text utanför regioner" : "löptext")]
        .filter(Boolean).join(" · ");
      if (row.layout === "table" && prevKey?.startsWith(`${row.page}|`)) head.textContent = "";
      if (head.textContent) list.append(head);
    }
    prevKey = key;
    const lines = row.lines.map((id) => byId[id]);
    const div = document.createElement("div");
    div.className = "line"; div.id = "row-" + row.id;
    const canvas = document.createElement("canvas"); canvas.className = "crop"; canvas.dataset.row = row.id;
    const fields = document.createElement("div"); fields.className = "row";
    const num = document.createElement("span"); num.className = "num"; num.textContent = n + 1;
    fields.append(num);
    const machine = document.createElement("div"); machine.className = "machine";
    for (const ln of lines) {
      const cell = document.createElement("div"); cell.className = "cell"; cell.id = "line-" + ln.id;
      cell.style.flexGrow = String(Math.max(1, ln.bbox[2] - ln.bbox[0]));
      const ta = document.createElement("textarea");
      ta.value = currentText(ln); ta.rows = 1; ta.spellcheck = false; ta.lang = "sv";
      ta.title = isImported(ln) ? "Importerad text" : `Modellsäkerhet ${Math.round(ln.confidence * 100)} %`;
      if (!isImported(ln)) ta.classList.add("c-" + confClass(ln.confidence));
      ta.addEventListener("focus", () => { div._focusLine = ln; activate(ln.id, false); });
      let before = words(currentText(ln));
      ta.addEventListener("input", () => {
        ln.reviewed = ta.value === ln.diplomatic ? null : ta.value;
        const after = words(currentText(ln)), map = alignWords(before, after);
        if (ln.status !== "sure") {
          // Behåll säkra ord som finns kvar; ord som granskaren själv skrivit räknas som säkra,
          // men inte ord från ett inklickat förslag (andra läsningar, AI)
          const old = new Set(ln.sure || []), keep = [], typed = !ta._suggested;
          after.forEach((_, j) => { if (map.has(j) ? old.has(map.get(j)) : typed) keep.push(j); });
          ln.sure = keep; ln.status = keep.length ? "partial" : "none";
        }
        before = after;
        markEdited(div, lines, machine); paintRow(div, lines); touch(); scheduleRefresh();
      });
      ta.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) {   // godkänn raden och gå vidare
          ev.preventDefault(); setRowSure(div, lines, true); nextRow(div, false);
        } else if (ev.key === "Enter" && !ev.shiftKey) {
          ev.preventDefault(); nextRow(div, false);
        } else if (ev.key === "F8" || (ev.altKey && ev.key === "ArrowDown")) {
          ev.preventDefault(); nextRow(div, true);
        }
      });
      const chips = document.createElement("div"); chips.className = "words";
      cell.append(ta, chips);
      // Lägen med flera modeller: övriga läsningar av raden. Klick = ta in läsningen i fältet.
      const others = new Map();   // text → modeller som läste så
      for (const a of ln.alternatives || []) if (a.text && a.text !== ln.diplomatic) others.set(a.text, [...(others.get(a.text) || []), a]);
      if (others.size) {
        const alts = document.createElement("div"); alts.className = "alts";
        const lab = document.createElement("span"); lab.textContent = "andra läsningar:"; alts.append(lab);
        for (const [text, by] of others) {
          const b = document.createElement("button");
          b.type = "button"; b.tabIndex = -1; b.textContent = text;
          b.title = `${by.map((a) => a.model === "import" ? "importerad text" : `${a.model.split("/").pop()}, modellsäkerhet ${Math.round(a.confidence * 100)} %`).join(" · ")} · klicka för att använda`;
          b.addEventListener("mousedown", (e) => e.preventDefault());
          b.addEventListener("click", () => applySuggestion(ta, ln, text, undo));
          alts.append(b);
        }
        const undo = document.createElement("button");
        undo.type = "button"; undo.tabIndex = -1; undo.className = "undo"; undo.hidden = true;
        undo.textContent = "↶ ångra"; undo.title = "Återställ texten som stod innan du klickade på ett förslag";
        undo.addEventListener("mousedown", (e) => e.preventDefault());
        undo.addEventListener("click", () => undoSuggestion(ta, ln, undo));
        alts.append(undo);
        cell.append(alts);
      }
      fields.append(cell);
    }
    const read = lines.filter((l) => !isImported(l)), worst = Math.min(...read.map((l) => l.confidence));
    const badge = document.createElement("span");
    badge.className = "conf " + confClass(worst); badge.textContent = Math.round(worst * 100) + "%";
    badge.title = "Maskinens säkerhet för sin ursprungliga läsning (lägsta på raden, medelsannolikhet per token). En grov indikator, inte ett felmått. Ändras inte när du rättar, men visas grön när raden är markerad som säker.";
    if (!read.length) { badge.className = "conf imported"; badge.textContent = "import"; badge.title = "Importerad text. Tyda har inte läst raden, så modellsäkerhet saknas."; }
    const okBtn = document.createElement("button");
    okBtn.type = "button"; okBtn.className = "ok-btn"; okBtn.textContent = "✓";
    okBtn.title = "Hela raden är säker (Ctrl+Enter). Används som träningsdata.";
    okBtn.addEventListener("click", () => setRowSure(div, lines, !lines.every((l) => l.status === "sure")));
    const spBtn = document.createElement("button");
    spBtn.type = "button"; spBtn.className = "sp-btn"; spBtn.textContent = "Aa";
    spBtn.title = "Avvikande skrift (kanslistil, fraktur, prydnadsstil). Raden väger tyngre i träningen.";
    spBtn.addEventListener("click", () => { const on = !lines.every((l) => l.special_script); lines.forEach((l) => { l.special_script = on; }); paintRow(div, lines); touch(); });
    const aiBtn = document.createElement("button");
    aiBtn.type = "button"; aiBtn.className = "ai-btn"; aiBtn.textContent = "AI";
    aiBtn.title = "Fråga den lokala AI-modellen om raden (läsning, betydelse). Svaren är förslag och kan vara fel.";
    aiBtn.addEventListener("click", () => toggleAi(div, lines));
    const unBtn = document.createElement("button");
    unBtn.type = "button"; unBtn.className = "un-btn"; unBtn.textContent = "?";
    unBtn.title = "Svårtolkad: du har tittat på raden men kan inte läsa den säkert. Hoppas över av F8/Nästa tveksamma. Påverkar inte träningen (bara säkra ord används).";
    unBtn.addEventListener("click", () => { const on = !lines.every((l) => l.unclear); lines.forEach((l) => { l.unclear = on; }); paintRow(div, lines); touch(); });
    fields.append(badge, okBtn, spBtn, unBtn, aiBtn);
    div.append(canvas, fields, machine);
    div._lines = lines;
    markEdited(div, lines, machine);
    paintRow(div, lines);
    list.append(div);
  });
  const base = `/api/jobs/${job.job_id}/export`;
  $("#exp-txt").href = `${base}?format=txt&layer=reviewed`;
  $("#exp-page").href = `${base}?format=pagexml&layer=reviewed`;
  $("#exp-json").href = `${base}?format=json`;
  $("#exp-mod").href = `${base}?format=txt&layer=modernized`;
  const lay = Object.values(job.layout || {}).map((v) => (v === "table" ? "register" : "löptext")).join(" + ");
  const imp = job.imported;
  $("#meta").textContent = imp ? `Importerad från ${imp.from} · layout: ${lay || "löptext"} · jobb ${job.job_id}`
    : `Modell: ${job.models.recognizer} · layout: ${lay || "löptext"} · segmentering ${job.timing_s.segmentation} s, igenkänning ${job.timing_s.recognition} s · jobb ${job.job_id}`;
  $("#imported").hidden = !imp;
  if (imp) $("#imported span").textContent = `Texten är importerad från ${imp.from}${imp.status ? ` (märkt ${imp.status} där)` : ""} och inte kontrollerad i Tyda. Den används inte som träningsdata.`;
  refreshTexts();
  loadAiModern();
  $("#ctx-edit").value = job.doc_context || "";
  $("#ctx-folder").value = job.folder || "";
  $("#ctx-sum").textContent = job.doc_context ? `– ${job.doc_context.slice(0, 60)}${job.doc_context.length > 60 ? "…" : ""}` : "(inga)";
  $("#ctx-state").textContent = "";
}

$("#ctx-save").addEventListener("click", async () => {
  const r = await api(`/api/jobs/${job.job_id}/context`, { method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ context: $("#ctx-edit").value }) });
  const j = await r.json();
  if (!r.ok) { $("#ctx-state").textContent = "Fel: " + (j.detail || r.statusText); return; }
  job.doc_context = j.context;
  const rf = await api(`/api/jobs/${job.job_id}/folder`, { method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folder: $("#ctx-folder").value }) });
  if (rf.ok) { job.folder = (await rf.json()).folder; $("#ctx-folder").value = job.folder; }
  $("#ctx-sum").textContent = j.context ? `– ${j.context.slice(0, 60)}${j.context.length > 60 ? "…" : ""}` : "(inga)";
  $("#ctx-state").textContent = "sparat";
});

function buildCrops() {
  const img = $("#page");
  const byId = Object.fromEntries(allLines().map((l) => [l.id, l]));
  for (const c of document.querySelectorAll("canvas.crop")) {
    const row = job.rows.find((r) => r.id === c.dataset.row);
    const bb = row.lines.map((id) => byId[id].bbox);
    const x0 = Math.min(...bb.map((b) => b[0])), y0 = Math.min(...bb.map((b) => b[1]));
    const x1 = Math.max(...bb.map((b) => b[2])), y1 = Math.max(...bb.map((b) => b[3]));
    c.width = x1 - x0; c.height = y1 - y0;
    c.getContext("2d").drawImage(img, x0, y0, c.width, c.height, 0, 0, c.width, c.height);
    // Visa med bibehållna proportioner: högst 56 px hög och högst panelens bredd
    const maxW = c.parentElement.clientWidth || 600;
    const h = Math.min(56, c.height, maxW * c.height / c.width);
    c.style.height = h + "px"; c.style.width = (h * c.width / c.height) + "px";
  }
}

// Ordknappar och radstatus. Klick på ett ord växlar "säkert"; tveksamma ord (låg modellsäkerhet) är markerade.
function paintRow(div, lines) {
  lines.forEach((ln) => {
    const chips = div.querySelector(`#line-${ln.id} .words`);
    const confs = wordConfs(ln), sure = new Set(ln.sure || []);
    chips.replaceChildren(...words(currentText(ln)).map((w, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = w; b.tabIndex = -1;
      const isSure = ln.status === "sure" || sure.has(i);
      b.className = "w" + (isSure ? " sure" : "") + (confs[i] != null && confs[i] < LOW_WORD ? " doubt" : "");
      b.title = (confs[i] != null ? `modellsäkerhet ${Math.round(confs[i] * 100)} %` : "ändrat av dig") + (isSure ? " · säkert" : " · klicka om du är säker på ordet");
      b.addEventListener("mousedown", (e) => e.preventDefault());   // behåll fokus i textfältet
      b.addEventListener("click", () => toggleWord(div, lines, ln, i));
      return b;
    }));
  });
  const all = lines.every((l) => l.status === "sure"), some = lines.some((l) => l.status !== "none");
  div.classList.toggle("sure", all);
  div.classList.toggle("partial", !all && some);
  div.classList.toggle("special", lines.some((l) => l.special_script));
  div.classList.toggle("unclear", lines.some((l) => l.unclear));
  div.classList.toggle("uncertain", lines.some(isUncertain));
  updateCounts();
}
function toggleWord(div, lines, ln, i) {
  const n = words(currentText(ln)).length;
  let sure = new Set(ln.status === "sure" ? [...Array(n).keys()] : ln.sure || []);
  sure.has(i) ? sure.delete(i) : sure.add(i);
  ln.sure = [...sure].sort((a, b) => a - b);
  ln.status = sure.size === n ? "sure" : sure.size ? "partial" : "none";
  if (ln.status === "sure") ln.sure = [];
  paintRow(div, lines); touch();
}
function setRowSure(div, lines, on) {
  lines.forEach((l) => { l.status = on ? "sure" : "none"; l.sure = []; });
  paintRow(div, lines); touch();
}
function nextRow(div, uncertainOnly) {
  let next = div.nextElementSibling;
  while (next && (!next.classList.contains("line") || (uncertainOnly && !next.classList.contains("uncertain")))) next = next.nextElementSibling;
  if (next) { next.querySelector("textarea")?.focus(); next.scrollIntoView({ block: "center", behavior: "smooth" }); }
  else if (uncertainOnly) setStatus("Inga fler tveksamma rader nedanför.");
}
// Prova ett förslag i fältet; första klicket sparar det som stod innan så att det kan ångras.
function applySuggestion(ta, ln, text, undoBtn) {
  if (!ln._undo) ln._undo = { text: ta.value, status: ln.status, sure: [...(ln.sure || [])] };
  ta._suggested = true; ta.value = text; ta.dispatchEvent(new Event("input")); ta._suggested = false;
  if (undoBtn) undoBtn.hidden = false;
}
function undoSuggestion(ta, ln, undoBtn) {
  const u = ln._undo; if (!u) return;
  ta._suggested = true; ta.value = u.text; ta.dispatchEvent(new Event("input")); ta._suggested = false;
  ln.status = u.status; ln.sure = u.sure; ln._undo = null;
  const div = ta.closest(".line"); paintRow(div, div._lines);
  div.querySelectorAll(".undo").forEach((b) => { b.hidden = true; });
}

// AI-hjälp per rad: lokal bildspråkmodell via /api/jobs/{id}/ask. Svaren skrivs aldrig in automatiskt.
function rowTexts(div) { return div._lines.map(currentText).join("  │  "); }
function toggleAi(div, lines) {
  let box = div.querySelector(".ai");
  if (box) { box.hidden = !box.hidden; if (!box.hidden) box.querySelector("input").focus(); return; }
  box = document.createElement("div"); box.className = "ai";
  const head = document.createElement("div"); head.className = "ai-head";
  head.textContent = "AI-tolkning (lokal modell) – förslag, inte källtext. Kan vara fel även när den låter säker.";
  const log = document.createElement("div"); log.className = "ai-log";
  const form = document.createElement("form");
  const q = document.createElement("input"); q.type = "text"; q.placeholder = "Fråga om raden…";
  q.value = "Är läsningen rimlig? Vad betyder orden?";
  const send = document.createElement("button"); send.type = "submit"; send.textContent = "Fråga";
  const full = document.createElement("label"); full.className = "ai-full";
  const fullCb = document.createElement("input"); fullCb.type = "checkbox"; fullCb.checked = localStorage.getItem("aiFullPage") === "1";
  fullCb.addEventListener("change", () => localStorage.setItem("aiFullPage", fullCb.checked ? "1" : "0"));
  full.title = "Annars får AI:n bara närmaste raderna och de rader du granskat. Hela sidans ogranskade text kan sprida felläsningar (uppmätt).";
  full.append(fullCb, " hela sidan");
  form.append(q, full, send);
  // Neutral prövning: kandidaterna utan avsändare, slumpad ordning, utan samtalet (mot medhåll)
  const cmp = document.createElement("div"); cmp.className = "ai-cmp";
  const cmpHead = document.createElement("div"); cmpHead.className = "ai-head";
  cmpHead.textContent = "Pröva läsningar neutralt: AI:n får kandidaterna utan att veta vem som föreslagit dem och utan samtalet, och väljer 3 gånger.";
  const chips = document.createElement("div"); chips.className = "cmp-chips";
  const addIn = document.createElement("input"); addIn.type = "text"; addIn.placeholder = "Lägg till en läsning att pröva…";
  const addBtn = document.createElement("button"); addBtn.type = "button"; addBtn.textContent = "Lägg till";
  const goBtn = document.createElement("button"); goBtn.type = "button"; goBtn.textContent = "Pröva neutralt";
  const handLbl = document.createElement("label"); handLbl.className = "ai-full";
  const handCb = document.createElement("input"); handCb.type = "checkbox"; handCb.checked = localStorage.getItem("cmpSameHand") === "1";
  handCb.addEventListener("change", () => localStorage.setItem("cmpSameHand", handCb.checked ? "1" : "0"));
  handLbl.title = "Skickar med radens övriga fält (t.ex. belopp) och upp till 3 andra rader på sidan som innehåller orden där läsningarna skiljer sig, så att AI:n kan jämföra skrivarens bokstäver. Långsammare, och kan ibland förvilla.";
  handLbl.append(handCb, " jämför med mer kontext");
  const cmpRow = document.createElement("div"); cmpRow.className = "cmp-row"; cmpRow.append(addIn, addBtn, handLbl, goBtn);
  const cmpOut = document.createElement("div"); cmpOut.className = "cmp-out";
  cmp.append(cmpHead, chips, cmpRow, cmpOut);
  box.append(head, log, form, cmp);
  div.append(box);
  const history = [];
  const pickLine = () => (div._focusLine && lines.includes(div._focusLine) ? div._focusLine
    : lines.reduce((a, b) => ((b.bbox[2] - b.bbox[0]) > (a.bbox[2] - a.bbox[0]) ? b : a)));
  const aiReadings = [], userCands = [], removed = new Set();
  const candidates = () => { const seen = new Set(), out = [];
    for (const c of [currentText(pickLine()), ...(pickLine().alternatives || []).map((a) => a.text), ...aiReadings, ...userCands]) {
      const t = (c || "").trim(); if (t && !removed.has(t) && !seen.has(t.toLowerCase())) { seen.add(t.toLowerCase()); out.push(t); } }
    return out; };
  const drawChips = () => {
    chips.replaceChildren(...candidates().map((c) => {
      const b = document.createElement("span"); b.className = "cmp-chip"; b.textContent = c;
      const x = document.createElement("button"); x.type = "button"; x.textContent = "×"; x.title = "Ta bort ur jämförelsen";
      x.addEventListener("click", () => { removed.add(c); drawChips(); });
      b.append(x); return b;
    }));
    goBtn.disabled = candidates().length < 2;
  };
  addBtn.addEventListener("click", () => { const v = addIn.value.trim(); if (v) { userCands.push(v); removed.delete(v); addIn.value = ""; drawChips(); } });
  addIn.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addBtn.click(); } });
  goBtn.addEventListener("click", async () => {
    const ln = pickLine(), cs = candidates();
    goBtn.disabled = true; cmpOut.textContent = `Prövar ${cs.length} läsningar, 3 omgångar…`;
    try {
      const r = await api(`/api/jobs/${job.job_id}/compare`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ line_id: ln.id, candidates: cs, runs: 3, same_hand: handCb.checked,
          ...(() => { const all = [...document.querySelectorAll("#lines .line")], i = all.indexOf(div);
            return { context_before: all.slice(Math.max(0, i - 3), i).map(rowTexts), context_after: all.slice(i + 1, i + 4).map(rowTexts) }; })() }) });
      const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText);
      cmpOut.replaceChildren();
      const ranked = Object.entries(j.votes).concat(Object.entries(j.own).map(([t, n]) => [t + " (egen läsning)", n]))
        .sort((a, b) => b[1] - a[1]);
      for (const [t, n] of ranked) {
        const row = document.createElement("div"); row.className = "cmp-res" + (n === ranked[0][1] && n > 0 ? " top" : "");
        row.textContent = `${n}/${j.runs}  ${t}`;
        const plain = t.replace(/ \(egen läsning\)$/, "");
        if (n > 0 && plain !== currentText(ln)) {
          const use = document.createElement("button"); use.type = "button"; use.className = "ai-use"; use.textContent = "Prova i fältet";
          use.addEventListener("click", () => applySuggestion(div.querySelector(`#line-${ln.id} textarea`), ln, plain, div.querySelector(".undo")));
          row.append(" ", use);
        }
        cmpOut.append(row);
      }
      if (j.same_hand && handCb.checked) {
        const sh = document.createElement("div"); sh.className = "cmp-hand";
        const ex = j.same_hand.examples.length ? `jämfört med ${j.same_hand.examples.length} rad(er): ${j.same_hand.examples.join("; ")}`
          : `inga andra rader på sidan med ${j.same_hand.words.join(", ") || "de omtvistade orden"}`;
        sh.textContent = `Mer kontext: ${ex}` + (j.same_hand.row_fields.length ? ` · radens fält: ${j.same_hand.row_fields.join(" | ")}` : "");
        cmpOut.append(sh);
        for (const st of j.same_hand.word_stats || []) {
          const w = document.createElement("div"); w.className = "cmp-hand";
          w.textContent = `"${st.word}" på sidan: ${st.rows} rad${st.rows === 1 ? "" : "er"}` + (st.examples.length ? ` – ${st.examples.join(" · ")}` : "");
          cmpOut.append(w);
        }
      }
      const det = document.createElement("details"); const sum = document.createElement("summary"); sum.textContent = "belägg per omgång";
      det.append(sum);
      for (const e of j.evidence) { const p = document.createElement("p"); p.textContent = `→ ${e.choice}: ${e.evidence}`; det.append(p); }
      cmpOut.append(det);
    } catch (err) { cmpOut.textContent = "Fel: " + err.message; }
    finally { goBtn.disabled = candidates().length < 2; }
  });
  drawChips();
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = q.value.trim(); if (!question) return;
    const ln = div._focusLine && lines.includes(div._focusLine) ? div._focusLine
      : lines.reduce((a, b) => ((b.bbox[2] - b.bbox[0]) > (a.bbox[2] - a.bbox[0]) ? b : a));
    const all = [...document.querySelectorAll("#lines .line")], i = all.indexOf(div);
    const msgQ = document.createElement("p"); msgQ.className = "ai-q"; msgQ.textContent = question;
    const msgA = document.createElement("div"); msgA.className = "ai-a"; msgA.textContent = "Tänker… (första frågan laddar modellen, upp till en minut)";
    log.append(msgQ, msgA); send.disabled = true; q.value = "";
    try {
      const r = await api(`/api/jobs/${job.job_id}/ask`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ line_id: ln.id, question, text: currentText(ln), history,
          context_before: all.slice(Math.max(0, i - 3), i).map(rowTexts), context_after: all.slice(i + 1, i + 4).map(rowTexts),
          reviewed_rows: all.map((d, k) => [d, k]).filter(([d, k]) => k !== i && d._lines.some((l) => l.reviewed != null || l.status !== "none"))
            .map(([d, k]) => `rad ${k + 1}: ${rowTexts(d)}`),
          page_rows: fullCb.checked ? all.map((d, k) => `${k === i ? ">>" : "  "} rad ${k + 1} ${d._lines.some((l) => l.reviewed != null || l.status !== "none") ? "[granskad]" : "[maskin]"}: ${rowTexts(d)}`) : [] }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || r.statusText);
      msgA.textContent = j.answer;
      const meta = document.createElement("span"); meta.className = "ai-meta"; meta.textContent = ` — ${j.model}, ${j.seconds} s`;
      msgA.append(meta);
      history.push({ role: "user", content: question }, { role: "assistant", content: j.answer });
      if (j.reading) { aiReadings.push(j.reading.trim()); drawChips(); }
      // "Läsning: …" i svaret → knapp för att prova den i fältet (kan ångras)
      const reading = (j.reading || "").trim();   // en enda läsning (strukturerat svar från servern)
      if (reading && reading !== currentText(ln)) {
        const ta = div.querySelector(`#line-${ln.id} textarea`);
        const use = document.createElement("button"); use.type = "button"; use.className = "ai-use";
        use.textContent = `Prova "${reading}" i fältet`;
        use.addEventListener("click", () => {
          applySuggestion(ta, ln, reading, null);
          const u = document.createElement("button"); u.type = "button"; u.className = "ai-use"; u.textContent = "↶ ångra";
          u.addEventListener("click", () => { undoSuggestion(ta, ln, null); u.remove(); });
          use.after(u);
        });
        msgA.append(document.createElement("br"), use);
      }
    } catch (err) { msgA.textContent = "Fel: " + err.message; msgA.classList.add("err"); }
    finally { send.disabled = false; q.focus(); }
  });
  q.focus(); q.select();
}

function touch() { dirty = true; edits++; $("#save-state").textContent = "osparat"; }
function updateCounts() {
  if (!job) return;
  const L = allLines(), sure = L.filter((l) => l.status === "sure").length, part = L.filter((l) => l.status === "partial").length;
  const doubt = L.filter(isUncertain).length, unclear = L.filter((l) => l.unclear).length;
  $("#counts").textContent = `Säkra rader: ${sure} av ${L.length}` + (part ? ` · delvis säkra: ${part}` : "") +
    (unclear ? ` · svårtolkade: ${unclear}` : "") + ` · tveksamma kvar: ${doubt}`;
}

function markEdited(div, lines, machine) {
  const edited = lines.some((l) => l.reviewed != null);
  div.classList.toggle("edited", edited);
  machine.textContent = lines.map((l) => l.diplomatic).join("  │  ");
}

function activate(id, scrollList) {
  document.querySelectorAll(".line.active, #overlay polygon.active").forEach((e) => e.classList.remove("active"));
  document.querySelectorAll(".cell.active").forEach((e) => e.classList.remove("active"));
  const cell = document.getElementById("line-" + id);
  const div = cell?.closest(".line");
  const poly = document.querySelector(`#overlay polygon[data-id="${id}"]`);
  div?.classList.add("active"); cell?.classList.add("active"); poly?.classList.add("active");
  showHandles(id);
  if (scrollList) { div?.scrollIntoView({ block: "center", behavior: "smooth" }); cell?.querySelector("textarea").focus({ preventScroll: true }); }
  else if (poly) {
    const wrap = $("#canvas-wrap"), ln = allLines().find((l) => l.id === id);
    const outY = ln.bbox[1] * zoom < wrap.scrollTop || ln.bbox[3] * zoom > wrap.scrollTop + wrap.clientHeight;
    const outX = ln.bbox[0] * zoom < wrap.scrollLeft || ln.bbox[2] * zoom > wrap.scrollLeft + wrap.clientWidth;
    if (outY || outX) wrap.scrollTo({
      top: outY ? ln.bbox[1] * zoom - wrap.clientHeight / 3 : wrap.scrollTop,
      left: outX ? ((ln.bbox[0] + ln.bbox[2]) / 2) * zoom - wrap.clientWidth / 2 : wrap.scrollLeft, behavior: "smooth" });
  }
}

// --- Dra i radens ändar: handtag på den aktiva raden. Släpp → raden läses om med ny kontur ---
function shiftEnds(polygon, side, d) {
  // left/right: punkter inom en halv radhöjd från änden flyttas i sidled.
  // top/bottom: punkter i övre/nedre halvan av raden flyttas i höjdled (hela kanten följer med).
  const xs = polygon.map((p) => p[0]), ys = polygon.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const edge = 0.5 * (y1 - y0), mid = (y0 + y1) / 2;
  const cx = (v) => Math.min(job.width - 1, Math.max(0, v)), cy = (v) => Math.min(job.height - 1, Math.max(0, v));
  return polygon.map(([x, y]) => {
    if (side === "left") return [x <= x0 + edge ? cx(x + d) : x, y];
    if (side === "right") return [x >= x1 - edge ? cx(x + d) : x, y];
    if (side === "top") return [x, y < mid ? cy(Math.min(y + d, mid - 2)) : y];
    return [x, y > mid ? cy(Math.max(y + d, mid + 2)) : y];
  });
}
function showHandles(id) {
  const svg = $("#overlay");
  svg.querySelectorAll(".handle").forEach((h) => h.remove());
  const ln = allLines().find((l) => l.id === id), poly = svg.querySelector(`polygon[data-id="${id}"]`);
  if (!ln || !poly) return;
  const [x0, y0, x1, y1] = ln.bbox, h = y1 - y0, w = Math.max(8, 0.3 * h);
  const geo = {   // x, y, bredd, höjd för varje handtag
    left: [x0 - w / 2, y0 + 0.15 * h, w, 0.7 * h], right: [x1 - w / 2, y0 + 0.15 * h, w, 0.7 * h],
    top: [(x0 + x1) / 2 - 1.5 * h, y0 - w / 2, 3 * h, w], bottom: [(x0 + x1) / 2 - 1.5 * h, y1 - w / 2, 3 * h, w] };
  for (const side of ["left", "right", "top", "bottom"]) {
    const vert = side === "top" || side === "bottom";
    const r = document.createElementNS(SVG, "rect");
    r.classList.add("handle", vert ? "v" : "h");
    const [gx, gy, gw, gh] = geo[side];
    r.setAttribute("x", gx); r.setAttribute("y", gy); r.setAttribute("width", gw); r.setAttribute("height", gh); r.setAttribute("rx", w / 3);
    const tip = document.createElementNS(SVG, "title");
    tip.textContent = vert ? "Dra för att göra raden högre eller lägre. Släpp → raden läses om."
      : "Dra för att förlänga eller korta raden. Släpp → raden läses om.";
    r.append(tip);
    r.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.stopPropagation(); e.preventDefault(); r.setPointerCapture(e.pointerId);
      const start = vert ? e.clientY : e.clientX, r0 = +r.getAttribute(vert ? "y" : "x");
      let dx = 0;
      const move = (m) => {
        dx = ((vert ? m.clientY : m.clientX) - start) / zoom;
        r.setAttribute(vert ? "y" : "x", r0 + dx);
        poly.setAttribute("points", shiftEnds(ln.polygon, side, dx).map((p) => p.join(",")).join(" "));
      };
      const up = async () => {
        r.removeEventListener("pointermove", move); r.removeEventListener("pointerup", up);
        if (Math.abs(dx) < 3) { poly.setAttribute("points", ln.polygon.map((p) => p.join(",")).join(" ")); showHandles(id); return; }
        await commitPolygon(ln, shiftEnds(ln.polygon, side, dx));
      };
      r.addEventListener("pointermove", move); r.addEventListener("pointerup", up);
    });
    svg.append(r);
  }
}
async function commitPolygon(ln, polygon) {
  const id = ln.id;
  const restore = () => {   // visa den gamla konturen igen; texten i fälten rörs inte
    document.querySelector(`#overlay polygon[data-id="${id}"]`)?.setAttribute("points", ln.polygon.map((p) => p.join(",")).join(" "));
    showHandles(id);
  };
  // Spara granskningen först. Går det inte: avbryt, annars skulle omladdningen kasta ändringarna.
  if (dirty && !(await saveReview())) { restore(); setStatus("Raden ändrades inte: granskningen kunde inte sparas. Dina ändringar finns kvar här.", true); return; }
  setStatus("Läser om raden med den nya konturen…");
  const jobId = job.job_id;
  let j;
  try {
    j = await inTurn(async () => {
      const opened = job;
      const r = await api(`/api/jobs/${jobId}/lines/${id}/polygon`, { method: "PUT",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ polygon }) });
      const a = await r.json(); if (!r.ok) throw new Error(a.detail || r.statusText);
      // Har en annan flik sparat under tiden behålls den gamla versionen, så att nästa sparande varnar.
      if (opened?.version === a.version_before) opened.version = a.version;
      return a;
    });
  } catch (err) { if (job?.job_id === jobId) restore(); setStatus("Kunde inte ändra raden: " + err.message, true); return; }
  if (job?.job_id !== jobId) return;   // en annan granskning har öppnats under tiden
  // Hämta sidan på nytt. Det som ändras under omläsningen, sparandet eller hämtningen sparas först.
  ln.diplomatic = j.diplomatic;
  for (let done = false; !done;) {
    while (dirty) {
      if (ln.reviewed == null) { ln.status = "none"; ln.sure = []; }
      if (!(await saveReview())) { setStatus("Raden lästes om, men nya ändringar kunde inte sparas. Spara (Ctrl+S) och ladda sedan om sidan.", true); return; }
      if (job?.job_id !== jobId) return;
    }
    const at = edits;
    await loadJob(jobId, () => {
      if (job?.job_id !== jobId) { done = true; return false; }
      if (edits !== at) return false;   // ett varv till: spara och hämta igen
      keepView = { left: $("#canvas-wrap").scrollLeft, top: $("#canvas-wrap").scrollTop, zoom };
      return done = true;
    });
  }
  if (job?.job_id !== jobId) return;
  activate(id, true);
  setStatus(`Raden lästes om: maskinen läser nu "${j.diplomatic}" (${Math.round(j.confidence * 100)} %). `
    + (j.approval_reset ? "Raden var godkänd med den gamla läsningen – kontrollera och godkänn den igen." : "Text du själv skrivit är oförändrad."));
}

let refreshTimer = null;
function scheduleRefresh() { clearTimeout(refreshTimer); refreshTimer = setTimeout(refreshTexts, 400); }
async function refreshTexts() {
  const r = await api("/api/render", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ regions: job.regions, rows: job.rows }) });
  if (!r.ok) return;
  const t = await r.json();
  $("#modernized-text").textContent = t.modernized;
  renderPageView();
}

// ---- Hela sidan: avsnitt i läsordning; register som tabell, löptext som stycken ----
function pageBlocks() {
  const byId = Object.fromEntries(allLines().map((l) => [l.id, l]));
  const multiPage = new Set(job.rows.map((r) => r.page)).size > 1;
  const blocks = []; let cur = null;
  for (const row of job.rows) {
    const kind = row.layout === "table" ? "table" : "text";
    const key = kind === "table" ? `${row.page}|table` : `${row.page}|${row.region}`;
    if (!cur || cur.key !== key) {
      const reg = job.regions.find((r) => r.id === row.region);
      const what = kind === "table" ? "register" : reg?.kind === "marginal" ? "marginal" : reg?.kind === "extra" ? "övrig text" : "löptext";
      cur = { key, kind, page: row.page, title: [multiPage ? `Sida ${row.page + 1}` : null, what].filter(Boolean).join(" · "), rows: [] };
      blocks.push(cur);
    }
    cur.rows.push(row.lines.map((id) => byId[id]));
  }
  return blocks;
}
// Kolumner ur fältens x-läge. Breda fält (text) bildar en textkolumn; smala fält (datum, belopp)
// grupperas efter mittpunkt med en tolerans på ungefär en radhöjd. Smala fält mitt i textytan
// (t.ex. rubriker) hör till textkolumnen.
function tableColumns(rows) {
  const all = rows.flat();
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : 0; };
  const W = Math.max(...all.map((l) => l.bbox[2])) - Math.min(...all.map((l) => l.bbox[0]));
  const h = med(all.map((l) => l.bbox[3] - l.bbox[1]));
  const wide = all.filter((l) => l.bbox[2] - l.bbox[0] > 0.2 * W);
  const text = wide.length ? { x0: med(wide.map((l) => l.bbox[0])), x1: med(wide.map((l) => l.bbox[2])), text: true } : null;
  const colOf = new Map(), cols = text ? [text] : [];
  const narrow = [];
  for (const l of all) {
    const c = (l.bbox[0] + l.bbox[2]) / 2;
    if (text && (l.bbox[2] - l.bbox[0] > 0.2 * W || (c > text.x0 + h && c < text.x1 - h))) colOf.set(l.id, text);
    else narrow.push({ l, c });
  }
  narrow.sort((a, b) => a.c - b.c);
  let cur = null;
  for (const f of narrow) {
    if (!cur || f.c - cur.c > 0.8 * h) { cur = { x0: f.c, x1: f.c, c: f.c, n: 0 }; cols.push(cur); }
    cur.n++; cur.c += (f.c - cur.c) / cur.n; cur.x0 = Math.min(cur.x0, f.l.bbox[0]); cur.x1 = Math.max(cur.x1, f.l.bbox[2]);
    colOf.set(f.l.id, cur);
  }
  const pos = (c) => (c.text ? c.x0 : c.c);
  cols.sort((a, b) => pos(a) - pos(b));
  return { cols, colOf };
}
function joinRunning(lines) {
  let out = "";
  for (const t of lines) {
    if (!out) out = t;
    else if (/[¬-]$/.test(out)) out = out.replace(/[¬-]$/, "") + t;
    else out += " " + t;
  }
  return out;
}
function renderPageView() {
  if (!job) return;
  const view = document.querySelector('input[name="pv"]:checked')?.value || "read";
  const mark = $("#pv-mark").checked;
  const root = $("#page-view"); root.replaceChildren();
  const span = (ln) => { const s = document.createElement("span"); s.textContent = currentText(ln);
    if (mark && ln.reviewed == null && ln.status === "none") s.className = "unrev"; return s; };
  for (const b of pageBlocks()) {
    const h = document.createElement("h4"); h.textContent = b.title; root.append(h);
    if (b.kind === "table") {
      const { cols, colOf } = tableColumns(b.rows);
      const tbl = document.createElement("table"); tbl.className = "pv-table";
      for (const r of b.rows) {
        const tr = document.createElement("tr");
        const cells = cols.map(() => document.createElement("td"));
        for (const ln of [...r].sort((a, c) => a.bbox[0] - c.bbox[0])) {
          const td = cells[cols.indexOf(colOf.get(ln.id))];
          if (td.childNodes.length) td.append(" ");
          td.append(span(ln));
        }
        tr.append(...cells); tbl.append(tr);
      }
      root.append(tbl);
    } else if (view === "lines") {
      const div = document.createElement("div"); div.className = "pv-lines";
      for (const r of b.rows) { const p = document.createElement("div"); r.forEach((ln, i) => { if (i) p.append("  "); p.append(span(ln)); }); div.append(p); }
      root.append(div);
    } else {
      const p = document.createElement("p"); p.className = "pv-para";
      p.textContent = joinRunning(b.rows.map((r) => r.map(currentText).join(" ")));
      root.append(p);
    }
  }
}
document.querySelectorAll('input[name="pv"]').forEach((r) => r.addEventListener("change", renderPageView));
$("#pv-mark").addEventListener("change", renderPageView);

// ---- AI-version på modern svenska (eget lager, sparas i ai_modern.json) ----
function modernSource() {
  return pageBlocks().map((b) => ({ title: b.title, kind: b.kind,
    lines: b.rows.map((r) => [...r].sort((a, c) => a.bbox[0] - c.bbox[0]).map(currentText).join(" | ")) }));
}
function showAiModern(d) {
  const root = $("#ai-modern"); root.replaceChildren();
  if (!d || !d.blocks) { $("#ai-modern-state").textContent = "Ingen AI-version ännu."; return; }
  const stale = JSON.stringify(d.source) !== JSON.stringify(modernSource());
  $("#ai-modern-state").textContent = `Skapad ${d.created} med ${d.model}` + (stale ? " · texten har ändrats sedan dess – skapa igen för att få med dina rättelser" : "");
  for (const b of d.blocks) {
    const h = document.createElement("h4"); h.textContent = b.title; root.append(h);
    if (b.missing_numbers.length || b.added_numbers.length) {
      const w = document.createElement("p"); w.className = "warn";
      w.textContent = "⚠ Siffrorna stämmer inte med källtexten: " +
        (b.missing_numbers.length ? `saknas ${b.missing_numbers.join(", ")}` : "") +
        (b.missing_numbers.length && b.added_numbers.length ? "; " : "") +
        (b.added_numbers.length ? `tillagda ${b.added_numbers.join(", ")}` : "") + ". Kontrollera mot originalet.";
      root.append(w);
    }
    const pre = document.createElement("pre"); pre.className = "ai-mod-text"; pre.textContent = b.text; root.append(pre);
  }
}
async function loadAiModern() {
  const r = await api(`/api/jobs/${job.job_id}/ai_modern`);
  showAiModern(r.ok ? await r.json() : null);
}
$("#ai-modern-go").addEventListener("click", async () => {
  const btn = $("#ai-modern-go"); btn.disabled = true;
  const t0 = performance.now();
  $("#ai-modern-state").textContent = "Skriver om… (ett avsnitt i taget, ofta 1–3 minuter för ett uppslag)";
  try {
    const r = await api(`/api/jobs/${job.job_id}/ai_modern`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ blocks: modernSource() }) });
    const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText);
    showAiModern(j);
    $("#ai-modern-state").textContent += ` · ${((performance.now() - t0) / 1000).toFixed(0)} s`;
  } catch (e) { $("#ai-modern-state").textContent = "Fel: " + e.message; }
  finally { btn.disabled = false; }
});

$("#save").addEventListener("click", saveReview);
$("#all-sure").addEventListener("click", () => {
  if (!confirm("Markera ALLA rader på sidan som säkra? Gör det bara om du har läst hela sidan.")) return;
  document.querySelectorAll("#lines .line").forEach((div) => setRowSure(div, div._lines, true));
});
$("#next-doubt").addEventListener("click", () => {
  const act = document.querySelector("#lines .line.active");
  const first = [...document.querySelectorAll("#lines .line.uncertain")].find((d) => !act || (act.compareDocumentPosition(d) & Node.DOCUMENT_POSITION_FOLLOWING));
  if (first) { first.querySelector("textarea").focus(); first.scrollIntoView({ block: "center", behavior: "smooth" }); }
  else setStatus("Inga fler tveksamma rader.");
});
document.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); if (job) saveReview(); } });
// Sparningar och omläsningar går en i taget; annars skulle fliken krocka med sina egna ändringar.
let turn = Promise.resolve();
function inTurn(fn) { const p = turn.then(fn); turn = p.catch(() => {}); return p; }
function saveReview() { return inTurn(saveNow); }
async function saveNow() {
  const opened = job;
  if (!opened) return false;
  const lines = {};
  for (const ln of allLines()) if (ln.reviewed != null) lines[ln.id] = ln.reviewed;
  const status = {};
  for (const ln of allLines()) if (ln.status !== "none" || ln.special_script || ln.unclear)
    status[ln.id] = { status: ln.status, sure: ln.sure || [], special_script: !!ln.special_script, unclear: !!ln.unclear,
      ...(ln.status !== "none" ? { text: currentText(ln) } : {}) };   // texten som godkänns
  const at = edits;   // ändringar som görs medan sparandet pågår är fortfarande osparade
  try {
    const r = await api(`/api/jobs/${opened.job_id}/review`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lines, status, version: opened.version }) });
    if (r.status === 409 && job === opened) {
      $("#conflict span").textContent = "Inte sparat: granskningen har ändrats sedan du öppnade den, till exempel i en annan flik. Din text finns kvar här.";
      $("#conflict").hidden = false;
    }
    if (!r.ok) throw new Error(r.statusText);
    const j = await r.json();
    opened.version = j.version;
    if (job !== opened) return true;   // en annan granskning har öppnats under tiden
    $("#conflict").hidden = true;
    dirty = edits !== at;
    $("#save-state").textContent = dirty ? "osparat" : `sparat ${new Date().toLocaleTimeString("sv-SE")} (${j.saved} rättade, ${j.sure_lines} säkra, ${j.partial_lines} delvis säkra rader)`;
    return true;
  } catch { if (job === opened) $("#save-state").textContent = "kunde inte spara"; return false; }
}
$("#conflict-load").addEventListener("click", () => {
  if (job && confirm("Dina osparade ändringar i den här fliken försvinner. Fortsätta?")) loadJob(job.job_id);
});
$("#conflict-keep").addEventListener("click", async () => {
  const opened = job;
  if (!opened || !confirm("Ändringar som sparats från den andra fliken skrivs över. Fortsätta?")) return;
  try {
    const r = await api(`/api/jobs/${opened.job_id}`);
    if (!r.ok) throw new Error(r.statusText);
    opened.version = (await r.json()).version;
    if (job === opened) await saveReview();
  } catch (err) { setStatus("Kunde inte spara: " + err.message, true); }
});
window.addEventListener("beforeunload", (e) => { if (dirty) e.preventDefault(); });

// Flikar
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((t) => { t.hidden = t.id !== "tab-" + b.dataset.tab; });
}));

// Zoom
function applyZoom() { const s = $("#stage"), img = $("#page"); s.style.width = img.naturalWidth * zoom + "px"; s.style.height = img.naturalHeight * zoom + "px"; img.style.width = s.style.width; }
function fitZoom() { const w = $("#canvas-wrap").clientWidth - 4; zoom = Math.min(1, w / $("#page").naturalWidth); applyZoom(); }
// Zooma kring en punkt (pekaren, eller mitten för knapparna) så att den punkten ligger still
function zoomAt(factor, cx, cy) {
  const wrap = $("#canvas-wrap"), img = $("#page");
  if (!img.naturalWidth) return;
  const fit = (wrap.clientWidth - 4) / img.naturalWidth;
  const nz = Math.min(4, Math.max(Math.min(fit, 1) * 0.5, zoom * factor));
  const px = (wrap.scrollLeft + cx) / zoom, py = (wrap.scrollTop + cy) / zoom;
  zoom = nz; applyZoom();
  wrap.scrollLeft = px * zoom - cx; wrap.scrollTop = py * zoom - cy;
}
const mid = () => { const w = $("#canvas-wrap"); return [w.clientWidth / 2, w.clientHeight / 2]; };
$("#zoom-in").onclick = () => zoomAt(1.25, ...mid());
$("#zoom-out").onclick = () => zoomAt(1 / 1.25, ...mid());
$("#canvas-wrap").addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = e.currentTarget.getBoundingClientRect();
  const steps = e.deltaMode === 1 ? e.deltaY / 3 : e.deltaY / 100;   // rader eller pixlar
  zoomAt(Math.pow(1.15, -steps), e.clientX - r.left, e.clientY - r.top);
}, { passive: false });
// Dra för att flytta bilden. Ett klick utan rörelse markerar fortfarande en rad.
let drag = null;
$("#canvas-wrap").addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const w = e.currentTarget;
  drag = { x: e.clientX, y: e.clientY, l: w.scrollLeft, t: w.scrollTop, moved: false, id: e.pointerId };
});
$("#canvas-wrap").addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) < 5) return;
  if (!drag.moved) { drag.moved = true; e.currentTarget.setPointerCapture(drag.id); e.currentTarget.classList.add("dragging"); }
  e.currentTarget.scrollLeft = drag.l - dx; e.currentTarget.scrollTop = drag.t - dy;
});
const endDrag = (e) => {
  if (drag?.moved) {
    e.currentTarget.classList.remove("dragging");
    // svälj klicket som följer på en dragning, så att ingen rad markeras av misstag
    const swallow = (c) => { c.stopPropagation(); c.preventDefault(); };
    window.addEventListener("click", swallow, { capture: true, once: true });
    setTimeout(() => window.removeEventListener("click", swallow, { capture: true }), 0);
  }
  drag = null;
};
$("#canvas-wrap").addEventListener("pointerup", endDrag);
$("#canvas-wrap").addEventListener("pointercancel", endDrag);
$("#zoom-fit").onclick = fitZoom;
$("#show-poly").onchange = (e) => $("#overlay").classList.toggle("hidden", !e.target.checked);

api("/api/me").then((r) => r.json()).then(showMe);
api("/api/health").then((r) => r.json()).then((h) => {
  $("#mode").replaceChildren(...h.modes.map((m) => new Option(m.label, m.id)));   // bara lägen vars modeller är hämtade
  const ul = $("#rules"); for (const t of h.modernization_rules) { const li = document.createElement("li"); li.textContent = t; ul.append(li); }
});
if (location.hash.length > 1) loadJob(location.hash.slice(1)); else showJobs();
