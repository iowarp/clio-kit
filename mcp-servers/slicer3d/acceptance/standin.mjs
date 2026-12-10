// A stand-in MCP Apps host for the 3D Slicer view, driven step by step.
//
// It does what a host does for this view, and nothing more:
//   - serves a host page that mounts the view in a double-iframe sandbox from a
//     second origin (inner frame: sandbox="allow-scripts allow-forms");
//   - answers ui/initialize with host context carrying the view's service URL;
//   - proxies /service/* (HTTP and WebSocket) to the engine's port, adding the
//     token on the way through so the browser never sees it;
//   - hands the view's tools/call requests to the runner, which makes them on
//     the real front over MCP, and returns the results;
//   - records every ui/update-model-context and display-mode request.
//
// The runner drives it over a small control port: POST /control {"do": ...}.
//
//   node standin.mjs --out DIR [--width 1440 --height 900]
//
// It prints {"control": PORT} once it listens.

import { createRequire } from "node:module";
import { mkdirSync, writeFileSync } from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const out = opt("out", "standin-out");
const width = Number(opt("width", 1440));
const height = Number(opt("height", 900));
mkdirSync(out, { recursive: true });

const roots = [process.env.PLAYWRIGHT_ROOT, process.cwd(), "/opt/node-tools"].filter(Boolean);
let chromium = null;
for (const root of roots) {
  try {
    ({ chromium } = createRequire(path.join(root, "package.json"))("playwright"));
    break;
  } catch { /* try the next place */ }
}
if (!chromium) {
  try { ({ chromium } = createRequire(import.meta.url)("playwright")); } catch { /* reported below */ }
}
if (!chromium) {
  console.error("playwright is not installed: set PLAYWRIGHT_ROOT to a folder that has it");
  process.exit(3);
}

const SANDBOX = `<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%}body{display:flex}iframe{border:0;flex:1}</style></head><body><script>
const inner = document.createElement('iframe');
inner.setAttribute('sandbox', 'allow-scripts allow-forms');
document.body.appendChild(inner);
window.addEventListener('message', (e) => {
  if (e.source === window.parent) {
    if (e.data && e.data.method === 'stand-in/resource') { inner.srcdoc = e.data.params.html; return; }
    inner.contentWindow.postMessage(e.data, '*');
  } else if (e.source === inner.contentWindow) {
    window.parent.postMessage(e.data, '*');
  }
});
window.parent.postMessage({ method: 'stand-in/sandbox-ready' }, '*');
</script></body></html>`;

// JSON that is safe inside an inline <script>.
const safe = (value) => JSON.stringify(value).replace(/</g, "\\u003c");

// What the view is mounted with: set by the "mount" step.
let mounted = { view_html: "", port: 0, token: "", arguments: {}, result: {} };

function hostPage(sandboxOrigin, serviceUrl) {
  return `<!doctype html><html><head><meta charset="utf-8"><title>Stand-in host</title><style>
html,body{margin:0;height:100%;font:13px system-ui}#card{height:620px;border:1px solid #ccc;margin:8px}
body.full #card{position:fixed;inset:0;height:auto;margin:0}iframe{width:100%;height:100%;border:0}</style></head>
<body><div id="card"><iframe id="app" src="${sandboxOrigin}/sandbox.html"></iframe></div><script>
window.__log = []; window.__context = []; window.__modes = [];
const frame = document.getElementById('app');
const html = ${safe(mounted.view_html)};
function post(m) { frame.contentWindow.postMessage(m, '*'); }
const context = { displayMode: 'inline', availableDisplayModes: ['inline', 'fullscreen'],
  'ai.iowarp.clio/service': { url: ${JSON.stringify(serviceUrl)} } };
window.addEventListener('message', (e) => {
  if (e.source !== frame.contentWindow) return;
  const m = e.data; window.__log.push(m);
  if (m.method === 'stand-in/sandbox-ready') { post({ method: 'stand-in/resource', params: { html } }); return; }
  if (m.method === 'ui/initialize') post({ jsonrpc: '2.0', id: m.id, result: {
    protocolVersion: '2026-01-26', hostInfo: { name: 'stand-in', version: '1' }, hostCapabilities: {}, hostContext: context } });
  else if (m.method === 'ui/notifications/initialized') {
    post({ jsonrpc: '2.0', method: 'ui/notifications/tool-input', params: { arguments: ${safe(mounted.arguments)} } });
    post({ jsonrpc: '2.0', method: 'ui/notifications/tool-result', params: ${safe(mounted.result)} });
  } else if (m.method === 'ui/request-display-mode') {
    window.__modes.push(m.params.mode);
    const mode = m.params.mode === 'fullscreen' ? 'fullscreen' : 'inline';
    document.body.classList.toggle('full', mode === 'fullscreen');
    context.displayMode = mode;
    post({ jsonrpc: '2.0', id: m.id, result: { mode } });
    post({ jsonrpc: '2.0', method: 'ui/notifications/host-context-changed', params: { displayMode: mode } });
  } else if (m.method === 'ui/update-model-context') {
    window.__context.push({ at: Date.now(), params: m.params });
    post({ jsonrpc: '2.0', id: m.id, result: {} });
  } else if (m.method === 'tools/call') {
    // The runner makes the call on the real front and the answer comes back here.
    fetch('/tool', { method: 'POST', body: JSON.stringify(m.params) })
      .then((r) => r.json())
      .then((result) => post({ jsonrpc: '2.0', id: m.id, result }))
      .catch((error) => post({ jsonrpc: '2.0', id: m.id, error: { code: -32000, message: String(error) } }));
  } else if (m.id !== undefined && m.method) {
    post({ jsonrpc: '2.0', id: m.id, result: {} });
  }
});
</script></body></html>`;
}

// Tool calls the view made, waiting for the runner to answer them.
const toolCalls = [];
let toolWaiter = null;
let nextCall = 1;
const answers = new Map();

function body(req) {
  return new Promise((resolve) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf-8")));
  });
}

const requests = [];
function proxyHttp(req, res, token = mounted.token) {
  const target = req.url.replace(/^\/service/, "") || "/";
  requests.push({ url: req.url, method: req.method });
  const headers = { ...req.headers, host: `127.0.0.1:${mounted.port}` };
  if (token) headers.authorization = `Bearer ${token}`;
  const upstream = http.request(
    { host: "127.0.0.1", port: mounted.port, path: target, method: req.method, headers },
    (up) => {
      // As a host's service route does: the page is framed from a sandboxed
      // origin, so the route answers for it and drops the service's own headers.
      const kept = Object.fromEntries(Object.entries(up.headers)
        .filter(([name]) => !name.startsWith("access-control-")));
      res.writeHead(up.statusCode, { ...kept, "access-control-allow-origin": "null", vary: "Origin" });
      up.pipe(res);
    },
  );
  upstream.on("error", () => { res.writeHead(502); res.end("upstream gone"); });
  req.pipe(upstream);
}

const host = http.createServer(async (req, res) => {
  if (req.url.startsWith("/service")) {
    if (req.method === "OPTIONS") {
      res.writeHead(204, { "access-control-allow-origin": "null", vary: "Origin",
        "access-control-allow-methods": req.headers["access-control-request-method"] || "GET",
        "access-control-allow-headers": req.headers["access-control-request-headers"] || "" });
      return res.end();
    }
    return proxyHttp(req, res);
  }
  if (req.url === "/tool" && req.method === "POST") {
    const id = nextCall++;
    toolCalls.push({ id, params: JSON.parse(await body(req)) });
    if (toolWaiter) { toolWaiter(); toolWaiter = null; }
    answers.set(id, (result) => {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(result));
    });
    return;
  }
  res.writeHead(200, { "content-type": "text/html" });
  res.end(hostPage(`http://localhost:${sandboxPort}`, `http://127.0.0.1:${hostPort}/service/`));
});
host.on("upgrade", (req, socket, head) => {
  const target = req.url.replace(/^\/service/, "") || "/";
  requests.push({ url: req.url, method: "UPGRADE" });
  const upstream = net.connect(mounted.port, "127.0.0.1", () => {
    const headers = { ...req.headers, host: `127.0.0.1:${mounted.port}`, authorization: `Bearer ${mounted.token}` };
    let text = `GET ${target} HTTP/1.1\r\n`;
    for (const [k, v] of Object.entries(headers)) text += `${k}: ${v}\r\n`;
    upstream.write(text + "\r\n");
    if (head && head.length) upstream.write(head);
    upstream.pipe(socket); socket.pipe(upstream);
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
});
const sandbox = http.createServer((_req, res) => {
  res.writeHead(200, { "content-type": "text/html" });
  res.end(SANDBOX);
});
await new Promise((r) => host.listen(0, "127.0.0.1", r));
await new Promise((r) => sandbox.listen(0, "127.0.0.1", r));
const hostPort = host.address().port;
const sandboxPort = sandbox.address().port;

const flags = (process.env.STANDIN_GL_FLAGS || "--use-angle=swiftshader,--enable-unsafe-swiftshader")
  .split(",").filter(Boolean);
const browser = await chromium.launch({ args: flags });
const browserContext = await browser.newContext({ viewport: { width, height } });
let page = null;
const report = { consoleErrors: [], failedRequests: [], shots: [] };
let frames = [];

async function newPage() {
  page = await browserContext.newPage();
  page.setDefaultTimeout(120000);
  page.on("console", (m) => { if (m.type() === "error") report.consoleErrors.push(m.text()); });
  page.on("requestfailed", (r) => report.failedRequests.push(`${r.url()} ${r.failure()?.errorText}`));
  page.on("websocket", (ws) => {
    ws.on("framereceived", (f) => {
      frames.push({ at: Date.now(), size: f.payload.length, binary: typeof f.payload !== "string" });
    });
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const viewFrame = () => page && page.frames().find((f) => f.url().includes("/service/"));
async function shot(label) {
  const file = path.join(out, `${label}.png`);
  await page.screenshot({ path: file, timeout: 120000 });
  report.shots.push(file);
  return file;
}
// The slice and 3D views, in the order the page lays them out.
async function viewBoxes(app) {
  const boxes = [];
  for (const handle of await app.locator("img, canvas").elementHandles()) {
    const box = await handle.boundingBox();
    if (box && box.width > 120 && box.height > 120) boxes.push(box);
  }
  return boxes;
}
async function waitForViews(count, limit = 90000) {
  const start = Date.now();
  while (Date.now() - start < limit) {
    const app = viewFrame();
    if (app) {
      const boxes = await viewBoxes(app).catch(() => []);
      if (boxes.length >= count) return boxes;
    }
    await sleep(250);
  }
  return [];
}

const steps = {
  async mount(step) {
    mounted = { arguments: {}, result: {}, ...step.config };
    if (page) await page.close();
    frames = [];
    await newPage();
    await page.goto(`http://127.0.0.1:${hostPort}/`);
    const boxes = step.expect_views === 0 ? [] : await waitForViews(step.expect_views ?? 4);
    await sleep(step.settle_ms ?? 2500);
    return { framed: !!viewFrame(), views: boxes.length, boxes };
  },
  async close() {
    if (page) await page.close();
    page = null;
    return {};
  },
  async shot(step) { return { file: await shot(step.label) }; },
  async wait(step) { await sleep(step.ms || 1000); return {}; },
  async frames(step) {
    const since = step.since || 0;
    const seen = frames.filter((f) => f.at >= since);
    return { now: Date.now(), count: seen.length, binary: seen.filter((f) => f.binary).length,
      bytes: seen.reduce((n, f) => n + f.size, 0) };
  },
  // Turn the wheel over one view: a slice view moves through its slices.
  async scroll(step) {
    const boxes = await viewBoxes(viewFrame());
    const box = boxes[step.view ?? 0];
    const start = Date.now();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    for (let i = 0; i < (step.ticks || 12); i++) { await page.mouse.wheel(0, step.delta || 100); await sleep(80); }
    await sleep(1500);
    return { start, end: Date.now() };
  },
  // Drag across one view with the mouse held down: a stroke with the active tool.
  async drag(step) {
    const boxes = await viewBoxes(viewFrame());
    const box = boxes[step.view ?? 0];
    const [fx0, fy0, fx1, fy1] = step.path || [0.4, 0.4, 0.6, 0.6];
    await page.mouse.move(box.x + box.width * fx0, box.y + box.height * fy0);
    await page.mouse.down();
    for (let i = 1; i <= 20; i++) {
      await page.mouse.move(box.x + box.width * (fx0 + ((fx1 - fx0) * i) / 20),
        box.y + box.height * (fy0 + ((fy1 - fy0) * i) / 20));
      await sleep(30);
    }
    await page.mouse.up();
    await sleep(step.after_ms || 1500);
    return { box };
  },
  // Click a control of the page by its accessible name, title or text.
  async click(step) {
    const app = viewFrame();
    const target = step.selector ? app.locator(step.selector).first()
      : app.getByRole(step.role || "button", { name: new RegExp(step.name, "i") }).first();
    await target.click({ timeout: step.timeout || 15000 });
    await sleep(step.after_ms || 800);
    return {};
  },
  async evaluate(step) {
    const where = step.in === "host" ? page : viewFrame();
    return { value: await where.evaluate(step.code) };
  },
  // What the page shows as text, with what its text fields hold (segment names).
  async text() {
    return { text: await viewFrame().evaluate(() => [document.body.innerText,
      ...[...document.querySelectorAll("input, textarea")].map((e) => e.value)].join("\n")) };
  },
  async context() {
    return { context: await page.evaluate(() => window.__context), modes: await page.evaluate(() => window.__modes),
      log: await page.evaluate(() => window.__log.filter((m) => m && m.method).map((m) => m.method)) };
  },
  // A request to the service with no token: what a stranger on this machine gets.
  async probe(step) {
    return new Promise((resolve) => {
      const req = http.request({ host: "127.0.0.1", port: mounted.port, path: step.path || "/index.html",
        headers: step.token ? { authorization: `Bearer ${step.token}` } : {} },
        (res) => { res.resume(); resolve({ status: res.statusCode }); });
      req.on("error", (e) => resolve({ error: String(e) }));
      req.end();
    });
  },
  async report() {
    const whole = { ...report, requests, tokenInBrowser: false };
    if (page) {
      const seen = JSON.stringify([await page.evaluate(() => window.__log), report.consoleErrors, requests]);
      whole.tokenInBrowser = !!mounted.token && seen.includes(mounted.token);
    }
    writeFileSync(path.join(out, "report.json"), JSON.stringify(whole, null, 2));
    return whole;
  },
};

const control = http.createServer(async (req, res) => {
  const send = (code, value) => { res.writeHead(code, { "content-type": "application/json" }); res.end(JSON.stringify(value)); };
  try {
    if (req.url === "/tool-calls") {
      // The runner waits here for the view's next tool call.
      if (!toolCalls.length) await Promise.race([new Promise((r) => { toolWaiter = r; }), sleep(10000)]);
      return send(200, toolCalls.splice(0));
    }
    if (req.url === "/tool-result") {
      const { id, result } = JSON.parse(await body(req));
      const answer = answers.get(id);
      answers.delete(id);
      if (answer) answer(result);
      return send(200, {});
    }
    const step = JSON.parse(await body(req));
    if (step.do === "quit") {
      send(200, {});
      await browser.close();
      host.close(); sandbox.close(); control.close();
      process.exit(0);
    }
    if (!steps[step.do]) return send(400, { error: `unknown step ${step.do}` });
    return send(200, await steps[step.do](step));
  } catch (error) {
    return send(500, { error: String(error && error.stack || error) });
  }
});
await new Promise((r) => control.listen(0, "127.0.0.1", r));
console.log(JSON.stringify({ control: control.address().port }));
