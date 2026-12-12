// Run after npm run build. The production bundle talks only to intercepted API routes.
import { after, before, test } from "node:test";
import assert from "node:assert/strict";
import { chromium } from "playwright";
import { createServer as httpServer } from "node:http";
import { once } from "node:events";
import { createServer, loadConfigFromFile, preview } from "vite";
import { attention, overview, probe, question, run, sweep, system, token } from "./fixtures.mjs";

let browser, server, url;
before(async () => {
  server = await preview({
    configFile: false, build: { outDir: "../latentlab/web" },
    preview: { host: "127.0.0.1", port: 0, strictPort: true },
  });
  url = server.resolvedUrls.local[0];
  browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL || undefined });
});
after(async () => {
  await browser?.close();
  await server?.close();
});

const failed = (detail, status = 503, code) => ({ status, json: { detail, code } });
const nav = (page, name) => page.locator("nav button").filter({ hasText: name }).click();
const openQuestions = page => nav(page, "问题与实验");
const openProbe = page => nav(page, "注意力与激活");
const btn = (page, name) => page.getByRole("button", { name });
async function app(t, routes = {}) {
  const page = await browser.newPage({ viewport: { width: 1100, height: 720 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on("pageerror", err => errors.push(err.message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  const endpoints = {
    "/system/status": system, "/questions": [], "/runs": [probe], "/sweeps": [],
    "/inference/backends": system.inference_backends, "/session": { token: "first" },
    "/probe/config": { presets: [], transformers: { available: true } }, "/probe/char-snapshots": [],
    "/runs/run-0009": { ...probe, events: [], next_offset: 10 },
    "/runs/run-0009/probe/overview": overview,
    "/runs/run-0009/probe/attention": query => attention(Number(query.get("head"))),
    "/runs/run-0009/probe/token": query => token(Number(query.get("pos"))),
    ...routes,
  };
  await page.route("**/api/**", async route => {
    const request = route.request();
    const target = new URL(request.url());
    const path = target.pathname.slice(4);
    const handler = endpoints[request.method() + " " + path] ?? endpoints[path];
    if (handler === undefined) errors.push("Unexpected " + request.method() + " " + path);
    const body = typeof handler === "function" ? await handler(target.searchParams, request) : handler;
    await route.fulfill(body?.json || body?.contentType ? body : { json: body ?? {} });
  });
  await page.clock.install();
  await page.goto(url);
  await page.getByText("PyTorch cpu").first().waitFor();
  return page;
}

test("drafts survive three refreshes, question and page switches and a failed save", async t => {
  const a = question("q-0001", "问题甲", "保存过的内容");
  const b = question("q-0002", "问题乙", "另一份记录");
  let reordered = false;
  let attempt = 0;
  const page = await app(t, {
    "/questions": () => reordered ? [b, a] : [a, b],
    "/questions/q-0001": { question: a, runs: [] },
    "/questions/q-0002": { question: b, runs: [] },
    "PATCH /questions/q-0001": (_, req) => {
      if (!attempt++) return failed("写入失败");
      return Object.assign(a, req.postDataJSON());
    },
  });
  await openQuestions(page);
  const input = page.locator("main textarea");
  const conclusion = page.locator("main select").filter({ hasText: "待验证" });
  await input.fill("草稿甲");
  await conclusion.selectOption("supported");
  reordered = true;
  for (let i = 0; i < 3; i++) {
    const reloaded = page.waitForResponse("**/api/questions/q-*");
    await page.clock.fastForward(6100);
    await (await reloaded).finished();
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.equal(await input.inputValue(), "草稿甲");
    assert.equal(await conclusion.inputValue(), "supported");
  }
  await page.getByText("问题乙", { exact: true }).click();
  assert.equal(await input.inputValue(), "另一份记录");
  await input.fill("草稿乙");
  await page.getByText("问题甲", { exact: true }).click();
  assert.equal(await input.inputValue(), "草稿甲");
  await btn(page, "保存结论").click();
  await page.getByRole("alert").filter({ hasText: "写入失败" }).waitFor();
  await nav(page, "仪表盘");
  await openQuestions(page);
  assert.equal(await input.inputValue(), "草稿甲");
  await btn(page, "保存结论").click();
  await page.getByText("已保存结论").waitFor();
  assert.equal(a.note, "草稿甲");
  assert.equal(a.conclusion, "supported");
  a.note = "另一个窗口已更新";
  a.updated_at = "2026-12-02T09:00:00Z";
  await page.getByText("问题乙", { exact: true }).click();
  assert.equal(await input.inputValue(), "草稿乙");
  await page.getByText("问题甲", { exact: true }).click();
  assert.equal(await input.inputValue(), "另一个窗口已更新");
});

test("a failed head hides old values, a late head cannot replace the current one", async t => {
  let failures = 1, slow;
  const page = await app(t, {
    "/runs/run-0009/probe/attention": async query => {
      const head = Number(query.get("head"));
      if (head && failures-- > 0) return failed("头加载失败");
      if (!head && slow) await slow.promise;
      return attention(head);
    },
  });
  await openProbe(page);
  const heads = page.locator("main select").filter({ hasText: "H1 (" });
  await page.getByText("0.967", { exact: true }).waitFor();
  await heads.selectOption("1");
  const error = page.getByRole("alert").filter({ hasText: "头加载失败" });
  await error.waitFor();
  assert.equal(await page.getByText("0.967", { exact: true }).count(), 0);
  await btn(error, "重试").click();
  const h1 = page.getByText("0.991", { exact: true });
  await h1.waitFor();
  slow = Promise.withResolvers();
  const pending = page.waitForRequest("**/probe/attention?layer=0&head=0");
  await heads.selectOption("0");
  await pending;
  assert.equal(await h1.count(), 0);
  await heads.selectOption("1");
  await h1.waitFor();
  const late = page.waitForResponse("**/probe/attention?layer=0&head=0");
  slow.resolve();
  await (await late).finished();
  assert.equal(await heads.inputValue(), "1");
  assert.equal(await h1.count(), 1);
});

test("generated tokens have compact keyboard controls and reject mismatched drilldown", async t => {
  let mismatch = true;
  const page = await app(t, {
    "/runs/run-0009/probe/token": query => token(mismatch ? 0 : Number(query.get("pos"))),
  });
  await openProbe(page);
  const first = page.locator(".tokens .tok").first();
  const generated = page.locator(".tokens .tok").last();
  await generated.waitFor();
  assert.ok((await generated.boundingBox()).height < 60);
  assert.equal(await first.evaluate(el => el.tabIndex), 0);
  await first.press("ArrowRight");
  assert.equal(await generated.evaluate(el => el === document.activeElement), true);
  assert.equal(await generated.getAttribute("aria-pressed"), "true");
  const alert = page.getByRole("alert").filter({ hasText: "不匹配" });
  await alert.waitFor();
  assert.equal(await page.locator(".hcell").count(), 0);
  mismatch = false;
  await btn(alert, "重试").click();
  await page.locator(".hcell").filter({ hasText: "0.42" }).waitFor();
});

test("legacy imported overview opens the local run even if its old ID exists", async t => {
  const original = run("run-0006");
  const page = await app(t, {
    "/runs": [probe, original], "/runs/run-0006": original,
    "/runs/run-0006/probe/overview": overview,
    "/runs/run-0006/probe/attention": attention(0), "/runs/run-0006/probe/token": token(0),
  });
  await openProbe(page);
  await btn(page, "运行记录详情").click();
  await page.locator("main h1 .status").waitFor();
  assert.match(await page.locator("main h1").innerText(), /run-0009/);
  await page.getByText(/已截断/).first().waitFor();
});

test("report defaults to sharing and changing privacy never exposes stale Markdown", async t => {
  const a = question("q-0001", "问题甲", "笔记");
  const page = await app(t, {
    "/questions": [a], "/questions/q-0001": { question: a, runs: [] },
    "/questions/q-0001/report.md": query => ({
      question_id: a.id, filename: "report.md", markdown: query.get("share") === "true" ? "摘要" : "含原文",
    }),
  });
  await openQuestions(page);
  await btn(page, "导出报告").click();
  const md = page.locator(".md-preview");
  assert.equal(await md.innerText(), "摘要");
  assert.match(await page.locator(".modal a[href*='report.md']").getAttribute("href"), /share=true/);
  await page.getByRole("checkbox", { name: /分享/ }).uncheck();
  await md.filter({ hasText: "含原文" }).waitFor();
  await page.getByRole("checkbox", { name: /权重/ }).uncheck();
  assert.match(await page.locator(".modal").innerText(), /原始语料/);
});

test("an oversized backup explains per-run export without leaving the draft", async t => {
  const a = question("q-0001", "问题甲", "笔记");
  const page = await app(t, {
    "/questions": [a], "/questions/q-0001": { question: a, runs: [] },
    "/questions/q-0001/report.md": { question_id: a.id, filename: "report.md", markdown: "摘要" },
    "/questions/q-0001/export.zip": query => query.get("include_artifacts") === "false"
      ? { contentType: "application/zip", body: Buffer.from("PK") }
      : failed("归档超过上限", 413),
  });
  await openQuestions(page);
  await page.locator("main textarea").fill("当前草稿");
  await btn(page, "导出报告").click();
  await page.getByText(/下载完整备份/).click();
  await page.getByRole("alert").filter({ hasText: "按运行分别备份" }).waitFor();
  await page.getByRole("checkbox", { name: /权重/ }).uncheck();
  const download = page.waitForEvent("download");
  await btn(page, /下载不含产物/).click();
  const file = await download;
  assert.equal(file.suggestedFilename(), "latentlab_q-0001_bundle.zip");
  assert.equal(await file.failure(), null);
  await btn(page, "关闭").click();
  assert.equal(await page.locator("main textarea").inputValue(), "当前草稿");
});

test("ZIP writes refresh expired sessions once and show import warnings", async t => {
  let sessions = 0;
  const writes = [];
  const page = await app(t, {
    "/session": () => ({ token: ++sessions === 1 ? "old" : "new" }),
    "POST /archive/import": (_, req) => {
      const h = req.headers();
      writes.push([h["x-latentlab-session"], h["content-type"], req.postDataBuffer().length]);
      if (writes.length === 1) return failed("会话已过期", 403, "session_expired");
      return { ok: true, question_id: null, run_ids: ["run-0009"], warnings: ["缺少父训练"], id_map: { "run-0006": "run-0009" } };
    },
  });
  await page.locator("header").getByText("导入实验包").click();
  await page.locator('input[type=file]').setInputFiles({ name: "sample.zip", mimeType: "application/zip", buffer: Buffer.from("ZIP") });
  await btn(page, "校验并导入").click();
  await page.getByText(/缺少父训练/).waitFor();
  assert.deepEqual(writes, [["old", "application/zip", 3], ["new", "application/zip", 3]]);
  await btn(page, /查看运行 run-0009/).click();
  await page.locator("main h1").filter({ hasText: "run-0009" }).waitFor();
});

test("dashboard appends incremental events from the last offset", async t => {
  const running = run("run-0001", "ollama", "inference", "running");
  const chunk = text => ({ type: "chunk", t: 1, trial: 1, text, channel: "response" });
  let loads = 0;
  const page = await app(t, {
    "/runs": [running],
    "/runs/run-0001": () => {
      loads++;
      return { ...running, events: [chunk("起")], next_offset: 121 };
    },
    "/runs/run-0001/events": query => ({
      events: query.get("offset") === "121" ? [chunk("点")] : [], next_offset: 212,
      status: running.status, summary: {},
    }),
  });
  await page.locator(".gen").filter({ hasText: "起点" }).waitFor();
  await page.waitForRequest("**/run-0001/events?offset=212");
  assert.equal(loads, 1);
  assert.doesNotMatch(await page.locator(".gen").innerText(), /起起|点点/);
});

test("numeric sweep scales, incomplete candidates and two-stage cancellation", async t => {
  let current = structuredClone(sweep);
  const page = await app(t, {
    "/sweeps": () => [current], "/sweeps/sweep-0003": () => current,
    "POST /sweeps/sweep-0003/cancel": () => {
      current.cancel_requested = true;
      return current;
    },
  });
  await nav(page, "批量扫参");
  await page.getByText(/无法核实基准/).first().waitFor();
  assert.equal(await btn(page, /基准/).count(), 0);
  assert.doesNotMatch(await page.locator("main").innerText(), /失稳|发散|9.7000/);
  const scale = page.getByRole("combobox", { name: "横轴刻度" });
  await scale.selectOption("log");
  assert.equal(await scale.inputValue(), "log");
  await scale.selectOption("linear");
  assert.match(await page.locator("main").innerText(), /样本数.*64/);
  await btn(page, "终止扫参").click();
  await page.getByText(/等待.*停止/).first().waitFor();
  assert.equal(await btn(page, "终止扫参").count(), 0);
  current.status = "cancelled";
  current.items.at(-1).status = "cancelled";
  await page.clock.fastForward(2000);
  await page.locator("tbody tr").last().filter({ hasText: "已取消" }).waitFor();
  assert.doesNotMatch(await page.locator("tbody tr").last().innerText(), /等待创建/);
});

test("legacy training clone retains the old sampler, split and validation", async t => {
  const train = run("run-0001", "pytorch", "training");
  train.summary = { max_grad_norm: 0.79, min_loss: 2.4 };
  const page = await app(t, {
    "/runs": [train], "/runs/run-0001": { ...train, events: [] },
    "/runs/run-0001/replay": { checkpoints: [] },
    "POST /runs/pytorch-train": () => failed("已拦截训练"),
  });
  await page.locator("nav button[title^='run-0001']").click();
  await btn(page, "改一个条件重跑").click();
  const request = page.waitForRequest("**/api/runs/pytorch-train");
  await btn(page, "开始运行").click();
  const body = (await request).postDataJSON();
  assert.equal(body.batch_sampler, "legacy_v02");
  assert.equal(body.data_split, "legacy_v1");
  assert.equal(body.validation_mode, "legacy_v1");
  assert.match(await page.locator("main").innerText(), /已记录点/);
});

test("a frozen evaluation plan survives a clone and training comparisons distinguish sample scope", async t => {
  const a = run("run-0001", "pytorch", "training");
  const b = run("run-0002", "pytorch", "training");
  a.spec.input.data_split = "grouped_v1";
  Object.assign(a.spec.config, { validation_mode: "fixed_v1", val_seed: 0, val_samples: 45, batch_sampler: "all_windows" });
  a.summary = { extrema_scope: "all_steps", max_grad_norm: 1.05, max_grad_norm_step: 8, val_samples: 45, val_every: 10, val_count: 5 };
  b.summary = { max_grad_norm: 0.37 };
  const page = await app(t, {
    "/runs": [a, b], "/runs/run-0001": { ...a, events: [] },
    "POST /runs/compare": {
      runs: [a, b], series: {}, comparison: {
        rows: [], same_source: true, can_overlay: true, source: "pytorch", kind: "training",
        control_status: "unverified", control_message: "旧版缺少证据", changed_keys: [], env_warnings: [],
      },
    },
    "POST /runs/pytorch-train": failed("已拦截训练"),
  });
  await nav(page, "训练曲线对照");
  await page.getByText(/旧版缺少证据/).first().waitFor();
  const text = await page.locator("main").innerText();
  assert.match(text, /全程峰值.*8/);
  assert.match(text, /样本数 45/);
  assert.match(text, /已记录点峰值/);
  await btn(page, "克隆").first().click();
  const request = page.waitForRequest("**/api/runs/pytorch-train");
  await btn(page, "开始运行").click();
  const body = (await request).postDataJSON();
  assert.equal(body.val_seed, 0);
  assert.equal(body.val_samples, 45);
  assert.equal(body.validation_mode, "fixed_v1");
  assert.equal(body.data_split, "grouped_v1");
  assert.equal(body.batch_sampler, "all_windows");
});

test("probe clone pins the actual commit, preserves input and refuses an impossible token budget", async t => {
  const frozen = structuredClone(probe);
  const commit = "82".repeat(20);
  frozen.summary = { resolved: { commit_hash: commit } };
  Object.assign(frozen.spec.model, { source_type: "hf_hub", model_ref: "test/tiny", revision: "main" });
  Object.assign(frozen.spec.config, { max_seq_len: 16, max_new_tokens: 24, seed: 0 });
  let starts = 0;
  const page = await app(t, {
    "/runs": [frozen],
    "POST /runs/pytorch-probe": () => { starts++; return failed("已拦截探针"); },
  });
  await openProbe(page);
  await btn(page, "改一个条件重跑").click();
  await btn(page, "开始运行").click();
  await page.getByText(/生成步数必须小于/).waitFor();
  assert.equal(starts, 0);
  await page.getByLabel("生成步数", { exact: false }).fill("2");
  const request = page.waitForRequest("**/api/runs/pytorch-probe");
  await btn(page, "开始运行").click();
  const body = (await request).postDataJSON();
  assert.equal(body.revision, commit);
  assert.equal(body.prompt, "春");
  assert.equal(body.seed, 0);
});

test("run cancellation distinguishes refusal from a requested and confirmed stop", async t => {
  const active = run("run-0011", "pytorch", "inference", "running");
  let attempt = 0;
  const page = await app(t, {
    "/runs": [active], "/runs/run-0011": () => ({ ...active, events: [], next_offset: 1 }),
    "/runs/run-0011/events": () => ({ events: [], next_offset: 1, status: active.status }),
    "POST /runs/run-0011/cancel": () => ++attempt === 1 ? failed("被其他实例占用", 409) : active,
  });
  await page.locator("nav button[title^='run-0011']").click();
  await btn(page, "终止运行").click();
  await page.getByRole("alert").filter({ hasText: "被其他实例占用" }).waitFor();
  await btn(page, "终止运行").click();
  await btn(page, "等待运行停止").waitFor();
  assert.equal(await btn(page, "等待运行停止").isDisabled(), true);
  active.status = { status: "cancelled" };
  await page.clock.fastForward(900);
  await page.locator("main h1").filter({ hasText: "已取消" }).waitFor();
  assert.equal(attempt, 2);
  await btn(page, "备份运行").click();
  await page.getByRole("dialog").getByText(/原始语料/).waitFor();
});

test("a local probe clone keeps the full digest for the same weights", async t => {
  const frozen = structuredClone(probe);
  const digest = "da".repeat(32);
  Object.assign(frozen.spec.model, { source_type: "local_dir", model_ref: "tiny", sha256: digest });
  const page = await app(t, {
    "/runs": [frozen], "POST /runs/pytorch-probe": failed("已拦截"),
  });
  await openProbe(page);
  await btn(page, "改一个条件重跑").click();
  const request = page.waitForRequest("**/api/runs/pytorch-probe");
  await btn(page, "开始运行").click();
  assert.equal((await request).postDataJSON().model_sha256, digest);
});

test("a missing parent never silently selects a local snapshot with the same ID", async t => {
  const frozen = structuredClone(probe);
  Object.assign(frozen.spec.model, {
    source_type: "char_snapshot", snapshot_run_id: null, origin_snapshot_run_id: "run-0001", snapshot_tag: "best",
  });
  const page = await app(t, {
    "/runs": [frozen],
    "/probe/char-snapshots": [{ run_id: "run-0001", snapshot_tag: "best", run_label: "不同模型", size_kb: 50, file: "snap.pt" }],
  });
  await openProbe(page);
  await btn(page, "改一个条件重跑").click();
  await page.getByText(/原父训练 run-0001 未导入/).waitFor();
  const choice = page.getByLabel("自训练模型快照");
  assert.equal(await choice.inputValue(), "");
  await btn(page, "开始运行").click();
  await page.getByText(/请先选择一个工作台自训练/).waitFor();
});

test("Vite forwards browser host, origin and session together for same-origin API writes", async t => {
  const local = httpServer((req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify(req.headers));
  });
  local.listen(0, "127.0.0.1");
  await once(local, "listening");
  t.after(() => local.close());
  const { config } = await loadConfigFromFile({ command: "serve", mode: "development" });
  const options = config.server.proxy["/api"];
  const target = "http://127.0.0.1:" + local.address().port;
  const dev = await createServer({
    configFile: false, server: {
      hmr: false, host: "127.0.0.1", port: 0,
      proxy: { "/api": typeof options === "string" ? target : { ...options, target } },
    },
    optimizeDeps: { noDiscovery: true, include: [] },
  });
  await dev.listen();
  t.after(() => dev.close());
  const endpoint = new URL("/api/example", dev.resolvedUrls.local[0]);
  const result = await fetch(endpoint, {
    method: "POST", headers: { Origin: endpoint.origin, "X-LatentLab-Session": "local" },
  });
  const headers = await result.json();
  assert.equal(headers.host, endpoint.host);
  assert.equal(headers.origin, endpoint.origin);
  assert.equal(headers["x-latentlab-session"], "local");
});

test("refreshes page through historical records and preserve older selections", async t => {
  const runs = Array.from({ length: 102 }, (_, index) => run("run-" + String(102 - index).padStart(4, "0")));
  const requests = [];
  const page = await app(t, {
    "/runs": query => {
      const offset = Number(query.get("offset"));
      const limit = Number(query.get("limit")) || 102;
      requests.push([offset, limit]);
      return runs.slice(offset, offset + limit);
    },
    "/runs/run-0001/probe/overview": { ...overview, run_id: "run-0001" },
    "/runs/run-0001/probe/attention": { ...attention(0), run_id: "run-0001" },
    "/runs/run-0001/probe/token": { ...token(0), run_id: "run-0001" },
    "/runs/run-0102/probe/overview": { ...overview, run_id: "run-0102" },
    "/runs/run-0102/probe/attention": { ...attention(0), run_id: "run-0102" },
    "/runs/run-0102/probe/token": { ...token(0), run_id: "run-0102" },
  });
  await page.getByText("最近运行 (102)").waitFor();
  assert.ok(requests.length > 1);
  await openProbe(page);
  const select = page.getByLabel("探针运行");
  await select.selectOption("run-0001");
  const refreshed = page.waitForResponse(r => new URL(r.url()).pathname === "/api/runs");
  await page.clock.fastForward(6200);
  await (await refreshed).finished();
  assert.equal(await select.inputValue(), "run-0001");
  assert.equal(await select.locator("option").count(), 102);
});
