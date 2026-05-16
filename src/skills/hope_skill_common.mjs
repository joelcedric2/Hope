// hope_skill_common.mjs — shared helpers for Hope's self-evolving skill system.
//
// Responsibilities:
//   - slug()          : safe filesystem slug from a natural-language description.
//   - runClaude()     : dispatch a one-shot prompt to Hope's daemon via the
//                       control socket. The daemon spawns an ephemeral
//                       specialist pane (interactive `claude` on Max) and
//                       returns the reply. We do NOT shell out to `claude -p`
//                       directly because that path moves onto Anthropic's
//                       metered Agent SDK credit pool on 2026-06-15.
//   - memStore/Search/Retrieve : thin wrappers around `claude-flow memory …` for
//                               writing to AgentDB namespaces.
//   - telemetryWrite()/Read()  : append-only JSONL mirror at logs/hope-skill-telemetry.jsonl
//                               so read-side aggregation does not depend on the
//                               list subcommand (which is unreliable) of the CLI.
//   - skillPath()     : resolve generated-skill directory (canonical, not symlink).
//
// No external deps — pure Node stdlib.

import { spawn } from "node:child_process";
import net from "node:net";
import { promises as fs } from "node:fs";
import path from "node:path";
import os from "node:os";

export const HOPE_ROOT = "/Users/joelc/Documents/Github/Hope";
export const GENERATED_DIR = path.join(HOPE_ROOT, "src/skills/generated");
export const SKILLS_LINK_DIR = path.join(os.homedir(), ".claude/skills");
export const LOG_DIR = path.join(HOPE_ROOT, "logs");
export const TELEMETRY_JSONL = path.join(LOG_DIR, "hope-skill-telemetry.jsonl");
export const EVOLUTION_JSONL = path.join(LOG_DIR, "hope-skill-evolution.jsonl");

export const NS_INDEX = "skills-index";
export const NS_EVAL = "hope-skills-eval";
export const NS_TELEMETRY = "hope-skills-telemetry";
export const NS_EVOLUTION = "hope-skills-evolution";

export function slug(desc) {
  return String(desc)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

export function nowIso() {
  return new Date().toISOString();
}

// Run a command and capture stdout/stderr + exit. Never throws on non-zero;
// callers inspect `code`.
export function runCmd(cmd, args, { input, cwd, timeoutMs = 120_000, env } = {}) {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd,
      env: env ?? process.env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try { child.kill("SIGKILL"); } catch {}
    }, timeoutMs);
    child.stdout.on("data", (b) => (stdout += b.toString("utf8")));
    child.stderr.on("data", (b) => (stderr += b.toString("utf8")));
    child.on("close", (code) => {
      clearTimeout(timer);
      resolve({ code: code ?? 1, stdout, stderr, timedOut });
    });
    if (input !== undefined) {
      child.stdin.write(input);
    }
    child.stdin.end();
  });
}

// Daemon control socket — Unix domain JSON-line protocol.
const HOPE_CONTROL_SOCKET =
  process.env.HOPE_CONTROL_SOCKET || path.join(os.homedir(), ".hope/daemon.sock");

// Send one JSON-line request, read one JSON-line response.
function sendControl(cmd, payload, { timeoutMs = 60_000 } = {}) {
  return new Promise((resolve, reject) => {
    const client = net.createConnection(HOPE_CONTROL_SOCKET);
    let chunks = "";
    let settled = false;

    const finalize = (fn, arg) => {
      if (settled) return;
      settled = true;
      try { client.destroy(); } catch {}
      fn(arg);
    };

    const timer = setTimeout(() => {
      finalize(reject, new Error(
        `daemon control socket timeout after ${timeoutMs}ms cmd=${cmd}`,
      ));
    }, timeoutMs);

    client.on("connect", () => {
      const req = JSON.stringify({ cmd, payload: payload || {} }) + "\n";
      client.write(req);
      try { client.end(); } catch {}
    });
    client.on("data", (b) => {
      chunks += b.toString("utf8");
    });
    client.on("end", () => {
      clearTimeout(timer);
      const line = chunks.split("\n", 1)[0].trim();
      if (!line) {
        return finalize(reject, new Error("daemon returned empty response"));
      }
      try {
        finalize(resolve, JSON.parse(line));
      } catch (e) {
        finalize(reject, new Error(
          `daemon response not JSON: ${line.slice(0, 200)}`,
        ));
      }
    });
    client.on("error", (e) => {
      clearTimeout(timer);
      finalize(reject, e);
    });
  });
}

// Dispatch a one-shot prompt to Hope's brain via the daemon's
// `one_shot_brain` control command. The daemon spawns an ephemeral
// specialist pane (interactive `claude --dangerously-skip-permissions`)
// on Joel's Max subscription, sends the prompt, waits for the
// specialist's `to:hope` reply, kills the pane, returns the body.
//
// We do NOT call `claude -p` here. After 2026-06-15 every `claude -p`
// invocation bills against a separate Agent SDK credit pool; once that
// pool is spent it becomes pay-per-token. Routing through a specialist
// keeps everything on the interactive Max plan.
//
// The `model` arg from the legacy signature is preserved for callers
// but currently ignored — the specialist uses the project's default
// model. Add a `model` field to one_shot_brain if a caller ever needs
// per-task selection.
export async function runClaude(prompt, { timeoutMs = 180_000, model } = {}) {
  if (!prompt || !String(prompt).trim()) {
    throw new Error("runClaude: empty prompt");
  }
  if (model) {
    // Preserve the arg so callers don't break, but log so we notice.
    console.error(
      `[hope_skill_common] runClaude: model=${model} requested but ` +
      "one_shot_brain ignores it for now",
    );
  }
  // The server-side specialist needs ~3-5s to boot before sending the
  // prompt, then the actual reasoning. Pad the client-side wait by 30s
  // so the daemon side gets to time out and reply with a clean error
  // before the client gives up.
  const serverTimeoutSec = Math.max(30, Math.floor(timeoutMs / 1000));
  const resp = await sendControl(
    "one_shot_brain",
    { prompt, role: "researcher", timeout: serverTimeoutSec },
    { timeoutMs: timeoutMs + 30_000 },
  );
  if (!resp || !resp.ok) {
    throw new Error(
      `one_shot_brain failed: ${(resp && resp.error) || "no response"}`,
    );
  }
  return String(resp.reply || "").trim();
}

// --- AgentDB wrappers via claude-flow memory ---------------------------------
export async function memStore(namespace, key, value) {
  const payload = typeof value === "string" ? value : JSON.stringify(value);
  const { code, stderr } = await runCmd(
    "claude-flow",
    ["memory", "store", "-k", key, "-v", payload, "-n", namespace],
    { timeoutMs: 30_000 },
  );
  if (code !== 0) {
    throw new Error(`memStore failed: ${stderr.slice(0, 300)}`);
  }
}

export async function memRetrieve(namespace, key) {
  const { code, stdout } = await runCmd(
    "claude-flow",
    ["memory", "retrieve", "-k", key, "-n", namespace],
    { timeoutMs: 15_000 },
  );
  if (code !== 0) return null;
  // parse out the "Value:" block from the CLI's boxed output
  const m = stdout.match(/\|\s*Value:\s*\|[\s\S]*?\|\s*([\s\S]*?)\s*\|/);
  if (!m) return null;
  return m[1].trim();
}

// --- Local JSONL mirror for telemetry ----------------------------------------
export async function telemetryWrite(record) {
  await fs.mkdir(LOG_DIR, { recursive: true });
  const line = JSON.stringify({ ts: nowIso(), ...record }) + "\n";
  await fs.appendFile(TELEMETRY_JSONL, line, "utf8");
}

export async function telemetryRead({ skill } = {}) {
  try {
    const raw = await fs.readFile(TELEMETRY_JSONL, "utf8");
    const rows = raw
      .split("\n")
      .filter(Boolean)
      .map((l) => {
        try { return JSON.parse(l); } catch { return null; }
      })
      .filter(Boolean);
    return skill ? rows.filter((r) => r.skill === skill) : rows;
  } catch (err) {
    if (err.code === "ENOENT") return [];
    throw err;
  }
}

export async function evolutionWrite(record) {
  await fs.mkdir(LOG_DIR, { recursive: true });
  const line = JSON.stringify({ ts: nowIso(), ...record }) + "\n";
  await fs.appendFile(EVOLUTION_JSONL, line, "utf8");
}

// Compute p50/p95/success over an array of telemetry rows.
export function summarize(rows) {
  if (!rows.length) {
    return { n: 0, p50: null, p95: null, success_rate: null };
  }
  const elapsed = rows.map((r) => Number(r.elapsed_ms) || 0).sort((a, b) => a - b);
  const pick = (p) => elapsed[Math.min(elapsed.length - 1, Math.floor(p * elapsed.length))];
  const successes = rows.filter((r) => r.success).length;
  return {
    n: rows.length,
    p50: pick(0.5),
    p95: pick(0.95),
    success_rate: successes / rows.length,
  };
}

// Resolve canonical generated-skill dir (preferred) — falls back to the symlink
// target if the caller passed only a slug that's actually a hand-written skill.
export async function skillDirFor(nameOrSlug) {
  const gen = path.join(GENERATED_DIR, nameOrSlug);
  try {
    const st = await fs.stat(gen);
    if (st.isDirectory()) return gen;
  } catch {}
  const link = path.join(SKILLS_LINK_DIR, nameOrSlug);
  try {
    const real = await fs.realpath(link);
    return real;
  } catch {}
  return null;
}

// List generated (Hope-authored) skills only — hand-written skills are never
// touched by evolve without opt-in.
export async function listGeneratedSkills() {
  try {
    const entries = await fs.readdir(GENERATED_DIR, { withFileTypes: true });
    return entries.filter((e) => e.isDirectory()).map((e) => e.name);
  } catch {
    return [];
  }
}
