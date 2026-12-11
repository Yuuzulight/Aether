'use strict';

/**
 * Optional Mana integration adapter for Aether (Mashiron Labs, Apache 2.0).
 * Implements an isolated runtime lifecycle compatible with Mana's server-backed
 * inference contract alongside its existing llama-server runtime without modifying
 * Mana defaults or adding dependencies.
 */

const { spawn } = require('child_process');
const http = require('http');

class AetherServerRuntime {
  constructor(options = {}) {
    this.binaryPath = options.binaryPath || process.env.AETHER_CLI_PATH || 'aether-cli';
    this.host = options.host || '127.0.0.1';
    this.port = Number(options.port || 8092);
    this.apiKey = options.apiKey || process.env.AETHER_API_KEY || '';
    this.modelsDir = options.modelsDir || '';
    this.device = options.device || 'auto';
    this.contextSize = Number(options.contextSize || 16384);
    this.vramBudgetMb = Number(options.vramBudgetMb || 13312);
    this.threads = Number(options.threads || 0);
    this.proc = null;
    this.currentModelPath = null;
  }

  _headers(extra = {}) {
    const h = { 'Content-Type': 'application/json', ...extra };
    if (this.apiKey) {
      h.Authorization = `Bearer ${this.apiKey}`;
    }
    return h;
  }

  _requestJson(method, path, bodyObj = null, timeoutMs = 60000) {
    return new Promise((resolve, reject) => {
      const payload = bodyObj !== null ? JSON.stringify(bodyObj) : null;
      const req = http.request(
        {
          host: this.host,
          port: this.port,
          method,
          path,
          timeout: timeoutMs,
          headers: this._headers(
            payload !== null ? { 'Content-Length': Buffer.byteLength(payload) } : {}
          ),
        },
        (res) => {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => {
            const text = Buffer.concat(chunks).toString('utf8');
            let parsed = null;
            try {
              parsed = text ? JSON.parse(text) : {};
            } catch {
              parsed = { raw: text };
            }
            if (res.statusCode >= 200 && res.statusCode < 300) {
              resolve(parsed);
            } else {
              const err = new Error(
                (parsed && parsed.error && parsed.error.message) || `HTTP ${res.statusCode}`
              );
              err.statusCode = res.statusCode;
              err.body = parsed;
              reject(err);
            }
          });
        }
      );
      req.on('error', reject);
      req.on('timeout', () => {
        req.destroy(new Error(`Aether HTTP request timed out: ${method} ${path}`));
      });
      if (payload !== null) req.write(payload);
      req.end();
    });
  }

  async waitForReady(timeoutMs = 60000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      try {
        const health = await this._requestJson('GET', '/health', null, 2000);
        if (health && health.status === 'ok') return health;
      } catch {
        // Server still starting
      }
      await new Promise((r) => setTimeout(r, 150));
    }
    throw new Error(`Timed out waiting for Aether server on ${this.host}:${this.port}`);
  }

  async start(modelPath = null, overrides = {}) {
    if (this.proc) {
      return this.getHealth();
    }
    const model = modelPath || this.currentModelPath;
    const args = [
      'serve',
      '--host', this.host,
      '--port', String(this.port),
      '--device', overrides.device || this.device,
      '--ctx', String(overrides.contextSize || this.contextSize),
      '--vram-budget-mb', String(overrides.vramBudgetMb || this.vramBudgetMb),
    ];
    if (this.threads > 0) args.push('--threads', String(this.threads));
    if (this.modelsDir) args.push('--models-dir', this.modelsDir);
    if (this.apiKey) args.push('--api-key', this.apiKey);
    if (model) {
      args.push('--model', model);
      this.currentModelPath = model;
    }

    this.proc = spawn(this.binaryPath, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.proc.on('exit', () => {
      this.proc = null;
    });
    return this.waitForReady(overrides.startupTimeoutMs || 60000);
  }

  async stop() {
    if (!this.proc) return;
    const p = this.proc;
    this.proc = null;
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        try { p.kill('SIGKILL'); } catch {}
        resolve();
      }, 3000);
      p.once('exit', () => {
        clearTimeout(timer);
        resolve();
      });
      try { p.kill('SIGTERM'); } catch {
        clearTimeout(timer);
        resolve();
      }
    });
  }

  getHealth() { return this._requestJson('GET', '/health', null, 5000); }
  getProps() { return this._requestJson('GET', '/props', null, 5000); }
  listModels() { return this._requestJson('GET', '/v1/models', null, 5000); }
  getTelemetry() { return this._requestJson('GET', '/aether/telemetry', null, 5000); }
  tokenize(text) { return this._requestJson('POST', '/tokenize', { content: text }, 15000); }
  unloadModel() { return this._requestJson('POST', '/aether/unload', {}, 15000); }

  loadModel(model, options = {}) {
    this.currentModelPath = model;
    return this._requestJson('POST', '/aether/load', { model, ...options }, 120000);
  }

  setMemoryBudget({ vramBudgetMb, ramBudgetMb, nvmeBudgetMb }) {
    return this._requestJson('POST', '/aether/budget', {
      ...(vramBudgetMb !== undefined ? { vram_budget_mb: vramBudgetMb } : {}),
      ...(ramBudgetMb !== undefined ? { ram_budget_mb: ramBudgetMb } : {}),
      ...(nvmeBudgetMb !== undefined ? { nvme_budget_mb: nvmeBudgetMb } : {}),
    });
  }

  chatCompletion(payload, timeoutMs = 120000) {
    return this._requestJson('POST', '/v1/chat/completions', { ...payload, stream: false }, timeoutMs);
  }

  streamChatCompletion(payload, { onDelta, onDone, onError, signal } = {}) {
    const body = JSON.stringify({ ...payload, stream: true });
    const req = http.request(
      {
        host: this.host,
        port: this.port,
        method: 'POST',
        path: '/v1/chat/completions',
        headers: this._headers({ 'Content-Length': Buffer.byteLength(body) }),
      },
      (res) => {
        if (res.statusCode < 200 || res.statusCode >= 300) {
          if (onError) onError(new Error(`Aether stream failed: HTTP ${res.statusCode}`));
          return;
        }
        let buffer = '';
        res.on('data', (chunk) => {
          buffer += chunk.toString('utf8');
          let sep;
          while ((sep = buffer.indexOf('\n\n')) !== -1) {
            const frame = buffer.slice(0, sep);
            buffer = buffer.slice(sep + 2);
            for (const line of frame.split('\n')) {
              if (!line.startsWith('data:')) continue;
              const data = line.slice(5).trim();
              if (data === '[DONE]') {
                if (onDone) onDone();
                return;
              }
              try {
                const evt = JSON.parse(data);
                if (onDelta) onDelta(evt);
              } catch {
                // ignore partial frame
              }
            }
          }
        });
        res.on('end', () => { if (onDone) onDone(); });
      }
    );
    if (signal) {
      signal.addEventListener('abort', () => req.destroy(new Error('Aborted')), { once: true });
    }
    req.on('error', (err) => { if (onError) onError(err); });
    req.write(body);
    req.end();
    return () => req.destroy();
  }
}

module.exports = { AetherServerRuntime };
