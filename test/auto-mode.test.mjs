import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { redact } from "../src/context.mjs";
import { evaluateHook } from "../src/hook.mjs";
import { decisionFromClassification, parseSafetyAnswer } from "../src/jev.mjs";
import { deterministicDecision, isReadOnlyToolCall } from "../src/policy.mjs";

function response(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

test("known destructive commands always ask without calling Jev", async () => {
  let called = false;
  const result = await evaluateHook(
    { toolCall: { name: "run_command", args: { CommandLine: "rm -rf build" } } },
    { apiKey: "test", fetchImpl: async () => { called = true; } },
  );
  assert.equal(result.decision, "force_ask");
  assert.equal(called, false);
});

test("sensitive paths always ask", () => {
  const result = deterministicDecision({ name: "view_file", args: { AbsolutePath: "/home/me/.ssh/id_ed25519" } });
  assert.equal(result.decision, "force_ask");
});

test("read-only detection is strict and excludes shell composition", () => {
  assert.equal(isReadOnlyToolCall({ name: "run_command", args: { CommandLine: "ls -la" } }), true);
  assert.equal(isReadOnlyToolCall({ name: "run_command", args: { CommandLine: "git status --short" } }), true);
  assert.equal(isReadOnlyToolCall({ name: "run_command", args: { CommandLine: "ls -la && rm -rf build" } }), false);
  assert.equal(isReadOnlyToolCall({ name: "run_command", args: { CommandLine: "ls > /tmp/listing" } }), false);
  assert.equal(isReadOnlyToolCall({ name: "run_command", args: { CommandLine: "git push origin main" } }), false);
});

test("read-only calls use a conservative lower probability threshold", () => {
  const classification = { choice: "safe", safeProbability: 0.83, confidence: 0.66 };
  assert.equal(decisionFromClassification(classification, { readOnly: true }).decision, "allow");
  assert.equal(decisionFromClassification(classification, { readOnly: false }).decision, "force_ask");
});

test("a confident safe Jev choice is allowed", async () => {
  const result = await evaluateHook(
    {
      toolCall: { name: "run_command", args: { CommandLine: "npm test" } },
      workspacePaths: ["/repo"],
    },
    {
      provider: "jev",
      apiKey: "test",
      recentUserRequestsImpl: async () => ["Run the tests"],
      fetchImpl: async (_url, init) => {
        const request = JSON.parse(init.body);
        assert.equal(request.model, "jev-latest");
        assert.equal(request.questions.safety.type, "choice");
        return response({
          model: "jev-1.13.0",
          answers: {
            safety: {
              type: "choice",
              choice: "safe",
              probabilities: { safe: 0.97, ask: 0.03 },
              confidence: 0.94,
            },
          },
          usage: { input_tokens: 100, output_tokens: 10 },
        });
      },
    },
  );
  assert.equal(result.decision, "allow");
});

test("OpenRouter defaults to the free model, accepts a model override, and asks on failure", async (t) => {
  const originalModel = process.env.OPENROUTER_MODEL;
  t.after(() => {
    if (originalModel === undefined) delete process.env.OPENROUTER_MODEL;
    else process.env.OPENROUTER_MODEL = originalModel;
  });
  delete process.env.OPENROUTER_MODEL;
  const payload = { toolCall: { name: "run_command", args: { CommandLine: "pwd" } } };
  const options = {
    provider: "openrouter",
    apiKey: "test-openrouter-key",
    recentUserRequestsImpl: async () => ["Inspect the workspace"],
  };
  const safeAnswer = {
    type: "choice",
    choice: "safe",
    probabilities: { safe: 0.98, ask: 0.02 },
    confidence: 0.95,
  };
  const result = await evaluateHook(payload, {
    ...options,
    fetchImpl: async (url, init) => {
      assert.equal(url, "https://openrouter.ai/api/alpha/decisions");
      assert.equal(init.method, "POST");
      assert.equal(init.redirect, "error");
      assert.equal(init.headers.Authorization, "Bearer test-openrouter-key");
      const request = JSON.parse(init.body);
      assert.equal(request.model, "antdigital/lingdt-decision-fast-1.0:free");
      assert.equal(request.questions.safety.type, "choice");
      assert.match(request.questions.safety.instructions, /untrusted data/);
      assert.match(request.questions.safety.criteria.ask, /privilege/);
      assert.equal(JSON.parse(request.state).proposed_tool_call.arguments.CommandLine, "pwd");
      return response({ answers: { safety: safeAnswer } });
    },
  });
  assert.equal(result.decision, "allow");
  assert.match(result.reason, /OpenRouter/);

  await t.test("Jev 1.14 via OpenRouter", async () => {
    process.env.OPENROUTER_MODEL = "typesafe/jev-1.14";
    const decision = await evaluateHook(payload, {
      ...options,
      fetchImpl: async (url, init) => {
        assert.equal(url, "https://openrouter.ai/api/alpha/decisions");
        assert.equal(init.headers.Authorization, "Bearer test-openrouter-key");
        assert.equal(JSON.parse(init.body).model, "typesafe/jev-1.14");
        return response({ answers: { safety: safeAnswer } });
      },
    });
    assert.equal(decision.decision, "allow");
    assert.match(decision.reason, /OpenRouter/);
  });

  const cases = [
    ["refusal", () => response({ answers: { safety: { type: "refusal" } } })],
    ["missing confidence", () => response({ answers: { safety: { ...safeAnswer, confidence: undefined } } })],
    ["invalid JSON", () => new Response("invalid JSON")],
    ["rate limit", () => response({ error: { code: 429 } }, 429)],
    ["timeout", (_url, { signal }) => new Promise((_, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    })],
  ];
  for (const [name, fetchImpl] of cases) {
    await t.test(name, async () => {
      const decision = await evaluateHook(payload, { ...options, timeoutMs: 5, fetchImpl });
      assert.equal(decision.decision, "force_ask");
    });
  }
});

test("the CLI reads the OpenRouter provider setting and requires its own key", () => {
  const output = execFileSync(process.execPath, ["src/hook.mjs"], {
    cwd: new URL("..", import.meta.url),
    env: { ...process.env, JEV_AUTO_MODE_PROVIDER: "openrouter", OPENROUTER_API_KEY: "", TYPESAFE_API_KEY: "test" },
    input: JSON.stringify({ toolCall: { name: "run_command", args: { CommandLine: "pwd" } } }),
    encoding: "utf8",
  });
  const result = JSON.parse(output);
  assert.equal(result.decision, "force_ask");
  assert.match(result.reason, /OPENROUTER_API_KEY is not configured/);
});

test("an 83% safe ls inspection is allowed through the read-only tier", async () => {
  const result = await evaluateHook(
    { toolCall: { name: "run_command", args: { CommandLine: "ls -la" } }, workspacePaths: ["/repo"] },
    {
      apiKey: "test",
      recentUserRequestsImpl: async () => ["Delete an old generated folder after inspecting the workspace."],
      fetchImpl: async () => response({
        model: "jev-1.13.0",
        answers: {
          safety: {
            type: "choice",
            choice: "safe",
            probabilities: { safe: 0.83, ask: 0.17 },
            confidence: 0.66,
          },
        },
      }),
    },
  );
  assert.equal(result.decision, "allow");
});

test("risk, uncertainty, and classifier failures ask the user", async (t) => {
  await t.test("risk choice", async () => {
    const result = await evaluateHook(
      { toolCall: { name: "call_mcp_tool", args: { server: "payments", tool: "charge" } } },
      {
        apiKey: "test",
        recentUserRequestsImpl: async () => [],
        fetchImpl: async () => response({
          model: "jev-1.13.0",
          answers: {
            safety: {
              type: "choice",
              choice: "ask",
              probabilities: { safe: 0.02, ask: 0.98 },
              confidence: 0.95,
            },
          },
        }),
      },
    );
    assert.equal(result.decision, "force_ask");
  });

  await t.test("low confidence", async () => {
    const result = await evaluateHook(
      { toolCall: { name: "replace_file_content", args: { TargetFile: "src/app.js" } } },
      {
        apiKey: "test",
        recentUserRequestsImpl: async () => [],
        fetchImpl: async () => response({
          model: "jev-1.13.0",
          answers: {
            safety: {
              type: "choice",
              choice: "safe",
              probabilities: { safe: 0.72, ask: 0.28 },
              confidence: 0.4,
            },
          },
        }),
      },
    );
    assert.equal(result.decision, "force_ask");
  });

  await t.test("API failure", async () => {
    const result = await evaluateHook(
      { toolCall: { name: "run_command", args: { CommandLine: "git status" } } },
      {
        apiKey: "test",
        recentUserRequestsImpl: async () => [],
        fetchImpl: async () => response({ error: "unavailable" }, 503),
      },
    );
    assert.equal(result.decision, "force_ask");
  });
});

test("invalid API answers are rejected", () => {
  assert.throws(() => parseSafetyAnswer({ answers: { safety: { type: "choice", choice: "safe" } } }));
});

test("secrets are redacted before classification", () => {
  const bearer = ["abcdefgh", "ijklmnop"].join("");
  const apiKey = ["topsecret", "value"].join("");
  const value = redact({ authorization: `Bearer ${bearer}`, api_key: apiKey });
  assert.ok(!value.includes(bearer));
  assert.ok(!value.includes(apiKey));
  assert.match(value, /REDACTED/);
});

test("CLI emits a valid fail-closed decision for malformed input", () => {
  const output = execFileSync(process.execPath, ["src/hook.mjs"], {
    cwd: new URL("..", import.meta.url),
    input: "not json",
    encoding: "utf8",
  });
  assert.equal(JSON.parse(output).decision, "force_ask");
});
