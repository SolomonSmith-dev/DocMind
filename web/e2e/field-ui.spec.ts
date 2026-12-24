/**
 * Field-mode screens: Ask (citations, refusal, FAIL: errors) and the managers-only
 * Ingest Report. Every /api/* call and the Keycloak endpoints are mocked with
 * page.route, so no API or Keycloak has to run.
 */
import { expect, Page, test } from "@playwright/test";

const ORIGIN = "http://localhost:5173";
const AUTHORITY = `${ORIGIN}/auth/realms/harbor-ridge`;
const OIDC = `${AUTHORITY}/protocol/openid-connect`;
const FIELD_CONFIG = {
  field_mode: true,
  oidc_authority: AUTHORITY,
  oidc_client_id: "docmind-web",
  oidc_redirect_path: "/oidc/callback",
};
const SSO_BUTTON = { name: "Sign in with Harbor Ridge SSO" };
const ASK_BUTTON = { name: "Ask", exact: true };
const INGEST_TAB = { name: "Ingest Report" };

const COUNTS = (found: number, parsed = found) => ({ found, parsed, ocr: 0, deduped: found - parsed, superseded: 0, failed: 0 });
const REPORT = {
  run_id: "2026-12-20T07:38:05Z",
  totals: { found: 80, parsed: 76, ocr_applied: 10, deduped_skipped: 4, superseded_flagged: 6, failed: 0, chunks_written: 257 },
  by_format: {
    docx: { ...COUNTS(20, 18), superseded: 6 },
    eml: COUNTS(14),
    pdf_scan: { ...COUNTS(10), ocr: 10 },
    pdf_text: COUNTS(23, 22),
    txt: COUNTS(7, 6),
    xlsx: COUNTS(6),
  },
  acl_conflicts: [
    {
      paths: ["finance/rent_increase_schedule_2026.pdf", "leases/rent_increase_schedule_2026.pdf"],
      resolved_groups: ["managers"],
    },
  ],
  failures: [],
};

const CITED = {
  answer: "The 2026 rent increase for unit 4B is 3.1 percent (page 7). The change takes effect on 1 March.",
  // What the search returned. Only page 7 is named in the answer text.
  sources: [
    { page_number: 1, source_filename: "rent_roll_2026.xlsx", text_snippet: "Unit 4B, rent 1,850.00", page_label: "RentRoll:2-11" },
    { page_number: 1, source_filename: "tenant_notice.eml", text_snippet: "The increase starts on 1 March.", page_label: "msg:1" },
    { page_number: 7, source_filename: "lease_unit_4b.pdf", text_snippet: "Rent may rise once each year.", page_label: null },
  ],
  citations: [{ page_number: 7, source_filename: "lease_unit_4b.pdf" }],
  model: "mock-model",
  chunks_used: 3,
  confidence: 0.82,
  low_confidence: false,
  session_id: "s-1",
  refused: false,
};
const REFUSAL = {
  answer: "I cannot answer that from the documents I can read.",
  sources: [],
  citations: [],
  model: "mock-model",
  chunks_used: 0,
  confidence: 0,
  low_confidence: true,
  session_id: "s-1",
  refused: true,
};

function fakeJwt(claims: object): string {
  const part = (o: object) => Buffer.from(JSON.stringify(o)).toString("base64url");
  return `${part({ alg: "RS256", typ: "JWT" })}.${part(claims)}.sig`;
}

// Same stand-in for Keycloak as field-auth.spec.ts, with a role that the test picks.
async function mockFieldBackend(page: Page, role: "managers" | "leasing" = "managers"): Promise<void> {
  await page.route("**/api/auth/config", (route) => route.fulfill({ json: FIELD_CONFIG }));
  await page.route("**/api/me", (route) =>
    route.fulfill({ json: { sub: "u-1", username: "maya.chen", role, groups: [role], auth_mode: "oidc" } }),
  );
  await page.route(`${AUTHORITY}/.well-known/openid-configuration`, (route) =>
    route.fulfill({
      json: {
        issuer: AUTHORITY,
        authorization_endpoint: `${OIDC}/auth`,
        token_endpoint: `${OIDC}/token`,
        end_session_endpoint: `${OIDC}/logout`,
        jwks_uri: `${OIDC}/certs`,
      },
    }),
  );
  await page.route(
    (url) => url.href.startsWith(`${OIDC}/auth?`),
    (route) => {
      const url = new URL(route.request().url());
      const back = new URL(url.searchParams.get("redirect_uri")!);
      back.searchParams.set("code", "test-code");
      back.searchParams.set("state", url.searchParams.get("state")!);
      return route.fulfill({ status: 302, headers: { location: back.href } });
    },
  );
  await page.route(`${OIDC}/token`, (route) =>
    route.fulfill({
      json: {
        access_token: "field-access-token",
        token_type: "Bearer",
        expires_in: 300,
        refresh_token: "field-refresh-token",
        id_token: fakeJwt({ sub: "u-1" }),
        scope: "openid",
      },
    }),
  );
}

async function signIn(page: Page): Promise<void> {
  await page.goto("/");
  await page.getByRole("button", SSO_BUTTON).click();
  await expect(page.getByText("Sign out")).toBeVisible();
}

async function ask(page: Page, question: string): Promise<void> {
  await page.fill("textarea", question);
  await page.getByRole("button", ASK_BUTTON).click();
  await expect(page.getByText("confidence")).toBeVisible();
}

// The computed color that a token gives, in the form that getComputedStyle returns.
function tokenColor(page: Page, token: string): Promise<string> {
  return page.evaluate((value) => {
    const probe = document.body.appendChild(document.createElement("i"));
    probe.style.color = value;
    const color = getComputedStyle(probe).color;
    probe.remove();
    return color;
  }, `var(${token})`);
}

test("test_refusal_renders_neutral_without_red_or_low_badge", async ({ page }) => {
  await mockFieldBackend(page);
  let reply: object = { ...CITED, confidence: 0.2, low_confidence: true };
  await page.route("**/api/ask", (route) => route.fulfill({ json: reply }));
  await signIn(page);
  const kola = await tokenColor(page, "--pigment-kola");
  const accent = await tokenColor(page, "--accent");

  // A low-confidence answer is the one place that the (low) mark and kola ink may show.
  await ask(page, "What is the rent increase?");
  await expect(page.getByText("(low)")).toBeVisible();
  expect(await page.getByText("confidence").evaluate((el) => getComputedStyle(el).color)).toBe(kola);

  reply = REFUSAL;
  await ask(page, "What is Devon's salary?");
  await expect(page.getByText(REFUSAL.answer)).toBeVisible();
  await expect(page.getByText("(low)")).toHaveCount(0);
  await expect(page.getByText(/^Sources/)).toHaveCount(0);
  await expect(page.getByText("Cited pages")).toHaveCount(0);
  await expect(page.getByRole("button", { name: /^\[\d\]/ })).toHaveCount(0);

  const box = page.getByText(REFUSAL.answer).locator("xpath=..");
  expect(await box.evaluate((el) => getComputedStyle(el).backgroundColor)).toBe(await tokenColor(page, "--surface-2"));
  const text2 = await tokenColor(page, "--text-2");
  expect(await page.getByText(REFUSAL.answer).evaluate((el) => getComputedStyle(el).color)).toBe(text2);
  const inks = await box.evaluate((el) => [el, ...Array.from(el.querySelectorAll("*"))].map((n) => getComputedStyle(n).color));
  expect(inks).not.toContain(kola);
  expect(inks).not.toContain(accent);
});

test("test_cited_pages_and_collapsible_sources_are_separate", async ({ page }) => {
  await mockFieldBackend(page);
  await page.route("**/api/ask", (route) => route.fulfill({ json: CITED }));
  await signIn(page);
  await ask(page, "What is the rent increase?");

  // Cited pages: only what the answer text names, above the answer.
  await expect(page.getByText("Cited pages")).toBeVisible();
  const cited = page.getByRole("list", { name: "Cited pages list" }).getByRole("listitem");
  await expect(cited).toHaveCount(1);
  await expect(cited).toHaveText("lease_unit_4b.pdf p.7");

  // Sources: closed at first, a separate list of everything the search returned.
  const toggle = page.getByText("Sources (3)");
  await expect(toggle).toBeVisible();
  const cards = page.getByRole("button", { name: /^\[\d\]/ });
  await expect(cards).toHaveCount(0);
  await toggle.click();
  await expect(cards).toHaveCount(3);
  await expect(cards.nth(0)).toContainText("RentRoll:2-11");
  await expect(cards.nth(1)).toContainText("msg:1");
  await expect(cards.nth(2)).toContainText("p.7");
  await expect(page.getByText("p.RentRoll:2-11")).toHaveCount(0);
  await expect(page.getByText("p.msg:1")).toHaveCount(0);
  await toggle.click();
  await expect(cards).toHaveCount(0);

  // The role chip and the Cited pages sit above the answer text.
  const answerTop = (await page.getByText(CITED.answer).boundingBox())!.y;
  expect((await page.getByText("managers", { exact: true }).boundingBox())!.y).toBeLessThan(answerTop);
  expect((await cited.boundingBox())!.y).toBeLessThan(answerTop);
});

test("test_an_answer_that_names_no_page_shows_sources_and_no_cited_pages", async ({ page }) => {
  await mockFieldBackend(page);
  await page.route("**/api/ask", (route) =>
    route.fulfill({ json: { ...CITED, answer: "The rent rises once each year.", citations: [] } }),
  );
  await signIn(page);
  await ask(page, "What is the rent increase?");
  await expect(page.getByText("Cited pages")).toHaveCount(0);
  await expect(page.getByText("Sources (3)")).toBeVisible();
});

test("test_ingest_report_tab_visible_for_managers_and_hidden_for_leasing", async ({ page, browser }) => {
  await mockFieldBackend(page, "managers");
  // Counts that differ from the real report prove that the grid reads them at run time.
  const report = {
    ...REPORT,
    by_format: {
      ...REPORT.by_format,
      pdf_text: COUNTS(31), pdf_scan: COUNTS(9), docx: COUNTS(17), eml: COUNTS(5), xlsx: COUNTS(12), txt: COUNTS(3),
    },
  };
  await page.route("**/api/field/ingest-report", (route) => route.fulfill({ json: report }));
  await signIn(page);

  await page.getByRole("tab", INGEST_TAB).click();
  const strips = page.locator(".gb-strip");
  await expect(strips).toHaveCount(2);
  await expect(strips.nth(0)).toHaveAttribute("style", /--cols: 31fr 9fr 17fr/);
  await expect(strips.nth(1)).toHaveAttribute("style", /--cols: 5fr 12fr 3fr/);
  await expect(page.locator(".gb-strips")).toHaveAttribute("style", /--rows: 57fr 20fr/);
  const widths = await strips.nth(0).locator(".block").evaluateAll((els) => els.map((el) => el.getBoundingClientRect().width));
  expect(widths[0]).toBeGreaterThan(widths[2]);
  expect(widths[2]).toBeGreaterThan(widths[1]);
  for (const grid of await page.locator(".gb-strips, .gb-strip").all()) {
    await expect(grid).toHaveAttribute("title", "Layout adapted from Gee's Bend quilt block geometry");
  }
  await expect(page.getByText("0 failures", { exact: true })).toBeVisible();
  await expect(page.getByText("0 conflicts", { exact: true })).toHaveCount(0);
  await expect(page.getByText("finance/rent_increase_schedule_2026.pdf", { exact: false })).toBeVisible();

  // A missing report is a plain box with text, never a blank screen.
  await page.route("**/api/field/ingest-report", (route) => route.fulfill({ status: 404, json: { detail: "No ingest report found" } }));
  await page.getByRole("tab", { name: "Ask", exact: true }).click();
  await page.getByRole("tab", INGEST_TAB).click();
  await expect(page.getByText("No ingest report found. Run field-ingest.")).toBeVisible();

  // Leasing sees one tab and never calls the report route.
  const context = await browser.newContext({ baseURL: ORIGIN });
  const leasing = await context.newPage();
  await mockFieldBackend(leasing, "leasing");
  const reportCalls: string[] = [];
  await leasing.route("**/api/field/ingest-report", (route) => {
    reportCalls.push(route.request().url());
    return route.fulfill({ status: 403, json: { detail: "Managers role required" } });
  });
  await signIn(leasing);
  await expect(leasing.getByRole("tab", { name: "Ask", exact: true })).toBeVisible();
  await expect(leasing.getByRole("tab", INGEST_TAB)).toHaveCount(0);
  expect(reportCalls).toEqual([]);
  await context.close();
});

test("test_http_503_displays_fail_prefix_in_kola_red", async ({ page }) => {
  await mockFieldBackend(page);
  await page.route("**/api/ask", (route) => route.fulfill({ status: 503, json: { detail: "Language model unavailable" } }));
  await signIn(page);
  await page.fill("textarea", "What is the rent increase?");
  await page.getByRole("button", ASK_BUTTON).click();

  const alert = page.getByRole("alert");
  await expect(alert).toHaveText("FAIL: Language model unavailable");
  expect(await alert.evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, "--pigment-kola"));
});

const WIDTHS = [390, 768, 1440];
const SCHEMES = ["light", "dark"] as const;

test("test_screens_have_no_overflow_and_no_console_errors", async ({ page }, testInfo) => {
  test.setTimeout(180_000);
  await mockFieldBackend(page);
  await page.route("**/api/field/ingest-report", (route) => route.fulfill({ json: REPORT }));
  let reply: object = CITED;
  await page.route("**/api/ask", (route) => route.fulfill({ json: reply }));

  const consoleErrors: string[] = [];
  const otherOrigin: string[] = [];
  page.on("console", (msg) => msg.type() === "error" && consoleErrors.push(msg.text()));
  page.on("pageerror", (err) => consoleErrors.push(err.message));
  page.on("request", (req) => {
    if (!req.url().startsWith("data:") && new URL(req.url()).origin !== ORIGIN) otherOrigin.push(req.url());
  });
  page.on("requestfailed", (req) => consoleErrors.push(`request failed: ${req.url()}`));

  // One check per screen: no sideways scroll, and every button and tab is 44 px high or more.
  async function checkAndShoot(screen: string, scheme: string, width: number): Promise<void> {
    await page.evaluate(() => document.fonts.ready);
    const sizes = await page.evaluate(() => ({
      scroll: document.documentElement.scrollWidth,
      client: document.documentElement.clientWidth,
    }));
    expect(sizes.scroll, `${screen} ${scheme} ${width}: horizontal overflow`).toBeLessThanOrEqual(sizes.client);
    // The ledger may scroll on its own, but text must not hide in it.
    const ledger = page.getByRole("region", { name: "Ledger by format" });
    if (await ledger.count()) {
      const { scroll, client } = await ledger.evaluate((el) => ({ scroll: el.scrollWidth, client: el.clientWidth }));
      expect(scroll, `${screen} ${scheme} ${width}: ledger scrolls`).toBeLessThanOrEqual(client);
    }
    const heights = await page
      .locator("button:visible, [role=tab]:visible")
      .evaluateAll((els) => els.map((el) => ({ name: el.textContent, h: el.getBoundingClientRect().height })));
    for (const { name, h } of heights) expect(h, `${screen} ${scheme} ${width}: "${name}" is ${h}px high`).toBeGreaterThanOrEqual(44);
    await page.screenshot({ path: testInfo.outputPath(`${screen}_${scheme}_${width}.png`), fullPage: true });
  }

  for (const width of WIDTHS) {
    for (const scheme of SCHEMES) {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: scheme });

      await page.goto("/");
      await expect(page.getByRole("button", SSO_BUTTON)).toBeVisible();
      await checkAndShoot("login", scheme, width);

      reply = CITED;
      await page.getByRole("button", SSO_BUTTON).click();
      await expect(page.getByText("Sign out")).toBeVisible();
      await ask(page, "What is the rent increase for unit 4B?");
      await checkAndShoot("answer", scheme, width);

      reply = REFUSAL;
      await ask(page, "What is the salary of the property manager?");
      await expect(page.getByText(REFUSAL.answer)).toBeVisible();
      await checkAndShoot("refusal", scheme, width);

      await page.getByRole("tab", INGEST_TAB).click();
      await expect(page.getByText("0 failures", { exact: true })).toBeVisible();
      await checkAndShoot("ingest", scheme, width);
    }
  }

  expect(consoleErrors).toEqual([]);
  expect(otherOrigin).toEqual([]);
});
