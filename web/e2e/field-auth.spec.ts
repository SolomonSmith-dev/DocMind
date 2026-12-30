/**
 * Field-mode auth in the SPA. Every /api/* call and the Keycloak endpoints are
 * mocked with page.route, so no API or Keycloak has to run.
 */
import { expect, Page, test } from "@playwright/test";

const AUTHORITY = "http://localhost:5173/auth/realms/harbor-ridge";
const OIDC = `${AUTHORITY}/protocol/openid-connect`;
const OIDC_TOKEN = "field-access-token";
const FIELD_CONFIG = {
  field_mode: true,
  oidc_authority: AUTHORITY,
  oidc_client_id: "docmind-web",
  oidc_redirect_path: "/oidc/callback",
};
const LOCAL_CONFIG = { ...FIELD_CONFIG, field_mode: false };
const SSO_BUTTON = { name: "Sign in with Harbor Ridge SSO" };

function fakeJwt(claims: object): string {
  const part = (o: object) => Buffer.from(JSON.stringify(o)).toString("base64url");
  return `${part({ alg: "RS256", typ: "JWT" })}.${part(claims)}.sig`;
}

// Stands in for Keycloak: discovery, an authorize endpoint that sends the browser
// straight back with a code, and a token endpoint. Returns the authorize URLs seen.
async function mockFieldBackend(page: Page): Promise<URL[]> {
  const authorizeUrls: URL[] = [];
  await page.route("**/api/auth/config", (route) => route.fulfill({ json: FIELD_CONFIG }));
  await page.route("**/api/me", (route) =>
    route.fulfill({
      json: { sub: "u-1", username: "maya.chen", role: "managers", groups: ["managers"], auth_mode: "oidc" },
    }),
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
      authorizeUrls.push(url);
      const back = new URL(url.searchParams.get("redirect_uri")!);
      back.searchParams.set("code", "test-code");
      back.searchParams.set("state", url.searchParams.get("state")!);
      return route.fulfill({ status: 302, headers: { location: back.href } });
    },
  );
  await page.route(`${OIDC}/token`, (route) =>
    route.fulfill({
      json: {
        access_token: OIDC_TOKEN,
        token_type: "Bearer",
        expires_in: 300,
        refresh_token: "field-refresh-token",
        id_token: fakeJwt({ sub: "u-1" }),
        scope: "openid",
      },
    }),
  );
  return authorizeUrls;
}

test("test_field_mode_shows_sso_button_and_hides_password_and_upload", async ({ page }) => {
  const authorizeUrls = await mockFieldBackend(page);
  await page.goto("/");

  const sso = page.getByRole("button", SSO_BUTTON);
  await expect(sso).toBeVisible();
  await expect(page.locator('input[type="password"]')).toHaveCount(0);
  await expect(page.locator('input[autocomplete="username"]')).toHaveCount(0);

  // Keyboard only: Tab reaches the button and Enter starts the PKCE redirect.
  await page.keyboard.press("Tab");
  await expect(sso).toBeFocused();
  await page.keyboard.press("Enter");

  await expect(page.getByText("Sign out")).toBeVisible();
  expect(new URL(page.url()).pathname).toBe("/");
  expect(authorizeUrls).toHaveLength(1);
  expect(authorizeUrls[0].searchParams.get("code_challenge_method")).toBe("S256");
  expect(authorizeUrls[0].searchParams.get("redirect_uri")).toBe("http://localhost:5173/oidc/callback");
  await expect(page.locator("textarea")).toBeVisible();
  await expect(page.locator('[aria-label="Upload area"]')).toHaveCount(0);
  await expect(page.getByText(/^Documents \(/)).toHaveCount(0);
});

test("test_auth_config_failure_shows_fail_prefix", async ({ page }) => {
  await page.route("**/api/auth/config", (route) => route.fulfill({ status: 500, body: "boom" }));
  await page.goto("/");

  await expect(page.getByRole("alert")).toHaveText(/^FAIL: /);
  await expect(page.locator("input")).toHaveCount(0);
  await expect(page.getByRole("button", SSO_BUTTON)).toHaveCount(0);
});

test("test_field_mode_ignores_stale_session_storage_token", async ({ page }) => {
  await page.addInitScript(() => sessionStorage.setItem("docmind_token", "stale-local-token"));
  await mockFieldBackend(page);
  const askAuth: (string | undefined)[] = [];
  await page.route("**/api/ask", (route) => {
    askAuth.push(route.request().headers()["authorization"]);
    return route.fulfill({
      json: {
        answer: "Forty units.",
        sources: [],
        citations: [],
        model: "mock",
        chunks_used: 1,
        confidence: 0.9,
        low_confidence: false,
        session_id: "s-1",
      },
    });
  });
  const sentStale: string[] = [];
  page.on("request", (req) => {
    if (req.headers()["authorization"]?.includes("stale-local-token")) sentStale.push(req.url());
  });

  await page.goto("/");
  // The stale local token must not count as a signed-in session.
  await expect(page.getByRole("button", SSO_BUTTON)).toBeVisible();
  await expect(page.getByText("Sign out")).toHaveCount(0);

  await page.getByRole("button", SSO_BUTTON).click();
  await expect(page.getByText("Sign out")).toBeVisible();
  await page.fill("textarea", "How many units?");
  await page.click('button:has-text("Ask")');
  await expect(page.getByText("Forty units.")).toBeVisible();

  expect(askAuth).toEqual([`Bearer ${OIDC_TOKEN}`]);
  expect(sentStale).toEqual([]);
  const stored = await page.evaluate(() => ({
    local: JSON.stringify({ ...localStorage }),
    session: JSON.stringify({ ...sessionStorage }),
  }));
  expect(stored.local).toBe("{}");
  expect(stored.session).not.toContain(OIDC_TOKEN);
  expect(stored.session).not.toContain("field-refresh-token");
});

test("test_non_field_mode_preserves_local_login_selectors", async ({ page }) => {
  await page.route("**/api/auth/config", (route) => route.fulfill({ json: LOCAL_CONFIG }));
  await page.route("**/api/auth/token", (route) =>
    route.fulfill({ json: { access_token: "local-token", token_type: "bearer" } }),
  );
  const docsAuth: (string | undefined)[] = [];
  await page.route("**/api/documents", (route) => {
    docsAuth.push(route.request().headers()["authorization"]);
    return route.fulfill({ json: [] });
  });
  await page.goto("/");

  await expect(page.getByRole("button", SSO_BUTTON)).toHaveCount(0);
  await page.fill('input[autocomplete="username"]', "demo");
  await page.fill('input[autocomplete="current-password"]', "demo1234");
  await page.click('button[type="submit"]');
  await expect(page.locator("text=DocMind")).toBeVisible();
  await expect(page.locator("text=Sign out")).toBeVisible();
  await expect(page.locator('[aria-label="Upload area"]')).toBeVisible();
  await expect.poll(() => docsAuth).toContain("Bearer local-token");
  expect(await page.evaluate(() => sessionStorage.getItem("docmind_token"))).toBe("local-token");
});
