import { InMemoryWebStorage, UserManager, WebStorageStateStore } from "oidc-client-ts";
import type { AuthConfig } from "./api";

let manager: UserManager | null = null;
let callback: Promise<string> | null = null;

function getManager(config: AuthConfig): UserManager {
  manager ??= new UserManager({
    authority: config.oidc_authority,
    client_id: config.oidc_client_id,
    redirect_uri: window.location.origin + config.oidc_redirect_path,
    post_logout_redirect_uri: window.location.origin + "/",
    response_type: "code", // oidc-client-ts adds PKCE S256 to every code request
    automaticSilentRenew: true,
    // The user and its tokens live in memory only. Only the PKCE verifier and state
    // go to sessionStorage, because they must survive the redirect round trip
    // (the library default for that is localStorage).
    userStore: new WebStorageStateStore({ store: new InMemoryWebStorage() }),
    stateStore: new WebStorageStateStore({ store: window.sessionStorage }),
  });
  return manager;
}

export function startLogin(config: AuthConfig): Promise<void> {
  return getManager(config).signinRedirect();
}

export function completeLogin(config: AuthConfig): Promise<string> {
  // The PKCE code is single use: React StrictMode runs effects twice, so share one exchange.
  callback ??= getManager(config)
    .signinCallback()
    .then((user) => {
      if (!user) throw new Error("No user from sign-in callback");
      return user.access_token;
    });
  return callback;
}

export async function getCurrentToken(config: AuthConfig): Promise<string | null> {
  const user = await getManager(config).getUser();
  return user && !user.expired ? user.access_token : null;
}

export function subscribeTokenEvents(
  config: AuthConfig,
  onToken: (token: string) => void,
  onExpired: () => void,
): () => void {
  const events = getManager(config).events;
  const unsubscribe = [
    events.addUserLoaded((user) => onToken(user.access_token)),
    events.addSilentRenewError(onExpired),
    events.addAccessTokenExpired(onExpired),
  ];
  return () => unsubscribe.forEach((off) => off());
}

export function signout(config: AuthConfig): Promise<void> {
  return getManager(config).signoutRedirect();
}
