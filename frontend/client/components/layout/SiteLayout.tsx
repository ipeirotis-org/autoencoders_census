/**
 * Page chrome shared by every route: brand, a link to the samples, and the
 * account control. Signing in is always optional, so the header offers it
 * and never demands it.
 */

import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useNavigationType } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { useCurrentUser } from "@/hooks/useCurrentUser";
import { logout as logoutRequest } from "@/utils/auth";

/** `/signin?next=<where the visitor is now>` so they land back here. */
export function useSignInHref(): string {
  const location = useLocation();
  const here = `${location.pathname}${location.search}`;
  if (location.pathname === "/signin" || here === "/") return "/signin";
  return `/signin?next=${encodeURIComponent(here)}`;
}

/**
 * A client-side route change keeps the previous page's scroll offset, so a
 * sample opened from the gallery would start halfway down. Start new pages
 * at the top; leave Back/Forward (POP) to the browser's own restoration and
 * hash links to the page that owns the target.
 */
function useScrollToTopOnNavigate(): void {
  const { pathname, hash } = useLocation();
  const navigationType = useNavigationType();
  useEffect(() => {
    if (navigationType === "POP" || hash) return;
    window.scrollTo(0, 0);
  }, [pathname, hash, navigationType]);
}

export function SiteLayout({ children }: { children: ReactNode }) {
  useScrollToTopOnNavigate();
  const { user, setUser } = useCurrentUser();
  const [signingOut, setSigningOut] = useState(false);
  const navigate = useNavigate();
  const signInHref = useSignInHref();

  const handleSignOut = useCallback(async () => {
    setSigningOut(true);
    try {
      await logoutRequest();
    } catch (err) {
      // The session may already be gone; clear local state either way.
      console.error("Sign-out request failed", err);
    } finally {
      setUser(null);
      setSigningOut(false);
      navigate("/");
    }
  }, [navigate, setUser]);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-4 px-4">
          <Link to="/" className="flex items-center gap-2.5" aria-label="Aletheia home">
            <img src="/AutoEncoder_logo_black.png" alt="" className="h-8 w-8 object-contain" />
            <span className="text-lg font-semibold tracking-tight">Aletheia</span>
          </Link>
          <nav className="flex items-center gap-1 text-sm sm:gap-3">
            <Link
              to="/#samples"
              className="rounded-md px-2 py-1.5 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            >
              Samples
            </Link>
            {user ? (
              <>
                <span className="hidden max-w-[16rem] truncate text-slate-600 sm:inline" title={user.email}>
                  {user.email}
                </span>
                <Button variant="outline" size="sm" onClick={handleSignOut} disabled={signingOut}>
                  {signingOut ? "Signing out..." : "Sign out"}
                </Button>
              </>
            ) : (
              <Button asChild variant="outline" size="sm">
                <Link to={signInHref}>Sign in</Link>
              </Button>
            )}
          </nav>
        </div>
      </header>

      <main className="flex-1">{children}</main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-5xl px-4 py-5 text-xs leading-relaxed text-slate-500">
          Uploaded files are deleted after 7 days. Results from uploads made without an account
          stop being available at the same time, and you can delete either sooner from the
          results page. A high score marks a row for review; unusual answers also come from
          people who really are unusual, so look before you exclude anyone.
        </div>
      </footer>
    </div>
  );
}
