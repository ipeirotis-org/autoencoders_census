/**
 * useCurrentUser - React Query hook that exposes who is using the site:
 * the signed-in account (or null) and whether this browser has guest
 * analyses, plus helpers to refresh after signing in or out.
 *
 * Nothing on the site requires an account, so `user === null` is the normal
 * state and never a reason to block a page. Components use it to decide
 * what to offer ("Sign in to keep this"), not what to allow.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getSession, type SessionInfo, type User } from "@/utils/auth";

export const CURRENT_USER_QUERY_KEY = ["currentUser"] as const;

export function useCurrentUser() {
  const queryClient = useQueryClient();

  const query = useQuery<SessionInfo>({
    queryKey: CURRENT_USER_QUERY_KEY,
    queryFn: getSession,
    retry: 1,
    // Auth state rarely changes mid-session; refetch on window focus to
    // catch sign-ins and sign-outs in other tabs.
    staleTime: 5 * 60 * 1000,
    refetchOnWindowFocus: true,
  });

  /** Re-read the session from the server. */
  const refresh = () => {
    return queryClient.invalidateQueries({ queryKey: CURRENT_USER_QUERY_KEY });
  };

  /**
   * Set the cached user right after signing in or out, so the header and
   * the "your analyses" list update without waiting for a round trip.
   * Lists that depend on who is asking are refetched.
   */
  const setUser = (user: User | null) => {
    // Signing in moves guest analyses into the account and signing out
    // starts a fresh anonymous session, so either way no guest work remains.
    queryClient.setQueryData<SessionInfo>(CURRENT_USER_QUERY_KEY, { user, guest: false });
    queryClient.invalidateQueries({ queryKey: ["jobs"] });
    queryClient.invalidateQueries({ queryKey: ["jobStatus"] });
  };

  return {
    user: query.data?.user ?? null,
    isGuest: query.data?.guest ?? false,
    isLoading: query.isLoading,
    isError: query.isError,
    error: query.error,
    refresh,
    setUser,
  };
}
