/**
 * Shared code between client and server
 * Useful to share types between client and server
 * and/or small pure JS functions that can be used on both client and server
 */

/**
 * Example response type for /api/demo
 */
export interface DemoResponse {
  message: string;
}

/** Optional descriptive diagnostics. These never determine the primary ranking. */
export interface SurveySignals {
  dependency: {
    level: "limited" | "weak" | "moderate" | "strong";
    message: string;
    score: number | null;
    rows_used: number;
    columns_used: number;
  };
  auto_rpr: {
    available: boolean;
    message: string;
    groups: number;
    items: number;
    resamples: number;
    scored_rows: number;
  };
  straightlining: {
    available: boolean;
    items: number;
    flagged_rows: number;
    message: string;
  };
  timing?: {
    column: string;
    valid_rows: number;
    median_seconds: number | null;
    message: string;
  };
}
