/**
 * Pre-processed sample analyses.
 *
 * These are static JSON files under /samples/, written by
 * `scripts/samples/build_samples.py` and shipped with the SPA. They need no
 * API call, no session and no cloud resources, so a first-time visitor can
 * see real output immediately.
 */

export interface SampleCatalogEntry {
  id: string;
  title: string;
  topic: string;
  population: string;
  citation: string;
  license: string | null;
  rows: number;
  columns: number;
  auc: number | null;
  baseRate: number;
  topRows: number;
  topRowsFlagged: number;
}

export interface SampleContribution {
  column: string;
  percentage: number;
  /** The respondent's answer to this question. */
  value?: string;
  /** Share of all respondents who gave the same answer (0..1). */
  share?: number;
}

export interface SampleOutlier {
  rank: number;
  /** 1-based data row in the source file. */
  row: number;
  reconstruction_error: number;
  flagged_by_check: boolean;
  contributions: SampleContribution[];
}

export interface SampleValidation {
  /** Plain-language description of the reference label. */
  check: string;
  flagged: number;
  baseRate: number;
  auc: number | null;
  precisionAt: Array<{ k: number; flagged: number; precision: number; lift: number | null }>;
  captured: Array<{ fraction: number; respondents: number; flagged: number; share: number | null }>;
  deciles: Array<{ decile: number; respondents: number; rate: number | null }>;
}

export interface Sample {
  id: string;
  title: string;
  topic: string;
  population: string;
  citation: string;
  reference: string;
  doi: string;
  sourceLabel: string;
  sourceUrl: string;
  license: string | null;
  licenseUrl: string | null;
  note: string;
  modelType: string;
  stats: {
    total_rows: number;
    analyzed_columns: number;
    columns: Array<{ name: string; unique_values: number }>;
  };
  validation: SampleValidation;
  outliers: SampleOutlier[];
}

const SAMPLE_ID = /^[a-z0-9][a-z0-9-]{0,63}$/;

function sampleUrl(file: string): string {
  // Served by the same host as the SPA (not the API host), so respect
  // Vite's base path rather than VITE_API_BASE_URL.
  return `${import.meta.env.BASE_URL}samples/${file}`;
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  // The production server answers unknown paths with index.html (SPA
  // fallback), so a missing file can come back as 200 text/html.
  const type = res.headers.get("content-type") || "";
  if (!res.ok || !type.includes("json")) {
    throw new Error("not found");
  }
  return (await res.json()) as T;
}

/** The gallery on the landing page. Empty when no samples are deployed. */
export async function fetchSampleCatalog(): Promise<SampleCatalogEntry[]> {
  try {
    const data = await getJson<{ samples?: SampleCatalogEntry[] }>(sampleUrl("index.json"));
    return Array.isArray(data?.samples) ? data.samples : [];
  } catch {
    return [];
  }
}

export async function fetchSample(id: string): Promise<Sample> {
  if (!SAMPLE_ID.test(id)) {
    throw new Error("not found");
  }
  return getJson<Sample>(sampleUrl(`${id}.json`));
}
