// Run from frontend with node --import tsx --test client/components/__tests__/SurveySignals.test.tsx
import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import type { SurveySignals } from "@shared/api";
import { uploadCsv } from "@/utils/api";
import { OutlierTable } from "../results/OutlierTable";
import { SurveySignalsPanel } from "../results/SurveySignalsPanel";

test("only a selected time header reaches start-job and its whitespace is preserved", async (t) => {
  const starts: Record<string, string>[] = [];
  t.mock.method(globalThis, "fetch", async (url: string, options: RequestInit) => {
    if (url.endsWith("/upload-url")) {
      assert.deepEqual(JSON.parse(String(options.body)), { filename: "items.csv", contentType: "text/csv" });
      return Response.json({ jobId: "abc", gcsFileName: "abc.csv", url: "signed-url" });
    }
    if (url.endsWith("/start-job")) starts.push(JSON.parse(String(options.body)));
    return new Response();
  });
  const file = new File(["q, time \n1,12"], "items.csv", { type: "text/csv" });
  await uploadCsv(file, undefined, "chow_liu");
  await uploadCsv(file, undefined, "chow_liu", " time ");
  await uploadCsv(file, "auto", "autoencoder", " time ");
  assert.ok(!("responseTimeColumn" in starts[0]));
  assert.equal(starts[1].responseTimeColumn, " time ");
  assert.ok(!("modelPreset" in starts[1]));
  assert.equal(starts[2].responseTimeColumn, " time ");
  assert.equal(starts[2].modelPreset, "auto");
});

const signals: SurveySignals = {
  dependency: { level: "weak", score: 0, rows_used: 100, columns_used: 20, message: "Use caution." },
  auto_rpr: { available: true, groups: 3, items: 18, resamples: 32, scored_rows: 92, message: "" },
  straightlining: { available: true, items: 20, flagged_rows: 1, message: "" },
  timing: { column: "duration", valid_rows: 80, median_seconds: 55, message: "" },
};

test("survey context distinguishes weak relationships and independent review cues", () => {
  const html = renderToStaticMarkup(<SurveySignalsPanel signals={signals} />);
  assert.match(html, /Weak relationships/);
  assert.match(html, /Use caution/);
  assert.match(html, /Auto-RPR \(experimental\)/);
  assert.match(html, /Lower values mean less consistent answers/);
  assert.match(html, /1 row has the same answer/);
  assert.match(html, /median of 55 seconds/);
  assert.match(html, /Lower percentiles mean faster/);
});

test("unavailable diagnostics explain why and legacy jobs omit the panel", () => {
  assert.equal(renderToStaticMarkup(<SurveySignalsPanel />), "");
  const html = renderToStaticMarkup(<SurveySignalsPanel signals={{
    dependency: { ...signals.dependency, level: "limited", score: null },
    auto_rpr: { ...signals.auto_rpr, available: false, message: "Too few groups." },
    straightlining: { ...signals.straightlining, available: false, message: "Too few items." },
  }} />);
  assert.match(html, /Limited data/);
  assert.match(html, /Too few groups/);
  assert.match(html, /Too few items/);
  assert.doesNotMatch(html, /Response time|NaN|undefined/);
});

test("row cues preserve score order, zeroes and legacy flat survey columns", () => {
  const html = renderToStaticMarkup(<OutlierTable initiallyOpen={0} outliers={[
    { data: {}, row: 10, reconstruction_error: 1.9, auto_rpr: 0, response_seconds: 8, time_percentile: 0 },
    { data: {}, row: 2, reconstruction_error: 1.2, straightlined: true, auto_rpr: null, response_seconds: null },
    { reconstruction_error: 0.5, straightlined: true, auto_rpr: -1, response_seconds: 42 },
  ]} />);
  assert.match(html, /Row 10.*Auto-RPR 0\.00.*8 s \(percentile 0\).*1\.900.*Row 2.*Straightlining.*1\.200/);
  assert.equal(html.match(/Additional review cues/g)?.length, 2);
  assert.doesNotMatch(html, /NaN|null|undefined|42 s|Auto-RPR -1/);
});
