// Run from frontend with node --import tsx --test client/components/ResearchBenchmarks.test.tsx
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { ResearchBenchmarks, SurveyResults } from "./ResearchBenchmarks";
import { ExperimentTable } from "./ExperimentBenchmarks";
import { replications } from "@/utils/replications";
import { experimentScores } from "@/utils/experimentScores";
import { surveys } from "@/utils/research";

const html = renderToStaticMarkup(<ResearchBenchmarks />);
const [paper, experiments] = [...html.matchAll(/<table\b[^>]*>(.*?)<\/table>/gs)].map((m) => m[1]);
const comparison = renderToStaticMarkup(<SurveyResults expanded />);
const headers = (markup: string) =>
  [...markup.matchAll(/<th scope="col"[^>]*>([^<]+)/g)].map((m) => m[1].trim());
const rows = (markup: string) => [...markup.matchAll(/<tr [^>]*><th scope="row"[^>]*>(.*?)<\/tr>/gs)]
  .map((row) => [...row[1].matchAll(/<td [^>]*>(.*?)<\/td>/gs)]
    .map((m) => m[1].replace(/<[^>]*>/g, "").replace(/[,\s]/g, "")));

test("default table shows only the two requested arXiv models on the original nine samples", () => {
  assert.deepEqual(headers(paper), ["Survey", "Flagged / Total", "Chow-Liu", "Trimmed AE"]);
  assert.doesNotMatch(paper + comparison + experiments, /ICIS|Standard AE|Linear AE/);
  assert.deepEqual(rows(paper), [
    ["230/14765", "0.75", "0.74"],
    ["686/853", "0.53", "0.53"],
    ["975/2725", "0.80", "0.77"],
    ["6/308", "0.88", "0.82"],
    ["20/355", "0.76", "0.55"],
    ["59/1038", "0.65", "0.72"],
    ["248/2277", "0.57", "0.59"],
    ["60/1036", "0.61", "0.68"],
    ["173/860", "0.74", "0.70"],
  ]);
});

test("both citations and the external datasets remain visible", () => {
  const visible = html.replace(/<details\b.*?<\/details>/gs, "");
  assert.match(visible, /Ilias Triantafyllopoulos and Panos Ipeirotis/);
  assert.match(visible, /Learning to Pay Attention/);
  assert.match(visible, /Can Autoencoders Replace Attention Checks/);
  assert.match(visible, /Compare 8 methods/);
  assert.match(visible, /Show all 23 methods/);
  assert.ok(visible.indexOf("ICIS 2025 Proceedings") < visible.indexOf("Big Five"));
  const links = [...new Set([...html.matchAll(/href="([^"]+)"/g)].map((link) => link[1]))];
  assert.deepEqual(links, [
    "https://arxiv.org/abs/2603.02427",
    "https://aisel.aisnet.org/icis2025/is_researchmethods/is_researchmethods/11/",
    "https://doi.org/10.3758/s13428-024-02484-3",
    "https://polybox.ethz.ch/index.php/s/88QNfcknKt9JHQm",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC8725053/",
    "https://osf.io/mct37/",
  ]);
});

test("the eight-method view uses the replication sample, original score direction and available counts", () => {
  assert.deepEqual(headers(comparison), ["Survey", "Total", "Chow-Liu", "Trimmed AE", "Ridge MD", "PCA", "MCA", "IRV", "Person-total", "Even-odd"]);
  assert.match(comparison, /primary check/);
  const source = new URL("../../../scripts/misq_revision/results/snap_revision_results.json", import.meta.url);
  const data = JSON.parse(readFileSync(source, "utf8"));
  const rendered = rows(comparison);
  assert.equal(rendered.length, 9);
  surveys.forEach(({ id }, i) => {
    const a = data.ablation_2x2.per_dataset[id];
    const f = data.full_feature_baselines.per_dataset[id];
    const b = data.pc1_sign_alignment.per_dataset[id];
    assert.equal(a.N, f.N);
    const { n, scores, scored } = replications[id];
    assert.equal(n, a.N);
    assert.deepEqual(scores, {
      tree: a.CL_native, trimmed: a.AE_85_med_native, mahal: f.MD_1hot_ridge_native,
      pca: f.PCA_1hot_k5_native, mca: f.MCA_k5_native, irv: b?.IRV_native ?? null,
      pt: b?.PT_raw_native ?? null, eo: b?.n_valid_EO >= 100 ? b.EO_raw_native : null,
    });
    assert.equal(scored?.pt, b?.n_valid_PT < n ? b.n_valid_PT : undefined);
    assert.equal(scored?.eo, b?.n_valid_EO >= 100 && b.n_valid_EO < n ? b.n_valid_EO : undefined);
    assert.equal(rendered[i][0], String(n));
  });
  assert.deepEqual(rendered[6].slice(-3), ["—", "—", "—"]);
  assert.deepEqual(rendered[7].slice(-2), ["0.714n=802", "—"]);
});

test("all five experiments use the appropriate denominators and every available score exactly once", () => {
  const samples = [481, 300, 605, 450, 700];
  const matched = renderToStaticMarkup(<ExperimentTable matched showAll />);
  const available = renderToStaticMarkup(<ExperimentTable matched={false} showAll />);
  const commonRows = rows(matched);
  const fullRows = rows(available);
  assert.equal(fullRows.length, 23);
  assert.deepEqual(rows(experiments), fullRows.slice(0, 9));
  assert.deepEqual(fullRows[0], ["0.832", "0.863", "0.570", "0.588", "0.523"]);
  assert.deepEqual(fullRows[1], ["0.722", "0.784", "0.528", "0.512", "0.486"]);
  assert.deepEqual(commonRows[0], ["0.872", "0.885", "0.584", "0.596", "0.522"]);
  assert.equal(fullRows[5][0], "0.914n=467");
  assert.equal(fullRows[5][2], "—");
  assert.doesNotMatch(matched, />n=/);
  samples.forEach((n, i) => {
    const { cases, commonCases, commonN, scores } = experimentScores[n];
    assert.deepEqual([cases, commonCases, commonN], [
      [240, 226, 467], [60, 58, 297], [244, 237, 596], [90, 88, 446], [339, 333, 692],
    ][i]);
    assert.ok(available.includes(cases + " / " + n));
    assert.ok(matched.includes(commonCases + " / " + commonN));
    const expected = Object.values(scores).map(([auc, count, common]) => {
      assert.ok(0 <= auc && auc <= 1 && 0 <= common && common <= 1);
      assert.ok(commonN <= count && count <= n);
      return [auc.toFixed(3) + (count < n ? "n=" + count : ""), common.toFixed(3)];
    });
    const actual = fullRows.map((row, j) => [row[i], commonRows[j][i]]).filter(([score]) => score !== "—");
    assert.deepEqual(actual.sort(), expected.sort());
  });
});
