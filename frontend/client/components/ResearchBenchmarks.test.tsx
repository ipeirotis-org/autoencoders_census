// Run from frontend with node --import tsx --test client/components/ResearchBenchmarks.test.tsx
import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { ResearchBenchmarks } from "./ResearchBenchmarks";

const html = renderToStaticMarkup(<ResearchBenchmarks />);

const [paperTable, externalTable] = [...html.matchAll(/<table\b[^>]*>(.*?)<\/table>/gs)].map((m) => m[1]);

test("paper AUCs use one comparable row per survey in the two public articles", () => {
  const headers = [...paperTable.matchAll(/<th scope="col(?:group)?"[^>]*>([^<]+)/g)].map((m) => m[1].trim());
  assert.deepEqual(headers, ["Survey", "Flagged / Total", "arXiv 2026", "ICIS 2025",
    "Chow–Liu", "Trimmed AE", "Standard AE", "Linear AE", "AE"]);
  const rows = [...paperTable.matchAll(/<tr [^>]*><th scope="row"[^>]*>(.*?)<\/tr>/gs)].map((row) => {
    const source = row[1].match(/<span[^>]*>(.*?)<\/span>/)?.[1].replace("&amp;", "&");
    const cells = [...row[1].matchAll(/<td [^>]*>(.*?)<\/td>/gs)].map((m) =>
      m[1].replace(/<span[^>]*>.*?<\/span>/, "").replace(/[,\s]/g, "")
    );
    return [source, ...cells];
  });
  assert.deepEqual(rows, [
    ["Robinson-Cimpian (2014)", "230/14765", "0.75", "0.74", "0.71", "0.51", "0.74"],
    ["Pennycook et al. (2020)", "686/853", "0.53", "0.53", "0.53", "0.55", "0.61"],
    ["Alvarez et al. (2019)", "975/2725", "0.80", "0.77", "0.80", "0.58", "0.79"],
    ["Uhalt (2020)", "6/308", "0.88", "0.82", "0.67", "0.60", "0.70"],
    ["O’Grady et al. (2019)", "20/355", "0.76", "0.55", "0.55", "0.63", "0.63"],
    ["Buchanan & Scofield (2018)", "59/1038", "0.65", "0.72", "0.61", "0.51", "0.60"],
    ["Moss et al. (2023)", "248/2277", "0.57", "0.59", "0.54", "0.53", "0.54"],
    ["Mastroianni & Dana (2022)", "60/1036", "0.61", "0.68", "0.66", "0.52", "0.65"],
    ["Ivanov et al. (2021)", "173/860", "0.74", "0.70", "0.65", "0.50", "0.64"],
  ]);
});

test("visible citations precede the collapsed external comparisons", () => {
  const visible = html.replace(/<details\b.*?<\/details>/gs, "");
  assert.match(visible, /Benchmarks across nine surveys/);
  assert.match(visible, /Ilias Triantafyllopoulos and Panos Ipeirotis/);
  assert.match(visible, /Learning to Pay Attention/);
  assert.match(visible, /Can Autoencoders Replace Attention Checks/);
  assert.doesNotMatch(visible, /rushing|rushed|HEXACO/);
  assert.doesNotMatch(html, /<details[^>]*\bopen/);
  assert.ok(html.indexOf("ICIS 2025 Proceedings") < html.indexOf("Additional experiments"));
});

test("each additional benchmark uses all scored participants and preserves the model order", () => {
  const rows = [...externalTable.matchAll(/<tr>(.*?)<\/tr>/g)].map((row) =>
    [...row[1].matchAll(/<t[hd] [^>]*>([^<]+)/g)].map((cell) => cell[1]),
  );
  assert.deepEqual(rows, [
    ["Survey", "Asked to rush", "Chow-Liu AUC", "Autoencoder AUC"],
    ["Big Five, Study 4", "240 of 481", "0.832", "0.722"],
    ["Big Five, Study 5 subset", "60 of 300", "0.863", "0.784"],
    ["German HEXACO, Study 2", "244 of 605", "0.570", "0.528"],
    ["German HEXACO, concealed rushing", "339 of 700", "0.523", "0.486"],
  ]);
});

test("public benchmarks link only to the original papers and data repositories", () => {
  assert.deepEqual([...html.matchAll(/href="([^"]+)"/g)].map((link) => link[1]), [
    "https://arxiv.org/abs/2603.02427",
    "https://aisel.aisnet.org/icis2025/is_researchmethods/is_researchmethods/11/",
    "https://doi.org/10.3758/s13428-024-02484-3",
    "https://polybox.ethz.ch/index.php/s/88QNfcknKt9JHQm",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC8725053/",
    "https://osf.io/mct37/",
  ]);
});
