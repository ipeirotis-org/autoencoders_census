// Run from frontend with node --import tsx --test client/components/ResearchBenchmarks.test.tsx
import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { ResearchBenchmarks } from "./ResearchBenchmarks";

const html = renderToStaticMarkup(<ResearchBenchmarks />);

test("each benchmark uses all scored participants and preserves the model order", () => {
  const rows = [...html.matchAll(/<tr>(.*?)<\/tr>/g)].map((row) =>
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
    "https://doi.org/10.3758/s13428-024-02484-3",
    "https://polybox.ethz.ch/index.php/s/88QNfcknKt9JHQm",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC8725053/",
    "https://osf.io/mct37/",
  ]);
});
