import type { surveys } from "./research";

// Only native-direction AUCs from the public survey reanalysis.
// ResearchBenchmarks.test.tsx verifies every entry against the source JSON.
export const replicationMethods = {
  tree: "Chow-Liu", trimmed: "Trimmed AE", mahal: "Ridge MD", pca: "PCA",
  mca: "MCA", irv: "IRV", pt: "Person-total", eo: "Even-odd",
} as const;

export type Method = keyof typeof replicationMethods;
type Replication = {
  n: number;
  scores: Record<Method, number | null>;
  scored?: Partial<Record<Method, number>>;
};

export const replications: Record<(typeof surveys)[number]["id"], Replication> = {
  kann2018: {
    n: 14765, scored: { eo: 14744 },
    scores: { tree: 0.7328, trimmed: 0.6856, mahal: 0.752, pca: 0.7207, mca: 0.759, irv: 0.3375, pt: 0.6546, eo: 0.5801 },
  },
  pennycook2020: {
    n: 212,
    scores: { tree: 0.5872, trimmed: 0.5219, mahal: 0.525, pca: 0.5516, mca: 0.5376, irv: 0.4828, pt: 0.5457, eo: 0.4496 },
  },
  alvarez2019: {
    n: 2725,
    scores: { tree: 0.827, trimmed: 0.7784, mahal: 0.731, pca: 0.7653, mca: 0.7229, irv: 0.2367, pt: 0.3812, eo: 0.4909 },
  },
  uhalt2020: {
    n: 308,
    scores: { tree: 0.872, trimmed: 0.8091, mahal: 0.8758, pca: 0.7986, mca: 0.8836, irv: 0.8107, pt: 0.9255, eo: 0.8885 },
  },
  ogrady2019: {
    n: 355,
    scores: { tree: 0.7651, trimmed: 0.6593, mahal: 0.8584, pca: 0.6621, mca: 0.854, irv: 0.5704, pt: 0.774, eo: 0.5085 },
  },
  buchanan2018: {
    n: 1038, scored: { pt: 1031, eo: 1030 },
    scores: { tree: 0.6518, trimmed: 0.7038, mahal: 0.742, pca: 0.6995, mca: 0.7036, irv: 0.5035, pt: 0.6491, eo: 0.4579 },
  },
  moss2023: {
    n: 2277,
    scores: { tree: 0.7648, trimmed: 0.7298, mahal: 0.7513, pca: 0.705, mca: 0.7219, irv: null, pt: null, eo: null },
  },
  mastroianni2022: {
    n: 1003, scored: { pt: 802 },
    scores: { tree: 0.6836, trimmed: 0.6275, mahal: 0.6985, pca: 0.6484, mca: 0.7272, irv: 0.6057, pt: 0.7144, eo: null },
  },
  ivanov2021: {
    n: 860,
    scores: { tree: 0.7316, trimmed: 0.6601, mahal: 0.6673, pca: 0.6152, mca: 0.6004, irv: 0.6346, pt: 0.6293, eo: 0.3801 },
  },
};
