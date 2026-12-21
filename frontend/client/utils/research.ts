/** Public papers in reverse chronological order. Used by the benchmark and the site footer. */
export const authors = "Ilias Triantafyllopoulos and Panos Ipeirotis";

export const publications = [
  {
    label: "arXiv 2026",
    title: "Learning to Pay Attention: Unsupervised Modeling of Attentive and Inattentive Respondents in Survey Data",
    reference: "arXiv:2603.02427v1 · Tables 5–7",
    url: "https://arxiv.org/abs/2603.02427",
  },
  {
    label: "ICIS 2025",
    title: "Can Autoencoders Replace Attention Checks to Detect Inattentive Survey Respondents?",
    reference: "ICIS 2025 Proceedings, 11 · Table 5",
    url: "https://aisel.aisnet.org/icis2025/is_researchmethods/is_researchmethods/11/",
  },
] as const;

// Detection AUC, in the order of arXiv v1 Tables 5–7. ICIS Table 5 reports
// a separate autoencoder run. Multi-check rows use Union and all conditions.
// Sample sizes are from Table 1. Keep these distinct from the demo fits.
export const surveys = [
  {
    topic: "High school health behaviors", source: "Robinson-Cimpian (2014)",
    respondents: 14765, flagged: 230, tree: 0.75, trimmed: 0.74, standard: 0.71, linear: 0.51, icis: 0.74,
  },
  {
    topic: "COVID-19 news headlines", source: "Pennycook et al. (2020)",
    respondents: 853, flagged: 686, tree: 0.53, trimmed: 0.53, standard: 0.53, linear: 0.55, icis: 0.61,
  },
  {
    topic: "Political attitudes", source: "Alvarez et al. (2019)",
    respondents: 2725, flagged: 975, tree: 0.80, trimmed: 0.77, standard: 0.80, linear: 0.58, icis: 0.79,
  },
  {
    topic: "Personality traits", source: "Uhalt (2020)",
    respondents: 308, flagged: 6, tree: 0.88, trimmed: 0.82, standard: 0.67, linear: 0.60, icis: 0.70,
  },
  {
    topic: "Moral foundations", source: "O’Grady et al. (2019)",
    respondents: 355, flagged: 20, tree: 0.76, trimmed: 0.55, standard: 0.55, linear: 0.63, icis: 0.63,
  },
  {
    topic: "Survey response quality", source: "Buchanan & Scofield (2018)",
    respondents: 1038, flagged: 59, tree: 0.65, trimmed: 0.72, standard: 0.61, linear: 0.51, icis: 0.60,
  },
  {
    topic: "Working on MTurk", source: "Moss et al. (2023)",
    respondents: 2277, flagged: 248, tree: 0.57, trimmed: 0.59, standard: 0.54, linear: 0.53, icis: 0.54,
  },
  {
    topic: "Changes in public opinion", source: "Mastroianni & Dana (2022)",
    respondents: 1036, flagged: 60, tree: 0.61, trimmed: 0.68, standard: 0.66, linear: 0.52, icis: 0.65,
  },
  {
    topic: "Prison release during COVID-19", source: "Ivanov et al. (2021)",
    respondents: 860, flagged: 173, tree: 0.74, trimmed: 0.70, standard: 0.65, linear: 0.50, icis: 0.64,
  },
] as const;
