/**
 * Landing page: upload a CSV and run an analysis without an account, browse
 * the pre-processed samples, and pick up earlier analyses.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { Dropzone } from "@/components/Dropzone";
import { PreviewTable } from "@/components/PreviewTable";
import { SampleGallery } from "@/components/SampleGallery";
import { MyAnalyses } from "@/components/MyAnalyses";
import { PreviewErrorBoundary } from "@/components/error-boundaries/PreviewErrorBoundary";
import { parseCSVFile, type CSVParseResult } from "@/utils/csv-parser";
import {
  uploadCsv,
  fetchModelOptions,
  ApiError,
  type ModelMethodInfo,
  type ModelPresetInfo,
} from "@/utils/api";
import { formatFileSize } from "@/utils/format";
import { useCurrentUser } from "@/hooks/useCurrentUser";
import { cn } from "@/lib/utils";

// Fallback detection methods used when /api/jobs/presets fails (e.g. offline
// dev). Mirrors `frontend/server/utils/modelMethods.ts`.
const FALLBACK_METHODS: ModelMethodInfo[] = [
  {
    id: "chow_liu",
    label: "Chow-Liu Tree",
    description:
      "Closed-form mutual-information tree. Deterministic, zero hyperparameters, and finishes in under a second. Recommended for most surveys.",
  },
  {
    id: "autoencoder",
    label: "Autoencoder (Neural)",
    description:
      "Neural autoencoder with percentile-trimmed categorical cross-entropy. Captures higher-order multivariate interactions; choose a model size preset below.",
  },
];

// Fallback preset list used when the /api/jobs/presets fetch fails (e.g.
// offline dev). Mirrors the canonical list in
// `frontend/server/utils/modelPresets.ts` so the dropdown still renders.
const FALLBACK_PRESETS: ModelPresetInfo[] = [
  { id: "auto", label: "Auto", description: "Pick a preset automatically." },
  { id: "small", label: "Small", description: "Compact 1-layer model." },
  { id: "medium", label: "Medium", description: "Balanced 2-layer model." },
  { id: "large", label: "Large", description: "Higher-capacity 3-layer model." },
];

const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

// Match validateStartJob. Keep surrounding spaces in the selected header.
function isTimeHeader(name: string) {
  return name.trim().length > 0 && /^[\p{L}\p{M}\p{N}\p{P}\p{S} ]{1,256}$/u.test(name);
}

const STEPS = [
  {
    title: "Upload a CSV",
    body: "One row per respondent, one column per question. Columns with 2 to 9 distinct answers are analyzed; IDs, free text and other high-cardinality columns are set aside automatically.",
  },
  {
    title: "The model learns what typical looks like",
    body: "It learns which answers tend to go together across your whole sample. Nothing is labelled in advance and no attention-check questions are needed.",
  },
  {
    title: "Review the rows that don't fit",
    body: "Every respondent gets a score. You see the highest-scoring rows, the answers that made each one stand out, and can download the list as a CSV.",
  },
];

/** Friendly text for a failed upload, by HTTP status. */
function describeUploadError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429) {
      return "Too many uploads from this browser or network in a short time. Wait a few minutes and try again.";
    }
    if (err.status === 401) {
      return "Your browser did not keep the session cookie this site uses to tie the upload to you. Allow cookies for this site and try again.";
    }
    if (err.status === 413) {
      return "That file is larger than 100 MB.";
    }
    return err.message;
  }
  return err instanceof Error ? err.message : "The upload failed. Try again.";
}

export default function Index() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<CSVParseResult | null>(null);
  const previewRequest = useRef(0);
  const [responseTimeColumn, setResponseTimeColumn] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Detection method selector ('chow_liu' or 'autoencoder') plus autoencoder
  // size preset dropdown (TASKS.md 3.2). Both lists hydrate from
  // /api/jobs/presets with local fallbacks.
  const [methods, setMethods] = useState<ModelMethodInfo[]>(FALLBACK_METHODS);
  const [selectedMethod, setSelectedMethod] = useState<string>("chow_liu");
  const [presets, setPresets] = useState<ModelPresetInfo[]>(FALLBACK_PRESETS);
  const [selectedPreset, setSelectedPreset] = useState<string>("auto");
  const navigate = useNavigate();
  const { user } = useCurrentUser();
  const location = useLocation();
  const queryClient = useQueryClient();

  // Fetch detection methods and model presets once on mount without blocking
  // rendering (FALLBACK_METHODS / FALLBACK_PRESETS render immediately).
  useEffect(() => {
    let cancelled = false;
    fetchModelOptions().then(({ presets: fetchedPresets, methods: fetchedMethods }) => {
      if (cancelled) return;
      if (fetchedPresets.length > 0) setPresets(fetchedPresets);
      if (fetchedMethods.length > 0) setMethods(fetchedMethods);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Scroll to samples, benchmarks or papers after the home page renders.
  useEffect(() => {
    if (!location.hash) return;
    const id = location.hash.slice(1);
    let attempts = 0;
    const timer = window.setInterval(() => {
      const target = document.getElementById(id);
      attempts += 1;
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
        window.clearInterval(timer);
      } else if (attempts > 20) {
        window.clearInterval(timer);
      }
    }, 100);
    return () => window.clearInterval(timer);
  }, [location.hash, location.key]);

  const handleFileSelect = useCallback(async (selectedFile: File) => {
    // A slower preview from an earlier file must never supply this file's headers.
    const request = ++previewRequest.current;
    setError(null);
    setPreview(null);
    setResponseTimeColumn("");
    if (selectedFile.size > MAX_UPLOAD_BYTES) {
      setFile(null);
      setError(`That file is ${formatFileSize(selectedFile.size)}. The limit is 100 MB.`);
      return;
    }
    setFile(selectedFile);
    try {
      const parsed = await parseCSVFile(selectedFile);
      if (request === previewRequest.current) setPreview(parsed);
    } catch {
      if (request !== previewRequest.current) return;
      setError("This file could not be read as a CSV. Check that it is comma-separated text with a header row.");
    }
  }, []);

  const handleUpload = useCallback(async () => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const presetToSend = selectedMethod === "autoencoder" ? selectedPreset : undefined;
      const response = await uploadCsv(file, presetToSend, selectedMethod, responseTimeColumn || undefined);
      // This browser now owns a job: refresh the session flag and the list.
      queryClient.invalidateQueries({ queryKey: ["currentUser"] });
      queryClient.invalidateQueries({ queryKey: ["jobs"] });
      navigate(`/job/${response.jobId}`);
    } catch (err) {
      setError(describeUploadError(err));
      setUploading(false);
    }
  }, [file, selectedMethod, selectedPreset, responseTimeColumn, navigate, queryClient]);

  const handleReset = () => {
    setFile(null);
    setPreview(null);
    setResponseTimeColumn("");
    setError(null);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-12 px-4 py-10">
      {/* Hero + upload */}
      <section aria-labelledby="hero-heading">
        <h1 id="hero-heading" className="max-w-3xl text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
          Find the survey responses that don&apos;t add up
        </h1>
        <p className="mt-3 max-w-3xl text-base leading-relaxed text-slate-600">
          Upload a CSV of survey responses. Aletheia learns how answers in your data usually go
          together and ranks the respondents whose answers don&apos;t fit, such as random clickers,
          bots and pranksters. It needs no attention-check questions and no labelled examples.
        </p>

        <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
          <Dropzone onFileSelect={handleFileSelect} disabled={uploading} />
          <p className="mt-3 text-center text-xs text-slate-500">
            {user
              ? "CSV up to 100 MB. The uploaded file is deleted after 7 days; the results stay in your account."
              : "No account needed. CSV up to 100 MB. Your file and results are kept for 7 days."}
          </p>

          {error && (
            <div role="alert" className="mt-4 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
              {error}
            </div>
          )}

          {file && preview && (
            <div className="mt-6">
              <h2 className="mb-2 text-sm font-semibold text-slate-900">
                {file.name}{" "}
                <span className="font-normal text-slate-500">({formatFileSize(file.size)})</span>
              </h2>
              <PreviewErrorBoundary>
                <PreviewTable rows={preview.rows} headers={preview.headers} totalRows={preview.totalRows} />
              </PreviewErrorBoundary>

              {/* Detection Method Picker: Chow-Liu Tree vs Neural Autoencoder */}
              <div className="mt-6">
                <span id="detection-method-label" className="mb-2 block text-sm font-semibold text-slate-900">
                  Detection method
                </span>
                <div
                  role="radiogroup"
                  aria-labelledby="detection-method-label"
                  className="grid grid-cols-1 gap-3 sm:grid-cols-2"
                >
                  {methods.map((method) => {
                    const isSelected = selectedMethod === method.id;
                    const badge = method.id === "chow_liu" ? "Seconds" : "Several minutes";
                    return (
                      <button
                        key={method.id}
                        type="button"
                        role="radio"
                        aria-checked={isSelected}
                        disabled={uploading}
                        onClick={() => setSelectedMethod(method.id)}
                        className={cn(
                          "rounded-lg border p-3.5 text-left transition-all focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:cursor-not-allowed disabled:opacity-60",
                          isSelected
                            ? "border-blue-600 bg-blue-50/60 ring-1 ring-blue-600"
                            : "border-slate-200 bg-white hover:border-slate-300",
                        )}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-sm font-semibold text-slate-900">{method.label}</span>
                          <span
                            className={cn(
                              "rounded-full px-2 py-0.5 text-[11px] font-medium",
                              isSelected ? "bg-blue-100 text-blue-800" : "bg-slate-100 text-slate-600",
                            )}
                          >
                            {badge}
                          </span>
                        </div>
                        <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{method.description}</p>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* TASKS.md 3.2: Autoencoder size preset picker, shown only
                  when the neural autoencoder is selected (Chow-Liu is
                  closed-form with zero tuning hyperparameters). */}
              {selectedMethod === "autoencoder" && (
                <div className="mt-4">
                  <label htmlFor="model-preset" className="mb-1 block text-sm font-semibold text-slate-900">
                    Autoencoder model preset
                  </label>
                  <select
                    id="model-preset"
                    value={selectedPreset}
                    onChange={(e) => setSelectedPreset(e.target.value)}
                    disabled={uploading}
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:cursor-not-allowed disabled:bg-slate-100"
                  >
                    {presets.map((preset) => (
                      <option key={preset.id} value={preset.id}>
                        {preset.label}
                      </option>
                    ))}
                  </select>
                  <p className="mt-1 text-xs text-slate-500">
                    {presets.find((p) => p.id === selectedPreset)?.description ||
                      "Choose a model size for the autoencoder."}
                  </p>
                </div>
              )}

              <div className="mt-5">
                <label htmlFor="response-time-column" className="mb-1 block text-sm font-semibold text-slate-900">
                  Response time (seconds) <span className="font-normal text-slate-500">Optional</span>
                </label>
                <select
                  id="response-time-column"
                  aria-describedby="response-time-help"
                  value={responseTimeColumn}
                  onChange={(event) => setResponseTimeColumn(event.target.value)}
                  disabled={uploading}
                  className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:cursor-not-allowed disabled:bg-slate-100 sm:max-w-md"
                >
                  <option value="">No time column</option>
                  {preview.headers.filter(isTimeHeader).map((name) => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
                <p id="response-time-help" className="mt-1 text-xs leading-relaxed text-slate-600">
                  Choose total time per respondent in seconds (positive numbers only).
                  Aletheia shows times for review and excludes this column from scoring.
                </p>
              </div>

              <div className="mt-5 flex flex-col gap-3 sm:flex-row">
                <Button onClick={handleUpload} disabled={uploading} size="lg" className="flex-1">
                  {uploading ? "Uploading..." : "Run analysis"}
                </Button>
                <Button onClick={handleReset} variant="outline" size="lg" disabled={uploading}>
                  Choose another file
                </Button>
              </div>
            </div>
          )}
        </div>
      </section>

      <MyAnalyses />

      <SampleGallery />

      <section aria-labelledby="how-heading">
        <h2 id="how-heading" className="text-xl font-semibold tracking-tight text-slate-900">
          How it works
        </h2>
        <ol className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          {STEPS.map((step, index) => (
            <li key={step.title} className="rounded-xl border border-slate-200 bg-white p-4">
              <p className="text-xs font-semibold text-slate-500">Step {index + 1}</p>
              <h3 className="mt-1 text-base font-semibold text-slate-900">{step.title}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-600">{step.body}</p>
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
