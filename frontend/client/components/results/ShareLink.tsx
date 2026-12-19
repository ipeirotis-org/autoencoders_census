import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { Button } from "@/components/ui/button";

/**
 * A read-only field with the page's shareable address and a copy button.
 * The address contains the job's share key, so whoever has it can open the
 * results until they expire. The caption says so.
 */
export function ShareLink({ url, caption }: { url: string; caption: string }) {
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard access can be blocked; the field is selectable instead.
      const field = document.getElementById("share-link-field") as HTMLInputElement | null;
      field?.select();
    }
  };

  return (
    <div>
      <label htmlFor="share-link-field" className="mb-1 block text-xs font-medium text-slate-700">
        Link to this page
      </label>
      <div className="flex gap-2">
        <input
          id="share-link-field"
          readOnly
          value={url}
          onFocus={(event) => event.currentTarget.select()}
          className="min-w-0 flex-1 rounded-md border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
        />
        <Button type="button" variant="outline" size="sm" onClick={copy} aria-live="polite">
          {copied ? <Check className="mr-1.5 h-4 w-4" aria-hidden /> : <Copy className="mr-1.5 h-4 w-4" aria-hidden />}
          {copied ? "Copied" : "Copy"}
        </Button>
      </div>
      <p className="mt-1 text-xs text-slate-500">{caption}</p>
    </div>
  );
}
