import { formatCount } from "@/utils/format";

type SwitchProps = {
  label: string;
  options: [string, string];
  active: boolean;
  onChange: (active: boolean) => void;
};

export function BenchmarkSwitch({ label, options, active, onChange }: SwitchProps) {
  return (
    <div role="group" aria-label={label} className="mt-4 inline-flex rounded-lg bg-slate-100 p-1 text-xs font-medium sm:text-sm">
      {options.map((option, i) => (
        <button
          key={option}
          type="button"
          aria-pressed={active === (i === 1)}
          onClick={() => onChange(i === 1)}
          className="rounded-md px-3 py-2 text-slate-600 hover:text-blue-700 aria-pressed:bg-white aria-pressed:text-blue-800 aria-pressed:shadow-sm"
        >
          {option}
        </button>
      ))}
    </div>
  );
}

export function Score({ value, n, digits = 3 }: { value?: number | null; n?: number; digits?: number }) {
  return (
    <td className="px-2 py-2 sm:px-3">
      {value == null ? <span aria-label="Unavailable" className="text-slate-400">—</span> : value.toFixed(digits)}
      {n != null && <span className="block text-xs text-slate-500">n={formatCount(n)}</span>}
    </td>
  );
}
