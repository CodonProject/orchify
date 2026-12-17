import type { ChangeEvent, CSSProperties, InputHTMLAttributes } from "react";

export function Slider({
  label,
  valueText,
  count,
  index,
  ratio,
  peak = false,
  disabled = false,
  onChange,
  inputProps,
  className = "",
}: {
  label: string;
  valueText: string;
  count: number;
  index: number;
  ratio: number;
  peak?: boolean;
  disabled?: boolean;
  onChange?: (e: ChangeEvent<HTMLInputElement>) => void;
  inputProps?: InputHTMLAttributes<HTMLInputElement>;
  className?: string;
}) {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(ratio) ? ratio : 0));
  return (
    <div
      className={
        "slider" + (peak ? " peak" : "") + (className ? " " + className : "")
      }
      style={
        {
          "--pct": clamped * 100 + "%",
          "--ratio": clamped,
        } as CSSProperties
      }
    >
      <div className={"fill" + (clamped > 0.0001 ? "" : " empty")} />
      <div className="ticks">
        {Array.from({ length: count }, (_, i) => (
          <i key={i} />
        ))}
      </div>
      <div className="knob" />
      <input
        {...inputProps}
        type="range"
        min={0}
        max={Math.max(1, count - 1)}
        value={index}
        disabled={disabled}
        aria-label={label}
        aria-valuetext={valueText}
        onChange={onChange}
      />
    </div>
  );
}
