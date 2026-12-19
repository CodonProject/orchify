import raw from "./model_context.json";

export type ModelInfo = {
  name: string;
  series: string;
  modelId: string;
  window: number;
  outputMax: number | null;
  thinking: boolean;
  efforts: string[];
  defaultEffort: string | null;
  input: string[];
  output: string[];
  owner: string;
  icon: string;
  released: string;
};

type Row = {
  time?: { y?: number; m?: number; d?: number };
  name?: string[] | string;
  series?: string;
  model_id?: string;
  window?: number;
  output_max?: number | null;
  thinking?: boolean;
  thinking_effort?: string[] | null;
  effort_defualt?: string | null;
  modal_input?: string[];
  modal_output?: string[];
  onwer?: string;
  icon?: string;
};

const norm = (value: string) => value.toLowerCase().replace(/[^a-z0-9]+/g, "");

function normalize(x: Row): ModelInfo | null {
  const name = Array.isArray(x.name) ? x.name.join(" ") : String(x.name || "");
  if (!name.trim()) return null;
  const t = x.time || {};
  return {
    name: name.trim(),
    series: String(x.series || ""),
    modelId: String(x.model_id || ""),
    window: Number(x.window) > 0 ? Number(x.window) : 0,
    outputMax: Number(x.output_max) > 0 ? Number(x.output_max) : null,
    thinking: !!x.thinking,
    efforts: Array.isArray(x.thinking_effort)
      ? x.thinking_effort.map(String)
      : [],
    defaultEffort: x.effort_defualt ? String(x.effort_defualt) : null,
    input:
      Array.isArray(x.modal_input) && x.modal_input.length
        ? x.modal_input.map(String)
        : ["text"],
    output:
      Array.isArray(x.modal_output) && x.modal_output.length
        ? x.modal_output.map(String)
        : ["text"],
    owner: String(x.onwer || ""),
    icon: String(x.icon || ""),
    released: [t.y || "", t.m ? String(t.m).padStart(2, "0") : ""]
      .filter(Boolean)
      .join("-"),
  };
}

export const catalog: ModelInfo[] = (raw as Row[])
  .map(normalize)
  .filter((x): x is ModelInfo => !!x);

type Indexed = {
  info: ModelInfo;
  id: string;
  nameNorm: string;
  idNorm: string;
  shortNorm: string;
  stamp: number;
};

const index: Indexed[] = catalog.map((info) => {
  const validId = info.modelId && info.modelId !== "N/A" ? info.modelId : "";
  const short = validId.split("/").pop() || "";
  const [y, m] = info.released.split("-").map(Number);
  return {
    info,
    id: validId.toLowerCase(),
    nameNorm: norm(info.name),
    idNorm: norm(validId),
    shortNorm: norm(short),
    stamp: (y || 0) * 100 + (m || 0),
  };
});

const cache = new Map<string, ModelInfo | null>();

/**
 * Best-effort match of an API model id (or display name) against the bundled
 * model catalog. Exact ids win; provider prefixes, dated snapshots and version
 * aliases fall back in that order.
 */
export function lookupModel(model?: string | null): ModelInfo | null {
  const key = String(model || "").trim();
  if (!key) return null;
  if (cache.has(key)) return cache.get(key)!;
  const q = key.toLowerCase();
  const variants = new Set<string>([q, q.replace(/^models\//, "")]);
  const last = q.split("/").pop();
  if (last) variants.add(last);
  let best: { info: ModelInfo; score: number; extra: number; stamp: number } | null =
    null;
  for (const e of index) {
    for (const rawVariant of variants) {
      const v = rawVariant.trim();
      if (!v) continue;
      const vNorm = norm(v);
      if (!vNorm) continue;
      let score = 0;
      let extra = 0;
      if (e.id && e.id === v) {
        score = 0;
      } else if (
        vNorm === e.idNorm ||
        vNorm === e.shortNorm ||
        vNorm === e.nameNorm
      ) {
        score = 1;
      } else if (e.shortNorm.startsWith(vNorm) || e.idNorm.startsWith(vNorm)) {
        const base = e.shortNorm.startsWith(vNorm) ? e.shortNorm : e.idNorm;
        const rest = base.slice(vNorm.length);
        if (/^\d{2,}$/.test(rest)) {
          score = 2;
          extra = rest.length;
        } else {
          score = 3;
          extra = rest.length;
        }
      } else if (e.nameNorm.startsWith(vNorm)) {
        score = 3;
        extra = e.nameNorm.length - vNorm.length;
      } else if (
        (e.idNorm && vNorm.startsWith(e.idNorm)) ||
        (e.nameNorm && vNorm.startsWith(e.nameNorm))
      ) {
        const base = vNorm.startsWith(e.idNorm) ? e.idNorm : e.nameNorm;
        score = 4;
        extra = vNorm.length - base.length;
      } else {
        continue;
      }
      if (
        !best ||
        score < best.score ||
        (score === best.score && extra < best.extra) ||
        (score === best.score && extra === best.extra && e.stamp > best.stamp)
      ) {
        best = { info: e.info, score, extra, stamp: e.stamp };
      }
    }
  }
  cache.set(key, best?.info || null);
  return best?.info || null;
}

export function formatTokens(n?: number | null): string {
  if (!n) return "—";
  if (n >= 1_000_000) {
    return (
      (Math.round((n / 1_000_000) * 10) / 10).toString().replace(/\.0$/, "") +
      "M"
    );
  }
  if (n >= 1000) {
    return (
      (Math.round((n / 1000) * 10) / 10).toString().replace(/\.0$/, "") + "K"
    );
  }
  return String(n);
}

export function modelSummary(info: ModelInfo): string {
  return [
    info.owner,
    info.window ? formatTokens(info.window) + " 上下文" : "",
    info.outputMax ? formatTokens(info.outputMax) + " 输出" : "",
    info.input.includes("image") ? "图片" : "",
    info.input.includes("audio") ? "音频" : "",
    info.thinking
      ? "思考" + (info.efforts.length ? ` ${info.efforts.length} 档` : "")
      : "无思考",
  ]
    .filter(Boolean)
    .join(" · ");
}

/** Provider capability fields derived from a catalog entry. */
export function catalogProviderPatch(
  info: ModelInfo,
  protocol: string,
): Record<string, any> {
  const patch: Record<string, any> = {
    vision: info.input.includes("image"),
  };
  if (protocol === "chat") patch.audio = info.input.includes("audio");
  if (protocol === "anthropic") {
    patch.mode = info.thinking ? "budget" : "none";
  } else if (protocol === "chat" || protocol === "responses") {
    const efforts = [...new Set(info.efforts.map((x) => String(x).trim()))].filter(
      Boolean,
    );
    if (!info.thinking) {
      patch.mode = "none";
    } else if (efforts.length) {
      patch.mode = "levels";
      patch.levels = efforts;
    } else {
      patch.mode = protocol === "chat" ? "switch" : "levels";
      if (patch.mode === "levels") patch.levels = ["low", "medium", "high"];
    }
  } else {
    patch.mode = "none";
  }
  return patch;
}
