import Markdown from "react-markdown";
import gfm from "remark-gfm";
import math from "remark-math";
import katex from "rehype-katex";
import highlight from "rehype-highlight";
import "katex/dist/katex.min.css";
import "highlight.js/styles/github-dark.css";
import { Copy } from "lucide-react";
import { copy } from "./core";
export default function Rich({ text }: { text: string }) {
  return (
    <div className="prose">
      <Markdown
        remarkPlugins={[gfm, math]}
        rehypePlugins={[katex, highlight]}
        components={{
          a: (props) => <a {...props} target="_blank" rel="noreferrer" />,
          img: ({ src, alt }) => (
            <a
              href={typeof src === "string" ? src : "#"}
              target="_blank"
              rel="noreferrer"
            >
              {alt || "外部图片"}
            </a>
          ),
          pre: ({ children }) => (
            <pre>
              <button
                aria-label="复制代码"
                onClick={(e) =>
                  copy(
                    e.currentTarget.parentElement?.querySelector("code")
                      ?.innerText || "",
                  )
                }
              >
                <Copy size={15} />
              </button>
              {children}
            </pre>
          ),
        }}
      >
        {text}
      </Markdown>
    </div>
  );
}
