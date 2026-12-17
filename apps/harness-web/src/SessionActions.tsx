import { useLayoutEffect, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import {
  Pencil,
  Pin,
  PinOff,
  GitBranch,
  Archive,
  ArchiveRestore,
  Trash2,
  X,
} from "lucide-react";
import type { Obj } from "./core";
import "./session-actions.css";

type MenuProps = {
  session: Obj;
  anchor: HTMLElement;
  running: boolean;
  close: () => void;
  select: (action: string) => void;
};

export function SessionMenu({
  session,
  anchor,
  running,
  close,
  select,
}: MenuProps) {
  const root = useRef<HTMLDivElement>(null);
  const items = [
    ["title", "重命名", Pencil, "R"],
    [
      "pinned",
      session.pinned ? "取消置顶" : "置顶",
      session.pinned ? PinOff : Pin,
      "P",
    ],
    ["fork", "创建分支", GitBranch, "B"],
    [
      "archived",
      session.archived ? "取消归档" : "归档",
      session.archived ? ArchiveRestore : Archive,
      "A",
    ],
    ["delete", "删除", Trash2, ""],
  ] as const;
  function dismiss() {
    close();
    anchor.focus({ preventScroll: true });
  }
  useLayoutEffect(() => {
    const node = root.current!;
    node.showPopover();
    function place() {
      const rect = anchor.getBoundingClientRect();
      const { width, height } = node.getBoundingClientRect();
      const gap = 5,
        pad = 9;
      const clamp = (x: number, max: number) =>
        Math.max(pad, Math.min(x, max - pad));
      const top =
        rect.bottom + gap + height <= innerHeight - pad ||
        innerHeight - rect.bottom > rect.top
          ? rect.bottom + gap
          : rect.top - height - gap;
      const x = anchor.classList.contains("title")
        ? rect.left
        : rect.right - width;
      node.style.left = clamp(x, innerWidth - width) + "px";
      node.style.top = clamp(top, innerHeight - height) + "px";
    }
    place();
    node.querySelector("button")?.focus({ preventScroll: true });
    const away = (e: Event) => {
      const target = e.target;
      if (
        target instanceof Node &&
        !node.contains(target) &&
        !anchor.contains(target)
      )
        close();
    };
    const scroll = (e: Event) => {
      if (!node.contains(e.target as Node)) close();
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        dismiss();
      }
    };
    window.addEventListener("pointerdown", away, true);
    window.addEventListener("focusin", away, true);
    window.addEventListener("scroll", scroll, true);
    window.addEventListener("resize", place);
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("pointerdown", away, true);
      window.removeEventListener("focusin", away, true);
      window.removeEventListener("scroll", scroll, true);
      window.removeEventListener("resize", place);
      window.removeEventListener("keydown", key, true);
      if (node.matches(":popover-open")) node.hidePopover();
    };
  }, [anchor]);
  return (
    <div
      popover="manual"
      ref={root}
      className="sessionMenu"
      role="menu"
      aria-label={"操作 · " + session.title}
      onKeyDown={(e) => {
        if (e.altKey || e.ctrlKey || e.metaKey || e.nativeEvent.isComposing)
          return;
        if (e.key === "Tab") {
          dismiss();
          return;
        }
        const buttons = Array.from(
          e.currentTarget.querySelectorAll<HTMLButtonElement>(
            "button:not(:disabled)",
          ),
        );
        const i = buttons.indexOf(document.activeElement as HTMLButtonElement);
        const next = (
          {
            ArrowDown: i + 1,
            ArrowUp: i - 1,
            Home: 0,
            End: buttons.length - 1,
          } as Record<string, number>
        )[e.key];
        if (next !== undefined) {
          e.preventDefault();
          buttons[(next + buttons.length) % buttons.length].focus();
          return;
        }
        const hit = items.find((a) => a[3] && a[3] === e.key.toUpperCase());
        if (hit) {
          e.preventDefault();
          dismiss();
          select(hit[0]);
        }
      }}
    >
      {items.map(([id, name, Icon, key]) => (
        <button
          key={id}
          type="button"
          tabIndex={-1}
          role="menuitem"
          aria-label={name}
          aria-keyshortcuts={key || undefined}
          disabled={id === "delete" && running}
          className={id === "delete" ? "delete" : undefined}
          onClick={() => {
            dismiss();
            select(id);
          }}
        >
          <Icon size={16} />
          <span>{name}</span>
          {key && <kbd aria-hidden>{key}</kbd>}
          {id === "delete" && running && <small>请先停止</small>}
        </button>
      ))}
    </div>
  );
}

export function SessionEdit({
  session,
  action,
  count,
  close,
  submit,
}: {
  session: Obj;
  action: string;
  count: number;
  close: () => void;
  submit: (name: string) => Promise<void>;
}) {
  const [name, N] = useState<string>(session.title);
  const [busy, B] = useState(false);
  const [error, E] = useState("");
  const del = action === "delete";
  const field = useRef<HTMLInputElement>(null);
  return (
    <Dialog.Root
      open
      onOpenChange={(v) => {
        if (!v && !busy) close();
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="veil sessionVeil" />
        <Dialog.Content
          className="dialog sessionEdit"
          onOpenAutoFocus={(e) => {
            e.preventDefault();
            if (del) document.getElementById("cancelRemove")?.focus();
            else field.current?.select();
          }}
        >
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (busy || (!del && !name.trim())) return;
              B(true);
              try {
                await submit(name.trim());
                close();
              } catch (ex) {
                E(ex instanceof Error ? ex.message : "未能保存，请重试");
                B(false);
              }
            }}
          >
            <div className="bar">
              <Dialog.Title>{del ? "删除会话？" : "重命名会话"}</Dialog.Title>
              <span className="grow" />
              <Dialog.Close disabled={busy} aria-label="关闭会话操作">
                <X size={17} />
              </Dialog.Close>
            </div>
            <Dialog.Description>
              {del ? (
                <>
                  将永久删除「<strong>{session.title}</strong>」
                  {count > 0 ? "及其 " + count + " 条运行记录" : ""}，无法撤销。
                </>
              ) : (
                "输入新的会话名称"
              )}
            </Dialog.Description>
            {!del && (
              <input
                ref={field}
                aria-label="会话名称"
                value={name}
                onChange={(e) => N(e.target.value)}
              />
            )}
            {error && <p role="alert">{error}</p>}
            <div className="bar editActions">
              <Dialog.Close disabled={busy} id="cancelRemove">
                取消
              </Dialog.Close>
              <button
                disabled={
                  busy ||
                  (!del && (!name.trim() || name.trim() === session.title))
                }
                className={del ? "removeSession" : "primary"}
                type="submit"
              >
                {del ? "确认删除" : "保存"}
              </button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
