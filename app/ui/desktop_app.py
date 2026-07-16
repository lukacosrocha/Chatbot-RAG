"""
Desktop GUI for the CDQ 0301 RAG Chatbot.

Premium chat-widget design built with CustomTkinter.
Connects directly to the existing build_response pipeline — no
business logic is duplicated here.

Launch with:
    python main.py --gui
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from typing import Dict, List, Optional

import customtkinter as ctk

from app.config import (
    MODEL_PROVIDER,
    GENERATION_MODEL,
    EMBEDDING_MODEL,
    MODEL_FARM_BASE_URL,
)
from app.generation.response_builder import build_response
from app.retrieval.vectorstore import VectorStoreManager


# ── Appearance ───────────────────────────────────────────────────────

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# Typography — clear hierarchy for readability on long answers
_FF  = "Segoe UI"
_F12 = (_FF, 12)                        # body / answer
_F12B = (_FF, 12, "bold")               # inline bold
_F11 = (_FF, 11)                        # meta / timestamps
_F11B = (_FF, 11, "bold")               # sub-section titles
_F10 = (_FF, 10)                        # extra-small captions
_F10B = (_FF, 10, "bold")               # pill labels
_F9  = (_FF, 9)                         # ribbon text
_F14B = (_FF, 14, "bold")               # header title
_F13 = (_FF, 13)                        # input text
_F16 = (_FF, 16)                        # send icon

# ── Colour system ────────────────────────────────────────────────────
# Softer, more airy palette inspired by modern support widgets.

_BG_WINDOW    = "#F7F8FB"               # very light blue-grey backdrop
_BG_CARD      = "#FFFFFF"               # card surface
_BG_HEADER    = "#1E3A5F"               # deep navy header
_BG_HEADER_HV = "#16304E"               # header hover
_BG_CHAT      = "#FAFBFD"               # chat area (barely-there tint)
_BG_INPUT_BAR = "#FFFFFF"               # input row — pure white
_BG_USER      = "#E3EEFB"              # user bubble — soft periwinkle
_BG_ASST      = "#FFFFFF"               # assistant bubble — white
_BG_SYS       = "#EDF0F7"              # system chip
_BG_ERROR     = "#FFF5F5"              # error bubble
_BG_SOURCES   = "#F4F6FA"              # expanded sources
_BG_CHIP      = "#EDF0F7"              # suggestion chip fill
_BG_CHIP_HV   = "#DEE3ED"              # chip hover
_BG_PILL      = {                       # evidence pill backgrounds
    "norm":  "#ECFDF3",  "supp":  "#EFF6FF",
    "warn":  "#FFF7ED",  "error": "#FEF2F2",
    "muted": "#F3F4F6",
}

_FG_HEAD      = "#FFFFFF"               # text on header
_FG_HEAD_SUB  = "#94A3B8"              # subtitle on header
_FG_TITLE     = "#1E293B"              # strong headings
_FG_BODY      = "#374151"              # body text
_FG_MUTED     = "#6B7280"              # secondary text
_FG_FAINT     = "#9CA3AF"              # very light captions

_CLR_NORM     = "#16A34A"
_CLR_SUPP     = "#2563EB"
_CLR_WARN     = "#EA580C"
_CLR_ERROR    = "#DC2626"
_CLR_ONLINE   = "#22C55E"
_CLR_ACCENT   = "#4F86EC"              # primary action / send
_CLR_ACCENT_HV = "#3B6FD4"            # send hover

_R_BUBBLE = 18                          # bubble corner radius
_R_CARD   = 16                          # card corner radius

# Welcome suggestion chips
_WELCOME_CHIPS = [
    "What are the mandatory requirements of CDQ 0301?",
    "Explain SPC requirements for key characteristics",
    "What are the process audit criteria?",
    "Summarise the documentation requirements",
]


# ── Main application ─────────────────────────────────────────────────


class CDQChatbotApp(ctk.CTk):
    """Desktop chat window styled as a premium support chatbot widget."""

    def __init__(self) -> None:
        super().__init__()

        self.title("CDQ 0301 RAG Chatbot")
        self.geometry("1040x800")
        self.minsize(780, 580)
        self.configure(fg_color=_BG_WINDOW)

        self._conversation: List[Dict[str, str]] = []
        self._vs: Optional[VectorStoreManager] = None
        self._busy = False

        self._build_layout()
        self._init_vectorstore()

    # ── Layout ───────────────────────────────────────────────────────

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_columnconfigure(2, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ── Card ─────────────────────────────────────────────────────
        card = ctk.CTkFrame(
            self, fg_color=_BG_CARD, corner_radius=_R_CARD,
            border_width=1, border_color="#E2E5EC",
        )
        card.grid(row=0, column=1, sticky="ns", pady=18)
        card.configure(width=840)
        card.grid_propagate(False)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(2, weight=1)
        self._card = card

        # ── Header ───────────────────────────────────────────────────
        header = ctk.CTkFrame(card, fg_color=_BG_HEADER, corner_radius=0, height=60)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(1, weight=1)

        # Avatar circle
        avatar = ctk.CTkFrame(
            header, width=36, height=36, corner_radius=18,
            fg_color="#2A5280",
        )
        avatar.grid(row=0, column=0, padx=(18, 0), pady=12)
        avatar.grid_propagate(False)
        ctk.CTkLabel(
            avatar, text="CDQ", font=(_FF, 10, "bold"),
            text_color="#B8D4F0",
        ).place(relx=0.5, rely=0.5, anchor="center")

        # Name + status
        name_frame = ctk.CTkFrame(header, fg_color="transparent")
        name_frame.grid(row=0, column=1, sticky="w", padx=(10, 0))

        ctk.CTkLabel(
            name_frame, text="CDQ 0301 Assistant",
            font=_F14B, text_color=_FG_HEAD,
        ).pack(anchor="w")

        status_row = ctk.CTkFrame(name_frame, fg_color="transparent")
        status_row.pack(anchor="w")
        dot = tk.Canvas(status_row, width=7, height=7, bg=_BG_HEADER, highlightthickness=0)
        dot.create_oval(0, 0, 7, 7, fill=_CLR_ONLINE, outline=_CLR_ONLINE)
        dot.pack(side="left", padx=(0, 4), pady=1)
        ctk.CTkLabel(
            status_row, text="Online  ·  Ready to help",
            font=_F10, text_color=_FG_HEAD_SUB,
        ).pack(side="left")

        # Clear button
        self._btn_clear = ctk.CTkButton(
            header, text="↻", width=34, height=34,
            font=(_FF, 15), fg_color="transparent",
            hover_color=_BG_HEADER_HV, text_color=_FG_HEAD_SUB,
            corner_radius=17, command=self._clear_chat,
        )
        self._btn_clear.grid(row=0, column=2, padx=(0, 14), pady=13)

        # ── Model ribbon (very subtle) ───────────────────────────────
        ribbon = ctk.CTkFrame(card, fg_color="#F6F7FB", height=22, corner_radius=0)
        ribbon.grid(row=1, column=0, sticky="ew")
        ribbon.grid_propagate(False)
        gen = _short_model(GENERATION_MODEL)
        emb = _short_model(EMBEDDING_MODEL)
        ctk.CTkLabel(
            ribbon, text=f"{MODEL_PROVIDER}  ·  {gen}  ·  {emb}",
            font=_F9, text_color=_FG_FAINT, anchor="w",
        ).pack(side="left", padx=18)

        # ── Chat area ────────────────────────────────────────────────
        self._chat_frame = ctk.CTkScrollableFrame(
            card, fg_color=_BG_CHAT, corner_radius=0,
        )
        self._chat_frame.grid(row=2, column=0, sticky="nsew")
        self._chat_frame.grid_columnconfigure(0, weight=1)
        self._chat_row = 0

        # ── Loading indicator ────────────────────────────────────────
        self._loading_label = ctk.CTkLabel(
            card, text="", font=_F11, text_color=_FG_MUTED,
            fg_color=_BG_CARD, height=20,
        )
        self._loading_label.grid(row=3, column=0, sticky="w", padx=22, pady=0)

        # ── Input bar ────────────────────────────────────────────────
        # Thin separator line
        sep = ctk.CTkFrame(card, fg_color="#E8EBF0", height=1, corner_radius=0)
        sep.grid(row=4, column=0, sticky="ew")

        input_bar = ctk.CTkFrame(card, fg_color=_BG_INPUT_BAR, corner_radius=0, height=58)
        input_bar.grid(row=5, column=0, sticky="ew")
        input_bar.grid_propagate(False)
        input_bar.grid_columnconfigure(0, weight=1)

        self._input = ctk.CTkTextbox(
            input_bar, height=36, font=_F13,
            corner_radius=18, border_width=1, border_color="#DDE1E9",
            fg_color="#F5F6FA", wrap="word",
        )
        self._input.grid(row=0, column=0, sticky="ew", padx=(14, 8), pady=11)
        self._input.bind("<Return>", self._on_enter)
        self._input.bind("<Shift-Return>", lambda e: None)

        self._btn_send = ctk.CTkButton(
            input_bar, text="➤", width=38, height=38,
            font=_F16, fg_color=_CLR_ACCENT,
            hover_color=_CLR_ACCENT_HV, text_color="#FFFFFF",
            corner_radius=19, command=self._on_send,
        )
        self._btn_send.grid(row=0, column=1, padx=(0, 14), pady=10)

    # ── Vector store ─────────────────────────────────────────────────

    def _init_vectorstore(self) -> None:
        try:
            self._vs = VectorStoreManager()
            count = self._vs.count
            if count == 0:
                self._add_system_message(
                    "⚠  Vector store is empty — run  python main.py --ingest  first."
                )
            else:
                self._add_system_message(
                    f"✓  {count} knowledge chunks loaded. Ask me anything about CDQ 0301."
                )
                self._add_welcome_chips()
        except Exception as exc:
            self._add_system_message(f"✕  Vector store error: {exc}")

    # ── Chip helpers ─────────────────────────────────────────────────

    def _add_welcome_chips(self) -> None:
        """Render initial suggestion chips in a vertical column for readability."""
        wrap = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        wrap.grid(row=self._chat_row, column=0, sticky="w", padx=18, pady=(4, 12))
        self._chat_row += 1

        ctk.CTkLabel(
            wrap, text="Suggested questions", font=_F11, text_color=_FG_FAINT,
        ).pack(anchor="w", pady=(0, 6))

        for suggestion in _WELCOME_CHIPS:
            chip = ctk.CTkButton(
                wrap, text=f"  {suggestion}", height=32,
                font=_F11, fg_color=_BG_CHIP, anchor="w",
                hover_color=_BG_CHIP_HV, text_color=_FG_TITLE,
                corner_radius=16, border_width=1, border_color="#D8DCE6",
                command=lambda s=suggestion: self._use_suggestion(s),
            )
            chip.pack(anchor="w", pady=2, fill="x")

    def _use_suggestion(self, text: str) -> None:
        if self._busy:
            return
        self._input.delete("1.0", "end")
        self._input.insert("1.0", text)
        self._on_send()

    # ── Chat actions ─────────────────────────────────────────────────

    def _on_enter(self, event: tk.Event) -> str:
        if not event.state & 0x1:
            self._on_send()
            return "break"
        return ""

    def _on_send(self) -> None:
        text = self._input.get("1.0", "end").strip()
        if not text or self._busy:
            return
        self._input.delete("1.0", "end")
        self._add_user_bubble(text)
        self._conversation.append({"role": "user", "content": text})
        self._set_busy(True)

        thread = threading.Thread(
            target=self._generate, args=(text,), daemon=True,
        )
        thread.start()

    def _generate(self, query: str) -> None:
        try:
            result = build_response(
                query=query,
                conversation_history=self._conversation[:-1],
                vs=self._vs,
            )
            self.after(0, self._show_response, result)
        except Exception as exc:
            self.after(0, self._show_error, str(exc))

    def _show_response(self, result: Dict) -> None:
        answer = result["answer"]
        answer_main = result.get("answer_main", "")
        answer_primary = result.get("answer_primary", "")
        answer_support = result.get("answer_support", "")
        answer_cont = result.get("answer_continuation", "")
        evidence = result.get("evidence_tag", "")
        support = result.get("support_flag", "")
        validation = result.get("validation", {})
        chunk_usage = result.get("chunk_usage", [])
        citations = result.get("citations", [])

        self._conversation.append({"role": "assistant", "content": answer})
        self._add_assistant_bubble(
            answer_main or answer, answer_primary, answer_support,
            answer_cont, evidence, support, validation,
            chunk_usage, citations,
        )
        self._set_busy(False)

    def _show_error(self, msg: str) -> None:
        self._add_error_bubble(f"Error: {msg}")
        self._set_busy(False)

    def _clear_chat(self) -> None:
        self._conversation.clear()
        for widget in self._chat_frame.winfo_children():
            widget.destroy()
        self._chat_row = 0
        self._add_system_message("Chat cleared.")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._loading_label.configure(text="  ●  Generating response…")
            self._btn_send.configure(state="disabled")
        else:
            self._loading_label.configure(text="")
            self._btn_send.configure(state="normal")

    # ── Bubble builders ──────────────────────────────────────────────

    def _add_user_bubble(self, text: str) -> None:
        row_frame = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        row_frame.grid(
            row=self._chat_row, column=0, sticky="e",
            padx=(120, 14), pady=(10, 3),
        )

        ctk.CTkLabel(
            row_frame, text=time.strftime("%H:%M"),
            font=_F10, text_color=_FG_FAINT,
        ).pack(anchor="e", padx=6)

        bubble = ctk.CTkFrame(
            row_frame, fg_color=_BG_USER, corner_radius=_R_BUBBLE,
        )
        bubble.pack(anchor="e")

        ctk.CTkLabel(
            bubble, text=text, font=_F12,
            wraplength=500, justify="left", anchor="w",
            text_color=_FG_TITLE,
        ).pack(padx=16, pady=(10, 11))

        self._chat_row += 1
        self._scroll_to_bottom()

    def _add_assistant_bubble(
        self,
        answer_main: str,
        answer_primary: str,
        answer_support: str,
        answer_continuation: str,
        evidence: str,
        support: str,
        validation: Dict,
        chunk_usage: List[Dict],
        citations: List[str],
    ) -> None:
        row_frame = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        row_frame.grid(
            row=self._chat_row, column=0, sticky="w",
            padx=(14, 40), pady=(10, 3),
        )

        # Meta line — icon + timestamp
        meta = ctk.CTkFrame(row_frame, fg_color="transparent")
        meta.pack(anchor="w", padx=2, pady=(0, 3))
        ctk.CTkLabel(meta, text="🤖", font=(_FF, 11)).pack(side="left")
        ctk.CTkLabel(
            meta, text=f"  {time.strftime('%H:%M')}",
            font=_F10, text_color=_FG_FAINT,
        ).pack(side="left")

        bubble = ctk.CTkFrame(
            row_frame, fg_color=_BG_ASST, corner_radius=_R_BUBBLE,
            border_width=1, border_color="#E8EBF0",
        )
        bubble.pack(anchor="w", fill="x")

        # ── Evidence / support pills ─────────────────────────────────
        tags_row = ctk.CTkFrame(bubble, fg_color="transparent")
        tags_row.pack(fill="x", padx=16, pady=(10, 0))
        _has_tags = False

        if evidence:
            color_map = {
                "NORM only": (_CLR_NORM, _BG_PILL["norm"]),
                "NORM + SUPP": (_CLR_SUPP, _BG_PILL["supp"]),
                "insufficient normative evidence": (_CLR_WARN, _BG_PILL["warn"]),
                "booklet-only (no normative evidence)": (_CLR_ERROR, _BG_PILL["error"]),
            }
            fg, bg = color_map.get(evidence, (_FG_MUTED, _BG_PILL["muted"]))
            _badge(tags_row, evidence, fg, bg)
            _has_tags = True

        if support:
            icons = {
                "normatively_supported": "✔",
                "partially_supported": "◐",
                "support_only": "△",
                "insufficient_evidence": "✕",
            }
            icon = icons.get(support, "·")
            label = support.replace("_", " ")
            _badge(tags_row, f"{icon}  {label}", _FG_MUTED, _BG_PILL["muted"])
            _has_tags = True

        if not validation.get("passed", True):
            _badge(tags_row, "⚠ governance", _CLR_WARN, _BG_PILL["warn"])
            _has_tags = True

        # ── Main answer (Resposta) ───────────────────────────────────
        main_display = _render_markdown_plain(answer_main)
        ctk.CTkLabel(
            bubble, text=main_display, font=_F12,
            wraplength=580, justify="left", anchor="nw",
            text_color=_FG_BODY,
        ).pack(anchor="w", padx=16, pady=(8 if _has_tags else 12, 6))

        # ── Base da fonte primária ───────────────────────────────────
        if answer_primary:
            sep1 = ctk.CTkFrame(bubble, fg_color="#E8EBF0", height=1, corner_radius=0)
            sep1.pack(fill="x", padx=16, pady=(4, 0))

            primary_card = ctk.CTkFrame(bubble, fg_color="#F0F4FA", corner_radius=10)
            primary_card.pack(fill="x", padx=14, pady=(6, 4))

            ctk.CTkLabel(
                primary_card, text="📄  Base da fonte primária",
                font=_F11B, text_color=_FG_TITLE,
            ).pack(anchor="w", padx=12, pady=(10, 2))

            primary_display = _render_markdown_plain(answer_primary)
            ctk.CTkLabel(
                primary_card, text=primary_display, font=_F11,
                wraplength=540, justify="left", anchor="nw",
                text_color=_FG_BODY,
            ).pack(anchor="w", padx=12, pady=(2, 10))

        # ── Fonte de suporte ─────────────────────────────────────────
        if answer_support:
            support_card = ctk.CTkFrame(bubble, fg_color="#F9F7F1", corner_radius=10)
            support_card.pack(fill="x", padx=14, pady=(2, 6))

            ctk.CTkLabel(
                support_card, text="📘  Fonte de suporte",
                font=_F11B, text_color="#92400E",
            ).pack(anchor="w", padx=12, pady=(10, 2))

            support_display = _render_markdown_plain(answer_support)
            ctk.CTkLabel(
                support_card, text=support_display, font=_F11,
                wraplength=540, justify="left", anchor="nw",
                text_color="#78350F",
            ).pack(anchor="w", padx=12, pady=(2, 10))

        # ── Continuação sugerida ──────────────────────────────────────
        if answer_continuation:
            sep_c = ctk.CTkFrame(bubble, fg_color="#E8EBF0", height=1, corner_radius=0)
            sep_c.pack(fill="x", padx=16, pady=(6, 0))

            ctk.CTkLabel(
                bubble, text="Continuação sugerida:",
                font=_F11B, text_color=_FG_MUTED,
            ).pack(anchor="w", padx=16, pady=(8, 2))

            cont_display = _render_markdown_plain(answer_continuation)
            ctk.CTkLabel(
                bubble, text=cont_display, font=_F11,
                wraplength=560, justify="left", anchor="nw",
                text_color=_FG_MUTED,
            ).pack(anchor="w", padx=16, pady=(0, 10))

        # ── Collapsible raw sources (debug) ──────────────────────────
        if chunk_usage or citations:
            self._add_debug_section(bubble, chunk_usage, citations, validation)

        # Bottom breathing room
        if not (chunk_usage or citations) and not answer_continuation:
            ctk.CTkLabel(bubble, text="", height=4).pack()

        self._chat_row += 1
        self._scroll_to_bottom()

    # ── Collapsible sources panel ────────────────────────────────────

    def _add_debug_section(
        self,
        parent: ctk.CTkFrame,
        chunk_usage: List[Dict],
        citations: List[str],
        validation: Dict,
    ) -> None:
        btn_row = ctk.CTkFrame(parent, fg_color="transparent")
        btn_row.pack(fill="x", padx=16, pady=(0, 10))

        detail_frame = ctk.CTkFrame(
            parent, fg_color=_BG_SOURCES, corner_radius=10,
        )
        detail_frame.pack(fill="x", padx=16, pady=(0, 12))
        detail_frame.pack_forget()

        def _toggle() -> None:
            if detail_frame.winfo_ismapped():
                detail_frame.pack_forget()
                btn.configure(text="▸  View sources")
            else:
                detail_frame.pack(fill="x", padx=16, pady=(0, 12))
                btn.configure(text="▾  Hide sources")
                self._scroll_to_bottom()

        btn = ctk.CTkButton(
            btn_row, text="▸  View sources", width=130, height=26,
            font=_F10B, fg_color=_BG_CHIP,
            hover_color=_BG_CHIP_HV, text_color=_FG_TITLE,
            corner_radius=13, border_width=1, border_color="#D8DCE6",
            command=_toggle,
        )
        btn.pack(anchor="w")

        # Chunk table
        if chunk_usage:
            hdr = f"{'#':<3} {'Src':<5} {'Type':<11} {'Score':<7} {'Used':<5} File"
            ctk.CTkLabel(
                detail_frame, text=hdr,
                font=_F10B, anchor="w", text_color=_FG_TITLE,
            ).pack(anchor="w", padx=12, pady=(10, 3))

            for cu in chunk_usage:
                s_icon = "●" if cu["source_group"] == "NORM" else "○"
                s_clr = _CLR_NORM if cu["source_group"] == "NORM" else _CLR_SUPP
                used = "✓" if cu.get("used_in_answer") else "–"
                score = f"{cu.get('boosted_score', 0):.3f}"
                fname = cu["filename"]
                if len(fname) > 38:
                    fname = fname[:35] + "…"
                line = (
                    f"{cu.get('rank', '-'):<3} "
                    f"{s_icon} {cu['source_group']:<4} "
                    f"{cu.get('source_type', ''):<10} "
                    f"{score:<7} {used:<5} {fname}"
                )
                ctk.CTkLabel(
                    detail_frame, text=line,
                    font=(_FF, 10), anchor="w", text_color=_FG_MUTED,
                ).pack(anchor="w", padx=12, pady=0)

        if citations:
            ctk.CTkLabel(
                detail_frame, text="Citations",
                font=_F10B, anchor="w", text_color=_FG_TITLE,
            ).pack(anchor="w", padx=12, pady=(8, 2))
            for cit in citations[:8]:
                cit_short = cit.replace("\n", " ")
                if len(cit_short) > 85:
                    cit_short = cit_short[:82] + "…"
                ctk.CTkLabel(
                    detail_frame, text=f"  · {cit_short}",
                    font=_F10, anchor="w", text_color=_FG_MUTED,
                ).pack(anchor="w", padx=12, pady=0)

        issues = validation.get("issues", [])
        if issues:
            ctk.CTkLabel(
                detail_frame, text="⚠ Governance issues",
                font=_F10B, anchor="w", text_color=_CLR_WARN,
            ).pack(anchor="w", padx=12, pady=(8, 2))
            for iss in issues[:5]:
                short = iss[:110] + "…" if len(iss) > 110 else iss
                ctk.CTkLabel(
                    detail_frame, text=f"  · {short}",
                    font=_F10, anchor="w", text_color=_CLR_WARN,
                ).pack(anchor="w", padx=12, pady=0)

        # Bottom padding inside detail_frame
        ctk.CTkLabel(detail_frame, text="", height=6).pack()

    # ── System / error messages ──────────────────────────────────────

    def _add_system_message(self, text: str) -> None:
        chip = ctk.CTkFrame(self._chat_frame, fg_color=_BG_SYS, corner_radius=14)
        chip.grid(row=self._chat_row, column=0, pady=(14, 4))
        ctk.CTkLabel(
            chip, text=text, font=_F11, text_color=_FG_MUTED,
        ).pack(padx=20, pady=7)
        self._chat_row += 1

    def _add_error_bubble(self, text: str) -> None:
        row_frame = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        row_frame.grid(row=self._chat_row, column=0, sticky="w", padx=(14, 60), pady=(10, 3))
        bubble = ctk.CTkFrame(
            row_frame, fg_color=_BG_ERROR,
            corner_radius=_R_BUBBLE,
            border_width=1, border_color="#FED7D7",
        )
        bubble.pack(anchor="w")
        ctk.CTkLabel(
            bubble, text=text, font=_F12,
            text_color=_CLR_ERROR, wraplength=500,
            justify="left", anchor="w",
        ).pack(padx=16, pady=11)
        self._chat_row += 1
        self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        self.after(60, lambda: self._chat_frame._parent_canvas.yview_moveto(1.0))


# ── Helpers ──────────────────────────────────────────────────────────


def _badge(parent: ctk.CTkFrame, text: str, fg: str, bg: str) -> None:
    """Render a pill badge with tinted background."""
    pill = ctk.CTkFrame(parent, fg_color=bg, corner_radius=10)
    pill.pack(side="left", padx=(0, 6))
    ctk.CTkLabel(
        pill, text=text, font=(_FF, 9, "bold"),
        text_color=fg, fg_color="transparent",
    ).pack(padx=8, pady=2)


def _short_model(name: str) -> str:
    if "gpt-4o-mini" in name:
        return "gpt-4o-mini"
    if "gpt-4o" in name:
        return "gpt-4o"
    if "text-embedding-3-small" in name:
        return "text-embedding-3-small"
    if "text-embedding-3-large" in name:
        return "text-embedding-3-large"
    if len(name) > 30:
        return "…" + name[-25:]
    return name


def _render_markdown_plain(text: str) -> str:
    out = text.replace("**", "")
    while "\n\n\n" in out:
        out = out.replace("\n\n\n", "\n\n")
    return out.strip()


# ── Entry point ──────────────────────────────────────────────────────


def launch_desktop_gui() -> None:
    """Create and run the desktop chat window."""
    app = CDQChatbotApp()
    app.mainloop()


if __name__ == "__main__":
    launch_desktop_gui()
