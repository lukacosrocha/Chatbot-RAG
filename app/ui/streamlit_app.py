"""
Streamlit chat UI for the CDQ 0301 RAG Chatbot.

Run with:
    streamlit run app/ui/streamlit_app.py

Features:
  • Chat input with conversation history
  • 4-section structured answers
  • Expandable citations
  • Sidebar: retrieved chunks, metadata, evidence tags
  • Ingest button in sidebar
  • Debug mode: transparency panel showing chunks, scores, usage
  • Support flag display (normatively_supported / partially / support_only / insufficient)
"""

import streamlit as st

# -- must be first Streamlit call ───────────────────────────────────
st.set_page_config(
    page_title="CDQ 0301 RAG Chatbot",
    page_icon="📘",
    layout="wide",
)

from app.generation.response_builder import build_response
from app.ingestion.pipeline import run_ingestion
from app.retrieval.vectorstore import VectorStoreManager
from app.retrieval.retriever import RetrievedChunk
from app.evaluation.runner import (
    run_debug_query,
    run_evaluation_with_export,
)
from app.evaluation.support_flags import (
    NORMATIVELY_SUPPORTED,
    PARTIALLY_SUPPORTED,
    SUPPORT_ONLY,
    INSUFFICIENT_EVIDENCE,
)
from app.config import SOURCE_FOLDER

# ── Session state initialisation ─────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []          # list of {"role", "content"}
if "last_retrieval" not in st.session_state:
    st.session_state.last_retrieval = None  # retrieval dict from last turn
if "last_evidence_tag" not in st.session_state:
    st.session_state.last_evidence_tag = ""
if "last_citations" not in st.session_state:
    st.session_state.last_citations = []
if "last_validation" not in st.session_state:
    st.session_state.last_validation = None
if "last_support_flag" not in st.session_state:
    st.session_state.last_support_flag = ""
if "last_debug" not in st.session_state:
    st.session_state.last_debug = None      # DebugResult from runner
if "debug_mode" not in st.session_state:
    st.session_state.debug_mode = False
if "last_chunk_usage" not in st.session_state:
    st.session_state.last_chunk_usage = []  # chunk usage from response_builder

# ── Sidebar ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Controls")

    # Debug mode toggle
    st.session_state.debug_mode = st.toggle("🔍 Debug mode", value=st.session_state.debug_mode)

    # Ingest button
    if st.button("🔄 Ingest documents", use_container_width=True):
        with st.spinner("Scanning & ingesting documents…"):
            n = run_ingestion()
        st.success(f"Done – {n} chunks indexed.")

    # Evaluation button
    if st.button("📊 Run evaluation → CSV", use_container_width=True):
        with st.spinner("Running evaluation questions…"):
            csv_path = run_evaluation_with_export()
        st.success(f"Done – exported to {csv_path.name}")

    vs = VectorStoreManager()
    st.metric("Chunks in vector store", vs.count)

    st.markdown("---")

    # Support flag from last answer
    sflag = st.session_state.last_support_flag
    if sflag:
        flag_display = {
            NORMATIVELY_SUPPORTED: ("🟢", "Normatively Supported"),
            PARTIALLY_SUPPORTED: ("🟡", "Partially Supported"),
            SUPPORT_ONLY: ("🟠", "Support Only"),
            INSUFFICIENT_EVIDENCE: ("🔴", "Insufficient Evidence"),
        }
        icon, label = flag_display.get(sflag, ("⚪", sflag))
        st.markdown(f"### {icon} {label}")

    # Evidence tag from last answer
    tag = st.session_state.last_evidence_tag
    if tag:
        colour = {
            "NORM only": "🟢",
            "NORM + SUPP": "🟡",
            "insufficient normative evidence": "🔴",
            "booklet-only (no normative evidence)": "🔴",
        }.get(tag, "⚪")
        st.markdown(f"**Evidence:** {colour} {tag}")

    # Validation status
    val = st.session_state.last_validation
    if val:
        if val["passed"]:
            st.success("✅ Governance check passed")
        else:
            st.warning("⚠️ Governance issues detected")
            for iss in val["issues"]:
                st.caption(f"• {iss}")
            # SPC-specific warnings
            for sw in val.get("spc_warnings", []):
                st.caption(f"🔶 SPC: {sw}")
        # Partial evidence indicator
        if val.get("partial_evidence"):
            st.info("⚠️ Partial normative evidence – some claims may lack full NORM backing")

    # Retrieved chunks
    retrieval = st.session_state.last_retrieval
    if retrieval and retrieval["results"]:
        st.markdown("---")
        st.subheader("📄 Retrieved chunks")
        for chunk in retrieval["results"]:
            meta = chunk.metadata
            norm_badge = "🟢 NORM" if meta.is_normative else "🔵 SUPP"
            with st.expander(
                f"{norm_badge} | {meta.filename} "
                f"(dist: {chunk.boosted_score:.3f})"
            ):
                st.caption(meta.citation_label)
                st.markdown(
                    f"**Source group:** {meta.source_group}  \n"
                    f"**Source type:** {meta.source_type}  \n"
                    f"**Page:** {meta.page_number or '–'}  \n"
                    f"**Sheet:** {meta.sheet_name or '–'}  \n"
                    f"**Section:** {meta.section or '–'}  \n"
                    f"**Heading:** {meta.heading or '–'}"
                )
                if meta.chunk_preview:
                    st.info(f"📝 {meta.chunk_preview}")
                st.text(chunk.text[:600])

    # Chunk usage table (always visible — shows NORM/SUPP, scores, used)
    chunk_usage = st.session_state.last_chunk_usage
    if chunk_usage:
        st.markdown("---")
        st.subheader("📊 Chunk usage")
        import pandas as pd
        rows = []
        for cu in chunk_usage:
            src_icon = "🟢" if cu["source_group"] == "NORM" else "🔵"
            rows.append({
                "": src_icon,
                "Source": cu["source_group"],
                "Type": cu["source_type"],
                "File": cu["filename"],
                "Page": cu["page"] or "–",
                "Score": f"{cu['boosted_score']:.3f}",
                "Used": "✅" if cu["used_in_answer"] else "–",
            })
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

    # Citations
    cites = st.session_state.last_citations
    if cites:
        st.markdown("---")
        st.subheader("📌 Citations")
        for c in cites:
            st.caption(c)

# ── Main chat area ───────────────────────────────────────────────────

st.title("📘 CDQ 0301 RAG Chatbot")
st.caption(
    "Answers questions about CDQ 0301 with strict normative source governance.  "
    "Booklets are support-only."
)

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask about CDQ 0301…"):
    # show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # build response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            if st.session_state.debug_mode:
                debug_result = run_debug_query(query=prompt, vs=vs)
                # Build chunk_usage from debug chunks
                debug_chunk_usage = []
                for ci in debug_result.chunks:
                    debug_chunk_usage.append({
                        "filename": ci.filename,
                        "source_group": ci.source_group,
                        "source_type": ci.source_type,
                        "page": ci.page,
                        "rank": ci.rank,
                        "raw_distance": ci.raw_distance,
                        "boosted_score": ci.boosted_score,
                        "used_in_answer": ci.used_in_answer,
                        "preview": ci.preview[:120],
                    })
                # reconstruct the standard result shape
                result = {
                    "answer": debug_result.answer,
                    "retrieval": {
                        "results": [],  # chunks already in debug_result
                        "norm_count": debug_result.norm_count,
                        "supp_count": debug_result.supp_count,
                    },
                    "evidence_tag": debug_result.evidence_tag,
                    "support_flag": debug_result.support_flag,
                    "citations": debug_result.citations,
                    "validation": {
                        "passed": debug_result.governance_passed,
                        "issues": debug_result.governance_issues,
                        "spc_warnings": debug_result.spc_warnings,
                    },
                    "chunk_usage": debug_chunk_usage,
                }
                st.session_state.last_debug = debug_result
            else:
                result = build_response(
                    query=prompt,
                    conversation_history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ],
                    vs=vs,
                )
                st.session_state.last_debug = None

        answer = result["answer"]
        st.markdown(answer)

        # persist
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_retrieval = result.get("retrieval")
        st.session_state.last_evidence_tag = result["evidence_tag"]
        st.session_state.last_citations = result["citations"]
        st.session_state.last_validation = result["validation"]
        st.session_state.last_support_flag = result.get("support_flag", "")
        st.session_state.last_chunk_usage = result.get("chunk_usage", [])

        # force sidebar refresh
        st.rerun()

# ── Debug panel (shown below chat when debug mode is on) ─────────────

debug = st.session_state.last_debug
if st.session_state.debug_mode and debug:
    st.markdown("---")
    st.subheader("🔍 Debug Panel")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Query type", debug.query_type)
    col2.metric("Confidence", f"{debug.confidence:.2f}")
    col3.metric("Support flag", debug.support_flag.replace("_", " "))
    col4.metric("Governance", "✅ Pass" if debug.governance_passed else "⚠️ Fail")

    if debug.governance_issues:
        with st.expander("⚠️ Governance issues", expanded=True):
            for iss in debug.governance_issues:
                st.warning(iss)
    if debug.spc_warnings:
        with st.expander("🔶 SPC warnings"):
            for sw in debug.spc_warnings:
                st.info(sw)

    st.markdown(f"**Chunks retrieved:** {len(debug.chunks)} "
                f"(NORM={debug.norm_count}, SUPP={debug.supp_count}, "
                f"booklet_only={debug.booklet_only})")

    # Chunk table
    if debug.chunks:
        import pandas as pd
        chunk_rows = []
        for ci in debug.chunks:
            src_icon = "🟢" if ci.source_group == "NORM" else "🔵"
            chunk_rows.append({
                "Rank": ci.rank,
                "": src_icon,
                "Source": ci.source_group,
                "Type": ci.source_type,
                "File": ci.filename,
                "Page": ci.page or "–",
                "Raw dist": f"{ci.raw_distance:.4f}",
                "Boosted": f"{ci.boosted_score:.4f}",
                "Used": "✅" if ci.used_in_answer else "–",
                "Preview": ci.preview[:80],
            })
        df = pd.DataFrame(chunk_rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

    # Raw vs final answer comparison
    if debug.raw_answer != debug.answer:
        with st.expander("📝 Raw answer (before governance)"):
            st.text(debug.raw_answer[:2000])

    # Sentence audit (from governance validation)
    val = st.session_state.last_validation
    if val and val.get("sentence_audit"):
        with st.expander("📋 Sentence-level NORM audit"):
            import pandas as pd
            audit_rows = []
            for sa in val["sentence_audit"]:
                if sa.get("normative_words"):
                    status_icon = {
                        "ok_norm_supported": "✅",
                        "ok_conditional": "✅🔀",
                        "weak_norm_support": "⚠️",
                        "unsupported": "❌",
                    }.get(sa["status"], "–")
                    audit_rows.append({
                        "Status": status_icon,
                        "Norm words": ", ".join(sa["normative_words"]),
                        "Conditional": "yes" if sa["conditional"] else "",
                        "NORM overlap": sa.get("norm_overlap", "–"),
                        "Sentence": sa["sentence"][:100],
                    })
            if audit_rows:
                st.dataframe(
                    pd.DataFrame(audit_rows),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No sentences with normative language detected.")

    # Citations
    if debug.citations:
        with st.expander("📌 Citations"):
            for c in debug.citations:
                st.caption(c)
