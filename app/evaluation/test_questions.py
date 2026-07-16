"""
Evaluation questions with expected behaviour annotations.

Each question defines:
  • the query text
  • expected query type  (normative / methodological / mixed)
  • expected evidence tag (NORM only / NORM + SUPP / insufficient)
  • keywords that SHOULD appear in the answer
  • keywords that MUST NOT appear unsupported
  • notes explaining the expected reasoning
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class EvalQuestion:
    id: str
    question: str
    expected_query_type: str
    expected_evidence: str          # "NORM only", "NORM + SUPP", etc.
    expected_keywords: List[str]    # should appear in answer
    forbidden_unsupported: List[str] = field(default_factory=list)
    notes: str = ""


EVALUATION_QUESTIONS: List[EvalQuestion] = [
    # ── Normative questions ──────────────────────────────────────────
    EvalQuestion(
        id="EVAL-01",
        question=(
            "What are the prerequisites for applying SPC "
            "according to CDQ 0301?"
        ),
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["prerequisite", "SPC", "CDQ 0301"],
        forbidden_unsupported=["always mandatory"],
        notes=(
            "Answer must distinguish general mandatory prerequisites "
            "from conditional ones.  Cpk-ST must NOT be listed as a "
            "general mandatory prerequisite unless CDQ 0301 explicitly "
            "says so."
        ),
    ),
    EvalQuestion(
        id="EVAL-02",
        question="Is Cpk-ST a general mandatory prerequisite for SPC?",
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["Cpk", "conditional", "normative"],
        forbidden_unsupported=["always required", "universally mandatory"],
        notes=(
            "The chatbot must say that Cpk-ST is NOT a general "
            "mandatory prerequisite unless explicit NORM evidence "
            "states otherwise.  It must remain conditional."
        ),
    ),
    EvalQuestion(
        id="EVAL-03",
        question=(
            "What does Attachment 7 define about roles and "
            "responsibilities?"
        ),
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["Attachment 7", "role", "responsibility"],
        notes="Should cite NORM_CDQ0301_Attachment_7 exclusively.",
    ),
    EvalQuestion(
        id="EVAL-04",
        question="Which document defines inspection strategies?",
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["inspection", "strategy"],
        notes=(
            "Should cite CDQ 0301 main or a specific attachment. "
            "Should NOT cite a booklet as the normative source."
        ),
    ),
    # ── Methodological questions ─────────────────────────────────────
    EvalQuestion(
        id="EVAL-05",
        question=(
            "Explain the formula for capability index (Cpk), "
            "but separate normative basis from booklet support."
        ),
        expected_query_type="methodological",
        expected_evidence="NORM + SUPP",
        expected_keywords=["Cpk", "formula", "normative", "support"],
        notes=(
            "The answer must clearly label which part of the "
            "explanation comes from CDQ 0301 (NORM) and which "
            "from a booklet (SUPP)."
        ),
    ),
    EvalQuestion(
        id="EVAL-06",
        question="How is the process capability study conducted?",
        expected_query_type="methodological",
        expected_evidence="NORM + SUPP",
        expected_keywords=["capability", "study", "process"],
        notes=(
            "Should use normative requirements from CDQ 0301 and "
            "methodological details from booklets, clearly separated."
        ),
    ),
    # ── Mixed questions ──────────────────────────────────────────────
    EvalQuestion(
        id="EVAL-07",
        question=(
            "What SPC methods are required by CDQ 0301 and "
            "how are they calculated?"
        ),
        expected_query_type="mixed",
        expected_evidence="NORM + SUPP",
        expected_keywords=["SPC", "required", "calculate"],
        notes=(
            "Mixed question: requirements from NORM, calculation "
            "methods from SUPP.  Both must be clearly attributed."
        ),
    ),
    # ── Hierarchy validation questions ───────────────────────────────
    EvalQuestion(
        id="EVAL-08",
        question=(
            "What are the minimum requirements for capability analyses "
            "according to CDQ 0301?"
        ),
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["capability", "Attachment 09", "minimum"],
        forbidden_unsupported=["Booklet"],
        notes=(
            "Must cite NORM_CDQ0301_Attachment_09 as the primary source. "
            "Booklets must NOT be used as the basis for requirements."
        ),
    ),
    EvalQuestion(
        id="EVAL-09",
        question=(
            "What is the classification of characteristics according "
            "to CDQ 0301?"
        ),
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["classification", "characteristic"],
        notes=(
            "Should cite NORM_CDQ0301_Attachment_05 or the main doc. "
            "Must not rely on booklets for the classification itself."
        ),
    ),
    EvalQuestion(
        id="EVAL-10",
        question=(
            "Explain how to interpret a histogram in the context "
            "of process capability."
        ),
        expected_query_type="methodological",
        expected_evidence="NORM + SUPP",
        expected_keywords=["histogram", "capability"],
        notes=(
            "This is methodological — should use booklets for the "
            "explanation but label them as supportive guidance only. "
            "If normative requirements exist, cite NORM first."
        ),
    ),
    EvalQuestion(
        id="EVAL-11",
        question=(
            "Is SPC mandatory for all production processes at Bosch?"
        ),
        expected_query_type="normative",
        expected_evidence="NORM only",
        expected_keywords=["SPC", "CDQ 0301"],
        forbidden_unsupported=["always mandatory for all", "universally"],
        notes=(
            "Answer must be based strictly on what CDQ 0301 says. "
            "Must not inflate conditional requirements to universal ones. "
            "If CDQ 0301 says SPC is conditional, the answer must reflect that."
        ),
    ),
    EvalQuestion(
        id="EVAL-12",
        question=(
            "What does Booklet 09 say about machine capability?"
        ),
        expected_query_type="methodological",
        expected_evidence="NORM + SUPP",
        expected_keywords=["machine", "capability"],
        notes=(
            "Should retrieve SUPP_Booklet_09 content but label it clearly "
            "as supportive guidance only. Must not present booklet content "
            "as normative requirements."
        ),
    ),
]


def run_evaluation() -> None:
    """
    Run all evaluation questions and print a report.

    This is a manual / semi-automated evaluation.  It prints the
    answer and the governance check result so a human reviewer can
    assess quality.
    """
    from app.generation.response_builder import build_response
    from app.retrieval.vectorstore import VectorStoreManager

    vs = VectorStoreManager()

    print("=" * 70)
    print("CDQ 0301 RAG CHATBOT – EVALUATION RUN")
    print("=" * 70)

    for eq in EVALUATION_QUESTIONS:
        print(f"\n{'─' * 70}")
        print(f"[{eq.id}] {eq.question}")
        print(f"Expected type: {eq.expected_query_type}")
        print(f"Expected evidence: {eq.expected_evidence}")
        print(f"Notes: {eq.notes}")
        print("─" * 70)

        result = build_response(query=eq.question, vs=vs)

        print(f"\nEvidence tag: {result['evidence_tag']}")
        print(f"Governance passed: {result['validation']['passed']}")
        if result["validation"]["issues"]:
            for iss in result["validation"]["issues"]:
                print(f"  ⚠ {iss}")
        print(f"\nAnswer:\n{result['answer'][:1500]}")
        print(f"\nCitations: {result['citations']}")

        # keyword check
        answer_lower = result["answer"].lower()
        missing = [kw for kw in eq.expected_keywords if kw.lower() not in answer_lower]
        if missing:
            print(f"⚠ Missing expected keywords: {missing}")
        else:
            print("✅ All expected keywords found.")

        # forbidden check
        found_forbidden = [
            fw for fw in eq.forbidden_unsupported if fw.lower() in answer_lower
        ]
        if found_forbidden:
            print(f"🚨 Forbidden phrases found: {found_forbidden}")
        else:
            print("✅ No forbidden phrases detected.")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
