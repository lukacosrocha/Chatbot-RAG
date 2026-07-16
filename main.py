#!/usr/bin/env python3
"""
CDQ 0301 RAG Chatbot – main entry point.

Usage:
    python main.py --ingest             Scan & ingest documents from SOURCE_FOLDER
    python main.py --evaluate           Run evaluation questions → CSV export
    python main.py --debug "question"   Run one question in full debug/transparency mode
    python main.py --ui                 Launch Streamlit UI
    python main.py --gui                Launch desktop GUI (CustomTkinter)
    python main.py --version            Show version
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CDQ 0301 RAG Chatbot – thesis-quality local RAG system"
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Scan SOURCE_FOLDER and ingest all documents into the vector store",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the evaluation question set, print report, and export CSV",
    )
    parser.add_argument(
        "--debug",
        type=str,
        metavar="QUESTION",
        help="Run a single question in debug mode with full transparency report",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the Streamlit chat UI",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the desktop GUI (CustomTkinter window)",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print version and exit",
    )
    args = parser.parse_args()

    if args.version:
        from app import __version__
        print(f"CDQ 0301 RAG Chatbot v{__version__}")
        return

    if args.ingest:
        from app.ingestion.pipeline import run_ingestion
        n = run_ingestion()
        print(f"\n✅ Ingestion complete – {n} chunks stored.")
        return

    if args.evaluate:
        from app.evaluation.runner import run_evaluation_with_export
        csv_path = run_evaluation_with_export()
        print(f"\n📄 CSV exported to: {csv_path}")
        return

    if args.debug:
        from app.evaluation.runner import run_debug_query, print_debug_report
        dr = run_debug_query(args.debug)
        print_debug_report(dr)
        return

    if args.ui:
        ui_path = Path(__file__).parent / "app" / "ui" / "streamlit_app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui_path)])
        return

    if args.gui:
        from app.ui.desktop_app import launch_desktop_gui
        launch_desktop_gui()
        return

    # default: show help
    parser.print_help()


if __name__ == "__main__":
    main()
