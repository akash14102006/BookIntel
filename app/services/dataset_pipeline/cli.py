import os
import sys
import json
import argparse
import logging
from .pipeline_runner import DatasetPipelineRunner
from .pdf_analyzer import OCRPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DatasetPipelineCLI")

def main():
    parser = argparse.ArgumentParser(description="Production Pipeline: Scanned PDF -> PaddleOCR/PPStructure -> Fine-Tuning JSONL")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: process
    proc_parser = subparsers.add_parser("process", help="Process PDF through full document intelligence and dataset pipeline")
    proc_parser.add_argument("--input", "-i", required=True, help="Path to input PDF document")
    proc_parser.add_argument("--output", "-o", default="artifacts/documents", help="Base output directory for artifacts")
    proc_parser.add_argument("--policy", choices=["AUTO", "FORCE", "DISABLE"], default="AUTO", help="OCR policy")
    proc_parser.add_argument("--device", choices=["cpu", "cuda", "gpu"], default="cpu", help="Compute device")
    proc_parser.add_argument("--max-pages", type=int, default=None, help="Optional max pages to process for testing")

    # Subcommand: report
    rep_parser = subparsers.add_parser("report", help="Display report and statistics from an artifact directory")
    rep_parser.add_argument("--dir", "-d", required=True, help="Directory of processed document artifacts")

    args = parser.parse_args()

    if args.command == "process":
        if not os.path.exists(args.input):
            logger.error(f"Input file not found: {args.input}")
            sys.exit(1)

        runner = DatasetPipelineRunner(
            output_base_dir=args.output,
            ocr_policy=OCRPolicy(args.policy),
            ocr_device=args.device
        )
        report = runner.run_pipeline(args.input, max_pages=args.max_pages)
        print("\n" + "=" * 60)
        print("PIPELINE EXECUTION SUMMARY")
        print("=" * 60)
        print(json.dumps(report, indent=2))

    elif args.command == "report":
        report_file = os.path.join(args.dir, "processing_report.json")
        manifest_file = os.path.join(args.dir, "dataset_manifest.json")

        if os.path.exists(report_file):
            with open(report_file, 'r', encoding='utf-8') as f:
                rep = json.load(f)
            print("\n--- Processing Report ---")
            print(json.dumps(rep, indent=2))

        if os.path.exists(manifest_file):
            with open(manifest_file, 'r', encoding='utf-8') as f:
                man = json.load(f)
            print("\n--- Dataset Manifest ---")
            print(json.dumps(man, indent=2))

if __name__ == "__main__":
    main()
