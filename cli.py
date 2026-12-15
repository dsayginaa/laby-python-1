import argparse
import json
from pathlib import Path

from school_lab.acceptance import MemoryRepository, SubmissionService
from school_lab.importer import import_jsonl, write_manifest
from school_lab.models import AnalysisContext, Assignment
from school_lab.analysis import AnalysisService, AnalyzerRegistry, BaselineAnalyzer, StubAnalyzer


def main() -> None:
    parser = argparse.ArgumentParser(description="Учебный импорт и запуск анализатора")
    commands = parser.add_subparsers(dest="command", required=True)
    import_cmd = commands.add_parser("import")
    import_cmd.add_argument("file", type=Path)
    analyze_cmd = commands.add_parser("analyze-demo")
    analyze_cmd.add_argument("file", type=Path)
    args = parser.parse_args()

    repository = MemoryRepository()
    service = SubmissionService(repository)
    result = import_jsonl(args.file, service)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.command == "import":
        write_manifest(Path("manifest.json"), list(repository.items.values()))
        print("Manifest записан в manifest.json")
        return

    if not repository.items:
        print("Нет корректных записей для анализа")
        return
    assignment_id = next(iter(repository.items.values())).assignment_id
    context = AnalysisContext(Assignment(assignment_id, "from typing import Iterable", ("Есть функция solve",)))
    registry = AnalyzerRegistry()
    registry.register("baseline", BaselineAnalyzer)
    registry.register("model-stub", StubAnalyzer)
    analysis = AnalysisService(repository, registry)
    first_id = next(iter(repository.items))
    for name in ("baseline", "model-stub"):
        report = analysis.run(first_id, name, context)
        print(name + ": " + report.findings[0].explanation)


if __name__ == "__main__":
    main()
