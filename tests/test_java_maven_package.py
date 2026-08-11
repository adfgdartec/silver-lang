from pathlib import Path
import re
import xml.etree.ElementTree as ET
import pytest


ROOT = Path(__file__).resolve().parents[1]
POM = ROOT / "pom.xml"
NS = {"m": "http://maven.apache.org/POM/4.0.0"}

pytestmark = pytest.mark.skipif(
    not POM.exists(), reason="optional Java/Maven package is not present in this checkout"
)


def _text(path: str) -> str:
    value = ET.parse(POM).getroot().findtext(path, namespaces=NS)
    assert value is not None
    return value


def test_maven_coordinates_are_valid_for_github_packages():
    group_id = _text("m:groupId")
    artifact_id = _text("m:artifactId")
    version = _text("m:version")
    package_dir = ROOT / "src/main/java/dev/silver"

    assert group_id == "dev.silver"
    assert artifact_id == "silver-lang"
    assert re.fullmatch(r"[a-z0-9-]+", artifact_id)
    assert version == "0.1.0-SNAPSHOT"
    assert package_dir.exists()


def test_pom_targets_github_maven_registry_from_attached_docs():
    url = _text("m:distributionManagement/m:repository/m:url")
    repo_id = _text("m:distributionManagement/m:repository/m:id")
    compiler_release = _text("m:properties/m:maven.compiler.release")

    assert repo_id == "github"
    assert url == "https://maven.pkg.github.com/adfgdartec/silver.sv"
    assert compiler_release == "26"


def test_java_package_has_public_runtime_api():
    silver = (ROOT / "src/main/java/dev/silver/Silver.java").read_text(encoding="utf-8")
    report = (ROOT / "src/main/java/dev/silver/SilverReport.java").read_text(
        encoding="utf-8"
    )
    trace = (ROOT / "src/main/java/dev/silver/TraceLog.java").read_text(
        encoding="utf-8"
    )

    assert "package dev.silver;" in silver
    assert "public static SilverReport explain" in silver
    assert "public static long run" in silver
    assert "public record SilverReport" in report
    assert "public String digest()" in trace


def test_java_ml_package_has_actual_training_code_and_efficiency_contract():
    ml_root = ROOT / "src/main/java/dev/silver/ml"
    classifier = (ml_root / "MlpClassifier.java").read_text(encoding="utf-8")
    layer = (ml_root / "DenseLayer.java").read_text(encoding="utf-8")
    compiler = (ml_root / "SilverMlCompiler.java").read_text(encoding="utf-8")
    program = (ml_root / "SilverMlProgram.java").read_text(encoding="utf-8")
    graph = (ml_root / "ModelGraph.java").read_text(encoding="utf-8")
    helpers = (ml_root / "SilverMl.java").read_text(encoding="utf-8")
    smoke = (ROOT / "src/test/java/dev/silver/SilverMlSmoke.java").read_text(
        encoding="utf-8"
    )
    silver_source = (ROOT / "examples/java_ml_diagnostic.sv").read_text(
        encoding="utf-8"
    )

    assert "package dev.silver.ml;" in classifier
    assert "public TrainingResult train" in classifier
    assert "private static void softmaxInto" in classifier
    assert "double[] weights" in layer
    assert "double[] gradientInput" in layer
    assert "for (int" in classifier
    assert "for (int" in layer
    assert "List<Double>" not in classifier + layer
    assert "DoubleStream" not in classifier + layer
    assert "org.tensorflow" not in classifier + layer
    assert "pytorch" not in (classifier + layer).lower()
    assert "public SilverMlProgram compile" in compiler
    assert "model diagnostic_classifier:" in silver_source
    assert "features protein_signal" in silver_source
    assert "layer dense 8 relu" in silver_source
    assert "layer dense 3 softmax" in silver_source
    assert "public SilverMlRun train()" in program
    assert "record ModelGraph" in graph
    assert "compileAndTrain" in helpers
    assert "trainDiagnosticDemo" in helpers
    assert "SilverMl.compileAndTrain" in smoke
    assert "run.graph().parameterCount()" in smoke
    assert "result.improved()" in smoke
    assert "result.accuracy()" in smoke


def test_maven_test_phase_runs_language_and_ml_smoke_classes():
    root = ET.parse(POM).getroot()
    pom_text = POM.read_text(encoding="utf-8")

    assert (
        root.find(".//m:artifactId[.='exec-maven-plugin']", namespaces=NS) is not None
    )
    assert "<mainClass>dev.silver.SilverSmoke</mainClass>" in pom_text
    assert "<mainClass>dev.silver.SilverMlSmoke</mainClass>" in pom_text
    assert "<mainClass>dev.silver.SilverParitySmoke</mainClass>" in pom_text


def test_java_package_mirrors_existing_python_module_surface():
    expected = {
        "foundation": ROOT / "src/main/java/dev/silver/foundation/Foundation.java",
        "ast": ROOT / "src/main/java/dev/silver/ast/SilverAst.java",
        "lexer": ROOT / "src/main/java/dev/silver/lexer/SilverLexer.java",
        "parser": ROOT / "src/main/java/dev/silver/parser/SilverParser.java",
        "modules": ROOT / "src/main/java/dev/silver/modules/ModuleSystem.java",
        "bytecode": ROOT / "src/main/java/dev/silver/bytecode/Bytecode.java",
        "compiler": ROOT / "src/main/java/dev/silver/compiler/CompilerPipeline.java",
        "vm": ROOT / "src/main/java/dev/silver/vm/SilverVm.java",
        "runtime": ROOT / "src/main/java/dev/silver/runtime/RuntimeSystem.java",
        "agents": ROOT / "src/main/java/dev/silver/agents/Agents.java",
        "pkg": ROOT / "src/main/java/dev/silver/pkg/SilverPkg.java",
        "application": ROOT
        / "src/main/java/dev/silver/application/ApplicationStack.java",
        "ide": ROOT / "src/main/java/dev/silver/ide/SilverIde.java",
        "db": ROOT / "src/main/java/dev/silver/db/SilverDb.java",
        "frameworks": ROOT / "src/main/java/dev/silver/frameworks/Frameworks.java",
    }
    for path in expected.values():
        assert path.exists(), path

    foundation = expected["foundation"].read_text(encoding="utf-8")
    runtime = expected["runtime"].read_text(encoding="utf-8")
    agents = expected["agents"].read_text(encoding="utf-8")
    bytecode = expected["bytecode"].read_text(encoding="utf-8")
    compiler = expected["compiler"].read_text(encoding="utf-8")
    vm = expected["vm"].read_text(encoding="utf-8")
    tensor = (ROOT / "src/main/java/dev/silver/ml/Tensor.java").read_text(
        encoding="utf-8"
    )
    autodiff = (ROOT / "src/main/java/dev/silver/ml/Autodiff.java").read_text(
        encoding="utf-8"
    )
    graph = (ROOT / "src/main/java/dev/silver/ml/TensorGraphOptimizer.java").read_text(
        encoding="utf-8"
    )
    smoke = (ROOT / "src/test/java/dev/silver/SilverParitySmoke.java").read_text(
        encoding="utf-8"
    )

    assert "record RuntimeGraph" in foundation
    assert "record ExecutionTraceEvent" in foundation
    assert "record SilverError" in foundation
    assert "record AllocationRecord" in foundation
    assert "topologicalOrder" in foundation
    assert "class MemoryManager" in runtime
    assert "class DeterministicScheduler" in runtime
    assert "class AgentWorkflow" in agents
    assert "verifyReplay" in agents
    assert "enum Opcode" in bytecode
    assert "class BytecodeValidator" in bytecode
    assert "enum IROp" in compiler
    assert "class Optimizer" in compiler
    assert "class VirtualMachine" in vm
    assert "public void backward" in tensor
    assert "public Map<String, Object> inspect" in tensor
    assert "public static Tensor conv2d" in tensor
    assert "gradientCheck" in autodiff
    assert "fusionPlan" in graph
    assert "languageCompilerAndVm" in smoke
    assert "foundationRuntimeAndScheduler" in smoke
    assert "tensorsAutodiffAndFrameworks" in smoke
    assert "agentsReplayAndGraphs" in smoke
    assert "packageApplicationIdeDbAndModules" in smoke


def test_github_packages_docs_and_workflow_are_present():
    settings = (ROOT / "settings.github.example.xml").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/maven-publish.yml").read_text(
        encoding="utf-8"
    )
    docs = (ROOT / "docs/java/maven-package.md").read_text(encoding="utf-8")

    assert "YOUR_CLASSIC_PAT_WITH_PACKAGES_SCOPE" in settings
    assert "https://maven.pkg.github.com/adfgdartec/silver.sv" in settings
    assert "mvn -B deploy" in workflow
    assert "GITHUB_TOKEN" in workflow
    assert "<artifactId>silver-lang</artifactId>" in docs
    assert "Java 26" in docs
    assert "SilverMl.compileAndTrain" in docs
    assert "model diagnostic_classifier:" in docs
