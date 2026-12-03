"""Experiment 66: typed-confidence regression, revision 2.

Preserves the five historical regression suites and all
eleven original service boundary assertions.

Adds four checks for the current question-planning
and retrieval interface.

Uses a synthetic document and mocked provider responses.
No live model requests are required.
"""

from __future__ import annotations

import copy
import json

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, call, patch


SUITES = (
    (
        "Experiment 60: retrieval regression",
        "experiments.experiment_60_regression_suite",
        "main",
    ),
    (
        "Experiment 62: answer type",
        "experiments.experiment_62_answer_type_inference",
        "run_validation",
    ),
    (
        "Experiment 63: candidate validation",
        "experiments.experiment_63_candidate_type_validation",
        "run_validation",
    ),
    (
        "Experiment 64: confidence scoring",
        "experiments.experiment_64_confidence_scoring",
        "run_validation",
    ),
    (
        "Experiment 65: service metadata",
        "experiments.experiment_65_service_confidence_integration",
        "main",
    ),
)


def _region(
    region_id: int,
    text: str,
    confidence: float = 0.98,
) -> dict:

    return {
        "evidence_item_id": f"test_doc:ocr_region:{region_id}",
        "document_id": "test_doc",
        "item_type": "ocr_region",
        "content": {
            "region_id": region_id,
            "text": text,
            "confidence": confidence,
        },
    }


def _payment_packet() -> dict:

    return {
        "question": "What is the payment date?",
        "answer_mode": "raw_ocr_spatial_candidates",
        "evidence": [
            _region(1, "Payment Date"),
            _region(2, "115/09/21"),
        ],
        "spatial_candidates": [
            {
                "document_id": "test_doc",
                "label_region_id": 1,
                "candidate_region_id": 2,
                "spatial_direction": "table_column_below",
                "relationship": "spatial_candidate_not_verified",
            }
        ],
        "ambiguities": [],
    }


def _ambiguous_packet() -> dict:

    return {
        "question": "What is the total?",
        "answer_mode": "raw_ocr_spatial_candidates",
        "evidence": [
            _region(3, "TOTAL"),
            _region(4, "310"),
            _region(5, "500"),
        ],
        "spatial_candidates": [
            {
                "document_id": "test_doc",
                "label_region_id": 3,
                "candidate_region_id": candidate_id,
                "spatial_direction": "same_row_right",
                "relationship": "spatial_candidate_not_verified",
            }
            for candidate_id in (4, 5)
        ],
        "ambiguities": [
            {
                "document_id": "test_doc",
                "label_region_id": 3,
                "candidate_region_ids": [4, 5],
                "candidate_count": 2,
                "reason": "multiple_plausible_spatial_values",
            }
        ],
    }


def _empty_packet(question: str) -> dict:

    return {
        "question": question,
        "answer_mode": "no_answer",
        "evidence": [],
        "spatial_candidates": [],
        "ambiguities": [],
    }


def _synthetic_document() -> dict:

    values = [
        (1, "Payment Date"),
        (2, "115/09/21"),
        (3, "TOTAL"),
        (4, "310"),
        (5, "500"),
    ]

    return {
        "document_id": "test_doc",
        "schema_version": "test",
        "document_type": "unclassified",
        "records": [],
        "fields": [],
        "controls": [],
        "free_text": [],
        "evidence": [
            {
                "evidence_type": "ocr_region",
                "region_id": region_id,
                "text": text,
                "confidence": 0.98,
                "bbox": {
                    "x": 10,
                    "y": region_id * 20,
                    "width": 100,
                    "height": 15,
                },
            }
            for region_id, text in values
        ],
    }


def _load_synthetic_fixture(
    self,
    document_paths=None,
):

    self.documents = [
        _synthetic_document()
    ]

    self.corpus = []

    self.structured_documents = {
        "test_doc": {
            "fields": [
                {
                    "label": "Payment Date",
                    "value": "115/09/21",
                    "evidence_item_ids": [
                        "test_doc:ocr_region:1",
                        "test_doc:ocr_region:2",
                    ],
                }
            ],
            "records": [],
            "free_text": [],
        }
    }


def run_service_boundary_checks() -> bool:

    """Exercise the real answer path with synthetic inputs."""

    import services.document_qa_service as qa

    questions = [
        "What is the total?",
        "What is the payment date?",
        "What is the customer name?",
    ]

    packets = {
        questions[0]: _ambiguous_packet(),
        questions[1]: _payment_packet(),
        questions[2]: _empty_packet(questions[2]),
    }

    answer_calls = []
    planning_calls = []

    client = Mock()

    def fake_planning_request(**kwargs):

        payload = json.loads(
            kwargs["messages"][1]["content"]
        )

        planning_calls.append(payload)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({
                            "focused_question": payload["question"]
                        })
                    )
                )
            ]
        )

    client.chat.completions.create.side_effect = (
        fake_planning_request
    )

    def fake_answer_request(packet):

        answer_calls.append(
            packet["question"]
        )

        return {
            "answer": "115/09/21",
            "evidence_item_ids": [
                "test_doc:ocr_region:1",
                "test_doc:ocr_region:2",
            ],
            "uncertainty": None,
            "usage": {},
        }

    def fake_packet_builder(
        question,
        retrieval_question=None,
    ):

        return copy.deepcopy(
            packets[question]
        )

    checks = []

    # Run the actual constructor while replacing only
    # external client creation and document loading.

    with patch.object(
        qa,
        "Groq",
        return_value=client,
    ), patch.object(
        qa.DocumentQAService,
        "_load_documents",
        _load_synthetic_fixture,
    ):

        service = qa.DocumentQAService(
            model="simulated-model",
            api_key="offline-test-only",
            document_paths=["synthetic-test-only.json"],
        )

    original_documents = copy.deepcopy(
        service.documents
    )

    with patch.object(
        service,
        "_call_groq",
        side_effect=fake_answer_request,
    ), patch.object(
        service,
        "build_llm_packet",
        side_effect=fake_packet_builder,
    ) as packet_mock:

        # ------------------------------------------
        # ORIGINAL CHECKS 1-3: Ambiguous evidence
        # ------------------------------------------

        blocked = service.answer(
            questions[0]
        )

        checks.extend([
            (
                "ambiguity remains ungrounded",
                blocked.get("grounded") is False,
            ),
            (
                "ambiguity retains low confidence",
                blocked.get("confidence_level") == "low",
            ),
            (
                "ambiguity blocked before answer generation",
                len(answer_calls) == 0,
            ),
        ])

        # ------------------------------------------
        # ORIGINAL CHECKS 4-8: Grounded date
        # ------------------------------------------

        grounded = service.answer(
            questions[1]
        )

        checks.extend([
            (
                "date answer is grounded",
                grounded.get("grounded") is True,
            ),
            (
                "date type is preserved",
                grounded.get("answer_type") == "date",
            ),
            (
                "date has numeric heuristic score",
                isinstance(
                    grounded.get("confidence_score"),
                    (float, int),
                ),
            ),
            (
                "date invokes simulated answer generation once",
                len(answer_calls) == 1,
            ),
            (
                "date cites supplied value",
                any(
                    item.get("evidence_item_id")
                    == "test_doc:ocr_region:2"
                    for item in grounded.get("evidence", [])
                ),
            ),
        ])

        # ------------------------------------------
        # ORIGINAL CHECKS 9-11: Insufficient evidence
        # ------------------------------------------

        unanswered = service.answer(
            questions[2]
        )

        checks.extend([
            (
                "no evidence remains ungrounded",
                unanswered.get("grounded") is False,
            ),
            (
                "no evidence has low confidence",
                unanswered.get("confidence_level") == "low",
            ),
            (
                "no evidence makes no additional answer request",
                len(answer_calls) == 1,
            ),
        ])

        # ------------------------------------------
        # NEW CHECKS 12-15: Current architecture
        # ------------------------------------------

        checks.extend([
            (
                "planning stage executed for all three questions",
                [
                    item["question"]
                    for item in planning_calls
                ] == questions
                and client.chat.completions.create.call_count == 3,
            ),
            (
                "planning context contains only synthetic document",
                len(planning_calls) == 3
                and all(
                    [
                        doc.get("document_id")
                        for doc in item.get("document_context", [])
                    ] == ["test_doc"]
                    for item in planning_calls
                ),
            ),
            (
                "retrieval receives original and focused questions",
                packet_mock.call_args_list == [
                    call(question, question)
                    for question in questions
                ],
            ),
            (
                "synthetic source OCR evidence unchanged",
                service.documents == original_documents,
            ),
        ])

    print("\n" + "=" * 88)
    print("EXPERIMENT 66: MOCKED SERVICE BOUNDARY CHECKS")
    print("=" * 88)

    for name, passed in checks:

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    passed_count = sum(
        bool(value)
        for _, value in checks
    )

    print()
    print("Original assertions retained: 11")
    print("New architecture assertions: 4")
    print("Simulated planning requests:", len(planning_calls))
    print("Simulated answer requests:", len(answer_calls))

    print(
        f"RESULT: {passed_count}/{len(checks)} checks passed"
    )

    return (
        len(checks) == 15
        and all(passed for _, passed in checks)
    )


def main() -> int:

    suite_results = []

    print("=" * 88)
    print("EXPERIMENT 66: FULL LOCAL TYPED-CONFIDENCE REGRESSION")
    print("REVISION 2 - CURRENT SERVICE COMPATIBILITY")
    print("=" * 88)

    for title, module_name, function_name in SUITES:

        print(f"\n--- {title} ---")

        try:

            module = import_module(
                module_name
            )

            status = getattr(
                module,
                function_name,
            )()

            ok = status == 0

        except Exception as exc:

            ok = False

            print(
                f"[ERROR] {type(exc).__name__}: {exc}"
            )

        suite_results.append(
            (title, ok)
        )

    try:

        boundary_ok = (
            run_service_boundary_checks()
        )

    except Exception as exc:

        boundary_ok = False

        print(
            "[ERROR] Service boundary checks:",
            type(exc).__name__,
            str(exc),
        )

    print("\n" + "=" * 88)
    print("EXPERIMENT 66 SUMMARY")
    print("=" * 88)

    for title, passed in suite_results:

        print(
            f"[{'PASS' if passed else 'FAIL'}] {title}"
        )

    print(
        f"[{'PASS' if boundary_ok else 'FAIL'}] "
        "Mocked service boundary checks"
    )

    count = (
        sum(
            passed
            for _, passed in suite_results
        )
        + int(boundary_ok)
    )

    total = len(suite_results) + 1

    print(f"OVERALL: {count}/{total} suites passed")
    print("Live provider evaluation: Not performed")

    return 0 if count == total else 1


if __name__ == "__main__":

    raise SystemExit(main())