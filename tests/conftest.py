import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-pretrained",
        action="store_true",
        default=False,
        help="run the tests that download real model weights and compare them with reference outputs",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-pretrained"):
        return
    skip: pytest.MarkDecorator = pytest.mark.skip(reason="downloads model weights; run with --run-pretrained")
    for item in items:
        if "pretrained" in item.keywords:
            item.add_marker(skip)
