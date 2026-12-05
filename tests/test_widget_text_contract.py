"""Check widget input parsing without requiring a notebook frontend."""

from types import SimpleNamespace

import numpy as np
import pytest

from voiage.widgets import voi_widgets


@pytest.fixture
def text_widget() -> voi_widgets.VOIAnalysisWidget:
    """Provide the text fields used by the parser without opening a widget."""
    widget = voi_widgets.VOIAnalysisWidget.__new__(voi_widgets.VOIAnalysisWidget)
    widget.net_benefits_text = SimpleNamespace(value="")
    widget.parameters_text = SimpleNamespace(value="")
    widget.net_benefits = None
    widget.parameters = None
    return widget


def test_widget_requires_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a clear installation hint when notebook widgets are unavailable."""
    monkeypatch.setattr(voi_widgets, "HAS_WIDGETS", False)
    with pytest.raises(ImportError, match="ipywidgets is required"):
        voi_widgets.VOIAnalysisWidget()


def test_net_benefit_text_preserves_values(
    text_widget: voi_widgets.VOIAnalysisWidget,
) -> None:
    text_widget.net_benefits_text.value = "1.0, 2.0, 3.0\n4.0, 5.0, 6.0"
    text_widget._parse_net_benefits_text()

    assert text_widget.net_benefits is not None
    np.testing.assert_array_equal(
        text_widget.net_benefits.numpy_values,
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    )


@pytest.mark.parametrize(
    ("source", "first", "second"),
    [
        ("param1: 1.0\nparam2: 2.0\nparam1: 1.5\nparam2: 2.5", "param1", "param2"),
        ("1.0, 2.0\n1.5, 2.5", "param_0", "param_1"),
    ],
)
def test_parameter_text_preserves_named_samples(
    text_widget: voi_widgets.VOIAnalysisWidget,
    source: str,
    first: str,
    second: str,
) -> None:
    text_widget.parameters_text.value = source
    text_widget._parse_parameters_text()

    assert text_widget.parameters is not None
    np.testing.assert_array_equal(text_widget.parameters.parameters[first], [1.0, 1.5])
    np.testing.assert_array_equal(text_widget.parameters.parameters[second], [2.0, 2.5])


def test_invalid_net_benefit_text_is_rejected(
    text_widget: voi_widgets.VOIAnalysisWidget,
) -> None:
    text_widget.net_benefits_text.value = "1.0, not-a-number"
    with pytest.raises(ValueError, match="Error parsing net benefits"):
        text_widget._parse_net_benefits_text()


def test_invalid_parameter_text_is_rejected(
    text_widget: voi_widgets.VOIAnalysisWidget,
) -> None:
    text_widget.parameters_text.value = "param1: not-a-number"
    with pytest.raises(ValueError, match="Error parsing parameters"):
        text_widget._parse_parameters_text()


def test_widget_factory_displays_created_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The factory displays and returns its constructed widget without a frontend."""

    class StubWidget:
        def __init__(self) -> None:
            self.display_calls = 0

        def display(self) -> None:
            self.display_calls += 1

    monkeypatch.setattr(voi_widgets, "VOIAnalysisWidget", StubWidget)
    widget = voi_widgets.create_voi_widget()

    assert isinstance(widget, StubWidget)
    assert widget.display_calls == 1
