"""Capability-aware calculation-kernel and legacy-parity tests."""

from __future__ import annotations

import hashlib

import numpy as np
from pydantic import ValidationError
import pytest

from voiage.analysis import DecisionAnalysis
from voiage.contracts.adapters import adapt_backend
from voiage.contracts.analysis import AnalysisSpec, NumericalPolicy
from voiage.contracts.capabilities import (
    BackendCapabilities,
    Capability,
    CapabilityBackend,
    KernelRequirements,
    UnsupportedCapabilityError,
    select_backend,
)
from voiage.contracts.digests import array_digest
from voiage.contracts.kernel import EvpiKernel, dispatch_calculation, run_evpi
from voiage.main_backends import get_backend


class _UnsupportedBackend:
    capabilities = BackendCapabilities(
        backend_name="limited",
        backend_version="1",
        method_families=frozenset({"evpi"}),
        dtypes=frozenset({"float32"}),
        devices=frozenset({"cpu"}),
        features=frozenset({Capability.DENSE_ARRAY}),
    )

    def calculate_evpi(self, net_benefits: np.ndarray) -> float:
        return float(net_benefits.mean())


class _JitBackend:
    capabilities = BackendCapabilities(
        backend_name="jit-capable",
        backend_version="1",
        method_families=frozenset({"evpi"}),
        dtypes=frozenset({"float64"}),
        devices=frozenset({"cpu"}),
        features=frozenset(
            {Capability.DENSE_ARRAY, Capability.DETERMINISTIC, Capability.JIT}
        ),
    )

    def calculate_evpi(self, net_benefits: np.ndarray) -> float:
        return float(net_benefits.max(axis=1).mean() - net_benefits.mean(axis=0).max())


class _UnvalidatedEmptyDeviceBackend:
    capabilities = BackendCapabilities.model_construct(
        backend_name="empty-device",
        backend_version="1",
        method_families=frozenset({"evpi"}),
        dtypes=frozenset({"float64"}),
        devices=frozenset(),
        features=frozenset({Capability.DENSE_ARRAY, Capability.DETERMINISTIC}),
    )

    def calculate_evpi(self, net_benefits: np.ndarray) -> float:
        return float(net_benefits.mean())


class _UnsafeKernel:
    kernel_id = "unsafe"
    kernel_version = "1"
    method_maturity = "experimental"

    def requirements(self, spec, policy):
        return EvpiKernel().requirements(spec, policy)

    def calculate(self, spec, inputs, *, backend, policy, context):
        return np.asarray(inputs)


class _ExperimentalKernel(_UnsafeKernel):
    def calculate(self, spec, inputs, *, backend, policy, context):
        return EvpiKernel().calculate(
            spec,
            inputs,
            backend=backend,
            policy=policy,
            context=context,
        )


def _spec() -> AnalysisSpec:
    return AnalysisSpec(
        analysis_id="evpi-kernel-001",
        decision_problem_id="decision-001",
        method_family="evpi",
        method_contract_version="1.0.0",
        strategy_names=("A", "B"),
    )


def test_backend_selection_is_capability_aware_and_fail_closed() -> None:
    policy = NumericalPolicy(
        dtype="float64",
        required_capabilities=frozenset({Capability.DETERMINISTIC}),
    )
    requirements = EvpiKernel().requirements(_spec(), policy)
    with pytest.raises(UnsupportedCapabilityError, match="No backend satisfies"):
        select_backend([_UnsupportedBackend()], requirements)


def test_backend_devices_are_non_empty_and_dispatch_fails_closed() -> None:
    with pytest.raises(ValidationError, match="devices"):
        BackendCapabilities(
            backend_name="empty-device",
            backend_version="1",
            method_families=frozenset({"evpi"}),
            dtypes=frozenset({"float64"}),
            devices=frozenset(),
        )

    with pytest.raises(UnsupportedCapabilityError, match="device:unavailable"):
        dispatch_calculation(
            EvpiKernel(),
            _spec(),
            np.ones((1, 2)),
            policy=NumericalPolicy(backend_preference=("empty-device",)),
            backends=[_UnvalidatedEmptyDeviceBackend()],
        )


def test_dispatch_requires_opt_in_and_discloses_backend_fallback() -> None:
    values = np.array([[10.0, 4.0], [2.0, 8.0]])
    strict_policy = NumericalPolicy(
        use_jit=True,
        backend_preference=("limited", "jit-capable"),
    )
    with pytest.raises(UnsupportedCapabilityError):
        dispatch_calculation(
            EvpiKernel(),
            _spec(),
            values,
            policy=strict_policy,
            backends=[_UnsupportedBackend(), _JitBackend()],
        )

    fallback = dispatch_calculation(
        EvpiKernel(),
        _spec(),
        values,
        policy=strict_policy.model_copy(update={"allow_fallback": True}),
        backends=[_UnsupportedBackend(), _JitBackend()],
    )
    assert fallback.run_context.selected_backend == "jit-capable"
    assert fallback.diagnostics.status == "degraded"
    assert fallback.diagnostics.degraded_paths == ("backend-fallback",)
    assert fallback.diagnostics.warnings[0].code == "backend_fallback"


def test_numpy_backend_adapter_declares_real_capabilities() -> None:
    backend: CapabilityBackend = adapt_backend(get_backend("numpy"))
    assert backend.capabilities.backend_name == "numpy"
    assert "evpi" in backend.capabilities.method_families
    assert Capability.DETERMINISTIC in backend.capabilities.features
    assert "float64" in backend.capabilities.dtypes


def test_evpi_kernel_preserves_legacy_scalar_numerical_result() -> None:
    values = np.array([[10.0, 4.0], [2.0, 8.0], [9.0, 3.0]])
    legacy = DecisionAnalysis(values, backend="numpy").evpi()
    envelope = run_evpi(
        values,
        spec=_spec(),
        policy=NumericalPolicy(backend_preference=("numpy",)),
    )
    assert envelope.payload.value == pytest.approx(legacy)
    assert envelope.run_context.selected_backend == "numpy"
    assert envelope.diagnostics.status == "ok"
    assert envelope.provenance.backend == "numpy"


def test_effective_policy_and_input_are_part_of_provenance() -> None:
    spec = _spec()
    result = run_evpi(
        np.array([[1.0, 2.0]], dtype=np.float64),
        spec=spec,
        policy=NumericalPolicy(dtype="float32", backend_preference=("numpy",)),
    )
    effective = spec.model_copy(update={"numerical_policy": result.numerical_policy})
    assert result.run_context.spec_digest == effective.contract_digest()
    assert result.run_context.input_digest is not None
    changed = run_evpi(
        np.array([[1.0, 3.0]], dtype=np.float64),
        spec=spec,
        policy=result.numerical_policy,
    )
    assert changed.run_context.input_digest != result.run_context.input_digest


def test_dispatch_rejects_non_contract_payloads_and_uses_kernel_maturity() -> None:
    with pytest.raises(TypeError, match="ContractModel"):
        dispatch_calculation(
            _UnsafeKernel(),
            _spec(),
            np.ones((1, 2)),
            policy=NumericalPolicy(),
            backends=[adapt_backend(get_backend("numpy"))],
        )
    experimental = dispatch_calculation(
        _ExperimentalKernel(),
        _spec().model_copy(update={"method_family": "evpi"}),
        np.ones((1, 2)),
        policy=NumericalPolicy(),
        backends=[adapt_backend(get_backend("numpy"))],
    )
    assert experimental.method_maturity == "experimental"


def test_evpi_guards_reject_wrong_method_shape_and_labels() -> None:
    wrong_method = _spec().model_copy(update={"method_family": "other"})
    with pytest.raises(ValueError, match="method_family='evpi'"):
        EvpiKernel().requirements(wrong_method, NumericalPolicy())

    with pytest.raises(ValueError, match="non-empty 2D"):
        run_evpi(np.array([]), spec=_spec())
    with pytest.raises(ValueError, match="align"):
        run_evpi(np.ones((2, 3)), spec=_spec())


def test_declared_normalized_digest_does_not_mask_calculation_input_identity() -> None:
    spec = _spec().model_copy(update={"normalized_input_digest": "0" * 64})
    first = run_evpi(np.array([[1.0, 3.0]], dtype=np.float64), spec=spec)
    second = run_evpi(np.array([[1.0, 4.0]], dtype=np.float64), spec=spec)
    assert first.run_context.input_digest == second.run_context.input_digest == "0" * 64
    assert (
        first.provenance.details["calculation_input_digest"]
        != second.provenance.details["calculation_input_digest"]
    )
    warning = next(
        item
        for item in first.diagnostics.warnings
        if item.code == "normalized_input_provenance"
    )
    assert "declared" in warning.message.lower()


def test_backend_descriptor_json_preserves_sorted_capability_sets() -> None:
    capabilities = BackendCapabilities(
        backend_name="synthetic",
        backend_version="1",
        method_families=frozenset({"evppi", "evpi"}),
        dtypes=frozenset({"float64", "float32"}),
        devices=frozenset({"cuda", "cpu"}),
        features=frozenset({Capability.JIT, Capability.DETERMINISTIC}),
    )
    serialized = capabilities.model_dump(mode="json")
    assert serialized["method_families"] == ["evpi", "evppi"]
    assert serialized["dtypes"] == ["float32", "float64"]
    assert serialized["devices"] == ["cpu", "cuda"]
    assert serialized["features"] == ["deterministic", "jit"]
    assert BackendCapabilities.model_validate_json(capabilities.model_dump_json()) == (
        capabilities
    )


def test_kernel_requirements_json_preserves_sorted_required_features() -> None:
    requirements = KernelRequirements(
        method_family="evpi",
        dtype="float64",
        required_features=frozenset({Capability.JIT, Capability.DETERMINISTIC}),
    )
    assert requirements.model_dump(mode="json")["required_features"] == [
        "deterministic",
        "jit",
    ]
    assert KernelRequirements.model_validate_json(requirements.model_dump_json()) == (
        requirements
    )


def test_selection_returns_first_capable_backend_in_preference_order() -> None:
    first, second = _JitBackend(), _JitBackend()
    requirements = KernelRequirements(
        method_family="evpi",
        dtype="float64",
        required_features=frozenset({Capability.JIT}),
    )
    assert select_backend([_UnsupportedBackend(), first, second], requirements) is first
    assert select_backend([second, first], requirements) is second


def test_selection_reports_complete_ordered_failure_reasons() -> None:
    requirements = KernelRequirements(
        method_family="evpi",
        dtype="float64",
        device="cpu",
        required_features=frozenset({Capability.JIT}),
    )
    with pytest.raises(UnsupportedCapabilityError) as error:
        select_backend(
            [_UnsupportedBackend(), _UnvalidatedEmptyDeviceBackend()], requirements
        )
    assert str(error.value) == (
        "No backend satisfies kernel requirements (limited: dtype:float64, "
        "capability:jit; empty-device: device:unavailable, device:cpu, capability:jit)"
    )
    with pytest.raises(UnsupportedCapabilityError) as empty:
        select_backend([], requirements)
    assert (
        str(empty.value) == "No backend satisfies kernel requirements (no candidates)"
    )


def test_array_digest_is_layout_invariant_but_binds_dtype_shape_and_values() -> None:
    values = np.array([[1, 2], [3, 4]], dtype="<i2")
    noncontiguous = np.array([[1, 99, 2, 99], [3, 99, 4, 99]], dtype="<i2")[:, ::2]
    assert not noncontiguous.flags.c_contiguous
    expected = hashlib.sha256(
        b'{"dtype":"<i2","shape":[2,2]}\0\x01\x00\x02\x00\x03\x00\x04\x00'
    ).hexdigest()
    assert array_digest(values) == expected
    assert array_digest(np.asfortranarray(values)) == expected
    assert array_digest(noncontiguous) == expected
    assert array_digest(values.astype("<i4")) != expected
    assert array_digest(values.reshape(1, 4)) != expected
    assert array_digest(values + 1) != expected
