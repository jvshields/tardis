"""Run nonthermal helium equilibrium with an edge-aligned photosphere."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from astropy import units as u

from tardis.energy_input.gamma_ray_transport import (
    calculate_ejecta_velocity_volume,
)
from tardis.io.configuration.config_reader import Configuration
from tardis.io.model.csvy import load_csvy
from tardis.model.geometry.radial1d_homologous import HomologousRadial1DGeometry
from tardis.opacities.opacity_state import OpacityState
from tardis.plasma.equilibrium.inputs import FixedRateState
from tardis.plasma.radiation_field import DilutePlanckianRadiationField
from tardis.workflows.high_energy.deposition import (
    DepositionState,
    prepare_deposition_state,
)
from tardis.workflows.high_energy.tardis_he_workflow import (
    TARDISHEWorkflow,
    TARDISHEWorkflowResult,
)
from tardis.workflows.nonthermal_helium_workflow import (
    HighEnergySettings,
    NonthermalHeliumOpticalWorkflow,
    NonthermalHeliumPlasmaSolver,
)
from tardis.workflows.util import get_tau_integ

logger = logging.getLogger(__name__)
_GRID_RTOL = 1e-12
_VELOCITY_UNIT = u.cm / u.s


@dataclass(frozen=True)
class _BoundaryDecision:
    next_shell_idx: int
    status: str
    adjacent_delta_tau: float | None = None


def _select_boundary(
    optical_depths: npt.NDArray[np.float64],
    inner_shell_idx: int,
    first_shell_idx: int,
    target_optical_depth: float,
    adjacent_delta_tau: float | None = None,
) -> _BoundaryDecision:
    """Choose an edge without extrapolating optical depths across the grid."""
    tau = np.asarray(optical_depths)
    if (
        tau.ndim != 1
        or not tau.size
        or not np.isfinite(tau).all()
        or np.any(tau < 0)
        or np.any(np.diff(tau) > 0)
    ):
        raise ValueError(
            "Photosphere selection requires finite, nonnegative, outward "
            "nonincreasing optical depths on the active shell edges."
        )
    exact = np.flatnonzero(tau == target_optical_depth)
    if exact.size:
        return (
            _BoundaryDecision(inner_shell_idx, "stable")
            if exact[-1] == 0
            else _BoundaryDecision(inner_shell_idx + 1, "outward")
        )

    if tau[0] < target_optical_depth:
        # After choosing the outer end of a bracket, that move removes the
        # deeper sample. Keep only the last measured contribution of the
        # omitted adjacent shell, and re-test it with the fresh active tau.
        if adjacent_delta_tau is not None and tau[0] > 0:
            deeper_tau = tau[0] + adjacent_delta_tau
            if (
                deeper_tau > target_optical_depth
                and np.log(target_optical_depth / tau[0])
                <= np.log(deeper_tau / target_optical_depth) + _GRID_RTOL
            ):
                return _BoundaryDecision(
                    inner_shell_idx,
                    "stable_adjacent_bracket",
                    adjacent_delta_tau,
                )
        return (
            _BoundaryDecision(inner_shell_idx - 1, "probe_inward")
            if inner_shell_idx > first_shell_idx
            else _BoundaryDecision(inner_shell_idx, "coverage_limited")
        )

    below_target = np.flatnonzero(tau < target_optical_depth)
    if not below_target.size:
        # The fixed outer edge is not an admissible photosphere. Approach
        # the last usable edge, but do not count convergence there.
        return (
            _BoundaryDecision(inner_shell_idx, "resolution_limited")
            if tau.size == 1
            else _BoundaryDecision(inner_shell_idx + 1, "outward_unbracketed")
        )

    outer_idx = below_target[0]
    deeper_idx = outer_idx - 1
    deeper_error = np.log(tau[deeper_idx] / target_optical_depth)
    use_outer = (
        tau[outer_idx] > 0
        and np.log(target_optical_depth / tau[outer_idx])
        <= deeper_error + _GRID_RTOL
    )
    chosen_idx = outer_idx if use_outer else deeper_idx
    if chosen_idx == 0:
        return _BoundaryDecision(inner_shell_idx, "stable")
    witness = float(tau[0] - tau[1]) if chosen_idx == 1 and use_outer else None
    return _BoundaryDecision(inner_shell_idx + 1, "outward", witness)


class _MovingNonthermalOpticalWorkflow(NonthermalHeliumOpticalWorkflow):
    """Specialize optical iteration and rebuild state only on an edge move."""

    def __new__(
        cls,
        configuration: Configuration,
        first_shell_idx: int,
        high_energy_idx_offset: int,
        plasma_coupling_solver: NonthermalHeliumPlasmaSolver,
        mean_optical_depth: str,
        target_optical_depth: float,
        enable_virtual_packet_logging: bool = False,
        log_level: str | None = None,
        specific_log_level: str | None = None,
        show_progress_bars: bool = True,
        show_convergence_plots: bool = False,
        convergence_plots_kwargs: Mapping[str, object] | None = None,
        continuum_interaction_species: Collection[str] = ("He I", "He II"),
        case_b_species: Collection[tuple[int, int]] = (),
        include_hydrogen: bool = False,
        chi_0_species: tuple[int, int] = (20, 2),
    ) -> Self:
        """Allocate without a second plasma initialization by the HDF mixin.

        The constructor arguments are consumed by ``__init__`` only.
        """
        instance = object.__new__(cls)
        instance.optional_hdf_properties = []
        return instance

    def __init__(
        self,
        configuration: Configuration,
        first_shell_idx: int,
        high_energy_idx_offset: int,
        plasma_coupling_solver: NonthermalHeliumPlasmaSolver,
        mean_optical_depth: str,
        target_optical_depth: float,
        enable_virtual_packet_logging: bool = False,
        log_level: str | None = None,
        specific_log_level: str | None = None,
        show_progress_bars: bool = True,
        show_convergence_plots: bool = False,
        convergence_plots_kwargs: Mapping[str, object] | None = None,
        continuum_interaction_species: Collection[str] = ("He I", "He II"),
        case_b_species: Collection[tuple[int, int]] = (),
        include_hydrogen: bool = False,
        chi_0_species: tuple[int, int] = (20, 2),
    ) -> None:
        """Initialize optical transport and its moving-boundary state."""
        super().__init__(
            configuration,
            enable_virtual_packet_logging=enable_virtual_packet_logging,
            log_level=log_level,
            specific_log_level=specific_log_level,
            show_progress_bars=show_progress_bars,
            show_convergence_plots=show_convergence_plots,
            convergence_plots_kwargs=convergence_plots_kwargs,
            csvy=True,
            continuum_interaction_species=continuum_interaction_species,
            case_b_species=case_b_species,
            include_hydrogen=include_hydrogen,
            chi_0_species=chi_0_species,
        )
        self.first_shell_idx = first_shell_idx
        self.high_energy_idx_offset = high_energy_idx_offset
        self.plasma_coupling_solver = plasma_coupling_solver
        self.mean_optical_depth = mean_optical_depth
        self.target_optical_depth = target_optical_depth
        self.high_energy_deposition: DepositionState | None = None
        self.boundary_history = pd.DataFrame()
        self.boundary_converged = False
        self._adjacent_delta_tau: float | None = None
        self._transport_state_for_grid: object | None = None
        self._grid_generation = 0
        self._transport_grid_generation: int | None = None

        # The parent allocates only the initial active width. Position every
        # history entry against the original grid even if the tail grows.
        history_shape = (
            self.total_iterations,
            self.simulation_state.geometry.no_of_shells,
        )
        self.iterations_t_rad = np.full(history_shape, np.nan) * u.K
        self.iterations_w = np.full(history_shape, np.nan)
        self.iterations_electron_densities = np.full(history_shape, np.nan)

    @property
    def optical_to_high_energy_shell_idx(self) -> npt.NDArray[np.int64]:
        geometry = self.simulation_state.geometry
        return (
            np.arange(
                geometry.v_inner_boundary_idx,
                geometry.v_outer_boundary_idx,
                dtype=np.int64,
            )
            + self.high_energy_idx_offset
        )

    def _map_deposition(self) -> None:
        """Assign the normalized HE cells in the current optical order."""
        full = self.high_energy_deposition
        if full is None:
            raise RuntimeError(
                "The full high-energy deposition is not available."
            )
        he_shell_idx = self.optical_to_high_energy_shell_idx
        columns = self.plasma_solver.number_density.columns
        if (
            not he_shell_idx.size
            or he_shell_idx.size != len(columns)
            or not columns.is_unique
            or he_shell_idx[0] < 0
            or he_shell_idx[-1] >= len(full.shell_index)
        ):
            raise RuntimeError(
                "Optical columns do not match the covered high-energy cells."
            )
        self.plasma_coupling_solver.deposition_state = DepositionState(
            full.epoch,
            full.time_bin_idx,
            columns.copy(),
            full.gamma_rate_density[he_shell_idx],
            full.positron_rate_density[he_shell_idx],
            full.rate_density[he_shell_idx],
            full.includes_pair_creation,
        )

    def _move_boundary(self, shell_idx: int) -> None:
        """Rebuild an active plasma while keeping the common physical cells."""
        state = self.simulation_state
        geometry = state.geometry
        if (
            not self.first_shell_idx
            <= shell_idx
            < geometry.v_outer_boundary_idx
        ):
            raise ValueError(
                "The optical photosphere must use a covered inner shell edge."
            )
        previous_idx = geometry.v_inner_boundary_idx
        previous = self.plasma_solver
        geometry.v_inner_boundary = geometry.v_inner[shell_idx]
        state.packet_source.radius = state.r_inner[0]
        rebuilt = self.plasma_solver_factory.assemble(
            state.calculate_elemental_number_density(
                self.atom_data.atom_data.mass
            ),
            DilutePlanckianRadiationField(
                state.t_radiative, state.dilution_factor
            ),
            state.time_explosion,
            state._electron_densities,
        )
        overlap_idx = max(shell_idx, previous_idx)
        source = slice(overlap_idx - previous_idx, None)
        destination = slice(overlap_idx - shell_idx, None)
        fields = (
            "electron_densities",
            "ion_number_density",
            "level_number_density",
        )
        rebuilt.freeze(*fields)
        transferred = {}
        for field in fields:
            current = getattr(rebuilt, field).copy()
            previous_values = getattr(previous, field)
            if isinstance(current, pd.DataFrame):
                if not current.index.equals(previous_values.index):
                    raise RuntimeError(
                        "Atomic population rows changed during the optical move."
                    )
                current.iloc[:, destination] = previous_values.iloc[
                    :, source
                ].to_numpy()
            else:
                current.iloc[destination] = previous_values.iloc[
                    source
                ].to_numpy()
            transferred[field] = current

        radiation_temperature = state.t_radiative.to_value(u.K)
        electron_temperature = np.array(
            rebuilt.t_electrons, dtype=float, copy=True
        )
        electron_temperature[destination] = np.asarray(previous.t_electrons)[
            source
        ]
        rebuilt.update(
            **transferred,
            link_t_rad_t_electron=electron_temperature / radiation_temperature,
        )
        self.plasma_solver = rebuilt
        self.consecutive_converges_count = 0
        self.boundary_converged = False
        self.plasma_coupling_solver.last_result = None
        self._grid_generation += 1
        self.transport_state = None
        self._continuum_estimators = None
        bootstrap = self.build_helium_evaluator(
            self._current_plasma_state(), FixedRateState(), (2, 0)
        )
        coefficients = bootstrap.calculate_continuum_coefficients(
            rebuilt.t_electrons
        )
        self._build_continuum_states(coefficients[4], coefficients[1])
        self._map_deposition()

    def _check_transport_geometry(self) -> None:
        """Reject transport associated with a different grid or generation."""
        if (
            self.transport_state is None
            or self.transport_state is not self._transport_state_for_grid
            or self._transport_grid_generation != self._grid_generation
        ):
            raise RuntimeError(
                "Optical packet estimators are stale after a boundary move."
            )
        geometry = self.transport_state.geometry_state_numba
        if not (
            np.array_equal(
                geometry.v_inner,
                self.simulation_state.v_inner.to_value(_VELOCITY_UNIT),
            )
            and np.array_equal(
                geometry.v_outer,
                self.simulation_state.v_outer.to_value(_VELOCITY_UNIT),
            )
        ):
            raise RuntimeError(
                "Optical packet estimators do not match the active cell edges."
            )

    def _transport(
        self, real_packet_count: int, record_full_histories: bool = False
    ) -> None:
        """Take an optical pass and bind its estimators to the active geometry."""
        self.opacity_states = self.solve_opacity()
        self.solve_montecarlo(
            self.opacity_states, real_packet_count, record_full_histories
        )
        if self.transport_state is self._transport_state_for_grid:
            raise RuntimeError(
                "Optical transport did not produce a fresh estimator state."
            )
        self._transport_state_for_grid = self.transport_state
        self._transport_grid_generation = self._grid_generation
        self._check_transport_geometry()

    def _store_active_plasma(self) -> None:
        """Store the pre-transport state in the original cell slots."""
        geometry = self.simulation_state.geometry
        cells = slice(
            geometry.v_inner_boundary_idx, geometry.v_outer_boundary_idx
        )
        iteration_idx = self.completed_iterations
        self.iterations_t_inner[iteration_idx] = self.simulation_state.t_inner
        self.iterations_t_rad[iteration_idx, cells] = (
            self.simulation_state.t_radiative
        )
        self.iterations_w[iteration_idx, cells] = (
            self.simulation_state.dilution_factor
        )
        self.iterations_electron_densities[iteration_idx, cells] = (
            self.plasma_solver.electron_densities.to_numpy()
        )

    def _measure_optical_depths(
        self, opacity_state: OpacityState
    ) -> npt.NDArray[np.float64]:
        """Measure one integrated optical depth per active cell's inner edge."""
        depths = u.Quantity(
            get_tau_integ(
                self.plasma_solver, opacity_state, self.simulation_state
            )[self.mean_optical_depth]
        ).to_value(u.dimensionless_unscaled)
        if depths.shape != (self.simulation_state.no_of_shells,):
            raise RuntimeError(
                "Optical depth samples do not match the active cell edges."
            )
        return depths

    def run(self) -> None:
        """Iterate on complete optical cells and finish on the last selected grid."""
        self._map_deposition()
        self.converged = False
        boundary_records = []
        geometry = self.simulation_state.geometry
        while self.completed_iterations < self.total_iterations - 1:
            self._transport(self.real_packet_count)
            start_idx = geometry.v_inner_boundary_idx
            tau = self._measure_optical_depths(
                self.opacity_states["opacity_state"]
            )
            decision = _select_boundary(
                tau,
                start_idx,
                self.first_shell_idx,
                self.target_optical_depth,
                self._adjacent_delta_tau,
            )
            moved = decision.next_shell_idx != start_idx
            self._adjacent_delta_tau = decision.adjacent_delta_tau
            if moved:
                self._move_boundary(decision.next_shell_idx)
                self._transport(self.real_packet_count)
            self._store_active_plasma()
            estimates, radiation = self.get_convergence_estimates()
            if self.convergence_plots is not None:
                self.convergence_plots.update()
            radiation_converged = self.check_convergence(estimates)
            self.solve_simulation_state(estimates)
            self._check_transport_geometry()
            self.solve_plasma(radiation)

            # The coupled solve can shift the target. Check its fresh Sobolev
            # depths without rebuilding macro-atom probabilities or moving a
            # second time in this iteration. Keep the opacity used by packets.
            updated_opacity = copy(self.opacity_states["opacity_state"])
            updated_opacity.tau_sobolev = (
                self._tau_sobolev * 0
                if self.opacity_solver.disable_line_scattering
                else self._tau_sobolev
            )
            updated_tau = self._measure_optical_depths(updated_opacity)
            updated_decision = _select_boundary(
                updated_tau,
                geometry.v_inner_boundary_idx,
                self.first_shell_idx,
                self.target_optical_depth,
                self._adjacent_delta_tau,
            )
            stable_statuses = ("stable", "stable_adjacent_bracket")
            self.boundary_converged = (
                decision.status in stable_statuses
                and updated_decision.status in stable_statuses
            )
            error = float(updated_tau[0] - self.target_optical_depth)
            boundary_records.append(
                {
                    "iteration": self.completed_iterations,
                    "sampled_shell_idx": start_idx,
                    "selected_shell_idx": decision.next_shell_idx,
                    "velocity_km_s": geometry.v_inner_boundary.to_value(
                        u.km / u.s
                    ),
                    "optical_depth_error": error,
                    "status": decision.status,
                    "post_coupling_status": updated_decision.status,
                    "post_coupling_preferred_shell_idx": updated_decision.next_shell_idx,
                    "adjacent_delta_tau": decision.adjacent_delta_tau,
                }
            )
            logger.info(
                "Optical boundary shell %d at %.2f km/s: tau error %+.4g "
                "(decision=%s, post-coupling=%s)",
                decision.next_shell_idx,
                geometry.v_inner_boundary.to_value(u.km / u.s),
                error,
                decision.status,
                updated_decision.status,
            )
            if self.boundary_converged and self.check_plasma_convergence():
                self.converged = radiation_converged
            else:
                self.consecutive_converges_count = 0
                self.converged = False
            self.completed_iterations += 1
            if self.converged and self.convergence_strategy.stop_if_converged:
                break

        self.boundary_history = pd.DataFrame.from_records(boundary_records)
        if not self.converged:
            logger.warning(
                "Moving-boundary workflow has not converged; taking the final spectrum pass."
            )
        self._transport(
            self.final_iteration_packet_count,
            record_full_histories=(
                self.virtual_packet_count > 0
                and self.supports_virtual_packet_spectrum
            ),
        )
        self._store_active_plasma()
        self.reshape_plasma_state_store(self.completed_iterations)
        if self.convergence_plots is not None:
            self.get_convergence_estimates()
            self.convergence_plots.update(
                export_convergence_plots=self.export_convergence_plots,
                last=True,
            )
        self.initialize_spectrum_solver(self.opacity_states)


class VInnerNonthermalHeliumWorkflow:
    """Couple fixed high-energy deposition to an edge-aligned optical model."""

    def __init__(
        self,
        optical_configuration: Configuration,
        high_energy_workflow: TARDISHEWorkflow,
        plasma_coupling_solver: NonthermalHeliumPlasmaSolver,
        high_energy_settings: HighEnergySettings,
        photospheric_velocity_guess: u.Quantity,
        mean_optical_depth: str = "rosseland",
        target_optical_depth: float = 2 / 3,
        enable_virtual_packet_logging: bool = False,
        log_level: str | None = None,
        specific_log_level: str | None = None,
        show_progress_bars: bool = True,
        show_convergence_plots: bool = False,
        convergence_plots_kwargs: Mapping[str, object] | None = None,
        csvy: bool = True,
        continuum_interaction_species: Collection[str] = ("He I", "He II"),
        case_b_species: Collection[tuple[int, int]] = (),
        include_hydrogen: bool = False,
        chi_0_species: tuple[int, int] = (20, 2),
    ) -> None:
        """Construct an optical owner at the admissible edge nearest a guess.

        Parameters
        ----------
        optical_configuration : Configuration
            Optical configuration for a homologous CSVY model.
        high_energy_workflow : TARDISHEWorkflow
            Independent high-energy workflow extending over the reachable
            optical cells at the same model epoch.
        plasma_coupling_solver : NonthermalHeliumPlasmaSolver
            Solver receiving optical-shell deposition rates.
        high_energy_settings : HighEnergySettings
            Arguments for the one fixed high-energy transport run.
        photospheric_velocity_guess : astropy.units.Quantity
            Starting velocity, snapped to the nearest covered shell edge.
        mean_optical_depth : str, optional
            Existing Sobolev-plus-Thomson mean: "rosseland" or "planck".
        target_optical_depth : float, optional
            Positive optical-depth target, defaulting to 2/3.
        enable_virtual_packet_logging : bool, optional
            Enable virtual-packet logging.
        log_level : str, optional
            Global workflow log level.
        specific_log_level : str, optional
            Component-specific workflow log level.
        show_progress_bars : bool, optional
            Display progress bars.
        show_convergence_plots : bool, optional
            Display convergence plots.
        convergence_plots_kwargs : collections.abc.Mapping, optional
            Convergence-plot configuration.
        csvy : bool, optional
            Must be True; the moving workflow requires CSVY optical input.
        continuum_interaction_species : collections.abc.Collection of str, optional
            Species whose photoionization data enter continuum transport.
        case_b_species : collections.abc.Collection of tuple of int, optional
            Species whose direct ground-state recombination is suppressed.
        include_hydrogen : bool, optional
            Include H I in the explicit nonthermal equilibrium when present.
        chi_0_species : tuple of int, optional
            Upper-ion index of the nebular reference threshold: (20, 2) for
            Ca II (default) or (1, 1) for H I.
        """
        # Import after SimulationState's module has finished initialization.
        from tardis.io.model.parse_composition_configuration import (  # noqa: PLC0415
            parse_composition_from_csvy,
        )
        from tardis.io.model.parse_geometry_configuration import (  # noqa: PLC0415
            parse_homologous_geometry_from_csvy,
        )

        if not isinstance(photospheric_velocity_guess, u.Quantity):
            raise ValueError(
                "photospheric_velocity_guess must have velocity units."
            )
        guess = photospheric_velocity_guess.to_value(_VELOCITY_UNIT)
        if np.ndim(guess) != 0 or not np.isfinite(guess):
            raise ValueError(
                "photospheric_velocity_guess must be a finite scalar."
            )
        if csvy is not True or not getattr(
            optical_configuration, "csvy_model", None
        ):
            raise ValueError(
                "The moving nonthermal workflow requires homologous CSVY optical input."
            )
        if mean_optical_depth not in ("rosseland", "planck"):
            raise ValueError(
                "mean_optical_depth must be 'rosseland' or 'planck'."
            )
        if not np.isfinite(target_optical_depth) or target_optical_depth <= 0:
            raise ValueError(
                "target_optical_depth must be finite and positive."
            )

        configuration = deepcopy(optical_configuration)
        csvy_file = (
            Path(configuration.config_dirname) / configuration.csvy_model
        )
        csvy_data = load_csvy(csvy_file)
        if (
            csvy_data.raw_csv_data is not None
            and "radius" in csvy_data.raw_csv_data.columns
        ):
            raise ValueError(
                "Nonhomologous optical CSVY models are not supported."
            )
        epoch = configuration.supernova.time_explosion.cgs
        geometry = parse_homologous_geometry_from_csvy(
            configuration, csvy_data.model_config, csvy_data.raw_csv_data, epoch
        )
        high_state = high_energy_workflow.simulation_state
        if not isinstance(high_state.geometry, HomologousRadial1DGeometry):
            raise ValueError("The high-energy grid must be homologous.")
        if not np.isclose(
            epoch.to_value(u.s),
            high_state.time_explosion.to_value(u.s),
            rtol=_GRID_RTOL,
            atol=0,
        ):
            raise ValueError("High-energy and optical model epochs must match.")
        outer_edge = geometry.v_outer_boundary.to_value(_VELOCITY_UNIT)
        outer_matches = np.flatnonzero(
            np.isclose(
                geometry.v_outer.to_value(_VELOCITY_UNIT),
                outer_edge,
                rtol=_GRID_RTOL,
                atol=0,
            )
        )
        if outer_matches.size != 1:
            raise ValueError(
                "The optical outer boundary must be a complete cell edge."
            )
        outer_idx = int(outer_matches[0]) + 1
        optical_inner = geometry.v_inner.to_value(_VELOCITY_UNIT)[:outer_idx]
        optical_outer = geometry.v_outer.to_value(_VELOCITY_UNIT)[:outer_idx]
        high_inner = high_state.v_inner.to_value(_VELOCITY_UNIT)
        high_outer = high_state.v_outer.to_value(_VELOCITY_UNIT)
        if not np.isclose(high_outer[-1], outer_edge, rtol=_GRID_RTOL, atol=0):
            raise ValueError(
                "The grids must share the same complete outer cell edge."
            )
        reachable_start = max(optical_inner[0], high_inner[0])
        first_optical = np.flatnonzero(
            np.isclose(optical_inner, reachable_start, rtol=_GRID_RTOL, atol=0)
        )
        first_high = np.flatnonzero(
            np.isclose(high_inner, reachable_start, rtol=_GRID_RTOL, atol=0)
        )
        if first_optical.size != 1 or first_high.size != 1:
            raise ValueError(
                "The reachable optical and high-energy cells must share both edges."
            )
        first_idx = int(first_optical[0])
        high_first_idx = int(first_high[0])
        offset = high_first_idx - first_idx
        if not (
            len(optical_inner) - first_idx == len(high_inner) - high_first_idx
            and np.allclose(
                optical_inner[first_idx:],
                high_inner[high_first_idx:],
                rtol=_GRID_RTOL,
                atol=0,
            )
            and np.allclose(
                optical_outer[first_idx:],
                high_outer[high_first_idx:],
                rtol=_GRID_RTOL,
                atol=0,
            )
        ):
            raise ValueError(
                "The reachable optical and high-energy cells must share both edges."
            )

        # A zero-velocity HE core may carry radioactive sources, but a
        # blackbody photosphere must have a positive radius.
        first_idx = max(
            first_idx, int(np.searchsorted(optical_inner, 0, side="right"))
        )
        admissible = optical_inner[first_idx:]
        if not admissible.size or not (
            (
                guess >= admissible[0]
                or np.isclose(guess, admissible[0], rtol=_GRID_RTOL, atol=0)
            )
            and (
                guess <= admissible[-1]
                or np.isclose(guess, admissible[-1], rtol=_GRID_RTOL, atol=0)
            )
        ):
            raise ValueError(
                "The photospheric velocity guess is outside the admissible optical edges."
            )
        distances = np.abs(admissible - guess)
        chosen_idx = first_idx + int(
            np.flatnonzero(
                np.isclose(distances, distances.min(), rtol=_GRID_RTOL, atol=0)
            )[-1]
        )
        # ConfigurationNameSpace reuses the old units on assignment. Avoid a
        # round trip through those units, which can move an exact edge by an
        # ulp and leave searchsorted selecting the adjacent cell.
        configuration.model.pop("v_inner_boundary", None)
        configuration.model.pop("v_outer_boundary", None)
        configuration.model.v_inner_boundary = geometry.v_inner[chosen_idx]
        configuration.model.v_outer_boundary = geometry.v_outer[outer_idx - 1]

        composition = parse_composition_from_csvy(
            csvy_data.model_config, csvy_data.raw_csv_data, epoch, geometry
        )
        optical_cells = slice(first_idx, outer_idx)
        high_geometry = high_state.geometry
        high_cells = slice(
            high_geometry.v_inner_boundary_idx + first_idx + offset,
            high_geometry.v_outer_boundary_idx,
        )
        density_unit = u.g / u.cm**3
        if not np.allclose(
            composition.density[optical_cells].to_value(density_unit),
            high_state.composition.density[high_cells].to_value(density_unit),
            rtol=_GRID_RTOL,
            atol=0,
        ):
            raise ValueError(
                "Density differs between optical and high-energy reachable cells."
            )
        optical_fractions = composition.nuclide_mass_fraction.iloc[
            :, optical_cells
        ]
        high_fractions = high_state.composition.nuclide_mass_fraction.iloc[
            :, high_cells
        ]
        nuclide_index = optical_fractions.index.union(
            high_fractions.index, sort=False
        )
        if not np.allclose(
            optical_fractions.reindex(nuclide_index, fill_value=0).to_numpy(),
            high_fractions.reindex(nuclide_index, fill_value=0).to_numpy(),
            rtol=_GRID_RTOL,
            atol=0,
        ):
            raise ValueError(
                "Nuclide fractions differ between optical and high-energy reachable cells."
            )
        element_fractions = composition.elemental_mass_fraction
        if (
            include_hydrogen
            and 1 in element_fractions.index
            and (element_fractions.loc[1].iloc[optical_cells] > 0).any()
            and not (
                element_fractions.loc[1].iloc[chosen_idx:outer_idx] > 0
            ).any()
        ):
            raise ValueError(
                "Explicit hydrogen is present only below the starting photosphere. "
                "Choose a deeper photospheric velocity guess to prepare its rates."
            )

        logger.info(
            "Photospheric guess %.2f km/s selects shell %d at %.2f km/s (%d active shells)",
            photospheric_velocity_guess.to_value(u.km / u.s),
            chosen_idx,
            geometry.v_inner[chosen_idx].to_value(u.km / u.s),
            outer_idx - chosen_idx,
        )
        self.optical_workflow = _MovingNonthermalOpticalWorkflow(
            configuration,
            first_idx,
            offset,
            plasma_coupling_solver,
            mean_optical_depth,
            target_optical_depth,
            enable_virtual_packet_logging=enable_virtual_packet_logging,
            log_level=log_level,
            specific_log_level=specific_log_level,
            show_progress_bars=show_progress_bars,
            show_convergence_plots=show_convergence_plots,
            convergence_plots_kwargs=convergence_plots_kwargs,
            continuum_interaction_species=continuum_interaction_species,
            case_b_species=case_b_species,
            include_hydrogen=include_hydrogen,
            chi_0_species=chi_0_species,
        )
        required_elements = element_fractions.index[
            (element_fractions.iloc[:, optical_cells] > 0).any(axis=1)
        ]
        missing_elements = required_elements.difference(
            self.optical_workflow.atom_data.selected_atomic_numbers
        ).union(
            required_elements.difference(
                self.optical_workflow.plasma_solver.number_density.index
            )
        )
        if not missing_elements.empty:
            raise ValueError(
                f"Prepare optical atomic data for reachable elements {missing_elements.tolist()}."
            )
        self.high_energy_workflow = high_energy_workflow
        self.high_energy_settings = high_energy_settings
        self.plasma_coupling_solver = plasma_coupling_solver
        self.high_energy_result: TARDISHEWorkflowResult | None = None

    @property
    def deposition_state(self) -> DepositionState | None:
        """Return the deposition state aligned to the current optical cells."""
        return self.plasma_coupling_solver.deposition_state

    @property
    def optical_to_high_energy_shell_idx(self) -> npt.NDArray[np.int64]:
        """Return active optical cells' positions in the fixed HE result."""
        return self.optical_workflow.optical_to_high_energy_shell_idx

    def run(self) -> None:
        """Prepare the full high-energy deposition and solve the optical model."""
        high = self.high_energy_workflow
        settings = self.high_energy_settings
        self.high_energy_result = high.run(**settings.as_run_arguments())
        times, effective_times = high.get_times(
            settings.time_start,
            settings.time_end,
            settings.time_space,
            settings.time_steps,
        )
        velocity_volume = calculate_ejecta_velocity_volume(
            high.simulation_state
        )
        volumes = (
            velocity_volume[:, None]
            * (effective_times * u.d).to_value(u.s)[None, :] ** 3
            * u.cm**3
        )
        self.optical_workflow.high_energy_deposition = prepare_deposition_state(
            self.high_energy_result,
            times * u.d,
            self.optical_workflow.simulation_state.time_explosion,
            volumes,
            pd.RangeIndex(len(velocity_volume)),
        )
        self.optical_workflow.run()
