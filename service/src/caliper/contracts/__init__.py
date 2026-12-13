"""Versioned contracts shared by the service, engines, agents and UI."""

from caliper.contracts.actions import Action, ActionLog
from caliper.contracts.answer import Answer, ChannelChange, FitRef, RoiChanges
from caliper.contracts.calibration import CalibrationReport
from caliper.contracts.data import (
    ChannelRow,
    ControlDailyRow,
    DataManifest,
    ExperimentRow,
    GeoRow,
    KpiDailyRow,
    MediaDailyRow,
)
from caliper.contracts.ensemble import (
    EnsembleMember,
    EnsembleResult,
    EnsembleWarning,
)
from caliper.contracts.envelope import Envelope, ExitCode, Problem
from caliper.contracts.experiment import (
    ChangeList,
    ExperimentSummary,
    ExperimentView,
    SetupAudit,
    TestDesign,
    TestReadout,
)
from caliper.contracts.forecast import CheckLedger, Predictions
from caliper.contracts.geo import (
    GeoAssignment,
    GeoCell,
    GeoCellDesign,
    GeoCellReadout,
    GeoDesign,
    GeoDesignRequest,
    GeoDesignSet,
    GeoEffect,
    GeoExperimentType,
    GeoMethod,
    GeoReadout,
    GeoReadoutRequest,
    GeoTestType,
)
from caliper.contracts.intake import Intake
from caliper.contracts.proposal import ProposalIn
from caliper.contracts.run import (
    Actor,
    ComputeCall,
    Diagnostics,
    EngineInfo,
    Estimate,
    MachineInfo,
    RefitComparison,
    RunKind,
    RunManifest,
    RunResult,
    RunStatus,
)
from caliper.contracts.scenario import ScenarioSet
from caliper.contracts.screen import ScreenResult, ScreenSpace
from caliper.contracts.spec import ChannelSpec, ModelSpec, RoiCalibration
from caliper.contracts.trust import TrustCheck, TrustClaim, TrustReport
from caliper.contracts.twin import TwinLeans
from caliper.contracts.world import Intervention, WorldConfig, WorldTruth

#: Models exported as JSON Schema to contracts/schemas/.
EXPORTED = {
    "envelope": Envelope,
    "model_spec": ModelSpec,
    "run_manifest": RunManifest,
    "run_result": RunResult,
    "answer": Answer,
    "roi_changes": RoiChanges,
    "world_config": WorldConfig,
    "intervention": Intervention,
    "world_truth": WorldTruth,
    "geo_design_request": GeoDesignRequest,
    "geo_design_set": GeoDesignSet,
    "geo_readout_request": GeoReadoutRequest,
    "geo_readout": GeoReadout,
    "screen_space": ScreenSpace,
    "screen_result": ScreenResult,
    "ensemble_result": EnsembleResult,
    "calibration_report": CalibrationReport,
    # geo tests as a product (D400-): what `caliper design` and the guard hand the
    # company's agent, and what the Experiments page reads
    "change_list": ChangeList,
    "test_design": TestDesign,
    "test_readout": TestReadout,
    "setup_audit": SetupAudit,
    "experiment_summary": ExperimentSummary,
    "experiment_view": ExperimentView,
    # the input data contract (D110): a dataset.yaml and one row model per table
    "data_manifest": DataManifest,
    "data_media_daily": MediaDailyRow,
    "data_kpi_daily": KpiDailyRow,
    "data_geos": GeoRow,
    "data_channels": ChannelRow,
    "data_controls_daily": ControlDailyRow,
    "data_experiments": ExperimentRow,
    # what agents write (D166): the setup skill's intake and a proposal
    "intake": Intake,
    "action_log": ActionLog,
    "proposal_in": ProposalIn,
    # the trust report (D510): `caliper trust show`, the MCP tool and the Trust page
    "trust_report": TrustReport,
    # the brand twin's channel leans (D685): `caliper-sim twin --fit` writes, `caliper report --twin` reads
    "twin_leans": TwinLeans,
    # forecast, act, check (D693): `caliper forecast` and `caliper report` write predictions.json
    "predictions": Predictions,
    # `caliper check` (D694): checks.json, later data against predictions
    "check_ledger": CheckLedger,
    # budget scenarios (D700): `caliper scenario` and the report's scenario section
    "scenario_set": ScenarioSet,
}

__all__ = [
    "Action",
    "ActionLog",
    "EXPORTED",
    "TrustCheck",
    "TrustClaim",
    "TrustReport",
    "TwinLeans",
    "Predictions",
    "CheckLedger",
    "ChangeList",
    "ExperimentSummary",
    "ExperimentView",
    "SetupAudit",
    "TestDesign",
    "TestReadout",
    "Actor",
    "Answer",
    "CalibrationReport",
    "ChannelChange",
    "ComputeCall",
    "ChannelRow",
    "ControlDailyRow",
    "DataManifest",
    "ExperimentRow",
    "GeoRow",
    "KpiDailyRow",
    "MediaDailyRow",
    "FitRef",
    "ChannelSpec",
    "Diagnostics",
    "EngineInfo",
    "RefitComparison",
    "Intake",
    "Intervention",
    "ProposalIn",
    "EnsembleMember",
    "EnsembleResult",
    "EnsembleWarning",
    "Envelope",
    "Estimate",
    "ExitCode",
    "GeoAssignment",
    "GeoCell",
    "GeoCellDesign",
    "GeoCellReadout",
    "GeoDesign",
    "GeoDesignRequest",
    "GeoDesignSet",
    "GeoEffect",
    "GeoExperimentType",
    "GeoMethod",
    "GeoReadout",
    "GeoReadoutRequest",
    "GeoTestType",
    "MachineInfo",
    "ModelSpec",
    "RoiCalibration",
    "Problem",
    "RoiChanges",
    "RunKind",
    "RunManifest",
    "RunResult",
    "RunStatus",
    "ScreenResult",
    "ScreenSpace",
    "WorldConfig",
    "WorldTruth",
]
