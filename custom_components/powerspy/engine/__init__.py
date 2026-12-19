"""PowerSpy pure-Python inference engine (Home Assistant independent)."""

from .catalog import CATALOG, all_priors, get_prior
from .classifier import BayesianClassifier, ClassifierConfig
from .clustering import (
    ClustererConfig,
    EdgePairer,
    LoadClusterer,
    PairerConfig,
)
from .edge_detector import EdgeDetector, EdgeDetectorConfig
from .electrical import (
    ElectricalNormalizer,
    compute_reactive_pf,
    convert_power,
    derive_net_load_w,
    normalize_current,
    normalize_power,
    normalize_voltage,
)
from .models import (
    ActiveLoad,
    ApplianceGuess,
    AppliancePrior,
    ContextCue,
    DisaggregationSnapshot,
    LearnedCluster,
    LoadCycle,
    PhaseId,
    PhaseReading,
    PowerEdge,
    PowerSpyEvent,
    SensorPowerModel,
)
from .pipeline import PowerSpyConfig, PowerSpyEngine, slugify
from .sensor_fusion import (
    ContextCueBus,
    CueBusConfig,
    SensorFusion,
    StateLearnerConfig,
    StatePowerLearner,
)
from .submeter_reconciler import (
    ReconcilerConfig,
    SubmeterChange,
    SubmeterReconciler,
)

__all__ = [
    "ActiveLoad",
    "ApplianceGuess",
    "AppliancePrior",
    "BayesianClassifier",
    "CATALOG",
    "ClassifierConfig",
    "ClustererConfig",
    "ContextCue",
    "ContextCueBus",
    "CueBusConfig",
    "DisaggregationSnapshot",
    "EdgeDetector",
    "EdgeDetectorConfig",
    "EdgePairer",
    "ElectricalNormalizer",
    "LearnedCluster",
    "LoadClusterer",
    "LoadCycle",
    "PairerConfig",
    "PhaseId",
    "PhaseReading",
    "PowerEdge",
    "PowerSpyConfig",
    "PowerSpyEngine",
    "PowerSpyEvent",
    "ReconcilerConfig",
    "SensorFusion",
    "SensorPowerModel",
    "StateLearnerConfig",
    "StatePowerLearner",
    "SubmeterChange",
    "SubmeterReconciler",
    "all_priors",
    "compute_reactive_pf",
    "convert_power",
    "derive_net_load_w",
    "get_prior",
    "normalize_current",
    "normalize_power",
    "normalize_voltage",
    "slugify",
]
