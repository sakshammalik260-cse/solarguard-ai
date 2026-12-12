"""Versioned typed analytical routes; domain work lives in services."""

from fastapi import APIRouter, Depends, Request

from app.core.errors import ApiError
from app.repositories.artifacts import ArtifactRepository
from app.schemas import api as s
from app.services import analytics as service
from app.services import diagnostics

router = APIRouter()
START = "2020-06-08T00:00:00"
END = "2020-06-13T00:00:00"


def get_repo(request: Request) -> ArtifactRepository:
    repo: ArtifactRepository = request.app.state.artifacts
    repo.require_ready()
    return repo


REPOSITORY_DEPENDENCY = Depends(get_repo)


@router.get("/readiness", response_model=s.ReadinessResponse, tags=["health"])
def readiness(request: Request) -> s.ReadinessResponse:
    repo: ArtifactRepository = request.app.state.artifacts
    response = s.ReadinessResponse(
        status="ready" if repo.ready else "unavailable",
        checks=[
            s.ReadinessCheck(
                name="analytical_artifacts",
                status="valid" if repo.ready else "invalid",
                code=repo.error_code,
            )
        ],
    )
    if not repo.ready:
        raise ApiError(
            503,
            repo.error_code or "ARTIFACT_UNAVAILABLE",
            "Analytical artifacts are unavailable",
            response.model_dump(),
        )
    return response


@router.get("/dashboard/overview", response_model=s.DashboardResponse, tags=["dashboard"])
def dashboard(repo: ArtifactRepository = REPOSITORY_DEPENDENCY) -> s.DashboardResponse:
    return service.dashboard(repo)


@router.get("/plants", response_model=s.PlantList, tags=["plants"])
def plants(repo: ArtifactRepository = REPOSITORY_DEPENDENCY) -> s.PlantList:
    return service.plants(repo)


@router.get("/plants/{plant_id}", response_model=s.PlantDetail, tags=["plants"])
def plant(plant_id: int, repo: ArtifactRepository = REPOSITORY_DEPENDENCY) -> s.PlantDetail:
    service.plant_id(repo, plant_id)
    listing = service.plants(repo)
    item = next(item for item in listing.items if item.plant_id == plant_id)
    return s.PlantDetail(**item.model_dump(), artifact_provenance=listing.artifact_provenance)


@router.get("/plants/{plant_id}/inverters", response_model=s.InverterList, tags=["plants"])
def inverters(
    plant_id: int,
    limit: int = 50,
    offset: int = 0,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.InverterList:
    return service.inverters(repo, plant_id, limit, offset)


@router.get("/models", response_model=s.ModelList, tags=["models"])
def models(
    plant_id: int | None = None, repo: ArtifactRepository = REPOSITORY_DEPENDENCY
) -> s.ModelList:
    return service.models(repo, plant_id)


@router.get("/models/{model_id}", response_model=s.ModelDetail, tags=["models"])
def model(model_id: str, repo: ArtifactRepository = REPOSITORY_DEPENDENCY) -> s.ModelDetail:
    return service.model_detail(repo, model_id)


@router.post("/predict", response_model=s.PredictionResponse, tags=["prediction"])
def predict(
    body: s.PredictRequest, repo: ArtifactRepository = REPOSITORY_DEPENDENCY
) -> s.PredictionResponse:
    return service.predict(repo, body)


@router.post("/predict/batch", response_model=s.BatchPredictionResponse, tags=["prediction"])
def predict_batch(
    body: s.BatchPredictRequest, repo: ArtifactRepository = REPOSITORY_DEPENDENCY
) -> s.BatchPredictionResponse:
    return service.predict_batch(repo, body)


@router.get("/generation/timeseries", response_model=s.TimeSeriesResponse, tags=["generation"])
def timeseries(
    plant_id: int,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    resolution: str = "hour",
    aggregation: str = "sum_reporting_inverters",
    limit: int = 500,
    offset: int = 0,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.TimeSeriesResponse:
    return service.timeseries(
        repo, plant_id, inverter_id, start, end, resolution, aggregation, limit, offset
    )


@router.get("/monitoring/summary", response_model=s.MonitoringSummary, tags=["monitoring"])
def monitoring(
    plant_id: int | None = None,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.MonitoringSummary:
    return service.monitoring(repo, plant_id, inverter_id, start, end)


@router.get("/monitoring/events", response_model=s.EventList, tags=["monitoring"])
def events(
    plant_id: int | None = None,
    inverter_id: str | None = None,
    signal: str | None = None,
    start: str = START,
    end: str = END,
    semantics: str = "confirmed_within",
    limit: int = 50,
    offset: int = 0,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.EventList:
    return service.events(repo, plant_id, inverter_id, signal, start, end, semantics, limit, offset)


@router.get("/monitoring/availability", response_model=s.AvailabilitySummary, tags=["monitoring"])
def availability(
    plant_id: int | None = None,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.AvailabilitySummary:
    return service.availability(repo, plant_id, inverter_id, start, end)


@router.get("/analytics/energy", response_model=s.EnergyResponse, tags=["analytics"])
def energy(
    plant_id: int | None = None,
    start: str = START,
    end: str = END,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.EnergyResponse:
    return service.energy(repo, plant_id, start, end)


@router.post("/analytics/financial", response_model=s.FinancialResponse, tags=["analytics"])
def financial(
    body: s.FinancialRequest, repo: ArtifactRepository = REPOSITORY_DEPENDENCY
) -> s.FinancialResponse:
    return service.financial(repo, body)


@router.post("/simulator", response_model=s.SimulatorResponse, tags=["simulator"])
def simulator(
    body: s.SimulatorRequest, repo: ArtifactRepository = REPOSITORY_DEPENDENCY
) -> s.SimulatorResponse:
    return service.simulator(repo, body)


@router.get("/dataset/summary", response_model=s.DatasetResponse, tags=["dataset"])
def dataset(repo: ArtifactRepository = REPOSITORY_DEPENDENCY) -> s.DatasetResponse:
    return service.dataset(repo)


@router.get("/monitoring/observations", response_model=s.ObservationList, tags=["monitoring"])
def observation_rows(
    plant_id: int | None = None,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    signal: str | None = None,
    eligible: bool | None = None,
    limit: int = 100,
    offset: int = 0,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.ObservationList:
    return diagnostics.monitoring_observations(
        repo, plant_id, inverter_id, start, end, signal, eligible, limit, offset
    )


@router.get("/monitoring/timeseries", response_model=s.ComparisonSeries, tags=["monitoring"])
def comparison_rows(
    plant_id: int,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    resolution: str = "hour",
    aggregation: str = "sum_reporting_inverters",
    limit: int = 500,
    offset: int = 0,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.ComparisonSeries:
    return diagnostics.comparison_series(
        repo, plant_id, inverter_id, start, end, resolution, aggregation, limit, offset
    )


@router.get(
    "/models/{model_id}/observations", response_model=s.ModelObservationSample, tags=["models"]
)
def fitted_observations(
    model_id: str,
    partition: str = "validation",
    limit: int = 300,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.ModelObservationSample:
    return diagnostics.model_observations(repo, model_id, partition, limit)


@router.get("/monitoring/residuals", response_model=s.ResidualSample, tags=["monitoring"])
def residual_rows(
    plant_id: int,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    residual_type: str = "reference",
    min_irradiation: float | None = None,
    max_irradiation: float | None = None,
    limit: int = 300,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.ResidualSample:
    return diagnostics.residuals(
        repo,
        plant_id,
        inverter_id,
        start,
        end,
        residual_type,
        min_irradiation,
        max_irradiation,
        limit,
    )


@router.get("/monitoring/calibration", response_model=s.CalibrationExplorer, tags=["monitoring"])
def calibration_summary(
    plant_id: int | None = None,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.CalibrationExplorer:
    return diagnostics.calibration(repo, plant_id)


@router.get("/monitoring/availability-grid", response_model=s.AvailabilityGrid, tags=["monitoring"])
def availability_slots(
    plant_id: int | None = None,
    inverter_id: str | None = None,
    start: str = START,
    end: str = END,
    limit: int = 100,
    offset: int = 0,
    repo: ArtifactRepository = REPOSITORY_DEPENDENCY,
) -> s.AvailabilityGrid:
    return diagnostics.availability_grid(repo, plant_id, inverter_id, start, end, limit, offset)
