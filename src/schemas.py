from pydantic import BaseModel, ConfigDict, Field


class IrisInput(BaseModel):
    sepal_length: float = Field(..., gt=0, lt=15, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, lt=15, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, lt=15, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, lt=15, description="Petal width in cm")

    def to_list(self) -> list[float]:
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )


class IrisPrediction(BaseModel):
    class_name: str
    confidence: float


class ModelInfo(BaseModel):
    accuracy: float
    best_params: dict
    feature_names: list[str]
    class_names: list[str]
    trained_at: str