from abc import ABC, abstractmethod
import torch

class BaseModel(ABC):

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        train_dl: torch.utils.data.DataLoader,
        val_dl: torch.utils.data.DataLoader,
        cfg: dict,
        device: torch.device,
    ) -> dict:
        ...

    @abstractmethod
    def sample(
        self,
        hist: torch.Tensor,
        ts_forecast: torch.Tensor,
        n_samples: int = 1,
    ) -> torch.Tensor:
        ...

    def get_train_metrics(self) -> dict:
        return {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
