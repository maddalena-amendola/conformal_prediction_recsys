from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
    Interface for model backends.
    """

    RATING_SCALE = [1, 2, 3, 4, 5]

    @abstractmethod
    def generate(self, messages: list[dict], max_new_tokens: int = 3000, **kwargs) -> str:
        """
        Return the generated assistant response.

        Parameters
        ----------
        messages : list of {"role": ..., "content": ...} dicts
        max_new_tokens : maximum tokens to generate
        """
        pass

    @abstractmethod
    def get_rating_logits(self, messages: list[dict]) -> dict[int, float]:
        """
        Return log-probabilities for ratings.

        Parameters
        ----------
        messages : list of {"role": ..., "content": ...} dicts

        Returns
        -------
        dict  {1: log_prob, 2: log_prob, 3: log_prob, 4: log_prob, 5: log_prob}
        """
        pass
