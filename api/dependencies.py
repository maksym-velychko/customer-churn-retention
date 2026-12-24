from fastapi import Request
from sklearn.pipeline import Pipeline


def get_model(request: Request) -> Pipeline:
    """Retrieve the loaded sklearn pipeline stored on application state."""
    return request.app.state.models
