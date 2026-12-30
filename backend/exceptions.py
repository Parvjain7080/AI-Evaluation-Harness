class AppError(Exception):
    status_code = 500

    def __init__(self, message: str, details: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []


class NotFoundError(AppError):
    status_code = 404


class ConflictError(AppError):
    status_code = 409


class DatasetValidationError(AppError):
    status_code = 422


class InvalidRequestError(AppError):
    status_code = 422
